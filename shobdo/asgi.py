"""Optional ASGI adapter for `pip install 'shobdo[serve]'` (Starlette/FastAPI + uvicorn)."""

from __future__ import annotations

import base64
import binascii
import json

from shobdo._version import __model_schema_version__, __version__
from shobdo.server import MAX_REQUEST_BYTES, ShobdoBackend, _parse_json_object
from shobdo.voice import encode_pcm16_wav_bytes


def create_asgi_app(backend: ShobdoBackend | None = None):
    """Build a minimal Starlette ASGI app exposing the same OpenAI-compatible Shobdo routes."""
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response
    from starlette.routing import Route

    be = backend or ShobdoBackend()

    async def _bounded_body(request: Request) -> tuple[bytes | None, JSONResponse | None]:
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                n_bytes = int(cl)
            except ValueError:
                return None, JSONResponse({"error": "Invalid Content-Length header"}, status_code=400)
            if n_bytes < 0:
                return None, JSONResponse({"error": "Negative Content-Length"}, status_code=400)
            if n_bytes > MAX_REQUEST_BYTES:
                return None, JSONResponse({"error": f"Payload exceeds {MAX_REQUEST_BYTES} bytes limit"}, status_code=413)
        body = await request.body()
        if len(body) > MAX_REQUEST_BYTES:
            return None, JSONResponse({"error": f"Payload exceeds {MAX_REQUEST_BYTES} bytes limit"}, status_code=413)
        return body, None

    async def health(_request: Request):
        return JSONResponse({"status": "ok", "version": __version__, "schema_version": __model_schema_version__})

    async def models(_request: Request):
        return JSONResponse({
            "object": "list",
            "data": [
                {"id": "shobdo-voice", "object": "model", "owned_by": "shobdo", "ready": be.voice is not None},
                {"id": "shobdo-sense", "object": "model", "owned_by": "shobdo", "ready": be.sense is not None},
                {"id": "shobdo-ear", "object": "model", "owned_by": "shobdo", "ready": be.ear is not None},
                {"id": "shobdo-read", "object": "model", "owned_by": "shobdo", "ready": be.read is not None},
            ],
        })

    async def speech(request: Request):
        body, err = await _bounded_body(request)
        if err is not None:
            return err
        if be.voice is None:
            return JSONResponse({"error": "Voice engine not loaded"}, status_code=503)
        try:
            req = _parse_json_object(body or b"")
            text = str(req.get("input", "")).strip()
            if not text:
                return JSONResponse({"error": "Missing 'input' text"}, status_code=400)
            pcm, sr = be.voice.speak(text, voice=str(req.get("voice", "female")), speed=float(req.get("speed", 1.0)))
            return Response(encode_pcm16_wav_bytes(pcm, int(sr)), media_type="audio/wav")
        except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    async def transcriptions(request: Request):
        body, err = await _bounded_body(request)
        if err is not None:
            return err
        if be.ear is None:
            return JSONResponse({"error": "Ear ASR engine not loaded"}, status_code=503)
        if not body:
            return JSONResponse({"error": "Empty audio payload"}, status_code=400)
        try:
            return JSONResponse({"text": be.ear.transcribe(body), "language": "bn"})
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    async def sense(request: Request):
        body, err = await _bounded_body(request)
        if err is not None:
            return err
        if be.sense is None:
            return JSONResponse({"error": "Sense engine not loaded"}, status_code=503)
        try:
            req = _parse_json_object(body or b"")
            mode = str(req.get("mode", "<bn>"))
            return JSONResponse({"output": be.sense.run(str(req.get("text", "")), mode=mode), "mode": mode})
        except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    async def ocr(request: Request):
        body, err = await _bounded_body(request)
        if err is not None:
            return err
        if be.read is None:
            return JSONResponse({"error": "Read OCR engine not loaded"}, status_code=503)
        try:
            img_bytes = body or b""
            ctype = (request.headers.get("content-type") or "").lower()
            if "application/json" in ctype:
                req = _parse_json_object(img_bytes)
                raw_b64 = req.get("image_b64")
                if not isinstance(raw_b64, str) or not raw_b64:
                    return JSONResponse({"error": "Missing 'image_b64' string"}, status_code=400)
                img_bytes = base64.b64decode(raw_b64, validate=True)
            if not img_bytes:
                return JSONResponse({"error": "Empty image payload"}, status_code=400)
            lines = be.read.read_image(img_bytes)
            return JSONResponse({"lines": lines, "text": "\n".join(x["text"] for x in lines)})
        except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError, binascii.Error) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    return Starlette(routes=[
        Route("/health", health, methods=["GET"]),
        Route("/v1/models", models, methods=["GET"]),
        Route("/v1/audio/speech", speech, methods=["POST"]),
        Route("/v1/audio/transcriptions", transcriptions, methods=["POST"]),
        Route("/v1/sense", sense, methods=["POST"]),
        Route("/v1/ocr", ocr, methods=["POST"]),
    ])
