"""Optional ASGI adapter for `pip install 'shobdo[serve]'` (Starlette/FastAPI + uvicorn)."""

from __future__ import annotations

import base64
import binascii
import json
import math
from typing import Any
from shobdo._version import __model_schema_version__, __version__
from shobdo.server import (
    MAX_REQUEST_BYTES,
    ShobdoBackend,
    _V3_MODEL_SPECS,
    _parse_json_object,
    build_v3_leaderboard_payload,
)
from shobdo.voice import encode_pcm16_wav_bytes


def _parse_query_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or not str(raw).strip():
        return default
    norm = str(raw).strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Boolean query parameter must be true/false or 1/0, got {raw!r}")


def _strict_dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def create_asgi_app(backend: ShobdoBackend | None = None):
    """Build a Starlette ASGI app exposing Shobdo HTTP and v3 WebSocket streaming routes."""
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response
    from starlette.routing import Route, WebSocketRoute
    from starlette.websockets import WebSocket, WebSocketDisconnect

    be = backend or ShobdoBackend()

    async def _bounded_body(request: Request) -> tuple[bytes | None, JSONResponse | None]:
        if (cl := request.headers.get("content-length")) is not None:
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

    async def _guard(request: Request, attr: str, label: str, fn):
        body, err = await _bounded_body(request)
        if err is not None:
            return err
        if getattr(be, attr) is None:
            return JSONResponse({"error": f"{label} engine not loaded"}, status_code=503)
        try:
            return fn(body or b"")
        except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError, binascii.Error) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    def _strict_json_response(payload: dict[str, Any], status_code: int = 200) -> Response:
        return Response(_strict_dumps(payload), status_code=status_code, media_type="application/json")

    async def health(_r: Request):
        return JSONResponse({"status": "ok", "version": __version__, "schema_version": __model_schema_version__})

    async def models(_r: Request):
        data: list[dict[str, Any]] = [
            {"id": f"shobdo-{m}", "object": "model", "owned_by": "shobdo", "tier": "v2.0", "ready": getattr(be, m) is not None}
            for m in ("voice", "sense", "ear", "read")
        ]
        for spec in _V3_MODEL_SPECS:
            data.append({
                "id": spec["id"],
                "object": "model",
                "owned_by": "shobdo",
                "family": spec["family"],
                "variant": spec["variant"],
                "tier": "v3.5",
                "hf_repo": spec["hf_repo"],
                "ready": False,
            })
        return _strict_json_response({"object": "list", "data": data})

    async def speech(request: Request):
        def _run(body: bytes):
            req = _parse_json_object(body)
            if not (text := str(req.get("input", "")).strip()):
                return JSONResponse({"error": "Missing 'input' text"}, status_code=400)
            pcm, sr = be.voice.speak(text, voice=str(req.get("voice", "female")), speed=float(req.get("speed", 1.0)))
            return Response(encode_pcm16_wav_bytes(pcm, int(sr)), media_type="audio/wav")

        return await _guard(request, "voice", "Voice", _run)

    async def transcriptions(request: Request):
        def _run(body: bytes):
            if not body:
                return JSONResponse({"error": "Empty audio payload"}, status_code=400)
            return JSONResponse({"text": be.ear.transcribe(body), "language": "bn"})

        return await _guard(request, "ear", "Ear ASR", _run)

    async def sense(request: Request):
        def _run(body: bytes):
            req = _parse_json_object(body)
            mode = str(req.get("mode", "<bn>"))
            return JSONResponse({"output": be.sense.run(str(req.get("text", "")), mode=mode), "mode": mode})

        return await _guard(request, "sense", "Sense", _run)

    async def ocr(request: Request):
        def _run(body: bytes):
            img_bytes = body
            if "application/json" in (request.headers.get("content-type") or "").lower():
                raw_b64 = _parse_json_object(body).get("image_b64")
                if not isinstance(raw_b64, str) or not raw_b64:
                    return JSONResponse({"error": "Missing 'image_b64' string"}, status_code=400)
                img_bytes = base64.b64decode(raw_b64, validate=True)
            if not img_bytes:
                return JSONResponse({"error": "Empty image payload"}, status_code=400)
            lines = be.read.read_image(img_bytes)
            return JSONResponse({"lines": lines, "text": "\n".join(x["text"] for x in lines)})

        return await _guard(request, "read", "Read OCR", _run)

    async def v3_status(_r: Request):
        try:
            from shobdo_v3 import ShobdoV3Engine

            return _strict_json_response(ShobdoV3Engine().status())
        except (FileNotFoundError, ImportError, RuntimeError) as exc:
            return JSONResponse({"error": f"Shobdo v3 runtime unavailable: {exc}"}, status_code=503)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    async def v3_leaderboard(_r: Request):
        try:
            return _strict_json_response(build_v3_leaderboard_payload())
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    async def v3_error_anatomy(request: Request):
        body, err = await _bounded_body(request)
        if err is not None:
            return err
        try:
            from shobdo_v3.error_anatomy import analyze_asr_errors

            req = _parse_json_object(body or b"")
            split_name = req.get("split_name", "custom")
            if not isinstance(split_name, str) or not split_name.strip():
                return JSONResponse({"error": "'split_name' must be a non-empty string"}, status_code=400)
            pairs: list[tuple[str, str]] = []
            if "pairs" in req:
                raw_pairs = req["pairs"]
                if not isinstance(raw_pairs, list) or not raw_pairs:
                    return JSONResponse({"error": "'pairs' must be a non-empty list of {'ref', 'hyp'} objects"}, status_code=400)
                for idx, item in enumerate(raw_pairs):
                    if not isinstance(item, dict) or not isinstance(item.get("ref"), str) or not isinstance(item.get("hyp"), str):
                        return JSONResponse({"error": f"Invalid pair at index {idx}: expected string 'ref' and 'hyp' fields"}, status_code=400)
                    pairs.append((item["ref"], item["hyp"]))
            elif "ref" in req or "hyp" in req:
                if not isinstance(req.get("ref"), str) or not isinstance(req.get("hyp"), str):
                    return JSONResponse({"error": "Expected string 'ref' and 'hyp' fields"}, status_code=400)
                pairs.append((req["ref"], req["hyp"]))
            else:
                return JSONResponse({"error": "Expected non-empty 'pairs' array or 'ref'/'hyp' strings"}, status_code=400)
            return _strict_json_response(analyze_asr_errors(pairs, split_name=split_name.strip()))
        except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except (FileNotFoundError, ImportError, RuntimeError) as exc:
            return JSONResponse({"error": f"Shobdo v3 error anatomy unavailable: {exc}"}, status_code=503)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    async def ws_dictate_stream(websocket: WebSocket):
        await websocket.accept()
        from shobdo_v3.streaming import StreamingBanglaDictator

        qp = websocket.query_params
        try:
            dry_run = _parse_query_bool(qp.get("dry_run"), False)
            sample_rate = int(qp.get("sr", "16000"))
            if sample_rate <= 0:
                raise ValueError("Query param 'sr' must be > 0")
            confirm_window = int(qp.get("confirm_window", "2"))
            energy_threshold = float(qp.get("energy_threshold", "0.008"))
            window_ms = int(qp.get("window_ms", "2500"))
            if not math.isfinite(energy_threshold) or energy_threshold < 0.0:
                raise ValueError("Query param 'energy_threshold' must be finite and >= 0.0")
            dictator = StreamingBanglaDictator(
                confirm_window=confirm_window,
                energy_threshold=energy_threshold,
                window_ms=window_ms,
                dry_run=dry_run,
            )
        except ValueError as exc:
            await websocket.send_text(_strict_dumps({"type": "error", "error": str(exc)}))
            await websocket.close(code=1008)
            return

        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                raw_bytes = msg.get("bytes")
                raw_text = msg.get("text")
                if raw_bytes is not None:
                    try:
                        res = dictator.feed_pcm16(raw_bytes, sr=sample_rate)
                        await websocket.send_text(_strict_dumps({"type": "partial", **res}))
                    except Exception as exc:
                        await websocket.send_text(_strict_dumps({"type": "error", "error": str(exc)}))
                elif raw_text is not None:
                    try:
                        obj = _parse_json_object(raw_text.encode("utf-8"))
                    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                        await websocket.send_text(_strict_dumps({"type": "error", "error": str(exc)}))
                        continue
                    mtype = str(obj.get("type", "")).strip().lower()
                    if mtype == "config":
                        try:
                            if "dry_run" in obj:
                                if not isinstance(obj["dry_run"], bool):
                                    raise ValueError("Field 'dry_run' must be a boolean")
                                dry_run = obj["dry_run"]
                            sr_key = "sr" if "sr" in obj else ("sample_rate" if "sample_rate" in obj else None)
                            if sr_key is not None:
                                if isinstance(obj[sr_key], bool) or not isinstance(obj[sr_key], int) or obj[sr_key] <= 0:
                                    raise ValueError(f"Field '{sr_key}' must be a positive integer")
                                sample_rate = obj[sr_key]
                            if "confirm_window" in obj:
                                if isinstance(obj["confirm_window"], bool) or not isinstance(obj["confirm_window"], int) or obj["confirm_window"] < 1:
                                    raise ValueError("Field 'confirm_window' must be an integer >= 1")
                                confirm_window = obj["confirm_window"]
                            if "energy_threshold" in obj:
                                val = obj["energy_threshold"]
                                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
                                    raise ValueError("Field 'energy_threshold' must be finite and >= 0.0")
                                energy_threshold = float(val)
                            if "window_ms" in obj:
                                if isinstance(obj["window_ms"], bool) or not isinstance(obj["window_ms"], int) or obj["window_ms"] <= 0:
                                    raise ValueError("Field 'window_ms' must be a positive integer")
                                window_ms = obj["window_ms"]
                            dictator = StreamingBanglaDictator(
                                confirm_window=confirm_window,
                                energy_threshold=energy_threshold,
                                window_ms=window_ms,
                                dry_run=dry_run,
                            )
                            await websocket.send_text(_strict_dumps({
                                "type": "config_ack",
                                "dry_run": dry_run,
                                "sr": sample_rate,
                                "confirm_window": confirm_window,
                                "energy_threshold": energy_threshold,
                                "window_ms": window_ms,
                            }))
                        except ValueError as exc:
                            await websocket.send_text(_strict_dumps({"type": "error", "error": str(exc)}))
                    elif mtype == "flush":
                        try:
                            res = dictator.flush()
                            await websocket.send_text(_strict_dumps({"type": "final", **res}))
                        except Exception as exc:
                            await websocket.send_text(_strict_dumps({"type": "error", "error": str(exc)}))
                    else:
                        await websocket.send_text(_strict_dumps({"type": "error", "error": f"Unsupported message type: {mtype!r}"}))
        except WebSocketDisconnect:
            return

    return Starlette(routes=[
        Route("/health", health, methods=["GET"]),
        Route("/v1/models", models, methods=["GET"]),
        Route("/v1/audio/speech", speech, methods=["POST"]),
        Route("/v1/audio/transcriptions", transcriptions, methods=["POST"]),
        Route("/v1/sense", sense, methods=["POST"]),
        Route("/v1/ocr", ocr, methods=["POST"]),
        Route("/v3/status", v3_status, methods=["GET"]),
        Route("/v3/leaderboard", v3_leaderboard, methods=["GET"]),
        Route("/v3/asr/error-anatomy", v3_error_anatomy, methods=["POST"]),
        WebSocketRoute("/v1/audio/transcriptions/stream", ws_dictate_stream),
        WebSocketRoute("/v3/dictate/stream", ws_dictate_stream),
    ])
