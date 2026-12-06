"""Optional ASGI adapter for `pip install 'shobdo[serve]'` (Starlette/FastAPI + uvicorn)."""

from __future__ import annotations

import json

from shobdo._version import __model_schema_version__, __version__
from shobdo.server import MAX_REQUEST_BYTES, ShobdoBackend
from shobdo.voice import encode_pcm16_wav_bytes


def create_asgi_app(backend: ShobdoBackend | None = None):
    """Build a minimal Starlette ASGI app exposing the same OpenAI-compatible Shobdo routes."""
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response
    from starlette.routing import Route

    be = backend or ShobdoBackend()

    async def _bounded_body(request: Request) -> bytes | None:
        cl = request.headers.get("content-length")
        if cl and int(cl) > MAX_REQUEST_BYTES:
            return None
        body = await request.body()
        return None if len(body) > MAX_REQUEST_BYTES else body

    async def health(_request: Request):
        return JSONResponse({"status": "ok", "version": __version__, "schema_version": __model_schema_version__})

    async def models(_request: Request):
        return JSONResponse({
            "object": "list",
            "data": [
                {"id": "shobdo-voice", "object": "model", "ready": be.voice is not None},
                {"id": "shobdo-sense", "object": "model", "ready": be.sense is not None},
                {"id": "shobdo-ear", "object": "model", "ready": be.ear is not None},
                {"id": "shobdo-read", "object": "model", "ready": be.read is not None},
            ],
        })

    async def speech(request: Request):
        body = await _bounded_body(request)
        if body is None:
            return JSONResponse({"error": "Payload too large"}, status_code=413)
        req = json.loads(body.decode("utf-8"))
        pcm, sr = be.voice.speak(str(req["input"]), voice=str(req.get("voice", "female")), speed=float(req.get("speed", 1.0)))
        return Response(encode_pcm16_wav_bytes(pcm, int(sr)), media_type="audio/wav")

    async def sense(request: Request):
        body = await _bounded_body(request)
        if body is None:
            return JSONResponse({"error": "Payload too large"}, status_code=413)
        req = json.loads(body.decode("utf-8"))
        return JSONResponse({"output": be.sense.run(str(req["text"]), mode=str(req.get("mode", "<bn>")))})

    return Starlette(routes=[
        Route("/health", health, methods=["GET"]),
        Route("/v1/models", models, methods=["GET"]),
        Route("/v1/audio/speech", speech, methods=["POST"]),
        Route("/v1/sense", sense, methods=["POST"]),
    ])
