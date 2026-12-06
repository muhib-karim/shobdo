"""Zero-dependency OpenAI-compatible local HTTP server (`shobdo serve`, 127.0.0.1 default, 25 MB hard cap)."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any

from shobdo._version import __model_schema_version__, __version__
from shobdo.voice import encode_pcm16_wav_bytes

MAX_REQUEST_BYTES = 25 * 1024 * 1024


@dataclass
class ShobdoBackend:
    voice: Any = None
    sense: Any = None
    ear: Any = None
    read: Any = None


def _make_handler(backend: ShobdoBackend):
    class _ShobdoHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Shobdo-Version", __version__)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _read_bounded_body(self) -> bytes | None:
            raw_len = self.headers.get("Content-Length")
            if raw_len is not None:
                try:
                    n_bytes = int(raw_len)
                except ValueError:
                    self._send_json(400, {"error": "Invalid Content-Length header"})
                    return None
                if n_bytes > MAX_REQUEST_BYTES:
                    self._send_json(413, {"error": f"Payload exceeds {MAX_REQUEST_BYTES} bytes limit"})
                    return None
                if n_bytes < 0:
                    self._send_json(400, {"error": "Negative Content-Length"})
                    return None
                return self.rfile.read(n_bytes)
            chunks: list[bytes] = []
            total = 0
            while True:
                buf = self.rfile.read(65536)
                if not buf:
                    break
                total += len(buf)
                if total > MAX_REQUEST_BYTES:
                    self._send_json(413, {"error": f"Payload exceeds {MAX_REQUEST_BYTES} bytes limit"})
                    return None
                chunks.append(buf)
            return b"".join(chunks)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"status": "ok", "version": __version__, "schema_version": __model_schema_version__})
                return
            if path == "/v1/models":
                models = [
                    {"id": "shobdo-voice", "object": "model", "owned_by": "shobdo", "ready": backend.voice is not None},
                    {"id": "shobdo-sense", "object": "model", "owned_by": "shobdo", "ready": backend.sense is not None},
                    {"id": "shobdo-ear", "object": "model", "owned_by": "shobdo", "ready": backend.ear is not None},
                    {"id": "shobdo-read", "object": "model", "owned_by": "shobdo", "ready": backend.read is not None},
                ]
                self._send_json(200, {"object": "list", "data": models})
                return
            self._send_json(404, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            body = self._read_bounded_body()
            if body is None:
                return
            try:
                if path == "/v1/audio/speech":
                    if backend.voice is None:
                        self._send_json(503, {"error": "Voice engine not loaded"})
                        return
                    req = json.loads(body.decode("utf-8"))
                    text = str(req.get("input", "")).strip()
                    if not text:
                        self._send_json(400, {"error": "Missing 'input' text"})
                        return
                    pcm, sr = backend.voice.speak(
                        text,
                        voice=str(req.get("voice", "female")),
                        speed=float(req.get("speed", 1.0)),
                    )
                    wav = encode_pcm16_wav_bytes(pcm, sample_rate=int(sr))
                    self._send_bytes(200, wav, "audio/wav")
                    return

                if path == "/v1/audio/transcriptions":
                    if backend.ear is None:
                        self._send_json(503, {"error": "Ear ASR engine not loaded"})
                        return
                    text = backend.ear.transcribe(body)
                    self._send_json(200, {"text": text, "language": "bn"})
                    return

                if path == "/v1/sense":
                    if backend.sense is None:
                        self._send_json(503, {"error": "Sense engine not loaded"})
                        return
                    req = json.loads(body.decode("utf-8"))
                    text = str(req.get("text", ""))
                    mode = str(req.get("mode", "<bn>"))
                    out = backend.sense.run(text, mode=mode)
                    self._send_json(200, {"output": out, "mode": mode})
                    return

                if path == "/v1/ocr":
                    if backend.read is None:
                        self._send_json(503, {"error": "Read OCR engine not loaded"})
                        return
                    img_bytes = body
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    if "application/json" in ctype:
                        req = json.loads(body.decode("utf-8"))
                        img_bytes = base64.b64decode(req["image_b64"])
                    lines = backend.read.read_image(img_bytes)
                    self._send_json(200, {"lines": lines, "text": "\n".join(x["text"] for x in lines)})
                    return

                self._send_json(404, {"error": f"Unknown route: {path}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return _ShobdoHandler


def create_server(host: str = "127.0.0.1", port: int = 8080, backend: ShobdoBackend | None = None) -> ThreadingHTTPServer:
    """Create a local-only threaded HTTP server (default 127.0.0.1:8080)."""
    return ThreadingHTTPServer((host, int(port)), _make_handler(backend or ShobdoBackend()))


__all__ = ["MAX_REQUEST_BYTES", "ShobdoBackend", "create_server"]
