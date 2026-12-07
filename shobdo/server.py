"""Zero-dependency OpenAI-compatible local HTTP server (`shobdo serve`, 127.0.0.1 default, 25 MB hard cap)."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any

from shobdo._version import __model_schema_version__, __version__
from shobdo.voice import encode_pcm16_wav_bytes

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
MAX_REQUEST_BYTES = 25 * 1024 * 1024
MAX_CHUNK_LINE_BYTES = 4096
MAX_TRAILER_LINES = 64


def _parse_json_object(body: bytes) -> dict[str, Any]:
    if not body:
        raise ValueError("Empty JSON request body")
    parsed = json.loads(body.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("JSON request body must be an object")
    return parsed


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
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _read_exact(self, n_bytes: int) -> bytes | None:
            buf = bytearray()
            while len(buf) < n_bytes:
                part = self.rfile.read(n_bytes - len(buf))
                if not part:
                    return None
                buf.extend(part)
            return bytes(buf)

        def _read_chunked_body(self) -> bytes | None:
            chunks: list[bytes] = []
            total = 0
            while True:
                size_line = self.rfile.readline(MAX_CHUNK_LINE_BYTES + 1)
                if not size_line or not size_line.endswith(b"\n") or len(size_line) > MAX_CHUNK_LINE_BYTES:
                    self.close_connection = True
                    self._send_json(400, {"error": "Malformed chunked transfer-encoding size line"})
                    return None
                size_token = size_line.split(b";", 1)[0].strip()
                if not size_token:
                    self.close_connection = True
                    self._send_json(400, {"error": "Missing chunk size in chunked body"})
                    return None
                try:
                    chunk_size = int(size_token, 16)
                except ValueError:
                    self.close_connection = True
                    self._send_json(400, {"error": "Invalid chunk size in chunked body"})
                    return None
                if chunk_size < 0:
                    self.close_connection = True
                    self._send_json(400, {"error": "Negative chunk size in chunked body"})
                    return None
                if chunk_size == 0:
                    for _ in range(MAX_TRAILER_LINES + 1):
                        trailer = self.rfile.readline(MAX_CHUNK_LINE_BYTES + 1)
                        if trailer in (b"\r\n", b"\n"):
                            return b"".join(chunks)
                        if not trailer or not trailer.endswith(b"\n") or len(trailer) > MAX_CHUNK_LINE_BYTES:
                            break
                    self.close_connection = True
                    self._send_json(400, {"error": "Malformed chunked trailers"})
                    return None
                if total + chunk_size > MAX_REQUEST_BYTES:
                    self.close_connection = True
                    self._send_json(413, {"error": f"Payload exceeds {MAX_REQUEST_BYTES} bytes limit"})
                    return None
                data = self._read_exact(chunk_size)
                if data is None:
                    self.close_connection = True
                    self._send_json(400, {"error": "Truncated chunked request body"})
                    return None
                crlf = self.rfile.readline(4)
                if crlf not in (b"\r\n", b"\n"):
                    self.close_connection = True
                    self._send_json(400, {"error": "Missing CRLF after chunk payload"})
                    return None
                chunks.append(data)
                total += chunk_size

        def _read_bounded_body(self) -> bytes | None:
            raw_te_vals = self.headers.get_all("Transfer-Encoding") or []
            raw_len_vals = self.headers.get_all("Content-Length") or []
            if raw_te_vals:
                if raw_len_vals:
                    self.close_connection = True
                    self._send_json(400, {"error": "Conflicting Transfer-Encoding and Content-Length headers"})
                    return None
                raw_te = ", ".join(raw_te_vals)
                codings = [c.strip().lower() for c in raw_te.split(",") if c.strip()]
                if codings == ["chunked"]:
                    return self._read_chunked_body()
                self.close_connection = True
                self._send_json(501, {"error": f"Unsupported Transfer-Encoding: {raw_te}"})
                return None
            if raw_len_vals:
                unique_lens = {v.strip() for v in raw_len_vals}
                if len(unique_lens) != 1:
                    self.close_connection = True
                    self._send_json(400, {"error": "Conflicting Content-Length headers"})
                    return None
                raw_len = next(iter(unique_lens))
                try:
                    n_bytes = int(raw_len)
                except ValueError:
                    self.close_connection = True
                    self._send_json(400, {"error": "Invalid Content-Length header"})
                    return None
                if n_bytes > MAX_REQUEST_BYTES:
                    self.close_connection = True
                    self._send_json(413, {"error": f"Payload exceeds {MAX_REQUEST_BYTES} bytes limit"})
                    return None
                if n_bytes < 0:
                    self.close_connection = True
                    self._send_json(400, {"error": "Negative Content-Length"})
                    return None
                data = self._read_exact(n_bytes)
                if data is None:
                    self.close_connection = True
                    self._send_json(400, {"error": "Truncated request body"})
                    return None
                return data
            return b""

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
                    req = _parse_json_object(body)
                    text = str(req.get("input", "")).strip()
                    if not text:
                        self._send_json(400, {"error": "Missing 'input' text"})
                        return
                    voice_kw: dict[str, Any] = {
                        "voice": str(req.get("voice", "female")),
                        "speed": float(req.get("speed", 1.0)),
                    }
                    if "pitch_shift" in req:
                        voice_kw["pitch_shift"] = float(req["pitch_shift"])
                    if "pitch_range" in req:
                        voice_kw["pitch_range"] = float(req["pitch_range"])
                    pcm, sr = backend.voice.speak(text, **voice_kw)
                    wav = encode_pcm16_wav_bytes(pcm, sample_rate=int(sr))
                    self._send_bytes(200, wav, "audio/wav")
                    return

                if path == "/v1/audio/transcriptions":
                    if backend.ear is None:
                        self._send_json(503, {"error": "Ear ASR engine not loaded"})
                        return
                    if not body:
                        self._send_json(400, {"error": "Empty audio payload"})
                        return
                    text = backend.ear.transcribe(body)
                    self._send_json(200, {"text": text, "language": "bn"})
                    return

                if path == "/v1/sense":
                    if backend.sense is None:
                        self._send_json(503, {"error": "Sense engine not loaded"})
                        return
                    req = _parse_json_object(body)
                    text = str(req.get("text", ""))
                    mode = str(req.get("mode", "<bn>"))
                    sense_kw: dict[str, Any] = {"mode": mode}
                    if "beam_size" in req:
                        sense_kw["beam_size"] = int(req["beam_size"])
                    if "max_new_tokens" in req:
                        sense_kw["max_new_tokens"] = int(req["max_new_tokens"])
                    out = backend.sense.run(text, **sense_kw)
                    self._send_json(200, {"output": out, "mode": mode})
                    return

                if path == "/v1/ocr":
                    if backend.read is None:
                        self._send_json(503, {"error": "Read OCR engine not loaded"})
                        return
                    img_bytes = body
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    if "application/json" in ctype:
                        req = _parse_json_object(body)
                        raw_b64 = req.get("image_b64")
                        if not isinstance(raw_b64, str) or not raw_b64:
                            self._send_json(400, {"error": "Missing 'image_b64' string"})
                            return
                        img_bytes = base64.b64decode(raw_b64, validate=True)
                    if not img_bytes:
                        self._send_json(400, {"error": "Empty image payload"})
                        return
                    lines = backend.read.read_image(img_bytes)
                    self._send_json(200, {"lines": lines, "text": "\n".join(x["text"] for x in lines)})
                    return

                self._send_json(404, {"error": f"Unknown route: {path}"})
            except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError, binascii.Error) as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return _ShobdoHandler


def create_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, backend: ShobdoBackend | None = None) -> ThreadingHTTPServer:
    """Create a local-only threaded HTTP server (default 127.0.0.1:8080)."""
    return ThreadingHTTPServer((host, int(port)), _make_handler(backend or ShobdoBackend()))


__all__ = ["DEFAULT_HOST", "DEFAULT_PORT", "MAX_REQUEST_BYTES", "ShobdoBackend", "create_server"]
