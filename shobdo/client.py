"""Zero-dependency Python HTTP & SSE streaming client for `shobdo serve`."""

from __future__ import annotations

import base64
from collections.abc import Iterator
import http.client
import json
import time
from typing import Any
from urllib.parse import urlencode, urlsplit
import uuid

from shobdo.streaming_api import parse_sse_lines


class ShobdoClientError(RuntimeError):
    """Structured HTTP error raised by ShobdoClient on non-2xx responses."""

    def __init__(self, status: int, message: str, *, request_id: str | None = None, body: Any = None) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = int(status)
        self.message = str(message)
        self.request_id = request_id
        self.body = body


def build_multipart_body(
    fields: dict[str, Any],
    *,
    file_field: str = "file",
    filename: str = "audio.wav",
    file_bytes: bytes,
    content_type: str = "audio/wav",
) -> tuple[bytes, str]:
    """Encode an RFC-7578 multipart/form-data payload using pure Python stdlib."""
    boundary = f"----ShobdoPy{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    safe_name = filename.replace('"', "_").replace("\r", "").replace("\n", "")
    chunks.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{file_field}"; filename="{safe_name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(bytes(file_bytes))
    chunks.append(b"\r\n")
    for k, v in fields.items():
        if v is None:
            continue
        val_str = "true" if v is True else ("false" if v is False else str(v))
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{val_str}\r\n"
            ).encode("utf-8")
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class ShobdoClient:
    """Zero-dependency HTTP + SSE streaming client for local or remote `shobdo serve` instances."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        timeout: float = 30.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.05,
        request_id: str | None = None,
    ) -> None:
        parsed = urlsplit(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid base_url: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_s = max(0.0, float(backoff_base_s))
        self.request_id = request_id
        self.last_request_id: str | None = None

    def _connect(self) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(self._host, self._port, timeout=self.timeout)
        return http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {"Accept": "application/json"}
        if self.request_id:
            hdrs["X-Request-ID"] = self.request_id
        if extra:
            hdrs.update(extra)
        return hdrs

    def _request_raw(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        retryable: bool = True,
    ) -> tuple[int, dict[str, str], bytes]:
        full_path = f"{self._base_path}{path}"
        hdrs = self._headers(headers)
        attempts = (self.max_retries + 1) if retryable else 1
        for attempt in range(attempts):
            conn = self._connect()
            try:
                conn.request(method, full_path, body=body, headers=hdrs)
                resp = conn.getresponse()
                raw = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                status = int(resp.status)
            finally:
                conn.close()

            self.last_request_id = resp_headers.get("x-request-id")
            if status in (429, 503) and attempt + 1 < attempts:
                retry_hdr = resp_headers.get("retry-after")
                delay = self.backoff_base_s * (2 ** attempt)
                if retry_hdr is not None:
                    try:
                        delay = min(2.0, max(0.01, float(retry_hdr)))
                    except ValueError:
                        pass
                time.sleep(delay)
                continue
            if status >= 400:
                msg = raw.decode("utf-8", errors="replace")
                parsed_body: Any = msg
                try:
                    obj = json.loads(msg)
                    if isinstance(obj, dict) and "error" in obj:
                        msg = str(obj["error"])
                        parsed_body = obj
                except json.JSONDecodeError:
                    pass
                raise ShobdoClientError(status, msg, request_id=self.last_request_id, body=parsed_body)
            return status, resp_headers, raw
        raise ShobdoClientError(503, "Exhausted retries")

    def _request_sse(self, path: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        full_path = f"{self._base_path}{path}"
        hdrs = self._headers({"Content-Type": "application/json", "Accept": "text/event-stream"})
        conn = self._connect()
        try:
            conn.request("POST", full_path, body=body, headers=hdrs)
            resp = conn.getresponse()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            self.last_request_id = resp_headers.get("x-request-id")
            if resp.status >= 400:
                raw = resp.read().decode("utf-8", errors="replace")
                msg = raw
                try:
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and "error" in obj:
                        msg = str(obj["error"])
                except json.JSONDecodeError:
                    pass
                raise ShobdoClientError(resp.status, msg, request_id=self.last_request_id, body=raw)

            def _line_iter() -> Iterator[str]:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    yield line.decode("utf-8")

            yield from parse_sse_lines(_line_iter())
        finally:
            conn.close()

    def health(self) -> dict[str, Any]:
        _, _, raw = self._request_raw("GET", "/v1/health")
        return json.loads(raw.decode("utf-8"))

    def models(self) -> dict[str, Any]:
        _, _, raw = self._request_raw("GET", "/v1/models")
        return json.loads(raw.decode("utf-8"))

    def metrics(self, *, fmt: str = "json") -> dict[str, Any] | str:
        qs = f"?{urlencode({'format': fmt})}" if fmt != "json" else ""
        _, _, raw = self._request_raw("GET", f"/v1/metrics{qs}")
        txt = raw.decode("utf-8")
        return txt if fmt == "prometheus" else json.loads(txt)

    def openapi(self) -> dict[str, Any]:
        _, _, raw = self._request_raw("GET", "/v1/openapi.json")
        return json.loads(raw.decode("utf-8"))

    def speech(
        self,
        text: str,
        *,
        voice: str = "bd_female",
        speed: float = 1.0,
        pitch_shift: float | None = None,
        pitch_range: float | None = None,
    ) -> bytes:
        payload: dict[str, Any] = {"input": text, "voice": voice, "speed": speed}
        if pitch_shift is not None:
            payload["pitch_shift"] = pitch_shift
        if pitch_range is not None:
            payload["pitch_range"] = pitch_range
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        _, _, raw = self._request_raw("POST", "/v1/audio/speech", body=body, headers={"Content-Type": "application/json"})
        return raw

    def speech_stream(
        self,
        text: str,
        *,
        voice: str = "bd_female",
        speed: float = 1.0,
        max_chunk_chars: int = 220,
        fmt: str = "wav",
    ) -> Iterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "input": text,
            "voice": voice,
            "speed": speed,
            "max_chunk_chars": max_chunk_chars,
            "format": fmt,
        }
        yield from self._request_sse("/v1/audio/speech/stream", payload)

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "audio.wav",
        model: str = "shobdo-ear-v1.3",
        language: str = "bn",
        response_format: str = "json",
        nbest_lm: bool = False,
        lm_weight: float | None = None,
        word_bonus: float | None = None,
    ) -> dict[str, Any] | str:
        fields: dict[str, Any] = {
            "model": model,
            "language": language,
            "response_format": response_format,
            "nbest_lm": nbest_lm,
        }
        if lm_weight is not None:
            fields["lm_weight"] = lm_weight
        if word_bonus is not None:
            fields["word_bonus"] = word_bonus
        mp_body, mp_ctype = build_multipart_body(fields, filename=filename, file_bytes=audio_bytes)
        _, _, raw = self._request_raw("POST", "/v1/audio/transcriptions", body=mp_body, headers={"Content-Type": mp_ctype})
        txt = raw.decode("utf-8")
        return txt if response_format == "text" else json.loads(txt)

    def sense(self, text: str, *, mode: str = "<bn>", beam_size: int = 1, max_new_tokens: int = 128) -> dict[str, Any]:
        payload = {"text": text, "mode": mode, "beam_size": beam_size, "max_new_tokens": max_new_tokens}
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        _, _, raw = self._request_raw("POST", "/v1/sense", body=body, headers={"Content-Type": "application/json"})
        return json.loads(raw.decode("utf-8"))

    def sense_stream(
        self,
        text: str,
        *,
        mode: str = "<bn>",
        beam_size: int = 1,
        chunk_chars: int = 220,
        overlap_chars: int = 36,
    ) -> Iterator[dict[str, Any]]:
        payload = {
            "text": text,
            "mode": mode,
            "beam_size": beam_size,
            "chunk_chars": chunk_chars,
            "overlap_chars": overlap_chars,
        }
        yield from self._request_sse("/v1/sense/stream", payload)

    def ocr(self, image_bytes: bytes) -> dict[str, Any]:
        payload = {"image_b64": base64.b64encode(image_bytes).decode("ascii")}
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        _, _, raw = self._request_raw("POST", "/v1/ocr", body=body, headers={"Content-Type": "application/json"})
        return json.loads(raw.decode("utf-8"))

    def speech_to_speech(
        self,
        audio_bytes: bytes,
        *,
        mode: str = "<mix>",
        voice: str = "bd_female",
        speed: float = 1.0,
        use_repair_guard: bool = True,
    ) -> dict[str, Any]:
        payload = {
            "audio_b64": base64.b64encode(audio_bytes).decode("ascii"),
            "mode": mode,
            "voice": voice,
            "speed": speed,
            "use_repair_guard": use_repair_guard,
            "response_format": "json",
        }
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        _, _, raw = self._request_raw(
            "POST", "/v1/pipeline/speech-to-speech", body=body, headers={"Content-Type": "application/json"}
        )
        return json.loads(raw.decode("utf-8"))

    def ocr_to_speech(
        self,
        image_bytes: bytes,
        *,
        voice: str = "bd_female",
        speed: float = 1.0,
        use_repair_guard: bool = True,
    ) -> dict[str, Any]:
        payload = {
            "image_b64": base64.b64encode(image_bytes).decode("ascii"),
            "voice": voice,
            "speed": speed,
            "use_repair_guard": use_repair_guard,
            "response_format": "json",
        }
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        _, _, raw = self._request_raw(
            "POST", "/v1/pipeline/ocr-to-speech", body=body, headers={"Content-Type": "application/json"}
        )
        return json.loads(raw.decode("utf-8"))
