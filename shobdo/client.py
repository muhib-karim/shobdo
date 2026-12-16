"""Zero-dependency Python HTTP & SSE streaming client for `shobdo serve`."""

from __future__ import annotations
import base64, http.client, json, time, uuid
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlencode, urlsplit
from shobdo.streaming_api import parse_sse_lines


class ShobdoClientError(RuntimeError):
    """Structured HTTP error raised by ShobdoClient on non-2xx responses."""
    def __init__(self, status: int, message: str, *, request_id: str | None = None, body: Any = None) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status, self.message, self.request_id, self.body = int(status), str(message), request_id, body


def _parse_err(raw_txt: str) -> tuple[str, Any]:
    try:
        if isinstance(obj := json.loads(raw_txt), dict) and "error" in obj: return str(obj["error"]), obj
    except json.JSONDecodeError: pass
    return raw_txt, raw_txt


def build_multipart_body(fields: dict[str, Any], *, file_field: str = "file", filename: str = "audio.wav",
                         file_bytes: bytes, content_type: str = "audio/wav") -> tuple[bytes, str]:
    """Encode an RFC-7578 multipart/form-data payload using pure Python stdlib."""
    boundary = f"----ShobdoPy{uuid.uuid4().hex}"
    safe = filename.replace('"', "_").replace("\r", "").replace("\n", "")
    chunks = [f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{safe}"\r\nContent-Type: {content_type}\r\n\r\n'.encode("utf-8"), bytes(file_bytes), b"\r\n"]
    for k, v in fields.items():
        if v is None: continue
        vs = "true" if v is True else ("false" if v is False else str(v))
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{vs}\r\n'.encode("utf-8"))
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class ShobdoClient:
    """Zero-dependency HTTP + SSE streaming client for local or remote `shobdo serve` instances."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", *, timeout: float = 30.0,
                 max_retries: int = 2, backoff_base_s: float = 0.05, request_id: str | None = None) -> None:
        parsed = urlsplit(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname: raise ValueError(f"Invalid base_url: {base_url!r}")
        self.base_url, self._scheme, self._host = base_url.rstrip("/"), parsed.scheme, parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self.timeout, self.max_retries, self.backoff_base_s = float(timeout), max(0, int(max_retries)), max(0.0, float(backoff_base_s))
        self.request_id, self.last_request_id = request_id, None

    def _connect(self) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
        return cls(self._host, self._port, timeout=self.timeout)

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs = {"Accept": "application/json", **({"X-Request-ID": self.request_id} if self.request_id else {})}
        if extra: hdrs.update(extra)
        return hdrs

    def _request_raw(self, method: str, path: str, *, body: bytes | None = None,
                     headers: dict[str, str] | None = None, retryable: bool = True) -> tuple[int, dict[str, str], bytes]:
        full_path, hdrs, attempts = f"{self._base_path}{path}", self._headers(headers), (self.max_retries + 1) if retryable else 1
        for attempt in range(attempts):
            conn = self._connect()
            try:
                conn.request(method, full_path, body=body, headers=hdrs)
                resp = conn.getresponse(); raw = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}; status = int(resp.status)
            finally: conn.close()
            self.last_request_id = resp_headers.get("x-request-id")
            if status in (429, 503) and attempt + 1 < attempts:
                delay = self.backoff_base_s * (2 ** attempt)
                if (rh := resp_headers.get("retry-after")) is not None:
                    try: delay = min(2.0, max(0.01, float(rh)))
                    except ValueError: pass
                time.sleep(delay); continue
            if status >= 400:
                msg, parsed = _parse_err(raw.decode("utf-8", errors="replace"))
                raise ShobdoClientError(status, msg, request_id=self.last_request_id, body=parsed)
            return status, resp_headers, raw
        raise ShobdoClientError(503, "Exhausted retries")

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        _, _, raw = self._request_raw("POST", path, body=body, headers={"Content-Type": "application/json"})
        return json.loads(raw.decode("utf-8"))

    def _request_sse(self, path: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        conn = self._connect()
        try:
            conn.request("POST", f"{self._base_path}{path}", body=body, headers=self._headers({"Content-Type": "application/json", "Accept": "text/event-stream"}))
            resp = conn.getresponse()
            self.last_request_id = {k.lower(): v for k, v in resp.getheaders()}.get("x-request-id")
            if resp.status >= 400:
                raw_err = resp.read().decode("utf-8", errors="replace")
                msg, _ = _parse_err(raw_err)
                raise ShobdoClientError(resp.status, msg, request_id=self.last_request_id, body=raw_err)
            yield from parse_sse_lines(iter(lambda: resp.readline().decode("utf-8"), ""))
        finally: conn.close()

    def health(self) -> dict[str, Any]: return json.loads(self._request_raw("GET", "/v1/health")[2].decode("utf-8"))
    def models(self) -> dict[str, Any]: return json.loads(self._request_raw("GET", "/v1/models")[2].decode("utf-8"))
    def openapi(self) -> dict[str, Any]: return json.loads(self._request_raw("GET", "/v1/openapi.json")[2].decode("utf-8"))

    def metrics(self, *, fmt: str = "json") -> dict[str, Any] | str:
        qs = f"?{urlencode({'format': fmt})}" if fmt != "json" else ""
        txt = self._request_raw("GET", f"/v1/metrics{qs}")[2].decode("utf-8")
        return txt if fmt == "prometheus" else json.loads(txt)

    def speech(self, text: str, *, voice: str = "bd_female", speed: float = 1.0,
               pitch_shift: float | None = None, pitch_range: float | None = None) -> bytes:
        p: dict[str, Any] = {"input": text, "voice": voice, "speed": speed}
        if pitch_shift is not None: p["pitch_shift"] = pitch_shift
        if pitch_range is not None: p["pitch_range"] = pitch_range
        return self._request_raw("POST", "/v1/audio/speech", body=json.dumps(p, ensure_ascii=False, allow_nan=False).encode("utf-8"), headers={"Content-Type": "application/json"})[2]

    def speech_stream(self, text: str, *, voice: str = "bd_female", speed: float = 1.0, max_chunk_chars: int = 220, fmt: str = "wav") -> Iterator[dict[str, Any]]:
        yield from self._request_sse("/v1/audio/speech/stream", {"input": text, "voice": voice, "speed": speed, "max_chunk_chars": max_chunk_chars, "format": fmt})

    def transcribe(self, audio_bytes: bytes, *, filename: str = "audio.wav", model: str = "shobdo-ear-v1.3", language: str = "bn",
                   response_format: str = "json", nbest_lm: bool = False, lm_weight: float | None = None, word_bonus: float | None = None) -> dict[str, Any] | str:
        fields: dict[str, Any] = {"model": model, "language": language, "response_format": response_format, "nbest_lm": nbest_lm}
        if lm_weight is not None: fields["lm_weight"] = lm_weight
        if word_bonus is not None: fields["word_bonus"] = word_bonus
        mp_body, mp_ctype = build_multipart_body(fields, filename=filename, file_bytes=audio_bytes)
        txt = self._request_raw("POST", "/v1/audio/transcriptions", body=mp_body, headers={"Content-Type": mp_ctype})[2].decode("utf-8")
        return txt if response_format == "text" else json.loads(txt)

    def sense(self, text: str, *, mode: str = "<bn>", beam_size: int = 1, max_new_tokens: int = 128) -> dict[str, Any]:
        return self._post_json("/v1/sense", {"text": text, "mode": mode, "beam_size": beam_size, "max_new_tokens": max_new_tokens})

    def sense_stream(self, text: str, *, mode: str = "<bn>", beam_size: int = 1, chunk_chars: int = 220, overlap_chars: int = 36) -> Iterator[dict[str, Any]]:
        yield from self._request_sse("/v1/sense/stream", {"text": text, "mode": mode, "beam_size": beam_size, "chunk_chars": chunk_chars, "overlap_chars": overlap_chars})

    def ocr(self, image_bytes: bytes) -> dict[str, Any]:
        return self._post_json("/v1/ocr", {"image_b64": base64.b64encode(image_bytes).decode("ascii")})

    def speech_to_speech(self, audio_bytes: bytes, *, mode: str = "<mix>", voice: str = "bd_female", speed: float = 1.0, use_repair_guard: bool = True) -> dict[str, Any]:
        return self._post_json("/v1/pipeline/speech-to-speech", {"audio_b64": base64.b64encode(audio_bytes).decode("ascii"), "mode": mode, "voice": voice, "speed": speed, "use_repair_guard": use_repair_guard, "response_format": "json"})

    def ocr_to_speech(self, image_bytes: bytes, *, voice: str = "bd_female", speed: float = 1.0, use_repair_guard: bool = True) -> dict[str, Any]:
        return self._post_json("/v1/pipeline/ocr-to-speech", {"image_b64": base64.b64encode(image_bytes).decode("ascii"), "voice": voice, "speed": speed, "use_repair_guard": use_repair_guard, "response_format": "json"})
