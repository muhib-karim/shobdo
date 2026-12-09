"""Production SSE streaming helpers, Bangla sentence chunker, X-Request-ID tracing & token-bucket rate limiter."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
import json
import math
import re
import threading
import time
from typing import Any
import uuid

_VALID_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।॥?!\n])\s+|(?<=\.)\s+(?![0-9])")


def resolve_request_id(header_value: str | None) -> str:
    """Validate client-supplied X-Request-ID or generate a compact trace ID."""
    if header_value is not None:
        cleaned = str(header_value).strip()
        if _VALID_REQUEST_ID_RE.match(cleaned):
            return cleaned
    return f"req_{uuid.uuid4().hex[:16]}"


def split_bangla_sentences(text: str, *, max_chars: int = 220) -> list[str]:
    """Split Bangla/Banglish text into natural speech synthesis chunks for low-latency SSE audio streaming."""
    if max_chars < 16:
        raise ValueError(f"max_chars must be >= 16, got {max_chars!r}")
    normalized = " ".join((text or "").replace("\r\n", "\n").split())
    if not normalized:
        return []
    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split((text or "").replace("\r\n", "\n")) if p and p.strip()]
    if not raw_parts:
        raw_parts = [normalized]

    out: list[str] = []
    for part in raw_parts:
        clean = " ".join(part.split())
        if len(clean) <= max_chars:
            out.append(clean)
            continue
        words = clean.split(" ")
        buf = ""
        for w in words:
            if not buf:
                if len(w) <= max_chars:
                    buf = w
                else:
                    for i in range(0, len(w), max_chars):
                        out.append(w[i : i + max_chars])
            elif len(buf) + 1 + len(w) <= max_chars:
                buf = f"{buf} {w}"
            else:
                out.append(buf)
                if len(w) <= max_chars:
                    buf = w
                else:
                    buf = ""
                    for i in range(0, len(w), max_chars):
                        out.append(w[i : i + max_chars])
        if buf:
            out.append(buf)
    return out


def format_sse_event(
    event: str,
    data: Mapping[str, Any] | str,
    *,
    event_id: str | None = None,
) -> bytes:
    """Encode a single RFC-8895 Server-Sent Event frame with strict finite JSON serialization."""
    ev = str(event).replace("\r", "").replace("\n", "").strip()
    if not ev:
        raise ValueError("SSE event name cannot be empty")
    lines: list[str] = []
    if event_id is not None:
        eid = str(event_id).replace("\r", "").replace("\n", "").strip()
        if eid:
            lines.append(f"id: {eid}")
    lines.append(f"event: {ev}")
    payload_str = (
        data
        if isinstance(data, str)
        else json.dumps(data, ensure_ascii=False, allow_nan=False)
    )
    for line in payload_str.splitlines() or [""]:
        lines.append(f"data: {line}")
    return ("\n".join(lines) + "\n\n").encode("utf-8")


def parse_sse_lines(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Incrementally parse an iterable of decoded SSE text lines into structured event dicts."""
    event_name = "message"
    event_id: str | None = None
    data_lines: list[str] = []

    def _flush() -> dict[str, Any] | None:
        nonlocal event_name, event_id, data_lines
        if not data_lines and event_id is None and event_name == "message":
            return None
        raw_data = "\n".join(data_lines)
        parsed: Any = raw_data
        if raw_data:
            try:
                parsed = json.loads(raw_data)
            except json.JSONDecodeError:
                parsed = raw_data
        item: dict[str, Any] = {"event": event_name, "data": parsed}
        if event_id is not None:
            item["id"] = event_id
        event_name = "message"
        event_id = None
        data_lines = []
        return item

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            ev = _flush()
            if ev is not None:
                yield ev
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_name = value or "message"
        elif field == "id":
            event_id = value
        elif field == "data":
            data_lines.append(value)

    tail = _flush()
    if tail is not None:
        yield tail


def parse_sse_bytes(raw: bytes) -> list[dict[str, Any]]:
    """Decode a full UTF-8 SSE byte payload into a list of parsed event dicts."""
    return list(parse_sse_lines(raw.decode("utf-8").splitlines()))


class TokenBucketRateLimiter:
    """Thread-safe bounded-memory per-client token-bucket rate limiter."""

    def __init__(self, rps: float, burst: int = 20, *, max_clients: int = 4096) -> None:
        if not math.isfinite(float(rps)) or float(rps) <= 0.0:
            raise ValueError(f"rps must be a finite positive float, got {rps!r}")
        if int(burst) < 1:
            raise ValueError(f"burst must be >= 1, got {burst!r}")
        self.rps = float(rps)
        self.burst = int(burst)
        self.max_clients = max(16, int(max_clients))
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def allow(self, client_key: str, *, now: float | None = None) -> tuple[bool, float, float]:
        """Consume 1 token for `client_key`; returns (allowed, remaining_tokens, retry_after_s)."""
        ts = time.monotonic() if now is None else float(now)
        key = str(client_key or "unknown")
        with self._lock:
            entry = self._buckets.get(key)
            if entry is None:
                tokens = float(self.burst)
                last_ts = ts
            else:
                prev_tokens, last_ts = entry
                elapsed = max(0.0, ts - last_ts)
                tokens = min(float(self.burst), prev_tokens + elapsed * self.rps)
                last_ts = ts
            if tokens >= 1.0:
                tokens -= 1.0
                self._buckets[key] = (tokens, last_ts)
                self._buckets.move_to_end(key)
                while len(self._buckets) > self.max_clients:
                    self._buckets.popitem(last=False)
                return True, round(tokens, 3), 0.0
            retry_after = (1.0 - tokens) / self.rps
            self._buckets[key] = (tokens, last_ts)
            self._buckets.move_to_end(key)
            return False, round(tokens, 3), round(max(0.001, retry_after), 3)
