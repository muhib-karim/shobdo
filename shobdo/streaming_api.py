"""Production SSE streaming helpers, Bangla sentence chunker, X-Request-ID tracing & token-bucket rate limiter."""

from __future__ import annotations
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
import json, math, re, threading, time, uuid
from typing import Any

_VALID_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।॥?!\n])\s+|(?<=\.)\s+(?![0-9])")


def resolve_request_id(header_value: str | None) -> str:
    """Validate client-supplied X-Request-ID or generate a compact trace ID."""
    if header_value is not None and _VALID_REQUEST_ID_RE.match(cleaned := str(header_value).strip()):
        return cleaned
    return f"req_{uuid.uuid4().hex[:16]}"


def split_bangla_sentences(text: str, *, max_chars: int = 220) -> list[str]:
    """Split Bangla/Banglish text into natural speech synthesis chunks for low-latency SSE audio streaming."""
    if max_chars < 16: raise ValueError(f"max_chars must be >= 16, got {max_chars!r}")
    src = (text or "").replace("\r\n", "\n")
    if not (normalized := " ".join(src.split())): return []
    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(src) if p and p.strip()] or [normalized]
    out: list[str] = []
    for part in raw_parts:
        clean = " ".join(part.split())
        if len(clean) <= max_chars:
            out.append(clean); continue
        buf = ""
        for w in clean.split(" "):
            if buf and len(buf) + 1 + len(w) <= max_chars:
                buf = f"{buf} {w}"; continue
            if buf: out.append(buf); buf = ""
            if len(w) <= max_chars: buf = w
            else: out.extend(w[i : i + max_chars] for i in range(0, len(w), max_chars))
        if buf: out.append(buf)
    return out


def format_sse_event(event: str, data: Mapping[str, Any] | str, *, event_id: str | None = None) -> bytes:
    """Encode a single RFC-8895 Server-Sent Event frame with strict finite JSON serialization."""
    if not (ev := str(event).replace("\r", "").replace("\n", "").strip()):
        raise ValueError("SSE event name cannot be empty")
    lines: list[str] = []
    if event_id is not None and (eid := str(event_id).replace("\r", "").replace("\n", "").strip()):
        lines.append(f"id: {eid}")
    lines.append(f"event: {ev}")
    payload_str = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, allow_nan=False)
    lines.extend(f"data: {ln}" for ln in (payload_str.splitlines() or [""]))
    return ("\n".join(lines) + "\n\n").encode("utf-8")


def parse_sse_lines(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Incrementally parse an iterable of decoded SSE text lines into structured event dicts."""
    event_name, event_id, data_lines = "message", None, []

    def _flush() -> dict[str, Any] | None:
        nonlocal event_name, event_id, data_lines
        if not data_lines and event_id is None and event_name == "message": return None
        raw_data = "\n".join(data_lines)
        parsed: Any = raw_data
        if raw_data:
            try: parsed = json.loads(raw_data)
            except json.JSONDecodeError: pass
        item: dict[str, Any] = {"event": event_name, "data": parsed}
        if event_id is not None: item["id"] = event_id
        event_name, event_id, data_lines = "message", None, []
        return item

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            if (ev := _flush()) is not None: yield ev
            continue
        if line.startswith(":"): continue
        field, _, value = line.partition(":")
        if value.startswith(" "): value = value[1:]
        if field == "event": event_name = value or "message"
        elif field == "id": event_id = value
        elif field == "data": data_lines.append(value)
    if (tail := _flush()) is not None: yield tail


def parse_sse_bytes(raw: bytes) -> list[dict[str, Any]]:
    """Decode a full UTF-8 SSE byte payload into a list of parsed event dicts."""
    return list(parse_sse_lines(raw.decode("utf-8").splitlines()))


class TokenBucketRateLimiter:
    """Thread-safe bounded-memory per-client token-bucket rate limiter."""

    def __init__(self, rps: float, burst: int = 20, *, max_clients: int = 4096) -> None:
        if not math.isfinite(float(rps)) or float(rps) <= 0.0:
            raise ValueError(f"rps must be a finite positive float, got {rps!r}")
        if int(burst) < 1: raise ValueError(f"burst must be >= 1, got {burst!r}")
        self.rps, self.burst, self.max_clients = float(rps), int(burst), max(16, int(max_clients))
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def allow(self, client_key: str, *, now: float | None = None) -> tuple[bool, float, float]:
        """Consume 1 token for `client_key`; returns (allowed, remaining_tokens, retry_after_s)."""
        ts, key = time.monotonic() if now is None else float(now), str(client_key or "unknown")
        with self._lock:
            entry = self._buckets.get(key)
            tokens = float(self.burst) if entry is None else min(float(self.burst), entry[0] + max(0.0, ts - entry[1]) * self.rps)
            allowed = tokens >= 1.0
            if allowed: tokens -= 1.0
            self._buckets[key] = (tokens, ts); self._buckets.move_to_end(key)
            while len(self._buckets) > self.max_clients: self._buckets.popitem(last=False)
            retry = 0.0 if allowed else round(max(0.001, (1.0 - tokens) / self.rps), 3)
            return allowed, round(tokens, 3), retry
