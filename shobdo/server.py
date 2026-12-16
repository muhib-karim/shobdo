"""Zero-dependency OpenAI-compatible local HTTP server (`shobdo serve`, 127.0.0.1 default, 25 MB hard cap)."""

from __future__ import annotations

import base64
import binascii
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import io
import ipaddress
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit
import wave

from shobdo._version import __model_schema_version__, __version__
from shobdo.api_docs_html import API_DOCS_CSP, render_api_docs_html
from shobdo.ear import (
    DEFAULT_KN3_LM_FILENAME,
    DEFAULT_LM_FILENAME,
    load_ear_lm,
)
from shobdo.hub import DEFAULT_CACHE_DIR, DEFAULT_REGISTRY_PATH, MAX_FILE_BYTES
from shobdo.kn_lm import ModifiedKneserNeyLM
from shobdo.openapi_spec import build_openapi_spec
from shobdo.pipeline import CalibratedRepairGuard, ShobdoPipeline
from shobdo.streaming_api import (
    TokenBucketRateLimiter,
    format_sse_event,
    resolve_request_id,
    split_bangla_sentences,
)
from shobdo.voice import encode_pcm16_wav_bytes
from shobdo_ear.lm_rescore import CompactBigramLM

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
MAX_REQUEST_BYTES = 25 * 1024 * 1024
MAX_CHUNK_LINE_BYTES = 4096
MAX_TRAILER_LINES = 64
MAX_MULTIPART_PARTS = 64
MAX_MULTIPART_PART_HEADERS = 64
MAX_MULTIPART_HEADER_BYTES = 65536
MAX_MULTIPART_BOUNDARY_LEN = 200
DEFAULT_METRICS_RING_SIZE = 1024

_KNOWN_ENDPOINTS = frozenset({
    "/docs",
    "/health",
    "/v1/health",
    "/v1/models",
    "/v1/metrics",
    "/v1/openapi.json",
    "/v1/billing/pricing",
    "/v1/billing/usage",
    "/v1/audio/speech",
    "/v1/audio/speech/stream",
    "/v1/audio/transcriptions",
    "/v1/audio/enhance",
    "/v1/audio/diarize",
    "/v1/audio/verify",
    "/v1/sense",
    "/v1/sense/stream",
    "/v1/ocr",
    "/v1/ocr/extract-document",
    "/v1/embeddings",
    "/v1/rag/index",
    "/v1/rag/query",
    "/v1/guard/scan",
    "/v1/guard/redact",
    "/v1/bridge/embed",
    "/v1/bridge/search",
    "/v1/pipeline/speech-to-speech",
    "/v1/pipeline/ocr-to-speech",
})

_BILLING_EXEMPT_GET_PATHS = frozenset({
    "/health",
    "/v1/health",
    "/v1/metrics",
    "/v1/openapi.json",
    "/docs",
    "/v1/billing/pricing",
})

_PATH_TO_BILLING_METRIC: dict[str, str] = {
    "/v1/audio/speech": "tts_1k_chars",
    "/v1/audio/speech/stream": "tts_1k_chars",
    "/v1/audio/transcriptions": "asr_audio_sec",
    "/v1/audio/enhance": "asr_audio_sec",
    "/v1/audio/diarize": "asr_audio_sec",
    "/v1/audio/verify": "asr_audio_sec",
    "/v1/sense": "sense_1k_tokens",
    "/v1/sense/stream": "sense_1k_tokens",
    "/v1/ocr": "ocr_pages",
    "/v1/ocr/extract-document": "doc_extractions",
    "/v1/embeddings": "embed_1k_tokens",
    "/v1/rag/index": "embed_1k_tokens",
    "/v1/rag/query": "rag_queries",
    "/v1/guard/scan": "guard_scans",
    "/v1/guard/redact": "guard_scans",
    "/v1/bridge/embed": "embed_1k_tokens",
    "/v1/bridge/search": "rag_queries",
    "/v1/pipeline/speech-to-speech": "asr_audio_sec",
    "/v1/pipeline/ocr-to-speech": "ocr_pages",
}

_TRANSCRIPTION_SINGLE_FIELDS = frozenset({
    "model",
    "language",
    "response_format",
    "nbest_lm",
    "lm_weight",
    "word_bonus",
    "beam_size",
    "sample_rate",
    "temperature",
    "prompt",
})

# Canonical shipped v1.0.0 modality -> (registry variants...) mapping.
_V1_MODALITY_SPECS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ("shobdo-voice", "voice", ("v2-lite-int8", "v2-pro-int8"), "any"),
    ("shobdo-sense", "sense", ("v2-pure-int8",), "all"),
    ("shobdo-ear", "ear", ("fc22-int8",), "all"),
    ("shobdo-read", "read", ("default",), "all"),
)

_REGISTRY_LOCK = threading.Lock()
_REGISTRY_CACHE: dict[str, Any] | None = None
_EAR_LM_CACHE_LOCK = threading.Lock()
_EAR_LM_CACHE: dict[tuple[str, int, int], tuple[CompactBigramLM | ModifiedKneserNeyLM, str]] = {}


def _is_loopback_host(host: str) -> bool:
    """Return True if host binds strictly to a loopback interface."""
    norm = (host or "").strip().lower()
    if not norm:
        return False
    if norm in ("localhost", "127.0.0.1", "::1"):
        return True
    cleaned = norm[1:-1] if norm.startswith("[") and norm.endswith("]") else norm
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _has_model_assets(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if (directory / "manifest.v2.json").is_file():
        return True
    return any(directory.glob("shobdo-*.onnx"))


def _resolve_models_dir(models_dir: Path | str | None = None) -> Path:
    """Resolve models directory from explicit path, web/models, or ModelHub cache."""
    if models_dir is not None:
        return Path(models_dir).expanduser().resolve()

    cwd_web = Path.cwd() / "web" / "models"
    if _has_model_assets(cwd_web):
        return cwd_web.resolve()

    repo_web = Path(__file__).resolve().parents[1] / "web" / "models"
    if _has_model_assets(repo_web):
        return repo_web.resolve()

    if _has_model_assets(DEFAULT_CACHE_DIR):
        return DEFAULT_CACHE_DIR.resolve()

    if repo_web.is_dir():
        return repo_web.resolve()
    return DEFAULT_CACHE_DIR.resolve()


def _load_registry() -> dict[str, Any]:
    global _REGISTRY_CACHE
    with _REGISTRY_LOCK:
        if _REGISTRY_CACHE is None:
            _REGISTRY_CACHE = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
        return _REGISTRY_CACHE


def _parse_json_object(body: bytes) -> dict[str, Any]:
    if not body:
        raise ValueError("Empty JSON request body")

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")

    parsed = json.loads(body.decode("utf-8"), parse_constant=_reject_constant)
    if not isinstance(parsed, dict):
        raise ValueError("JSON request body must be an object")
    return parsed


def _parse_finite_float(name: str, value: Any, *, min_value: float | None = None, max_value: float | None = None, strict_gt: float | None = None) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Field '{name}' must be a finite number, not bool")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"Field '{name}' must be finite, got {value!r}")
    if strict_gt is not None and not (out > strict_gt):
        raise ValueError(f"Field '{name}' must be > {strict_gt}, got {out}")
    if min_value is not None and out < min_value:
        raise ValueError(f"Field '{name}' must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"Field '{name}' must be <= {max_value}, got {out}")
    return out


def _parse_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Field '{name}' must be a positive integer, not bool")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"Field '{name}' must be an integer, got {value!r}")
        out = int(value)
    else:
        out = int(value)
    if out <= 0:
        raise ValueError(f"Field '{name}' must be > 0, got {out}")
    return out


def _parse_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Field '{name}' must be a boolean")
    return value


def _parse_form_bool(name: str, value: str) -> bool:
    norm = value.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Field '{name}' must be a boolean ('true'/'false' or '1'/'0'), got {value!r}")


@dataclass(frozen=True)
class MultipartPart:
    """Single RFC 7578 multipart/form-data part."""

    name: str
    body: bytes
    filename: str | None = None
    content_type: str | None = None


def _parse_header_params(header_value: str) -> tuple[str, dict[str, str]]:
    """Parse an RFC 7230/9110 header value with optional `; key=value` or quoted parameters."""
    if not header_value or not isinstance(header_value, str):
        raise ValueError("Missing header value")
    if "\r" in header_value or "\n" in header_value or "\x00" in header_value:
        raise ValueError("Invalid control character in header value")

    semi = header_value.find(";")
    if semi == -1:
        main = header_value.strip().lower()
        if not main:
            raise ValueError("Empty header media or disposition type")
        return main, {}

    main = header_value[:semi].strip().lower()
    if not main:
        raise ValueError("Empty header media or disposition type")

    params: dict[str, str] = {}
    rest = header_value[semi + 1 :]
    n = len(rest)
    i = 0
    while i < n:
        while i < n and rest[i] in " \t;":
            i += 1
        if i >= n:
            break
        eq = rest.find("=", i)
        if eq == -1:
            raise ValueError(f"Malformed header parameter in {header_value!r}")
        key = rest[i:eq].strip().lower()
        if not key or any(c in key for c in ' \t";='):
            raise ValueError(f"Invalid header parameter name {key!r}")
        i = eq + 1
        while i < n and rest[i] in " \t":
            i += 1
        if i >= n:
            raise ValueError(f"Missing value for header parameter {key!r}")
        if rest[i] == '"':
            i += 1
            chars: list[str] = []
            closed = False
            while i < n:
                ch = rest[i]
                if ch == "\\" and i + 1 < n:
                    chars.append(rest[i + 1])
                    i += 2
                    continue
                if ch == '"':
                    closed = True
                    i += 1
                    break
                chars.append(ch)
                i += 1
            if not closed:
                raise ValueError(f"Unterminated quoted value for header parameter {key!r}")
            val = "".join(chars)
            while i < n and rest[i] in " \t":
                i += 1
            if i < n and rest[i] != ";":
                raise ValueError(f"Unexpected trailing characters after quoted parameter {key!r}")
            if i < n and rest[i] == ";":
                i += 1
        else:
            end = rest.find(";", i)
            if end == -1:
                raw_val = rest[i:].strip()
                i = n
            else:
                raw_val = rest[i:end].strip()
                i = end + 1
            if '"' in raw_val:
                raise ValueError(f"Unexpected quote in unquoted parameter {key!r}")
            if " " in raw_val or "\t" in raw_val:
                raise ValueError(f"Invalid whitespace in unquoted parameter {key!r}")
            val = raw_val

        if key in params:
            raise ValueError(f"Duplicate header parameter {key!r}")
        params[key] = val

    return main, params


def _extract_multipart_boundary(content_type: str) -> bytes:
    media_type, params = _parse_header_params(content_type)
    if media_type != "multipart/form-data":
        raise ValueError(f"Expected 'multipart/form-data' Content-Type, got {media_type!r}")
    boundary = params.get("boundary", "")
    if not boundary:
        raise ValueError("Missing or empty 'boundary' in multipart/form-data Content-Type")
    if len(boundary) > MAX_MULTIPART_BOUNDARY_LEN:
        raise ValueError(f"Multipart boundary exceeds {MAX_MULTIPART_BOUNDARY_LEN} characters")
    if boundary.endswith(" ") or not boundary.strip():
        raise ValueError("Invalid multipart boundary whitespace")
    for ch in boundary:
        code = ord(ch)
        if code < 0x20 or code > 0x7E:
            raise ValueError("Multipart boundary must contain printable ASCII characters only")
    return boundary.encode("ascii")


def _find_multipart_boundary(
    body: bytes,
    delim: bytes,
    start: int,
    *,
    allow_at_start: bool,
) -> tuple[int, int, bool] | None:
    """Locate the next valid RFC 2046 boundary delimiter returning (content_end, next_pos, is_closing)."""
    n = len(body)
    dlen = len(delim)
    search = start
    while True:
        idx = body.find(delim, search)
        if idx == -1:
            return None
        if allow_at_start and idx == start:
            content_end = idx
        elif idx >= start + 2 and body[idx - 2 : idx] == b"\r\n":
            content_end = idx - 2
        elif idx >= start + 1 and body[idx - 1 : idx] == b"\n":
            content_end = idx - 1
        else:
            search = idx + 1
            continue

        after = idx + dlen
        if body[after : after + 2] == b"--":
            tail = after + 2
            while tail < n and body[tail : tail + 1] in (b" ", b"\t"):
                tail += 1
            if tail == n or body[tail : tail + 2] == b"\r\n" or body[tail : tail + 1] == b"\n":
                return content_end, tail, True
            search = idx + 1
            continue

        p = after
        while p < n and body[p : p + 1] in (b" ", b"\t"):
            p += 1
        if body[p : p + 2] == b"\r\n":
            return content_end, p + 2, False
        if body[p : p + 1] == b"\n":
            return content_end, p + 1, False
        search = idx + 1


def _parse_part_headers(body: bytes, pos: int) -> tuple[dict[str, str], int]:
    headers: dict[str, str] = {}
    start_pos = pos
    count = 0
    n = len(body)
    while pos < n:
        if pos - start_pos > MAX_MULTIPART_HEADER_BYTES:
            raise ValueError("Multipart part headers exceed maximum allowed size")
        nl = body.find(b"\n", pos)
        if nl == -1:
            raise ValueError("Malformed multipart/form-data: missing part header terminator")
        line = body[pos:nl]
        if line.endswith(b"\r"):
            line = line[:-1]
        pos = nl + 1
        if not line:
            return headers, pos
        count += 1
        if count > MAX_MULTIPART_PART_HEADERS:
            raise ValueError("Too many headers in multipart part")
        colon = line.find(b":")
        if colon <= 0:
            raise ValueError("Malformed header line in multipart part")
        key = line[:colon].decode("ascii").strip().lower()
        if not key or any(c in key for c in " \t\r\n"):
            raise ValueError("Invalid header name in multipart part")
        val = line[colon + 1 :].decode("utf-8").strip()
        headers[key] = val
    raise ValueError("Malformed multipart/form-data: unexpected EOF inside part headers")


def parse_multipart_form_data(content_type: str, body: bytes) -> list[MultipartPart]:
    """Parse an RFC 7578 multipart/form-data request body with pure Python stdlib (no `cgi`)."""
    boundary = _extract_multipart_boundary(content_type)
    if not body:
        raise ValueError("Empty multipart/form-data body")

    delim = b"--" + boundary
    first = _find_multipart_boundary(body, delim, 0, allow_at_start=True)
    if first is None:
        raise ValueError("Malformed multipart/form-data: opening boundary not found")
    _, pos, is_closing = first
    if is_closing:
        return []

    parts: list[MultipartPart] = []
    while True:
        if len(parts) >= MAX_MULTIPART_PARTS:
            raise ValueError(f"Multipart payload exceeds maximum of {MAX_MULTIPART_PARTS} parts")
        headers, body_start = _parse_part_headers(body, pos)
        disp_raw = headers.get("content-disposition")
        if not disp_raw:
            raise ValueError("Malformed multipart/form-data: part missing Content-Disposition header")
        disp_type, disp_params = _parse_header_params(disp_raw)
        if disp_type != "form-data":
            raise ValueError(f"Unsupported multipart Content-Disposition {disp_type!r}; expected 'form-data'")
        name = disp_params.get("name", "")
        if not name:
            raise ValueError("Malformed multipart/form-data: part missing 'name' parameter")
        filename: str | None = disp_params.get("filename")
        if filename is None and "filename*" in disp_params:
            ext_val = disp_params["filename*"]
            ext_parts = ext_val.split("'", 2)
            filename = unquote(ext_parts[2]) if len(ext_parts) == 3 else unquote(ext_val)

        cte = headers.get("content-transfer-encoding", "").strip().lower()
        if cte and cte not in ("binary", "8bit", "7bit"):
            raise ValueError(f"Unsupported Content-Transfer-Encoding {cte!r} in multipart part {name!r}")

        nxt = _find_multipart_boundary(body, delim, body_start, allow_at_start=False)
        if nxt is None:
            raise ValueError("Malformed multipart/form-data: missing closing boundary")
        content_end, next_pos, is_closing = nxt
        parts.append(
            MultipartPart(
                name=name,
                body=body[body_start:content_end],
                filename=filename,
                content_type=headers.get("content-type"),
            )
        )
        if is_closing:
            break
        pos = next_pos

    return parts


def _callable_accepts_param(fn: Any, param_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return param_name in sig.parameters


def _callable_accepts_kwarg(fn: Any, param_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if param_name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _classify_ear_lm_obj(lm_obj: Any) -> str:
    """Classify a loaded Ear LM object as 'kn3', 'bigram', or 'none'."""
    if lm_obj is None:
        return "none"
    if isinstance(lm_obj, ModifiedKneserNeyLM) or hasattr(lm_obj, "trigrams") or hasattr(lm_obj, "char_ngrams"):
        return "kn3"
    if isinstance(lm_obj, CompactBigramLM) or hasattr(lm_obj, "bigrams"):
        return "bigram"
    return "none"


def _load_and_classify_ear_lm(path: Path) -> tuple[CompactBigramLM | ModifiedKneserNeyLM, str]:
    """Load an Ear LM artifact via `shobdo.ear.load_ear_lm` using a thread-safe mtime/size cache."""
    resolved = path.expanduser().resolve()
    st = resolved.stat()
    key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    with _EAR_LM_CACHE_LOCK:
        cached = _EAR_LM_CACHE.get(key)
        if cached is not None:
            return cached
    lm_obj = load_ear_lm(resolved)
    kind = _classify_ear_lm_obj(lm_obj)
    with _EAR_LM_CACHE_LOCK:
        if len(_EAR_LM_CACHE) >= 16:
            _EAR_LM_CACHE.pop(next(iter(_EAR_LM_CACHE)))
        _EAR_LM_CACHE[key] = (lm_obj, kind)
    return lm_obj, kind


def _discover_ear_lm_path(
    ear: Any,
    resolved_models_dir: Path,
    *,
    has_explicit_models_dir: bool,
) -> Path | None:
    """Auto-discover Ear LM artifact, preferring shobdo-ear-kn3-lm.json.gz over shobdo-ear-lm-v1.json."""
    explicit_lm = getattr(ear, "lm_path", None)
    if explicit_lm is not None:
        raw = Path(explicit_lm).expanduser()
        if raw.is_dir():
            for fname in (DEFAULT_KN3_LM_FILENAME, DEFAULT_LM_FILENAME):
                cand = raw / fname
                if cand.is_file():
                    return cand.resolve()
            return None
        return raw.resolve() if raw.is_file() else None

    if has_explicit_models_dir:
        search_dir: Path | None = resolved_models_dir
    else:
        ear_models_dir = getattr(ear, "models_dir", None)
        if ear_models_dir is not None:
            search_dir = Path(ear_models_dir).expanduser().resolve()
        else:
            ear_model_path = getattr(ear, "model_path", None)
            if ear_model_path is not None:
                search_dir = Path(ear_model_path).expanduser().resolve().parent
            else:
                search_dir = resolved_models_dir

    if search_dir is not None and search_dir.is_dir():
        for fname in (DEFAULT_KN3_LM_FILENAME, DEFAULT_LM_FILENAME):
            cand = search_dir / fname
            if cand.is_file():
                return cand.resolve()
    return None


def _resolve_ear_lm_header(
    ear: Any,
    details: dict[str, Any] | None,
    *,
    nbest_lm_requested: bool | None,
    discovered_kind: str,
) -> str:
    """Determine the X-Shobdo-Ear-Lm response header value ('kn3', 'bigram', or 'none')."""
    if nbest_lm_requested is False:
        return "none"
    if isinstance(details, dict):
        used_path = details.get("lm_path")
        if used_path:
            p = Path(str(used_path))
            if p.is_file():
                try:
                    _, kind = _load_and_classify_ear_lm(p)
                    if kind != "none":
                        return kind
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
            if p.name.endswith(".gz") or "kn3" in p.name.lower():
                return "kn3"
            return "bigram"
        if details.get("lm_rescored") is False and discovered_kind == "none":
            return "none"
    if discovered_kind != "none":
        return discovered_kind
    ear_lm = getattr(ear, "lm", None)
    if ear_lm is not None and (nbest_lm_requested is True or getattr(ear, "nbest_lm", False)):
        return _classify_ear_lm_obj(ear_lm)
    return "none"


def _build_sense_act_headers(sense: Any, mode: str) -> dict[str, str]:
    """Compute non-breaking EXP-INTERP-002 Sense ACT observability headers."""
    from shobdo import SENSE_ACT_EXIT_LOOP

    last_tel = getattr(sense, "last_telemetry", None)
    enc_loops: int | None = None
    rec_loop: int | None = None
    saved_pct: float | None = None

    if isinstance(last_tel, dict) and last_tel.get("mode") in (None, mode):
        raw_loops = last_tel.get("enc_loops")
        if raw_loops is not None and not isinstance(raw_loops, bool):
            try:
                val = int(raw_loops)
                if val >= 1:
                    enc_loops = val
            except (TypeError, ValueError):
                pass
        raw_rec = last_tel.get("recommended_exit_loop")
        if raw_rec is not None and not isinstance(raw_rec, bool):
            try:
                val = int(raw_rec)
                if val >= 1:
                    rec_loop = val
            except (TypeError, ValueError):
                pass
        raw_saved = last_tel.get("estimated_flops_saved_pct")
        if raw_saved is not None and not isinstance(raw_saved, bool):
            try:
                fval = float(raw_saved)
                if math.isfinite(fval) and fval >= 0.0:
                    saved_pct = fval
            except (TypeError, ValueError):
                pass

    if enc_loops is None:
        meta = getattr(sense, "meta", None)
        cfg = meta.get("config") if isinstance(meta, dict) else None
        raw_cfg_loops = cfg.get("enc_loops") if isinstance(cfg, dict) else getattr(sense, "enc_loops", None)
        if raw_cfg_loops is not None and not isinstance(raw_cfg_loops, bool):
            try:
                val = int(raw_cfg_loops)
                if val >= 1:
                    enc_loops = val
            except (TypeError, ValueError):
                pass
        if enc_loops is None:
            enc_loops = 4

    if rec_loop is None:
        rec_loop = min(enc_loops, int(SENSE_ACT_EXIT_LOOP.get(str(mode), enc_loops)))
    else:
        rec_loop = min(enc_loops, rec_loop)

    if saved_pct is None:
        saved_pct = round(max(0.0, (enc_loops - rec_loop) / float(enc_loops)) * 100.0, 1)

    return {
        "X-Shobdo-Enc-Loops": str(enc_loops),
        "X-Shobdo-Act-Recommended-Loop": str(rec_loop),
        "X-Shobdo-Act-Flops-Saved-Pct": f"{saved_pct:.1f}",
    }


def _probe_wav_duration_s(audio_bytes: bytes) -> float:
    if len(audio_bytes) < 44 or audio_bytes[:4] != b"RIFF":
        return 0.0
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            if sr > 0 and n_frames >= 0:
                return float(n_frames) / float(sr)
    except (wave.Error, EOFError, ValueError, OSError):
        return 0.0
    return 0.0


def _decode_base64_payload(raw_b64: Any, field_name: str) -> bytes:
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise ValueError(f"Missing non-empty '{field_name}' base64 string")
    try:
        decoded = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 in '{field_name}': {exc}") from exc
    if not decoded:
        raise ValueError(f"Decoded '{field_name}' payload is empty")
    if len(decoded) > MAX_REQUEST_BYTES:
        raise ValueError(f"Decoded '{field_name}' payload exceeds {MAX_REQUEST_BYTES} bytes limit")
    return decoded


def _percentile_sorted(sorted_vals: list[float], pct: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    idx = (n - 1) * (float(pct) / 100.0)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _prom_escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


class ServerMetrics:
    """Thread-safe in-memory ring-buffer metrics collector for Shobdo HTTP serving."""

    def __init__(self, ring_size: int = DEFAULT_METRICS_RING_SIZE, started_at: float | None = None) -> None:
        if int(ring_size) < 1:
            raise ValueError(f"ring_size must be >= 1, got {ring_size!r}")
        self.ring_size = int(ring_size)
        self._started_at = time.monotonic() if started_at is None else float(started_at)
        self._lock = threading.Lock()
        self._total_requests = 0
        self._total_errors = 0
        self._endpoints: dict[str, dict[str, Any]] = {}

    @staticmethod
    def normalize_endpoint(path: str) -> str:
        clean = (path or "/").split("?", 1)[0]
        return clean if clean in _KNOWN_ENDPOINTS else "/unmatched"

    def uptime_s(self) -> float:
        return round(max(0.0, time.monotonic() - self._started_at), 3)

    def record(self, endpoint: str, status: int, latency_ms: float) -> None:
        key = self.normalize_endpoint(endpoint)
        code = int(status)
        lat = float(latency_ms)
        if not math.isfinite(lat) or lat < 0.0:
            lat = 0.0
        is_error = code >= 400
        with self._lock:
            self._total_requests += 1
            if is_error:
                self._total_errors += 1
            bucket = self._endpoints.get(key)
            if bucket is None:
                bucket = {
                    "requests": 0,
                    "errors": 0,
                    "status_codes": {},
                    "latencies_ms": deque(maxlen=self.ring_size),
                    "latency_sum_ms": 0.0,
                }
                self._endpoints[key] = bucket
            bucket["requests"] += 1
            if is_error:
                bucket["errors"] += 1
            sc = bucket["status_codes"]
            sc[code] = sc.get(code, 0) + 1
            bucket["latencies_ms"].append(lat)
            bucket["latency_sum_ms"] += lat

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            total_requests = self._total_requests
            total_errors = self._total_errors
            endpoints_out: dict[str, dict[str, Any]] = {}
            for ep in sorted(self._endpoints):
                b = self._endpoints[ep]
                vals = sorted(b["latencies_ms"])
                n = len(vals)
                if n > 0:
                    mean_v = sum(vals) / float(n)
                    lat_stats = {
                        "count": n,
                        "mean": round(mean_v, 3),
                        "min": round(vals[0], 3),
                        "max": round(vals[-1], 3),
                        "p50": round(_percentile_sorted(vals, 50.0), 3),
                        "p95": round(_percentile_sorted(vals, 95.0), 3),
                        "p99": round(_percentile_sorted(vals, 99.0), 3),
                    }
                else:
                    lat_stats = {
                        "count": 0,
                        "mean": 0.0,
                        "min": 0.0,
                        "max": 0.0,
                        "p50": 0.0,
                        "p95": 0.0,
                        "p99": 0.0,
                    }
                endpoints_out[ep] = {
                    "requests": int(b["requests"]),
                    "errors": int(b["errors"]),
                    "status_codes": {str(k): int(v) for k, v in sorted(b["status_codes"].items())},
                    "latency_sum_ms": round(float(b["latency_sum_ms"]), 3),
                    "latency_ms": lat_stats,
                }

        return {
            "status": "ok",
            "version": __version__,
            "schema_version": __model_schema_version__,
            "uptime_s": self.uptime_s(),
            "ring_size": self.ring_size,
            "total_requests": total_requests,
            "total_errors": total_errors,
            "endpoints": endpoints_out,
        }

    def to_prometheus(self) -> str:
        snap = self.snapshot()
        lines: list[str] = [
            "# HELP shobdo_server_info Shobdo HTTP server version metadata.",
            "# TYPE shobdo_server_info gauge",
            (
                f'shobdo_server_info{{version="{_prom_escape_label(__version__)}",'
                f'schema_version="{_prom_escape_label(__model_schema_version__)}"}} 1'
            ),
            "# HELP shobdo_server_uptime_seconds Seconds since the Shobdo HTTP server started.",
            "# TYPE shobdo_server_uptime_seconds gauge",
            f"shobdo_server_uptime_seconds {snap['uptime_s']:.3f}",
            "# HELP shobdo_http_requests_total Total HTTP requests processed per endpoint.",
            "# TYPE shobdo_http_requests_total counter",
        ]
        endpoints = snap["endpoints"]
        for ep, rec in endpoints.items():
            ep_esc = _prom_escape_label(ep)
            lines.append(f'shobdo_http_requests_total{{endpoint="{ep_esc}"}} {rec["requests"]}')

        lines.extend([
            "# HELP shobdo_http_errors_total Total HTTP error responses (status >= 400) per endpoint.",
            "# TYPE shobdo_http_errors_total counter",
        ])
        for ep, rec in endpoints.items():
            ep_esc = _prom_escape_label(ep)
            lines.append(f'shobdo_http_errors_total{{endpoint="{ep_esc}"}} {rec["errors"]}')

        lines.extend([
            "# HELP shobdo_http_responses_total Total HTTP responses by endpoint and status code.",
            "# TYPE shobdo_http_responses_total counter",
        ])
        for ep, rec in endpoints.items():
            ep_esc = _prom_escape_label(ep)
            for code, cnt in rec["status_codes"].items():
                lines.append(
                    f'shobdo_http_responses_total{{endpoint="{ep_esc}",status="{_prom_escape_label(code)}"}} {cnt}'
                )

        lines.extend([
            "# HELP shobdo_http_request_duration_ms Request latency quantiles in milliseconds (ring buffer).",
            "# TYPE shobdo_http_request_duration_ms summary",
        ])
        for ep, rec in endpoints.items():
            ep_esc = _prom_escape_label(ep)
            lat = rec["latency_ms"]
            lines.append(f'shobdo_http_request_duration_ms{{endpoint="{ep_esc}",quantile="0.5"}} {lat["p50"]:.3f}')
            lines.append(f'shobdo_http_request_duration_ms{{endpoint="{ep_esc}",quantile="0.95"}} {lat["p95"]:.3f}')
            lines.append(f'shobdo_http_request_duration_ms{{endpoint="{ep_esc}",quantile="0.99"}} {lat["p99"]:.3f}')
            lines.append(f'shobdo_http_request_duration_ms_sum{{endpoint="{ep_esc}"}} {rec["latency_sum_ms"]:.3f}')
            lines.append(f'shobdo_http_request_duration_ms_count{{endpoint="{ep_esc}"}} {rec["requests"]}')

        return "\n".join(lines) + "\n"


@dataclass
class ShobdoBackend:
    voice: Any = None
    sense: Any = None
    ear: Any = None
    read: Any = None
    models_dir: Path | str | None = None
    embed: Any = None
    guard: Any = None
    rag: Any = None
    doc_intel: Any = None
    clear: Any = None
    echo: Any = None
    bridge: Any = None

    def loaded_modalities(self) -> list[str]:
        return [
            name
            for name, eng in (
                ("voice", self.voice),
                ("sense", self.sense),
                ("ear", self.ear),
                ("read", self.read),
            )
            if eng is not None
        ]


def _inspect_v1_models_catalog(backend: ShobdoBackend, models_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, str]:
    """Build OpenAI-compatible modality list + all shipped v1.0.0 ONNX shard records from registry.v2.json & models_dir."""
    registry = _load_registry()
    release_tag = str(registry.get("release_tag", "v1.0.0"))
    max_file_bytes = int(registry.get("max_file_bytes", MAX_FILE_BYTES))
    families = registry.get("families", {})

    ready_map = {
        "voice": backend.voice is not None,
        "sense": backend.sense is not None,
        "ear": backend.ear is not None,
        "read": backend.read is not None,
    }

    modalities_data: list[dict[str, Any]] = []
    all_artifacts: list[dict[str, Any]] = []
    seen_files: set[str] = set()

    for model_id, family, variants, disk_policy in _V1_MODALITY_SPECS:
        fam_entries = families.get(family, {})
        mod_artifacts: list[dict[str, Any]] = []

        for variant in variants:
            entry = fam_entries.get(variant, {})
            for fobj in entry.get("files", []):
                fname = str(fobj.get("file", ""))
                if not fname.endswith(".onnx") or fname in seen_files:
                    continue
                seen_files.add(fname)
                fpath = models_dir / fname
                on_disk = fpath.is_file()
                expected_bytes = int(fobj.get("bytes", 0))
                actual_bytes = int(fpath.stat().st_size) if on_disk else None
                eff_bytes = actual_bytes if actual_bytes is not None else expected_bytes
                artifact_rec = {
                    "id": fname[:-5] if fname.endswith(".onnx") else fname,
                    "object": "model_artifact",
                    "owned_by": "shobdo",
                    "family": family,
                    "variant": variant,
                    "file": fname,
                    "sha256": str(fobj.get("sha256", "")).strip().lower(),
                    "bytes": eff_bytes,
                    "expected_bytes": expected_bytes,
                    "on_disk": on_disk,
                    "under_30mb": 0 < eff_bytes < max_file_bytes,
                    "conv_integer_nodes": 0,
                    "matmul_nbits_nodes": 0,
                    "ready": bool(ready_map[family]),
                }
                mod_artifacts.append(artifact_rec)
                all_artifacts.append(artifact_rec)

        primary = mod_artifacts[0] if mod_artifacts else None
        if disk_policy == "any":
            mod_on_disk = any(a["on_disk"] for a in mod_artifacts)
        else:
            mod_on_disk = bool(mod_artifacts) and all(a["on_disk"] for a in mod_artifacts)

        mod_under_30mb = bool(mod_artifacts) and all(a["under_30mb"] for a in mod_artifacts)
        mod_entry = {
            "id": model_id,
            "object": "model",
            "owned_by": "shobdo",
            "family": family,
            "variant": primary["variant"] if primary is not None else variants[0],
            "file": primary["file"] if primary is not None else None,
            "sha256": primary["sha256"] if primary is not None else "",
            "bytes": int(primary["bytes"]) if primary is not None else 0,
            "total_bytes": sum(int(a["bytes"]) for a in mod_artifacts),
            "ready": bool(ready_map[family]),
            "on_disk": mod_on_disk,
            "under_30mb": mod_under_30mb,
            "conv_integer_nodes": 0,
            "matmul_nbits_nodes": 0,
            "artifacts": mod_artifacts,
        }
        modalities_data.append(mod_entry)

    return modalities_data, all_artifacts, max_file_bytes, release_tag


def _make_handler(
    backend: ShobdoBackend,
    *,
    host: str = DEFAULT_HOST,
    models_dir: Path | str | None = None,
    metrics: ServerMetrics | None = None,
    rate_limiter: TokenBucketRateLimiter | None = None,
    billing: Any | None = None,
    require_api_key: bool = False,
):
    explicit_models_dir = models_dir if models_dir is not None else backend.models_dir
    resolved_models_dir = _resolve_models_dir(explicit_models_dir)
    has_explicit_models_dir = explicit_models_dir is not None
    loopback_only = _is_loopback_host(host)
    server_metrics = metrics if metrics is not None else ServerMetrics()
    ext_lock = threading.RLock()
    ext_cache: dict[str, Any] = {}

    def _get_billing():
        if billing is not None:
            return billing
        with ext_lock:
            if "billing" not in ext_cache:
                from shobdo.billing import BillingManager

                ext_cache["billing"] = BillingManager(":memory:")
            return ext_cache["billing"]

    def _get_embed():
        if getattr(backend, "embed", None) is not None:
            return backend.embed
        with ext_lock:
            if "embed" not in ext_cache:
                from shobdo_embed import EmbedONNX

                ext_cache["embed"] = EmbedONNX(models_dir=resolved_models_dir)
            return ext_cache["embed"]

    def _get_guard():
        if getattr(backend, "guard", None) is not None:
            return backend.guard
        with ext_lock:
            if "guard" not in ext_cache:
                from shobdo_guard import GuardONNX

                ext_cache["guard"] = GuardONNX(models_dir=resolved_models_dir)
            return ext_cache["guard"]

    def _get_rag():
        if getattr(backend, "rag", None) is not None:
            return backend.rag
        with ext_lock:
            if "rag" not in ext_cache:
                from shobdo.rag import ShobdoRAGIndex

                ext_cache["rag"] = ShobdoRAGIndex(embedder=_get_embed())
            return ext_cache["rag"]

    def _get_doc_intel():
        if getattr(backend, "doc_intel", None) is not None:
            return backend.doc_intel
        with ext_lock:
            if "doc_intel" not in ext_cache:
                from shobdo.doc_intel import ShobdoDocumentIntelligence

                ext_cache["doc_intel"] = ShobdoDocumentIntelligence(
                    read=backend.read,
                    sense=backend.sense,
                    guard=_get_guard(),
                    models_dir=resolved_models_dir,
                )
            return ext_cache["doc_intel"]

    def _get_clear():
        if getattr(backend, "clear", None) is not None:
            return backend.clear
        with ext_lock:
            if "clear" not in ext_cache:
                from shobdo.clear import ClearONNX

                ext_cache["clear"] = ClearONNX(model_path=resolved_models_dir)
            return ext_cache["clear"]

    def _get_echo():
        if getattr(backend, "echo", None) is not None:
            return backend.echo
        with ext_lock:
            if "echo" not in ext_cache:
                from shobdo.echo import EchoONNX

                ext_cache["echo"] = EchoONNX(model_path=resolved_models_dir)
            return ext_cache["echo"]

    def _get_bridge():
        if getattr(backend, "bridge", None) is not None:
            return backend.bridge
        with ext_lock:
            if "bridge" not in ext_cache:
                from shobdo.bridge import BridgeONNX

                ext_cache["bridge"] = BridgeONNX(models_dir=resolved_models_dir)
            return ext_cache["bridge"]

    def _decode_audio_payload_pcm(audio_bytes: bytes, *, fallback_sr: int = 16000) -> tuple[list[float], int]:
        from shobdo.ear import _decode_audio_input

        samples, sr = _decode_audio_input(audio_bytes)
        if not samples:
            raise ValueError("Invalid or empty PCM16 WAV audio payload")
        return samples, int(sr or fallback_sr)

    def _encode_bridge_item(eng: Any, modality: str, item: dict[str, Any], *, dim: int, sample_rate: int = 16000) -> list[float]:
        mod = str(modality).strip().lower()
        if mod == "text":
            txt = str(item.get("text", "")).strip()
            if not txt:
                raise ValueError("Missing non-empty 'text' for bridge text encoding")
            return eng.encode_text([txt], dim=dim)[0]
        if mod == "audio":
            audio_b = _decode_base64_payload(item.get("audio_b64"), "audio_b64")
            pcm, sr = _decode_audio_payload_pcm(audio_b, fallback_sr=int(item.get("sample_rate", sample_rate)))
            return eng.encode_audio([pcm], sample_rate=sr, dim=dim)[0]
        if mod == "image":
            img_b = _decode_base64_payload(item.get("image_b64"), "image_b64")
            try:
                from PIL import Image

                with Image.open(io.BytesIO(img_b)) as im:
                    return eng.encode_image([im], dim=dim)[0]
            except Exception:
                grid = [[float(b) / 255.0 for b in img_b[:24]] or [0.0] * 24] * 24
                return eng.encode_image([grid], dim=dim)[0]
        raise ValueError(f"Unsupported bridge modality {modality!r}; expected 'text', 'audio', or 'image'")

    class _ShobdoHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _client_key(self) -> str:
            addr = getattr(self, "client_address", None)
            if isinstance(addr, tuple) and addr:
                return str(addr[0])
            return "local"

        def _record_metrics_once(self, path: str | None = None) -> None:
            if getattr(self, "_metrics_recorded", False):
                return
            self._metrics_recorded = True
            target_path = path if path is not None else getattr(self, "_request_path", "/")
            t0 = getattr(self, "_request_t0", None)
            elapsed_ms = ((time.perf_counter() - t0) * 1000.0) if isinstance(t0, float) else 0.0
            server_metrics.record(target_path, getattr(self, "_last_status", 500), elapsed_ms)

        def _bearer_token(self) -> str | None:
            auth = (self.headers.get("Authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                tok = auth[7:].strip()
                return tok or None
            x_key = (self.headers.get("X-API-Key") or "").strip()
            return x_key or None

        def _check_billing_auth(self, path: str) -> bool:
            if path in _BILLING_EXEMPT_GET_PATHS:
                return True
            tok = self._bearer_token()
            if not require_api_key and (billing is None or tok is None):
                return True
            bm = _get_billing()
            if not tok:
                self._send_json(401, {"error": "Missing Bearer API key"})
                return False
            metric = _PATH_TO_BILLING_METRIC.get(path)
            if metric is None:
                vr = bm.verify_key(tok)
                if not vr.get("valid"):
                    self._send_json(int(vr.get("status_code", 401)), {"error": vr.get("reason", "invalid_api_key")})
                    return False
                self._auth_tenant_id = vr["tenant_id"]
                return True
            res = bm.authorize_request(
                tok,
                metric,
                1.0,
                record=True,
                request_id=getattr(self, "_request_id", None),
            )
            if res.get("allowed"):
                self._auth_tenant_id = res["tenant_id"]
                return True
            st = int(res.get("status_code", 401))
            extra: dict[str, str] = {}
            if st == 429 and res.get("retry_after_s") is not None:
                extra["Retry-After"] = f"{float(res['retry_after_s']):.3f}"
            self._send_json(st, {"error": res.get("error", "unauthorized"), "details": res}, extra_headers=extra or None)
            return False

        def _check_rate_limit(self) -> bool:
            if rate_limiter is None:
                return True
            allowed, remaining, retry_after = rate_limiter.allow(self._client_key())
            self._rate_remaining = remaining
            if allowed:
                return True
            raw = json.dumps(
                {
                    "error": "Rate limit exceeded",
                    "retry_after_s": retry_after,
                    "request_id": getattr(self, "_request_id", ""),
                },
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
            self._send_bytes(
                429,
                raw,
                "application/json; charset=utf-8",
                extra_headers={
                    "Retry-After": f"{retry_after:.3f}",
                    "X-RateLimit-Remaining": f"{remaining:.3f}",
                },
            )
            return False

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            content_type: str,
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self._last_status = int(status)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Shobdo-Version", __version__)
            req_id = getattr(self, "_request_id", None)
            if req_id:
                self.send_header("X-Request-ID", req_id)
            if getattr(self, "_rate_remaining", None) is not None and status != 429:
                self.send_header("X-RateLimit-Remaining", f"{self._rate_remaining:.3f}")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            if self.close_connection:
                self.send_header("Connection", "close")
            self._record_metrics_once()
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _start_sse(self, *, extra_headers: dict[str, str] | None = None) -> None:
            self._last_status = 200
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Shobdo-Version", __version__)
            req_id = getattr(self, "_request_id", None)
            if req_id:
                self.send_header("X-Request-ID", req_id)
            if getattr(self, "_rate_remaining", None) is not None:
                self.send_header("X-RateLimit-Remaining", f"{self._rate_remaining:.3f}")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.send_header("Connection", "close")
            self.end_headers()

        def _write_sse(self, event: str, data: dict[str, Any], *, event_id: str | None = None) -> bool:
            frame = format_sse_event(event, data, event_id=event_id)
            try:
                self.wfile.write(frame)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        def _send_json(
            self,
            status: int,
            payload: dict[str, Any],
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8", extra_headers=extra_headers)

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

        def _handle_get(self, path: str, query: str) -> None:
            if path == "/health":
                self._send_json(200, {"status": "ok", "version": __version__, "schema_version": __model_schema_version__})
                return

            if path == "/v1/health":
                _, artifacts, _, _ = _inspect_v1_models_catalog(backend, resolved_models_dir)
                available_count = sum(1 for a in artifacts if a["on_disk"])
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "version": __version__,
                        "schema_version": __model_schema_version__,
                        "uptime_s": server_metrics.uptime_s(),
                        "models_dir": str(resolved_models_dir),
                        "loaded_modalities": backend.loaded_modalities(),
                        "available_artifacts": available_count,
                        "total_shipped_artifacts": len(artifacts),
                        "loopback_only": loopback_only,
                    },
                )
                return

            if path == "/v1/models":
                modalities_data, all_artifacts, max_file_bytes, release_tag = _inspect_v1_models_catalog(
                    backend, resolved_models_dir
                )
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "release_tag": release_tag,
                        "models_dir": str(resolved_models_dir),
                        "max_file_bytes": max_file_bytes,
                        "data": modalities_data,
                        "artifacts": all_artifacts,
                    },
                )
                return

            if path == "/v1/metrics":
                qs = parse_qs(query, keep_blank_values=False)
                fmt = (qs.get("format", ["json"])[0] or "json").strip().lower()
                if fmt == "prometheus":
                    prom_body = server_metrics.to_prometheus().encode("utf-8")
                    self._send_bytes(200, prom_body, "text/plain; version=0.0.4; charset=utf-8")
                    return
                if fmt == "json":
                    self._send_json(200, server_metrics.snapshot())
                    return
                self._send_json(400, {"error": f"Unsupported metrics format {fmt!r}; expected 'json' or 'prometheus'"})
                return

            if path == "/v1/openapi.json":
                self._send_json(200, build_openapi_spec())
                return

            if path == "/docs":
                html_bytes = render_api_docs_html().encode("utf-8")
                self._send_bytes(
                    200,
                    html_bytes,
                    "text/html; charset=utf-8",
                    extra_headers={
                        "Content-Security-Policy": API_DOCS_CSP,
                        "X-Content-Type-Options": "nosniff",
                    },
                )
                return

            if path == "/v1/billing/pricing":
                from shobdo.billing import BDT_PER_USD, PLAN_TIERS

                self._send_json(
                    200,
                    {
                        "object": "pricing_catalog",
                        "bdt_per_usd": BDT_PER_USD,
                        "tiers": PLAN_TIERS,
                    },
                )
                return

            if path == "/v1/billing/usage":
                qs = parse_qs(query, keep_blank_values=False)
                tenant_id = (qs.get("tenant_id", [""])[0] or getattr(self, "_auth_tenant_id", "") or "").strip()
                month = (qs.get("month", [None])[0] or None)
                bm = _get_billing()
                if not tenant_id:
                    tok = self._bearer_token()
                    if tok:
                        vr = bm.verify_key(tok)
                        if not vr.get("valid"):
                            self._send_json(401, {"error": vr.get("reason", "invalid_api_key")})
                            return
                        tenant_id = str(vr["tenant_id"])
                if not tenant_id:
                    self._send_json(400, {"error": "Missing 'tenant_id' query parameter or Bearer API key"})
                    return
                try:
                    summary = bm.get_usage_summary(tenant_id, month=month)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, summary)
                return

            self._send_json(404, {"error": f"Unknown route: {path}"})

        def _handle_speech_to_speech(self, body: bytes) -> None:
            ctype = (self.headers.get("Content-Type") or "").lower()
            is_raw_audio = ("audio/" in ctype) or ("application/octet-stream" in ctype)

            sample_rate = 16000
            sense_mode: str | None = "<mix>"
            voice = "female"
            speed = 1.0
            use_repair_guard = True
            response_format = "json"

            if is_raw_audio:
                if not body:
                    self._send_json(400, {"error": "Empty audio payload"})
                    return
                audio_bytes = body
            else:
                req = _parse_json_object(body)
                audio_bytes = _decode_base64_payload(req.get("audio_b64"), "audio_b64")
                if "sample_rate" in req and req["sample_rate"] is not None:
                    sample_rate = _parse_positive_int("sample_rate", req["sample_rate"])
                if "sense_mode" in req:
                    raw_mode = req["sense_mode"]
                    if raw_mode is None:
                        sense_mode = None
                    elif isinstance(raw_mode, str) and raw_mode.strip():
                        sense_mode = raw_mode.strip()
                    else:
                        raise ValueError("Field 'sense_mode' must be a non-empty string or null")
                if "voice" in req and req["voice"] is not None:
                    if not isinstance(req["voice"], str) or not req["voice"].strip():
                        raise ValueError("Field 'voice' must be a non-empty string")
                    voice = req["voice"].strip()
                if "speed" in req and req["speed"] is not None:
                    speed = _parse_finite_float("speed", req["speed"], strict_gt=0.0)
                if "use_repair_guard" in req and req["use_repair_guard"] is not None:
                    use_repair_guard = _parse_bool("use_repair_guard", req["use_repair_guard"])
                if "response_format" in req and req["response_format"] is not None:
                    response_format = str(req["response_format"]).strip().lower()
                    if response_format not in ("json", "wav"):
                        raise ValueError("Field 'response_format' must be 'json' or 'wav'")

            missing = [name for name, eng in (("ear", backend.ear), ("voice", backend.voice)) if eng is None]
            if missing:
                self._send_json(
                    503,
                    {
                        "error": f"Speech-to-speech pipeline unavailable: missing loaded engine(s): {', '.join(missing)}",
                        "missing_engines": missing,
                    },
                )
                return

            guard = CalibratedRepairGuard.for_asr() if use_repair_guard else None
            pipeline = ShobdoPipeline(
                voice=backend.voice,
                sense=backend.sense,
                ear=backend.ear,
                repair_guard=guard,
            )
            res = pipeline.speech_to_speech(
                audio_bytes,
                sample_rate=sample_rate,
                sense_mode=sense_mode,
                voice=voice,
                speed=speed,
            )
            sr = int(res["sample_rate"])
            pcm = res.get("audio") or []
            wav_bytes = encode_pcm16_wav_bytes(pcm, sample_rate=sr) if len(pcm) > 0 else b""
            if response_format == "wav":
                self._send_bytes(200, wav_bytes if wav_bytes else encode_pcm16_wav_bytes([], sample_rate=sr), "audio/wav")
                return

            payload: dict[str, Any] = {
                "ear_text": str(res.get("ear_text", "")),
                "sense_text": str(res.get("sense_text", "")),
                "sample_rate": sr,
                "audio_wav_b64": base64.b64encode(wav_bytes).decode("ascii") if wav_bytes else "",
                "audio_bytes": len(wav_bytes),
                "sense_loaded": backend.sense is not None,
            }
            if "repair_decision" in res:
                payload["repair_decision"] = res["repair_decision"]
            self._send_json(200, payload)

        def _handle_ocr_to_speech(self, body: bytes) -> None:
            ctype = (self.headers.get("Content-Type") or "").lower()
            is_raw_image = ("image/" in ctype) or ("application/octet-stream" in ctype)

            sense_mode: str | None = "<fix>"
            conf_threshold = 0.92
            voice = "female"
            speed = 1.0
            force_sense = False
            use_repair_guard = True
            response_format = "json"

            if is_raw_image:
                if not body:
                    self._send_json(400, {"error": "Empty image payload"})
                    return
                img_bytes = body
            else:
                req = _parse_json_object(body)
                img_bytes = _decode_base64_payload(req.get("image_b64"), "image_b64")
                if "sense_mode" in req:
                    raw_mode = req["sense_mode"]
                    if raw_mode is None:
                        sense_mode = None
                    elif isinstance(raw_mode, str) and raw_mode.strip():
                        sense_mode = raw_mode.strip()
                    else:
                        raise ValueError("Field 'sense_mode' must be a non-empty string or null")
                if "conf_threshold" in req and req["conf_threshold"] is not None:
                    conf_threshold = _parse_finite_float("conf_threshold", req["conf_threshold"], min_value=0.0, max_value=1.0)
                if "voice" in req and req["voice"] is not None:
                    if not isinstance(req["voice"], str) or not req["voice"].strip():
                        raise ValueError("Field 'voice' must be a non-empty string")
                    voice = req["voice"].strip()
                if "speed" in req and req["speed"] is not None:
                    speed = _parse_finite_float("speed", req["speed"], strict_gt=0.0)
                if "force_sense" in req and req["force_sense"] is not None:
                    force_sense = _parse_bool("force_sense", req["force_sense"])
                if "use_repair_guard" in req and req["use_repair_guard"] is not None:
                    use_repair_guard = _parse_bool("use_repair_guard", req["use_repair_guard"])
                if "response_format" in req and req["response_format"] is not None:
                    response_format = str(req["response_format"]).strip().lower()
                    if response_format not in ("json", "wav"):
                        raise ValueError("Field 'response_format' must be 'json' or 'wav'")

            missing = [name for name, eng in (("read", backend.read), ("voice", backend.voice)) if eng is None]
            if missing:
                self._send_json(
                    503,
                    {
                        "error": f"OCR-to-speech pipeline unavailable: missing loaded engine(s): {', '.join(missing)}",
                        "missing_engines": missing,
                    },
                )
                return

            guard = CalibratedRepairGuard.for_ocr(conf_threshold=conf_threshold) if use_repair_guard else None
            pipeline = ShobdoPipeline(
                voice=backend.voice,
                sense=backend.sense,
                read=backend.read,
                repair_guard=guard,
            )
            res = pipeline.image_to_speech(
                img_bytes,
                sense_mode=sense_mode,
                conf_threshold=conf_threshold,
                voice=voice,
                speed=speed,
                force_sense=force_sense,
            )
            sr = int(res["sample_rate"])
            pcm = res.get("audio") or []
            wav_bytes = encode_pcm16_wav_bytes(pcm, sample_rate=sr) if len(pcm) > 0 else b""
            if response_format == "wav":
                self._send_bytes(200, wav_bytes if wav_bytes else encode_pcm16_wav_bytes([], sample_rate=sr), "audio/wav")
                return

            payload: dict[str, Any] = {
                "lines": res.get("lines", []),
                "raw_text": str(res.get("raw_text", "")),
                "text": str(res.get("text", "")),
                "sample_rate": sr,
                "audio_wav_b64": base64.b64encode(wav_bytes).decode("ascii") if wav_bytes else "",
                "audio_bytes": len(wav_bytes),
                "sense_loaded": backend.sense is not None,
            }
            if "repair_decisions" in res:
                payload["repair_decisions"] = res["repair_decisions"]
            if "repair_decision" in res:
                payload["repair_decision"] = res["repair_decision"]
            self._send_json(200, payload)

        def _handle_transcriptions(self, body: bytes) -> None:
            if backend.ear is None:
                self._send_json(503, {"error": "Ear ASR engine not loaded"})
                return

            raw_ctype = (self.headers.get("Content-Type") or "").strip()
            media_type = raw_ctype.split(";", 1)[0].strip().lower() if raw_ctype else ""

            model = "shobdo-ear"
            language = "bn"
            response_format = "json"
            sample_rate: int | None = None
            beam_size: int | None = None
            nbest_lm: bool | None = None
            lm_weight: float | None = None
            word_bonus: float | None = None
            filename: str | None = None

            if media_type.startswith("multipart/"):
                parts = parse_multipart_form_data(raw_ctype, body)
                file_bytes: bytes | None = None
                fields: dict[str, str] = {}
                for part in parts:
                    if part.name == "file":
                        if file_bytes is not None:
                            raise ValueError("Duplicate 'file' part in multipart/form-data request")
                        file_bytes = part.body
                        filename = part.filename
                    else:
                        if part.name in _TRANSCRIPTION_SINGLE_FIELDS and part.name in fields:
                            raise ValueError(f"Duplicate form field {part.name!r} in multipart/form-data request")
                        fields[part.name] = part.body.decode("utf-8")

                if file_bytes is None:
                    raise ValueError("Missing required 'file' part in multipart/form-data request")
                if not file_bytes:
                    raise ValueError("Empty 'file' audio payload")
                audio_bytes = file_bytes

                if "model" in fields and fields["model"].strip():
                    model = fields["model"].strip()
                if "language" in fields and fields["language"].strip():
                    language = fields["language"].strip()
                if "response_format" in fields:
                    response_format = fields["response_format"].strip().lower()
                if "nbest_lm" in fields:
                    nbest_lm = _parse_form_bool("nbest_lm", fields["nbest_lm"])
                if "lm_weight" in fields:
                    lm_weight = _parse_finite_float("lm_weight", fields["lm_weight"].strip())
                if "word_bonus" in fields:
                    word_bonus = _parse_finite_float("word_bonus", fields["word_bonus"].strip())
                if "beam_size" in fields:
                    beam_size = _parse_positive_int("beam_size", fields["beam_size"].strip())
                if "sample_rate" in fields:
                    sample_rate = _parse_positive_int("sample_rate", fields["sample_rate"].strip())
                if "temperature" in fields:
                    _parse_finite_float("temperature", fields["temperature"].strip(), min_value=0.0)
            elif media_type == "application/json":
                req = _parse_json_object(body)
                audio_bytes = _decode_base64_payload(req.get("audio_b64"), "audio_b64")
                if "model" in req and req["model"] is not None:
                    if not isinstance(req["model"], str) or not req["model"].strip():
                        raise ValueError("Field 'model' must be a non-empty string")
                    model = req["model"].strip()
                if "language" in req and req["language"] is not None:
                    if not isinstance(req["language"], str) or not req["language"].strip():
                        raise ValueError("Field 'language' must be a non-empty string")
                    language = req["language"].strip()
                if "response_format" in req and req["response_format"] is not None:
                    if not isinstance(req["response_format"], str):
                        raise ValueError("Field 'response_format' must be a string")
                    response_format = req["response_format"].strip().lower()
                if "nbest_lm" in req and req["nbest_lm"] is not None:
                    nbest_lm = _parse_bool("nbest_lm", req["nbest_lm"])
                if "lm_weight" in req and req["lm_weight"] is not None:
                    lm_weight = _parse_finite_float("lm_weight", req["lm_weight"])
                if "word_bonus" in req and req["word_bonus"] is not None:
                    word_bonus = _parse_finite_float("word_bonus", req["word_bonus"])
                if "beam_size" in req and req["beam_size"] is not None:
                    beam_size = _parse_positive_int("beam_size", req["beam_size"])
                if "sample_rate" in req and req["sample_rate"] is not None:
                    sample_rate = _parse_positive_int("sample_rate", req["sample_rate"])
                if "temperature" in req and req["temperature"] is not None:
                    _parse_finite_float("temperature", req["temperature"], min_value=0.0)
            else:
                if not body:
                    self._send_json(400, {"error": "Empty audio payload"})
                    return
                audio_bytes = body

            if response_format not in ("json", "text", "verbose_json"):
                raise ValueError(
                    f"Field 'response_format' must be 'json', 'text', or 'verbose_json', got {response_format!r}"
                )

            ear_kw: dict[str, Any] = {}
            if sample_rate is not None:
                ear_kw["sample_rate"] = sample_rate
            if beam_size is not None:
                ear_kw["beam_size"] = beam_size
            if nbest_lm is not None:
                ear_kw["nbest_lm"] = nbest_lm
            if lm_weight is not None:
                ear_kw["lm_weight"] = lm_weight
            if word_bonus is not None:
                ear_kw["word_bonus"] = word_bonus

            discovered_lm_kind = "none"
            if nbest_lm is not False:
                discovered_lm_path = _discover_ear_lm_path(
                    backend.ear,
                    resolved_models_dir,
                    has_explicit_models_dir=has_explicit_models_dir,
                )
                if discovered_lm_path is not None:
                    lm_obj, discovered_lm_kind = _load_and_classify_ear_lm(discovered_lm_path)
                    ear_cache = getattr(backend.ear, "_lm_cache", None)
                    if isinstance(ear_cache, dict) and discovered_lm_path not in ear_cache:
                        ear_cache[discovered_lm_path] = lm_obj
                    if nbest_lm is None and _callable_accepts_kwarg(backend.ear.transcribe, "nbest_lm"):
                        ear_kw["nbest_lm"] = True
                    if _callable_accepts_kwarg(backend.ear.transcribe, "lm_path"):
                        ear_kw["lm_path"] = discovered_lm_path

            if response_format == "verbose_json" and _callable_accepts_param(backend.ear.transcribe, "return_details"):
                ear_kw["return_details"] = True

            raw_res = backend.ear.transcribe(audio_bytes, **ear_kw)
            details: dict[str, Any] | None = None
            if isinstance(raw_res, dict):
                details = raw_res
                text = str(raw_res.get("text", ""))
            else:
                text = str(raw_res)
                last_res = getattr(backend.ear, "last_result", None)
                if isinstance(last_res, dict):
                    details = last_res

            ear_lm_header = _resolve_ear_lm_header(
                backend.ear,
                details,
                nbest_lm_requested=nbest_lm,
                discovered_kind=discovered_lm_kind,
            )
            ear_headers = {"X-Shobdo-Ear-Lm": ear_lm_header}

            if response_format == "text":
                self._send_bytes(200, text.encode("utf-8"), "text/plain; charset=utf-8", extra_headers=ear_headers)
                return

            if response_format == "verbose_json":
                duration_s = _probe_wav_duration_s(audio_bytes)
                payload: dict[str, Any] = {
                    "task": "transcribe",
                    "language": language,
                    "duration": round(duration_s, 3),
                    "text": text,
                    "model": model,
                    "audio_bytes": len(audio_bytes),
                    "lm_rescored": (
                        bool(details.get("lm_rescored", False))
                        if isinstance(details, dict)
                        else bool(nbest_lm or False)
                    ),
                    "segments": [],
                }
                if filename is not None:
                    payload["filename"] = filename
                if nbest_lm is not None:
                    payload["nbest_lm"] = nbest_lm
                if lm_weight is not None:
                    payload["lm_weight"] = lm_weight
                elif isinstance(details, dict) and "lm_weight" in details and math.isfinite(float(details["lm_weight"])):
                    payload["lm_weight"] = float(details["lm_weight"])
                if word_bonus is not None:
                    payload["word_bonus"] = word_bonus
                elif isinstance(details, dict) and "word_bonus" in details and math.isfinite(float(details["word_bonus"])):
                    payload["word_bonus"] = float(details["word_bonus"])
                if isinstance(details, dict):
                    if "beam_size" in details and details["beam_size"] is not None:
                        payload["beam_size"] = int(details["beam_size"])
                    if isinstance(details.get("nbest"), list):
                        payload["nbest"] = details["nbest"]
                self._send_json(200, payload, extra_headers=ear_headers)
                return

            payload = {
                "text": text,
                "language": language,
                "model": model,
            }
            if nbest_lm is not None:
                payload["nbest_lm"] = nbest_lm
            if isinstance(details, dict) and "lm_rescored" in details:
                payload["lm_rescored"] = bool(details["lm_rescored"])
            self._send_json(200, payload, extra_headers=ear_headers)

        def _handle_speech_stream(self, body: bytes) -> None:
            if backend.voice is None:
                self._send_json(503, {"error": "Voice engine not loaded"})
                return
            req = _parse_json_object(body)
            text = str(req.get("input", "")).strip()
            if not text:
                self._send_json(400, {"error": "Missing 'input' text"})
                return
            voice = str(req.get("voice", "female"))
            speed = _parse_finite_float("speed", req.get("speed", 1.0), min_value=0.25, max_value=2.5)
            max_chunk_chars = _parse_positive_int("max_chunk_chars", req.get("max_chunk_chars", 220))
            if max_chunk_chars < 16 or max_chunk_chars > 2000:
                raise ValueError("max_chunk_chars must be within [16, 2000]")
            fmt = str(req.get("format", "wav")).strip().lower()
            if fmt not in ("wav", "pcm16"):
                raise ValueError(f"Unsupported stream audio format {fmt!r}; expected 'wav' or 'pcm16'")
            voice_kw: dict[str, Any] = {"voice": voice, "speed": speed}
            if "pitch_shift" in req and req["pitch_shift"] is not None:
                voice_kw["pitch_shift"] = _parse_finite_float("pitch_shift", req["pitch_shift"], min_value=-12.0, max_value=12.0)
            if "pitch_range" in req and req["pitch_range"] is not None:
                voice_kw["pitch_range"] = _parse_finite_float("pitch_range", req["pitch_range"], min_value=0.1, max_value=3.0)

            chunks = split_bangla_sentences(text, max_chars=max_chunk_chars)
            req_id = getattr(self, "_request_id", "")
            self._start_sse()
            t_all = time.perf_counter()
            total_samples = 0
            total_dur_s = 0.0
            for idx, seg_text in enumerate(chunks):
                t0 = time.perf_counter()
                pcm, sr = backend.voice.speak(seg_text, **voice_kw)
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                sr_int = int(sr)
                wav_bytes = encode_pcm16_wav_bytes(pcm, sample_rate=sr_int)
                n_samples = len(pcm) if hasattr(pcm, "__len__") else max(0, (len(wav_bytes) - 44) // 2)
                dur_s = round(n_samples / float(max(1, sr_int)), 4)
                rtf = round((dur_s / max(1e-6, lat_ms / 1000.0)), 2) if dur_s > 0 else 0.0
                out_bytes = wav_bytes if fmt == "wav" else wav_bytes[44:]
                total_samples += n_samples
                total_dur_s += dur_s
                if not self._write_sse(
                    "audio_chunk",
                    {
                        "index": idx,
                        "total_chunks": len(chunks),
                        "text": seg_text,
                        "sample_rate": sr_int,
                        "num_samples": n_samples,
                        "duration_s": dur_s,
                        "latency_ms": lat_ms,
                        "rtf": rtf,
                        "format": fmt,
                        "audio_b64": base64.b64encode(out_bytes).decode("ascii"),
                        "request_id": req_id,
                    },
                    event_id=f"{req_id}:{idx}",
                ):
                    return
            self._write_sse(
                "done",
                {
                    "total_chunks": len(chunks),
                    "total_samples": total_samples,
                    "total_duration_s": round(total_dur_s, 4),
                    "total_latency_ms": round((time.perf_counter() - t_all) * 1000.0, 3),
                    "request_id": req_id,
                },
                event_id=f"{req_id}:done",
            )

        def _handle_sense_stream(self, body: bytes) -> None:
            if backend.sense is None:
                self._send_json(503, {"error": "Sense engine not loaded"})
                return
            req = _parse_json_object(body)
            text = str(req.get("text", ""))
            if not text.strip():
                self._send_json(400, {"error": "Missing 'text' string"})
                return
            mode = str(req.get("mode", "<bn>"))
            beam_size = _parse_positive_int("beam_size", req.get("beam_size", 1))
            max_new_tokens = _parse_positive_int("max_new_tokens", req.get("max_new_tokens", 128))
            chunk_chars = _parse_positive_int("chunk_chars", req.get("chunk_chars", 220))
            overlap_chars = int(req.get("overlap_chars", 36))
            if overlap_chars < 0 or overlap_chars >= chunk_chars:
                raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < chunk_chars")

            from shobdo_sense.frontend import encode_source_chunks
            from shobdo_sense.streaming import stitch_overlap_words

            windows = encode_source_chunks(text, mode, max_len=min(chunk_chars + 2, 384), overlap=overlap_chars)
            spans = [chunk_txt for _, _, chunk_txt in windows] or [text]
            sense_kw: dict[str, Any] = {"mode": mode, "beam_size": beam_size, "max_new_tokens": max_new_tokens}
            req_id = getattr(self, "_request_id", "")
            self._start_sse(extra_headers=_build_sense_act_headers(backend.sense, mode))
            t_all = time.perf_counter()
            stitched = ""
            for idx, chunk_src in enumerate(spans):
                t0 = time.perf_counter()
                chunk_out = str(backend.sense.run(chunk_src, **sense_kw))
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                stitched = chunk_out.strip() if not stitched else stitch_overlap_words(stitched, chunk_out.strip())
                if not self._write_sse(
                    "chunk",
                    {
                        "index": idx,
                        "total_chunks": len(spans),
                        "mode": mode,
                        "src_chunk": chunk_src,
                        "output": chunk_out,
                        "latency_ms": lat_ms,
                        "request_id": req_id,
                    },
                    event_id=f"{req_id}:{idx}",
                ):
                    return
            self._write_sse(
                "done",
                {
                    "mode": mode,
                    "chunks": len(spans),
                    "output": stitched,
                    "total_latency_ms": round((time.perf_counter() - t_all) * 1000.0, 3),
                    "request_id": req_id,
                },
                event_id=f"{req_id}:done",
            )

        def _handle_post(self, path: str) -> None:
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

                if path == "/v1/audio/speech/stream":
                    self._handle_speech_stream(body)
                    return

                if path == "/v1/audio/transcriptions":
                    self._handle_transcriptions(body)
                    return

                if path == "/v1/audio/enhance":
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    sr_req = 16000
                    resp_fmt = "json"
                    if "audio/" in ctype or "application/octet-stream" in ctype:
                        if not body:
                            self._send_json(400, {"error": "Empty audio payload"})
                            return
                        audio_bytes = body
                    else:
                        req = _parse_json_object(body)
                        audio_bytes = _decode_base64_payload(req.get("audio_b64"), "audio_b64")
                        if "sample_rate" in req and req["sample_rate"] is not None:
                            sr_req = _parse_positive_int("sample_rate", req["sample_rate"])
                        resp_fmt = str(req.get("response_format", "json")).strip().lower()
                        if resp_fmt not in ("json", "wav"):
                            raise ValueError("Field 'response_format' must be 'json' or 'wav'")
                    samples, sr = _decode_audio_payload_pcm(audio_bytes, fallback_sr=sr_req)
                    clr = _get_clear()
                    enhanced = clr.enhance_pcm(samples, sample_rate=sr)
                    wav_out = encode_pcm16_wav_bytes(enhanced, sample_rate=sr)
                    if resp_fmt == "wav":
                        self._send_bytes(200, wav_out, "audio/wav")
                        return
                    self._send_json(
                        200,
                        {
                            "object": "audio_enhance",
                            "sample_rate": sr,
                            "num_samples": len(enhanced),
                            "fallback_mode": bool(clr.fallback_mode),
                            "audio_wav_b64": base64.b64encode(wav_out).decode("ascii"),
                            "audio_bytes": len(wav_out),
                        },
                    )
                    return

                if path == "/v1/audio/diarize":
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    sr_req = 16000
                    dim = 192
                    transcribe = False
                    cluster_th = None
                    max_spk = 6
                    if "audio/" in ctype or "application/octet-stream" in ctype:
                        if not body:
                            self._send_json(400, {"error": "Empty audio payload"})
                            return
                        audio_bytes = body
                    else:
                        req = _parse_json_object(body)
                        audio_bytes = _decode_base64_payload(req.get("audio_b64"), "audio_b64")
                        if "sample_rate" in req and req["sample_rate"] is not None:
                            sr_req = _parse_positive_int("sample_rate", req["sample_rate"])
                        dim = int(req.get("dim", 192))
                        transcribe = bool(req.get("transcribe", False))
                        if "cluster_threshold" in req and req["cluster_threshold"] is not None:
                            cluster_th = _parse_finite_float("cluster_threshold", req["cluster_threshold"])
                        if "max_speakers" in req and req["max_speakers"] is not None:
                            max_spk = _parse_positive_int("max_speakers", req["max_speakers"])
                    samples, sr = _decode_audio_payload_pcm(audio_bytes, fallback_sr=sr_req)
                    ech = _get_echo()
                    if transcribe and backend.ear is not None:
                        out_diar = ech.diarize_and_transcribe(samples, ear_runtime=backend.ear, sample_rate=sr)
                    else:
                        out_diar = ech.diarize_audio(
                            samples,
                            sample_rate=sr,
                            dim=dim,
                            cluster_threshold=cluster_th,
                            max_speakers=max_spk,
                        )
                    self._send_json(200, out_diar)
                    return

                if path == "/v1/audio/verify":
                    req = _parse_json_object(body)
                    audio_a = _decode_base64_payload(req.get("audio_a_b64"), "audio_a_b64")
                    audio_b = _decode_base64_payload(req.get("audio_b_b64"), "audio_b_b64")
                    sr_req = _parse_positive_int("sample_rate", req["sample_rate"]) if req.get("sample_rate") is not None else 16000
                    pcm_a, sr_a = _decode_audio_payload_pcm(audio_a, fallback_sr=sr_req)
                    pcm_b, _ = _decode_audio_payload_pcm(audio_b, fallback_sr=sr_a)
                    dim = int(req.get("dim", 192))
                    threshold = (
                        _parse_finite_float("threshold", req["threshold"], min_value=-1.0, max_value=1.0)
                        if req.get("threshold") is not None
                        else None
                    )
                    self._send_json(200, _get_echo().verify(pcm_a, pcm_b, sample_rate=sr_a, dim=dim, threshold=threshold))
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
                    act_headers = _build_sense_act_headers(backend.sense, mode)
                    self._send_json(200, {"output": out, "mode": mode}, extra_headers=act_headers)
                    return

                if path == "/v1/sense/stream":
                    self._handle_sense_stream(body)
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

                if path == "/v1/embeddings":
                    req = _parse_json_object(body)
                    raw_in = req.get("input")
                    if isinstance(raw_in, str):
                        texts_in = [raw_in]
                    elif isinstance(raw_in, list) and raw_in and all(isinstance(x, str) for x in raw_in):
                        texts_in = list(raw_in)
                    else:
                        self._send_json(400, {"error": "Expected non-empty string or list of strings for 'input'"})
                        return
                    dim = int(req.get("dim", 384))
                    binary_flag = bool(req.get("binary", False))
                    embedder = _get_embed()
                    vecs = embedder.encode_batch(texts_in, dim=dim, binary=binary_flag)
                    data_items = []
                    for i, vec in enumerate(vecs):
                        emb_out: Any = vec.hex() if isinstance(vec, (bytes, bytearray)) else vec
                        data_items.append({"object": "embedding", "index": i, "embedding": emb_out})
                    prompt_tokens = sum(max(1, len(t.split())) for t in texts_in)
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "model": "shobdo-embed-v1",
                            "dim": dim,
                            "binary": binary_flag,
                            "fallback_mode": bool(embedder.fallback_mode),
                            "data": data_items,
                            "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
                        },
                    )
                    return

                if path == "/v1/rag/index":
                    req = _parse_json_object(body)
                    docs = req.get("documents")
                    if not isinstance(docs, list) or not docs:
                        self._send_json(400, {"error": "Expected non-empty 'documents' array"})
                        return
                    if bool(req.get("reset", False)):
                        with ext_lock:
                            ext_cache.pop("rag", None)
                        if getattr(backend, "rag", None) is not None:
                            from shobdo.rag import ShobdoRAGIndex

                            backend.rag = ShobdoRAGIndex(embedder=_get_embed())
                    idx_obj = _get_rag()
                    added_ids = idx_obj.add_documents(docs)
                    self._send_json(
                        200,
                        {
                            "object": "rag_index_result",
                            "indexed_ids": added_ids,
                            "indexed_count": len(added_ids),
                            "total_documents": idx_obj.count(),
                        },
                    )
                    return

                if path == "/v1/rag/query":
                    req = _parse_json_object(body)
                    q_txt = str(req.get("query", "")).strip()
                    if not q_txt:
                        self._send_json(400, {"error": "Missing non-empty 'query' string"})
                        return
                    idx_obj = _get_rag()
                    hits = idx_obj.search(
                        q_txt,
                        top_k=int(req.get("top_k", 5)),
                        dim=int(req.get("dim", 384)),
                        alpha=float(req.get("alpha", 0.5)),
                        mode=str(req.get("mode", "hybrid")),
                        use_binary_shortlist=req.get("use_binary_shortlist"),
                    )
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "query": q_txt,
                            "total_documents": idx_obj.count(),
                            "count": len(hits),
                            "results": hits,
                        },
                    )
                    return

                if path == "/v1/guard/scan":
                    req = _parse_json_object(body)
                    gd = _get_guard()
                    if "texts" in req:
                        raw_ts = req.get("texts")
                        if not isinstance(raw_ts, list) or not raw_ts or not all(isinstance(t, str) for t in raw_ts):
                            self._send_json(400, {"error": "Expected non-empty string array for 'texts'"})
                            return
                        self._send_json(200, {"results": gd.scan_batch(raw_ts)})
                        return
                    if "text" not in req or not isinstance(req.get("text"), str):
                        self._send_json(400, {"error": "Missing 'text' string"})
                        return
                    self._send_json(200, gd.scan(req["text"]))
                    return

                if path == "/v1/guard/redact":
                    req = _parse_json_object(body)
                    if "text" not in req or not isinstance(req.get("text"), str):
                        self._send_json(400, {"error": "Missing 'text' string"})
                        return
                    mask_fmt = str(req.get("mask_format", "[REDACTED:{type}]"))
                    self._send_json(200, _get_guard().redact(req["text"], mask_format=mask_fmt))
                    return

                if path == "/v1/ocr/extract-document":
                    di = _get_doc_intel()
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    if "application/json" in ctype:
                        req = _parse_json_object(body)
                        redact_flag = bool(req.get("redact", False))
                        if isinstance(req.get("lines"), list):
                            out_doc = di.extract_from_lines(req["lines"], redact=redact_flag)
                        elif isinstance(req.get("text"), str) and req["text"].strip():
                            out_doc = di.extract(req["text"], redact=redact_flag)
                        elif isinstance(req.get("image_b64"), str) and req["image_b64"]:
                            img_bytes = base64.b64decode(req["image_b64"], validate=True)
                            out_doc = di.extract(img_bytes, redact=redact_flag)
                        else:
                            self._send_json(400, {"error": "Provide 'text', 'lines', or 'image_b64'"})
                            return
                    else:
                        if not body:
                            self._send_json(400, {"error": "Empty document payload"})
                            return
                        out_doc = di.extract(body)
                    self._send_json(200, out_doc)
                    return

                if path == "/v1/bridge/embed":
                    req = _parse_json_object(body)
                    br = _get_bridge()
                    mod = str(req.get("modality", "text")).strip().lower()
                    dim = int(req.get("dim", 384))
                    binary_flag = bool(req.get("binary", False))
                    sr_req = int(req.get("sample_rate", 16000))
                    if mod == "text" and isinstance(req.get("texts"), list) and req["texts"]:
                        vecs = br.encode_text([str(x) for x in req["texts"]], dim=dim)
                    else:
                        vecs = [_encode_bridge_item(br, mod, req, dim=dim, sample_rate=sr_req)]
                    items = [
                        {"object": "embedding", "index": i, "embedding": br.binarize(v).hex() if binary_flag else v}
                        for i, v in enumerate(vecs)
                    ]
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "model": "shobdo-bridge-v1",
                            "modality": mod,
                            "dim": dim,
                            "binary": binary_flag,
                            "fallback_mode": bool(br.fallback_mode),
                            "data": items,
                        },
                    )
                    return

                if path == "/v1/bridge/search":
                    req = _parse_json_object(body)
                    br = _get_bridge()
                    q_mod = str(req.get("query_modality", "text")).strip().lower()
                    c_mod = str(req.get("candidate_modality", "text")).strip().lower()
                    dim = int(req.get("dim", 384))
                    top_k = _parse_positive_int("top_k", req.get("top_k", 5))
                    sr_req = int(req.get("sample_rate", 16000))
                    q_item = {
                        "text": req.get("query_text", req.get("text")),
                        "audio_b64": req.get("query_audio_b64", req.get("audio_b64")),
                        "image_b64": req.get("query_image_b64", req.get("image_b64")),
                        "sample_rate": sr_req,
                    }
                    q_vec = _encode_bridge_item(br, q_mod, q_item, dim=dim, sample_rate=sr_req)
                    raw_cands = req.get("candidates")
                    if not isinstance(raw_cands, list) or not raw_cands:
                        raise ValueError("Expected non-empty 'candidates' list")
                    c_vecs: list[list[float]] = []
                    for cand in raw_cands:
                        if isinstance(cand, str):
                            c_vecs.append(_encode_bridge_item(br, "text", {"text": cand}, dim=dim, sample_rate=sr_req))
                        elif isinstance(cand, dict):
                            item_mod = str(cand.get("modality", c_mod))
                            c_vecs.append(_encode_bridge_item(br, item_mod, cand, dim=dim, sample_rate=sr_req))
                        else:
                            raise ValueError("Each candidate must be a string or object")
                    hits = br.cross_modal_search(q_vec, c_vecs, top_k=top_k)
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "model": "shobdo-bridge-v1",
                            "query_modality": q_mod,
                            "dim": dim,
                            "fallback_mode": bool(br.fallback_mode),
                            "results": hits,
                        },
                    )
                    return

                if path == "/v1/pipeline/speech-to-speech":
                    self._handle_speech_to_speech(body)
                    return

                if path == "/v1/pipeline/ocr-to-speech":
                    self._handle_ocr_to_speech(body)
                    return

                self._send_json(404, {"error": f"Unknown route: {path}"})
            except (FileNotFoundError, ImportError) as exc:
                self._send_json(503, {"error": f"Required model or runtime unavailable: {exc}"})
            except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError, binascii.Error) as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def do_GET(self) -> None:
            t0 = time.perf_counter()
            self._request_t0 = t0
            self._last_status = 500
            self._metrics_recorded = False
            self._auth_tenant_id = None
            self._rate_remaining = None
            self._request_id = resolve_request_id(self.headers.get("X-Request-ID"))
            parts = urlsplit(self.path)
            self._request_path = parts.path
            try:
                if not self._check_rate_limit():
                    return
                if not self._check_billing_auth(parts.path):
                    return
                self._handle_get(parts.path, parts.query)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            finally:
                self._record_metrics_once(parts.path)

        def do_POST(self) -> None:
            t0 = time.perf_counter()
            self._request_t0 = t0
            self._last_status = 500
            self._metrics_recorded = False
            self._auth_tenant_id = None
            self._rate_remaining = None
            self._request_id = resolve_request_id(self.headers.get("X-Request-ID"))
            parts = urlsplit(self.path)
            self._request_path = parts.path
            try:
                if not self._check_rate_limit():
                    return
                if not self._check_billing_auth(parts.path):
                    return
                self._handle_post(parts.path)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            finally:
                self._record_metrics_once(parts.path)

    return _ShobdoHandler


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    backend: ShobdoBackend | None = None,
    *,
    models_dir: Path | str | None = None,
    metrics: ServerMetrics | None = None,
    rate_limit_rps: float = 0.0,
    rate_limit_burst: int = 20,
    billing: Any | None = None,
    require_api_key: bool | None = None,
) -> ThreadingHTTPServer:
    """Create a local-only threaded HTTP server (default 127.0.0.1:8080)."""
    active_backend = backend or ShobdoBackend()
    active_metrics = metrics if metrics is not None else ServerMetrics()
    limiter = TokenBucketRateLimiter(rate_limit_rps, burst=rate_limit_burst) if float(rate_limit_rps) > 0.0 else None
    eff_require_key = (
        bool(require_api_key)
        if require_api_key is not None
        else (os.environ.get("SHOBDO_REQUIRE_API_KEY", "").strip().lower() in ("1", "true", "yes"))
    )
    handler_cls = _make_handler(
        active_backend,
        host=host,
        models_dir=models_dir,
        metrics=active_metrics,
        rate_limiter=limiter,
        billing=billing,
        require_api_key=eff_require_key,
    )
    srv = ThreadingHTTPServer((host, int(port)), handler_cls)
    srv.metrics = active_metrics  # type: ignore[attr-defined]
    srv.shobdo_backend = active_backend  # type: ignore[attr-defined]
    return srv


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_METRICS_RING_SIZE",
    "DEFAULT_PORT",
    "MAX_REQUEST_BYTES",
    "MultipartPart",
    "ServerMetrics",
    "ShobdoBackend",
    "create_server",
    "parse_multipart_form_data",
]
