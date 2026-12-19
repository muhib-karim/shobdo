"""Zero-dependency OpenAI-compatible local HTTP server (`shobdo serve`, 127.0.0.1 default, 25 MB hard cap)."""

from __future__ import annotations

import base64
import binascii
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import io
import ipaddress
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit
import wave

from shobdo._version import __model_schema_version__, __version__
from shobdo.api_docs_html import API_DOCS_CSP, render_api_docs_html
from shobdo.ear import DEFAULT_KN3_LM_FILENAME, DEFAULT_LM_FILENAME, load_ear_lm
from shobdo.hub import DEFAULT_CACHE_DIR, DEFAULT_REGISTRY_PATH, MAX_FILE_BYTES
from shobdo.kn_lm import ModifiedKneserNeyLM
from shobdo.openapi_spec import build_openapi_spec
from shobdo.pipeline import CalibratedRepairGuard, ShobdoPipeline
from shobdo.streaming_api import TokenBucketRateLimiter, format_sse_event, resolve_request_id, split_bangla_sentences
from shobdo.voice import encode_pcm16_wav_bytes
from shobdo_ear.lm_rescore import CompactBigramLM

DEFAULT_HOST, DEFAULT_PORT, MAX_REQUEST_BYTES, DEFAULT_METRICS_RING_SIZE = "127.0.0.1", 8080, 25 * 1024 * 1024, 1024
MAX_CHUNK_LINE_BYTES, MAX_TRAILER_LINES = 4096, 64
MAX_MULTIPART_PARTS, MAX_MULTIPART_PART_HEADERS, MAX_MULTIPART_HEADER_BYTES, MAX_MULTIPART_BOUNDARY_LEN = 64, 64, 65536, 200

_KNOWN_ENDPOINTS = frozenset({
    "/docs", "/health", "/v1/health", "/v1/models", "/v1/metrics", "/v1/openapi.json",
    "/v1/billing/pricing", "/v1/billing/usage", "/v1/audio/speech", "/v1/audio/speech/stream",
    "/v1/audio/transcriptions", "/v1/audio/enhance", "/v1/audio/diarize", "/v1/audio/verify",
    "/v1/sense", "/v1/sense/stream", "/v1/ocr", "/v1/ocr/extract-document",
    "/v1/embeddings", "/v1/rag/index", "/v1/rag/query", "/v1/guard/scan", "/v1/guard/redact",
    "/v1/bridge/embed", "/v1/bridge/search", "/v1/pipeline/speech-to-speech", "/v1/pipeline/ocr-to-speech",
    "/v1/vibe/analyze", "/v1/rerank", "/v1/pipelines/call-audit",
    "/v3/status", "/v3/leaderboard", "/v3/pharma/ground", "/v3/prescription/explain", "/v3/asr/error-anatomy",
    "/v3/audio/dictate", "/v3/audio/cascade",
})
_BILLING_EXEMPT_GET_PATHS = frozenset({"/health", "/v1/health", "/v1/metrics", "/v1/openapi.json", "/docs", "/v1/billing/pricing", "/v3/status", "/v3/leaderboard"})
_PATH_TO_BILLING_METRIC: dict[str, str] = {
    "/v1/audio/speech": "tts_1k_chars", "/v1/audio/speech/stream": "tts_1k_chars",
    "/v1/audio/transcriptions": "asr_audio_sec", "/v1/audio/enhance": "asr_audio_sec",
    "/v1/audio/diarize": "asr_audio_sec", "/v1/audio/verify": "asr_audio_sec",
    "/v1/sense": "sense_1k_tokens", "/v1/sense/stream": "sense_1k_tokens",
    "/v1/ocr": "ocr_pages", "/v1/ocr/extract-document": "doc_extractions",
    "/v1/embeddings": "embed_1k_tokens", "/v1/rag/index": "embed_1k_tokens", "/v1/rag/query": "rag_queries",
    "/v1/guard/scan": "guard_scans", "/v1/guard/redact": "guard_scans",
    "/v1/bridge/embed": "embed_1k_tokens", "/v1/bridge/search": "rag_queries",
    "/v1/pipeline/speech-to-speech": "asr_audio_sec", "/v1/pipeline/ocr-to-speech": "ocr_pages",
    "/v1/vibe/analyze": "guard_scans", "/v1/rerank": "rag_queries", "/v1/pipelines/call-audit": "asr_audio_sec",
    "/v3/audio/dictate": "asr_audio_sec", "/v3/audio/cascade": "asr_audio_sec",
}
_TRANSCRIPTION_SINGLE_FIELDS = frozenset({
    "model", "language", "response_format", "nbest_lm", "lm_weight", "word_bonus", "beam_size", "sample_rate", "temperature", "prompt",
    "dry_run", "postprocess", "spoken_punctuation", "dedup", "tier", "threshold", "use_rover", "backend", "expected_sha256",
    "draft_override", "flagship_override",
})
_V3_MODEL_SPECS: tuple[dict[str, str], ...] = (
    {"id": "shobdo-v3-asr", "family": "asr", "variant": "flagship-large-v3-turbo", "hf_repo": "muhib-karim/shobdo-v3-asr"},
    {"id": "shobdo-v3-asr-mobile", "family": "asr", "variant": "mobile-whisper-small", "hf_repo": "muhib-karim/shobdo-v3-asr-mobile"},
    {"id": "shobdo-v3-cascade", "family": "asr", "variant": "cascade-router", "hf_repo": "muhib-karim/shobdo-v3-asr-mobile"},
    {"id": "shobdo-v3-ctc", "family": "asr", "variant": "w2vbert-onnx-int8", "hf_repo": "muhib-karim/shobdo-v3-asr-ctc"},
    {"id": "shobdo-v3-doc", "family": "doc", "variant": "qwen3-vl-4b-lora", "hf_repo": "muhib-karim/shobdo-v3-doc"},
    {"id": "shobdo-v3-tts", "family": "tts", "variant": "qwen3-tts-1.7b-lora", "hf_repo": "muhib-karim/shobdo-v3-tts"},
)
_V3_ASR_FORMATS = frozenset({"json", "text", "verbose_json", "srt", "vtt"})
_V1_MODALITY_SPECS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ("shobdo-voice", "voice", ("v2-lite-int8", "v2-pro-int8"), "any"),
    ("shobdo-sense", "sense", ("v2-pure-int8",), "all"),
    ("shobdo-ear", "ear", ("fc22-int8",), "all"),
    ("shobdo-read", "read", ("default",), "all"),
)
_REGISTRY_LOCK, _REGISTRY_CACHE = threading.Lock(), None
_EAR_LM_CACHE_LOCK, _EAR_LM_CACHE = threading.Lock(), {}


def _is_loopback_host(host: str) -> bool:
    norm = (host or "").strip().lower()
    if not norm: return False
    if norm in ("localhost", "127.0.0.1", "::1"): return True
    cleaned = norm[1:-1] if norm.startswith("[") and norm.endswith("]") else norm
    try: return ipaddress.ip_address(cleaned).is_loopback
    except ValueError: return False


def _resolve_models_dir(models_dir: Path | str | None = None) -> Path:
    if models_dir is not None: return Path(models_dir).expanduser().resolve()
    repo_web = Path(__file__).resolve().parents[1] / "web" / "models"
    for cand in (Path.cwd() / "web" / "models", repo_web, DEFAULT_CACHE_DIR):
        if cand.is_dir() and ((cand / "manifest.v2.json").is_file() or any(cand.glob("shobdo-*.onnx"))):
            return cand.resolve()
    return repo_web.resolve() if repo_web.is_dir() else DEFAULT_CACHE_DIR.resolve()


def _load_registry() -> dict[str, Any]:
    global _REGISTRY_CACHE
    with _REGISTRY_LOCK:
        if _REGISTRY_CACHE is None: _REGISTRY_CACHE = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
        return _REGISTRY_CACHE


def _parse_json_object(body: bytes) -> dict[str, Any]:
    if not body: raise ValueError("Empty JSON request body")
    def _reject(tok: str) -> None: raise ValueError(f"Non-finite JSON constant not allowed: {tok!r}")
    parsed = json.loads(body.decode("utf-8"), parse_constant=_reject)
    if not isinstance(parsed, dict): raise ValueError("JSON request body must be an object")
    return parsed


def _parse_finite_float(name: str, value: Any, *, min_value: float | None = None, max_value: float | None = None, strict_gt: float | None = None) -> float:
    if isinstance(value, bool): raise ValueError(f"Field '{name}' must be a finite number, not bool")
    out = float(value)
    if not math.isfinite(out): raise ValueError(f"Field '{name}' must be finite, got {value!r}")
    if strict_gt is not None and not (out > strict_gt): raise ValueError(f"Field '{name}' must be > {strict_gt}, got {out}")
    if min_value is not None and out < min_value: raise ValueError(f"Field '{name}' must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value: raise ValueError(f"Field '{name}' must be <= {max_value}, got {out}")
    return out


def _parse_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool): raise ValueError(f"Field '{name}' must be a positive integer, not bool")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError(f"Field '{name}' must be an integer, got {value!r}")
    if (out := int(value)) <= 0: raise ValueError(f"Field '{name}' must be > 0, got {out}")
    return out


def _parse_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool): raise ValueError(f"Field '{name}' must be a boolean")
    return value


def _parse_form_bool(name: str, value: str) -> bool:
    norm = value.strip().lower()
    if norm in ("1", "true", "yes", "on"): return True
    if norm in ("0", "false", "no", "off"): return False
    raise ValueError(f"Field '{name}' must be a boolean ('true'/'false' or '1'/'0'), got {value!r}")


@dataclass(frozen=True)
class MultipartPart:
    name: str
    body: bytes
    filename: str | None = None
    content_type: str | None = None


def _parse_header_params(header_value: str) -> tuple[str, dict[str, str]]:
    if not header_value or not isinstance(header_value, str): raise ValueError("Missing header value")
    if any(c in header_value for c in ("\r", "\n", "\x00")): raise ValueError("Invalid control character in header value")
    main_raw, sep, rest = header_value.partition(";")
    main = main_raw.strip().lower()
    if not main: raise ValueError("Empty header media or disposition type")
    if not sep: return main, {}
    params, i, n = {}, 0, len(rest)
    while i < n:
        while i < n and rest[i] in " \t;": i += 1
        if i >= n: break
        if (eq := rest.find("=", i)) == -1: raise ValueError(f"Malformed header parameter in {header_value!r}")
        key = rest[i:eq].strip().lower()
        if not key or any(c in key for c in ' \t";='): raise ValueError(f"Invalid header parameter name {key!r}")
        i = eq + 1
        while i < n and rest[i] in " \t": i += 1
        if i >= n: raise ValueError(f"Missing value for header parameter {key!r}")
        if rest[i] == '"':
            i += 1; chars: list[str] = []; closed = False
            while i < n:
                ch = rest[i]
                if ch == "\\" and i + 1 < n: chars.append(rest[i + 1]); i += 2; continue
                if ch == '"': closed = True; i += 1; break
                chars.append(ch); i += 1
            if not closed: raise ValueError(f"Unterminated quoted value for header parameter {key!r}")
            val = "".join(chars)
            while i < n and rest[i] in " \t": i += 1
            if i < n and rest[i] != ";": raise ValueError(f"Unexpected trailing characters after quoted parameter {key!r}")
            i += int(i < n and rest[i] == ";")
        else:
            end = rest.find(";", i)
            val = (rest[i:] if end == -1 else rest[i:end]).strip()
            i = n if end == -1 else end + 1
            if any(c in val for c in '" \t'): raise ValueError(f"Invalid characters in unquoted parameter {key!r}")
        if key in params: raise ValueError(f"Duplicate header parameter {key!r}")
        params[key] = val
    return main, params


def _extract_multipart_boundary(content_type: str) -> bytes:
    media_type, params = _parse_header_params(content_type)
    if media_type != "multipart/form-data": raise ValueError(f"Expected 'multipart/form-data' Content-Type, got {media_type!r}")
    boundary = params.get("boundary", "")
    if not boundary or len(boundary) > MAX_MULTIPART_BOUNDARY_LEN or boundary.endswith(" ") or not boundary.strip():
        raise ValueError("Invalid or missing 'boundary' in multipart/form-data Content-Type")
    if any(not (0x20 <= ord(ch) <= 0x7E) for ch in boundary):
        raise ValueError("Multipart boundary must contain printable ASCII characters only")
    return boundary.encode("ascii")


def _find_multipart_boundary(body: bytes, delim: bytes, start: int, *, allow_at_start: bool) -> tuple[int, int, bool] | None:
    n, dlen, search = len(body), len(delim), start
    while (idx := body.find(delim, search)) != -1:
        if allow_at_start and idx == start: cend = idx
        elif idx >= start + 2 and body[idx - 2 : idx] == b"\r\n": cend = idx - 2
        elif idx >= start + 1 and body[idx - 1 : idx] == b"\n": cend = idx - 1
        else: search = idx + 1; continue
        after = idx + dlen
        if body[after : after + 2] == b"--":
            tail = after + 2
            while tail < n and body[tail : tail + 1] in (b" ", b"\t"): tail += 1
            if tail == n or body[tail : tail + 2] == b"\r\n" or body[tail : tail + 1] == b"\n": return cend, tail, True
            search = idx + 1; continue
        p = after
        while p < n and body[p : p + 1] in (b" ", b"\t"): p += 1
        if body[p : p + 2] == b"\r\n": return cend, p + 2, False
        if body[p : p + 1] == b"\n": return cend, p + 1, False
        search = idx + 1
    return None


def _parse_part_headers(body: bytes, pos: int) -> tuple[dict[str, str], int]:
    headers, start_pos, count, n = {}, pos, 0, len(body)
    while pos < n:
        if pos - start_pos > MAX_MULTIPART_HEADER_BYTES: raise ValueError("Multipart part headers exceed maximum allowed size")
        if (nl := body.find(b"\n", pos)) == -1: raise ValueError("Malformed multipart/form-data: missing part header terminator")
        line = body[pos:nl].removesuffix(b"\r"); pos = nl + 1
        if not line: return headers, pos
        if (count := count + 1) > MAX_MULTIPART_PART_HEADERS: raise ValueError("Too many headers in multipart part")
        if (colon := line.find(b":")) <= 0: raise ValueError("Malformed header line in multipart part")
        key = line[:colon].decode("ascii").strip().lower()
        if not key or any(c in key for c in " \t\r\n"): raise ValueError("Invalid header name in multipart part")
        headers[key] = line[colon + 1 :].decode("utf-8").strip()
    raise ValueError("Malformed multipart/form-data: unexpected EOF inside part headers")


def parse_multipart_form_data(content_type: str, body: bytes) -> list[MultipartPart]:
    """Parse an RFC 7578 multipart/form-data request body with pure Python stdlib (no `cgi`)."""
    boundary = _extract_multipart_boundary(content_type)
    if not body: raise ValueError("Empty multipart/form-data body")
    delim = b"--" + boundary
    if (first := _find_multipart_boundary(body, delim, 0, allow_at_start=True)) is None:
        raise ValueError("Malformed multipart/form-data: opening boundary not found")
    _, pos, is_closing = first
    if is_closing: return []
    parts: list[MultipartPart] = []
    while True:
        if len(parts) >= MAX_MULTIPART_PARTS: raise ValueError(f"Multipart payload exceeds maximum of {MAX_MULTIPART_PARTS} parts")
        headers, body_start = _parse_part_headers(body, pos)
        if not (disp_raw := headers.get("content-disposition")):
            raise ValueError("Malformed multipart/form-data: part missing Content-Disposition header")
        disp_type, disp_params = _parse_header_params(disp_raw)
        if disp_type != "form-data": raise ValueError(f"Unsupported multipart Content-Disposition {disp_type!r}; expected 'form-data'")
        if not (name := disp_params.get("name", "")): raise ValueError("Malformed multipart/form-data: part missing 'name' parameter")
        filename = disp_params.get("filename")
        if filename is None and "filename*" in disp_params:
            ext_parts = disp_params["filename*"].split("'", 2)
            filename = unquote(ext_parts[2] if len(ext_parts) == 3 else disp_params["filename*"])
        if (cte := headers.get("content-transfer-encoding", "").strip().lower()) and cte not in ("binary", "8bit", "7bit"):
            raise ValueError(f"Unsupported Content-Transfer-Encoding {cte!r} in multipart part {name!r}")
        if (nxt := _find_multipart_boundary(body, delim, body_start, allow_at_start=False)) is None:
            raise ValueError("Malformed multipart/form-data: missing closing boundary")
        content_end, pos, is_closing = nxt
        parts.append(MultipartPart(name=name, body=body[body_start:content_end], filename=filename, content_type=headers.get("content-type")))
        if is_closing: break
    return parts


def _callable_accepts_param(fn: Any, param_name: str, *, allow_varkw: bool = False) -> bool:
    try: sig = inspect.signature(fn)
    except (TypeError, ValueError): return False
    return param_name in sig.parameters or (allow_varkw and any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()))


def _classify_ear_lm_obj(lm_obj: Any) -> str:
    if lm_obj is None: return "none"
    if isinstance(lm_obj, ModifiedKneserNeyLM) or hasattr(lm_obj, "trigrams") or hasattr(lm_obj, "char_ngrams"): return "kn3"
    if isinstance(lm_obj, CompactBigramLM) or hasattr(lm_obj, "bigrams"): return "bigram"
    return "none"


def _load_and_classify_ear_lm(path: Path) -> tuple[CompactBigramLM | ModifiedKneserNeyLM, str]:
    resolved = path.expanduser().resolve(); st = resolved.stat()
    key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    with _EAR_LM_CACHE_LOCK:
        if key in _EAR_LM_CACHE: return _EAR_LM_CACHE[key]
    res = (load_ear_lm(resolved), None)
    res = (res[0], _classify_ear_lm_obj(res[0]))
    with _EAR_LM_CACHE_LOCK:
        if len(_EAR_LM_CACHE) >= 16: _EAR_LM_CACHE.pop(next(iter(_EAR_LM_CACHE)))
        _EAR_LM_CACHE[key] = res
    return res


def _discover_ear_lm_path(ear: Any, resolved_models_dir: Path, *, has_explicit_models_dir: bool) -> Path | None:
    if (explicit_lm := getattr(ear, "lm_path", None)) is not None:
        raw = Path(explicit_lm).expanduser()
        if raw.is_dir(): return next(((raw / f).resolve() for f in (DEFAULT_KN3_LM_FILENAME, DEFAULT_LM_FILENAME) if (raw / f).is_file()), None)
        return raw.resolve() if raw.is_file() else None
    sdir = (resolved_models_dir if has_explicit_models_dir else
            (Path(em).expanduser().resolve() if (em := getattr(ear, "models_dir", None)) is not None else
             (Path(emp).expanduser().resolve().parent if (emp := getattr(ear, "model_path", None)) is not None else resolved_models_dir)))
    return next(((sdir / f).resolve() for f in (DEFAULT_KN3_LM_FILENAME, DEFAULT_LM_FILENAME) if (sdir / f).is_file()), None) if sdir.is_dir() else None


def _resolve_ear_lm_header(ear: Any, details: dict[str, Any] | None, *, nbest_lm_requested: bool | None, discovered_kind: str) -> str:
    if nbest_lm_requested is False: return "none"
    if isinstance(details, dict):
        if used_path := details.get("lm_path"):
            p = Path(str(used_path))
            if p.is_file():
                try:
                    if (kind := _load_and_classify_ear_lm(p)[1]) != "none": return kind
                except (OSError, ValueError, json.JSONDecodeError): pass
            return "kn3" if (p.name.endswith(".gz") or "kn3" in p.name.lower()) else "bigram"
        if details.get("lm_rescored") is False and discovered_kind == "none": return "none"
    if discovered_kind != "none": return discovered_kind
    if (ear_lm := getattr(ear, "lm", None)) is not None and (nbest_lm_requested is True or getattr(ear, "nbest_lm", False)):
        return _classify_ear_lm_obj(ear_lm)
    return "none"


def _opt_pos_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool): return None
    try: v = int(val); return v if v >= 1 else None
    except (TypeError, ValueError): return None


def _build_sense_act_headers(sense: Any, mode: str) -> dict[str, str]:
    from shobdo import SENSE_ACT_EXIT_LOOP
    last_tel = getattr(sense, "last_telemetry", None)
    enc_loops = rec_loop = saved_pct = None
    if isinstance(last_tel, dict) and last_tel.get("mode") in (None, mode):
        enc_loops, rec_loop = _opt_pos_int(last_tel.get("enc_loops")), _opt_pos_int(last_tel.get("recommended_exit_loop"))
        if (rs := last_tel.get("estimated_flops_saved_pct")) is not None and not isinstance(rs, bool):
            try:
                if math.isfinite(fv := float(rs)) and fv >= 0.0: saved_pct = fv
            except (TypeError, ValueError): pass
    if enc_loops is None:
        meta = getattr(sense, "meta", None)
        cfg = meta.get("config") if isinstance(meta, dict) else None
        enc_loops = _opt_pos_int(cfg.get("enc_loops") if isinstance(cfg, dict) else getattr(sense, "enc_loops", None)) or 4
    rec_loop = min(enc_loops, int(SENSE_ACT_EXIT_LOOP.get(str(mode), enc_loops)) if rec_loop is None else rec_loop)
    saved_pct = round(max(0.0, (enc_loops - rec_loop) / float(enc_loops)) * 100.0, 1) if saved_pct is None else saved_pct
    return {"X-Shobdo-Enc-Loops": str(enc_loops), "X-Shobdo-Act-Recommended-Loop": str(rec_loop), "X-Shobdo-Act-Flops-Saved-Pct": f"{saved_pct:.1f}"}


def _probe_wav_duration_s(audio_bytes: bytes) -> float:
    if len(audio_bytes) < 44 or audio_bytes[:4] != b"RIFF": return 0.0
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            return float(wf.getnframes()) / float(sr) if (sr := wf.getframerate()) > 0 and wf.getnframes() >= 0 else 0.0
    except (wave.Error, EOFError, ValueError, OSError): return 0.0


def _format_subtitle_ts(seconds: float, sep: str) -> str:
    ms_total = max(0, int(round(max(0.0, float(seconds) if math.isfinite(float(seconds)) else 0.0) * 1000.0)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}{sep}{ms:03d}"


def _build_subtitle_cues(text: str, duration_s: float, raw_segments: list[dict[str, Any]] | None) -> list[tuple[float, float, str]]:
    clean = str(text or "").strip()
    if not clean:
        return []
    if raw_segments:
        cues: list[tuple[float, float, str]] = []
        for idx, seg in enumerate(raw_segments):
            if not isinstance(seg, dict):
                continue
            seg_txt = str(seg.get("text") or "").strip()
            if not seg_txt:
                continue
            if "start_ms" in seg and "end_ms" in seg:
                s0, s1 = float(seg["start_ms"]) / 1000.0, float(seg["end_ms"]) / 1000.0
            else:
                s0, s1 = float(seg.get("start", 0.0)), float(seg.get("end", max(duration_s, float(idx + 1))))
            if s1 <= s0:
                s1 = s0 + 0.5
            cues.append((s0, s1, seg_txt))
        if cues:
            return cues
    end_s = float(duration_s) if (math.isfinite(float(duration_s)) and float(duration_s) > 0.0) else 1.0
    return [(0.0, end_s, clean)]


def _render_srt(text: str, duration_s: float, raw_segments: list[dict[str, Any]] | None = None) -> str:
    cues = _build_subtitle_cues(text, duration_s, raw_segments)
    return "".join(
        f"{idx}\n{_format_subtitle_ts(s0, ',')} --> {_format_subtitle_ts(s1, ',')}\n{cue_txt}\n\n"
        for idx, (s0, s1, cue_txt) in enumerate(cues, 1)
    )


def _render_vtt(text: str, duration_s: float, raw_segments: list[dict[str, Any]] | None = None) -> str:
    cues = _build_subtitle_cues(text, duration_s, raw_segments)
    body = "".join(
        f"{_format_subtitle_ts(s0, '.')} --> {_format_subtitle_ts(s1, '.')}\n{cue_txt}\n\n"
        for s0, s1, cue_txt in cues
    )
    return f"WEBVTT\n\n{body}"


def _v3_tier_for_model(model: str, explicit_tier: str | None) -> str:
    if explicit_tier:
        return str(explicit_tier).strip().lower()
    if model == "shobdo-v3-ctc":
        return "w2vbert-onnx"
    if model in ("shobdo-v3-asr", "whisper-1"):
        return "flagship-q5_0"
    return "mobile-q5_0"


@contextmanager
def _temp_wav_file(audio_bytes: bytes | None):
    if not audio_bytes:
        yield Path("dry_run.wav")
        return
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(audio_bytes)
            tmp_path = Path(tf.name)
        yield tmp_path
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _decode_base64_payload(raw_b64: Any, field_name: str) -> bytes:
    if not isinstance(raw_b64, str) or not raw_b64.strip(): raise ValueError(f"Missing non-empty '{field_name}' base64 string")
    try: decoded = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc: raise ValueError(f"Invalid base64 in '{field_name}': {exc}") from exc
    if not decoded: raise ValueError(f"Decoded '{field_name}' payload is empty")
    if len(decoded) > MAX_REQUEST_BYTES: raise ValueError(f"Decoded '{field_name}' payload exceeds {MAX_REQUEST_BYTES} bytes limit")
    return decoded


def _percentile_sorted(sorted_vals: list[float], pct: float) -> float:
    if not (n := len(sorted_vals)): return 0.0
    if n == 1: return float(sorted_vals[0])
    idx = (n - 1) * (float(pct) / 100.0); lo = int(idx); hi = min(lo + 1, n - 1)
    return float(sorted_vals[lo]) * (1.0 - (idx - lo)) + float(sorted_vals[hi]) * (idx - lo)


def _prom_escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


class ServerMetrics:
    def __init__(self, ring_size: int = DEFAULT_METRICS_RING_SIZE, started_at: float | None = None) -> None:
        if int(ring_size) < 1: raise ValueError(f"ring_size must be >= 1, got {ring_size!r}")
        self.ring_size = int(ring_size)
        self._started_at = time.monotonic() if started_at is None else float(started_at)
        self._lock, self._total_requests, self._total_errors, self._endpoints = threading.Lock(), 0, 0, {}

    @staticmethod
    def normalize_endpoint(path: str) -> str:
        clean = (path or "/").split("?", 1)[0]
        return clean if clean in _KNOWN_ENDPOINTS else "/unmatched"

    def uptime_s(self) -> float: return round(max(0.0, time.monotonic() - self._started_at), 3)

    def record(self, endpoint: str, status: int, latency_ms: float) -> None:
        key, code, lat = self.normalize_endpoint(endpoint), int(status), float(latency_ms)
        lat, is_err = lat if (math.isfinite(lat) and lat >= 0.0) else 0.0, code >= 400
        with self._lock:
            self._total_requests += 1; self._total_errors += int(is_err)
            b = self._endpoints.setdefault(key, {"requests": 0, "errors": 0, "status_codes": {}, "latencies_ms": deque(maxlen=self.ring_size), "latency_sum_ms": 0.0})
            b["requests"] += 1; b["errors"] += int(is_err); b["status_codes"][code] = b["status_codes"].get(code, 0) + 1
            b["latencies_ms"].append(lat); b["latency_sum_ms"] += lat

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            tot_req, tot_err, eps = self._total_requests, self._total_errors, {}
            for ep in sorted(self._endpoints):
                b = self._endpoints[ep]; vals = sorted(b["latencies_ms"]); n = len(vals)
                lat_stats = ({"count": n, "mean": round(sum(vals) / n, 3), "min": round(vals[0], 3), "max": round(vals[-1], 3),
                              "p50": round(_percentile_sorted(vals, 50.0), 3), "p95": round(_percentile_sorted(vals, 95.0), 3), "p99": round(_percentile_sorted(vals, 99.0), 3)}
                             if n > 0 else {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0})
                eps[ep] = {"requests": int(b["requests"]), "errors": int(b["errors"]),
                           "status_codes": {str(k): int(v) for k, v in sorted(b["status_codes"].items())},
                           "latency_sum_ms": round(float(b["latency_sum_ms"]), 3), "latency_ms": lat_stats}
        return {"status": "ok", "version": __version__, "schema_version": __model_schema_version__, "uptime_s": self.uptime_s(),
                "ring_size": self.ring_size, "total_requests": tot_req, "total_errors": tot_err, "endpoints": eps}

    def to_prometheus(self) -> str:
        snap = self.snapshot(); eps = snap["endpoints"]
        lines = [
            "# HELP shobdo_server_info Shobdo HTTP server version metadata.", "# TYPE shobdo_server_info gauge",
            f'shobdo_server_info{{version="{_prom_escape_label(__version__)}",schema_version="{_prom_escape_label(__model_schema_version__)}"}} 1',
            "# HELP shobdo_server_uptime_seconds Seconds since the Shobdo HTTP server started.", "# TYPE shobdo_server_uptime_seconds gauge",
            f"shobdo_server_uptime_seconds {snap['uptime_s']:.3f}",
            "# HELP shobdo_http_requests_total Total HTTP requests processed per endpoint.", "# TYPE shobdo_http_requests_total counter",
            *[f'shobdo_http_requests_total{{endpoint="{_prom_escape_label(ep)}"}} {rec["requests"]}' for ep, rec in eps.items()],
            "# HELP shobdo_http_errors_total Total HTTP error responses (status >= 400) per endpoint.", "# TYPE shobdo_http_errors_total counter",
            *[f'shobdo_http_errors_total{{endpoint="{_prom_escape_label(ep)}"}} {rec["errors"]}' for ep, rec in eps.items()],
            "# HELP shobdo_http_responses_total Total HTTP responses by endpoint and status code.", "# TYPE shobdo_http_responses_total counter",
            *[f'shobdo_http_responses_total{{endpoint="{_prom_escape_label(ep)}",status="{_prom_escape_label(code)}"}} {cnt}' for ep, rec in eps.items() for code, cnt in rec["status_codes"].items()],
            "# HELP shobdo_http_request_duration_ms Request latency quantiles in milliseconds (ring buffer).", "# TYPE shobdo_http_request_duration_ms summary",
        ]
        for ep, rec in eps.items():
            ee, lat = _prom_escape_label(ep), rec["latency_ms"]
            lines.extend([
                f'shobdo_http_request_duration_ms{{endpoint="{ee}",quantile="0.5"}} {lat["p50"]:.3f}',
                f'shobdo_http_request_duration_ms{{endpoint="{ee}",quantile="0.95"}} {lat["p95"]:.3f}',
                f'shobdo_http_request_duration_ms{{endpoint="{ee}",quantile="0.99"}} {lat["p99"]:.3f}',
                f'shobdo_http_request_duration_ms_sum{{endpoint="{ee}"}} {rec["latency_sum_ms"]:.3f}',
                f'shobdo_http_request_duration_ms_count{{endpoint="{ee}"}} {rec["requests"]}',
            ])
        return "\n".join(lines) + "\n"


@dataclass
class ShobdoBackend:
    voice: Any = None; sense: Any = None; ear: Any = None; read: Any = None
    models_dir: Path | str | None = None
    embed: Any = None; guard: Any = None; rag: Any = None; doc_intel: Any = None
    clear: Any = None; echo: Any = None; bridge: Any = None
    vibe: Any = None; rank: Any = None

    def loaded_modalities(self) -> list[str]:
        return [n for n in ("voice", "sense", "ear", "read") if getattr(self, n) is not None]


def _inspect_v1_models_catalog(backend: ShobdoBackend, models_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, str]:
    reg = _load_registry()
    tag, max_b, families = str(reg.get("release_tag", "v2.0.0")), int(reg.get("max_file_bytes", MAX_FILE_BYTES)), reg.get("families", {})
    ready_map = {n: getattr(backend, n) is not None for n in ("voice", "sense", "ear", "read")}
    modalities_data, all_artifacts, seen = [], [], set()
    for mid, fam, variants, pol in _V1_MODALITY_SPECS:
        fam_entries, m_arts = families.get(fam, {}), []
        for var in variants:
            for fobj in fam_entries.get(var, {}).get("files", []):
                fname = str(fobj.get("file", ""))
                if not fname.endswith(".onnx") or fname in seen: continue
                seen.add(fname); fp = models_dir / fname; on_disk = fp.is_file(); exp_b = int(fobj.get("bytes", 0))
                eff_b = int(fp.stat().st_size) if on_disk else exp_b
                rec = {"id": fname[:-5], "object": "model_artifact", "owned_by": "shobdo", "family": fam, "variant": var,
                       "file": fname, "sha256": str(fobj.get("sha256", "")).strip().lower(), "bytes": eff_b,
                       "expected_bytes": exp_b, "on_disk": on_disk, "under_30mb": 0 < eff_b < max_b,
                       "conv_integer_nodes": 0, "matmul_nbits_nodes": 0, "ready": ready_map[fam]}
                m_arts.append(rec); all_artifacts.append(rec)
        pri = m_arts[0] if m_arts else None
        modalities_data.append({
            "id": mid, "object": "model", "owned_by": "shobdo", "family": fam,
            "variant": pri["variant"] if pri else variants[0], "file": pri["file"] if pri else None,
            "sha256": pri["sha256"] if pri else "", "bytes": int(pri["bytes"]) if pri else 0,
            "total_bytes": sum(int(a["bytes"]) for a in m_arts), "ready": ready_map[fam],
            "on_disk": any(a["on_disk"] for a in m_arts) if pol == "any" else (bool(m_arts) and all(a["on_disk"] for a in m_arts)),
            "under_30mb": bool(m_arts) and all(a["under_30mb"] for a in m_arts),
            "conv_integer_nodes": 0, "matmul_nbits_nodes": 0, "artifacts": m_arts,
        })
    for spec in _V3_MODEL_SPECS:
        modalities_data.append({
            "id": spec["id"], "object": "model", "owned_by": "shobdo",
            "family": spec["family"], "variant": spec["variant"], "tier": "v3.5",
            "hf_repo": spec["hf_repo"], "file": None, "sha256": "",
            "bytes": 0, "total_bytes": 0, "ready": False,
            "on_disk": False, "under_30mb": False,
            "conv_integer_nodes": 0, "matmul_nbits_nodes": 0, "artifacts": [],
        })
    return modalities_data, all_artifacts, max_b, tag


def _make_handler(
    backend: ShobdoBackend, *, host: str = DEFAULT_HOST, models_dir: Path | str | None = None,
    metrics: ServerMetrics | None = None, rate_limiter: TokenBucketRateLimiter | None = None,
    billing: Any | None = None, require_api_key: bool = False,
):
    exp_dir = models_dir if models_dir is not None else backend.models_dir
    res_dir, has_exp_dir = _resolve_models_dir(exp_dir), exp_dir is not None
    loopback_only, srv_metrics = _is_loopback_host(host), metrics if metrics is not None else ServerMetrics()
    ext_lock, ext_cache = threading.RLock(), {}

    def _lazy(key: str, factory, attr: str | None = None):
        if attr and getattr(backend, attr, None) is not None: return getattr(backend, attr)
        with ext_lock:
            if key not in ext_cache: ext_cache[key] = factory()
            return ext_cache[key]

    _get_billing = lambda: billing if billing is not None else _lazy("billing", lambda: __import__("shobdo.billing", fromlist=["BillingManager"]).BillingManager(":memory:"))
    _get_embed = lambda: _lazy("embed", lambda: __import__("shobdo_embed", fromlist=["EmbedONNX"]).EmbedONNX(models_dir=res_dir), "embed")
    _get_guard = lambda: _lazy("guard", lambda: __import__("shobdo_guard", fromlist=["GuardONNX"]).GuardONNX(models_dir=res_dir), "guard")
    _get_rag = lambda: _lazy("rag", lambda: __import__("shobdo.rag", fromlist=["ShobdoRAGIndex"]).ShobdoRAGIndex(embedder=_get_embed()), "rag")
    _get_doc_intel = lambda: _lazy("doc_intel", lambda: __import__("shobdo.doc_intel", fromlist=["ShobdoDocumentIntelligence"]).ShobdoDocumentIntelligence(read=backend.read, sense=backend.sense, guard=_get_guard(), models_dir=res_dir), "doc_intel")
    _get_clear = lambda: _lazy("clear", lambda: __import__("shobdo.clear", fromlist=["ClearONNX"]).ClearONNX(model_path=res_dir), "clear")
    _get_echo = lambda: _lazy("echo", lambda: __import__("shobdo.echo", fromlist=["EchoONNX"]).EchoONNX(model_path=res_dir), "echo")
    _get_bridge = lambda: _lazy("bridge", lambda: __import__("shobdo.bridge", fromlist=["BridgeONNX"]).BridgeONNX(models_dir=res_dir), "bridge")
    _get_vibe = lambda: _lazy("vibe", lambda: __import__("shobdo_vibe", fromlist=["VibeONNX"]).VibeONNX(res_dir), "vibe")
    _get_rank = lambda: _lazy("rank", lambda: __import__("shobdo_rank", fromlist=["RankONNX"]).RankONNX(res_dir), "rank")
    _get_v3 = lambda: _lazy("v3", lambda: __import__("shobdo_v3", fromlist=["ShobdoV3Engine"]).ShobdoV3Engine())

    def _decode_pcm(audio_bytes: bytes, *, fallback_sr: int = 16000) -> tuple[list[float], int]:
        from shobdo.ear import _decode_audio_input
        samples, sr = _decode_audio_input(audio_bytes)
        if not samples: raise ValueError("Invalid or empty PCM16 WAV audio payload")
        return samples, int(sr or fallback_sr)

    def _encode_bridge(eng: Any, modality: str, item: dict[str, Any], *, dim: int, sample_rate: int = 16000) -> list[float]:
        mod = str(modality).strip().lower()
        if mod == "text":
            if not (txt := str(item.get("text", "")).strip()): raise ValueError("Missing non-empty 'text' for bridge text encoding")
            return eng.encode_text([txt], dim=dim)[0]
        if mod == "audio":
            pcm, sr = _decode_pcm(_decode_base64_payload(item.get("audio_b64"), "audio_b64"), fallback_sr=int(item.get("sample_rate", sample_rate)))
            return eng.encode_audio([pcm], sample_rate=sr, dim=dim)[0]
        if mod == "image":
            img_b = _decode_base64_payload(item.get("image_b64"), "image_b64")
            try:
                from PIL import Image
                with Image.open(io.BytesIO(img_b)) as im: return eng.encode_image([im], dim=dim)[0]
            except Exception:
                return eng.encode_image([[[float(b) / 255.0 for b in img_b[:24]] or [0.0] * 24] * 24], dim=dim)[0]
        raise ValueError(f"Unsupported bridge modality {modality!r}; expected 'text', 'audio', or 'image'")

    class _ShobdoHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, format: str, *args) -> None: return

        def _record_metrics_once(self, path: str | None = None) -> None:
            if getattr(self, "_metrics_recorded", False): return
            self._metrics_recorded = True
            t0 = getattr(self, "_request_t0", None)
            srv_metrics.record(path or getattr(self, "_request_path", "/"), getattr(self, "_last_status", 500), ((time.perf_counter() - t0) * 1000.0) if isinstance(t0, float) else 0.0)

        def _bearer_token(self) -> str | None:
            auth = (self.headers.get("Authorization") or "").strip()
            return (auth[7:].strip() or None) if auth.lower().startswith("bearer ") else ((self.headers.get("X-API-Key") or "").strip() or None)

        def _check_billing_auth(self, path: str) -> bool:
            if path in _BILLING_EXEMPT_GET_PATHS: return True
            tok = self._bearer_token()
            if not require_api_key and (billing is None or tok is None): return True
            bm = _get_billing()
            if not tok: self._send_json(401, {"error": "Missing Bearer API key"}); return False
            if (metric := _PATH_TO_BILLING_METRIC.get(path)) is None:
                vr = bm.verify_key(tok)
                if not vr.get("valid"): self._send_json(int(vr.get("status_code", 401)), {"error": vr.get("reason", "invalid_api_key")}); return False
                self._auth_tenant_id = vr["tenant_id"]; return True
            res = bm.authorize_request(tok, metric, 1.0, record=True, request_id=getattr(self, "_request_id", None))
            if res.get("allowed"): self._auth_tenant_id = res["tenant_id"]; return True
            st = int(res.get("status_code", 401))
            self._send_json(st, {"error": res.get("error", "unauthorized"), "details": res},
                            extra_headers={"Retry-After": f"{float(res['retry_after_s']):.3f}"} if (st == 429 and res.get("retry_after_s") is not None) else None)
            return False

        def _check_rate_limit(self) -> bool:
            if rate_limiter is None: return True
            addr = getattr(self, "client_address", None)
            allowed, rem, retry = rate_limiter.allow(str(addr[0]) if isinstance(addr, tuple) and addr else "local")
            self._rate_remaining = rem
            if allowed: return True
            raw = json.dumps({"error": "Rate limit exceeded", "retry_after_s": retry, "request_id": getattr(self, "_request_id", "")}, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send_bytes(429, raw, "application/json; charset=utf-8", extra_headers={"Retry-After": f"{retry:.3f}", "X-RateLimit-Remaining": f"{rem:.3f}"})
            return False

        def _send_headers_common(self, status: int, content_type: str, *, extra_headers: dict[str, str] | None = None, content_len: int | None = None, close: bool = False) -> None:
            self._last_status = int(status); self.send_response(status); self.send_header("Content-Type", content_type)
            if content_len is not None: self.send_header("Content-Length", str(content_len))
            self.send_header("X-Shobdo-Version", __version__)
            if req_id := getattr(self, "_request_id", None): self.send_header("X-Request-ID", req_id)
            if getattr(self, "_rate_remaining", None) is not None and status != 429: self.send_header("X-RateLimit-Remaining", f"{self._rate_remaining:.3f}")
            for hk, hv in (extra_headers or {}).items(): self.send_header(hk, hv)
            if close or self.close_connection: self.send_header("Connection", "close")

        def _send_bytes(self, status: int, body: bytes, content_type: str, *, extra_headers: dict[str, str] | None = None) -> None:
            self._send_headers_common(status, content_type, extra_headers=extra_headers, content_len=len(body))
            self._record_metrics_once(); self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError): return

        def _start_sse(self, *, extra_headers: dict[str, str] | None = None) -> None:
            self.close_connection = True
            self._send_headers_common(200, "text/event-stream; charset=utf-8", extra_headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **(extra_headers or {})}, close=True)
            self.end_headers()

        def _write_sse(self, event: str, data: dict[str, Any], *, event_id: str | None = None) -> bool:
            try: self.wfile.write(format_sse_event(event, data, event_id=event_id)); self.wfile.flush(); return True
            except (BrokenPipeError, ConnectionResetError): return False

        def _send_json(self, status: int, payload: dict[str, Any], *, extra_headers: dict[str, str] | None = None) -> None:
            self._send_bytes(status, json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8", extra_headers=extra_headers)

        def _fail_body(self, status: int, msg: str) -> None:
            self.close_connection = True; self._send_json(status, {"error": msg}); return None

        def _read_exact(self, n_bytes: int) -> bytes | None:
            buf = bytearray()
            while len(buf) < n_bytes:
                if not (part := self.rfile.read(n_bytes - len(buf))): return None
                buf.extend(part)
            return bytes(buf)

        def _read_chunked_body(self) -> bytes | None:
            chunks, total = [], 0
            while True:
                line = self.rfile.readline(MAX_CHUNK_LINE_BYTES + 1)
                if not line or not line.endswith(b"\n") or len(line) > MAX_CHUNK_LINE_BYTES: return self._fail_body(400, "Malformed chunked transfer-encoding size line")
                if not (tok := line.split(b";", 1)[0].strip()): return self._fail_body(400, "Missing chunk size in chunked body")
                try: csz = int(tok, 16)
                except ValueError: return self._fail_body(400, "Invalid chunk size in chunked body")
                if csz < 0: return self._fail_body(400, "Negative chunk size in chunked body")
                if csz == 0:
                    for _ in range(MAX_TRAILER_LINES + 1):
                        tr = self.rfile.readline(MAX_CHUNK_LINE_BYTES + 1)
                        if tr in (b"\r\n", b"\n"): return b"".join(chunks)
                        if not tr or not tr.endswith(b"\n") or len(tr) > MAX_CHUNK_LINE_BYTES: break
                    return self._fail_body(400, "Malformed chunked trailers")
                if total + csz > MAX_REQUEST_BYTES: return self._fail_body(413, f"Payload exceeds {MAX_REQUEST_BYTES} bytes limit")
                if (data := self._read_exact(csz)) is None: return self._fail_body(400, "Truncated chunked request body")
                if self.rfile.readline(4) not in (b"\r\n", b"\n"): return self._fail_body(400, "Missing CRLF after chunk payload")
                chunks.append(data); total += csz

        def _read_bounded_body(self) -> bytes | None:
            te_vals, len_vals = self.headers.get_all("Transfer-Encoding") or [], self.headers.get_all("Content-Length") or []
            if te_vals:
                if len_vals: return self._fail_body(400, "Conflicting Transfer-Encoding and Content-Length headers")
                raw_te = ", ".join(te_vals)
                return self._read_chunked_body() if [c.strip().lower() for c in raw_te.split(",") if c.strip()] == ["chunked"] else self._fail_body(501, f"Unsupported Transfer-Encoding: {raw_te}")
            if len_vals:
                if len(uniq := {v.strip() for v in len_vals}) != 1: return self._fail_body(400, "Conflicting Content-Length headers")
                try: n_bytes = int(next(iter(uniq)))
                except ValueError: return self._fail_body(400, "Invalid Content-Length header")
                if n_bytes > MAX_REQUEST_BYTES: return self._fail_body(413, f"Payload exceeds {MAX_REQUEST_BYTES} bytes limit")
                if n_bytes < 0: return self._fail_body(400, "Negative Content-Length")
                return data if (data := self._read_exact(n_bytes)) is not None else self._fail_body(400, "Truncated request body")
            return b""

        def _handle_get(self, path: str, query: str) -> None:
            if path == "/health": return self._send_json(200, {"status": "ok", "version": __version__, "schema_version": __model_schema_version__})
            if path == "/v1/health":
                _, arts, _, _ = _inspect_v1_models_catalog(backend, res_dir)
                return self._send_json(200, {"status": "ok", "version": __version__, "schema_version": __model_schema_version__, "uptime_s": srv_metrics.uptime_s(),
                                            "models_dir": str(res_dir), "loaded_modalities": backend.loaded_modalities(),
                                            "available_artifacts": sum(1 for a in arts if a["on_disk"]), "total_shipped_artifacts": len(arts), "loopback_only": loopback_only})
            if path == "/v1/models":
                mdata, arts, max_b, tag = _inspect_v1_models_catalog(backend, res_dir)
                return self._send_json(200, {"object": "list", "release_tag": tag, "models_dir": str(res_dir), "max_file_bytes": max_b, "data": mdata, "artifacts": arts})
            if path == "/v1/metrics":
                fmt = (parse_qs(query, keep_blank_values=False).get("format", ["json"])[0] or "json").strip().lower()
                if fmt == "prometheus": return self._send_bytes(200, srv_metrics.to_prometheus().encode("utf-8"), "text/plain; version=0.0.4; charset=utf-8")
                return self._send_json(200, srv_metrics.snapshot()) if fmt == "json" else self._send_json(400, {"error": f"Unsupported metrics format {fmt!r}; expected 'json' or 'prometheus'"})
            if path == "/v1/openapi.json": return self._send_json(200, build_openapi_spec())
            if path == "/docs": return self._send_bytes(200, render_api_docs_html().encode("utf-8"), "text/html; charset=utf-8", extra_headers={"Content-Security-Policy": API_DOCS_CSP, "X-Content-Type-Options": "nosniff"})
            if path == "/v1/billing/pricing":
                from shobdo.billing import BDT_PER_USD, PLAN_TIERS
                return self._send_json(200, {"object": "pricing_catalog", "bdt_per_usd": BDT_PER_USD, "tiers": PLAN_TIERS})
            if path == "/v3/status": return self._send_json(200, _get_v3().status())
            if path == "/v3/leaderboard": return self._send_json(200, build_v3_leaderboard_payload())
            if path == "/v1/billing/usage":
                qs = parse_qs(query, keep_blank_values=False)
                tid = (qs.get("tenant_id", [""])[0] or getattr(self, "_auth_tenant_id", "") or "").strip()
                bm = _get_billing()
                if not tid and (tok := self._bearer_token()):
                    vr = bm.verify_key(tok)
                    if not vr.get("valid"): return self._send_json(401, {"error": vr.get("reason", "invalid_api_key")})
                    tid = str(vr["tenant_id"])
                if not tid: return self._send_json(400, {"error": "Missing 'tenant_id' query parameter or Bearer API key"})
                try: return self._send_json(200, bm.get_usage_summary(tid, month=(qs.get("month", [None])[0] or None)))
                except KeyError as exc: return self._send_json(404, {"error": str(exc)})
                except ValueError as exc: return self._send_json(400, {"error": str(exc)})
            self._send_json(404, {"error": f"Unknown route: {path}"})

        def _raw_or_json(self, body: bytes, media_prefix: str, b64_field: str, empty_msg: str) -> tuple[bytes, dict[str, Any] | None]:
            ctype = (self.headers.get("Content-Type") or "").lower()
            if media_prefix in ctype or "application/octet-stream" in ctype:
                if not body: raise ValueError(empty_msg)
                return body, None
            req = _parse_json_object(body)
            return _decode_base64_payload(req.get(b64_field), b64_field), req

        def _parse_pipeline_opts(self, req: dict[str, Any] | None, default_mode: str) -> dict[str, Any]:
            opts: dict[str, Any] = {"sense_mode": default_mode, "voice": "female", "speed": 1.0, "use_repair_guard": True, "response_format": "json"}
            if req is None: return opts
            if "sense_mode" in req:
                rm = req["sense_mode"]
                if rm is None: opts["sense_mode"] = None
                elif isinstance(rm, str) and rm.strip(): opts["sense_mode"] = rm.strip()
                else: raise ValueError("Field 'sense_mode' must be a non-empty string or null")
            if req.get("voice") is not None:
                if not isinstance(req["voice"], str) or not req["voice"].strip(): raise ValueError("Field 'voice' must be a non-empty string")
                opts["voice"] = req["voice"].strip()
            if req.get("speed") is not None: opts["speed"] = _parse_finite_float("speed", req["speed"], strict_gt=0.0)
            if req.get("use_repair_guard") is not None: opts["use_repair_guard"] = _parse_bool("use_repair_guard", req["use_repair_guard"])
            if (fmt := str(req.get("response_format") or "json").strip().lower()) not in ("json", "wav"):
                raise ValueError("Field 'response_format' must be 'json' or 'wav'")
            opts["response_format"] = fmt
            return opts

        def _send_pipeline(self, res: dict[str, Any], fmt: str, fields: dict[str, Any]) -> None:
            sr, pcm = int(res["sample_rate"]), res.get("audio") or []
            wav = encode_pcm16_wav_bytes(pcm, sample_rate=sr) if len(pcm) > 0 else b""
            if fmt == "wav": return self._send_bytes(200, wav or encode_pcm16_wav_bytes([], sample_rate=sr), "audio/wav")
            payload = {**fields, "sample_rate": sr, "audio_wav_b64": base64.b64encode(wav).decode("ascii") if wav else "",
                       "audio_bytes": len(wav), "sense_loaded": backend.sense is not None}
            for k in ("repair_decisions", "repair_decision"):
                if k in res: payload[k] = res[k]
            self._send_json(200, payload)

        def _handle_speech_to_speech(self, body: bytes) -> None:
            audio_bytes, req = self._raw_or_json(body, "audio/", "audio_b64", "Empty audio payload")
            sr_req = _parse_positive_int("sample_rate", req["sample_rate"]) if (req and req.get("sample_rate") is not None) else 16000
            opts = self._parse_pipeline_opts(req, "<mix>")
            if missing := [n for n, e in (("ear", backend.ear), ("voice", backend.voice)) if e is None]:
                return self._send_json(503, {"error": f"Speech-to-speech pipeline unavailable: missing loaded engine(s): {', '.join(missing)}", "missing_engines": missing})
            guard = CalibratedRepairGuard.for_asr() if opts["use_repair_guard"] else None
            res = ShobdoPipeline(voice=backend.voice, sense=backend.sense, ear=backend.ear, repair_guard=guard).speech_to_speech(
                audio_bytes, sample_rate=sr_req, sense_mode=opts["sense_mode"], voice=opts["voice"], speed=opts["speed"])
            self._send_pipeline(res, opts["response_format"], {"ear_text": str(res.get("ear_text", "")), "sense_text": str(res.get("sense_text", ""))})

        def _handle_ocr_to_speech(self, body: bytes) -> None:
            img_bytes, req = self._raw_or_json(body, "image/", "image_b64", "Empty image payload")
            opts = self._parse_pipeline_opts(req, "<fix>")
            conf_th = _parse_finite_float("conf_threshold", req["conf_threshold"], min_value=0.0, max_value=1.0) if (req and req.get("conf_threshold") is not None) else 0.92
            force_s = _parse_bool("force_sense", req["force_sense"]) if (req and req.get("force_sense") is not None) else False
            if missing := [n for n, e in (("read", backend.read), ("voice", backend.voice)) if e is None]:
                return self._send_json(503, {"error": f"OCR-to-speech pipeline unavailable: missing loaded engine(s): {', '.join(missing)}", "missing_engines": missing})
            guard = CalibratedRepairGuard.for_ocr(conf_threshold=conf_th) if opts["use_repair_guard"] else None
            res = ShobdoPipeline(voice=backend.voice, sense=backend.sense, read=backend.read, repair_guard=guard).image_to_speech(
                img_bytes, sense_mode=opts["sense_mode"], conf_threshold=conf_th, voice=opts["voice"], speed=opts["speed"], force_sense=force_s)
            self._send_pipeline(res, opts["response_format"], {"lines": res.get("lines", []), "raw_text": str(res.get("raw_text", "")), "text": str(res.get("text", ""))})

        def _parse_audio_request(self, body: bytes, query: str, *, require_audio: bool, default_model: str) -> tuple[bytes | None, dict[str, Any], str | None]:
            raw_ct = (self.headers.get("Content-Type") or "").strip()
            media = raw_ct.split(";", 1)[0].strip().lower() if raw_ct else ""
            vals: dict[str, Any] = {"model": default_model, "language": "bn", "response_format": "json"}
            qs = parse_qs(query or "", keep_blank_values=False)
            for qk in ("model", "language", "tier", "backend"):
                if qk in qs and qs[qk][0].strip():
                    vals[qk] = qs[qk][0].strip()
            if "response_format" in qs and qs["response_format"][0].strip():
                vals["response_format"] = qs["response_format"][0].strip().lower()
            if "dry_run" in qs:
                vals["dry_run"] = _parse_form_bool("dry_run", qs["dry_run"][0])
            if "postprocess" in qs:
                vals["postprocess"] = _parse_form_bool("postprocess", qs["postprocess"][0])
            filename: str | None = None
            audio_bytes: bytes | None = None
            if media.startswith("multipart/"):
                file_bytes, fields = None, {}
                for part in parse_multipart_form_data(raw_ct, body):
                    if part.name == "file":
                        if file_bytes is not None: raise ValueError("Duplicate 'file' part in multipart/form-data request")
                        file_bytes, filename = part.body, part.filename
                    else:
                        if part.name in _TRANSCRIPTION_SINGLE_FIELDS and part.name in fields: raise ValueError(f"Duplicate form field {part.name!r} in multipart/form-data request")
                        fields[part.name] = part.body.decode("utf-8")
                if file_bytes is not None and len(file_bytes) == 0:
                    raise ValueError("Empty 'file' audio payload")
                audio_bytes = file_bytes
                for k in ("model", "language", "tier", "backend", "expected_sha256", "draft_override", "flagship_override"):
                    if fields.get(k, "").strip(): vals[k] = fields[k].strip()
                if "response_format" in fields: vals["response_format"] = fields["response_format"].strip().lower()
                for k in ("nbest_lm", "dry_run", "postprocess", "spoken_punctuation", "dedup", "use_rover"):
                    if k in fields: vals[k] = _parse_form_bool(k, fields[k])
                for k in ("lm_weight", "word_bonus"):
                    if k in fields: vals[k] = _parse_finite_float(k, fields[k].strip())
                if "threshold" in fields:
                    vals["threshold"] = _parse_finite_float("threshold", fields["threshold"].strip(), min_value=0.0, max_value=1.0)
                for k in ("beam_size", "sample_rate"):
                    if k in fields: vals[k] = _parse_positive_int(k, fields[k].strip())
                if "temperature" in fields: _parse_finite_float("temperature", fields["temperature"].strip(), min_value=0.0)
            elif media == "application/json":
                req = _parse_json_object(body)
                if req.get("audio_b64") is not None:
                    audio_bytes = _decode_base64_payload(req.get("audio_b64"), "audio_b64")
                for k in ("model", "language", "tier", "backend", "expected_sha256", "draft_override", "flagship_override"):
                    if req.get(k) is not None:
                        if not isinstance(req[k], str) or not req[k].strip(): raise ValueError(f"Field '{k}' must be a non-empty string")
                        vals[k] = req[k].strip()
                if req.get("response_format") is not None:
                    if not isinstance(req["response_format"], str): raise ValueError("Field 'response_format' must be a string")
                    vals["response_format"] = req["response_format"].strip().lower()
                for k in ("nbest_lm", "dry_run", "postprocess", "spoken_punctuation", "dedup", "use_rover"):
                    if req.get(k) is not None: vals[k] = _parse_bool(k, req[k])
                for k in ("lm_weight", "word_bonus"):
                    if req.get(k) is not None: vals[k] = _parse_finite_float(k, req[k])
                if req.get("threshold") is not None:
                    vals["threshold"] = _parse_finite_float("threshold", req["threshold"], min_value=0.0, max_value=1.0)
                for k in ("beam_size", "sample_rate"):
                    if req.get(k) is not None: vals[k] = _parse_positive_int(k, req[k])
                if req.get("temperature") is not None: _parse_finite_float("temperature", req["temperature"], min_value=0.0)
            else:
                if body:
                    audio_bytes = body
            if require_audio and audio_bytes is None:
                if media.startswith("multipart/"):
                    raise ValueError("Missing required 'file' part in multipart/form-data request")
                if media == "application/json":
                    raise ValueError("Missing non-empty 'audio_b64' base64 string")
                raise ValueError("Empty audio payload")
            return audio_bytes, vals, filename

        def _send_v3_asr_formatted(
            self, rfmt: str, *, text: str, duration_s: float, raw_segments: list[dict[str, Any]] | None,
            json_payload: dict[str, Any], extra_headers: dict[str, str],
        ) -> None:
            if rfmt == "text":
                return self._send_bytes(200, text.encode("utf-8"), "text/plain; charset=utf-8", extra_headers=extra_headers)
            if rfmt == "srt":
                return self._send_bytes(200, _render_srt(text, duration_s, raw_segments).encode("utf-8"), "application/x-subrip; charset=utf-8", extra_headers=extra_headers)
            if rfmt == "vtt":
                return self._send_bytes(200, _render_vtt(text, duration_s, raw_segments).encode("utf-8"), "text/vtt; charset=utf-8", extra_headers=extra_headers)
            return self._send_json(200, json_payload, extra_headers=extra_headers)

        def _run_v3_transcription_route(self, audio_bytes: bytes | None, vals: dict[str, Any], filename: str | None) -> None:
            rfmt = vals["response_format"]
            if rfmt not in _V3_ASR_FORMATS:
                raise ValueError(f"Field 'response_format' must be one of {sorted(_V3_ASR_FORMATS)}, got {rfmt!r}")
            model = str(vals["model"])
            dry_run = bool(vals.get("dry_run", False))
            postproc = bool(vals.get("postprocess", True))
            try:
                from shobdo_v3.cascade import CascadeRouter
                from shobdo_v3.dictation import DICTATION_TIERS, OfflineDictationPipeline
                from shobdo_v3.postprocess import postprocess_dictation_text
            except ImportError as exc:
                return self._send_json(503, {"error": f"Shobdo v3 ASR runtime unavailable: {exc}"})

            audio_len = len(audio_bytes) if audio_bytes is not None else 0
            dur_probe = _probe_wav_duration_s(audio_bytes) if audio_bytes else 0.0
            try:
                with _temp_wav_file(audio_bytes) as wav_path:
                    if model == "shobdo-v3-cascade":
                        thr = float(vals.get("threshold", 0.72))
                        use_rover = bool(vals.get("use_rover", True))
                        raw_res = CascadeRouter(threshold=thr, use_rover=use_rover).transcribe(
                            wav_path,
                            dry_run=dry_run,
                            draft_override=vals.get("draft_override"),
                            flagship_override=vals.get("flagship_override"),
                        )
                        text = str(raw_res.get("text", ""))
                        if vals.get("postprocess") is True:
                            text = postprocess_dictation_text(text, spoken_punctuation=True, dedup=True)
                        tier_label = str(raw_res.get("tier_used", "mobile"))
                        dur_s = round(dur_probe, 3)
                        raw_segs: list[dict[str, Any]] | None = None
                        extra_fields: dict[str, Any] = {
                            "tier_used": tier_label,
                            "escalated": bool(raw_res.get("escalated", False)),
                            "confidence": float(raw_res.get("confidence", 0.0)),
                            "threshold": float(raw_res.get("threshold", thr)),
                            "estimated_speedup_x": float(raw_res.get("estimated_speedup_x", 1.0)),
                        }
                    else:
                        tier = _v3_tier_for_model(model, vals.get("tier"))
                        if tier not in DICTATION_TIERS:
                            raise ValueError(f"Unsupported v3 tier {tier!r}; expected one of {tuple(DICTATION_TIERS)}")
                        pipe = OfflineDictationPipeline(repo_id=DICTATION_TIERS[tier]["repo"], tier=tier)
                        sp = bool(vals.get("spoken_punctuation", postproc))
                        dd = bool(vals.get("dedup", postproc))
                        raw_res = pipe.transcribe_audio(
                            wav_path,
                            backend=str(vals.get("backend", "auto")),
                            spoken_punctuation=sp,
                            dedup=dd,
                            dry_run=dry_run,
                            expected_sha256=vals.get("expected_sha256"),
                        )
                        text = str(raw_res.get("text", ""))
                        tier_label = str(raw_res.get("tier", tier))
                        dur_s = round(float(raw_res.get("duration_s") or dur_probe), 3)
                        raw_segs = raw_res.get("segments") if isinstance(raw_res.get("segments"), list) else None
                        extra_fields = {
                            "tier": tier_label,
                            "backend": str(raw_res.get("backend", "auto")),
                            "sha256_verified": bool(raw_res.get("sha256_verified", False)),
                        }
            except (FileNotFoundError, ImportError, RuntimeError) as exc:
                return self._send_json(503, {"error": f"Shobdo v3 ASR unavailable: {exc}"})

            hdrs = {"X-Shobdo-V3-Model": model, "X-Shobdo-V3-Tier": tier_label}
            if rfmt == "verbose_json":
                payload: dict[str, Any] = {
                    "task": "transcribe", "language": vals["language"], "duration": dur_s,
                    "text": text, "model": model, "audio_bytes": audio_len, "lm_rescored": False,
                    "segments": raw_segs or [], "dry_run": dry_run, **extra_fields,
                }
                if filename is not None:
                    payload["filename"] = filename
            else:
                payload = {"text": text, "language": vals["language"], "model": model, "dry_run": dry_run, **extra_fields}
            self._send_v3_asr_formatted(rfmt, text=text, duration_s=dur_s, raw_segments=raw_segs, json_payload=payload, extra_headers=hdrs)

        def _handle_transcriptions(self, body: bytes, query: str = "") -> None:
            try:
                audio_bytes, vals, filename = self._parse_audio_request(body, query, require_audio=True, default_model="shobdo-ear")
            except ValueError:
                q_low = (query or "").lower()
                if backend.ear is None and body and "shobdo-v3" not in q_low and b"shobdo-v3" not in body.lower():
                    return self._send_json(503, {"error": "Ear ASR engine not loaded"})
                raise
            model = str(vals["model"])
            dry_run = bool(vals.get("dry_run", False))
            if model.startswith("shobdo-v3") or (model == "whisper-1" and (backend.ear is None or dry_run)):
                return self._run_v3_transcription_route(audio_bytes, vals, filename)
            if backend.ear is None: return self._send_json(503, {"error": "Ear ASR engine not loaded"})
            assert audio_bytes is not None
            if (rfmt := vals["response_format"]) not in ("json", "text", "verbose_json"):
                raise ValueError(f"Field 'response_format' must be 'json', 'text', or 'verbose_json', got {rfmt!r}")
            ear_kw = {k: vals[k] for k in ("sample_rate", "beam_size", "nbest_lm", "lm_weight", "word_bonus") if k in vals}
            nb_req, disc_kind = vals.get("nbest_lm"), "none"
            if nb_req is not False and (disc_p := _discover_ear_lm_path(backend.ear, res_dir, has_explicit_models_dir=has_exp_dir)) is not None:
                lm_obj, disc_kind = _load_and_classify_ear_lm(disc_p)
                if isinstance(ec := getattr(backend.ear, "_lm_cache", None), dict) and disc_p not in ec: ec[disc_p] = lm_obj
                if nb_req is None and _callable_accepts_param(backend.ear.transcribe, "nbest_lm", allow_varkw=True): ear_kw["nbest_lm"] = True
                if _callable_accepts_param(backend.ear.transcribe, "lm_path", allow_varkw=True): ear_kw["lm_path"] = disc_p
            if rfmt == "verbose_json" and _callable_accepts_param(backend.ear.transcribe, "return_details"): ear_kw["return_details"] = True
            raw_res = backend.ear.transcribe(audio_bytes, **ear_kw)
            details = raw_res if isinstance(raw_res, dict) else (getattr(backend.ear, "last_result", None) if isinstance(getattr(backend.ear, "last_result", None), dict) else None)
            text = str(raw_res.get("text", "")) if isinstance(raw_res, dict) else str(raw_res)
            hdrs = {"X-Shobdo-Ear-Lm": _resolve_ear_lm_header(backend.ear, details, nbest_lm_requested=nb_req, discovered_kind=disc_kind)}
            if rfmt == "text": return self._send_bytes(200, text.encode("utf-8"), "text/plain; charset=utf-8", extra_headers=hdrs)
            if rfmt == "verbose_json":
                payload: dict[str, Any] = {"task": "transcribe", "language": vals["language"], "duration": round(_probe_wav_duration_s(audio_bytes), 3),
                                           "text": text, "model": vals["model"], "audio_bytes": len(audio_bytes), "segments": [],
                                           "lm_rescored": bool(details.get("lm_rescored", False)) if isinstance(details, dict) else bool(nb_req or False)}
                if filename is not None: payload["filename"] = filename
                if nb_req is not None: payload["nbest_lm"] = nb_req
                for k in ("lm_weight", "word_bonus"):
                    if k in vals: payload[k] = vals[k]
                    elif isinstance(details, dict) and k in details and math.isfinite(float(details[k])): payload[k] = float(details[k])
                if isinstance(details, dict):
                    if details.get("beam_size") is not None: payload["beam_size"] = int(details["beam_size"])
                    if isinstance(details.get("nbest"), list): payload["nbest"] = details["nbest"]
                return self._send_json(200, payload, extra_headers=hdrs)
            payload = {"text": text, "language": vals["language"], "model": vals["model"]}
            if nb_req is not None: payload["nbest_lm"] = nb_req
            if isinstance(details, dict) and "lm_rescored" in details: payload["lm_rescored"] = bool(details["lm_rescored"])
            self._send_json(200, payload, extra_headers=hdrs)

        def _handle_speech_stream(self, body: bytes) -> None:
            if backend.voice is None: return self._send_json(503, {"error": "Voice engine not loaded"})
            req = _parse_json_object(body)
            if not (text := str(req.get("input", "")).strip()): return self._send_json(400, {"error": "Missing 'input' text"})
            if not (16 <= (mc := _parse_positive_int("max_chunk_chars", req.get("max_chunk_chars", 220))) <= 2000): raise ValueError("max_chunk_chars must be within [16, 2000]")
            if (fmt := str(req.get("format", "wav")).strip().lower()) not in ("wav", "pcm16"): raise ValueError(f"Unsupported stream audio format {fmt!r}; expected 'wav' or 'pcm16'")
            vkw: dict[str, Any] = {"voice": str(req.get("voice", "female")), "speed": _parse_finite_float("speed", req.get("speed", 1.0), min_value=0.25, max_value=2.5)}
            if req.get("pitch_shift") is not None: vkw["pitch_shift"] = _parse_finite_float("pitch_shift", req["pitch_shift"], min_value=-12.0, max_value=12.0)
            if req.get("pitch_range") is not None: vkw["pitch_range"] = _parse_finite_float("pitch_range", req["pitch_range"], min_value=0.1, max_value=3.0)
            chunks, req_id = split_bangla_sentences(text, max_chars=mc), getattr(self, "_request_id", "")
            self._start_sse()
            t_all, tot_smp, tot_dur = time.perf_counter(), 0, 0.0
            for idx, seg in enumerate(chunks):
                t0 = time.perf_counter(); pcm, sr = backend.voice.speak(seg, **vkw)
                lat_ms, sr_i = round((time.perf_counter() - t0) * 1000.0, 3), int(sr)
                wav = encode_pcm16_wav_bytes(pcm, sample_rate=sr_i)
                ns = len(pcm) if hasattr(pcm, "__len__") else max(0, (len(wav) - 44) // 2)
                dur = round(ns / float(max(1, sr_i)), 4); tot_smp += ns; tot_dur += dur
                if not self._write_sse("audio_chunk", {
                    "index": idx, "total_chunks": len(chunks), "text": seg, "sample_rate": sr_i, "num_samples": ns, "duration_s": dur,
                    "latency_ms": lat_ms, "rtf": round(dur / max(1e-6, lat_ms / 1000.0), 2) if dur > 0 else 0.0,
                    "format": fmt, "audio_b64": base64.b64encode(wav if fmt == "wav" else wav[44:]).decode("ascii"), "request_id": req_id,
                }, event_id=f"{req_id}:{idx}"): return
            self._write_sse("done", {"total_chunks": len(chunks), "total_samples": tot_smp, "total_duration_s": round(tot_dur, 4),
                                     "total_latency_ms": round((time.perf_counter() - t_all) * 1000.0, 3), "request_id": req_id}, event_id=f"{req_id}:done")

        def _handle_sense_stream(self, body: bytes) -> None:
            if backend.sense is None: return self._send_json(503, {"error": "Sense engine not loaded"})
            req = _parse_json_object(body)
            if not (text := str(req.get("text", ""))).strip(): return self._send_json(400, {"error": "Missing 'text' string"})
            mode = str(req.get("mode", "<bn>"))
            beam, max_new = _parse_positive_int("beam_size", req.get("beam_size", 1)), _parse_positive_int("max_new_tokens", req.get("max_new_tokens", 128))
            c_ch, ov_ch = _parse_positive_int("chunk_chars", req.get("chunk_chars", 220)), int(req.get("overlap_chars", 36))
            if not (0 <= ov_ch < c_ch): raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < chunk_chars")
            from shobdo_sense.frontend import encode_source_chunks
            from shobdo_sense.streaming import stitch_overlap_words
            spans = [ct for _, _, ct in encode_source_chunks(text, mode, max_len=min(c_ch + 2, 384), overlap=ov_ch)] or [text]
            skw, req_id = {"mode": mode, "beam_size": beam, "max_new_tokens": max_new}, getattr(self, "_request_id", "")
            self._start_sse(extra_headers=_build_sense_act_headers(backend.sense, mode))
            t_all, stitched = time.perf_counter(), ""
            for idx, src in enumerate(spans):
                t0 = time.perf_counter(); out = str(backend.sense.run(src, **skw))
                stitched = out.strip() if not stitched else stitch_overlap_words(stitched, out.strip())
                if not self._write_sse("chunk", {"index": idx, "total_chunks": len(spans), "mode": mode, "src_chunk": src, "output": out,
                                                 "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3), "request_id": req_id}, event_id=f"{req_id}:{idx}"): return
            self._write_sse("done", {"mode": mode, "chunks": len(spans), "output": stitched,
                                     "total_latency_ms": round((time.perf_counter() - t_all) * 1000.0, 3), "request_id": req_id}, event_id=f"{req_id}:done")

        def _handle_speech(self, body: bytes) -> None:
            if backend.voice is None: return self._send_json(503, {"error": "Voice engine not loaded"})
            req = _parse_json_object(body)
            if not (text := str(req.get("input", "")).strip()): return self._send_json(400, {"error": "Missing 'input' text"})
            pcm, sr = backend.voice.speak(text, voice=str(req.get("voice", "female")), speed=float(req.get("speed", 1.0)), **{k: float(req[k]) for k in ("pitch_shift", "pitch_range") if k in req})
            self._send_bytes(200, encode_pcm16_wav_bytes(pcm, sample_rate=int(sr)), "audio/wav")

        def _handle_enhance(self, body: bytes) -> None:
            audio_b, req = self._raw_or_json(body, "audio/", "audio_b64", "Empty audio payload")
            sr_req = _parse_positive_int("sample_rate", req["sample_rate"]) if (req and req.get("sample_rate") is not None) else 16000
            fmt = str((req or {}).get("response_format", "json")).strip().lower()
            if fmt not in ("json", "wav"): raise ValueError("Field 'response_format' must be 'json' or 'wav'")
            samples, sr = _decode_pcm(audio_b, fallback_sr=sr_req)
            clr = _get_clear(); enhanced = clr.enhance_pcm(samples, sample_rate=sr); wav = encode_pcm16_wav_bytes(enhanced, sample_rate=sr)
            if fmt == "wav": return self._send_bytes(200, wav, "audio/wav")
            self._send_json(200, {"object": "audio_enhance", "sample_rate": sr, "num_samples": len(enhanced),
                                  "fallback_mode": bool(clr.fallback_mode), "audio_wav_b64": base64.b64encode(wav).decode("ascii"), "audio_bytes": len(wav)})

        def _handle_diarize(self, body: bytes) -> None:
            audio_b, req = self._raw_or_json(body, "audio/", "audio_b64", "Empty audio payload")
            sr_req = _parse_positive_int("sample_rate", req["sample_rate"]) if (req and req.get("sample_rate") is not None) else 16000
            dim, transcribe = int((req or {}).get("dim", 192)), bool((req or {}).get("transcribe", False))
            cth = _parse_finite_float("cluster_threshold", req["cluster_threshold"]) if (req and req.get("cluster_threshold") is not None) else None
            max_spk = _parse_positive_int("max_speakers", req["max_speakers"]) if (req and req.get("max_speakers") is not None) else 6
            samples, sr = _decode_pcm(audio_b, fallback_sr=sr_req); ech = _get_echo()
            self._send_json(200, ech.diarize_and_transcribe(samples, ear_runtime=backend.ear, sample_rate=sr) if (transcribe and backend.ear is not None)
                            else ech.diarize_audio(samples, sample_rate=sr, dim=dim, cluster_threshold=cth, max_speakers=max_spk))

        def _handle_verify(self, body: bytes) -> None:
            req = _parse_json_object(body)
            sr_req = _parse_positive_int("sample_rate", req["sample_rate"]) if req.get("sample_rate") is not None else 16000
            pcm_a, sr_a = _decode_pcm(_decode_base64_payload(req.get("audio_a_b64"), "audio_a_b64"), fallback_sr=sr_req)
            pcm_b, _ = _decode_pcm(_decode_base64_payload(req.get("audio_b_b64"), "audio_b_b64"), fallback_sr=sr_a)
            th = _parse_finite_float("threshold", req["threshold"], min_value=-1.0, max_value=1.0) if req.get("threshold") is not None else None
            self._send_json(200, _get_echo().verify(pcm_a, pcm_b, sample_rate=sr_a, dim=int(req.get("dim", 192)), threshold=th))

        def _handle_sense(self, body: bytes) -> None:
            if backend.sense is None: return self._send_json(503, {"error": "Sense engine not loaded"})
            req = _parse_json_object(body); text, mode = str(req.get("text", "")), str(req.get("mode", "<bn>"))
            skw = {"mode": mode, **{k: int(req[k]) for k in ("beam_size", "max_new_tokens") if k in req}}
            self._send_json(200, {"output": backend.sense.run(text, **skw), "mode": mode}, extra_headers=_build_sense_act_headers(backend.sense, mode))

        def _handle_ocr(self, body: bytes) -> None:
            if backend.read is None: return self._send_json(503, {"error": "Read OCR engine not loaded"})
            img_bytes = body
            if "application/json" in (self.headers.get("Content-Type") or "").lower():
                raw_b64 = _parse_json_object(body).get("image_b64")
                if not isinstance(raw_b64, str) or not raw_b64: return self._send_json(400, {"error": "Missing 'image_b64' string"})
                img_bytes = base64.b64decode(raw_b64, validate=True)
            if not img_bytes: return self._send_json(400, {"error": "Empty image payload"})
            lines = backend.read.read_image(img_bytes)
            self._send_json(200, {"lines": lines, "text": "\n".join(x["text"] for x in lines)})

        def _handle_embeddings(self, body: bytes) -> None:
            req = _parse_json_object(body); raw_in = req.get("input")
            if isinstance(raw_in, str): texts = [raw_in]
            elif isinstance(raw_in, list) and raw_in and all(isinstance(x, str) for x in raw_in): texts = list(raw_in)
            else: return self._send_json(400, {"error": "Expected non-empty string or list of strings for 'input'"})
            dim, binary_f, emb = int(req.get("dim", 384)), bool(req.get("binary", False)), _get_embed()
            vecs, ptoks = emb.encode_batch(texts, dim=dim, binary=binary_f), sum(max(1, len(t.split())) for t in texts)
            self._send_json(200, {
                "object": "list", "model": "shobdo-embed-v1", "dim": dim, "binary": binary_f, "fallback_mode": bool(emb.fallback_mode),
                "data": [{"object": "embedding", "index": i, "embedding": v.hex() if isinstance(v, (bytes, bytearray)) else v} for i, v in enumerate(vecs)],
                "usage": {"prompt_tokens": ptoks, "total_tokens": ptoks},
            })

        def _handle_rag_index(self, body: bytes) -> None:
            req = _parse_json_object(body)
            if not isinstance(docs := req.get("documents"), list) or not docs: return self._send_json(400, {"error": "Expected non-empty 'documents' array"})
            if bool(req.get("reset", False)):
                with ext_lock: ext_cache.pop("rag", None)
                if getattr(backend, "rag", None) is not None:
                    from shobdo.rag import ShobdoRAGIndex
                    backend.rag = ShobdoRAGIndex(embedder=_get_embed())
            idx = _get_rag(); added = idx.add_documents(docs)
            self._send_json(200, {"object": "rag_index_result", "indexed_ids": added, "indexed_count": len(added), "total_documents": idx.count()})

        def _handle_rag_query(self, body: bytes) -> None:
            req = _parse_json_object(body)
            if not (q := str(req.get("query", "")).strip()): return self._send_json(400, {"error": "Missing non-empty 'query' string"})
            idx = _get_rag()
            hits = idx.search(q, top_k=int(req.get("top_k", 5)), dim=int(req.get("dim", 384)), alpha=float(req.get("alpha", 0.5)),
                              mode=str(req.get("mode", "hybrid")), use_binary_shortlist=req.get("use_binary_shortlist"))
            self._send_json(200, {"object": "list", "query": q, "total_documents": idx.count(), "count": len(hits), "results": hits})

        def _handle_guard_scan(self, body: bytes) -> None:
            req, gd = _parse_json_object(body), _get_guard()
            if "texts" in req:
                if not isinstance(ts := req.get("texts"), list) or not ts or not all(isinstance(t, str) for t in ts):
                    return self._send_json(400, {"error": "Expected non-empty string array for 'texts'"})
                return self._send_json(200, {"results": gd.scan_batch(ts)})
            if not isinstance(req.get("text"), str): return self._send_json(400, {"error": "Missing 'text' string"})
            self._send_json(200, gd.scan(req["text"]))

        def _handle_guard_redact(self, body: bytes) -> None:
            req = _parse_json_object(body)
            if not isinstance(req.get("text"), str): return self._send_json(400, {"error": "Missing 'text' string"})
            self._send_json(200, _get_guard().redact(req["text"], mask_format=str(req.get("mask_format", "[REDACTED:{type}]"))))

        def _handle_doc_extract(self, body: bytes) -> None:
            di = _get_doc_intel()
            if "application/json" in (self.headers.get("Content-Type") or "").lower():
                req = _parse_json_object(body); rf = bool(req.get("redact", False))
                if isinstance(req.get("lines"), list): out = di.extract_from_lines(req["lines"], redact=rf)
                elif isinstance(req.get("text"), str) and req["text"].strip(): out = di.extract(req["text"], redact=rf)
                elif isinstance(req.get("image_b64"), str) and req["image_b64"]: out = di.extract(base64.b64decode(req["image_b64"], validate=True), redact=rf)
                else: return self._send_json(400, {"error": "Provide 'text', 'lines', or 'image_b64'"})
            else:
                if not body: return self._send_json(400, {"error": "Empty document payload"})
                out = di.extract(body)
            self._send_json(200, out)

        def _handle_bridge_embed(self, body: bytes) -> None:
            req, br = _parse_json_object(body), _get_bridge()
            mod, dim, binary_f, sr_req = str(req.get("modality", "text")).strip().lower(), int(req.get("dim", 384)), bool(req.get("binary", False)), int(req.get("sample_rate", 16000))
            vecs = br.encode_text([str(x) for x in req["texts"]], dim=dim) if (mod == "text" and isinstance(req.get("texts"), list) and req["texts"]) else [_encode_bridge(br, mod, req, dim=dim, sample_rate=sr_req)]
            items = [{"object": "embedding", "index": i, "embedding": br.binarize(v).hex() if binary_f else v} for i, v in enumerate(vecs)]
            self._send_json(200, {"object": "list", "model": "shobdo-bridge-v1", "modality": mod, "dim": dim, "binary": binary_f, "fallback_mode": bool(br.fallback_mode), "data": items})

        def _handle_bridge_search(self, body: bytes) -> None:
            req, br = _parse_json_object(body), _get_bridge()
            qm, cm = str(req.get("query_modality", "text")).strip().lower(), str(req.get("candidate_modality", "text")).strip().lower()
            dim, top_k, sr_req = int(req.get("dim", 384)), _parse_positive_int("top_k", req.get("top_k", 5)), int(req.get("sample_rate", 16000))
            qv = _encode_bridge(br, qm, {"text": req.get("query_text", req.get("text")), "audio_b64": req.get("query_audio_b64", req.get("audio_b64")), "image_b64": req.get("query_image_b64", req.get("image_b64")), "sample_rate": sr_req}, dim=dim, sample_rate=sr_req)
            if not isinstance(cands := req.get("candidates"), list) or not cands: raise ValueError("Expected non-empty 'candidates' list")
            c_vecs = [_encode_bridge(br, "text", {"text": c}, dim=dim, sample_rate=sr_req) if isinstance(c, str)
                      else (_encode_bridge(br, str(c.get("modality", cm)), c, dim=dim, sample_rate=sr_req) if isinstance(c, dict) else (_ for _ in ()).throw(ValueError("Each candidate must be a string or object")))
                      for c in cands]
            self._send_json(200, {"object": "list", "model": "shobdo-bridge-v1", "query_modality": qm, "dim": dim, "fallback_mode": bool(br.fallback_mode), "results": br.cross_modal_search(qv, c_vecs, top_k=top_k)})

        def _handle_vibe_analyze(self, body: bytes) -> None:
            req, vb = _parse_json_object(body), _get_vibe()
            if "texts" in req:
                if not isinstance(ts := req.get("texts"), list) or not ts or not all(isinstance(t, str) for t in ts):
                    return self._send_json(400, {"error": "Expected non-empty string array for 'texts'"})
                return self._send_json(200, {"object": "list", "model": "shobdo-vibe-v1", "fallback_mode": bool(vb.fallback_mode), "results": vb.analyze_batch(ts)})
            if not isinstance(req.get("text"), str): return self._send_json(400, {"error": "Missing 'text' string"})
            self._send_json(200, {**vb.analyze(req["text"]), "model": "shobdo-vibe-v1"})

        def _handle_rerank(self, body: bytes) -> None:
            req = _parse_json_object(body)
            if not isinstance(q := req.get("query"), str) or not q.strip():
                return self._send_json(400, {"error": "Missing non-empty 'query' string"})
            raw_docs = req.get("documents") if "documents" in req else req.get("docs")
            if not isinstance(raw_docs, list) or not raw_docs or not all(isinstance(d, str) for d in raw_docs):
                return self._send_json(400, {"error": "Expected non-empty string array for 'documents' or 'docs'"})
            top_k = _parse_positive_int("top_k", req["top_k"]) if req.get("top_k") is not None else len(raw_docs)
            rk = _get_rank()
            results = rk.rerank(q, raw_docs, top_k=top_k)
            self._send_json(200, {"object": "list", "model": "shobdo-rank-v1", "query": q, "top_k": min(top_k, len(raw_docs)), "fallback_mode": bool(rk.fallback_mode), "results": results})

        def _handle_pipeline_call_audit(self, body: bytes) -> None:
            t0 = time.perf_counter()
            audio_b, req = self._raw_or_json(body, "audio/", "audio_b64", "Empty audio payload")
            sr_req = _parse_positive_int("sample_rate", req["sample_rate"]) if (req and req.get("sample_rate") is not None) else 16000
            max_spk = _parse_positive_int("max_speakers", req["max_speakers"]) if (req and req.get("max_speakers") is not None) else 6
            samples, sr = _decode_pcm(audio_b, fallback_sr=sr_req)
            clr, ech, vb, gd = _get_clear(), _get_echo(), _get_vibe(), _get_guard()
            enhanced = clr.enhance_pcm(samples, sample_rate=sr)
            diar = ech.diarize_audio(enhanced, sample_rate=sr, max_speakers=max_spk)
            turns: list[dict[str, Any]] = []
            for seg in diar.get("segments", []):
                s_idx = max(0, int(round(float(seg.get("start_s", 0.0)) * sr)))
                e_idx = min(len(enhanced), int(round(float(seg.get("end_s", 0.0)) * sr)))
                seg_pcm = enhanced[s_idx:e_idx]
                seg_text = ""
                if backend.ear is not None and seg_pcm:
                    ear_out = backend.ear.transcribe(seg_pcm, sample_rate=sr)
                    seg_text = str(ear_out.get("text", "") if isinstance(ear_out, dict) else ear_out)
                turns.append({**seg, "text": seg_text, "vibe": vb.analyze(seg_text), "guard": gd.scan(seg_text)})
            transcript = " ".join(t["text"] for t in turns if t["text"]).strip()
            ov_vibe, ov_guard = vb.analyze(transcript), gd.scan(transcript)
            redacted = str(gd.redact(transcript).get("redacted_text", transcript))
            max_urg = max([float(ov_vibe["urgency"]), *(float(t["vibe"]["urgency"]) for t in turns)], default=0.0)
            self._send_json(200, {
                "object": "call_center_audit", "pipeline": "call_center_audit", "sample_rate": sr,
                "duration_s": float(diar.get("duration_s", round(len(samples) / float(max(1, sr)), 3))),
                "num_speakers": int(diar.get("num_speakers", 0)), "speakers": list(diar.get("speakers", [])),
                "turns": turns, "transcript": transcript, "redacted_transcript": redacted,
                "vibe": ov_vibe, "guard": ov_guard, "pii_count": len(ov_guard.get("pii_spans", [])),
                "max_urgency": round(max_urg, 6),
                "escalation_recommended": bool(max_urg >= 0.7 or not ov_guard.get("safe", True)),
                "ear_loaded": backend.ear is not None, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            })

        def _handle_v3_pharma_ground(self, body: bytes) -> None:
            req = _parse_json_object(body)
            raw_name = req.get("name") if "name" in req else (req.get("brand") if "brand" in req else req.get("query"))
            if not isinstance(raw_name, str) or not raw_name.strip():
                return self._send_json(400, {"error": "Missing non-empty 'name' or 'brand' string"})
            self._send_json(200, _get_v3().ground_medicine(raw_name))

        def _handle_v3_prescription_explain(self, body: bytes) -> None:
            req = _parse_json_object(body)
            if "medicines" not in req or not isinstance(req["medicines"], list):
                return self._send_json(400, {"error": "Expected 'medicines' array in prescription JSON"})
            self._send_json(200, _get_v3().explain_prescription(req))

        def _handle_v3_error_anatomy(self, body: bytes) -> None:
            from shobdo_v3.error_anatomy import analyze_asr_errors

            req = _parse_json_object(body)
            split_name = req.get("split_name", "custom")
            if not isinstance(split_name, str) or not split_name.strip():
                return self._send_json(400, {"error": "'split_name' must be a non-empty string"})
            pairs: list[tuple[str, str]] = []
            if "pairs" in req:
                raw_pairs = req["pairs"]
                if not isinstance(raw_pairs, list) or not raw_pairs:
                    return self._send_json(400, {"error": "'pairs' must be a non-empty list of {'ref', 'hyp'} objects"})
                for idx, item in enumerate(raw_pairs):
                    if not isinstance(item, dict) or not isinstance(item.get("ref"), str) or not isinstance(item.get("hyp"), str):
                        return self._send_json(400, {"error": f"Invalid pair at index {idx}: expected string 'ref' and 'hyp' fields"})
                    pairs.append((item["ref"], item["hyp"]))
            elif "ref" in req or "hyp" in req:
                if not isinstance(req.get("ref"), str) or not isinstance(req.get("hyp"), str):
                    return self._send_json(400, {"error": "Expected string 'ref' and 'hyp' fields"})
                pairs.append((req["ref"], req["hyp"]))
            else:
                return self._send_json(400, {"error": "Expected non-empty 'pairs' array or 'ref'/'hyp' strings"})
            self._send_json(200, analyze_asr_errors(pairs, split_name=split_name.strip()))

        def _handle_v3_dictate(self, body: bytes, query: str = "") -> None:
            audio_bytes, vals, filename = self._parse_audio_request(body, query, require_audio=False, default_model="shobdo-v3-asr-mobile")
            dry_run = bool(vals.get("dry_run", False))
            if audio_bytes is None and not dry_run:
                raise ValueError("Missing audio payload ('file', 'audio_b64', or raw WAV bytes) when dry_run is false")
            rfmt = vals["response_format"]
            if rfmt not in _V3_ASR_FORMATS:
                raise ValueError(f"Field 'response_format' must be one of {sorted(_V3_ASR_FORMATS)}, got {rfmt!r}")
            try:
                from shobdo_v3.dictation import DICTATION_TIERS, OfflineDictationPipeline
            except ImportError as exc:
                return self._send_json(503, {"error": f"Shobdo v3 dictation runtime unavailable: {exc}"})
            tier = str(vals.get("tier") or "mobile-q5_0").strip().lower()
            if tier not in DICTATION_TIERS:
                raise ValueError(f"Unsupported tier {tier!r}; expected one of {tuple(DICTATION_TIERS)}")
            backend_name = str(vals.get("backend") or "auto").strip().lower()
            postproc = bool(vals.get("postprocess", True))
            spoken_punct = bool(vals.get("spoken_punctuation", postproc))
            dedup = bool(vals.get("dedup", postproc))
            try:
                with _temp_wav_file(audio_bytes) as wav_path:
                    res = OfflineDictationPipeline(repo_id=DICTATION_TIERS[tier]["repo"], tier=tier).transcribe_audio(
                        wav_path,
                        backend=backend_name,
                        spoken_punctuation=spoken_punct,
                        dedup=dedup,
                        dry_run=dry_run,
                        expected_sha256=vals.get("expected_sha256"),
                    )
            except (FileNotFoundError, ImportError, RuntimeError) as exc:
                return self._send_json(503, {"error": f"Shobdo v3 dictation unavailable: {exc}"})
            payload = {**res, "audio_bytes": len(audio_bytes) if audio_bytes is not None else 0}
            if filename is not None:
                payload["filename"] = filename
            self._send_v3_asr_formatted(
                rfmt,
                text=str(res.get("text", "")),
                duration_s=float(res.get("duration_s", 0.0)),
                raw_segments=res.get("segments") if isinstance(res.get("segments"), list) else None,
                json_payload=payload,
                extra_headers={"X-Shobdo-V3-Tier": str(res.get("tier", tier))},
            )

        def _handle_v3_cascade(self, body: bytes, query: str = "") -> None:
            audio_bytes, vals, filename = self._parse_audio_request(body, query, require_audio=False, default_model="shobdo-v3-cascade")
            dry_run = bool(vals.get("dry_run", False))
            if audio_bytes is None and not dry_run:
                raise ValueError("Missing audio payload ('file', 'audio_b64', or raw WAV bytes) when dry_run is false")
            rfmt = vals["response_format"]
            if rfmt not in _V3_ASR_FORMATS:
                raise ValueError(f"Field 'response_format' must be one of {sorted(_V3_ASR_FORMATS)}, got {rfmt!r}")
            try:
                from shobdo_v3.cascade import CascadeRouter
                from shobdo_v3.postprocess import postprocess_dictation_text
            except ImportError as exc:
                return self._send_json(503, {"error": f"Shobdo v3 cascade runtime unavailable: {exc}"})
            thr = float(vals.get("threshold", 0.72))
            use_rover = bool(vals.get("use_rover", True))
            try:
                with _temp_wav_file(audio_bytes) as wav_path:
                    res = CascadeRouter(threshold=thr, use_rover=use_rover).transcribe(
                        wav_path,
                        dry_run=dry_run,
                        draft_override=vals.get("draft_override"),
                        flagship_override=vals.get("flagship_override"),
                    )
            except (FileNotFoundError, ImportError, RuntimeError) as exc:
                return self._send_json(503, {"error": f"Shobdo v3 cascade unavailable: {exc}"})
            text = str(res.get("text", ""))
            if vals.get("postprocess") is True:
                text = postprocess_dictation_text(text, spoken_punctuation=True, dedup=True)
            dur_s = round(_probe_wav_duration_s(audio_bytes), 3) if audio_bytes else 0.0
            payload = {**res, "text": text, "dry_run": dry_run, "audio_bytes": len(audio_bytes) if audio_bytes is not None else 0}
            if filename is not None:
                payload["filename"] = filename
            self._send_v3_asr_formatted(
                rfmt,
                text=text,
                duration_s=dur_s,
                raw_segments=None,
                json_payload=payload,
                extra_headers={"X-Shobdo-V3-Tier": str(res.get("tier_used", "mobile"))},
            )

        def _handle_post(self, path: str, query: str = "") -> None:
            if (body := self._read_bounded_body()) is None: return
            try:
                if path == "/v1/audio/speech": return self._handle_speech(body)
                if path == "/v1/audio/speech/stream": return self._handle_speech_stream(body)
                if path == "/v1/audio/transcriptions": return self._handle_transcriptions(body, query)
                if path == "/v1/audio/enhance": return self._handle_enhance(body)
                if path == "/v1/audio/diarize": return self._handle_diarize(body)
                if path == "/v1/audio/verify": return self._handle_verify(body)
                if path == "/v1/sense": return self._handle_sense(body)
                if path == "/v1/sense/stream": return self._handle_sense_stream(body)
                if path == "/v1/ocr": return self._handle_ocr(body)
                if path == "/v1/embeddings": return self._handle_embeddings(body)
                if path == "/v1/rag/index": return self._handle_rag_index(body)
                if path == "/v1/rag/query": return self._handle_rag_query(body)
                if path == "/v1/guard/scan": return self._handle_guard_scan(body)
                if path == "/v1/guard/redact": return self._handle_guard_redact(body)
                if path == "/v1/ocr/extract-document": return self._handle_doc_extract(body)
                if path == "/v1/bridge/embed": return self._handle_bridge_embed(body)
                if path == "/v1/bridge/search": return self._handle_bridge_search(body)
                if path == "/v1/pipeline/speech-to-speech": return self._handle_speech_to_speech(body)
                if path == "/v1/pipeline/ocr-to-speech": return self._handle_ocr_to_speech(body)
                if path == "/v1/vibe/analyze": return self._handle_vibe_analyze(body)
                if path == "/v1/rerank": return self._handle_rerank(body)
                if path == "/v1/pipelines/call-audit": return self._handle_pipeline_call_audit(body)
                if path == "/v3/pharma/ground": return self._handle_v3_pharma_ground(body)
                if path == "/v3/prescription/explain": return self._handle_v3_prescription_explain(body)
                if path == "/v3/asr/error-anatomy": return self._handle_v3_error_anatomy(body)
                if path == "/v3/audio/dictate": return self._handle_v3_dictate(body, query)
                if path == "/v3/audio/cascade": return self._handle_v3_cascade(body, query)
                self._send_json(404, {"error": f"Unknown route: {path}"})
            except (FileNotFoundError, ImportError) as exc: self._send_json(503, {"error": f"Required model or runtime unavailable: {exc}"})
            except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError, binascii.Error) as exc: self._send_json(400, {"error": str(exc)})
            except Exception as exc: self._send_json(500, {"error": str(exc)})

        def _dispatch(self, is_post: bool) -> None:
            self._request_t0, self._last_status, self._metrics_recorded = time.perf_counter(), 500, False
            self._auth_tenant_id, self._rate_remaining, self._request_id = None, None, resolve_request_id(self.headers.get("X-Request-ID"))
            parts = urlsplit(self.path); self._request_path = parts.path
            try:
                if not self._check_rate_limit() or not self._check_billing_auth(parts.path): return
                self._handle_post(parts.path, parts.query) if is_post else self._handle_get(parts.path, parts.query)
            except Exception as exc: self._send_json(500, {"error": str(exc)})
            finally: self._record_metrics_once(parts.path)

        def do_GET(self) -> None: self._dispatch(False)
        def do_POST(self) -> None: self._dispatch(True)

    return _ShobdoHandler


def _parse_kv_floats(summary: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in str(summary or "").split(";"):
        if "=" not in part:
            continue
        key, val = part.split("=", 1)
        key = key.strip()
        if not key:
            continue
        try:
            fval = float(val.strip())
        except ValueError:
            continue
        if math.isfinite(fval):
            out[key] = round(fval, 4)
    return out


def _metric_higher_is_better(metric_name: str) -> bool:
    low = str(metric_name or "").strip().lower()
    if low.endswith(("_wer_pct", "_cer_pct")) or low == "perplexity":
        return False
    return True


def build_v3_leaderboard_payload(repo_root: Path | None = None) -> dict[str, Any]:
    """Read live verified v3 autoresearch TSV, DAG JSON, and 6/6 SOTA benchmark JSON."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    tsv_path = root / "autoresearch" / "v3_results.tsv"
    graph_path = root / "autoresearch" / "v3_graph.json"
    sota_path = root / "results" / "v3" / "v3-sota-bench-02" / "eval_metrics.json"

    tsv_rows: list[dict[str, str]] = []
    if tsv_path.is_file():
        lines = [ln for ln in tsv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            headers = lines[0].split("\t")
            for ln in lines[1:]:
                vals = ln.split("\t")
                tsv_rows.append({h: (vals[i] if i < len(vals) else "") for i, h in enumerate(headers)})

    track_bests: dict[str, dict[str, Any]] = {}
    for row in tsv_rows:
        status = str(row.get("status", "")).strip().upper()
        if status not in ("KEEP", "BASELINE"):
            continue
        track = str(row.get("track", "")).strip()
        metric = str(row.get("primary_metric", "")).strip()
        if not track or not metric:
            continue
        try:
            pval = float(str(row.get("primary_val", "")).strip())
        except ValueError:
            continue
        if not math.isfinite(pval):
            continue
        higher = _metric_higher_is_better(metric)
        prev = track_bests.get(track)
        if prev is None or (pval > prev["primary_val"] if higher else pval < prev["primary_val"]):
            track_bests[track] = {
                "exp_id": row.get("exp_id", ""),
                "track": track,
                "status": status,
                "hf_repo": row.get("hf_repo", ""),
                "hf_subdir": row.get("hf_subdir", ""),
                "gpu": row.get("gpu", ""),
                "step_or_epoch": row.get("step_or_epoch", ""),
                "primary_metric": metric,
                "primary_val": round(pval, 4),
                "higher_is_better": higher,
                "split_metrics": _parse_kv_floats(row.get("secondary_summary", "")),
                "hypothesis": row.get("hypothesis", ""),
            }

    graph_obj: dict[str, Any] = {}
    if graph_path.is_file():
        try:
            loaded = json.loads(graph_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                graph_obj = loaded
        except Exception:
            graph_obj = {}

    nodes = graph_obj.get("nodes") if isinstance(graph_obj.get("nodes"), dict) else {}
    frontier_ids = graph_obj.get("pareto_frontier") if isinstance(graph_obj.get("pareto_frontier"), list) else []
    pareto_frontier: list[dict[str, Any]] = []
    for eid in frontier_ids:
        node = nodes.get(eid) if isinstance(nodes, dict) else None
        if isinstance(node, dict):
            sz = node.get("model_size_mb")
            cwer = node.get("composite_wer")
            pareto_frontier.append({
                "exp_id": str(node.get("exp_id", eid)),
                "track": str(node.get("track", "")),
                "status": str(node.get("status", "")),
                "hf_repo": str(node.get("hf_repo", "")),
                "model_size_mb": round(float(sz), 2) if isinstance(sz, (int, float)) and math.isfinite(float(sz)) else None,
                "composite_wer": round(float(cwer), 4) if isinstance(cwer, (int, float)) and math.isfinite(float(cwer)) else None,
                "split_wers": dict(node.get("split_wers") or {}) if isinstance(node.get("split_wers"), dict) else {},
            })
        else:
            pareto_frontier.append({"exp_id": str(eid)})

    sota_obj: dict[str, Any] = {}
    if sota_path.is_file():
        try:
            loaded_sota = json.loads(sota_path.read_text(encoding="utf-8"))
            if isinstance(loaded_sota, dict):
                sota_obj = loaded_sota
        except Exception:
            sota_obj = {}

    asr_map = sota_obj.get("asr") if isinstance(sota_obj.get("asr"), dict) else {}
    sota_models: list[dict[str, Any]] = []
    splits_seen: list[str] = []
    for model_id, entry in asr_map.items():
        if not isinstance(entry, dict):
            continue
        metrics_map = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
        split_wers: dict[str, float] = {}
        split_cers: dict[str, float] = {}
        for sp_name, sp_vals in metrics_map.items():
            if sp_name not in splits_seen:
                splits_seen.append(str(sp_name))
            if not isinstance(sp_vals, dict):
                continue
            w = sp_vals.get("wer_pct")
            c = sp_vals.get("cer_pct")
            if isinstance(w, (int, float)) and math.isfinite(float(w)):
                split_wers[str(sp_name)] = round(float(w), 2)
            if isinstance(c, (int, float)) and math.isfinite(float(c)):
                split_cers[str(sp_name)] = round(float(c), 2)
        comp = round(sum(split_wers.values()) / float(len(split_wers)), 2) if split_wers else None
        sota_models.append({
            "model_id": str(model_id),
            "status": str(entry.get("status", "unknown")),
            "composite_wer_pct": comp,
            "split_wers": split_wers,
            "split_cers": split_cers,
        })
    sota_models.sort(key=lambda it: (it["composite_wer_pct"] is None, it["composite_wer_pct"] if it["composite_wer_pct"] is not None else 0.0))

    models_ok = sum(1 for m in sota_models if m["status"] == "ok")
    env = sota_obj.get("environment") if isinstance(sota_obj.get("environment"), dict) else {}
    cfg = sota_obj.get("config") if isinstance(sota_obj.get("config"), dict) else {}

    return {
        "status": "ok",
        "sources": {
            "results_tsv": tsv_path.is_file(),
            "graph_json": graph_path.is_file(),
            "sota_bench_json": sota_path.is_file(),
        },
        "total_experiments": len(tsv_rows),
        "updated_at_utc": graph_obj.get("updated_at_utc"),
        "track_bests": track_bests,
        "pareto_frontier": pareto_frontier,
        "sota_comparison": {
            "models_ok": models_ok,
            "total_models": len(sota_models),
            "eval_n_asr": cfg.get("eval_n_asr"),
            "gpu": env.get("gpu"),
            "generated_at_utc": sota_obj.get("generated_at_utc"),
            "splits": splits_seen,
            "models": sota_models,
        },
    }


def create_server(
    host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, backend: ShobdoBackend | None = None, *,
    models_dir: Path | str | None = None, metrics: ServerMetrics | None = None, rate_limit_rps: float = 0.0,
    rate_limit_burst: int = 20, billing: Any | None = None, require_api_key: bool | None = None,
) -> ThreadingHTTPServer:
    """Create a local-only threaded HTTP server (default 127.0.0.1:8080)."""
    active_backend, active_metrics = backend or ShobdoBackend(), metrics if metrics is not None else ServerMetrics()
    limiter = TokenBucketRateLimiter(rate_limit_rps, burst=rate_limit_burst) if float(rate_limit_rps) > 0.0 else None
    eff_key = bool(require_api_key) if require_api_key is not None else (os.environ.get("SHOBDO_REQUIRE_API_KEY", "").strip().lower() in ("1", "true", "yes"))
    srv = ThreadingHTTPServer((host, int(port)), _make_handler(active_backend, host=host, models_dir=models_dir, metrics=active_metrics, rate_limiter=limiter, billing=billing, require_api_key=eff_key))
    srv.metrics, srv.shobdo_backend = active_metrics, active_backend  # type: ignore[attr-defined]
    return srv


__all__ = ["DEFAULT_HOST", "DEFAULT_METRICS_RING_SIZE", "DEFAULT_PORT", "MAX_REQUEST_BYTES", "MultipartPart", "ServerMetrics", "ShobdoBackend", "build_v3_leaderboard_payload", "create_server", "parse_multipart_form_data"]
