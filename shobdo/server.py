"""Zero-dependency OpenAI-compatible local HTTP server (`shobdo serve`, 127.0.0.1 default, 25 MB hard cap)."""

from __future__ import annotations

import base64
import binascii
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import math
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

from shobdo._version import __model_schema_version__, __version__
from shobdo.hub import DEFAULT_CACHE_DIR, DEFAULT_REGISTRY_PATH, MAX_FILE_BYTES
from shobdo.pipeline import CalibratedRepairGuard, ShobdoPipeline
from shobdo.voice import encode_pcm16_wav_bytes

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
MAX_REQUEST_BYTES = 25 * 1024 * 1024
MAX_CHUNK_LINE_BYTES = 4096
MAX_TRAILER_LINES = 64
DEFAULT_METRICS_RING_SIZE = 1024

_KNOWN_ENDPOINTS = frozenset({
    "/health",
    "/v1/health",
    "/v1/models",
    "/v1/metrics",
    "/v1/audio/speech",
    "/v1/audio/transcriptions",
    "/v1/sense",
    "/v1/ocr",
    "/v1/pipeline/speech-to-speech",
    "/v1/pipeline/ocr-to-speech",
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
    parsed = json.loads(body.decode("utf-8"))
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
):
    resolved_models_dir = _resolve_models_dir(models_dir if models_dir is not None else backend.models_dir)
    loopback_only = _is_loopback_host(host)
    server_metrics = metrics if metrics is not None else ServerMetrics()

    class _ShobdoHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self._last_status = int(status)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Shobdo-Version", __version__)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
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
            self._last_status = 500
            parts = urlsplit(self.path)
            try:
                self._handle_get(parts.path, parts.query)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                server_metrics.record(parts.path, self._last_status, elapsed_ms)

        def do_POST(self) -> None:
            t0 = time.perf_counter()
            self._last_status = 500
            parts = urlsplit(self.path)
            try:
                self._handle_post(parts.path)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                server_metrics.record(parts.path, self._last_status, elapsed_ms)

    return _ShobdoHandler


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    backend: ShobdoBackend | None = None,
    *,
    models_dir: Path | str | None = None,
    metrics: ServerMetrics | None = None,
) -> ThreadingHTTPServer:
    """Create a local-only threaded HTTP server (default 127.0.0.1:8080)."""
    active_backend = backend or ShobdoBackend()
    active_metrics = metrics if metrics is not None else ServerMetrics()
    handler_cls = _make_handler(
        active_backend,
        host=host,
        models_dir=models_dir,
        metrics=active_metrics,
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
    "ServerMetrics",
    "ShobdoBackend",
    "create_server",
]
