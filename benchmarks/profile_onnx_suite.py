#!/usr/bin/env python3
"""Production ONNX suite profiler and cryptographic invariant auditor for Shobdo v1.0.0.

Zero mandatory third-party dependencies:
  - Always audits exact file sizes (<30 MB edge cap), SHA-256 checksums, and ONNX graph
    anatomy (0 ConvInteger, 0 MatMulNBits, op counts, parameter counts) via `onnx` when
    installed or Shobdo's pure-Python protobuf parser otherwise.
  - Runs live multi-thread (1T, 2T, 4T) CPU latency/throughput microbenchmarks when
    `onnxruntime` + `numpy` + local models are available (`--mode auto` / `--mode live`),
    or falls back deterministically to manifest & committed telemetry profiling
    (`--mode manifest`) with zero fabricated numbers.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import importlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo._version import __model_schema_version__, __version__
from shobdo.doctor import V1_METADATA_FILES, V1_ONNX_SHARDS, V1_REGISTRY_TARGETS, resolve_models_dir
from shobdo.hub import DEFAULT_REGISTRY_PATH, MAX_FILE_BYTES, sha256_file
from shobdo_interp.cross_modal import audit_onnx_graph_anatomy

DEFAULT_THREADS: tuple[int, ...] = (1, 2, 4)
DEFAULT_TELEMETRY_PATH = REPO_ROOT / "results" / "telemetry" / "interp_deep_v1.json"

_ENGINE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "voice_v2_lite",
        "label": "Voice v2.0 Lite",
        "family": "voice",
        "artifacts": ("shobdo-voice-v2-lite-int8.onnx",),
        "artifact_display": "`shobdo-voice-v2-lite-int8.onnx`",
    },
    {
        "key": "voice_v2_pro",
        "label": "Voice v2.0 Pro-A SF+",
        "family": "voice",
        "artifacts": ("shobdo-voice-v2-pro-int8.onnx",),
        "artifact_display": "`shobdo-voice-v2-pro-int8.onnx`",
    },
    {
        "key": "sense_v2",
        "label": "Sense v2.0 (10-Mode)",
        "family": "sense",
        "artifacts": ("shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx"),
        "artifact_display": "`shobdo-sense-{encoder,decoder}-int8.onnx`",
    },
    {
        "key": "ear_v12_fc22",
        "label": "Ear FC22 v1.3 (320 ms)",
        "family": "ear",
        "artifacts": ("shobdo-ear-fc22-int8.onnx",),
        "artifact_display": "`shobdo-ear-fc22-int8.onnx`",
    },
    {
        "key": "read_v2",
        "label": "Read v2.1 (DBNet+SVTR)",
        "family": "read",
        "artifacts": ("shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx"),
        "artifact_display": "`shobdo-read-{det,rec}-int8.onnx`",
    },
)


def _safe_round(value: float, digits: int = 3) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite metric value: {value!r}")
    return round(float(value), digits)


def _percentile_sorted(sorted_vals: Sequence[float], pct: float) -> float:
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


def _probe_module(name: str, *, include_providers: bool = False) -> dict[str, Any]:
    try:
        mod = importlib.import_module(name)
    except Exception:
        info: dict[str, Any] = {"installed": False, "version": None}
        if include_providers:
            info["providers"] = []
        return info

    ver = getattr(mod, "__version__", None)
    info = {"installed": True, "version": str(ver) if ver is not None else "unknown"}
    if include_providers:
        getter = getattr(mod, "get_available_providers", None)
        try:
            providers = [str(p) for p in getter()] if callable(getter) else []
        except Exception:
            providers = []
        info["providers"] = providers
    return info


def parse_threads_spec(spec: str | Sequence[int]) -> list[int]:
    """Parse a comma-separated thread list (e.g. '1,2,4') or integer sequence into sorted unique positive ints."""
    raw_items: list[Any]
    if isinstance(spec, str):
        raw_items = [tok.strip() for tok in spec.split(",") if tok.strip()]
    else:
        raw_items = list(spec)

    if not raw_items:
        raise ValueError("Thread list cannot be empty (expected e.g. '1,2,4')")

    parsed: list[int] = []
    for item in raw_items:
        if isinstance(item, bool):
            raise ValueError(f"Invalid thread count: {item!r}")
        try:
            val = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid thread count {item!r}: expected positive integer") from exc
        if val <= 0:
            raise ValueError(f"Thread count must be > 0, got {val}")
        if val not in parsed:
            parsed.append(val)
    return sorted(parsed)


def _load_v1_registry_catalog() -> tuple[list[dict[str, Any]], int, str]:
    reg = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    max_file_bytes = int(reg.get("max_file_bytes", MAX_FILE_BYTES))
    release_tag = str(reg.get("release_tag", "v1.0.0"))
    families = reg.get("families", {})

    by_name: dict[str, dict[str, Any]] = {}
    for family, variant in V1_REGISTRY_TARGETS:
        entry = families.get(family, {}).get(variant, {})
        for fobj in entry.get("files", []):
            fname = str(fobj["file"])
            if fname in by_name:
                continue
            by_name[fname] = {
                "file": fname,
                "kind": "onnx" if fname.endswith(".onnx") else "metadata",
                "family": family,
                "variant": variant,
                "expected_bytes": int(fobj["bytes"]),
                "expected_sha256": str(fobj["sha256"]).strip().lower(),
            }

    ordered: list[dict[str, Any]] = []
    for fname in (*V1_ONNX_SHARDS, *V1_METADATA_FILES):
        if fname in by_name:
            ordered.append(by_name[fname])
    for fname, rec in by_name.items():
        if fname not in (*V1_ONNX_SHARDS, *V1_METADATA_FILES):
            ordered.append(rec)
    return ordered, max_file_bytes, release_tag


def audit_onnx_artifacts(
    models_dir: Path,
    *,
    verify_sha256: bool = True,
    check_onnx_ops: bool = True,
) -> dict[str, Any]:
    """Audit all 7 shipped v1.0.0 ONNX shards + 6 metadata JSON sidecars on disk."""
    catalog, max_file_bytes, release_tag = _load_v1_registry_catalog()

    onnx_records: list[dict[str, Any]] = []
    metadata_records: list[dict[str, Any]] = []
    failed_files: list[str] = []
    missing_files: list[str] = []

    for spec in catalog:
        fname = spec["file"]
        kind = spec["kind"]
        fpath = models_dir / fname
        exists = fpath.is_file()
        actual_bytes = int(fpath.stat().st_size) if exists else None
        size_ok = (actual_bytes == spec["expected_bytes"]) if exists else False
        under_30mb = (0 < actual_bytes < max_file_bytes) if (exists and actual_bytes is not None) else False

        actual_sha: str | None = None
        sha_ok: bool | None
        sha_status: str
        if not exists:
            sha_ok = False
            sha_status = "missing"
        elif verify_sha256:
            actual_sha = sha256_file(fpath)
            sha_ok = actual_sha == spec["expected_sha256"]
            sha_status = "pass" if sha_ok else "fail"
        else:
            sha_ok = None
            sha_status = "skipped"

        rec: dict[str, Any] = {
            "file": fname,
            "kind": kind,
            "family": spec["family"],
            "variant": spec["variant"],
            "path": str(fpath),
            "exists": exists,
            "expected_bytes": spec["expected_bytes"],
            "actual_bytes": actual_bytes,
            "size_mb": _safe_round((actual_bytes if actual_bytes is not None else spec["expected_bytes"]) / 1e6, 2),
            "size_ok": size_ok,
            "under_30mb": under_30mb,
            "expected_sha256": spec["expected_sha256"],
            "actual_sha256": actual_sha,
            "sha256_prefix": spec["expected_sha256"][:16],
            "sha256_ok": sha_ok,
            "sha256_status": sha_status,
        }

        if kind == "onnx":
            if exists and check_onnx_ops:
                try:
                    anat = audit_onnx_graph_anatomy(fpath, max_edge_bytes=max_file_bytes)
                    qops = anat.get("quant_op_counts", {})
                    conv_int = int(anat.get("conv_integer_count", qops.get("conv_integer", 0)))
                    matmul_nbits = int(qops.get("matmul_nbits", 0))
                    dql = int(qops.get("dynamic_quantize_linear", 0))
                    mmi = int(qops.get("matmul_integer", 0))
                    total_qops = int(qops.get("total_quant_ops", dql + mmi))
                    op_count = int(anat.get("op_count", 0))
                    zero_ci = conv_int == 0
                    zero_nbits = matmul_nbits == 0
                    onnx_ok = bool(zero_ci and zero_nbits and anat.get("under_30mb") and op_count > 0)
                    rec.update({
                        "parser_backend": str(anat.get("parser_backend", "unknown")),
                        "ir_version": int(anat.get("ir_version", 0)),
                        "opsets": dict(anat.get("opsets", {})),
                        "op_count": op_count,
                        "unique_op_types": int(anat.get("unique_op_types", 0)),
                        "parameter_count": int(anat.get("parameter_count", 0)),
                        "quant_ops_total": total_qops,
                        "dynamic_quantize_linear": dql,
                        "matmul_integer": mmi,
                        "conv_integer_nodes": conv_int,
                        "matmul_nbits_nodes": matmul_nbits,
                        "zero_conv_integer": zero_ci,
                        "zero_matmul_nbits": zero_nbits,
                        "onnx_ok": onnx_ok,
                        "onnx_error": None,
                    })
                except Exception as exc:
                    rec.update({
                        "parser_backend": "error",
                        "ir_version": None,
                        "opsets": {},
                        "op_count": None,
                        "unique_op_types": None,
                        "parameter_count": None,
                        "quant_ops_total": None,
                        "dynamic_quantize_linear": None,
                        "matmul_integer": None,
                        "conv_integer_nodes": None,
                        "matmul_nbits_nodes": None,
                        "zero_conv_integer": False,
                        "zero_matmul_nbits": False,
                        "onnx_ok": False,
                        "onnx_error": str(exc),
                    })
            elif exists:
                rec.update({
                    "parser_backend": "skipped",
                    "ir_version": None,
                    "opsets": {},
                    "op_count": None,
                    "unique_op_types": None,
                    "parameter_count": None,
                    "quant_ops_total": None,
                    "dynamic_quantize_linear": None,
                    "matmul_integer": None,
                    "conv_integer_nodes": None,
                    "matmul_nbits_nodes": None,
                    "zero_conv_integer": None,
                    "zero_matmul_nbits": None,
                    "onnx_ok": None,
                    "onnx_error": None,
                })
            else:
                rec.update({
                    "parser_backend": None,
                    "ir_version": None,
                    "opsets": {},
                    "op_count": None,
                    "unique_op_types": None,
                    "parameter_count": None,
                    "quant_ops_total": None,
                    "dynamic_quantize_linear": None,
                    "matmul_integer": None,
                    "conv_integer_nodes": None,
                    "matmul_nbits_nodes": None,
                    "zero_conv_integer": False,
                    "zero_matmul_nbits": False,
                    "onnx_ok": False,
                    "onnx_error": "missing",
                })
        else:
            if exists:
                try:
                    json.loads(fpath.read_text(encoding="utf-8"))
                    rec["json_valid"] = True
                    rec["json_error"] = None
                except Exception as exc:
                    rec["json_valid"] = False
                    rec["json_error"] = str(exc)
            else:
                rec["json_valid"] = False
                rec["json_error"] = "missing"

        if not exists:
            rec["status"] = "missing"
            missing_files.append(fname)
        else:
            failed = (
                (not size_ok)
                or (not under_30mb)
                or (sha_status == "fail")
                or (kind == "onnx" and check_onnx_ops and not rec.get("onnx_ok"))
                or (kind == "metadata" and not rec.get("json_valid"))
            )
            rec["status"] = "fail" if failed else "pass"
            if failed:
                failed_files.append(fname)

        if kind == "onnx":
            onnx_records.append(rec)
        else:
            metadata_records.append(rec)

    present_bytes = [int(a["actual_bytes"]) for a in onnx_records if a["actual_bytes"] is not None]
    total_onnx_bytes = sum(present_bytes)
    max_shard_bytes = max(present_bytes) if present_bytes else 0
    total_params = sum(int(a["parameter_count"]) for a in onnx_records if a.get("parameter_count") is not None)
    total_ops = sum(int(a["op_count"]) for a in onnx_records if a.get("op_count") is not None)
    total_qops = sum(int(a["quant_ops_total"]) for a in onnx_records if a.get("quant_ops_total") is not None)
    total_dql = sum(int(a["dynamic_quantize_linear"]) for a in onnx_records if a.get("dynamic_quantize_linear") is not None)
    total_mmi = sum(int(a["matmul_integer"]) for a in onnx_records if a.get("matmul_integer") is not None)
    total_conv_int = sum(int(a["conv_integer_nodes"]) for a in onnx_records if a.get("conv_integer_nodes") is not None)
    total_matmul_nbits = sum(int(a["matmul_nbits_nodes"]) for a in onnx_records if a.get("matmul_nbits_nodes") is not None)

    onnx_present = sum(1 for a in onnx_records if a["exists"])
    onnx_passed = sum(1 for a in onnx_records if a["status"] == "pass")
    onnx_sha_passed = sum(1 for a in onnx_records if a["sha256_ok"] is True)
    onnx_under_30mb = sum(1 for a in onnx_records if a["under_30mb"] is True)
    onnx_zero_ci = sum(1 for a in onnx_records if a["zero_conv_integer"] is True)
    onnx_zero_nbits = sum(1 for a in onnx_records if a["zero_matmul_nbits"] is True)

    meta_present = sum(1 for a in metadata_records if a["exists"])
    meta_passed = sum(1 for a in metadata_records if a["status"] == "pass")

    return {
        "release_tag": release_tag,
        "max_file_bytes": max_file_bytes,
        "onnx_shards": onnx_records,
        "metadata_sidecars": metadata_records,
        "failed_files": failed_files,
        "missing_files": missing_files,
        "summary": {
            "onnx_total": len(onnx_records),
            "onnx_present": onnx_present,
            "onnx_passed": onnx_passed,
            "onnx_sha256_passed": onnx_sha_passed,
            "onnx_under_30mb_passed": onnx_under_30mb,
            "onnx_zero_conv_integer_passed": onnx_zero_ci,
            "onnx_zero_matmul_nbits_passed": onnx_zero_nbits,
            "metadata_total": len(metadata_records),
            "metadata_present": meta_present,
            "metadata_passed": meta_passed,
            "total_onnx_bytes": total_onnx_bytes,
            "total_onnx_mb": _safe_round(total_onnx_bytes / 1e6, 2),
            "max_shard_bytes": max_shard_bytes,
            "max_shard_mb": _safe_round(max_shard_bytes / 1e6, 2),
            "total_parameters": total_params,
            "total_graph_ops": total_ops,
            "total_quant_ops": total_qops,
            "total_dynamic_quantize_linear": total_dql,
            "total_matmul_integer": total_mmi,
            "total_conv_integer_nodes": total_conv_int,
            "total_matmul_nbits_nodes": total_matmul_nbits,
        },
        "invariants": {
            "all_7_onnx_present": onnx_present == len(onnx_records) == 7,
            "all_under_30mb": (onnx_present > 0) and (onnx_under_30mb == onnx_present),
            "all_sha256_ok": (onnx_sha_passed == onnx_present) if verify_sha256 else None,
            "zero_conv_integer": (onnx_zero_ci == onnx_present) if (check_onnx_ops and onnx_present > 0) else None,
            "zero_matmul_nbits": (onnx_zero_nbits == onnx_present) if (check_onnx_ops and onnx_present > 0) else None,
        },
    }


def _select_recommended_edge_threads(per_thread: dict[str, dict[str, Any]], threads: Sequence[int]) -> int:
    baseline_t = min(threads)
    best_t = baseline_t
    best_lat = per_thread.get(str(baseline_t), {}).get("latency_ms")
    if best_lat is None or best_lat <= 0.0:
        return baseline_t
    for t in threads:
        if t == baseline_t:
            continue
        rec = per_thread.get(str(t))
        if not rec or rec.get("latency_ms") is None:
            continue
        speedup = float(rec.get("speedup") or 0.0)
        eff_pct = float(rec.get("parallel_efficiency_pct") or 0.0)
        if speedup >= 1.10 and eff_pct >= 50.0 and float(rec["latency_ms"]) < float(best_lat):
            best_t = t
            best_lat = float(rec["latency_ms"])
    return best_t


def _time_callable_stats(fn, repeats: int) -> dict[str, Any]:
    fn()  # warmup
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    ordered = sorted(samples)
    mean_ms = statistics.fmean(ordered)
    return {
        "samples_ms": [_safe_round(x, 3) for x in samples],
        "mean_ms": _safe_round(mean_ms, 2),
        "p50_ms": _safe_round(_percentile_sorted(ordered, 50.0), 2),
        "p95_ms": _safe_round(_percentile_sorted(ordered, 95.0), 2),
        "p99_ms": _safe_round(_percentile_sorted(ordered, 99.0), 2),
    }


def _profile_live_ort(
    models_dir: Path,
    threads: Sequence[int],
    repeats: int,
    *,
    pil_installed: bool,
) -> dict[str, Any]:
    from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX

    engines_out: dict[str, dict[str, Any]] = {}
    baseline_t = min(threads)

    for spec in _ENGINE_SPECS:
        key = spec["key"]
        req_files = [models_dir / fname for fname in spec["artifacts"]]
        missing = [p.name for p in req_files if not p.is_file()]
        if missing:
            engines_out[key] = {
                "label": spec["label"],
                "family": spec["family"],
                "artifacts": list(spec["artifacts"]),
                "artifact_display": spec["artifact_display"],
                "status": "skipped",
                "reason": f"missing_files:{','.join(missing)}",
                "source": "live_onnxruntime",
                "recommended_edge_threads": None,
                "per_thread": {},
            }
            continue

        if key == "read_v2" and not pil_installed:
            engines_out[key] = {
                "label": spec["label"],
                "family": spec["family"],
                "artifacts": list(spec["artifacts"]),
                "artifact_display": spec["artifact_display"],
                "status": "skipped",
                "reason": "pillow_not_installed",
                "source": "live_onnxruntime",
                "recommended_edge_threads": None,
                "per_thread": {},
            }
            continue

        per_thread: dict[str, dict[str, Any]] = {}
        engine_err: str | None = None
        for t in threads:
            try:
                if key in ("voice_v2_lite", "voice_v2_pro"):
                    vpath = req_files[0]
                    if not vpath.with_suffix(".json").is_file():
                        raise FileNotFoundError(f"Missing sidecar {vpath.with_suffix('.json').name}")
                    eng = VoiceONNX(vpath, threads=t)
                    sample_text = "আমি বাংলায় গান গাই, বাংলা আমার ভাষা।"
                    last_dur = 0.0

                    def _run_v() -> None:
                        nonlocal last_dur
                        pcm, sr = eng.speak(sample_text, voice="female")
                        last_dur = len(pcm) / float(sr)

                    st = _time_callable_stats(_run_v, repeats)
                    rtf = (st["mean_ms"] / 1000.0) / max(last_dur, 1e-9)
                    per_thread[str(t)] = {
                        "threads": t,
                        "status": "ok",
                        "latency_ms": st["mean_ms"],
                        "p50_ms": st["p50_ms"],
                        "p95_ms": st["p95_ms"],
                        "p99_ms": st["p99_ms"],
                        "rtf": _safe_round(rtf, 4),
                        "realtime_factor_x": _safe_round(1.0 / max(rtf, 1e-9), 2),
                        "throughput_unit": "x_realtime",
                        "throughput": _safe_round(1.0 / max(rtf, 1e-9), 2),
                    }
                elif key == "sense_v2":
                    eng = SenseONNX(models_dir, threads=t)
                    sample_in = "ami banglay gan gai"
                    out_chars = 0

                    def _run_s() -> None:
                        nonlocal out_chars
                        out_chars = len(eng.run(sample_in, mode="<bn>", max_new_tokens=64))

                    st = _time_callable_stats(_run_s, repeats)
                    req_per_s = 1000.0 / max(st["mean_ms"], 1e-9)
                    per_thread[str(t)] = {
                        "threads": t,
                        "status": "ok",
                        "latency_ms": st["mean_ms"],
                        "p50_ms": st["p50_ms"],
                        "p95_ms": st["p95_ms"],
                        "p99_ms": st["p99_ms"],
                        "output_chars": out_chars,
                        "throughput_unit": "req/s",
                        "throughput": _safe_round(req_per_s, 2),
                    }
                elif key == "ear_v12_fc22":
                    eng = EarONNX(req_files[0], threads=t)
                    audio_sec = 0.32
                    pcm = [0.0] * int(16000 * audio_sec)

                    def _run_e() -> None:
                        eng.transcribe(pcm, sample_rate=16000, beam_size=1)

                    st = _time_callable_stats(_run_e, repeats)
                    rtf = (st["mean_ms"] / 1000.0) / audio_sec
                    per_thread[str(t)] = {
                        "threads": t,
                        "status": "ok",
                        "latency_ms": st["mean_ms"],
                        "p50_ms": st["p50_ms"],
                        "p95_ms": st["p95_ms"],
                        "p99_ms": st["p99_ms"],
                        "rtf": _safe_round(rtf, 4),
                        "throughput_unit": "chunks/s",
                        "throughput": _safe_round(1000.0 / max(st["mean_ms"], 1e-9), 2),
                    }
                elif key == "read_v2":
                    from PIL import Image

                    eng = ReadONNX(models_dir, threads=t)
                    img = Image.new("RGB", (320, 64), color=(255, 255, 255))

                    def _run_r() -> None:
                        eng.read_image(img)

                    st = _time_callable_stats(_run_r, repeats)
                    per_thread[str(t)] = {
                        "threads": t,
                        "status": "ok",
                        "latency_ms": st["mean_ms"],
                        "p50_ms": st["p50_ms"],
                        "p95_ms": st["p95_ms"],
                        "p99_ms": st["p99_ms"],
                        "throughput_unit": "pages/s",
                        "throughput": _safe_round(1000.0 / max(st["mean_ms"], 1e-9), 2),
                    }
            except Exception as exc:
                engine_err = str(exc)
                per_thread[str(t)] = {
                    "threads": t,
                    "status": "error",
                    "error": engine_err,
                    "latency_ms": None,
                    "speedup": None,
                    "parallel_efficiency_pct": None,
                }

        base_lat = per_thread.get(str(baseline_t), {}).get("latency_ms")
        for t in threads:
            rec = per_thread.get(str(t))
            if not rec or rec.get("latency_ms") is None or base_lat is None or base_lat <= 0.0:
                continue
            lat = float(rec["latency_ms"])
            speedup = float(base_lat) / max(lat, 1e-9)
            eff_pct = (speedup / (float(t) / float(baseline_t))) * 100.0
            rec["speedup"] = _safe_round(speedup, 2)
            rec["parallel_efficiency_pct"] = _safe_round(eff_pct, 1)

        rec_threads = _select_recommended_edge_threads(per_thread, threads) if base_lat is not None else None
        engines_out[key] = {
            "label": spec["label"],
            "family": spec["family"],
            "artifacts": list(spec["artifacts"]),
            "artifact_display": spec["artifact_display"],
            "status": "error" if (engine_err is not None and base_lat is None) else "ok",
            "reason": engine_err,
            "source": "live_onnxruntime",
            "recommended_edge_threads": rec_threads,
            "per_thread": per_thread,
        }

    return {
        "source": "live_onnxruntime",
        "live_ort_executed": True,
        "threads": list(threads),
        "repeats": repeats,
        "engines": engines_out,
    }


def _profile_from_manifest_telemetry(
    threads: Sequence[int],
    telemetry_path: Path,
) -> dict[str, Any]:
    raw_modalities: dict[str, Any] = {}
    telemetry_loaded = False
    source_label = "manifest_only"

    if telemetry_path.is_file():
        try:
            payload = json.loads(telemetry_path.read_text(encoding="utf-8"))
            ts = payload.get("thread_scaling", {})
            mods = ts.get("modalities", {})
            if isinstance(mods, dict) and mods:
                raw_modalities = mods
                telemetry_loaded = True
                try:
                    rel = telemetry_path.resolve().relative_to(REPO_ROOT.resolve())
                    source_label = f"committed_telemetry:{rel.as_posix()}"
                except ValueError:
                    source_label = f"committed_telemetry:{telemetry_path.name}"
        except Exception:
            raw_modalities = {}

    engines_out: dict[str, dict[str, Any]] = {}
    for spec in _ENGINE_SPECS:
        key = spec["key"]
        mod_data = raw_modalities.get(key) if isinstance(raw_modalities, dict) else None
        if not isinstance(mod_data, dict):
            engines_out[key] = {
                "label": spec["label"],
                "family": spec["family"],
                "artifacts": list(spec["artifacts"]),
                "artifact_display": spec["artifact_display"],
                "status": "unavailable",
                "reason": "no_committed_telemetry",
                "source": source_label,
                "recommended_edge_threads": 1,
                "per_thread": {
                    str(t): {
                        "threads": t,
                        "status": "unavailable",
                        "latency_ms": None,
                        "speedup": None,
                        "parallel_efficiency_pct": None,
                    }
                    for t in threads
                },
            }
            continue

        scaling = mod_data.get("scaling", {})
        sc_per_thread = scaling.get("per_thread", {})
        meas = mod_data.get("measurements", {})
        per_thread_out: dict[str, dict[str, Any]] = {}

        for t in threads:
            tk = str(t)
            sc_row = sc_per_thread.get(tk)
            m_row = meas.get(tk) if isinstance(meas, dict) else None
            if isinstance(sc_row, dict) and sc_row.get("latency_ms") is not None:
                entry: dict[str, Any] = {
                    "threads": t,
                    "status": "ok",
                    "latency_ms": _safe_round(float(sc_row["latency_ms"]), 2),
                    "speedup": _safe_round(float(sc_row.get("speedup", 1.0)), 2),
                    "parallel_efficiency_pct": _safe_round(float(sc_row.get("parallel_efficiency_pct", 100.0)), 1),
                }
                if isinstance(m_row, dict):
                    if "p50_latency_ms" in m_row:
                        entry["p50_ms"] = _safe_round(float(m_row["p50_latency_ms"]), 2)
                    elif "p50_chunk_ms" in m_row:
                        entry["p50_ms"] = _safe_round(float(m_row["p50_chunk_ms"]), 2)
                    if "p95_latency_ms" in m_row:
                        entry["p95_ms"] = _safe_round(float(m_row["p95_latency_ms"]), 2)
                    elif "p95_chunk_ms" in m_row:
                        entry["p95_ms"] = _safe_round(float(m_row["p95_chunk_ms"]), 2)
                    elif "p95_page_ms" in m_row:
                        entry["p95_ms"] = _safe_round(float(m_row["p95_page_ms"]), 2)
                    if "realtime_factor_x" in m_row:
                        entry["realtime_factor_x"] = _safe_round(float(m_row["realtime_factor_x"]), 2)
                    if "rtf" in m_row:
                        entry["rtf"] = _safe_round(float(m_row["rtf"]), 4)
                    elif "streaming_rtf" in m_row:
                        entry["rtf"] = _safe_round(float(m_row["streaming_rtf"]), 5)
                per_thread_out[tk] = entry
            else:
                per_thread_out[tk] = {
                    "threads": t,
                    "status": "not_in_manifest",
                    "latency_ms": None,
                    "speedup": None,
                    "parallel_efficiency_pct": None,
                }

        rec_t = int(scaling.get("recommended_edge_threads", 1))
        engines_out[key] = {
            "label": spec["label"],
            "family": spec["family"],
            "artifacts": list(spec["artifacts"]),
            "artifact_display": spec["artifact_display"],
            "status": "ok",
            "reason": None,
            "source": source_label,
            "recommended_edge_threads": rec_t,
            "recommendation_reason": str(scaling.get("recommendation_reason", "")),
            "per_thread": per_thread_out,
        }

    return {
        "source": source_label,
        "telemetry_loaded": telemetry_loaded,
        "live_ort_executed": False,
        "threads": list(threads),
        "repeats": 0,
        "engines": engines_out,
    }


def run_onnx_suite_profile(
    models_dir: str | Path | None = None,
    *,
    threads: Sequence[int] | str = DEFAULT_THREADS,
    repeats: int = 3,
    mode: str = "auto",
    verify_sha256: bool = True,
    check_onnx_ops: bool = True,
    telemetry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run complete Shobdo ONNX suite audit + multi-thread CPU profile (live ORT or deterministic manifest)."""
    t_start = time.perf_counter()
    eff_mode_req = str(mode or "auto").strip().lower()
    if eff_mode_req not in ("auto", "live", "manifest"):
        raise ValueError(f"Unsupported profile mode {mode!r}; expected 'auto', 'live', or 'manifest'")

    thread_list = parse_threads_spec(threads)
    eff_repeats = max(1, int(repeats))
    resolved_dir, dir_source = resolve_models_dir(models_dir)
    explicit_missing = (models_dir is not None) and (not resolved_dir.is_dir())

    runtimes = {
        "onnxruntime": _probe_module("onnxruntime", include_providers=True),
        "numpy": _probe_module("numpy"),
        "onnx": _probe_module("onnx"),
        "pillow": _probe_module("PIL"),
    }
    ort_installed = bool(runtimes["onnxruntime"]["installed"])
    np_installed = bool(runtimes["numpy"]["installed"])
    pil_installed = bool(runtimes["pillow"]["installed"])

    audit = audit_onnx_artifacts(
        resolved_dir,
        verify_sha256=verify_sha256,
        check_onnx_ops=check_onnx_ops,
    )

    t_path = Path(telemetry_path).expanduser().resolve() if telemetry_path is not None else DEFAULT_TELEMETRY_PATH

    fallback_reason: str | None = None
    live_error: str | None = None
    if eff_mode_req == "manifest":
        effective_mode = "manifest"
        thread_profile = _profile_from_manifest_telemetry(thread_list, t_path)
    elif eff_mode_req == "live":
        effective_mode = "live"
        if not ort_installed:
            live_error = "onnxruntime_not_installed"
            thread_profile = {
                "source": "live_onnxruntime",
                "live_ort_executed": False,
                "error": live_error,
                "threads": list(thread_list),
                "repeats": eff_repeats,
                "engines": {},
            }
        elif not np_installed:
            live_error = "numpy_not_installed"
            thread_profile = {
                "source": "live_onnxruntime",
                "live_ort_executed": False,
                "error": live_error,
                "threads": list(thread_list),
                "repeats": eff_repeats,
                "engines": {},
            }
        else:
            thread_profile = _profile_live_ort(
                resolved_dir,
                thread_list,
                eff_repeats,
                pil_installed=pil_installed,
            )
    else:
        if ort_installed and np_installed and audit["summary"]["onnx_present"] > 0:
            effective_mode = "live"
            thread_profile = _profile_live_ort(
                resolved_dir,
                thread_list,
                eff_repeats,
                pil_installed=pil_installed,
            )
        else:
            effective_mode = "manifest"
            if not ort_installed:
                fallback_reason = "onnxruntime_not_installed"
            elif not np_installed:
                fallback_reason = "numpy_not_installed"
            else:
                fallback_reason = "model_files_missing"
            thread_profile = _profile_from_manifest_telemetry(thread_list, t_path)

    integrity_ok = (not explicit_missing) and (len(audit["failed_files"]) == 0)
    if (not integrity_ok) or (live_error is not None):
        overall_status = "error"
    elif audit["invariants"]["all_7_onnx_present"]:
        overall_status = "ok"
    else:
        overall_status = "degraded"

    return {
        "schema_version": 1,
        "shobdo_version": __version__,
        "model_schema_version": __model_schema_version__,
        "release_tag": audit["release_tag"],
        "status": overall_status,
        "integrity_ok": integrity_ok,
        "requested_mode": eff_mode_req,
        "effective_mode": effective_mode,
        "fallback_reason": fallback_reason,
        "live_error": live_error,
        "elapsed_ms": _safe_round((time.perf_counter() - t_start) * 1000.0, 2),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "os": platform.system(),
            "arch": platform.machine(),
            "cpu_count": int(os.cpu_count() or 1),
            "runtimes": runtimes,
        },
        "models_dir": str(resolved_dir),
        "models_dir_source": dir_source,
        "threads": thread_list,
        "repeats": eff_repeats,
        "max_file_bytes": audit["max_file_bytes"],
        "summary": audit["summary"],
        "invariants": audit["invariants"],
        "failed_files": audit["failed_files"],
        "missing_files": audit["missing_files"],
        "onnx_shards": audit["onnx_shards"],
        "metadata_sidecars": audit["metadata_sidecars"],
        "thread_profile": thread_profile,
    }


def format_profile_markdown(report: dict[str, Any]) -> str:
    """Render profile report as crisp Markdown tables matching docs/MODEL_ZOO.md."""
    summ = report["summary"]
    inv = report["invariants"]
    tp = report["thread_profile"]
    threads = [int(t) for t in report["threads"]]

    lines: list[str] = [
        f"# Shobdo {report['release_tag']} ONNX Suite Profile",
        "",
        (
            f"- **Status:** `{str(report['status']).upper()}` | "
            f"**Mode:** `{report['effective_mode']}`"
            + (f" (fallback: `{report['fallback_reason']}`)" if report.get("fallback_reason") else "")
            + f" | **Elapsed:** `{report['elapsed_ms']:.2f} ms`"
        ),
        (
            f"- **Models Dir:** `{report['models_dir']}` (`{report['models_dir_source']}`) | "
            f"**Shards:** `{summ['onnx_present']}/{summ['onnx_total']}` ONNX (`{summ['total_onnx_mb']:.2f} MB`, "
            f"max `{summ['max_shard_mb']:.2f} MB < 30.00 MB`)"
        ),
        (
            f"- **Invariants:** SHA-256 `{summ['onnx_sha256_passed']}/{summ['onnx_total']}` | "
            f"`<30 MB` `{summ['onnx_under_30mb_passed']}/{summ['onnx_total']}` | "
            f"`0 ConvInteger` `{summ['onnx_zero_conv_integer_passed']}/{summ['onnx_total']}` | "
            f"`0 MatMulNBits` `{summ['onnx_zero_matmul_nbits_passed']}/{summ['onnx_total']}` | "
            f"All 7 Present: `{inv['all_7_onnx_present']}`"
        ),
        "",
        "## 1. Shipped v1.0.0 ONNX Shards",
        "",
        "| Shard Filename | Family / Variant | Exact Bytes | Size (MB) | ONNX Params | Graph Ops | Quant Ops (DQL+MMI) | ConvInt / NBits | SHA-256 Prefix (16 hex) | Status |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :--- | :---: |",
    ]

    for shard in report["onnx_shards"]:
        ab = shard.get("actual_bytes")
        bytes_s = f"`{ab:,}`" if ab is not None else "-"
        size_s = f"**{shard['size_mb']:.2f}**" if ab is not None else "-"
        params_s = f"`{shard['parameter_count']:,}`" if shard.get("parameter_count") is not None else "-"
        ops_s = f"`{shard['op_count']:,}`" if shard.get("op_count") is not None else "-"
        if shard.get("quant_ops_total") is not None:
            q_s = f"`{shard['quant_ops_total']}` (`{shard['dynamic_quantize_linear']}`+`{shard['matmul_integer']}`)"
        else:
            q_s = "-"
        if shard.get("conv_integer_nodes") is not None and shard.get("matmul_nbits_nodes") is not None:
            inv_s = f"`{shard['conv_integer_nodes']} / {shard['matmul_nbits_nodes']}`"
        else:
            inv_s = "-"
        sha_s = f"`{shard['sha256_prefix']}` ({str(shard['sha256_status']).upper()})"
        st_s = f"`{str(shard['status']).upper()}`"
        lines.append(
            f"| `{shard['file']}` | `{shard['family']}:{shard['variant']}` | {bytes_s} | {size_s} | "
            f"{params_s} | {ops_s} | {q_s} | {inv_s} | {sha_s} | {st_s} |"
        )

    lines.append(
        f"| **Total / Envelope ({summ['onnx_present']}/{summ['onnx_total']} Shards)** | **4 Modalities ({report['release_tag']})** | "
        f"**`{summ['total_onnx_bytes']:,}`** | **`{summ['total_onnx_mb']:.2f}`** | "
        f"**`{summ['total_parameters']:,}`** | **`{summ['total_graph_ops']:,}`** | "
        f"**`{summ['total_quant_ops']}` (`{summ['total_dynamic_quantize_linear']}`+`{summ['total_matmul_integer']}`)** | "
        f"**`{summ.get('total_conv_integer_nodes', 0)} / {summ.get('total_matmul_nbits_nodes', 0)}`** | "
        f"**Max `{summ['max_shard_mb']:.2f} MB < 30.00 MB`** | "
        f"**`{'PASS' if report['integrity_ok'] else 'FAIL'}`** |"
    )

    lines.extend([
        "",
        f"## 2. Multi-Thread Edge CPU Profile ({', '.join(f'{t}T' for t in threads)})",
        "",
        f"Source: `{tp.get('source', 'unknown')}` (`live_ort_executed={tp.get('live_ort_executed', False)}`)",
        "",
    ])

    thread_headers = []
    for idx, t in enumerate(threads):
        if idx == 0:
            thread_headers.append(f"`{t}T` Latency")
        else:
            thread_headers.append(f"`{t}T` Latency (Speedup / Eff.)")

    hdr = "| Inference Engine | ONNX Artifact(s) | " + " | ".join(thread_headers) + " | Recommended Edge Threads |"
    sep = "| :--- | :--- | " + " | ".join([":---:" for _ in threads]) + " | :---: |"
    lines.extend([hdr, sep])

    engines = tp.get("engines", {})
    for spec in _ENGINE_SPECS:
        key = spec["key"]
        eng = engines.get(key)
        if not isinstance(eng, dict):
            continue
        cells: list[str] = []
        pt = eng.get("per_thread", {})
        for idx, t in enumerate(threads):
            row = pt.get(str(t), {})
            lat = row.get("latency_ms")
            if lat is None:
                cells.append("-")
            elif idx == 0:
                cells.append(f"**`{lat:.2f} ms`**")
            else:
                sp = row.get("speedup")
                ef = row.get("parallel_efficiency_pct")
                if sp is not None and ef is not None:
                    cells.append(f"`{lat:.2f} ms` (`{sp:.2f}x` / `{ef:.1f}%`)")
                else:
                    cells.append(f"`{lat:.2f} ms`")
        rec_t = eng.get("recommended_edge_threads")
        rec_s = f"**`{rec_t}T`**" if rec_t is not None else "-"
        lines.append(
            f"| **{eng['label']}** | {eng['artifact_display']} | " + " | ".join(cells) + f" | {rec_s} |"
        )

    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="profile_onnx_suite",
        description="Audit Shobdo v1.0.0 ONNX invariants and run 1T/2T/4T CPU latency/telemetry profiling.",
    )
    p.add_argument("--models-dir", type=Path, default=None, help="Directory of local Shobdo ONNX models")
    p.add_argument("--threads", default="1,2,4", help="Comma-separated CPU thread counts (default: 1,2,4)")
    p.add_argument("--repeats", type=int, default=3, help="Timed repeats per live ONNX benchmark (default: 3)")
    p.add_argument(
        "--mode",
        choices=("auto", "live", "manifest"),
        default="auto",
        help="Execution mode: auto (live ORT if available else manifest), live, or manifest",
    )
    p.add_argument("--no-sha256", action="store_true", help="Skip SHA-256 verification for faster inspection")
    p.add_argument("--no-onnx-ops", action="store_true", help="Skip ONNX graph anatomy op verification")
    p.add_argument("--telemetry-path", type=Path, default=None, help="Optional path to committed interp_deep_v1.json")
    p.add_argument("--json", action="store_true", help="Emit strict finite JSON report")
    p.add_argument("--markdown", action="store_true", help="Emit Markdown tables matching MODEL_ZOO.md (default)")
    p.add_argument("--output", "-o", type=Path, default=None, help="Optional output file path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = run_onnx_suite_profile(
            args.models_dir,
            threads=args.threads,
            repeats=args.repeats,
            mode=args.mode,
            verify_sha256=not args.no_sha256,
            check_onnx_ops=not args.no_onnx_ops,
            telemetry_path=args.telemetry_path,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    else:
        rendered = format_profile_markdown(report)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered if rendered.endswith("\n") else rendered + "\n", encoding="utf-8")

    print(rendered, end="" if rendered.endswith("\n") else "\n")
    return 1 if report["status"] == "error" else 0


__all__ = [
    "DEFAULT_TELEMETRY_PATH",
    "DEFAULT_THREADS",
    "audit_onnx_artifacts",
    "format_profile_markdown",
    "main",
    "parse_threads_spec",
    "run_onnx_suite_profile",
]


if __name__ == "__main__":
    raise SystemExit(main())
