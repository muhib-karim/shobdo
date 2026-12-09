#!/usr/bin/env python3
"""EXP-INTERP-001: Deep Cross-Family Mechanistic Interpretability & Edge Quantization Scaling Runner.

Audits all 7 shipped Shobdo v1.0.0 ONNX models across all 4 families (Voice v2.0, Sense v2.0,
Ear v1.2, Read v2.0):
  1. ONNX graph anatomy (op histogram, precision breakdown, parameter vs graph overhead, <30 MB gate)
     and per-layer weight outlier/kurtosis/dynamic-range/Roy-Vetterli effective rank profiling.
  2. Multi-thread CPU inference scaling (1 vs 2 vs 4 threads) with Amdahl efficiency & edge sweet-spot.
  3. Modality mechanistic emission probes:
       - Ear v1.2 CTC emission entropy & spike concentration (speech vs noise/silence).
       - Read v2.0 SVTR-LCNet confidence & CTC entropy distribution + DBNet foreground density.
       - Sense v2.0 10-mode decoder token entropy + 8-layer encoder cross-attention CKA matrix.
  4. Exact 3-objective Pareto dominance over (size_mb, latency_or_rtf, error_pct) vs baselines.

Runs locally on CPU or on Colab CPU/GPU (~3-5 min), supports --dry-run (zero network/GPU/ONNX),
and emits strict finite JSON (allow_nan=False).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo_interp.cross_modal import (
    INT8_THEORETICAL_DYNAMIC_RANGE_DB,
    MAX_EDGE_FILE_BYTES,
    audit_onnx_graph_anatomy,
    compute_cross_layer_cka_matrix,
    compute_thread_scaling_efficiency,
    extract_onnx_weight_tensors,
    log_probs_entropy_and_margin,
    summarize_pareto_dominance,
    weight_outlier_and_kurtosis_profile,
)
from shobdo_interp.ear import ear_ctc_spike_summary

EXPERIMENT_ID = "EXP-INTERP-001"
DEFAULT_COLAB_OUT = Path("/content/shobdo/out/interp_deep_v1.json")

SHIPPED_V1_MODELS: tuple[dict[str, str], ...] = (
    {
        "id": "voice_v2_lite",
        "family": "voice",
        "filename": "shobdo-voice-v2-lite-int8.onnx",
        "quant_strategy": "safe_int8_fp32_dsp",
    },
    {
        "id": "voice_v2_pro",
        "family": "voice",
        "filename": "shobdo-voice-v2-pro-int8.onnx",
        "quant_strategy": "safe_int8_fp32_dsp",
    },
    {
        "id": "sense_v2_encoder",
        "family": "sense",
        "filename": "shobdo-sense-encoder-int8.onnx",
        "quant_strategy": "pure_int8_looped",
    },
    {
        "id": "sense_v2_decoder",
        "family": "sense",
        "filename": "shobdo-sense-decoder-int8.onnx",
        "quant_strategy": "pure_int8_tied_emb",
    },
    {
        "id": "ear_v12_fc22",
        "family": "ear",
        "filename": "shobdo-ear-fc22-int8.onnx",
        "quant_strategy": "selective_int8_causal",
    },
    {
        "id": "read_v2_det",
        "family": "read",
        "filename": "shobdo-read-det-int8.onnx",
        "quant_strategy": "fp32_dbnet_lite",
    },
    {
        "id": "read_v2_rec",
        "family": "read",
        "filename": "shobdo-read-rec-int8.onnx",
        "quant_strategy": "selective_int8_svtr_lcnet",
    },
)

VOICE_PROBES: tuple[str, ...] = (
    "আমি বাংলায় গান গাই, আমি বাংলার গান গাই।",
    "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন অনেক সহজ হয়ে গেছে।",
    "বাড়ি থেকে বারি আনতে গিয়ে কাঁটা ফুটে গেল।",
    "ড. মো. করিমের জ্বর ৯৮.৬°F।",
)

SENSE_PROBES: tuple[tuple[str, str], ...] = (
    ("<bn>", "ami banglay gan gai"),
    ("<mix>", "kal amar office e meeting ache"),
    ("<dialect>", "তোর নাম কিতা?"),
    ("<fix>", "আমি আজ সকালে বারি যাব।"),
    ("<roman>", "আমি বাংলায় গান গাই।"),
    ("<norm>", "আজকে খরচ হয়েছে ৳১,২৫০ টাকা।"),
    ("<g2p>", "বিজ্ঞান ও শিক্ষা"),
    ("<en>", "আমি বাংলায় গান গাই।"),
    ("<register>", "তাহারা বিদ্যালয়ে যাইতেছে।"),
    ("<punct>", "আমি কাল ঢাকা যাব তুমি কি যাবে"),
)

READ_TEXT_PROBES: tuple[str, ...] = (
    "বাংলাদেশের রাজধানী ঢাকা।",
    "বিজ্ঞান ও প্রযুক্তির উন্নতি",
    "আমি বাংলায় গান গাই।",
    "ড. করিমের জ্বর ৯৮.৬°F",
    "কাঁটা আর বাড়ি, আফশোস।",
    "সকাল ৮:৩০ টায় অফিস",
    "রবীন্দ্রনাথ ঠাকুর ১৮৬১",
    "তথ্য ও যোগাযোগ প্রযুক্তি",
)

# Verified Shobdo v1.0.0 metrics (matching paper/generated/tables/*.tex) vs published baselines
PARETO_BENCHMARK_CATALOG: dict[str, list[dict[str, Any]]] = {
    "voice": [
        {
            "name": "Shobdo Voice v2 Lite (Safe-INT8)",
            "family": "voice",
            "is_shobdo": True,
            "size_mb": 9.13,
            "latency_or_rtf": 0.0229,
            "error_pct": 6.02,
            "metric_note": "1T CPU inv-RTF (43.7x RT), N=160 440-tok PER%",
        },
        {
            "name": "Shobdo Voice v2 Pro-A SF+ (Safe-INT8)",
            "family": "voice",
            "is_shobdo": True,
            "size_mb": 9.95,
            "latency_or_rtf": 0.0337,
            "error_pct": 5.00,
            "metric_note": "1T CPU inv-RTF (29.7x RT), N=160 440-tok PER%",
        },
        {
            "name": "Shobdo Voice Lite v0.3 (FP32)",
            "family": "voice",
            "is_shobdo": True,
            "size_mb": 20.07,
            "latency_or_rtf": 0.0221,
            "error_pct": 7.81,
            "metric_note": "1T CPU inv-RTF (45.3x RT), PER%",
        },
        {
            "name": "MMS-TTS-ben (VITS FP32 ref)",
            "family": "voice",
            "is_shobdo": False,
            "size_mb": 145.0,
            "latency_or_rtf": 0.18,
            "error_pct": 12.4,
            "metric_note": "Published CPU VITS footprint & Bengali PER reference",
        },
        {
            "name": "XTTS-v2 Multilingual (ref)",
            "family": "voice",
            "is_shobdo": False,
            "size_mb": 1800.0,
            "latency_or_rtf": 1.45,
            "error_pct": 11.8,
            "metric_note": "Published autoregressive multilingual TTS CPU reference",
        },
    ],
    "sense": [
        {
            "name": "Shobdo Sense v2.0 (Pure-INT8 Split)",
            "family": "sense",
            "is_shobdo": True,
            "size_mb": 48.13,
            "latency_or_rtf": 11.09,
            "error_pct": 18.17,
            "metric_note": "1T CPU ms/tok (90.2 tok/s), Vashantor 5-region CER%",
        },
        {
            "name": "BanglaT5-247M (FP32 ref)",
            "family": "sense",
            "is_shobdo": False,
            "size_mb": 990.0,
            "latency_or_rtf": 85.0,
            "error_pct": 24.5,
            "metric_note": "Published BanglaT5 seq2seq CPU ms/tok & dialect CER ref",
        },
        {
            "name": "mT5-base-580M (FP32 ref)",
            "family": "sense",
            "is_shobdo": False,
            "size_mb": 2320.0,
            "latency_or_rtf": 160.0,
            "error_pct": 31.2,
            "metric_note": "Published multilingual mT5-base CPU reference",
        },
    ],
    "ear": [
        {
            "name": "Shobdo Ear v1.2 FC22 (Selective INT8)",
            "family": "ear",
            "is_shobdo": True,
            "size_mb": 23.31,
            "latency_or_rtf": 0.0267,
            "error_pct": 17.25,
            "metric_note": "1T CPU streaming RTF, SUBAK.KO bn-BD CER%",
        },
        {
            "name": "Whisper-tiny (FP32 ref)",
            "family": "ear",
            "is_shobdo": False,
            "size_mb": 151.0,
            "latency_or_rtf": 0.21,
            "error_pct": 41.5,
            "metric_note": "Published Whisper-tiny CPU RTF & Bengali CER reference",
        },
        {
            "name": "Whisper-small (FP32 ref)",
            "family": "ear",
            "is_shobdo": False,
            "size_mb": 967.0,
            "latency_or_rtf": 0.85,
            "error_pct": 24.8,
            "metric_note": "Published Whisper-small CPU RTF & Bengali CER reference",
        },
        {
            "name": "IndicConformer-600M (FP32 ref)",
            "family": "ear",
            "is_shobdo": False,
            "size_mb": 2400.0,
            "latency_or_rtf": 1.20,
            "error_pct": 11.5,
            "metric_note": "Server-scale multilingual teacher reference (lowest CER)",
        },
    ],
    "read": [
        {
            "name": "Shobdo Read v2.0 (DBNet + SVTR INT8)",
            "family": "read",
            "is_shobdo": True,
            "size_mb": 6.19,
            "latency_or_rtf": 26.62,
            "error_pct": 2.14,
            "metric_note": "1T CPU ms/line, Multi-Font Printed CER% (0.00% INT8 drift)",
        },
        {
            "name": "Tesseract 5 ben (LSTM ref)",
            "family": "read",
            "is_shobdo": False,
            "size_mb": 15.8,
            "latency_or_rtf": 185.0,
            "error_pct": 14.2,
            "metric_note": "Published Tesseract 5 Bengali CPU ms/line & printed CER ref",
        },
        {
            "name": "EasyOCR-bn (CRAFT + CRNN ref)",
            "family": "read",
            "is_shobdo": False,
            "size_mb": 112.0,
            "latency_or_rtf": 340.0,
            "error_pct": 18.6,
            "metric_note": "Published EasyOCR Bengali CPU ms/line & printed CER ref",
        },
    ],
}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] * (1.0 - (idx - lo)) + ordered[hi] * (idx - lo)


def _assert_finite_structure(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} detected at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_structure(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite_structure(v, f"{path}[{i}]")


def _detect_runtime_packages() -> dict[str, bool]:
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in ("numpy", "onnx", "onnxruntime", "PIL")}


def _summarize_fp32_vs_quantized_layers(weight_profile: dict[str, Any]) -> dict[str, Any]:
    """Contrast FP32-retained layers vs INT8/UINT8-quantized layers within a single ONNX model."""
    layers = weight_profile.get("layers") or {}
    fp32_group = [v for k, v in layers.items() if not k.endswith("_quantized")]
    quant_group = [v for k, v in layers.items() if k.endswith("_quantized")]

    def _agg(group: list[dict[str, Any]]) -> dict[str, Any]:
        if not group:
            return {
                "count": 0,
                "mean_excess_kurtosis": None,
                "max_excess_kurtosis": None,
                "mean_outlier_ratio": None,
                "max_outlier_ratio": None,
                "mean_dynamic_range_db": None,
                "max_dynamic_range_db": None,
                "mean_effective_rank_pct": None,
            }
        ranks = [g["effective_rank_pct"] for g in group if g.get("effective_rank_pct") is not None]
        return {
            "count": len(group),
            "mean_excess_kurtosis": round(sum(g["excess_kurtosis"] for g in group) / len(group), 4),
            "max_excess_kurtosis": round(max(g["excess_kurtosis"] for g in group), 4),
            "mean_outlier_ratio": round(sum(g["outlier_ratio_p999_to_median"] for g in group) / len(group), 4),
            "max_outlier_ratio": round(max(g["outlier_ratio_p999_to_median"] for g in group), 4),
            "mean_dynamic_range_db": round(sum(g["dynamic_range_db"] for g in group) / len(group), 2),
            "max_dynamic_range_db": round(max(g["dynamic_range_db"] for g in group), 2),
            "mean_effective_rank_pct": round(sum(ranks) / len(ranks), 2) if ranks else None,
        }

    return {"fp32_retained_layers": _agg(fp32_group), "quantized_layers": _agg(quant_group)}


def audit_all_shipped_models(
    models_dir: Path,
    *,
    max_tensors_per_model: int | None = None,
    pure_python_rank_cap: int = 32,
) -> dict[str, Any]:
    """Run ONNX graph anatomy + weight kurtosis/outlier/effective-rank audit across all 7 v1.0.0 models."""
    results: dict[str, dict[str, Any]] = {}
    missing_files: list[str] = []
    max_bytes = 0
    total_bytes = 0
    total_params = 0
    total_conv_int = 0
    total_quant_ops = 0

    for spec in SHIPPED_V1_MODELS:
        mid = spec["id"]
        fname = spec["filename"]
        path = models_dir / fname
        if not path.is_file():
            missing_files.append(fname)
            results[mid] = {"status": "missing", "filename": fname, "family": spec["family"]}
            continue

        anatomy = audit_onnx_graph_anatomy(path, max_edge_bytes=MAX_EDGE_FILE_BYTES)
        weights = extract_onnx_weight_tensors(
            path,
            dequantize=True,
            include_1d=False,
            include_constant_tensors=(spec["family"] == "voice"),
            min_numel=16,
            max_tensors=max_tensors_per_model,
        )
        profile = weight_outlier_and_kurtosis_profile(weights, pure_python_rank_cap=pure_python_rank_cap)
        fp32_vs_q = _summarize_fp32_vs_quantized_layers(profile)

        max_bytes = max(max_bytes, anatomy["size_bytes"])
        total_bytes += anatomy["size_bytes"]
        total_params += anatomy["parameter_count"]
        total_conv_int += anatomy["conv_integer_count"]
        total_quant_ops += anatomy["quant_op_counts"]["total_quant_ops"]

        # Store compact per-layer table + full summary to keep JSON readable and rich
        results[mid] = {
            "status": "ok",
            "family": spec["family"],
            "filename": fname,
            "quant_strategy": spec["quant_strategy"],
            "anatomy": anatomy,
            "weight_profile_summary": profile["summary"],
            "weight_profile_meta": {
                "layer_count": profile["layer_count"],
                "matrix_layer_count": profile["matrix_layer_count"],
                "int8_theoretical_ceiling_db": profile["int8_theoretical_ceiling_db"],
            },
            "fp32_vs_quantized_contrast": fp32_vs_q,
            "top_outlier_layers": profile["summary"]["top_outlier_layers"],
        }

    present_count = len(SHIPPED_V1_MODELS) - len(missing_files)
    all_under_30mb = all(
        r.get("anatomy", {}).get("under_30mb", False)
        for r in results.values()
        if r.get("status") == "ok"
    )
    return {
        "models_dir": str(models_dir),
        "expected_count": len(SHIPPED_V1_MODELS),
        "audited_count": present_count,
        "missing_files": missing_files,
        "gates": {
            "all_7_present": len(missing_files) == 0,
            "all_under_30mb": all_under_30mb and present_count > 0,
            "zero_conv_integer": total_conv_int == 0 and present_count > 0,
            "max_file_bytes": max_bytes,
            "max_file_mb": round(max_bytes / 1e6, 2),
            "total_suite_mb": round(total_bytes / 1e6, 2),
            "total_parameters": total_params,
            "total_conv_integer": total_conv_int,
            "total_quant_ops": total_quant_ops,
        },
        "models": results,
    }


def benchmark_thread_scaling(
    models_dir: Path,
    threads: list[int],
    repeats: int,
) -> dict[str, Any]:
    """Benchmark 1T/2T/4T CPU inference scaling across Voice, Sense, Ear, and Read via ONNX Runtime."""
    pkgs = _detect_runtime_packages()
    missing = [p for p in ("numpy", "onnxruntime") if not pkgs[p]]
    if missing:
        return {
            "status": "skipped_missing_runtime",
            "missing_packages": missing,
            "threads_requested": threads,
            "modalities": {},
        }

    import numpy as np
    from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX

    modalities: dict[str, Any] = {}

    # 1. Voice v2 Lite & Pro
    for vid, fname in (
        ("voice_v2_lite", "shobdo-voice-v2-lite-int8.onnx"),
        ("voice_v2_pro", "shobdo-voice-v2-pro-int8.onnx"),
    ):
        vpath = models_dir / fname
        if not vpath.is_file():
            modalities[vid] = {"status": "missing_model", "file": fname}
            continue
        lat_map: dict[int, float] = {}
        detail: dict[str, Any] = {}
        for t in threads:
            engine = VoiceONNX(vpath, threads=t)
            engine.speak(VOICE_PROBES[0], voice="in_female")
            lats: list[float] = []
            audio_s = 0.0
            wall_s = 0.0
            for _ in range(repeats):
                for txt in VOICE_PROBES[:2]:
                    t0 = time.perf_counter()
                    pcm, sr = engine.speak(txt, voice="in_female")
                    dt = time.perf_counter() - t0
                    lats.append(dt * 1000.0)
                    wall_s += dt
                    audio_s += len(pcm) / float(sr)
            mean_ms = statistics.mean(lats)
            lat_map[t] = mean_ms
            detail[str(t)] = {
                "mean_latency_ms": round(mean_ms, 2),
                "p50_latency_ms": round(_percentile(lats, 50.0), 2),
                "p95_latency_ms": round(_percentile(lats, 95.0), 2),
                "realtime_factor_x": round(audio_s / max(wall_s, 1e-9), 2),
                "rtf": round(wall_s / max(audio_s, 1e-9), 4),
            }
        modalities[vid] = {
            "status": "ok",
            "file": fname,
            "scaling": compute_thread_scaling_efficiency(lat_map),
            "measurements": detail,
        }

    # 2. Sense v2.0 (4 core probes across thread counts)
    sense_meta = models_dir / "shobdo-sense-meta.json"
    if sense_meta.is_file() and (models_dir / "shobdo-sense-encoder-int8.onnx").is_file():
        lat_map = {}
        detail = {}
        for t in threads:
            engine = SenseONNX(models_dir, threads=t)
            engine.run(SENSE_PROBES[0][1], mode=SENSE_PROBES[0][0], max_new_tokens=48)
            lats = []
            for _ in range(repeats):
                for mode, text in SENSE_PROBES[:4]:
                    t0 = time.perf_counter()
                    engine.run(text, mode=mode, max_new_tokens=48)
                    lats.append((time.perf_counter() - t0) * 1000.0)
            mean_ms = statistics.mean(lats)
            lat_map[t] = mean_ms
            detail[str(t)] = {
                "mean_latency_ms": round(mean_ms, 2),
                "p50_latency_ms": round(_percentile(lats, 50.0), 2),
                "p95_latency_ms": round(_percentile(lats, 95.0), 2),
            }
        modalities["sense_v2"] = {
            "status": "ok",
            "scaling": compute_thread_scaling_efficiency(lat_map),
            "measurements": detail,
        }
    else:
        modalities["sense_v2"] = {"status": "missing_model"}

    # 3. Ear v1.2 FC22 (streaming 320 ms chunk benchmark)
    ear_path = models_dir / "shobdo-ear-fc22-int8.onnx"
    if ear_path.is_file():
        lat_map = {}
        detail = {}
        rng_np = np.random.default_rng(20261207)
        chunk_mel = rng_np.standard_normal((1, 32, 80)).astype(np.float32) * 0.5
        for t in threads:
            engine = EarONNX(ear_path, threads=t)
            caches = engine.reset_caches()
            out_index = {name: idx for idx, name in enumerate(getattr(engine, "_output_names", ()))}
            # Warmup
            engine.session.run(None, {"mel": chunk_mel, **caches})
            lats = []
            for _ in range(max(repeats * 4, 8)):
                t0 = time.perf_counter()
                outs = engine.session.run(None, {"mel": chunk_mel, **caches})
                lats.append((time.perf_counter() - t0) * 1000.0)
                caches = {k: outs[out_index.get(f"next_{k}", i + 1)] for i, k in enumerate(engine._cache_names)}
            mean_ms = statistics.mean(lats)
            lat_map[t] = mean_ms
            detail[str(t)] = {
                "mean_chunk_320ms_ms": round(mean_ms, 3),
                "p50_chunk_ms": round(_percentile(lats, 50.0), 3),
                "p95_chunk_ms": round(_percentile(lats, 95.0), 3),
                "streaming_rtf": round(mean_ms / 320.0, 5),
            }
        modalities["ear_v12_fc22"] = {
            "status": "ok",
            "file": ear_path.name,
            "scaling": compute_thread_scaling_efficiency(lat_map),
            "measurements": detail,
        }
    else:
        modalities["ear_v12_fc22"] = {"status": "missing_model"}

    # 4. Read v2.0 (DBNet-Lite 512x512 + 10-line SVTR-LCNet page benchmark)
    det_path = models_dir / "shobdo-read-det-int8.onnx"
    rec_path = models_dir / "shobdo-read-rec-int8.onnx"
    if det_path.is_file() and rec_path.is_file():
        lat_map = {}
        detail = {}
        det_in = np.zeros((1, 3, 512, 512), dtype=np.float32)
        det_in[:, :, 120:160, 40:460] = 0.85
        rec_in = np.zeros((1, 3, 48, 320), dtype=np.float32)
        rec_in[:, :, 12:36, 16:304] = 0.75
        for t in threads:
            engine = ReadONNX(models_dir, threads=t)
            engine.det.run(None, {"image": det_in})
            engine.rec.run(None, {"line_img": rec_in})
            det_lats: list[float] = []
            rec_page_lats: list[float] = []
            tot_lats: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                engine.det.run(None, {"image": det_in})
                dt_det = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                for _line in range(10):
                    engine.rec.run(None, {"line_img": rec_in})
                dt_rec10 = (time.perf_counter() - t1) * 1000.0
                det_lats.append(dt_det)
                rec_page_lats.append(dt_rec10)
                tot_lats.append(dt_det + dt_rec10)
            mean_tot = statistics.mean(tot_lats)
            lat_map[t] = mean_tot
            detail[str(t)] = {
                "mean_det_512_ms": round(statistics.mean(det_lats), 2),
                "mean_rec_10lines_ms": round(statistics.mean(rec_page_lats), 2),
                "mean_page_10lines_ms": round(mean_tot, 2),
                "p95_page_ms": round(_percentile(tot_lats, 95.0), 2),
            }
        modalities["read_v2"] = {
            "status": "ok",
            "scaling": compute_thread_scaling_efficiency(lat_map),
            "measurements": detail,
        }
    else:
        modalities["read_v2"] = {"status": "missing_model"}

    return {
        "status": "ok",
        "threads_requested": threads,
        "repeats": repeats,
        "modalities": modalities,
    }


def _probe_ear_ctc_entropy(models_dir: Path) -> dict[str, Any]:
    """Measure Ear v1.2 CTC emission entropy & spike concentration on Voice-synthesized & synthetic probes."""
    import numpy as np
    from shobdo import EarONNX, VoiceONNX
    from shobdo_ear.frontend import LOG_FLOOR, SR, extract_log_mel, resample_fir

    ear_path = models_dir / "shobdo-ear-fc22-int8.onnx"
    if not ear_path.is_file():
        return {"status": "missing_model"}

    ear = EarONNX(ear_path, threads=1)
    audio_probes: list[tuple[str, str, list[float], int]] = []

    # Clean Bangla speech probes synthesized locally by Voice v2 Lite (zero external downloads)
    voice_path = models_dir / "shobdo-voice-v2-lite-int8.onnx"
    if voice_path.is_file():
        voice = VoiceONNX(voice_path, threads=1)
        for idx, txt in enumerate(VOICE_PROBES[:3]):
            pcm, sr = voice.speak(txt, voice="in_female")
            audio_probes.append((f"clean_voice_probe_{idx}", "clean_speech", pcm.tolist(), int(sr)))

    # Synthetic control probes: modulated formant-like chirp + quiet white noise
    n_s = SR * 2
    t_ax = [i / float(SR) for i in range(n_s)]
    chirp = [
        0.25 * math.sin(2.0 * math.pi * (180.0 + 90.0 * math.sin(2.0 * math.pi * 2.5 * t)) * t)
        + 0.12 * math.sin(2.0 * math.pi * 720.0 * t) * (0.5 + 0.5 * math.sin(2.0 * math.pi * 4.0 * t))
        for t in t_ax
    ]
    rng = random.Random(20261207)
    noise = [rng.gauss(0.0, 0.02) for _ in range(SR)]
    audio_probes.append(("synthetic_formant_chirp", "synthetic_harmonic", chirp, SR))
    audio_probes.append(("synthetic_low_noise", "noise_control", noise, SR))

    log_floor = math.log(LOG_FLOOR)
    m_mean = ear.meta.get("mel_mean")
    m_inv = ear.meta.get("mel_inv_std")
    chunk_frames = int(ear.meta.get("chunk_mel_frames", 32))
    blank_id = int(ear.blank_id)

    probe_reports: list[dict[str, Any]] = []
    all_ent: list[float] = []
    speech_blank_ratios: list[float] = []
    noise_blank_ratios: list[float] = []

    for name, kind, samples, sr in audio_probes:
        pcm16 = resample_fir(samples, sr, SR) if sr != SR else samples
        frames, _ = extract_log_mel(pcm16)
        if not frames:
            continue
        mel = np.asarray(frames, dtype=np.float32)
        if m_mean and m_inv:
            mean_v = np.asarray(m_mean, dtype=np.float32)
            inv_v = np.asarray(m_inv, dtype=np.float32)
            mel = (mel - mean_v[None, :]) * inv_v[None, :]
            pad_vec = ((log_floor - mean_v) * inv_v).astype(np.float32)
        else:
            pad_vec = np.full((mel.shape[1],), log_floor, dtype=np.float32)

        caches = ear.reset_caches()
        out_index = {name: idx for idx, name in enumerate(getattr(ear, "_output_names", ()))}
        lp_idx = out_index.get("log_probs", 0)
        lp_rows: list[list[float]] = []
        raw_len = len(mel)
        for st in range(0, raw_len, chunk_frames):
            chunk = mel[st : st + chunk_frames]
            if len(chunk) < chunk_frames:
                pad_n = chunk_frames - len(chunk)
                chunk = np.concatenate((chunk, np.broadcast_to(pad_vec[None, :], (pad_n, mel.shape[1]))), axis=0)
            outs = ear.session.run(None, {"mel": chunk[None, :, :], **caches})
            lp_rows.extend(outs[lp_idx][0].tolist())
            caches = {k: outs[out_index.get(f"next_{k}", i + 1)] for i, k in enumerate(ear._cache_names)}

        keep = max(raw_len // 8, 1)
        lp_valid = lp_rows[:keep]
        spike_sum = ear_ctc_spike_summary(lp_valid, blank_id=blank_id)

        frame_ents: list[float] = []
        blank_ents: list[float] = []
        spike_ents: list[float] = []
        spike_probs: list[float] = []
        spike_margins: list[float] = []

        for row in lp_valid:
            st_m = log_probs_entropy_and_margin(row)
            frame_ents.append(st_m["entropy_bits"])
            if st_m["top1_id"] == blank_id:
                blank_ents.append(st_m["entropy_bits"])
            else:
                spike_ents.append(st_m["entropy_bits"])
                spike_probs.append(st_m["top1_prob"])
                spike_margins.append(st_m["prob_margin"])

        spike_pos = [s["frame"] for s in spike_sum["spike_frames"]]
        gaps = [spike_pos[i + 1] - spike_pos[i] for i in range(len(spike_pos) - 1)]
        audio_dur_s = len(pcm16) / float(SR)

        all_ent.extend(frame_ents)
        if kind == "clean_speech":
            speech_blank_ratios.append(spike_sum["blank_ratio"])
        elif kind == "noise_control":
            noise_blank_ratios.append(spike_sum["blank_ratio"])

        probe_reports.append(
            {
                "probe": name,
                "kind": kind,
                "audio_s": round(audio_dur_s, 3),
                "frames": spike_sum["frames"],
                "spike_count": len(spike_pos),
                "blank_ratio": spike_sum["blank_ratio"],
                "spikes_per_sec": round(len(spike_pos) / max(audio_dur_s, 1e-6), 2),
                "mean_entropy_bits": round(statistics.mean(frame_ents), 4) if frame_ents else 0.0,
                "p50_entropy_bits": round(_percentile(frame_ents, 50.0), 4),
                "p95_entropy_bits": round(_percentile(frame_ents, 95.0), 4),
                "blank_frame_mean_entropy_bits": round(statistics.mean(blank_ents), 4) if blank_ents else 0.0,
                "spike_frame_mean_entropy_bits": round(statistics.mean(spike_ents), 4) if spike_ents else 0.0,
                "mean_spike_top1_prob": round(statistics.mean(spike_probs), 4) if spike_probs else 0.0,
                "mean_spike_prob_margin": round(statistics.mean(spike_margins), 4) if spike_margins else 0.0,
                "mean_inter_spike_frames": round(statistics.mean(gaps), 2) if gaps else 0.0,
            }
        )

    return {
        "status": "ok",
        "probe_count": len(probe_reports),
        "overall_mean_entropy_bits": round(statistics.mean(all_ent), 4) if all_ent else 0.0,
        "clean_speech_mean_blank_ratio": round(statistics.mean(speech_blank_ratios), 4) if speech_blank_ratios else None,
        "noise_control_blank_ratio": round(statistics.mean(noise_blank_ratios), 4) if noise_blank_ratios else None,
        "probes": probe_reports,
    }


def _build_read_line_tensors(np: Any) -> list[tuple[str, Any]]:
    """Build deterministic Bangla line tensors (48xW) from golden fixture, PIL fonts, or synthetic strokes."""
    lines: list[tuple[str, Any]] = []

    golden_bin = REPO_ROOT / "tests" / "fixtures" / "read_canvas_golden.bin"
    golden_meta = REPO_ROOT / "tests" / "fixtures" / "read_canvas_golden.json"
    if golden_bin.is_file() and golden_meta.is_file():
        meta = json.loads(golden_meta.read_text(encoding="utf-8"))
        h = int(meta.get("height", 48))
        w = int(meta.get("width", 0))
        arr = np.frombuffer(golden_bin.read_bytes(), dtype=np.float32)
        if w > 0 and arr.size == 3 * h * w:
            lines.append(("golden_read_canvas", arr.reshape(1, 3, h, w)))

    # Try rendering crisp Bangla text lines via PIL if installed
    try:
        from PIL import Image, ImageDraw, ImageFont
        from shobdo_read.postprocess import resize_and_normalize_line_rgb

        font_cands = (
            "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
            "/usr/share/fonts/truetype/lohit-bengali/Lohit-Bengali.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        )
        font_path = next((fp for fp in font_cands if Path(fp).is_file()), None)
        font = ImageFont.truetype(font_path, 30) if font_path else ImageFont.load_default()
        for idx, text in enumerate(READ_TEXT_PROBES[:6]):
            img = Image.new("RGB", (440, 56), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.text((12, 10), text, fill=(15, 15, 15), font=font)
            flat_rgb = [v for pix in img.getdata() for v in pix]
            chw, out_h, out_w = resize_and_normalize_line_rgb(flat_rgb, img.width, img.height, target_h=48, max_w=640)
            lines.append((f"rendered_line_{idx}", np.asarray(chw, dtype=np.float32).reshape(1, 3, out_h, out_w)))
    except Exception:
        pass

    # Always include deterministic synthetic matra-bar line probes if <4 lines available
    if len(lines) < 4:
        for idx in range(4):
            w = 256 + idx * 64
            canvas = np.ones((1, 3, 48, w), dtype=np.float32)
            # Horizontal matra top-bar + periodic vertical glyph stems mimicking Bengali script geometry
            canvas[:, :, 12:15, 16 : w - 16] = -0.9
            for x in range(20, w - 20, 14 + idx * 2):
                canvas[:, :, 14:36, x : x + 3] = -0.85
                canvas[:, :, 22:25, x : min(x + 9, w - 16)] = -0.75
            lines.append((f"synthetic_matra_line_{idx}", canvas))

    return lines


def _probe_read_svtr_confidence(models_dir: Path) -> dict[str, Any]:
    """Measure Read v2.0 SVTR-LCNet confidence & CTC entropy distribution plus DBNet foreground density."""
    import numpy as np
    from shobdo import ReadONNX
    from shobdo_read.vocab import ctc_decode_with_conf

    if not ((models_dir / "shobdo-read-det-int8.onnx").is_file() and (models_dir / "shobdo-read-rec-int8.onnx").is_file()):
        return {"status": "missing_model"}

    engine = ReadONNX(models_dir, threads=1)
    line_tensors = _build_read_line_tensors(np)

    confs: list[float] = []
    all_frame_ents: list[float] = []
    nonblank_ents: list[float] = []
    nonblank_top1: list[float] = []
    blank_ratios: list[float] = []
    line_reports: list[dict[str, Any]] = []

    for name, rec_in in line_tensors:
        lp = engine.rec.run(None, {"line_img": rec_in})[0][0]
        ids = np.argmax(lp, axis=-1).tolist()
        probs = np.exp(np.max(lp, axis=-1)).tolist()
        text, conf = ctc_decode_with_conf(list(zip(ids, probs)))
        confs.append(float(conf))

        f_ents: list[float] = []
        nb_count = 0
        for row in lp.tolist():
            st_m = log_probs_entropy_and_margin(row)
            f_ents.append(st_m["entropy_bits"])
            all_frame_ents.append(st_m["entropy_bits"])
            if st_m["top1_id"] != 0:
                nb_count += 1
                nonblank_ents.append(st_m["entropy_bits"])
                nonblank_top1.append(st_m["top1_prob"])

        b_ratio = round(1.0 - nb_count / max(len(ids), 1), 4)
        blank_ratios.append(b_ratio)
        line_reports.append(
            {
                "probe": name,
                "width_px": int(rec_in.shape[-1]),
                "timesteps": len(ids),
                "nonblank_steps": nb_count,
                "blank_ratio": b_ratio,
                "decoded_conf": round(float(conf), 4),
                "bypasses_sense_gate_092": bool(conf >= 0.92),
                "mean_frame_entropy_bits": round(statistics.mean(f_ents), 4) if f_ents else 0.0,
                "decoded_preview": text[:48],
            }
        )

    # DBNet-Lite 512x512 foreground probability density probe
    det_in = np.ones((1, 3, 512, 512), dtype=np.float32)
    for row_y in (90, 170, 250, 330):
        det_in[:, :, row_y : row_y + 24, 48:464] = -0.85
    pmap = engine.det.run(None, {"image": det_in})[0][0, 0]
    p_flat = pmap.reshape(-1).astype(np.float64)

    return {
        "status": "ok",
        "line_count": len(line_reports),
        "confidence_distribution": {
            "mean": round(statistics.mean(confs), 4) if confs else 0.0,
            "std": round(statistics.pstdev(confs), 4) if len(confs) > 1 else 0.0,
            "p10": round(_percentile(confs, 10.0), 4),
            "p50": round(_percentile(confs, 50.0), 4),
            "p90": round(_percentile(confs, 90.0), 4),
            "frac_ge_092_gate": round(sum(1 for c in confs if c >= 0.92) / max(len(confs), 1), 4),
        },
        "ctc_entropy_summary": {
            "mean_frame_entropy_bits": round(statistics.mean(all_frame_ents), 4) if all_frame_ents else 0.0,
            "nonblank_mean_entropy_bits": round(statistics.mean(nonblank_ents), 4) if nonblank_ents else 0.0,
            "nonblank_mean_top1_prob": round(statistics.mean(nonblank_top1), 4) if nonblank_top1 else 0.0,
            "mean_blank_ratio": round(statistics.mean(blank_ratios), 4) if blank_ratios else 0.0,
        },
        "dbnet_probe": {
            "prob_mean": round(float(np.mean(p_flat)), 4),
            "prob_p95": round(float(np.percentile(p_flat, 95.0)), 4),
            "prob_max": round(float(np.max(p_flat)), 4),
            "foreground_frac_ge_035": round(float(np.mean(p_flat >= 0.35)), 4),
        },
        "lines": line_reports,
    }


def _probe_sense_entropy_and_cka(models_dir: Path, max_steps: int = 40) -> dict[str, Any]:
    """Measure Sense v2.0 10-mode decoder token entropy + 8-layer encoder cross-attention CKA geometry."""
    import numpy as np
    from shobdo import SenseONNX
    from shobdo_sense.frontend import MODE_MIX, encode_source, mix_latin_bias_ids

    if not (
        (models_dir / "shobdo-sense-meta.json").is_file()
        and (models_dir / "shobdo-sense-encoder-int8.onnx").is_file()
        and (models_dir / "shobdo-sense-decoder-int8.onnx").is_file()
    ):
        return {"status": "missing_model"}

    engine = SenseONNX(models_dir, threads=1)
    cfg = engine.meta["config"]
    n_layers = int(cfg["dec_layers"])
    pad_id = int(cfg.get("pad_id", 0))
    eos_id = int(cfg["eos_id"])
    bos_id = int(cfg["bos_id"])
    schema = int(getattr(engine, "frontend_schema", 2))

    # Accumulate 8-layer cross-attention Key & Value representations across all 10 probes for real CKA
    layer_k_chunks: list[list[Any]] = [[] for _ in range(n_layers)]
    layer_v_chunks: list[list[Any]] = [[] for _ in range(n_layers)]

    per_mode: dict[str, dict[str, Any]] = {}
    all_ent: list[float] = []
    all_top1: list[float] = []
    all_margins: list[float] = []

    for mode, text in SENSE_PROBES:
        ids, feats = encode_source(text, mode, cfg["max_src_len"], schema=schema)
        src_mask = np.ones((1, len(ids)), dtype=np.float32)
        cross = engine.enc.run(
            None,
            {
                "src_ids": np.array([ids], dtype=np.int64),
                "src_feats": np.array([feats], dtype=np.float32),
                "src_mask": src_mask,
            },
        )
        for li in range(n_layers):
            # cross_k_i / cross_v_i have shape (1, n_heads, src_len, d_kv) -> (src_len, n_heads * d_kv)
            k_arr = np.transpose(cross[2 * li][0], (1, 0, 2)).reshape(len(ids), -1)
            v_arr = np.transpose(cross[2 * li + 1][0], (1, 0, 2)).reshape(len(ids), -1)
            layer_k_chunks[li].append(k_arr)
            layer_v_chunks[li].append(v_arr)

        bias_ids = mix_latin_bias_ids(text, engine.tok["pieces"]) if mode == MODE_MIX else []
        base = {
            "src_mask": src_mask,
            **{f"cross_{'kv'[o]}_{i}": cross[2 * i + o] for i in range(n_layers) for o in (0, 1)},
        }
        past = [np.zeros((1, int(cfg["dec_n_heads"]), 0, int(cfg["dec_d_kv"])), dtype=np.float32) for _ in range(2 * n_layers)]
        cur_tok = bos_id
        gen: list[int] = []
        mode_ents: list[float] = []
        mode_top1: list[float] = []
        mode_margins: list[float] = []
        tok_buf = np.empty((1, 1), dtype=np.int64)
        step_buf = np.empty((1,), dtype=np.int64)

        for step in range(min(max_steps, int(cfg["max_tgt_len"]) - 1)):
            tok_buf[0, 0] = cur_tok
            step_buf[0] = step
            outs = engine.dec.run(
                None,
                {
                    **base,
                    "token_id": tok_buf,
                    "step_pos": step_buf,
                    **{f"past_{'kv'[o]}_{i}": past[2 * i + o] for i in range(n_layers) for o in (0, 1)},
                },
            )
            logits = outs[0][0].astype(np.float64, copy=True)
            if pad_id >= 0:
                logits[pad_id] = -1e9
            if step == 0:
                logits[eos_id] = -1e9
            if bias_ids:
                logits[bias_ids] += 1.5

            # Vectorized softmax entropy + top1/top2 margin over 8192-vocab logits
            mx = float(np.max(logits))
            exps = np.exp(logits - mx)
            probs = exps / float(np.sum(exps))
            nz = probs[probs > 1e-15]
            ent = float(-np.sum(nz * np.log2(nz)))
            top2_idx = np.argpartition(probs, -2)[-2:]
            top2_vals = sorted((float(probs[i]) for i in top2_idx), reverse=True)
            top1_p = top2_vals[0]
            top2_p = top2_vals[1] if len(top2_vals) > 1 else 0.0
            nxt = int(np.argmax(logits))

            mode_ents.append(ent)
            mode_top1.append(top1_p)
            mode_margins.append(top1_p - top2_p)
            all_ent.append(ent)
            all_top1.append(top1_p)
            all_margins.append(top1_p - top2_p)

            if nxt == eos_id:
                break
            gen.append(nxt)
            cur_tok = nxt
            past = outs[1:]

        mean_h = statistics.mean(mode_ents) if mode_ents else 0.0
        per_mode[mode] = {
            "generated_tokens": len(gen),
            "decoder_steps": len(mode_ents),
            "mean_entropy_bits": round(mean_h, 4),
            "perplexity": round(2.0 ** min(mean_h, 20.0), 4),
            "mean_top1_prob": round(statistics.mean(mode_top1), 4) if mode_top1 else 0.0,
            "mean_prob_margin": round(statistics.mean(mode_margins), 4) if mode_margins else 0.0,
            "output_preview": engine._decode_sp(gen, engine.tok["pieces"])[:64],
        }

    k_mats = [np.concatenate(chunks, axis=0) for chunks in layer_k_chunks]
    v_mats = [np.concatenate(chunks, axis=0) for chunks in layer_v_chunks]
    k_cka = compute_cross_layer_cka_matrix(k_mats, layer_names=[f"dec_layer_{i}_cross_k" for i in range(n_layers)])
    v_cka = compute_cross_layer_cka_matrix(v_mats, layer_names=[f"dec_layer_{i}_cross_v" for i in range(n_layers)])

    overall_h = statistics.mean(all_ent) if all_ent else 0.0
    return {
        "status": "ok",
        "modes_probed": len(per_mode),
        "total_decoder_steps": len(all_ent),
        "overall_mean_entropy_bits": round(overall_h, 4),
        "overall_perplexity": round(2.0 ** min(overall_h, 20.0), 4),
        "overall_mean_top1_prob": round(statistics.mean(all_top1), 4) if all_top1 else 0.0,
        "overall_mean_prob_margin": round(statistics.mean(all_margins), 4) if all_margins else 0.0,
        "per_mode": per_mode,
        "cross_attention_key_cka": k_cka,
        "cross_attention_value_cka": v_cka,
    }


def probe_modality_mechanisms(models_dir: Path) -> dict[str, Any]:
    """Run Ear CTC entropy, Read SVTR confidence, and Sense token entropy + CKA probes when ORT is present."""
    pkgs = _detect_runtime_packages()
    missing = [p for p in ("numpy", "onnxruntime") if not pkgs[p]]
    if missing:
        return {
            "status": "skipped_missing_runtime",
            "missing_packages": missing,
            "ear_ctc": {"status": "skipped_missing_runtime"},
            "read_svtr": {"status": "skipped_missing_runtime"},
            "sense_decoder": {"status": "skipped_missing_runtime"},
        }

    return {
        "status": "ok",
        "ear_ctc": _probe_ear_ctc_entropy(models_dir),
        "read_svtr": _probe_read_svtr_confidence(models_dir),
        "sense_decoder": _probe_sense_entropy_and_cka(models_dir),
    }


def run_pareto_analysis() -> dict[str, Any]:
    """Compute exact 3-objective Pareto frontiers across all 4 modalities."""
    by_modality = {fam: summarize_pareto_dominance(entries) for fam, entries in PARETO_BENCHMARK_CATALOG.items()}
    shobdo_on_frontier = sum(v["shobdo_summary"]["shobdo_on_frontier"] for v in by_modality.values())
    shobdo_total = sum(v["shobdo_summary"]["shobdo_total"] for v in by_modality.values())
    baselines_dom = sum(len(v["shobdo_summary"]["baselines_dominated_by_shobdo"]) for v in by_modality.values())
    baselines_total = sum(v["shobdo_summary"]["baseline_total"] for v in by_modality.values())
    return {
        "by_modality": by_modality,
        "cross_family_totals": {
            "shobdo_total": shobdo_total,
            "shobdo_on_frontier": shobdo_on_frontier,
            "shobdo_frontier_rate_pct": round(100.0 * shobdo_on_frontier / max(shobdo_total, 1), 2),
            "baselines_total": baselines_total,
            "baselines_dominated_by_shobdo": baselines_dom,
            "baselines_dominated_by_shobdo_pct": round(100.0 * baselines_dom / max(baselines_total, 1), 2),
        },
    }


def build_dry_run_payload(models_dir: Path, threads: list[int]) -> dict[str, Any]:
    """Zero-dependency synthetic + disk-size dry-run verifying every analytical primitive end-to-end."""
    rng = random.Random(20261207)

    # 1. Synthetic weight archetypes mirroring Voice DSP vs Read SVTR vs Sense tied embeddings
    dsp_proj = [[rng.gauss(0.0, 0.05) for _ in range(24)] for _ in range(24)]
    for k in range(3):
        dsp_proj[k][k] = 18.0 * (1 if k % 2 == 0 else -1)
    svtr_conv = [[rng.uniform(-0.25, 0.25) for _ in range(24)] for _ in range(24)]
    sense_emb = [[rng.gauss(0.0, 0.12) for _ in range(24)] for _ in range(24)]
    synth_weights = {
        "voice.vocoder.harmonic_proj": dsp_proj,
        "read.svtr_lcnet.block0.conv": svtr_conv,
        "sense.tied_embedding.int8": sense_emb,
    }
    synth_weight_profile = weight_outlier_and_kurtosis_profile(synth_weights)

    # 2. Synthetic 4-loop representational trajectory with Loop 2 -> Loop 3 dialect transformation dip
    base = [[rng.gauss(0.0, 1.0) for _ in range(12)] for _ in range(20)]
    loop1 = [[v + rng.gauss(0.0, 0.05) for v in row] for row in base]
    loop2 = [[v + rng.gauss(0.0, 0.08) for v in row] for row in loop1]
    loop3 = [[0.6 * v + 0.8 * rng.gauss(0.0, 1.0) for v in row] for row in loop2]
    loop4 = [[v + rng.gauss(0.0, 0.06) for v in row] for row in loop3]
    synth_cka = compute_cross_layer_cka_matrix(
        [loop1, loop2, loop3, loop4],
        layer_names=["loop_1", "loop_2", "loop_3", "loop_4"],
    )

    # 3. Synthetic thread-scaling curves demonstrating 1T, 2T, and 4T edge sweet-spot detection
    synth_scaling = {
        "voice_v2_lite": compute_thread_scaling_efficiency({1: 128.0, 2: 76.0, 4: 58.0}),
        "sense_v2": compute_thread_scaling_efficiency({1: 152.0, 2: 86.0, 4: 51.0}),
        "ear_v12_fc22": compute_thread_scaling_efficiency({1: 8.4, 2: 8.9, 4: 10.6}),
        "read_v2": compute_thread_scaling_efficiency({1: 164.0, 2: 92.0, 4: 61.0}),
    }

    # 4. Lightweight file-size presence check (zero ONNX parsing or ORT execution)
    disk_presence: dict[str, dict[str, Any]] = {}
    for spec in SHIPPED_V1_MODELS:
        p = models_dir / spec["filename"]
        if p.is_file():
            sz = p.stat().st_size
            disk_presence[spec["id"]] = {
                "filename": spec["filename"],
                "present": True,
                "size_bytes": sz,
                "size_mb": round(sz / 1e6, 2),
                "under_30mb": sz < MAX_EDGE_FILE_BYTES,
            }
        else:
            disk_presence[spec["id"]] = {"filename": spec["filename"], "present": False}

    return {
        "experiment_id": EXPERIMENT_ID,
        "mode": "dry_run",
        "environment": {
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "cpu_count": os.cpu_count() or 1,
            "python": platform.python_version(),
            "runtime_packages": _detect_runtime_packages(),
        },
        "models_dir": str(models_dir),
        "shipped_disk_check": disk_presence,
        "synthetic_weight_profile": synth_weight_profile,
        "synthetic_cross_layer_cka": synth_cka,
        "thread_scaling": {
            "status": "dry_run_synthetic",
            "threads_requested": threads,
            "modalities": synth_scaling,
        },
        "modality_probes": {
            "status": "skipped_dry_run",
            "ear_ctc": {"status": "skipped_dry_run"},
            "read_svtr": {"status": "skipped_dry_run"},
            "sense_decoder": {"status": "skipped_dry_run"},
        },
        "pareto_dominance": run_pareto_analysis(),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "EXP-INTERP-001: Cross-family mechanistic interpretability & edge quantization scaling "
            "audit across all 7 shipped Shobdo v1.0.0 ONNX models."
        )
    )
    p.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "web" / "models",
        help="Directory containing shipped Shobdo v1.0.0 ONNX models (default: web/models)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: /content/shobdo/out/interp_deep_v1.json in full mode; optional in --dry-run)",
    )
    p.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="CPU intra-op thread counts to benchmark (default: 1 2 4)",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed repeats per probe after warmup (default: 3)",
    )
    p.add_argument(
        "--max-tensors",
        type=int,
        default=None,
        help="Optional cap on tensors profiled per ONNX model (default: profile all weight tensors)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-dependency synthetic verification without loading ONNX graphs or ORT sessions",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = build_parser().parse_args(argv)
    if args.repeats < 1 or any(t < 1 for t in args.threads):
        print(f"[{EXPERIMENT_ID}] Invalid repeats={args.repeats} or threads={args.threads}", file=sys.stderr)
        return 2

    if args.dry_run:
        payload = build_dry_run_payload(args.models_dir, args.threads)
    else:
        if Path("/content").is_dir() and importlib.util.find_spec("onnxruntime") is None:
            import subprocess

            print(f"[{EXPERIMENT_ID}] Installing onnxruntime on Colab CPU...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"])
            if Path("/usr/bin/apt-get").is_file() and os.geteuid() == 0:
                subprocess.run(
                    ["apt-get", "install", "-y", "-qq", "fonts-noto-core", "fonts-lohit-beng-bengali"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        onnx_audit = audit_all_shipped_models(args.models_dir, max_tensors_per_model=args.max_tensors)
        thread_scaling = benchmark_thread_scaling(args.models_dir, args.threads, args.repeats)
        modality_probes = probe_modality_mechanisms(args.models_dir)
        pareto = run_pareto_analysis()
        payload = {
            "experiment_id": EXPERIMENT_ID,
            "mode": "full",
            "environment": {
                "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
                "cpu_count": os.cpu_count() or 1,
                "python": platform.python_version(),
                "runtime_packages": _detect_runtime_packages(),
            },
            "onnx_graph_and_weight_audit": onnx_audit,
            "thread_scaling": thread_scaling,
            "modality_probes": modality_probes,
            "pareto_dominance": pareto,
        }

    payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _assert_finite_structure(payload)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"

    out_path = args.out
    if out_path is None and not args.dry_run:
        out_path = DEFAULT_COLAB_OUT

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(serialized, encoding="utf-8")
        print(f"[{EXPERIMENT_ID}] Wrote strict JSON ({len(serialized):,} bytes) -> {out_path}", flush=True)
    else:
        print(f"[{EXPERIMENT_ID}] Dry-run OK ({len(serialized):,} bytes JSON verified finite, elapsed={payload['elapsed_s']}s)", flush=True)

    # Concise stdout summary
    pareto_tot = payload["pareto_dominance"]["cross_family_totals"]
    print(
        f"[{EXPERIMENT_ID}] Pareto: Shobdo on frontier {pareto_tot['shobdo_on_frontier']}/{pareto_tot['shobdo_total']} "
        f"({pareto_tot['shobdo_frontier_rate_pct']}%), baselines dominated "
        f"{pareto_tot['baselines_dominated_by_shobdo']}/{pareto_tot['baselines_total']} "
        f"({pareto_tot['baselines_dominated_by_shobdo_pct']}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
