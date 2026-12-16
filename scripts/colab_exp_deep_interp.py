#!/usr/bin/env python3
"""EXP-INTERP-001: Deep Cross-Family Mechanistic Interpretability & Edge Quantization Scaling Runner."""

from __future__ import annotations

import argparse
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

from scripts._train_core import (  # noqa: E402
    assert_finite_json,
    detect_runtime_packages,
    ensure_pkgs,
    find_bengali_font_path,
    percentile,
    write_strict_json,
)
from shobdo_interp.cross_modal import (  # noqa: E402
    MAX_EDGE_FILE_BYTES,
    audit_onnx_graph_anatomy,
    compute_cross_layer_cka_matrix,
    compute_thread_scaling_efficiency,
    extract_onnx_weight_tensors,
    log_probs_entropy_and_margin,
    summarize_pareto_dominance,
    weight_outlier_and_kurtosis_profile,
)
from shobdo_interp.ear import ear_ctc_spike_summary  # noqa: E402

EXPERIMENT_ID = "EXP-INTERP-001"
DEFAULT_COLAB_OUT = Path("/content/shobdo/out/interp_deep_v1.json")

SHIPPED_V1_MODELS: tuple[dict[str, str], ...] = (
    {"id": "voice_v2_lite", "family": "voice", "filename": "shobdo-voice-v2-lite-int8.onnx", "quant_strategy": "safe_int8_fp32_dsp"},
    {"id": "voice_v2_pro", "family": "voice", "filename": "shobdo-voice-v2-pro-int8.onnx", "quant_strategy": "safe_int8_fp32_dsp"},
    {"id": "sense_v2_encoder", "family": "sense", "filename": "shobdo-sense-encoder-int8.onnx", "quant_strategy": "pure_int8_looped"},
    {"id": "sense_v2_decoder", "family": "sense", "filename": "shobdo-sense-decoder-int8.onnx", "quant_strategy": "pure_int8_tied_emb"},
    {"id": "ear_v12_fc22", "family": "ear", "filename": "shobdo-ear-fc22-int8.onnx", "quant_strategy": "selective_int8_causal"},
    {"id": "read_v2_det", "family": "read", "filename": "shobdo-read-det-int8.onnx", "quant_strategy": "fp32_dbnet_lite"},
    {"id": "read_v2_rec", "family": "read", "filename": "shobdo-read-rec-int8.onnx", "quant_strategy": "selective_int8_svtr_lcnet"},
)

VOICE_PROBES: tuple[str, ...] = (
    "আমি বাংলায় গান গাই, আমি বাংলার গান গাই।",
    "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন অনেক সহজ হয়ে গেছে।",
    "বাড়ি থেকে বারি আনতে গিয়ে কাঁটা ফুটে গেল।",
    "ড. মো. করিমের জ্বর ৯৮.৬°F।",
)
SENSE_PROBES: tuple[tuple[str, str], ...] = (
    ("<bn>", "ami banglay gan gai"), ("<mix>", "kal amar office e meeting ache"), ("<dialect>", "তোর নাম কিতা?"),
    ("<fix>", "আমি আজ সকালে বারি যাব।"), ("<roman>", "আমি বাংলায় গান গাই।"), ("<norm>", "আজকে খরচ হয়েছে ৳১,২৫০ টাকা।"),
    ("<g2p>", "বিজ্ঞান ও শিক্ষা"), ("<en>", "আমি বাংলায় গান গাই।"), ("<register>", "তাহারা বিদ্যালয়ে যাইতেছে।"),
    ("<punct>", "আমি কাল ঢাকা যাব তুমি কি যাবে"),
)
READ_TEXT_PROBES: tuple[str, ...] = (
    "বাংলাদেশের রাজধানী ঢাকা।", "বিজ্ঞান ও প্রযুক্তির উন্নতি", "আমি বাংলায় গান গাই।",
    "ড. করিমের জ্বর ৯৮.৬°F", "কাঁটা আর বাড়ি, আফশোস।", "সকাল ৮:৩০ টায় অফিস",
    "রবীন্দ্রনাথ ঠাকুর ১৮৬১", "তথ্য ও যোগাযোগ প্রযুক্তি",
)

PARETO_BENCHMARK_CATALOG: dict[str, list[dict[str, Any]]] = {
    "voice": [
        {"name": "Shobdo Voice v2 Lite (Safe-INT8)", "family": "voice", "is_shobdo": True, "size_mb": 9.13, "latency_or_rtf": 0.0229, "error_pct": 6.02, "metric_note": "1T CPU inv-RTF (43.7x RT), N=160 440-tok PER%"},
        {"name": "Shobdo Voice v2 Pro-A SF+ (Safe-INT8)", "family": "voice", "is_shobdo": True, "size_mb": 9.95, "latency_or_rtf": 0.0337, "error_pct": 5.00, "metric_note": "1T CPU inv-RTF (29.7x RT), N=160 440-tok PER%"},
        {"name": "Shobdo Voice Lite v0.3 (FP32)", "family": "voice", "is_shobdo": True, "size_mb": 20.07, "latency_or_rtf": 0.0221, "error_pct": 7.81, "metric_note": "1T CPU inv-RTF (45.3x RT), PER%"},
        {"name": "MMS-TTS-ben (VITS FP32 ref)", "family": "voice", "is_shobdo": False, "size_mb": 145.0, "latency_or_rtf": 0.18, "error_pct": 12.4, "metric_note": "Published CPU VITS footprint & Bengali PER reference"},
        {"name": "XTTS-v2 Multilingual (ref)", "family": "voice", "is_shobdo": False, "size_mb": 1800.0, "latency_or_rtf": 1.45, "error_pct": 11.8, "metric_note": "Published autoregressive multilingual TTS CPU reference"},
    ],
    "sense": [
        {"name": "Shobdo Sense v2.0 (Pure-INT8 Split)", "family": "sense", "is_shobdo": True, "size_mb": 48.13, "latency_or_rtf": 11.09, "error_pct": 18.17, "metric_note": "1T CPU ms/tok (90.2 tok/s), Vashantor 5-region CER%"},
        {"name": "BanglaT5-247M (FP32 ref)", "family": "sense", "is_shobdo": False, "size_mb": 990.0, "latency_or_rtf": 85.0, "error_pct": 24.5, "metric_note": "Published BanglaT5 seq2seq CPU ms/tok & dialect CER ref"},
        {"name": "mT5-base-580M (FP32 ref)", "family": "sense", "is_shobdo": False, "size_mb": 2320.0, "latency_or_rtf": 160.0, "error_pct": 31.2, "metric_note": "Published multilingual mT5-base CPU reference"},
    ],
    "ear": [
        {"name": "Shobdo Ear v1.2 FC22 (Selective INT8)", "family": "ear", "is_shobdo": True, "size_mb": 23.31, "latency_or_rtf": 0.0267, "error_pct": 17.25, "metric_note": "1T CPU streaming RTF, SUBAK.KO bn-BD CER%"},
        {"name": "Whisper-tiny (FP32 ref)", "family": "ear", "is_shobdo": False, "size_mb": 151.0, "latency_or_rtf": 0.21, "error_pct": 41.5, "metric_note": "Published Whisper-tiny CPU RTF & Bengali CER reference"},
        {"name": "Whisper-small (FP32 ref)", "family": "ear", "is_shobdo": False, "size_mb": 967.0, "latency_or_rtf": 0.85, "error_pct": 24.8, "metric_note": "Published Whisper-small CPU RTF & Bengali CER reference"},
        {"name": "IndicConformer-600M (FP32 ref)", "family": "ear", "is_shobdo": False, "size_mb": 2400.0, "latency_or_rtf": 1.20, "error_pct": 11.5, "metric_note": "Server-scale multilingual teacher reference (lowest CER)"},
    ],
    "read": [
        {"name": "Shobdo Read v2.0 (DBNet + SVTR INT8)", "family": "read", "is_shobdo": True, "size_mb": 6.19, "latency_or_rtf": 26.62, "error_pct": 2.14, "metric_note": "1T CPU ms/line, Multi-Font Printed CER% (0.00% INT8 drift)"},
        {"name": "Tesseract 5 ben (LSTM ref)", "family": "read", "is_shobdo": False, "size_mb": 15.8, "latency_or_rtf": 185.0, "error_pct": 14.2, "metric_note": "Published Tesseract 5 Bengali CPU ms/line & printed CER ref"},
        {"name": "EasyOCR-bn (CRAFT + CRNN ref)", "family": "read", "is_shobdo": False, "size_mb": 112.0, "latency_or_rtf": 340.0, "error_pct": 18.6, "metric_note": "Published EasyOCR Bengali CPU ms/line & printed CER ref"},
    ],
}


def _detect_pkgs() -> dict[str, bool]:
    return detect_runtime_packages(("numpy", "onnx", "onnxruntime", "PIL"))


def _summarize_fp32_vs_quantized_layers(wp: dict[str, Any]) -> dict[str, Any]:
    layers = wp.get("layers") or {}
    def _agg(grp: list[dict[str, Any]]) -> dict[str, Any]:
        if not grp:
            return dict.fromkeys(("mean_excess_kurtosis", "max_excess_kurtosis", "mean_outlier_ratio", "max_outlier_ratio", "mean_dynamic_range_db", "max_dynamic_range_db", "mean_effective_rank_pct")) | {"count": 0}
        ranks = [g["effective_rank_pct"] for g in grp if g.get("effective_rank_pct") is not None]
        return {
            "count": len(grp),
            "mean_excess_kurtosis": round(sum(g["excess_kurtosis"] for g in grp) / len(grp), 4),
            "max_excess_kurtosis": round(max(g["excess_kurtosis"] for g in grp), 4),
            "mean_outlier_ratio": round(sum(g["outlier_ratio_p999_to_median"] for g in grp) / len(grp), 4),
            "max_outlier_ratio": round(max(g["outlier_ratio_p999_to_median"] for g in grp), 4),
            "mean_dynamic_range_db": round(sum(g["dynamic_range_db"] for g in grp) / len(grp), 2),
            "max_dynamic_range_db": round(max(g["dynamic_range_db"] for g in grp), 2),
            "mean_effective_rank_pct": round(sum(ranks) / len(ranks), 2) if ranks else None,
        }
    return {"fp32_retained_layers": _agg([v for k, v in layers.items() if not k.endswith("_quantized")]), "quantized_layers": _agg([v for k, v in layers.items() if k.endswith("_quantized")])}


def audit_all_shipped_models(models_dir: Path, *, max_tensors_per_model: int | None = None, pure_python_rank_cap: int = 32) -> dict[str, Any]:
    results, missing = {}, []
    max_b = tot_b = tot_p = tot_ci = tot_q = 0
    for sp in SHIPPED_V1_MODELS:
        mid, fn = sp["id"], sp["filename"]
        if not (p := models_dir / fn).is_file():
            missing.append(fn)
            results[mid] = {"status": "missing", "filename": fn, "family": sp["family"]}
            continue
        anat = audit_onnx_graph_anatomy(p, max_edge_bytes=MAX_EDGE_FILE_BYTES)
        prof = weight_outlier_and_kurtosis_profile(extract_onnx_weight_tensors(p, dequantize=True, include_1d=False, include_constant_tensors=(sp["family"] == "voice"), min_numel=16, max_tensors=max_tensors_per_model), pure_python_rank_cap=pure_python_rank_cap)
        max_b, tot_b, tot_p = max(max_b, anat["size_bytes"]), tot_b + anat["size_bytes"], tot_p + anat["parameter_count"]
        tot_ci, tot_q = tot_ci + anat["conv_integer_count"], tot_q + anat["quant_op_counts"]["total_quant_ops"]
        results[mid] = {
            "status": "ok", "family": sp["family"], "filename": fn, "quant_strategy": sp["quant_strategy"], "anatomy": anat,
            "weight_profile_summary": prof["summary"],
            "weight_profile_meta": {"layer_count": prof["layer_count"], "matrix_layer_count": prof["matrix_layer_count"], "int8_theoretical_ceiling_db": prof["int8_theoretical_ceiling_db"]},
            "fp32_vs_quantized_contrast": _summarize_fp32_vs_quantized_layers(prof), "top_outlier_layers": prof["summary"]["top_outlier_layers"],
        }
    present = len(SHIPPED_V1_MODELS) - len(missing)
    return {
        "models_dir": str(models_dir), "expected_count": len(SHIPPED_V1_MODELS), "audited_count": present, "missing_files": missing,
        "gates": {"all_7_present": not missing, "all_under_30mb": present > 0 and all(r.get("anatomy", {}).get("under_30mb", False) for r in results.values() if r.get("status") == "ok"), "zero_conv_integer": tot_ci == 0 and present > 0, "max_file_bytes": max_b, "max_file_mb": round(max_b / 1e6, 2), "total_suite_mb": round(tot_b / 1e6, 2), "total_parameters": tot_p, "total_conv_integer": tot_ci, "total_quant_ops": tot_q},
        "models": results,
    }


def benchmark_thread_scaling(models_dir: Path, threads: list[int], repeats: int) -> dict[str, Any]:
    pkgs = _detect_pkgs()
    if (miss := [p for p in ("numpy", "onnxruntime") if not pkgs[p]]):
        return {"status": "skipped_missing_runtime", "missing_packages": miss, "threads_requested": threads, "modalities": {}}
    import numpy as np
    from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX

    mods: dict[str, Any] = {}
    for vid, fn in (("voice_v2_lite", "shobdo-voice-v2-lite-int8.onnx"), ("voice_v2_pro", "shobdo-voice-v2-pro-int8.onnx")):
        if not (vp := models_dir / fn).is_file():
            mods[vid] = {"status": "missing_model", "file": fn}
            continue
        lmap, det = {}, {}
        for t in threads:
            eng = VoiceONNX(vp, threads=t)
            eng.speak(VOICE_PROBES[0], voice="in_female")
            lats, as_, ws = [], 0.0, 0.0
            for _ in range(repeats):
                for txt in VOICE_PROBES[:2]:
                    t0 = time.perf_counter(); pcm, sr = eng.speak(txt, voice="in_female"); dt = time.perf_counter() - t0
                    lats.append(dt * 1000.0); ws += dt; as_ += len(pcm) / float(sr)
            lmap[t] = statistics.mean(lats)
            det[str(t)] = {"mean_latency_ms": round(lmap[t], 2), "p50_latency_ms": round(percentile(lats, 50.0), 2), "p95_latency_ms": round(percentile(lats, 95.0), 2), "realtime_factor_x": round(as_ / max(ws, 1e-9), 2), "rtf": round(ws / max(as_, 1e-9), 4)}
        mods[vid] = {"status": "ok", "file": fn, "scaling": compute_thread_scaling_efficiency(lmap), "measurements": det}

    if (models_dir / "shobdo-sense-meta.json").is_file() and (models_dir / "shobdo-sense-encoder-int8.onnx").is_file():
        lmap, det = {}, {}
        for t in threads:
            eng = SenseONNX(models_dir, threads=t)
            eng.run(SENSE_PROBES[0][1], mode=SENSE_PROBES[0][0], max_new_tokens=48)
            lats = []
            for _ in range(repeats):
                for mode, text in SENSE_PROBES[:4]:
                    t0 = time.perf_counter(); eng.run(text, mode=mode, max_new_tokens=48); lats.append((time.perf_counter() - t0) * 1000.0)
            lmap[t] = statistics.mean(lats)
            det[str(t)] = {"mean_latency_ms": round(lmap[t], 2), "p50_latency_ms": round(percentile(lats, 50.0), 2), "p95_latency_ms": round(percentile(lats, 95.0), 2)}
        mods["sense_v2"] = {"status": "ok", "scaling": compute_thread_scaling_efficiency(lmap), "measurements": det}
    else:
        mods["sense_v2"] = {"status": "missing_model"}

    if (ep := models_dir / "shobdo-ear-fc22-int8.onnx").is_file():
        lmap, det, cm = {}, {}, np.random.default_rng(20261207).standard_normal((1, 32, 80)).astype(np.float32) * 0.5
        for t in threads:
            eng = EarONNX(ep, threads=t)
            c, oi = eng.reset_caches(), {nm: idx for idx, nm in enumerate(getattr(eng, "_output_names", ()))}
            eng.session.run(None, {"mel": cm, **c})
            lats = []
            for _ in range(max(repeats * 4, 8)):
                t0 = time.perf_counter(); outs = eng.session.run(None, {"mel": cm, **c}); lats.append((time.perf_counter() - t0) * 1000.0)
                c = {k: outs[oi.get(f"next_{k}", i + 1)] for i, k in enumerate(eng._cache_names)}
            lmap[t] = statistics.mean(lats)
            det[str(t)] = {"mean_chunk_320ms_ms": round(lmap[t], 3), "p50_chunk_ms": round(percentile(lats, 50.0), 3), "p95_chunk_ms": round(percentile(lats, 95.0), 3), "streaming_rtf": round(lmap[t] / 320.0, 5)}
        mods["ear_v12_fc22"] = {"status": "ok", "file": ep.name, "scaling": compute_thread_scaling_efficiency(lmap), "measurements": det}
    else:
        mods["ear_v12_fc22"] = {"status": "missing_model"}

    if (models_dir / "shobdo-read-det-int8.onnx").is_file() and (models_dir / "shobdo-read-rec-int8.onnx").is_file():
        lmap, det = {}, {}
        det_in, rec_in = np.zeros((1, 3, 512, 512), dtype=np.float32), np.zeros((1, 3, 48, 320), dtype=np.float32)
        det_in[:, :, 120:160, 40:460], rec_in[:, :, 12:36, 16:304] = 0.85, 0.75
        for t in threads:
            eng = ReadONNX(models_dir, threads=t)
            eng.det.run(None, {"image": det_in}); eng.rec.run(None, {"line_img": rec_in})
            dl, rl, tl = [], [], []
            for _ in range(repeats):
                t0 = time.perf_counter(); eng.det.run(None, {"image": det_in}); ddt = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                for _ in range(10): eng.rec.run(None, {"line_img": rec_in})
                drt = (time.perf_counter() - t1) * 1000.0
                dl.append(ddt); rl.append(drt); tl.append(ddt + drt)
            lmap[t] = statistics.mean(tl)
            det[str(t)] = {"mean_det_512_ms": round(statistics.mean(dl), 2), "mean_rec_10lines_ms": round(statistics.mean(rl), 2), "mean_page_10lines_ms": round(lmap[t], 2), "p95_page_ms": round(percentile(tl, 95.0), 2)}
        mods["read_v2"] = {"status": "ok", "scaling": compute_thread_scaling_efficiency(lmap), "measurements": det}
    else:
        mods["read_v2"] = {"status": "missing_model"}
    return {"status": "ok", "threads_requested": threads, "repeats": repeats, "modalities": mods}


def _probe_ear_ctc_entropy(models_dir: Path) -> dict[str, Any]:
    import numpy as np
    from shobdo import EarONNX, VoiceONNX
    from shobdo_ear.frontend import LOG_FLOOR, SR, extract_log_mel, resample_fir

    if not (ep := models_dir / "shobdo-ear-fc22-int8.onnx").is_file():
        return {"status": "missing_model"}
    ear = EarONNX(ep, threads=1)
    probes: list[tuple[str, str, list[float], int]] = []
    if (vp := models_dir / "shobdo-voice-v2-lite-int8.onnx").is_file():
        voice = VoiceONNX(vp, threads=1)
        for idx, txt in enumerate(VOICE_PROBES[:3]):
            pcm, sr = voice.speak(txt, voice="in_female")
            probes.append((f"clean_voice_probe_{idx}", "clean_speech", pcm.tolist(), int(sr)))
    chirp = [0.25 * math.sin(2.0 * math.pi * (180.0 + 90.0 * math.sin(2.0 * math.pi * 2.5 * (t := i / float(SR)))) * t) + 0.12 * math.sin(2.0 * math.pi * 720.0 * t) * (0.5 + 0.5 * math.sin(2.0 * math.pi * 4.0 * t)) for i in range(SR * 2)]
    rng = random.Random(20261207)
    probes.extend([("synthetic_formant_chirp", "synthetic_harmonic", chirp, SR), ("synthetic_low_noise", "noise_control", [rng.gauss(0.0, 0.02) for _ in range(SR)], SR)])

    lf, m_mean, m_inv, cf, bid = math.log(LOG_FLOOR), ear.meta.get("mel_mean"), ear.meta.get("mel_inv_std"), int(ear.meta.get("chunk_mel_frames", 32)), int(ear.blank_id)
    preps, all_e, sbr, nbr = [], [], [], []
    for nm, kind, samps, sr in probes:
        p16 = resample_fir(samps, sr, SR) if sr != SR else samps
        frames, _ = extract_log_mel(p16)
        if not frames: continue
        mel = np.asarray(frames, dtype=np.float32)
        if m_mean and m_inv:
            mv, iv = np.asarray(m_mean, dtype=np.float32), np.asarray(m_inv, dtype=np.float32)
            mel, pvec = (mel - mv[None, :]) * iv[None, :], ((lf - mv) * iv).astype(np.float32)
        else:
            pvec = np.full((mel.shape[1],), lf, dtype=np.float32)
        c, oi, lp_rows, rlen = ear.reset_caches(), {nm: i for i, nm in enumerate(getattr(ear, "_output_names", ()))}, [], len(mel)
        lpi = oi.get("log_probs", 0)
        for st in range(0, rlen, cf):
            ck = mel[st : st + cf]
            if len(ck) < cf: ck = np.concatenate((ck, np.broadcast_to(pvec[None, :], (cf - len(ck), mel.shape[1]))), axis=0)
            outs = ear.session.run(None, {"mel": ck[None, :, :], **c})
            lp_rows.extend(outs[lpi][0].tolist())
            c = {k: outs[oi.get(f"next_{k}", i + 1)] for i, k in enumerate(ear._cache_names)}
        lp_v = lp_rows[: max(rlen // 8, 1)]
        ssum = ear_ctc_spike_summary(lp_v, blank_id=bid)
        fents, bents, sents, sps, sms = [], [], [], [], []
        for row in lp_v:
            sm = log_probs_entropy_and_margin(row)
            fents.append(sm["entropy_bits"])
            if sm["top1_id"] == bid: bents.append(sm["entropy_bits"])
            else: sents.append(sm["entropy_bits"]); sps.append(sm["top1_prob"]); sms.append(sm["prob_margin"])
        spos = [s["frame"] for s in ssum["spike_frames"]]
        gaps, dur = [spos[i + 1] - spos[i] for i in range(len(spos) - 1)], len(p16) / float(SR)
        all_e.extend(fents)
        if kind == "clean_speech": sbr.append(ssum["blank_ratio"])
        elif kind == "noise_control": nbr.append(ssum["blank_ratio"])
        preps.append({
            "probe": nm, "kind": kind, "audio_s": round(dur, 3), "frames": ssum["frames"], "spike_count": len(spos),
            "blank_ratio": ssum["blank_ratio"], "spikes_per_sec": round(len(spos) / max(dur, 1e-6), 2),
            "mean_entropy_bits": round(statistics.mean(fents), 4) if fents else 0.0,
            "p50_entropy_bits": round(percentile(fents, 50.0), 4), "p95_entropy_bits": round(percentile(fents, 95.0), 4),
            "blank_frame_mean_entropy_bits": round(statistics.mean(bents), 4) if bents else 0.0,
            "spike_frame_mean_entropy_bits": round(statistics.mean(sents), 4) if sents else 0.0,
            "mean_spike_top1_prob": round(statistics.mean(sps), 4) if sps else 0.0,
            "mean_spike_prob_margin": round(statistics.mean(sms), 4) if sms else 0.0,
            "mean_inter_spike_frames": round(statistics.mean(gaps), 2) if gaps else 0.0,
        })
    return {"status": "ok", "probe_count": len(preps), "overall_mean_entropy_bits": round(statistics.mean(all_e), 4) if all_e else 0.0, "clean_speech_mean_blank_ratio": round(statistics.mean(sbr), 4) if sbr else None, "noise_control_blank_ratio": round(statistics.mean(nbr), 4) if nbr else None, "probes": preps}


def _build_read_line_tensors(np: Any) -> list[tuple[str, Any]]:
    lines = []
    gb, gm = REPO_ROOT / "tests" / "fixtures" / "read_canvas_golden.bin", REPO_ROOT / "tests" / "fixtures" / "read_canvas_golden.json"
    if gb.is_file() and gm.is_file():
        meta = json.loads(gm.read_text(encoding="utf-8"))
        h, w, arr = int(meta.get("height", 48)), int(meta.get("width", 0)), np.frombuffer(gb.read_bytes(), dtype=np.float32)
        if w > 0 and arr.size == 3 * h * w: lines.append(("golden_read_canvas", arr.reshape(1, 3, h, w)))
    try:
        from PIL import Image, ImageDraw, ImageFont
        from shobdo_read.postprocess import resize_and_normalize_line_rgb
        fp = find_bengali_font_path()
        font = ImageFont.truetype(fp, 30) if fp else ImageFont.load_default()
        for idx, text in enumerate(READ_TEXT_PROBES[:6]):
            img = Image.new("RGB", (440, 56), color=(255, 255, 255))
            ImageDraw.Draw(img).text((12, 10), text, fill=(15, 15, 15), font=font)
            chw, oh, ow = resize_and_normalize_line_rgb([v for pix in img.getdata() for v in pix], img.width, img.height, target_h=48, max_w=640)
            lines.append((f"rendered_line_{idx}", np.asarray(chw, dtype=np.float32).reshape(1, 3, oh, ow)))
    except Exception:
        pass
    if len(lines) < 4:
        for idx in range(4):
            w = 256 + idx * 64
            cv = np.ones((1, 3, 48, w), dtype=np.float32)
            cv[:, :, 12:15, 16 : w - 16] = -0.9
            for x in range(20, w - 20, 14 + idx * 2):
                cv[:, :, 14:36, x : x + 3], cv[:, :, 22:25, x : min(x + 9, w - 16)] = -0.85, -0.75
            lines.append((f"synthetic_matra_line_{idx}", cv))
    return lines


def _probe_read_svtr_confidence(models_dir: Path) -> dict[str, Any]:
    import numpy as np
    from shobdo import ReadONNX
    from shobdo_read.vocab import ctc_decode_with_conf

    if not ((models_dir / "shobdo-read-det-int8.onnx").is_file() and (models_dir / "shobdo-read-rec-int8.onnx").is_file()):
        return {"status": "missing_model"}
    eng = ReadONNX(models_dir, threads=1)
    confs, all_e, nb_e, nb_t1, brs, lreps = [], [], [], [], [], []
    for name, rec_in in _build_read_line_tensors(np):
        lp = eng.rec.run(None, {"line_img": rec_in})[0][0]
        ids = np.argmax(lp, axis=-1).tolist()
        txt, conf = ctc_decode_with_conf(list(zip(ids, np.exp(np.max(lp, axis=-1)).tolist())))
        confs.append(float(conf))
        fents, nb = [], 0
        for row in lp.tolist():
            sm = log_probs_entropy_and_margin(row)
            fents.append(sm["entropy_bits"]); all_e.append(sm["entropy_bits"])
            if sm["top1_id"] != 0:
                nb += 1; nb_e.append(sm["entropy_bits"]); nb_t1.append(sm["top1_prob"])
        br = round(1.0 - nb / max(len(ids), 1), 4)
        brs.append(br)
        lreps.append({"probe": name, "width_px": int(rec_in.shape[-1]), "timesteps": len(ids), "nonblank_steps": nb, "blank_ratio": br, "decoded_conf": round(float(conf), 4), "bypasses_sense_gate_092": bool(conf >= 0.92), "mean_frame_entropy_bits": round(statistics.mean(fents), 4) if fents else 0.0, "decoded_preview": txt[:48]})
    det_in = np.ones((1, 3, 512, 512), dtype=np.float32)
    for ry in (90, 170, 250, 330): det_in[:, :, ry : ry + 24, 48:464] = -0.85
    pf = eng.det.run(None, {"image": det_in})[0][0, 0].reshape(-1).astype(np.float64)
    return {
        "status": "ok", "line_count": len(lreps),
        "confidence_distribution": {"mean": round(statistics.mean(confs), 4) if confs else 0.0, "std": round(statistics.pstdev(confs), 4) if len(confs) > 1 else 0.0, "p10": round(percentile(confs, 10.0), 4), "p50": round(percentile(confs, 50.0), 4), "p90": round(percentile(confs, 90.0), 4), "frac_ge_092_gate": round(sum(1 for c in confs if c >= 0.92) / max(len(confs), 1), 4)},
        "ctc_entropy_summary": {"mean_frame_entropy_bits": round(statistics.mean(all_e), 4) if all_e else 0.0, "nonblank_mean_entropy_bits": round(statistics.mean(nb_e), 4) if nb_e else 0.0, "nonblank_mean_top1_prob": round(statistics.mean(nb_t1), 4) if nb_t1 else 0.0, "mean_blank_ratio": round(statistics.mean(brs), 4) if brs else 0.0},
        "dbnet_probe": {"prob_mean": round(float(np.mean(pf)), 4), "prob_p95": round(float(np.percentile(pf, 95.0)), 4), "prob_max": round(float(np.max(pf)), 4), "foreground_frac_ge_035": round(float(np.mean(pf >= 0.35)), 4)},
        "lines": lreps,
    }


def _probe_sense_entropy_and_cka(models_dir: Path, max_steps: int = 40) -> dict[str, Any]:
    import numpy as np
    from shobdo import SenseONNX
    from shobdo_sense.frontend import MODE_MIX, encode_source, mix_latin_bias_ids

    if not all((models_dir / f).is_file() for f in ("shobdo-sense-meta.json", "shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx")):
        return {"status": "missing_model"}
    eng = SenseONNX(models_dir, threads=1)
    cfg = eng.meta["config"]
    nl, pid, eid, bid = int(cfg["dec_layers"]), int(cfg.get("pad_id", 0)), int(cfg["eos_id"]), int(cfg["bos_id"])
    schema = int(getattr(eng, "frontend_schema", 2))
    lk, lv, per_m, all_e, all_t1, all_mg = [[] for _ in range(nl)], [[] for _ in range(nl)], {}, [], [], []
    for mode, text in SENSE_PROBES:
        ids, feats = encode_source(text, mode, cfg["max_src_len"], schema=schema)
        sm = np.ones((1, len(ids)), dtype=np.float32)
        cross = eng.enc.run(None, {"src_ids": np.array([ids], dtype=np.int64), "src_feats": np.array([feats], dtype=np.float32), "src_mask": sm})
        for li in range(nl):
            lk[li].append(np.transpose(cross[2 * li][0], (1, 0, 2)).reshape(len(ids), -1))
            lv[li].append(np.transpose(cross[2 * li + 1][0], (1, 0, 2)).reshape(len(ids), -1))
        bias = mix_latin_bias_ids(text, eng.tok["pieces"]) if mode == MODE_MIX else []
        base = {"src_mask": sm, **{f"cross_{'kv'[o]}_{i}": cross[2 * i + o] for i in range(nl) for o in (0, 1)}}
        past = [np.zeros((1, int(cfg["dec_n_heads"]), 0, int(cfg["dec_d_kv"])), dtype=np.float32) for _ in range(2 * nl)]
        cur, gen, me, mt1, mmg = bid, [], [], [], []
        tb, sb = np.empty((1, 1), dtype=np.int64), np.empty((1,), dtype=np.int64)
        for step in range(min(max_steps, int(cfg["max_tgt_len"]) - 1)):
            tb[0, 0], sb[0] = cur, step
            outs = eng.dec.run(None, {**base, "token_id": tb, "step_pos": sb, **{f"past_{'kv'[o]}_{i}": past[2 * i + o] for i in range(nl) for o in (0, 1)}})
            lg = outs[0][0].astype(np.float64, copy=True)
            if pid >= 0: lg[pid] = -1e9
            if step == 0: lg[eid] = -1e9
            if bias: lg[bias] += 1.5
            ex = np.exp(lg - float(np.max(lg))); pr = ex / float(np.sum(ex))
            nz = pr[pr > 1e-15]
            ent = float(-np.sum(nz * np.log2(nz)))
            t2 = sorted((float(pr[i]) for i in np.argpartition(pr, -2)[-2:]), reverse=True)
            t1, t2v, nxt = t2[0], (t2[1] if len(t2) > 1 else 0.0), int(np.argmax(lg))
            me.append(ent); mt1.append(t1); mmg.append(t1 - t2v); all_e.append(ent); all_t1.append(t1); all_mg.append(t1 - t2v)
            if nxt == eid: break
            gen.append(nxt); cur, past = nxt, outs[1:]
        mh = statistics.mean(me) if me else 0.0
        per_m[mode] = {"generated_tokens": len(gen), "decoder_steps": len(me), "mean_entropy_bits": round(mh, 4), "perplexity": round(2.0 ** min(mh, 20.0), 4), "mean_top1_prob": round(statistics.mean(mt1), 4) if mt1 else 0.0, "mean_prob_margin": round(statistics.mean(mmg), 4) if mmg else 0.0, "output_preview": eng._decode_sp(gen, eng.tok["pieces"])[:64]}
    oh = statistics.mean(all_e) if all_e else 0.0
    return {
        "status": "ok", "modes_probed": len(per_m), "total_decoder_steps": len(all_e), "overall_mean_entropy_bits": round(oh, 4),
        "overall_perplexity": round(2.0 ** min(oh, 20.0), 4), "overall_mean_top1_prob": round(statistics.mean(all_t1), 4) if all_t1 else 0.0,
        "overall_mean_prob_margin": round(statistics.mean(all_mg), 4) if all_mg else 0.0, "per_mode": per_m,
        "cross_attention_key_cka": compute_cross_layer_cka_matrix([np.concatenate(c, axis=0) for c in lk], layer_names=[f"dec_layer_{i}_cross_k" for i in range(nl)]),
        "cross_attention_value_cka": compute_cross_layer_cka_matrix([np.concatenate(c, axis=0) for c in lv], layer_names=[f"dec_layer_{i}_cross_v" for i in range(nl)]),
    }


def probe_modality_mechanisms(models_dir: Path) -> dict[str, Any]:
    pkgs = _detect_pkgs()
    if (miss := [p for p in ("numpy", "onnxruntime") if not pkgs[p]]):
        return {"status": "skipped_missing_runtime", "missing_packages": miss, "ear_ctc": {"status": "skipped_missing_runtime"}, "read_svtr": {"status": "skipped_missing_runtime"}, "sense_decoder": {"status": "skipped_missing_runtime"}}
    return {"status": "ok", "ear_ctc": _probe_ear_ctc_entropy(models_dir), "read_svtr": _probe_read_svtr_confidence(models_dir), "sense_decoder": _probe_sense_entropy_and_cka(models_dir)}


def run_pareto_analysis() -> dict[str, Any]:
    bm = {fam: summarize_pareto_dominance(ents) for fam, ents in PARETO_BENCHMARK_CATALOG.items()}
    sf, st = sum(v["shobdo_summary"]["shobdo_on_frontier"] for v in bm.values()), sum(v["shobdo_summary"]["shobdo_total"] for v in bm.values())
    bd, bt = sum(len(v["shobdo_summary"]["baselines_dominated_by_shobdo"]) for v in bm.values()), sum(v["shobdo_summary"]["baseline_total"] for v in bm.values())
    return {"by_modality": bm, "cross_family_totals": {"shobdo_total": st, "shobdo_on_frontier": sf, "shobdo_frontier_rate_pct": round(100.0 * sf / max(st, 1), 2), "baselines_total": bt, "baselines_dominated_by_shobdo": bd, "baselines_dominated_by_shobdo_pct": round(100.0 * bd / max(bt, 1), 2)}}


def build_dry_run_payload(models_dir: Path, threads: list[int]) -> dict[str, Any]:
    rng = random.Random(20261207)
    dsp = [[rng.gauss(0.0, 0.05) for _ in range(24)] for _ in range(24)]
    for k in range(3): dsp[k][k] = 18.0 * (1 if k % 2 == 0 else -1)
    sw = weight_outlier_and_kurtosis_profile({"voice.vocoder.harmonic_proj": dsp, "read.svtr_lcnet.block0.conv": [[rng.uniform(-0.25, 0.25) for _ in range(24)] for _ in range(24)], "sense.tied_embedding.int8": [[rng.gauss(0.0, 0.12) for _ in range(24)] for _ in range(24)]})
    base = [[rng.gauss(0.0, 1.0) for _ in range(12)] for _ in range(20)]
    l1 = [[v + rng.gauss(0.0, 0.05) for v in row] for row in base]
    l2 = [[v + rng.gauss(0.0, 0.08) for v in row] for row in l1]
    l3 = [[0.6 * v + 0.8 * rng.gauss(0.0, 1.0) for v in row] for row in l2]
    l4 = [[v + rng.gauss(0.0, 0.06) for v in row] for row in l3]
    s_cka = compute_cross_layer_cka_matrix([l1, l2, l3, l4], layer_names=["loop_1", "loop_2", "loop_3", "loop_4"])
    s_sc = {
        "voice_v2_lite": compute_thread_scaling_efficiency({1: 128.0, 2: 76.0, 4: 58.0}),
        "sense_v2": compute_thread_scaling_efficiency({1: 152.0, 2: 86.0, 4: 51.0}),
        "ear_v12_fc22": compute_thread_scaling_efficiency({1: 8.4, 2: 8.9, 4: 10.6}),
        "read_v2": compute_thread_scaling_efficiency({1: 164.0, 2: 92.0, 4: 61.0}),
    }
    dp = {sp["id"]: ({"filename": sp["filename"], "present": True, "size_bytes": (sz := p.stat().st_size), "size_mb": round(sz / 1e6, 2), "under_30mb": sz < MAX_EDGE_FILE_BYTES} if (p := models_dir / sp["filename"]).is_file() else {"filename": sp["filename"], "present": False}) for sp in SHIPPED_V1_MODELS}
    return {
        "experiment_id": EXPERIMENT_ID, "mode": "dry_run",
        "environment": {"platform": f"{platform.system()} {platform.release()} ({platform.machine()})", "cpu_count": os.cpu_count() or 1, "python": platform.python_version(), "runtime_packages": _detect_pkgs()},
        "models_dir": str(models_dir), "shipped_disk_check": dp, "synthetic_weight_profile": sw, "synthetic_cross_layer_cka": s_cka,
        "thread_scaling": {"status": "dry_run_synthetic", "threads_requested": threads, "modalities": s_sc},
        "modality_probes": {"status": "skipped_dry_run", "ear_ctc": {"status": "skipped_dry_run"}, "read_svtr": {"status": "skipped_dry_run"}, "sense_decoder": {"status": "skipped_dry_run"}},
        "pareto_dominance": run_pareto_analysis(),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-INTERP-001: Cross-family mechanistic interpretability & edge quantization audit.")
    p.add_argument("--models-dir", type=Path, default=REPO_ROOT / "web" / "models")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-tensors", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    t0, args = time.perf_counter(), build_parser().parse_args(argv)
    if args.repeats < 1 or any(t < 1 for t in args.threads):
        print(f"[{EXPERIMENT_ID}] Invalid repeats={args.repeats} or threads={args.threads}", file=sys.stderr)
        return 2
    if args.dry_run:
        payload = build_dry_run_payload(args.models_dir, args.threads)
    else:
        ensure_pkgs(["onnxruntime"], tag=EXPERIMENT_ID)
        payload = {
            "experiment_id": EXPERIMENT_ID, "mode": "full",
            "environment": {"platform": f"{platform.system()} {platform.release()} ({platform.machine()})", "cpu_count": os.cpu_count() or 1, "python": platform.python_version(), "runtime_packages": _detect_pkgs()},
            "onnx_graph_and_weight_audit": audit_all_shipped_models(args.models_dir, max_tensors_per_model=args.max_tensors),
            "thread_scaling": benchmark_thread_scaling(args.models_dir, args.threads, args.repeats),
            "modality_probes": probe_modality_mechanisms(args.models_dir),
            "pareto_dominance": run_pareto_analysis(),
        }
    payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
    assert_finite_json(payload)
    out_p = args.out or (None if args.dry_run else DEFAULT_COLAB_OUT)
    if out_p is not None:
        write_strict_json(out_p, payload, sanitize=False)
    pt = payload["pareto_dominance"]["cross_family_totals"]
    print(f"[{EXPERIMENT_ID}] Pareto: Shobdo {pt['shobdo_on_frontier']}/{pt['shobdo_total']} ({pt['shobdo_frontier_rate_pct']}%) | elapsed={payload['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
