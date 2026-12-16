"""EXP-VAD-001 (Karpathy AutoResearch): Shobdo Pulse v1.0 (<500 KB INT8) Bangla Streaming VAD + Endpointer + 5-Region Accent/SNR Estimator."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import copy
import gc
import json
import math
from pathlib import Path
import random
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._train_core import (
    cosine_lr_with_warmup as _compute_cosine_lr,
    ensure_pkgs,
    git_short_commit as _git_short_commit,
    sanitize_json_value,
    write_strict_json,
)
from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_registered_source, assert_zero_leakage, filter_leaked_train_rows
from scripts.autoresearch_ledger import DEFAULT_TSV, ExperimentRow, append_experiment
from shobdo_pulse.export import MAX_PULSE_ONNX_BYTES, MAX_PULSE_PARITY_ERR, PULSE_ONNX_OPSET, build_pulse_meta_dict, export_pulse_streaming_onnx, validate_pulse_export_ops
from shobdo_pulse.model import ACCENT_LABELS, PulseConfig, build_pulse_model, count_parameters, estimate_pulse_int8_bytes, estimate_pulse_param_count
from shobdo_pulse.runtime import PulseONNX

EXPERIMENT_ID, PULSE_REVISION, TRACK = "EXP-VAD-001", "v1.0", "pulse"
CLEAN_ROOM_CORPORA: tuple[str, ...] = ("SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali", "google/fleurs")
EVAL_SNRS_DB, NOISE_TYPES = (-5, 0, 5, 10, 20), ("white", "pink", "babble", "room_reverb")
DEFAULT_MAX_CPU_MS_PER_FRAME, DEFAULT_MIN_AUROC_10DB, DEFAULT_MIN_OVERALL_AUROC = 2.0, 0.90, 0.85
_YT_MARKERS = ("youtube", "yt_", "/yt/", "yt-", "youtu.be")
_PULSE_FIELDS = ("steps", "batch_size", "lr", "min_lr", "warmup_steps", "ema_decay", "subak_shards", "subak_cap", "indictts_cap", "fleurs_train_cap", "eval_per_snr", "max_minutes")

PULSE_PRESETS: dict[str, dict[str, Any]] = {
    "exp_vad_001_t4": {"exp_id": "EXP-VAD-001", "preset": "exp_vad_001_t4", "revision": PULSE_REVISION, "steps": 12000, "batch_size": 32, "lr": 2.0e-3, "min_lr": 5.0e-5, "warmup_steps": 400, "ema_decay": 0.999, "subak_shards": 12, "subak_cap": 4000, "indictts_cap": 2000, "fleurs_train_cap": 3000, "eval_per_snr": 120, "max_minutes": 45.0, "description": "Pulse v1.0 Colab T4/L4 preset (EXP-VAD-001): clean-room SUBAK.KO + IndicTTS + FLEURS train-only mixed across -5..20 dB white/pink/babble/reverb, 12k steps bsz=32 lr=2e-3 EMA=0.999, <500 KB Selective-INT8 ONNX (0 ConvInteger) inside 45m"},
    "exp_vad_001_a100": {"exp_id": "EXP-VAD-001", "preset": "exp_vad_001_a100", "revision": PULSE_REVISION, "steps": 24000, "batch_size": 64, "lr": 2.5e-3, "min_lr": 5.0e-5, "warmup_steps": 600, "ema_decay": 0.9992, "subak_shards": 24, "subak_cap": 24000, "indictts_cap": 10000, "fleurs_train_cap": 4000, "eval_per_snr": 200, "max_minutes": 60.0, "description": "Pulse v1.0 Colab A100/H100 preset (EXP-VAD-001): 24 SUBAK shards + IndicTTS + FLEURS train-only across -5..20 dB multi-noise, 24k steps bsz=64 lr=2.5e-3 EMA=0.9992, <500 KB Selective-INT8 ONNX (0 ConvInteger) inside 60m"},
    "exp_pulse_002_frontier": {
        "exp_id": "EXP-VAD-002", "preset": "exp_pulse_002_frontier", "revision": "v2.0",
        "steps": 20000, "batch_size": 64, "lr": 2.2e-3, "min_lr": 4.0e-5, "warmup_steps": 500,
        "ema_decay": 0.9992, "subak_shards": 16, "subak_cap": 12000, "indictts_cap": 6000,
        "fleurs_train_cap": 3500, "eval_per_snr": 150, "max_minutes": 40.0,
        "description": "Pulse v2.0 Frontier (EXP-VAD-002): hard multi-noise mixing down to -8 dB + focal-BCE + soft Dice boundary loss, 20k steps EMA=0.9992, <500 KB Selective-INT8 ONNX (0 ConvInteger)",
    },
}


def _write_bundle(bundle_path: Path, files: Sequence[Path]) -> None:
    with tarfile.open(bundle_path, "w:gz") as tf:
        for f in files:
            tf.add(f, arcname=f.name)


def verify_pulse_provenance(corpora: Sequence[str] = CLEAN_ROOM_CORPORA) -> dict[str, Any]:
    entries = [{"id": (r := assert_registered_source(c))["id"], "spdx": r["spdx"], "canonical_url": r.get("canonical_url", ""), "distillation_ok": bool(r.get("distillation_ok", False))} for c in corpora]
    return {"verified": True, "corpora": list(corpora), "entries": entries, "fleurs_train_only_policy": True, "subak_youtube_excluded": True}


def is_clean_subak_row(row: dict[str, Any]) -> bool:
    return not any(m in " ".join(str(row.get(k, "") or "") for k in ("source", "split", "domain", "path", "file", "audio_path", "speaker", "speaker_id", "id")).lower() for m in _YT_MARKERS)


def infer_accent_class(source_id: str, row: dict[str, Any] | None = None) -> int:
    sid, mb = str(source_id or "").lower(), (" ".join(str(row.get(k, "") or "") for k in ("division", "district", "region", "accent", "dialect", "speaker", "speaker_id")).lower() if row else "")
    for cid, toks in ((2, ("sylhet", "sylheti")), (3, ("chittagong", "chattogram", "chatgaiya", "ctg")), (4, ("noakhali", "barishal", "barisal", "bhola", "patuakhali"))):
        if any(t in mb for t in toks):
            return cid
    return 1 if ("indictts" in sid or "fleurs" in sid) else 0


def generate_synthetic_speech_pcm(*, sample_rate: int = 16000, leading_sil_ms: int = 240, speech_ms: int = 640, trailing_sil_ms: int = 360, f0_hz: float = 165.0, seed: int = 42) -> tuple[list[float], list[int]]:
    rng, fs = random.Random(int(seed)), (sample_rate * 20) // 1000
    n_l, n_s, n_t = max(1, leading_sil_ms // 20), max(1, speech_ms // 20), max(1, trailing_sil_ms // 20)
    pcm, labels = [0.0] * ((n_l + n_s + n_t) * fs), [0] * n_l + [1] * n_s + [0] * n_t
    f1, f2, f3, sy = 520.0 + rng.uniform(-60.0, 90.0), 1320.0 + rng.uniform(-160.0, 220.0), 2600.0 + rng.uniform(-220.0, 220.0), rng.uniform(3.2, 5.2)
    s0, s1 = n_l * fs, (n_l + n_s) * fs
    sl = max(1, s1 - s0)
    for i in range(s0, s1):
        t, pos = i / float(sample_rate), (i - s0) / float(sl)
        env, p = min(1.0, pos * 15.0, (1.0 - pos) * 15.0) * (0.65 + 0.35 * abs(math.sin(math.pi * sy * t))), f0_hz * (1.0 + 0.06 * math.sin(2.0 * math.pi * 1.8 * t))
        pcm[i] = 0.38 * env * (0.48 * math.sin(2.0 * math.pi * p * t) + 0.34 * math.sin(2.0 * math.pi * f1 * t) + 0.22 * math.sin(2.0 * math.pi * f2 * t) + 0.12 * math.sin(2.0 * math.pi * f3 * t))
    return pcm, labels


def _gen_pink_noise(n: int, rng: random.Random) -> list[float]:
    b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
    out = [0.0] * n
    for i in range(n):
        w = rng.gauss(0.0, 1.0)
        b0, b1, b2 = 0.99886 * b0 + w * 0.0555179, 0.99332 * b1 + w * 0.0750759, 0.96900 * b2 + w * 0.1538520
        b3, b4, b5 = 0.86650 * b3 + w * 0.3104856, 0.55000 * b4 + w * 0.5329522, -0.7616 * b5 - w * 0.0168980
        out[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.11; b6 = w * 0.115926
    return out


def _gen_babble_noise(n: int, sample_rate: int, rng: random.Random) -> list[float]:
    out = [0.0] * n
    for _ in range(5):
        f0, f1, f2, mh, ph = rng.uniform(115.0, 260.0), rng.uniform(420.0, 780.0), rng.uniform(1100.0, 2100.0), rng.uniform(2.5, 6.0), rng.uniform(0.0, 2.0 * math.pi)
        for i in range(n):
            t = i / float(sample_rate)
            out[i] += (0.5 + 0.5 * math.sin(2.0 * math.pi * mh * t + ph)) * (0.5 * math.sin(2.0 * math.pi * f0 * t + ph) + 0.3 * math.sin(2.0 * math.pi * f1 * t) + 0.2 * math.sin(2.0 * math.pi * f2 * t))
    return [v * 0.2 for v in out]


def _apply_room_reverb(pcm: Sequence[float], sr: int, rng: random.Random) -> list[float]:
    n, out, rt60 = len(pcm), [float(x) for x in pcm], rng.uniform(0.18, 0.45)
    for delay, gain in ((int(sr * 0.011), 0.36), (int(sr * 0.023), 0.24), (int(sr * 0.041), 0.16), (int(sr * 0.067), 0.10 * math.exp(-0.201 / rt60)), (int(sr * 0.103), 0.07 * math.exp(-0.309 / rt60))):
        for i in range(delay, n):
            out[i] += gain * float(pcm[i - delay])
    return out


def mix_audio_at_snr(clean_pcm: Sequence[float], snr_db: float, noise_type: str, *, sample_rate: int = 16000, seed: int = 0, active_mask: Sequence[int] | None = None) -> list[float]:
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"Unknown noise_type {noise_type!r}; expected one of {NOISE_TYPES}")
    rng, n = random.Random(int(seed)), len(clean_pcm)
    if n == 0:
        return []
    sig = _apply_room_reverb(clean_pcm, sample_rate, rng) if noise_type == "room_reverb" else [float(x) for x in clean_pcm]
    noise = [rng.gauss(0.0, 1.0) for _ in range(n)] if noise_type == "white" else (_gen_pink_noise(n, rng) if noise_type in ("pink", "room_reverb") else _gen_babble_noise(n, sample_rate, rng))
    fs = max(1, (sample_rate * 20) // 1000)
    if active_mask is not None and any(active_mask):
        sq = [sig[i] * sig[i] for idx, act in enumerate(active_mask) if act for i in range(idx * fs, min(n, idx * fs + fs))]
        sp = sum(sq) / float(max(len(sq), 1))
    else:
        sp = sum(v * v for v in sig) / float(n)
    np_ = sum(v * v for v in noise) / float(n)
    if sp <= 1e-12 or np_ <= 1e-12:
        return [max(-0.99, min(0.99, v)) for v in sig]
    sc = math.sqrt(max(sp / (10.0 ** (float(snr_db) / 10.0)), 1e-12) / np_)
    mixed = [s + sc * nv for s, nv in zip(sig, noise)]
    pk = max((abs(v) for v in mixed), default=0.0)
    return [v * (0.98 / pk) for v in mixed] if pk > 0.98 else mixed


def compute_binary_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    if len(labels) != len(scores) or not labels:
        return 0.0
    pairs = sorted(zip((float(s) for s in scores), (int(y) for y in labels)), key=lambda x: x[0])
    npos = sum(y == 1 for _, y in pairs); nneg = len(pairs) - npos
    if npos == 0 or nneg == 0:
        return 0.0
    rs, idx, n = 0.0, 0, len(pairs)
    while idx < n:
        end = idx + 1
        while end < n and pairs[end][0] == pairs[idx][0]:
            end += 1
        rs += sum(1 for k in range(idx, end) if pairs[k][1] == 1) * (0.5 * ((idx + 1) + end)); idx = end
    return max(0.0, min(1.0, (rs - (npos * (npos + 1)) / 2.0) / float(npos * nneg)))


def compute_vad_metrics(labels: Sequence[int], scores: Sequence[float], *, threshold: float = 0.5) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for y, s in zip(labels, scores):
        pr, yt = int(float(s) >= threshold), int(int(y) == 1)
        tp += int(yt and pr); fp += int((not yt) and pr); tn += int((not yt) and (not pr)); fn += int(yt and (not pr))
    prec, rec = tp / float(max(tp + fp, 1)), tp / float(max(tp + fn, 1))
    return {"auroc": round(compute_binary_auroc(labels, scores), 6), "f1": round((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0, 6), "precision": round(prec, 6), "recall": round(rec, 6), "far": round(fp / float(max(fp + tn, 1)), 6), "frr": round(fn / float(max(fn + tp, 1)), 6), "accuracy": round((tp + tn) / float(max(tp + fp + tn + fn, 1)), 6), "n_frames": len(labels)}


def evaluate_pulse_gates(payload: dict[str, Any]) -> dict[str, Any]:
    ox, se = payload.get("onnx_export") or {}, payload.get("heldout_snr_metrics") or {}
    sz, ci, nb, pe, cms = int(ox.get("size_bytes", 0)), int(ox.get("conv_integer_nodes", 999)), int(ox.get("matmul_nbits_nodes", 999)), float(payload.get("streaming_parity_max_err", 1.0)), float(payload.get("cpu_1t_ms_per_frame", 999.0))
    gates = {
        "clean_room_provenance": bool((payload.get("provenance") or {}).get("verified", False)), "zero_leakage": int(payload.get("leakage_violations", 1)) == 0,
        "onnx_size_under_500kb": 0 < sz < MAX_PULSE_ONNX_BYTES, "zero_conv_integer": ci == 0, "zero_matmul_nbits": nb == 0,
        "streaming_parity_le_1e4": math.isfinite(pe) and pe <= MAX_PULSE_PARITY_ERR, "all_5_snrs_evaluated": all(f"snr_{s}db" in se for s in EVAL_SNRS_DB),
        "cpu_1t_realtime": math.isfinite(cms) and cms <= DEFAULT_MAX_CPU_MS_PER_FRAME, "vad_auroc_10db_ok": float((se.get("snr_10db") or {}).get("auroc", 0.0)) >= DEFAULT_MIN_AUROC_10DB,
        "vad_overall_auroc_ok": float((payload.get("heldout_overall") or {}).get("auroc", 0.0)) >= DEFAULT_MIN_OVERALL_AUROC,
    }
    return gates | {"all_passed": all(gates.values())}


def run_dry_run(out_dir: Path, *, preset: str = "exp_vad_001_t4", exp_id: str = EXPERIMENT_ID, seed: int = 42) -> dict[str, Any]:
    """Execute deterministic <5s dry-run verifying provenance, anti-leakage, 5-SNR eval, gates & bundle."""
    t0, cfg, prov = time.perf_counter(), PulseConfig(), verify_pulse_provenance()
    synth_tr = [{"text": "আমি প্রতিদিন সকালে অফিসে যাই", "source": "SUST-CSE-Speech/SUBAK.KO"}, {"text": "আজকের আবহাওয়া অনেক সুন্দর", "source": "SPRINGLab/IndicTTS_Bengali"}, {"text": "বাংলাদেশের নদীগুলো খুব সুন্দর", "source": "google/fleurs"}, {"text": "হেল্ডআউট পরীক্ষার বাক্য যা বাদ যেতে হবে", "source": "google/fleurs"}]
    synth_ho = [{"text": "হেল্ডআউট পরীক্ষার বাক্য যা বাদ যেতে হবে", "source": "google/fleurs"}]
    clean_train, scrub = filter_leaked_train_rows(synth_tr, synth_ho, blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(clean_train, synth_ho, blocklist_path=DEFAULT_BLOCKLIST)
    ep, eb, sim_ops = estimate_pulse_param_count(cfg), estimate_pulse_int8_bytes(cfg), ["DynamicQuantizeLinear", "MatMulInteger", "Conv", "Conv", "Conv", "Add", "Sigmoid", "Tanh"]
    op_ok, neg = validate_pulse_export_ops(sim_ops, size_bytes=eb), {}
    for k, ops, sz in (("conv_integer_rejected", ["ConvInteger", "MatMulInteger"], eb), ("matmul_nbits_rejected", ["MatMulNBits", "MatMulInteger"], eb), ("oversize_500kb_rejected", sim_ops, MAX_PULSE_ONNX_BYTES)):
        try:
            validate_pulse_export_ops(ops, size_bytes=sz); neg[k] = False
        except ValueError:
            neg[k] = True

    pulse, sm, ay, asc, tf_, ti_s = PulseONNX(config=cfg, fallback_mode=True), {}, [], [], 0, 0.0
    for s_i, s_db in enumerate(EVAL_SNRS_DB):
        ys, ss = [], []
        for n_i, nt in enumerate(NOISE_TYPES):
            cs = seed * 1000 + s_i * 37 + n_i * 13
            cpcm, fl = generate_synthetic_speech_pcm(sample_rate=cfg.sample_rate, leading_sil_ms=260, speech_ms=640, trailing_sil_ms=360, f0_hz=150.0 + 18.0 * n_i, seed=cs)
            npcm = mix_audio_at_snr(cpcm, snr_db=float(s_db), noise_type=nt, sample_rate=cfg.sample_rate, seed=cs + 7, active_mask=fl)
            pulse.reset_state(); ti = time.perf_counter(); res = pulse.process_chunk(npcm); ti_s += max(0.0, time.perf_counter() - ti); tf_ += len(res)
            for k in range(min(len(fl), len(res))):
                ys.append(fl[k]); ss.append(res[k].speech_prob)
        sm[f"snr_{s_db}db"] = compute_vad_metrics(ys, ss, threshold=0.5); ay.extend(ys); asc.extend(ss)

    cms = (ti_s * 1000.0) / float(max(tf_, 1))
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    preset_plan = PULSE_PRESETS.get(preset, PULSE_PRESETS["exp_vad_001_t4"])
    revision = str(preset_plan.get("revision", PULSE_REVISION))
    mp, jp, bp = out_dir / "shobdo-pulse-meta.json", out_dir / "pulse_v1.json", out_dir / "pulse_v1_bundle.tar.gz"
    write_strict_json(mp, build_pulse_meta_dict(cfg, onnx_file="shobdo-pulse-v1-int8.onnx", size_bytes=eb, streaming_parity_max_err=0.0, conv_integer_nodes=0, matmul_nbits_nodes=0, params=ep, version="1.0", experiment_id=exp_id, opset=PULSE_ONNX_OPSET, extra={"dry_run": True, "preset": preset}))
    payload: dict[str, Any] = {
        "family": "pulse_v1", "mode": "dry_run", "dry_run": True, "experiment_id": exp_id, "revision": revision, "preset": preset, "license": "Apache-2.0",
        "commit": _git_short_commit(REPO_ROOT), "elapsed_s": round(time.perf_counter() - t0, 3), "provenance": prov, "leakage_violations": int(leak.get("total_violations", 0)),
        "antileak_scrub_stats": scrub, "config": cfg.to_dict(), "params": ep, "cache_ram_bytes": cfg.cache_ram_bytes(dtype_bytes=4), "streaming_parity_max_err": 0.0,
        "onnx_export": {**op_ok, "simulated_dry_run": True, "negative_gate_checks": neg}, "eval_snrs_db": list(EVAL_SNRS_DB), "noise_types": list(NOISE_TYPES),
        "heldout_snr_metrics": sm, "heldout_overall": compute_vad_metrics(ay, asc, threshold=0.5), "cpu_1t_ms_per_frame": round(cms, 4), "cpu_1t_rtf": round(cms / float(cfg.frame_ms), 6),
        "preset_plan": preset_plan,
    }
    payload["pulse_v1_gates"] = evaluate_pulse_gates(payload)
    write_strict_json(jp, payload); _write_bundle(bp, (mp, jp))
    payload["artifacts"] = {"json": str(jp), "meta": str(mp), "bundle": str(bp)}
    write_strict_json(jp, payload)
    return payload


def _to_f32_np(a: Any) -> Any:
    import numpy as np
    arr = np.asarray(a)
    return (arr.astype(np.float32) * np.float32(1.0 / 32767.0)) if arr.dtype == np.int16 else arr.astype(np.float32, copy=False)


def _to_compact_i16_np(w: Any) -> Any:
    import numpy as np
    return np.clip(np.round(np.asarray(w, dtype=np.float32).reshape(-1) * 32767.0), -32768.0, 32767.0).astype(np.int16)


def _build_pulse_mel_matrix_np(cfg: PulseConfig) -> tuple[Any, Any]:
    import numpy as np
    from shobdo_pulse.model import build_pulse_hann_window, build_pulse_mel_bank
    mm = np.zeros((cfg.n_fft // 2 + 1, cfg.n_mels), dtype=np.float32)
    for m, sp in enumerate(build_pulse_mel_bank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)):
        for k, w in sp:
            mm[int(k), m] = np.float32(w)
    return mm, np.asarray(build_pulse_hann_window(cfg.frame_samples), dtype=np.float32)


def _extract_pulse_logmel_np(pcm: Any, cfg: PulseConfig, mm: Any, win: Any, *, mel_mean_np: Any | None = None, mel_inv_std_np: Any | None = None) -> Any:
    import numpy as np
    from shobdo_pulse.model import PULSE_LOG_FLOOR
    step, x = cfg.frame_samples, np.asarray(pcm, dtype=np.float32).reshape(-1)
    nf = x.size // step
    if nf == 0:
        return np.zeros((0, cfg.n_mels), dtype=np.float32)
    x = np.where(np.isfinite(x[: nf * step]), x[: nf * step], np.float32(0.0))
    prev = np.empty_like(x); prev[0], prev[1:] = np.float32(0.0), x[:-1]
    sp = np.fft.rfft((x - np.float32(cfg.preemph) * prev).reshape(nf, step) * win[None, :], n=cfg.n_fft, axis=1)
    mel = np.log(np.maximum((sp.real * sp.real + sp.imag * sp.imag).astype(np.float32) @ mm, np.float32(PULSE_LOG_FLOOR)))
    if mel_mean_np is not None and mel_inv_std_np is not None:
        mel = (mel - mel_mean_np[None, :]) * mel_inv_std_np[None, :]
    return np.where(np.isfinite(mel), mel, np.float32(math.log(PULSE_LOG_FLOOR))).astype(np.float32)


def _mix_audio_at_snr_np(clean: Any, snr_db: float, noise_type: str, *, sample_rate: int = 16000, np_rng: Any, active_mask: Any | None = None) -> Any:
    import numpy as np
    sig = np.asarray(clean, dtype=np.float32).reshape(-1)
    n = sig.size
    if n == 0:
        return sig
    if noise_type == "room_reverb":
        rev, rt60 = sig.copy(), float(np_rng.uniform(0.18, 0.45))
        for d, g in ((int(sample_rate * 0.011), 0.36), (int(sample_rate * 0.023), 0.24), (int(sample_rate * 0.041), 0.16), (int(sample_rate * 0.067), 0.10 * math.exp(-0.201 / rt60)), (int(sample_rate * 0.103), 0.07 * math.exp(-0.309 / rt60))):
            if 0 < d < n:
                rev[d:] += np.float32(g) * sig[:-d]
        sig = rev
    if noise_type == "white":
        noise = np_rng.standard_normal(n).astype(np.float32)
    elif noise_type in ("pink", "room_reverb"):
        noise = np.fft.irfft(np.fft.rfft(np_rng.standard_normal(n)) / np.sqrt(np.maximum(np.fft.rfftfreq(n, 1.0 / float(sample_rate)), 20.0)), n=n).astype(np.float32)
    else:
        t, noise, tp_ = np.arange(n, dtype=np.float32) / np.float32(sample_rate), np.zeros((n,), dtype=np.float32), np.float32(2.0 * math.pi)
        for _ in range(5):
            f0, f1, f2, mh, ph = np.float32(np_rng.uniform(115.0, 260.0)), np.float32(np_rng.uniform(420.0, 780.0)), np.float32(np_rng.uniform(1100.0, 2100.0)), np.float32(np_rng.uniform(2.5, 6.0)), np.float32(np_rng.uniform(0.0, 2.0 * math.pi))
            noise += (np.float32(0.5) + np.float32(0.5) * np.sin(tp_ * mh * t + ph)) * (np.float32(0.5) * np.sin(tp_ * f0 * t + ph) + np.float32(0.3) * np.sin(tp_ * f1 * t) + np.float32(0.2) * np.sin(tp_ * f2 * t))
        noise *= np.float32(0.2)
    fs, sp = max(1, (sample_rate * 20) // 1000), float(np.mean(sig * sig))
    if active_mask is not None and len(active_mask) > 0:
        ma = np.asarray(active_mask, dtype=np.float32) > 0.5; nf = min(int(ma.size), n // fs)
        if nf > 0 and bool(np.any(ma[:nf])):
            sp = float(np.mean(sig[: nf * fs].reshape(nf, fs)[ma[:nf]] ** 2))
    np_ = float(np.mean(noise * noise))
    if sp <= 1e-12 or np_ <= 1e-12:
        return np.clip(sig, np.float32(-0.99), np.float32(0.99))
    mixed = sig + np.float32(math.sqrt(max(sp / (10.0 ** (float(snr_db) / 10.0)), 1e-12) / np_)) * noise
    pk = float(np.max(np.abs(mixed)))
    return mixed * np.float32(0.98 / pk) if pk > 0.98 else mixed


def _load_clean_room_pulse_datasets(*, subak_shards: int, subak_cap: int, indictts_cap: int, fleurs_train_cap: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    from datasets import Audio, load_dataset
    import numpy as np
    rng, tr_rows, ho_rows, sc = random.Random(int(seed)), [], [], {}

    def _collect(ds, dst: list[dict[str, Any]], src: str, tks: Sequence[str], cap: int, *, ms: int = 0, ff=None) -> int:
        n = 0
        for idx, row in enumerate(ds):
            if (cap > 0 and n >= cap) or (ms > 0 and idx >= ms):
                break
            if ff and not ff(row):
                continue
            if not (aud := row.get("audio") if isinstance(row, dict) else row["audio"]):
                continue
            arr, sr = np.asarray(aud["array"], dtype=np.float32).reshape(-1), int(aud["sampling_rate"])
            wav = arr if (sr == 16000 or arr.size == 0) else np.interp(np.linspace(0.0, 1.0, max(1, int(round(arr.size / float(sr) * 16000))), dtype=np.float32), np.linspace(0.0, 1.0, arr.size, dtype=np.float32), arr).astype(np.float32)
            if 4800 <= wav.size <= 16000 * 15:
                dst.append({"audio": _to_compact_i16_np(wav), "text": next((str(row.get(k) or "") for k in tks if row.get(k)), ""), "source": src, "accent": infer_accent_class(src, row)})
                n += 1
        del ds; gc.collect(); return n

    sc["fleurs_train"] = _collect(load_dataset("google/fleurs", "bn_in", split="train", trust_remote_code=False).cast_column("audio", Audio(sampling_rate=16000)), tr_rows, "google/fleurs", ("transcription", "raw_transcription"), fleurs_train_cap)
    sc["fleurs_test_heldout"] = _collect(load_dataset("google/fleurs", "bn_in", split="test", trust_remote_code=False).cast_column("audio", Audio(sampling_rate=16000)), ho_rows, "google/fleurs", ("transcription", "raw_transcription"), 0)
    for k, cid, tk, cap, ms, ff in (("indictts", "SPRINGLab/IndicTTS_Bengali", ("text", "sentence"), indictts_cap, 0, None), ("subakko", "SUST-CSE-Speech/SUBAK.KO", ("sentence", "text"), subak_cap, max(subak_cap * 3, subak_shards * 1200), is_clean_subak_row)):
        try:
            sc[f"{k}_train"] = _collect(load_dataset(cid, split="train", streaming=True), tr_rows, cid, tk, cap, ms=ms, ff=ff)
        except Exception as exc:
            sc[f"{k}_warning"] = str(exc)
    ct, scrub = filter_leaked_train_rows(tr_rows, ho_rows, blocklist_path=DEFAULT_BLOCKLIST)
    del tr_rows; gc.collect()
    leak = assert_zero_leakage(ct, ho_rows, blocklist_path=DEFAULT_BLOCKLIST)
    rng.shuffle(ct)
    return ct, ho_rows, {"source_counts": sc, "scrub_stats": scrub, "leakage_violations": int(leak.get("total_violations", 0))}


def _build_frame_targets_np(clean_wav: Any, *, sample_rate: int = 16000, frame_ms: int = 20) -> tuple[Any, Any]:
    import numpy as np
    step = (sample_rate * frame_ms) // 1000
    nf = clean_wav.size // step
    if nf == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    rms = np.sqrt(np.mean(clean_wav[: nf * step].reshape(nf, step) ** 2, axis=1) + 1e-12)
    sp = (rms >= max(0.012, 0.10 * (float(np.percentile(rms, 95)) if nf > 4 else float(rms.max())))).astype(np.float32)
    for t in range(1, nf - 2):
        if sp[t - 1] > 0.5 and sp[t + 2] > 0.5:
            sp[t] = sp[t + 1] = 1.0
    ep = np.zeros((nf,), dtype=np.float32)
    for t in range(1, nf):
        if sp[t - 1] > 0.5 and sp[t] < 0.5:
            ep[t : min(nf, t + 10)] = 1.0
    return sp, ep


def run_live_training(args: argparse.Namespace) -> dict[str, Any]:
    """Train Shobdo Pulse v1.0 on GPU, export <500 KB INT8 ONNX, benchmark 5 SNRs, write artifacts."""
    ensure_pkgs(("onnx", "onnxruntime", "soundfile", "datasets"), tag="pulse-v1")
    import numpy as np, torch, torch.nn.functional as F
    t0, prov, cfg = time.perf_counter(), verify_pulse_provenance(), PulseConfig()
    torch.manual_seed(int(args.seed)); np.random.seed(int(args.seed)); random.seed(int(args.seed))
    device, gpu_name = torch.device("cuda" if torch.cuda.is_available() else "cpu"), (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print(f"[pulse-v1] Device={gpu_name} preset={args.preset} steps={args.steps}", flush=True)

    tr_rows, ho_rows, dinfo = _load_clean_room_pulse_datasets(subak_shards=int(args.subak_shards), subak_cap=int(args.subak_cap), indictts_cap=int(args.indictts_cap), fleurs_train_cap=int(args.fleurs_train_cap), seed=int(args.seed))
    if not tr_rows or not ho_rows:
        raise RuntimeError(f"Insufficient clean-room Pulse data loaded (train={len(tr_rows)}, heldout={len(ho_rows)})")

    mm, win = _build_pulse_mel_matrix_np(cfg)
    sarr = np.concatenate([m[::4] for r in tr_rows[: min(600, len(tr_rows))] if (m := _extract_pulse_logmel_np(_to_f32_np(r["audio"]), cfg, mm, win)).shape[0] > 0], axis=0)
    mmean, minv = sarr.mean(axis=0).astype(np.float32), (1.0 / np.maximum(sarr.std(axis=0), 1e-4)).astype(np.float32)

    model = build_pulse_model(cfg).to(device); np_cnt, ema_model = count_parameters(model), copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-2)
    is_frontier_v2 = str(args.preset) == "exp_pulse_002_frontier"
    bsz, g_up = int(args.batch_size), str(gpu_name or "").upper()
    if is_frontier_v2:
        bsz = 64 if any(t in g_up for t in ("H100", "A100", "G4", "L40")) else (48 if "L4" in g_up else 32)
        print(f"[pulse-v2] GPU-adaptive batch_size={bsz} on {gpu_name} (hard multi-noise down to -8 dB + focal-BCE + soft Dice)", flush=True)
    sfr, ssamp, max_s = 120, 120 * cfg.frame_samples, float(args.max_minutes) * 60.0
    rng, np_rng, l_s, l_e, s_done = random.Random(int(args.seed) + 17), np.random.default_rng(int(args.seed) + 17), 0.0, 0.0, 0

    for step in range(int(args.steps)):
        if (time.perf_counter() - t0) > max_s * 0.85:
            print(f"[pulse-v1] Wall-clock safety stop at step {step}/{args.steps}", flush=True); break
        lr = _compute_cosine_lr(step, int(args.steps), float(args.lr), float(args.min_lr), int(args.warmup_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr
        b_mel = np.zeros((bsz, sfr, cfg.n_mels), dtype=np.float32)
        b_sp, b_ep = np.zeros((bsz, sfr), dtype=np.float32), np.zeros((bsz, sfr), dtype=np.float32)
        b_acc, b_snr = np.full((bsz, sfr), cfg.n_accent_classes - 1, dtype=np.int64), np.zeros((bsz, sfr), dtype=np.float32)
        for b in range(bsz):
            nt = rng.choice(NOISE_TYPES)
            if is_frontier_v2:
                u = rng.random()
                s_db = rng.uniform(-8.0, 2.0) if u < 0.40 else (rng.uniform(2.0, 12.0) if u < 0.80 else rng.uniform(12.0, 24.0))
            else:
                s_db = float(rng.choice(EVAL_SNRS_DB))
            non_speech_prob = 0.22 if is_frontier_v2 else 0.20
            if rng.random() < non_speech_prob:
                def _synth_noise(kind: str) -> Any:
                    if kind == "white":
                        return (0.05 * np_rng.standard_normal(ssamp)).astype(np.float32)
                    if kind == "babble":
                        tb = np.arange(ssamp, dtype=np.float32) / np.float32(cfg.sample_rate)
                        return (sum((np.float32(0.5) + np.float32(0.5) * np.sin(np.float32(2.0 * math.pi * float(np_rng.uniform(2.5, 6.0))) * tb + (ph := np.float32(np_rng.uniform(0.0, 2.0 * math.pi))))) * np.sin(np.float32(2.0 * math.pi) * np.float32(np_rng.uniform(115.0, 260.0)) * tb + ph) for _ in range(5)) * np.float32(0.015)).astype(np.float32)
                    pn = np.fft.irfft(np.fft.rfft(np_rng.standard_normal(ssamp)) / np.sqrt(np.maximum(np.fft.rfftfreq(ssamp, 1.0 / float(cfg.sample_rate)), 20.0)), n=ssamp).astype(np.float32)
                    return (pn * np.float32(0.04 / (float(np.std(pn)) + 1e-6))).astype(np.float32)
                pcm = _synth_noise(nt)
                if is_frontier_v2 and rng.random() < 0.40:
                    nt2 = rng.choice([t for t in ("white", "pink", "babble") if t != nt] or ["white"])
                    pcm = (pcm + np.float32(rng.uniform(0.35, 0.85)) * _synth_noise(nt2)) * np.float32(rng.uniform(0.5, 1.4))
                sp_t, ep_t, acc_c, sv = np.zeros((sfr,), dtype=np.float32), np.zeros((sfr,), dtype=np.float32), cfg.n_accent_classes - 1, -10.0
            else:
                r = tr_rows[rng.randrange(len(tr_rows))]; acc_c = int(r["accent"])
                pad_d = np.concatenate((np.zeros((rng.randint(6, 24) * cfg.frame_samples,), dtype=np.float32), _to_f32_np(r["audio"]), np.zeros((rng.randint(12, 32) * cfg.frame_samples,), dtype=np.float32)))
                clip = pad_d[(off := rng.randint(0, pad_d.size - ssamp)) : off + ssamp] if pad_d.size >= ssamp else np.pad(pad_d, (0, ssamp - pad_d.size))
                sp_t, ep_t = _build_frame_targets_np(clip, sample_rate=cfg.sample_rate, frame_ms=cfg.frame_ms)
                pcm = _mix_audio_at_snr_np(clip, snr_db=s_db, noise_type=nt, sample_rate=cfg.sample_rate, np_rng=np_rng, active_mask=sp_t)
                if is_frontier_v2 and rng.random() < 0.40:
                    nt2 = rng.choice([t for t in NOISE_TYPES if t != nt])
                    pcm = _mix_audio_at_snr_np(pcm, snr_db=s_db + rng.uniform(3.0, 8.0), noise_type=nt2, sample_rate=cfg.sample_rate, np_rng=np_rng, active_mask=sp_t)
                sv = s_db
            ma = _extract_pulse_logmel_np(pcm, cfg, mm, win, mel_mean_np=mmean, mel_inv_std_np=minv)
            nf = min(sfr, int(ma.shape[0]))
            b_mel[b, :nf, :], b_sp[b, :nf], b_ep[b, :nf], b_acc[b, :nf], b_snr[b, :nf] = ma[:nf], sp_t[:nf], ep_t[:nf], np.where(sp_t[:nf] > 0.5, acc_c, cfg.n_accent_classes - 1), sv

        opt.zero_grad(set_to_none=True)
        psp, pep, pacc, psnr = model(torch.from_numpy(b_mel).to(device), None)
        tsp, tep, tacc, tsnr = torch.from_numpy(b_sp).to(device), torch.from_numpy(b_ep).to(device), torch.from_numpy(b_acc).to(device), torch.from_numpy(b_snr).to(device)
        p_sp, p_ep = psp.clamp(1e-6, 1.0 - 1e-6), pep.clamp(1e-6, 1.0 - 1e-6)
        if is_frontier_v2:
            bce_sp = F.binary_cross_entropy(p_sp, tsp, reduction="none")
            pt_sp = torch.where(tsp > 0.5, p_sp, 1.0 - p_sp)
            focal_sp = (((1.0 - pt_sp) ** 1.5) * bce_sp).mean()
            dice_sp = (1.0 - (2.0 * (p_sp * tsp).sum(dim=1) + 1e-4) / (p_sp.sum(dim=1) + tsp.sum(dim=1) + 1e-4)).mean()
            lsp = focal_sp + 0.25 * dice_sp
            bce_ep = F.binary_cross_entropy(p_ep, tep, reduction="none")
            pt_ep = torch.where(tep > 0.5, p_ep, 1.0 - p_ep)
            focal_ep = (((1.0 - pt_ep) ** 1.5) * bce_ep * torch.where(tep > 0.5, 4.0, 1.0)).mean()
            dice_ep = (1.0 - (2.0 * (p_ep * tep).sum(dim=1) + 1e-4) / (p_ep.sum(dim=1) + tep.sum(dim=1) + 1e-4)).mean()
            lep = focal_ep + 0.30 * dice_ep
        else:
            lsp, lep = F.binary_cross_entropy(p_sp, tsp), (F.binary_cross_entropy(p_ep, tep, reduction="none") * torch.where(tep > 0.5, 4.0, 1.0)).mean()
        loss = lsp + 0.5 * lep + 0.35 * F.cross_entropy(pacc.reshape(-1, cfg.n_accent_classes), tacc.reshape(-1), label_smoothing=0.05) + 0.15 * (F.smooth_l1_loss(psnr, tsnr) / 10.0)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        with torch.no_grad():
            d = float(args.ema_decay)
            for ep_p, p in zip(ema_model.parameters(), model.parameters()):
                ep_p.data.mul_(d).add_(p.data, alpha=1.0 - d)
        lv = float(loss.item()); l_s = lv if step == 0 else l_s; l_e, s_done = lv, step + 1
        if s_done % 500 == 0 or step == 0:
            print(f"[pulse-v1] step={s_done}/{args.steps} lr={lr:.2e} loss={lv:.4f}", flush=True)

    out_dir = Path(args.out_dir); mdir = out_dir / "pulse_v1_models"; mdir.mkdir(parents=True, exist_ok=True)
    op, mp = mdir / "shobdo-pulse-v1-int8.onnx", mdir / "shobdo-pulse-meta.json"
    eres = export_pulse_streaming_onnx(ema_model.cpu().eval(), op, mp, mel_mean=mmean.tolist(), mel_inv_std=minv.tolist(), version="1.0", experiment_id=args.exp_id)
    prt, esub = PulseONNX(op, threads=1, fallback_mode=False), ho_rows[: min(int(args.eval_per_snr), len(ho_rows))]
    sm, ay, asc, acok, atot, sae, tf_, tcs = {}, [], [], 0, 0, [], 0, 0.0
    pad_z = np.zeros((cfg.frame_samples * 15,), dtype=np.float32)
    for si, s_db in enumerate(EVAL_SNRS_DB):
        ys, ss = [], []
        for ri, row in enumerate(esub):
            clean = np.concatenate((pad_z, _to_f32_np(row["audio"]), pad_z))
            spt, _ = _build_frame_targets_np(clean, sample_rate=cfg.sample_rate, frame_ms=cfg.frame_ms)
            noisy = _mix_audio_at_snr_np(clean, snr_db=float(s_db), noise_type=NOISE_TYPES[(ri + si) % len(NOISE_TYPES)], sample_rate=cfg.sample_rate, np_rng=np.random.default_rng(int(args.seed) * 1000 + si * 97 + ri), active_mask=spt)
            prt.reset_state(); tc = time.perf_counter(); frs = prt.process_chunk(noisy); tcs += max(0.0, time.perf_counter() - tc); tf_ += len(frs)
            for k in range(min(len(spt), len(frs))):
                yt = int(spt[k] > 0.5); ys.append(yt); ss.append(frs[k].speech_prob)
                if yt == 1:
                    atot += 1; acok += int(frs[k].accent_label == ACCENT_LABELS[int(row["accent"])]); sae.append(abs(frs[k].snr_est_db - float(s_db)))
        sm[f"snr_{s_db}db"] = compute_vad_metrics(ys, ss, threshold=0.5); ay.extend(ys); asc.extend(ss)

    ov, cms = compute_vad_metrics(ay, asc, threshold=0.5), (tcs * 1000.0) / float(max(tf_, 1))
    revision = str(PULSE_PRESETS.get(str(args.preset), {}).get("revision", PULSE_REVISION))
    payload: dict[str, Any] = {
        "family": "pulse_v1", "mode": "live", "dry_run": False, "experiment_id": args.exp_id, "revision": revision, "preset": args.preset, "license": "Apache-2.0",
        "gpu": gpu_name, "commit": _git_short_commit(REPO_ROOT), "elapsed_s": round(time.perf_counter() - t0, 2), "provenance": prov, "data_summary": dinfo,
        "leakage_violations": int(dinfo["leakage_violations"]), "config": cfg.to_dict(), "params": np_cnt, "cache_ram_bytes": cfg.cache_ram_bytes(dtype_bytes=4),
        "training": {"steps": s_done, "batch_size": bsz, "lr": float(args.lr), "ema_decay": float(args.ema_decay), "loss_start_end": [round(l_s, 5), round(l_e, 5)]},
        "streaming_parity_max_err": eres["streaming_parity_max_err"], "onnx_export": eres, "eval_snrs_db": list(EVAL_SNRS_DB), "noise_types": list(NOISE_TYPES),
        "heldout_snr_metrics": sm, "heldout_overall": ov, "heldout_accent_accuracy": round(acok / float(max(atot, 1)), 6),
        "heldout_snr_mae_db": round(sum(sae) / float(max(len(sae), 1)), 4), "cpu_1t_ms_per_frame": round(cms, 4), "cpu_1t_rtf": round(cms / float(cfg.frame_ms), 6),
    }
    payload["pulse_v1_gates"] = evaluate_pulse_gates(payload)
    jp = out_dir / "pulse_v1.json"; write_strict_json(jp, payload); _write_bundle(out_dir / "pulse_v1_bundle.tar.gz", (op, mp, jp))
    if args.record_ledger and Path(args.results_tsv).is_file():
        append_experiment(ExperimentRow(exp_id=args.exp_id, track=TRACK, commit=payload["commit"], gpu=gpu_name, budget_s=float(payload["elapsed_s"]), primary_metric="vad_auroc", primary_val=float(ov["auroc"]), secondary_summary=f"10dB_AUROC={sm['snr_10db']['auroc']:.4f} F1={ov['f1']:.4f} FAR={ov['far']:.4f} 1T={cms:.3f}ms/f", onnx_mb=round(eres["size_bytes"] / 1e6, 4), status="KEEP" if payload["pulse_v1_gates"]["all_passed"] else "DISCARD", description=f"Shobdo Pulse v1.0 {args.preset} (<500KB INT8, 0 ConvInteger)"), tsv_path=Path(args.results_tsv))
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-VAD-001: Shobdo Pulse v1.0 (<500 KB INT8) Bangla Streaming VAD AutoResearch.")
    p.add_argument("--preset", choices=sorted(PULSE_PRESETS.keys()), default="exp_vad_001_t4")
    p.add_argument("--exp-id", default=None)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "autoresearch_pulse")
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/shobdo_pulse_work"))
    for k in _PULSE_FIELDS:
        p.add_argument("--" + k.replace("_", "-"), type=float if k in ("lr", "min_lr", "ema_decay", "max_minutes") else int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--results-tsv", type=Path, default=DEFAULT_TSV)
    p.add_argument("--record-ledger", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    pc = PULSE_PRESETS[args.preset]
    if args.exp_id is None:
        args.exp_id = str(pc.get("exp_id", EXPERIMENT_ID))
    for k in _PULSE_FIELDS:
        if getattr(args, k) is None:
            setattr(args, k, pc[k])
    if args.dry_run:
        res = run_dry_run(args.out_dir, preset=args.preset, exp_id=args.exp_id, seed=args.seed)
        print(json.dumps({k: res[k] for k in ("mode", "experiment_id", "params", "heldout_overall", "cpu_1t_ms_per_frame", "artifacts")} | {"size_bytes": res["onnx_export"]["size_bytes"], "all_gates_passed": res["pulse_v1_gates"]["all_passed"]}, ensure_ascii=False, allow_nan=False), flush=True)
        dry_ok = all(res["pulse_v1_gates"].get(k, False) for k in ("clean_room_provenance", "zero_leakage", "onnx_size_under_500kb", "zero_conv_integer", "zero_matmul_nbits", "streaming_parity_le_1e4", "all_5_snrs_evaluated")) and math.isfinite(float(res["cpu_1t_ms_per_frame"])) and float(res["cpu_1t_ms_per_frame"]) > 0.0 and all(res["onnx_export"]["negative_gate_checks"].values())
        return 0 if dry_ok else 1
    res = run_live_training(args)
    print(f"[pulse-v1] DONE gates={res['pulse_v1_gates']['all_passed']} overall_auroc={res['heldout_overall']['auroc']:.4f} size={res['onnx_export']['size_bytes']:,}B 1T={res['cpu_1t_ms_per_frame']:.3f}ms/f", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
