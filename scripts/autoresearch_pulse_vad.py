"""EXP-VAD-001 (Karpathy AutoResearch): Shobdo Pulse v1.0 Ultra-Tiny (<500 KB INT8) Bangla Streaming VAD + Endpointer + 5-Region Accent/SNR Estimator.

Clean-room Apache-2.0 / CC-BY-4.0 training & evaluation harness:
  1. Verified public corpora only (`assert_registered_source` fail-closed):
       - `SUST-CSE-Speech/SUBAK.KO` (train shards, strictly excluding YouTube split)
       - `SPRINGLab/IndicTTS_Bengali` (train split)
       - `google/fleurs` (bn_in `train` split ONLY for training; `test` split strictly held-out!)
  2. Global cross-family anti-leakage scrub (`filter_leaked_train_rows` + `assert_zero_leakage`
     against held-out splits and `eval/frozen_blocklist.json`, verifying `leakage_violations == 0`).
  3. Deterministic multi-SNR synthetic noise & room-reverb mixer across 5 SNRs
     (`-5, 0, 5, 10, 20 dB`) and 4 acoustic conditions (`white`, `pink`, `babble`, `room_reverb`).
  4. Selective MatMul-only INT8 ONNX export (opset 17, `<512,000 B` / `<500 KB`,
     `0 ConvInteger`, `0 MatMulNBits`, streaming-vs-batch parity `<= 1e-4`).
  5. Held-out multi-SNR VAD AUROC / F1 / FAR + accent accuracy + SNR MAE + 1T CPU ms/frame,
     strict `allow_nan=False` `pulse_v1.json`, drop-in `pulse_v1_bundle.tar.gz`,
     and fast `<5s` `--dry-run` mode with zero GPU/network dependencies.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import gc
import importlib.util
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.antileak_global import (
    DEFAULT_BLOCKLIST,
    assert_registered_source,
    assert_zero_leakage,
    filter_leaked_train_rows,
)
from scripts.autoresearch_ledger import (
    DEFAULT_TSV,
    ExperimentRow,
    append_experiment,
    load_results,
)
from shobdo_pulse.export import (
    MAX_PULSE_ONNX_BYTES,
    MAX_PULSE_PARITY_ERR,
    PULSE_ONNX_OPSET,
    build_pulse_meta_dict,
    export_pulse_streaming_onnx,
    validate_pulse_export_ops,
)
from shobdo_pulse.model import (
    ACCENT_LABELS,
    PulseConfig,
    StreamingEndpointer,
    build_pulse_model,
    count_parameters,
    estimate_pulse_int8_bytes,
    estimate_pulse_param_count,
    extract_pulse_logmel_frames,
)
from shobdo_pulse.runtime import PulseONNX

# ---------------------------------------------------------------------------
# Experiment Constants & Presets
# ---------------------------------------------------------------------------

EXPERIMENT_ID = "EXP-VAD-001"
PULSE_REVISION = "v1.0"
TRACK = "pulse"

CLEAN_ROOM_CORPORA: tuple[str, ...] = (
    "SUST-CSE-Speech/SUBAK.KO",
    "SPRINGLab/IndicTTS_Bengali",
    "google/fleurs",
)

EVAL_SNRS_DB: tuple[int, ...] = (-5, 0, 5, 10, 20)
NOISE_TYPES: tuple[str, ...] = ("white", "pink", "babble", "room_reverb")

DEFAULT_MAX_CPU_MS_PER_FRAME = 2.0
DEFAULT_MIN_AUROC_10DB = 0.90
DEFAULT_MIN_OVERALL_AUROC = 0.85

_YT_MARKERS: tuple[str, ...] = ("youtube", "yt_", "/yt/", "yt-", "youtu.be")

PULSE_PRESETS: dict[str, dict[str, Any]] = {
    "exp_vad_001_t4": {
        "exp_id": "EXP-VAD-001",
        "preset": "exp_vad_001_t4",
        "revision": PULSE_REVISION,
        "steps": 12000,
        "batch_size": 32,
        "lr": 2.0e-3,
        "min_lr": 5.0e-5,
        "warmup_steps": 400,
        "ema_decay": 0.999,
        "subak_shards": 12,
        "subak_cap": 4000,
        "indictts_cap": 2000,
        "fleurs_train_cap": 3000,
        "eval_per_snr": 120,
        "max_minutes": 45.0,
        "description": (
            "Pulse v1.0 Colab T4/L4 preset (EXP-VAD-001): clean-room SUBAK.KO + IndicTTS + "
            "FLEURS train-only mixed across -5..20 dB white/pink/babble/reverb, 12k steps bsz=32 "
            "lr=2e-3 EMA=0.999, <500 KB Selective-INT8 ONNX (0 ConvInteger) inside 45m"
        ),
    },
    "exp_vad_001_a100": {
        "exp_id": "EXP-VAD-001",
        "preset": "exp_vad_001_a100",
        "revision": PULSE_REVISION,
        "steps": 24000,
        "batch_size": 64,
        "lr": 2.5e-3,
        "min_lr": 5.0e-5,
        "warmup_steps": 600,
        "ema_decay": 0.9992,
        "subak_shards": 24,
        "subak_cap": 24000,
        "indictts_cap": 10000,
        "fleurs_train_cap": 4000,
        "eval_per_snr": 200,
        "max_minutes": 60.0,
        "description": (
            "Pulse v1.0 Colab A100/H100 preset (EXP-VAD-001): 24 SUBAK shards + IndicTTS + "
            "FLEURS train-only across -5..20 dB multi-noise, 24k steps bsz=64 lr=2.5e-3 "
            "EMA=0.9992, <500 KB Selective-INT8 ONNX (0 ConvInteger) inside 60m"
        ),
    },
}


# ---------------------------------------------------------------------------
# Strict JSON & Git Helpers
# ---------------------------------------------------------------------------


def sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float not permitted in strict Pulse JSON: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json_value(payload)
    path.write_text(
        json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _git_short_commit(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


# ---------------------------------------------------------------------------
# Clean-Room Provenance & Accent Label Mapping
# ---------------------------------------------------------------------------


def verify_pulse_provenance(corpora: Sequence[str] = CLEAN_ROOM_CORPORA) -> dict[str, Any]:
    """Fail closed unless every training/evaluation corpus is registered with an allowed SPDX license."""
    entries: list[dict[str, Any]] = []
    for cid in corpora:
        rec = assert_registered_source(cid)
        entries.append(
            {
                "id": rec["id"],
                "spdx": rec["spdx"],
                "canonical_url": rec.get("canonical_url", ""),
                "distillation_ok": bool(rec.get("distillation_ok", False)),
            }
        )
    return {
        "verified": True,
        "corpora": list(corpora),
        "entries": entries,
        "fleurs_train_only_policy": True,
        "subak_youtube_excluded": True,
    }


def is_clean_subak_row(row: dict[str, Any]) -> bool:
    """Reject any YouTube-derived SUBAK.KO row to uphold clean-room studio provenance."""
    blob = " ".join(
        str(row.get(k, "") or "")
        for k in ("source", "split", "domain", "path", "file", "audio_path", "speaker", "speaker_id", "id")
    ).lower()
    return not any(marker in blob for marker in _YT_MARKERS)


def infer_accent_class(source_id: str, row: dict[str, Any] | None = None) -> int:
    """Map clean-room corpus + region metadata to one of the 5 spoken Bangla accent classes (0..4)."""
    sid = str(source_id or "").lower()
    meta_blob = ""
    if row:
        meta_blob = " ".join(
            str(row.get(k, "") or "")
            for k in ("division", "district", "region", "accent", "dialect", "speaker", "speaker_id")
        ).lower()
    if any(tok in meta_blob for tok in ("sylhet", "sylheti")):
        return 2  # sylhet
    if any(tok in meta_blob for tok in ("chittagong", "chattogram", "chatgaiya", "ctg")):
        return 3  # chittagong
    if any(tok in meta_blob for tok in ("noakhali", "barishal", "barisal", "bhola", "patuakhali")):
        return 4  # noakhali_barishal
    if "indictts" in sid or "fleurs" in sid:
        return 1  # standard_in
    return 0  # standard_bd


# ---------------------------------------------------------------------------
# Deterministic Multi-SNR Synthetic Noise & Room Reverb Mixer
# ---------------------------------------------------------------------------


def generate_synthetic_speech_pcm(
    *,
    sample_rate: int = 16000,
    leading_sil_ms: int = 240,
    speech_ms: int = 640,
    trailing_sil_ms: int = 360,
    f0_hz: float = 165.0,
    seed: int = 42,
) -> tuple[list[float], list[int]]:
    """Generate a deterministic harmonic Bangla-formant speech clip + per-20ms frame speech mask."""
    rng = random.Random(int(seed))
    frame_samples = (sample_rate * 20) // 1000
    n_lead = max(1, leading_sil_ms // 20)
    n_speech = max(1, speech_ms // 20)
    n_trail = max(1, trailing_sil_ms // 20)
    total_frames = n_lead + n_speech + n_trail
    total_samples = total_frames * frame_samples

    pcm = [0.0] * total_samples
    labels = [0] * n_lead + [1] * n_speech + [0] * n_trail
    # Formant frequencies approximating open/mid Bangla vowels (F1~550 Hz, F2~1350 Hz, F3~2650 Hz).
    f1 = 520.0 + rng.uniform(-60.0, 90.0)
    f2 = 1320.0 + rng.uniform(-160.0, 220.0)
    f3 = 2600.0 + rng.uniform(-220.0, 220.0)
    syllable_hz = rng.uniform(3.2, 5.2)

    s_start = n_lead * frame_samples
    s_end = (n_lead + n_speech) * frame_samples
    s_len = max(1, s_end - s_start)
    for i in range(s_start, s_end):
        t = i / float(sample_rate)
        pos = (i - s_start) / float(s_len)
        fade = min(1.0, pos * 15.0, (1.0 - pos) * 15.0)
        env = fade * (0.65 + 0.35 * abs(math.sin(math.pi * syllable_hz * t)))
        pitch = f0_hz * (1.0 + 0.06 * math.sin(2.0 * math.pi * 1.8 * t))
        sig = (
            0.48 * math.sin(2.0 * math.pi * pitch * t)
            + 0.34 * math.sin(2.0 * math.pi * f1 * t)
            + 0.22 * math.sin(2.0 * math.pi * f2 * t)
            + 0.12 * math.sin(2.0 * math.pi * f3 * t)
        )
        pcm[i] = 0.38 * env * sig
    return pcm, labels


def _gen_white_noise(n: int, rng: random.Random) -> list[float]:
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


def _gen_pink_noise(n: int, rng: random.Random) -> list[float]:
    """Paul Kellet 7-pole IIR pink noise generator (-3 dB/octave)."""
    b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
    out = [0.0] * n
    for i in range(n):
        w = rng.gauss(0.0, 1.0)
        b0 = 0.99886 * b0 + w * 0.0555179
        b1 = 0.99332 * b1 + w * 0.0750759
        b2 = 0.96900 * b2 + w * 0.1538520
        b3 = 0.86650 * b3 + w * 0.3104856
        b4 = 0.55000 * b4 + w * 0.5329522
        b5 = -0.7616 * b5 - w * 0.0168980
        out[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.11
        b6 = w * 0.115926
    return out


def _gen_babble_noise(n: int, sample_rate: int, rng: random.Random) -> list[float]:
    """Superposition of 5 asynchronously modulated voice-like babble talkers."""
    out = [0.0] * n
    n_talkers = 5
    for _ in range(n_talkers):
        f0 = rng.uniform(115.0, 260.0)
        f1 = rng.uniform(420.0, 780.0)
        f2 = rng.uniform(1100.0, 2100.0)
        mod_hz = rng.uniform(2.5, 6.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        for i in range(n):
            t = i / float(sample_rate)
            env = 0.5 + 0.5 * math.sin(2.0 * math.pi * mod_hz * t + phase)
            out[i] += env * (
                0.5 * math.sin(2.0 * math.pi * f0 * t + phase)
                + 0.3 * math.sin(2.0 * math.pi * f1 * t)
                + 0.2 * math.sin(2.0 * math.pi * f2 * t)
            )
    inv = 1.0 / float(n_talkers)
    return [v * inv for v in out]


def _apply_room_reverb(pcm: Sequence[float], sample_rate: int, rng: random.Random) -> list[float]:
    """Causal synthetic room impulse response (early reflections + exponential decay tail)."""
    n = len(pcm)
    out = [float(x) for x in pcm]
    rt60 = rng.uniform(0.18, 0.45)
    taps = [
        (int(sample_rate * 0.011), 0.36),
        (int(sample_rate * 0.023), 0.24),
        (int(sample_rate * 0.041), 0.16),
        (int(sample_rate * 0.067), 0.10 * math.exp(-3.0 * 0.067 / rt60)),
        (int(sample_rate * 0.103), 0.07 * math.exp(-3.0 * 0.103 / rt60)),
    ]
    for delay, gain in taps:
        if delay <= 0 or delay >= n:
            continue
        for i in range(delay, n):
            out[i] += gain * float(pcm[i - delay])
    return out


def mix_audio_at_snr(
    clean_pcm: Sequence[float],
    snr_db: float,
    noise_type: str,
    *,
    sample_rate: int = 16000,
    seed: int = 0,
    active_mask: Sequence[int] | None = None,
) -> list[float]:
    """Deterministically mix clean PCM with synthetic white/pink/babble/room-reverb noise at exact SNR (dB)."""
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"Unknown noise_type {noise_type!r}; expected one of {NOISE_TYPES}")
    rng = random.Random(int(seed))
    n = len(clean_pcm)
    if n == 0:
        return []

    sig = _apply_room_reverb(clean_pcm, sample_rate, rng) if noise_type == "room_reverb" else [float(x) for x in clean_pcm]
    if noise_type == "white":
        noise = _gen_white_noise(n, rng)
    elif noise_type == "pink" or noise_type == "room_reverb":
        noise = _gen_pink_noise(n, rng)
    else:
        noise = _gen_babble_noise(n, sample_rate, rng)

    frame_samples = max(1, (sample_rate * 20) // 1000)
    if active_mask is not None and any(active_mask):
        sig_sq = []
        for idx, is_act in enumerate(active_mask):
            if is_act:
                st = idx * frame_samples
                en = min(n, st + frame_samples)
                sig_sq.extend(sig[i] * sig[i] for i in range(st, en))
        sig_power = sum(sig_sq) / float(max(len(sig_sq), 1))
    else:
        sig_power = sum(v * v for v in sig) / float(n)
    noise_power = sum(v * v for v in noise) / float(n)

    if sig_power <= 1e-12 or noise_power <= 1e-12:
        return [max(-0.99, min(0.99, v)) for v in sig]

    target_noise_power = sig_power / (10.0 ** (float(snr_db) / 10.0))
    scale = math.sqrt(max(target_noise_power, 1e-12) / noise_power)
    mixed = [s + scale * nv for s, nv in zip(sig, noise)]
    peak = max((abs(v) for v in mixed), default=0.0)
    if peak > 0.98:
        norm = 0.98 / peak
        mixed = [v * norm for v in mixed]
    return mixed


# ---------------------------------------------------------------------------
# Pure-Python Exact VAD Metrics (AUROC / F1 / FAR / FRR) & Gates
# ---------------------------------------------------------------------------


def compute_binary_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney U / ROC AUC in pure Python."""
    if len(labels) != len(scores) or not labels:
        return 0.0
    pairs = sorted(zip((float(s) for s in scores), (int(y) for y in labels)), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rank_sum_pos = 0.0
    idx = 0
    n = len(pairs)
    while idx < n:
        end = idx + 1
        while end < n and pairs[end][0] == pairs[idx][0]:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        pos_in_tie = sum(1 for k in range(idx, end) if pairs[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        idx = end
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return max(0.0, min(1.0, u_stat / float(n_pos * n_neg)))


def compute_vad_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary VAD AUROC, F1, Precision, Recall, FAR, FRR, and Accuracy."""
    tp = fp = tn = fn = 0
    for y, s in zip(labels, scores):
        pred = 1 if float(s) >= threshold else 0
        yt = 1 if int(y) == 1 else 0
        if yt == 1 and pred == 1:
            tp += 1
        elif yt == 0 and pred == 1:
            fp += 1
        elif yt == 0 and pred == 0:
            tn += 1
        else:
            fn += 1
    prec = tp / float(max(tp + fp, 1))
    rec = tp / float(max(tp + fn, 1))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    far = fp / float(max(fp + tn, 1))
    frr = fn / float(max(fn + tp, 1))
    acc = (tp + tn) / float(max(tp + fp + tn + fn, 1))
    auroc = compute_binary_auroc(labels, scores)
    return {
        "auroc": round(auroc, 6),
        "f1": round(f1, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "far": round(far, 6),
        "frr": round(frr, 6),
        "accuracy": round(acc, 6),
        "n_frames": len(labels),
    }


def evaluate_pulse_gates(payload: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed production edge & quality gates for Shobdo Pulse v1.0."""
    onnx_exp = payload.get("onnx_export") or {}
    size_bytes = int(onnx_exp.get("size_bytes", 0))
    conv_int = int(onnx_exp.get("conv_integer_nodes", 999))
    nbits = int(onnx_exp.get("matmul_nbits_nodes", 999))
    parity_err = float(payload.get("streaming_parity_max_err", 1.0))
    cpu_ms = float(payload.get("cpu_1t_ms_per_frame", 999.0))
    leak_v = int(payload.get("leakage_violations", 1))
    prov_ok = bool((payload.get("provenance") or {}).get("verified", False))

    snr_eval = payload.get("heldout_snr_metrics") or {}
    snr_keys_present = all(f"snr_{s}db" in snr_eval for s in EVAL_SNRS_DB)
    auroc_10db = float((snr_eval.get("snr_10db") or {}).get("auroc", 0.0))
    overall_auroc = float((payload.get("heldout_overall") or {}).get("auroc", 0.0))

    gates = {
        "clean_room_provenance": prov_ok,
        "zero_leakage": leak_v == 0,
        "onnx_size_under_500kb": 0 < size_bytes < MAX_PULSE_ONNX_BYTES,
        "zero_conv_integer": conv_int == 0,
        "zero_matmul_nbits": nbits == 0,
        "streaming_parity_le_1e4": math.isfinite(parity_err) and parity_err <= MAX_PULSE_PARITY_ERR,
        "all_5_snrs_evaluated": snr_keys_present,
        "cpu_1t_realtime": math.isfinite(cpu_ms) and cpu_ms <= DEFAULT_MAX_CPU_MS_PER_FRAME,
        "vad_auroc_10db_ok": auroc_10db >= DEFAULT_MIN_AUROC_10DB,
        "vad_overall_auroc_ok": overall_auroc >= DEFAULT_MIN_OVERALL_AUROC,
    }
    gates["all_passed"] = all(gates.values())
    return gates


# ---------------------------------------------------------------------------
# Fast <5s Dry-Run Self-Check (Zero GPU / Zero Network / Pure Python)
# ---------------------------------------------------------------------------


def run_dry_run(
    out_dir: Path,
    *,
    preset: str = "exp_vad_001_t4",
    exp_id: str = EXPERIMENT_ID,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute deterministic <5s dry-run verifying provenance, anti-leakage, 5-SNR eval, gates & bundle."""
    t0 = time.perf_counter()
    cfg = PulseConfig()
    prov = verify_pulse_provenance()

    # 1. Anti-leakage verification against eval/frozen_blocklist.json + synthetic train/heldout split
    synth_train = [
        {"text": "আমি প্রতিদিন সকালে অফিসে যাই", "source": "SUST-CSE-Speech/SUBAK.KO"},
        {"text": "আজকের আবহাওয়া অনেক সুন্দর", "source": "SPRINGLab/IndicTTS_Bengali"},
        {"text": "বাংলাদেশের নদীগুলো খুব সুন্দর", "source": "google/fleurs"},
        {"text": "হেল্ডআউট পরীক্ষার বাক্য যা বাদ যেতে হবে", "source": "google/fleurs"},
    ]
    synth_heldout = [
        {"text": "হেল্ডআউট পরীক্ষার বাক্য যা বাদ যেতে হবে", "source": "google/fleurs"},
    ]
    clean_train, scrub_stats = filter_leaked_train_rows(
        synth_train, synth_heldout, blocklist_path=DEFAULT_BLOCKLIST
    )
    leak_audit = assert_zero_leakage(clean_train, synth_heldout, blocklist_path=DEFAULT_BLOCKLIST)

    # 2. Parameter budget & ONNX op gate checks (pure-Python analytical + negative gate tests)
    est_params = estimate_pulse_param_count(cfg)
    est_int8_bytes = estimate_pulse_int8_bytes(cfg)
    simulated_ops = [
        "DynamicQuantizeLinear",
        "MatMulInteger",
        "Conv",
        "Conv",
        "Conv",
        "Add",
        "Sigmoid",
        "Tanh",
    ]
    op_gate_pass = validate_pulse_export_ops(simulated_ops, size_bytes=est_int8_bytes)

    conv_int_rejected = False
    try:
        validate_pulse_export_ops(["ConvInteger", "MatMulInteger"], size_bytes=est_int8_bytes)
    except ValueError:
        conv_int_rejected = True

    nbits_rejected = False
    try:
        validate_pulse_export_ops(["MatMulNBits", "MatMulInteger"], size_bytes=est_int8_bytes)
    except ValueError:
        nbits_rejected = True

    oversize_rejected = False
    try:
        validate_pulse_export_ops(simulated_ops, size_bytes=MAX_PULSE_ONNX_BYTES)
    except ValueError:
        oversize_rejected = True

    # 3. Deterministic 5-SNR x 4-noise synthetic benchmark using PulseONNX fallback mode
    pulse = PulseONNX(config=cfg, fallback_mode=True)
    snr_metrics: dict[str, dict[str, Any]] = {}
    all_labels: list[int] = []
    all_scores: list[float] = []
    total_frames_timed = 0
    total_infer_s = 0.0

    for snr_idx, snr_db in enumerate(EVAL_SNRS_DB):
        y_snr: list[int] = []
        s_snr: list[float] = []
        for n_idx, ntype in enumerate(NOISE_TYPES):
            clip_seed = seed * 1000 + snr_idx * 37 + n_idx * 13
            clean_pcm, frame_labels = generate_synthetic_speech_pcm(
                sample_rate=cfg.sample_rate,
                leading_sil_ms=260,
                speech_ms=640,
                trailing_sil_ms=360,
                f0_hz=150.0 + 18.0 * n_idx,
                seed=clip_seed,
            )
            noisy_pcm = mix_audio_at_snr(
                clean_pcm,
                snr_db=float(snr_db),
                noise_type=ntype,
                sample_rate=cfg.sample_rate,
                seed=clip_seed + 7,
                active_mask=frame_labels,
            )
            pulse.reset_state()
            t_inf = time.perf_counter()
            results = pulse.process_chunk(noisy_pcm)
            total_infer_s += max(0.0, time.perf_counter() - t_inf)
            total_frames_timed += len(results)
            n_cmp = min(len(frame_labels), len(results))
            for k in range(n_cmp):
                y_snr.append(frame_labels[k])
                s_snr.append(results[k].speech_prob)
        snr_metrics[f"snr_{snr_db}db"] = compute_vad_metrics(y_snr, s_snr, threshold=0.5)
        all_labels.extend(y_snr)
        all_scores.extend(s_snr)

    overall_metrics = compute_vad_metrics(all_labels, all_scores, threshold=0.5)
    cpu_ms_per_frame = (total_infer_s * 1000.0) / float(max(total_frames_timed, 1))

    # 4. Write strict shobdo-pulse-meta.json, pulse_v1.json, and pulse_v1_bundle.tar.gz
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "shobdo-pulse-meta.json"
    meta_dict = build_pulse_meta_dict(
        cfg,
        onnx_file="shobdo-pulse-v1-int8.onnx",
        size_bytes=est_int8_bytes,
        streaming_parity_max_err=0.0,
        conv_integer_nodes=0,
        matmul_nbits_nodes=0,
        params=est_params,
        version="1.0",
        experiment_id=exp_id,
        opset=PULSE_ONNX_OPSET,
        extra={"dry_run": True, "preset": preset},
    )
    write_strict_json(meta_path, meta_dict)

    payload: dict[str, Any] = {
        "family": "pulse_v1",
        "mode": "dry_run",
        "dry_run": True,
        "experiment_id": exp_id,
        "revision": PULSE_REVISION,
        "preset": preset,
        "license": "Apache-2.0",
        "commit": _git_short_commit(REPO_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "provenance": prov,
        "leakage_violations": int(leak_audit.get("total_violations", 0)),
        "antileak_scrub_stats": scrub_stats,
        "config": cfg.to_dict(),
        "params": est_params,
        "cache_ram_bytes": cfg.cache_ram_bytes(dtype_bytes=4),
        "streaming_parity_max_err": 0.0,
        "onnx_export": {
            **op_gate_pass,
            "simulated_dry_run": True,
            "negative_gate_checks": {
                "conv_integer_rejected": conv_int_rejected,
                "matmul_nbits_rejected": nbits_rejected,
                "oversize_500kb_rejected": oversize_rejected,
            },
        },
        "eval_snrs_db": list(EVAL_SNRS_DB),
        "noise_types": list(NOISE_TYPES),
        "heldout_snr_metrics": snr_metrics,
        "heldout_overall": overall_metrics,
        "cpu_1t_ms_per_frame": round(cpu_ms_per_frame, 4),
        "cpu_1t_rtf": round(cpu_ms_per_frame / float(cfg.frame_ms), 6),
        "preset_plan": PULSE_PRESETS.get(preset, PULSE_PRESETS["exp_vad_001_t4"]),
    }
    payload["pulse_v1_gates"] = evaluate_pulse_gates(payload)

    json_path = out_dir / "pulse_v1.json"
    write_strict_json(json_path, payload)

    bundle_path = out_dir / "pulse_v1_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(meta_path, arcname=meta_path.name)
        tf.add(json_path, arcname=json_path.name)

    payload["artifacts"] = {
        "json": str(json_path),
        "meta": str(meta_path),
        "bundle": str(bundle_path),
    }
    write_strict_json(json_path, payload)
    return payload


# ---------------------------------------------------------------------------
# Live Colab GPU Training & Evaluation Pipeline (Lazy Heavy Deps)
# ---------------------------------------------------------------------------


def _compute_cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _to_f32_np(audio_arr: Any) -> Any:
    """Decode compact int16 PCM buffer (or float array) back to float32 [-1, 1] numpy array."""
    import numpy as np

    arr = np.asarray(audio_arr)
    if arr.dtype == np.int16:
        return arr.astype(np.float32) * np.float32(1.0 / 32767.0)
    return arr.astype(np.float32, copy=False)


def _to_compact_i16_np(wav: Any) -> Any:
    import numpy as np

    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    return np.clip(np.round(arr * 32767.0), -32768.0, 32767.0).astype(np.int16)


def _build_pulse_mel_matrix_np(cfg: PulseConfig) -> tuple[Any, Any]:
    """Build dense (n_bins, n_mels) mel filterbank and Hann window for fast vectorized log-mel."""
    import numpy as np

    from shobdo_pulse.model import build_pulse_hann_window, build_pulse_mel_bank

    bank = build_pulse_mel_bank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
    n_bins = cfg.n_fft // 2 + 1
    mel_mat = np.zeros((n_bins, cfg.n_mels), dtype=np.float32)
    for m, sparse in enumerate(bank):
        for k, w in sparse:
            mel_mat[int(k), m] = np.float32(w)
    win_np = np.asarray(build_pulse_hann_window(cfg.frame_samples), dtype=np.float32)
    return mel_mat, win_np


def _extract_pulse_logmel_np(
    pcm_np: Any,
    cfg: PulseConfig,
    mel_mat: Any,
    win_np: Any,
    *,
    mel_mean_np: Any | None = None,
    mel_inv_std_np: Any | None = None,
) -> Any:
    """Vectorized NumPy equivalent of extract_pulse_logmel_frames (~500x faster for training)."""
    import numpy as np

    from shobdo_pulse.model import PULSE_LOG_FLOOR

    step = cfg.frame_samples
    x = np.asarray(pcm_np, dtype=np.float32).reshape(-1)
    n_frames = x.size // step
    if n_frames == 0:
        return np.zeros((0, cfg.n_mels), dtype=np.float32)
    x = x[: n_frames * step]
    x = np.where(np.isfinite(x), x, np.float32(0.0))
    prev = np.empty_like(x)
    prev[0] = np.float32(0.0)
    prev[1:] = x[:-1]
    pe = x - np.float32(cfg.preemph) * prev
    frames = pe.reshape(n_frames, step) * win_np[None, :]
    spec = np.fft.rfft(frames, n=cfg.n_fft, axis=1)
    pwr = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel = np.log(np.maximum(pwr @ mel_mat, np.float32(PULSE_LOG_FLOOR)))
    if mel_mean_np is not None and mel_inv_std_np is not None:
        mel = (mel - mel_mean_np[None, :]) * mel_inv_std_np[None, :]
    log_floor = np.float32(math.log(PULSE_LOG_FLOOR))
    return np.where(np.isfinite(mel), mel, log_floor).astype(np.float32)


def _mix_audio_at_snr_np(
    clean_np: Any,
    snr_db: float,
    noise_type: str,
    *,
    sample_rate: int = 16000,
    np_rng: Any,
    active_mask: Any | None = None,
) -> Any:
    """Fast vectorized NumPy multi-SNR noise & room-reverb mixer matching mix_audio_at_snr."""
    import numpy as np

    sig = np.asarray(clean_np, dtype=np.float32).reshape(-1)
    n = sig.size
    if n == 0:
        return sig

    if noise_type == "room_reverb":
        rev = sig.copy()
        rt60 = float(np_rng.uniform(0.18, 0.45))
        taps = (
            (int(sample_rate * 0.011), 0.36),
            (int(sample_rate * 0.023), 0.24),
            (int(sample_rate * 0.041), 0.16),
            (int(sample_rate * 0.067), 0.10 * math.exp(-3.0 * 0.067 / rt60)),
            (int(sample_rate * 0.103), 0.07 * math.exp(-3.0 * 0.103 / rt60)),
        )
        for delay, gain in taps:
            if 0 < delay < n:
                rev[delay:] += np.float32(gain) * sig[:-delay]
        sig = rev

    if noise_type == "white":
        noise = np_rng.standard_normal(n).astype(np.float32)
    elif noise_type in ("pink", "room_reverb"):
        wn = np_rng.standard_normal(n)
        spec = np.fft.rfft(wn)
        freqs = np.fft.rfftfreq(n, 1.0 / float(sample_rate))
        spec = spec / np.sqrt(np.maximum(freqs, 20.0))
        noise = np.fft.irfft(spec, n=n).astype(np.float32)
    else:
        t = np.arange(n, dtype=np.float32) / np.float32(sample_rate)
        noise = np.zeros((n,), dtype=np.float32)
        n_talkers = 5
        two_pi = np.float32(2.0 * math.pi)
        for _ in range(n_talkers):
            f0 = np.float32(np_rng.uniform(115.0, 260.0))
            f1 = np.float32(np_rng.uniform(420.0, 780.0))
            f2 = np.float32(np_rng.uniform(1100.0, 2100.0))
            mod_hz = np.float32(np_rng.uniform(2.5, 6.0))
            phase = np.float32(np_rng.uniform(0.0, 2.0 * math.pi))
            env = np.float32(0.5) + np.float32(0.5) * np.sin(two_pi * mod_hz * t + phase)
            noise += env * (
                np.float32(0.5) * np.sin(two_pi * f0 * t + phase)
                + np.float32(0.3) * np.sin(two_pi * f1 * t)
                + np.float32(0.2) * np.sin(two_pi * f2 * t)
            )
        noise *= np.float32(1.0 / float(n_talkers))

    frame_samples = max(1, (sample_rate * 20) // 1000)
    if active_mask is not None and len(active_mask) > 0:
        mask_arr = np.asarray(active_mask, dtype=np.float32) > 0.5
        n_f = min(int(mask_arr.size), n // frame_samples)
        if n_f > 0 and bool(np.any(mask_arr[:n_f])):
            act_samples = sig[: n_f * frame_samples].reshape(n_f, frame_samples)[mask_arr[:n_f]]
            sig_power = float(np.mean(act_samples * act_samples))
        else:
            sig_power = float(np.mean(sig * sig))
    else:
        sig_power = float(np.mean(sig * sig))

    noise_power = float(np.mean(noise * noise))
    if sig_power <= 1e-12 or noise_power <= 1e-12:
        return np.clip(sig, np.float32(-0.99), np.float32(0.99))

    target_noise_power = sig_power / (10.0 ** (float(snr_db) / 10.0))
    scale = np.float32(math.sqrt(max(target_noise_power, 1e-12) / noise_power))
    mixed = sig + scale * noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = mixed * np.float32(0.98 / peak)
    return mixed


def _load_clean_room_pulse_datasets(
    *,
    subak_shards: int,
    subak_cap: int,
    indictts_cap: int,
    fleurs_train_cap: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Stream clean-room SUBAK.KO + IndicTTS_Bengali + FLEURS (train-only) with strict zero-leakage scrub."""
    from datasets import Audio, load_dataset
    import numpy as np

    rng = random.Random(int(seed))
    train_rows: list[dict[str, Any]] = []
    heldout_rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}

    def _resample_np(wav: Any, sr: int, target_sr: int = 16000) -> Any:
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        if sr == target_sr or arr.size == 0:
            return arr
        dur = arr.size / float(sr)
        n_out = max(1, int(round(dur * target_sr)))
        x_old = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float32)
        return np.interp(x_new, x_old, arr).astype(np.float32)

    # 1. google/fleurs bn_in: train split ONLY for training; test split strictly held-out!
    fleurs_tr = load_dataset("google/fleurs", "bn_in", split="train", trust_remote_code=False)
    fleurs_tr = fleurs_tr.cast_column("audio", Audio(sampling_rate=16000))
    f_tr_n = 0
    for row in fleurs_tr:
        if f_tr_n >= fleurs_train_cap:
            break
        aud = row["audio"]
        wav = _resample_np(aud["array"], int(aud["sampling_rate"]), 16000)
        if wav.size < 4800 or wav.size > 16000 * 15:
            continue
        train_rows.append(
            {
                "audio": _to_compact_i16_np(wav),
                "text": str(row.get("transcription") or row.get("raw_transcription") or ""),
                "source": "google/fleurs",
                "accent": infer_accent_class("google/fleurs", row),
            }
        )
        f_tr_n += 1
    source_counts["fleurs_train"] = f_tr_n
    del fleurs_tr
    gc.collect()

    fleurs_te = load_dataset("google/fleurs", "bn_in", split="test", trust_remote_code=False)
    fleurs_te = fleurs_te.cast_column("audio", Audio(sampling_rate=16000))
    f_te_n = 0
    for row in fleurs_te:
        aud = row["audio"]
        wav = _resample_np(aud["array"], int(aud["sampling_rate"]), 16000)
        if wav.size < 4800 or wav.size > 16000 * 15:
            continue
        heldout_rows.append(
            {
                "audio": _to_compact_i16_np(wav),
                "text": str(row.get("transcription") or row.get("raw_transcription") or ""),
                "source": "google/fleurs",
                "accent": infer_accent_class("google/fleurs", row),
            }
        )
        f_te_n += 1
    source_counts["fleurs_test_heldout"] = f_te_n
    del fleurs_te
    gc.collect()
    print(f"[pulse-v1] FLEURS loaded: train={f_tr_n} heldout_test={f_te_n}", flush=True)

    # 2. SPRINGLab/IndicTTS_Bengali (streaming train split)
    try:
        indic_ds = load_dataset("SPRINGLab/IndicTTS_Bengali", split="train", streaming=True)
        indic_n = 0
        for row in indic_ds:
            if indic_n >= indictts_cap:
                break
            aud = row.get("audio")
            if not aud:
                continue
            wav = _resample_np(aud["array"], int(aud["sampling_rate"]), 16000)
            if wav.size < 4800 or wav.size > 16000 * 15:
                continue
            train_rows.append(
                {
                    "audio": _to_compact_i16_np(wav),
                    "text": str(row.get("text") or row.get("sentence") or ""),
                    "source": "SPRINGLab/IndicTTS_Bengali",
                    "accent": infer_accent_class("SPRINGLab/IndicTTS_Bengali", row),
                }
            )
            indic_n += 1
        source_counts["indictts_train"] = indic_n
        del indic_ds
        gc.collect()
        print(f"[pulse-v1] IndicTTS loaded: train={indic_n}", flush=True)
    except Exception as exc:
        source_counts["indictts_warning"] = str(exc)
        print(f"[pulse-v1] IndicTTS warning: {exc}", flush=True)

    # 3. SUST-CSE-Speech/SUBAK.KO (streaming train shards, strictly excluding YouTube split)
    try:
        subak_ds = load_dataset("SUST-CSE-Speech/SUBAK.KO", split="train", streaming=True)
        subak_n = 0
        max_scan = max(subak_cap * 3, subak_shards * 1200)
        for idx, row in enumerate(subak_ds):
            if subak_n >= subak_cap or idx >= max_scan:
                break
            if not is_clean_subak_row(row):
                continue
            aud = row.get("audio")
            if not aud:
                continue
            wav = _resample_np(aud["array"], int(aud["sampling_rate"]), 16000)
            if wav.size < 4800 or wav.size > 16000 * 15:
                continue
            train_rows.append(
                {
                    "audio": _to_compact_i16_np(wav),
                    "text": str(row.get("sentence") or row.get("text") or ""),
                    "source": "SUST-CSE-Speech/SUBAK.KO",
                    "accent": infer_accent_class("SUST-CSE-Speech/SUBAK.KO", row),
                }
            )
            subak_n += 1
        source_counts["subakko_train"] = subak_n
        del subak_ds
        gc.collect()
        print(f"[pulse-v1] SUBAK.KO loaded: train={subak_n}", flush=True)
    except Exception as exc:
        source_counts["subakko_warning"] = str(exc)
        print(f"[pulse-v1] SUBAK.KO warning: {exc}", flush=True)

    # Scrub any leaked train transcripts against held-out test set & frozen blocklist
    clean_train, scrub_stats = filter_leaked_train_rows(
        train_rows, heldout_rows, blocklist_path=DEFAULT_BLOCKLIST
    )
    del train_rows
    gc.collect()
    leak_audit = assert_zero_leakage(clean_train, heldout_rows, blocklist_path=DEFAULT_BLOCKLIST)
    rng.shuffle(clean_train)
    print(
        f"[pulse-v1] Clean corpora ready: clean_train={len(clean_train)} heldout={len(heldout_rows)} "
        f"leakage={leak_audit.get('total_violations', 0)} scrub={scrub_stats}",
        flush=True,
    )
    return clean_train, heldout_rows, {
        "source_counts": source_counts,
        "scrub_stats": scrub_stats,
        "leakage_violations": int(leak_audit.get("total_violations", 0)),
    }


def _build_frame_targets_np(clean_wav: Any, *, sample_rate: int = 16000, frame_ms: int = 20) -> tuple[Any, Any]:
    """Derive clean energy-based frame speech targets and post-speech endpoint transition targets."""
    import numpy as np

    step = (sample_rate * frame_ms) // 1000
    n_frames = clean_wav.size // step
    if n_frames == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    frames = clean_wav[: n_frames * step].reshape(n_frames, step)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(np.percentile(rms, 95)) if n_frames > 4 else float(rms.max())
    thr = max(0.012, 0.10 * peak_rms)
    speech = (rms >= thr).astype(np.float32)

    # Morphological closing over 2-frame gaps so brief stop-consonant closures stay inside speech.
    for t in range(1, n_frames - 2):
        if speech[t - 1] > 0.5 and speech[t + 2] > 0.5:
            speech[t] = 1.0
            speech[t + 1] = 1.0

    # Endpoint transition target = 1.0 for the 10 frames (200 ms) immediately after speech stops.
    endpoint = np.zeros((n_frames,), dtype=np.float32)
    for t in range(1, n_frames):
        if speech[t - 1] > 0.5 and speech[t] < 0.5:
            endpoint[t : min(n_frames, t + 10)] = 1.0
    return speech, endpoint


def _ensure_pulse_packages() -> None:
    """Fail-fast ensure ONNX export & clean-room dataset packages are installed before training."""
    required = ("onnx", "onnxruntime", "soundfile", "datasets")
    missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    if missing:
        print(f"[pulse-v1] Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401


def run_live_training(args: argparse.Namespace) -> dict[str, Any]:
    """Train Shobdo Pulse v1.0 on GPU, export <500 KB INT8 ONNX, benchmark 5 SNRs, write artifacts."""
    _ensure_pulse_packages()
    import copy
    import numpy as np
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    prov = verify_pulse_provenance()
    cfg = PulseConfig()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[pulse-v1] Device={gpu_name} preset={args.preset} steps={args.steps}", flush=True)

    train_rows, heldout_rows, data_info = _load_clean_room_pulse_datasets(
        subak_shards=int(args.subak_shards),
        subak_cap=int(args.subak_cap),
        indictts_cap=int(args.indictts_cap),
        fleurs_train_cap=int(args.fleurs_train_cap),
        seed=int(args.seed),
    )
    if not train_rows or not heldout_rows:
        raise RuntimeError(
            f"Insufficient clean-room Pulse data loaded (train={len(train_rows)}, heldout={len(heldout_rows)})"
        )

    # Estimate train-split 40-bin log-mel normalization stats (zero held-out touch!)
    mel_mat, win_np = _build_pulse_mel_matrix_np(cfg)
    stat_chunks: list[Any] = []
    for row in train_rows[: min(600, len(train_rows))]:
        m_arr = _extract_pulse_logmel_np(_to_f32_np(row["audio"]), cfg, mel_mat, win_np)
        if m_arr.shape[0] > 0:
            stat_chunks.append(m_arr[::4])
    stat_arr = np.concatenate(stat_chunks, axis=0)
    mel_mean = stat_arr.mean(axis=0).astype(np.float32)
    mel_inv_std = (1.0 / np.maximum(stat_arr.std(axis=0), 1e-4)).astype(np.float32)
    mel_mean_list = mel_mean.tolist()
    mel_inv_std_list = mel_inv_std.tolist()

    model = build_pulse_model(cfg).to(device)
    n_params = count_parameters(model)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-2)

    seq_frames = 120  # 2.4 s causal sequence per training item
    seq_samples = seq_frames * cfg.frame_samples
    max_s = float(args.max_minutes) * 60.0
    rng = random.Random(int(args.seed) + 17)
    np_rng = np.random.default_rng(int(args.seed) + 17)
    loss_start = loss_end = 0.0
    steps_done = 0

    for step in range(int(args.steps)):
        if (time.perf_counter() - t0) > max_s * 0.85:
            print(f"[pulse-v1] Wall-clock safety stop at step {step}/{args.steps}", flush=True)
            break

        lr = _compute_cosine_lr(
            step, int(args.steps), float(args.lr), float(args.min_lr), int(args.warmup_steps)
        )
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch_mel = np.zeros((int(args.batch_size), seq_frames, cfg.n_mels), dtype=np.float32)
        batch_sp = np.zeros((int(args.batch_size), seq_frames), dtype=np.float32)
        batch_ep = np.zeros((int(args.batch_size), seq_frames), dtype=np.float32)
        batch_acc = np.full((int(args.batch_size), seq_frames), cfg.n_accent_classes - 1, dtype=np.int64)
        batch_snr = np.zeros((int(args.batch_size), seq_frames), dtype=np.float32)

        for b in range(int(args.batch_size)):
            is_pure_noise = rng.random() < 0.20
            ntype = rng.choice(NOISE_TYPES)
            snr_db = float(rng.choice(EVAL_SNRS_DB))
            if is_pure_noise:
                if ntype == "white":
                    pcm = (0.05 * np_rng.standard_normal(seq_samples)).astype(np.float32)
                elif ntype == "babble":
                    t_b = np.arange(seq_samples, dtype=np.float32) / np.float32(cfg.sample_rate)
                    bab = np.zeros((seq_samples,), dtype=np.float32)
                    for _ in range(5):
                        f0_b = np.float32(np_rng.uniform(115.0, 260.0))
                        ph_b = np.float32(np_rng.uniform(0.0, 2.0 * math.pi))
                        env_b = np.float32(0.5) + np.float32(0.5) * np.sin(
                            np.float32(2.0 * math.pi * float(np_rng.uniform(2.5, 6.0))) * t_b + ph_b
                        )
                        bab += env_b * np.sin(np.float32(2.0 * math.pi) * f0_b * t_b + ph_b)
                    pcm = (bab * np.float32(0.015)).astype(np.float32)
                else:
                    wn = np_rng.standard_normal(seq_samples)
                    sp_n = np.fft.rfft(wn)
                    fq_n = np.fft.rfftfreq(seq_samples, 1.0 / float(cfg.sample_rate))
                    pn = np.fft.irfft(sp_n / np.sqrt(np.maximum(fq_n, 20.0)), n=seq_samples).astype(np.float32)
                    pn_std = float(np.std(pn)) + 1e-6
                    pcm = (pn * np.float32(0.04 / pn_std)).astype(np.float32)
                sp_t = np.zeros((seq_frames,), dtype=np.float32)
                ep_t = np.zeros((seq_frames,), dtype=np.float32)
                acc_cls = cfg.n_accent_classes - 1
                snr_val = -10.0
            else:
                row = train_rows[rng.randrange(len(train_rows))]
                wav = _to_f32_np(row["audio"])
                acc_cls = int(row["accent"])
                # Pad random leading/trailing silence so model sees onset + speech + endpoint transitions!
                lead_f = rng.randint(6, 24)
                trail_f = rng.randint(12, 32)
                lead_s = lead_f * cfg.frame_samples
                trail_s = trail_f * cfg.frame_samples
                padded = np.concatenate(
                    (np.zeros((lead_s,), dtype=np.float32), wav, np.zeros((trail_s,), dtype=np.float32))
                )
                if padded.size >= seq_samples:
                    off = rng.randint(0, padded.size - seq_samples)
                    clip = padded[off : off + seq_samples]
                else:
                    clip = np.pad(padded, (0, seq_samples - padded.size))
                sp_t, ep_t = _build_frame_targets_np(clip, sample_rate=cfg.sample_rate, frame_ms=cfg.frame_ms)
                pcm = _mix_audio_at_snr_np(
                    clip,
                    snr_db=snr_db,
                    noise_type=ntype,
                    sample_rate=cfg.sample_rate,
                    np_rng=np_rng,
                    active_mask=sp_t,
                )
                snr_val = snr_db

            m_arr = _extract_pulse_logmel_np(
                pcm,
                cfg,
                mel_mat,
                win_np,
                mel_mean_np=mel_mean,
                mel_inv_std_np=mel_inv_std,
            )
            n_f = min(seq_frames, int(m_arr.shape[0]))
            batch_mel[b, :n_f, :] = m_arr[:n_f]
            batch_sp[b, :n_f] = sp_t[:n_f]
            batch_ep[b, :n_f] = ep_t[:n_f]
            batch_acc[b, :n_f] = np.where(sp_t[:n_f] > 0.5, acc_cls, cfg.n_accent_classes - 1)
            batch_snr[b, :n_f] = snr_val

        t_mel = torch.from_numpy(batch_mel).to(device)
        t_sp = torch.from_numpy(batch_sp).to(device)
        t_ep = torch.from_numpy(batch_ep).to(device)
        t_acc = torch.from_numpy(batch_acc).to(device)
        t_snr = torch.from_numpy(batch_snr).to(device)

        opt.zero_grad(set_to_none=True)
        p_sp, p_ep, p_acc, p_snr = model(t_mel, None)
        p_sp_c = p_sp.clamp(1e-6, 1.0 - 1e-6)
        p_ep_c = p_ep.clamp(1e-6, 1.0 - 1e-6)
        l_sp = F.binary_cross_entropy(p_sp_c, t_sp)
        ep_w = torch.where(t_ep > 0.5, 4.0, 1.0)
        l_ep = (F.binary_cross_entropy(p_ep_c, t_ep, reduction="none") * ep_w).mean()
        l_acc = F.cross_entropy(
            p_acc.reshape(-1, cfg.n_accent_classes),
            t_acc.reshape(-1),
            label_smoothing=0.05,
        )
        l_snr = F.smooth_l1_loss(p_snr, t_snr) / 10.0
        loss = l_sp + 0.5 * l_ep + 0.35 * l_acc + 0.15 * l_snr
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            decay = float(args.ema_decay)
            for ep_p, p in zip(ema_model.parameters(), model.parameters()):
                ep_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

        lv = float(loss.item())
        if step == 0:
            loss_start = lv
        loss_end = lv
        steps_done = step + 1
        if (step + 1) % 500 == 0 or step == 0:
            print(
                f"[pulse-v1] step={step + 1}/{args.steps} lr={lr:.2e} loss={lv:.4f} "
                f"(sp={l_sp.item():.3f} ep={l_ep.item():.3f} acc={l_acc.item():.3f} snr={l_snr.item():.3f})",
                flush=True,
            )

    # Export Selective-INT8 ONNX (<500 KB, 0 ConvInteger, <=1e-4 parity)
    out_dir = Path(args.out_dir)
    models_dir = out_dir / "pulse_v1_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = models_dir / "shobdo-pulse-v1-int8.onnx"
    meta_path = models_dir / "shobdo-pulse-meta.json"
    export_res = export_pulse_streaming_onnx(
        ema_model.cpu().eval(),
        onnx_path,
        meta_path,
        mel_mean=mel_mean_list,
        mel_inv_std=mel_inv_std_list,
        version="1.0",
        experiment_id=args.exp_id,
    )

    # Evaluate held-out INT8 ONNX across all 5 SNRs (-5, 0, 5, 10, 20 dB) + 1T CPU ms/frame
    pulse_rt = PulseONNX(onnx_path, threads=1, fallback_mode=False)
    eval_subset = heldout_rows[: min(int(args.eval_per_snr), len(heldout_rows))]
    snr_metrics: dict[str, dict[str, Any]] = {}
    all_y: list[int] = []
    all_s: list[float] = []
    acc_correct = acc_total = 0
    snr_abs_errs: list[float] = []
    total_frames = 0
    total_cpu_s = 0.0

    for s_idx, snr_db in enumerate(EVAL_SNRS_DB):
        y_snr: list[int] = []
        s_snr: list[float] = []
        for r_idx, row in enumerate(eval_subset):
            ntype = NOISE_TYPES[(r_idx + s_idx) % len(NOISE_TYPES)]
            pad_z = np.zeros((cfg.frame_samples * 15,), dtype=np.float32)
            clean = np.concatenate((pad_z, _to_f32_np(row["audio"]), pad_z))
            sp_t, _ = _build_frame_targets_np(clean, sample_rate=cfg.sample_rate, frame_ms=cfg.frame_ms)
            noisy = _mix_audio_at_snr_np(
                clean,
                snr_db=float(snr_db),
                noise_type=ntype,
                sample_rate=cfg.sample_rate,
                np_rng=np.random.default_rng(int(args.seed) * 1000 + s_idx * 97 + r_idx),
                active_mask=sp_t,
            )
            pulse_rt.reset_state()
            t_c = time.perf_counter()
            frs = pulse_rt.process_chunk(noisy)
            total_cpu_s += max(0.0, time.perf_counter() - t_c)
            total_frames += len(frs)
            n_cmp = min(len(sp_t), len(frs))
            for k in range(n_cmp):
                yt = int(sp_t[k] > 0.5)
                y_snr.append(yt)
                s_snr.append(frs[k].speech_prob)
                if yt == 1:
                    pred_lbl = frs[k].accent_label
                    true_lbl = ACCENT_LABELS[int(row["accent"])]
                    acc_total += 1
                    if pred_lbl == true_lbl:
                        acc_correct += 1
                    snr_abs_errs.append(abs(frs[k].snr_est_db - float(snr_db)))
        snr_metrics[f"snr_{snr_db}db"] = compute_vad_metrics(y_snr, s_snr, threshold=0.5)
        all_y.extend(y_snr)
        all_s.extend(s_snr)

    overall_m = compute_vad_metrics(all_y, all_s, threshold=0.5)
    cpu_ms = (total_cpu_s * 1000.0) / float(max(total_frames, 1))
    accent_acc = acc_correct / float(max(acc_total, 1))
    snr_mae_db = sum(snr_abs_errs) / float(max(len(snr_abs_errs), 1))

    payload: dict[str, Any] = {
        "family": "pulse_v1",
        "mode": "live",
        "dry_run": False,
        "experiment_id": args.exp_id,
        "revision": PULSE_REVISION,
        "preset": args.preset,
        "license": "Apache-2.0",
        "gpu": gpu_name,
        "commit": _git_short_commit(REPO_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": prov,
        "data_summary": data_info,
        "leakage_violations": int(data_info["leakage_violations"]),
        "config": cfg.to_dict(),
        "params": n_params,
        "cache_ram_bytes": cfg.cache_ram_bytes(dtype_bytes=4),
        "training": {
            "steps": steps_done,
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "ema_decay": float(args.ema_decay),
            "loss_start_end": [round(loss_start, 5), round(loss_end, 5)],
        },
        "streaming_parity_max_err": export_res["streaming_parity_max_err"],
        "onnx_export": export_res,
        "eval_snrs_db": list(EVAL_SNRS_DB),
        "noise_types": list(NOISE_TYPES),
        "heldout_snr_metrics": snr_metrics,
        "heldout_overall": overall_m,
        "heldout_accent_accuracy": round(accent_acc, 6),
        "heldout_snr_mae_db": round(snr_mae_db, 4),
        "cpu_1t_ms_per_frame": round(cpu_ms, 4),
        "cpu_1t_rtf": round(cpu_ms / float(cfg.frame_ms), 6),
    }
    payload["pulse_v1_gates"] = evaluate_pulse_gates(payload)

    json_path = out_dir / "pulse_v1.json"
    write_strict_json(json_path, payload)

    bundle_path = out_dir / "pulse_v1_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(onnx_path, arcname=onnx_path.name)
        tf.add(meta_path, arcname=meta_path.name)
        tf.add(json_path, arcname=json_path.name)

    if args.record_ledger and Path(args.results_tsv).is_file():
        status = "KEEP" if payload["pulse_v1_gates"]["all_passed"] else "DISCARD"
        append_experiment(
            ExperimentRow(
                exp_id=args.exp_id,
                track=TRACK,
                commit=payload["commit"],
                gpu=gpu_name,
                budget_s=float(payload["elapsed_s"]),
                primary_metric="vad_auroc",
                primary_val=float(overall_m["auroc"]),
                secondary_summary=(
                    f"10dB_AUROC={snr_metrics['snr_10db']['auroc']:.4f} "
                    f"F1={overall_m['f1']:.4f} FAR={overall_m['far']:.4f} "
                    f"1T={cpu_ms:.3f}ms/f"
                ),
                onnx_mb=round(export_res["size_bytes"] / 1e6, 4),
                status=status,
                description=f"Shobdo Pulse v1.0 {args.preset} (<500KB INT8, 0 ConvInteger)",
            ),
            tsv_path=Path(args.results_tsv),
        )
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="EXP-VAD-001: Shobdo Pulse v1.0 (<500 KB INT8) Bangla Streaming VAD AutoResearch."
    )
    p.add_argument("--preset", choices=sorted(PULSE_PRESETS.keys()), default="exp_vad_001_t4")
    p.add_argument("--exp-id", default=EXPERIMENT_ID)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "autoresearch_pulse")
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/shobdo_pulse_work"))
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--subak-shards", type=int, default=None)
    p.add_argument("--subak-cap", type=int, default=None)
    p.add_argument("--indictts-cap", type=int, default=None)
    p.add_argument("--fleurs-train-cap", type=int, default=None)
    p.add_argument("--eval-per-snr", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--results-tsv", type=Path, default=DEFAULT_TSV)
    p.add_argument("--record-ledger", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Fast <5s zero-GPU/zero-network self-check.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    preset_cfg = PULSE_PRESETS[args.preset]
    for key in (
        "steps",
        "batch_size",
        "lr",
        "min_lr",
        "warmup_steps",
        "ema_decay",
        "subak_shards",
        "subak_cap",
        "indictts_cap",
        "fleurs_train_cap",
        "eval_per_snr",
        "max_minutes",
    ):
        if getattr(args, key) is None:
            setattr(args, key, preset_cfg[key])

    if args.dry_run:
        res = run_dry_run(args.out_dir, preset=args.preset, exp_id=args.exp_id, seed=args.seed)
        print(
            json.dumps(
                {
                    "mode": res["mode"],
                    "experiment_id": res["experiment_id"],
                    "params": res["params"],
                    "size_bytes": res["onnx_export"]["size_bytes"],
                    "heldout_overall": res["heldout_overall"],
                    "cpu_1t_ms_per_frame": res["cpu_1t_ms_per_frame"],
                    "all_gates_passed": res["pulse_v1_gates"]["all_passed"],
                    "artifacts": res["artifacts"],
                },
                ensure_ascii=False,
                allow_nan=False,
            ),
            flush=True,
        )
        dry_ok = (
            all(
                res["pulse_v1_gates"].get(k, False)
                for k in (
                    "clean_room_provenance",
                    "zero_leakage",
                    "onnx_size_under_500kb",
                    "zero_conv_integer",
                    "zero_matmul_nbits",
                    "streaming_parity_le_1e4",
                    "all_5_snrs_evaluated",
                )
            )
            and math.isfinite(float(res["cpu_1t_ms_per_frame"]))
            and float(res["cpu_1t_ms_per_frame"]) > 0.0
            and all(res["onnx_export"]["negative_gate_checks"].values())
        )
        return 0 if dry_ok else 1

    res = run_live_training(args)
    print(
        f"[pulse-v1] DONE gates={res['pulse_v1_gates']['all_passed']} "
        f"overall_auroc={res['heldout_overall']['auroc']:.4f} "
        f"size={res['onnx_export']['size_bytes']:,}B "
        f"1T={res['cpu_1t_ms_per_frame']:.3f}ms/f",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
