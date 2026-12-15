#!/usr/bin/env python3
"""EXP-STRESS-001: Multi-SNR Acoustic + Visual Stress & 4-Modality Roofline Benchmark.

Standalone clean-room benchmark runnable on Colab GPU OR local `/tmp/shobdo_eval_venv/bin/python`:
  1. Speech Multi-SNR Curve (Clean, 20 dB, 10 dB, 5 dB, 0 dB) under both white and
     speech-band-limited babble-like noise on held-out SUST-CSE-Speech/SUBAK.KO (N=80 default),
     evaluating shipped Ear v1.4 (`shobdo-ear-fc22-int8.onnx`) across:
       - Greedy CTC
       - Beam-8 CTC
       - Beam-8 + clean-room KN3-LM v2 (`shobdo-ear-kn3-lm.json.gz`, 1.29 MB)
     quantifying exact KN3-LM rescue (pp CER & WER + 95% paired bootstrap CIs) on noisy speech.
  2. OCR Visual Stress Curve (Clean, Gaussian Blur sigma=1.2, Rotation +-5deg, Low-Contrast 0.45x,
     JPEG Q=25) on held-out printed/UI Bangla lines running shipped Read v2.2
     (`shobdo-read-rec-int8.onnx`).
  3. 4-Modality 1T/2T/4T CPU Latency & Memory Roofline across:
       - Voice v2 Lite & Voice v2 Pro
       - Sense v2 Encoder/Decoder Loop-4 + ACT Loop-3 & Loop-2 Early-Exit shards
       - Ear v1.4 320 ms streaming chunk
       - Read v2.2 DBNet-Lite Det (512x512) + SVTR-LCNet Rec (10 lines)

Fast `<5s` `--dry-run` mode validates exact SNR noise mixing (tolerance <= 0.25 dB for both
white and babble noise), all 5 image perturbations, metrics aggregation, and strict RFC-8259
finite JSON (`allow_nan=False`) output with zero third-party dependencies required.
"""

from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import statistics
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer as _cer_unit
from bench.metrics_core import edit_distance as _edit_distance
from bench.metrics_core import paired_bootstrap_ci
from bench.metrics_core import wer as _wer_unit
from shobdo_ear.vocab import normalize_transcript_nfc
from shobdo_read.vocab import normalize_ocr_nfc

EXPERIMENT_ID = "EXP-STRESS-001"
SCHEMA_VERSION = 1
DEFAULT_SEED = 20261215
DEFAULT_OUTPUT_FILENAME = "multimodal_robustness_v1.json"

SNR_LEVELS: tuple[tuple[str, float | None], ...] = (
    ("clean", None),
    ("20db", 20.0),
    ("10db", 10.0),
    ("5db", 5.0),
    ("0db", 0.0),
)
NOISE_TYPES: tuple[str, ...] = ("white", "babble")
OCR_STRESS_CONDITIONS: tuple[str, ...] = (
    "clean",
    "gaussian_blur_sigma1_2",
    "rotation_pm5deg",
    "low_contrast_0_45x",
    "jpeg_q25",
)
SNR_TOLERANCE_DB = 0.25

REQUIRED_PROVENANCE_IDS: tuple[str, ...] = (
    "SUST-CSE-Speech/SUBAK.KO",
    "aplycaebous/BanglaTLit",
    "zmsali/bangla-dialect-normalization",
    "rifathridoy/bengali-ocr-synthetic",
    "google-fonts/bengali-ofl-12",
)

DRY_RUN_BANGLA_REFS: tuple[str, ...] = (
    "বাংলাদেশের রাজধানী ঢাকা শহরে আজ সকালে হালকা বৃষ্টি হয়েছে",
    "আমি আজ দুপুরে বিশ্ববিদ্যালয়ে গিয়ে আমার বন্ধুর সাথে দেখা করব",
    "ডিজিটাল শিক্ষা ব্যবস্থায় বাংলা ভাষা প্রযুক্তির গুরুত্ব অপরিসীম",
    "সকালবেলা নদীর তীরে হাঁটতে খুব ভালো লাগে এবং মন শান্ত হয়",
    "অফিসের জরুরি মিটিং শেষে বিকেলে বাড়ি ফিরে বিশ্রাম নেব",
    "আন্তর্জাতিক মাতৃভাষা দিবসে শহিদ মিনারে ফুল দিয়ে শ্রদ্ধা জানানো হয়",
)

VOICE_ROOFLINE_PROBES: tuple[str, ...] = (
    "বাংলাদেশ দক্ষিণ এশিয়ার একটি সুন্দর ও সমৃদ্ধ দেশ।",
    "আমি আজ সকালে অফিসে গিয়ে গুরুত্বপূর্ণ মিটিংয়ে অংশ নেব।",
    "প্রযুক্তির উন্নয়নে বাংলা ভাষা এখন আরও সহজলভ্য হয়ে উঠেছে।",
)

SENSE_ROOFLINE_PROBES: tuple[tuple[str, str], ...] = (
    ("<bn>", "ami aj sokale dhaka jabo ebong office e meeting korbo"),
    ("<fix>", "আমি আজ সকালে বারি যাব এবং আকাস অনেক পরিস্কার।"),
    ("<dialect>", "মুই এউক্কা ভাল মানু হইতে চাই"),
    ("<roman>", "আমি বাংলায় গান গাই।"),
    ("<g2p>", "বিজ্ঞান ও শিক্ষা"),
    ("<punct>", "আমি কাল ঢাকা যাব তুমি কি যাবে"),
)


# ---------------------------------------------------------------------------
# Strict Finite JSON, Provenance, Memory & Percentile Helpers
# ---------------------------------------------------------------------------


def _all_finite(obj: Any) -> bool:
    """Return True iff every numeric leaf in obj is strictly finite."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return True
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and _all_finite(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return False


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    """Write RFC-8259 strict finite JSON (`allow_nan=False`)."""
    if not _all_finite(payload):
        raise ValueError("Refusing to serialize non-finite (NaN/Inf) value in telemetry JSON")
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(rendered, encoding="utf-8")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    k = (float(pct) / 100.0) * (len(xs) - 1)
    lo = int(math.floor(k))
    hi = min(len(xs) - 1, int(math.ceil(k)))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def get_process_rss_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using Linux /proc/self/status and resource."""
    peak_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        peak_mb = peak_kb / (1024.0 * 1024.0)
    else:
        peak_mb = peak_kb / 1024.0
    cur_mb = peak_mb
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        cur_mb = float(parts[1]) / 1024.0
                        break
        except OSError:
            pass
    return round(cur_mb, 2), round(peak_mb, 2)


def verify_stress_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify all datasets/fonts used by EXP-STRESS-001 against data/provenance_registry.json."""
    reg_path = repo_root / "data" / "provenance_registry.json"
    if not reg_path.is_file():
        raise FileNotFoundError(f"Missing provenance registry: {reg_path}")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    allowed = set(reg.get("allowed_spdx") or [])
    by_id = {e["id"]: e for e in (reg.get("entries") or [])}
    sources: dict[str, dict[str, Any]] = {}
    violations: list[str] = []
    for sid in REQUIRED_PROVENANCE_IDS:
        entry = by_id.get(sid)
        if entry is None:
            violations.append(f"Unregistered source: {sid}")
            continue
        spdx = str(entry.get("spdx") or "")
        if spdx not in allowed:
            violations.append(f"Disallowed SPDX {spdx!r} for {sid}")
        sources[sid] = {"kind": entry.get("kind"), "spdx": spdx, "distillation_ok": bool(entry.get("distillation_ok"))}
    if violations:
        raise RuntimeError("Provenance verification failed: " + "; ".join(violations))
    return {
        "registry_path": str(reg_path),
        "verified_count": len(sources),
        "violations": violations,
        "ok": True,
        "sources": sources,
    }


def parse_csv_ints(spec: str) -> list[int]:
    vals = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid positive int list: {spec!r}")
    return vals


def parse_tasks_arg(spec: str) -> list[str]:
    valid = ("speech", "ocr", "roofline")
    token = spec.strip().lower()
    if token == "all":
        return list(valid)
    parts = [p.strip().lower() for p in token.split(",") if p.strip()]
    unknown = [p for p in parts if p not in valid]
    if not parts or unknown:
        raise ValueError(f"Invalid --tasks {spec!r}; valid choices: all or subset of {valid}")
    return list(dict.fromkeys(parts))


# ---------------------------------------------------------------------------
# Deterministic Exact-SNR Noise Mixing (White + Speech-Band Babble, NumPy + Pure Python)
# ---------------------------------------------------------------------------


def _biquad_bandpass_pure(samples: list[float], sample_rate: int = 16000, f0_hz: float = 1200.0, q: float = 0.85) -> list[float]:
    if not samples:
        return []
    w0 = 2.0 * math.pi * f0_hz / float(sample_rate)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    nb0 = alpha / a0
    nb2 = -alpha / a0
    na1 = (-2.0 * cos_w0) / a0
    na2 = (1.0 - alpha) / a0

    out = [0.0] * len(samples)
    x1 = x2 = y1 = y2 = 0.0
    for i, x0 in enumerate(samples):
        y0 = nb0 * x0 + nb2 * x2 - na1 * y1 - na2 * y2
        out[i] = y0
        x2, x1 = x1, x0
        y2, y1 = y1, y0
    return out


def _generate_babble_pure(n: int, rng: random.Random, sample_rate: int = 16000) -> list[float]:
    """Generate 4-talker speech-band (300-3400 Hz) AM-modulated babble noise in pure Python."""
    if n <= 0:
        return []
    acc = [0.0] * n
    voice_specs = ((2.7, 0.0, 850.0), (3.5, 1.4, 1300.0), (4.3, 2.5, 1850.0), (5.2, 3.8, 1100.0))
    for mod_hz, phase, f0_hz in voice_specs:
        raw = [rng.gauss(0.0, 1.0) for _ in range(n)]
        band = _biquad_bandpass_pure(raw, sample_rate=sample_rate, f0_hz=f0_hz, q=0.85)
        w_mod = 2.0 * math.pi * mod_hz / float(sample_rate)
        for i in range(n):
            env = 0.55 + 0.45 * math.sin(w_mod * i + phase)
            acc[i] += env * band[i]
    return acc


def add_noise_at_exact_snr_db(
    wav: Any,
    snr_db: float | int | str | None,
    *,
    noise_type: str = "white",
    seed: int = DEFAULT_SEED,
    sample_rate: int = 16000,
) -> Any:
    """Inject deterministic white or speech-band babble noise at exact target SNR (dB).

    Supports both `numpy.ndarray` (fast vectorized FFT bandpass path) and pure-Python
    `list[float]` (zero NumPy dependency). Returns an unmodified copy when `snr_db` is
    `None` or `"clean"`.
    """
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"Unsupported noise_type {noise_type!r}; expected one of {NOISE_TYPES}")

    is_clean = snr_db is None or (isinstance(snr_db, str) and snr_db.strip().lower() == "clean")
    target_snr = math.inf if is_clean else float(snr_db)  # type: ignore[arg-type]
    if not is_clean and not math.isfinite(target_snr):
        raise ValueError(f"snr_db must be finite or 'clean', got {snr_db!r}")

    if hasattr(wav, "__array__") and not isinstance(wav, (list, tuple)):
        import numpy as np

        x = np.asarray(wav, dtype=np.float64).reshape(-1)
        if is_clean or x.size == 0:
            return np.asarray(x, dtype=np.float32).copy()
        sig_power = float(np.mean(x * x))
        if sig_power <= 1e-12:
            return np.asarray(x, dtype=np.float32).copy()

        np_rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
        if noise_type == "white":
            noise = np_rng.standard_normal(x.size)
        else:
            # Speech-band-limited (300-3400 Hz) + 4-talker slow syllabic AM modulation
            t = np.arange(x.size, dtype=np.float64) / float(sample_rate)
            freqs = np.fft.rfftfreq(x.size, d=1.0 / float(sample_rate))
            # Smooth raised-cosine bandpass mask over 300-3400 Hz
            band_mask = np.zeros_like(freqs)
            in_band = (freqs >= 300.0) & (freqs <= 3400.0)
            # Speech formant tilt (1/f rolloff above 800 Hz inside passband)
            band_mask[in_band] = 1.0 / np.sqrt(np.maximum(freqs[in_band] / 800.0, 1.0))
            noise = np.zeros(x.size, dtype=np.float64)
            for mod_hz, phase in ((2.7, 0.0), (3.5, 1.4), (4.3, 2.5), (5.2, 3.8)):
                raw_v = np_rng.standard_normal(x.size)
                filt_v = np.fft.irfft(np.fft.rfft(raw_v) * band_mask, n=x.size)
                env = 0.55 + 0.45 * np.sin(2.0 * math.pi * mod_hz * t + phase)
                noise += env * filt_v

        noise = noise - float(np.mean(noise))
        noise_power = float(np.mean(noise * noise))
        if noise_power <= 1e-18:
            return np.asarray(x, dtype=np.float32).copy()
        target_noise_power = sig_power / (10.0 ** (target_snr / 10.0))
        gain = math.sqrt(target_noise_power / noise_power)
        return (x + gain * noise).astype(np.float32)

    # Pure-Python path
    xs = [float(v) for v in wav]
    n = len(xs)
    if is_clean or n == 0:
        return list(xs)
    sig_power = sum(v * v for v in xs) / float(n)
    if sig_power <= 1e-12:
        return list(xs)

    rng = random.Random(int(seed))
    if noise_type == "white":
        noise = [rng.gauss(0.0, 1.0) for _ in range(n)]
    else:
        noise = _generate_babble_pure(n, rng, sample_rate=sample_rate)
    mean_n = sum(noise) / float(n)
    noise = [v - mean_n for v in noise]
    noise_power = sum(v * v for v in noise) / float(n)
    if noise_power <= 1e-18:
        return list(xs)
    target_noise_power = sig_power / (10.0 ** (target_snr / 10.0))
    gain = math.sqrt(target_noise_power / noise_power)
    return [c + gain * ni for c, ni in zip(xs, noise)]


def measure_snr_db(clean_wav: Any, noisy_wav: Any) -> float:
    """Measure exact empirical SNR (dB) between clean reference and noisy waveform."""
    if hasattr(clean_wav, "__array__") and not isinstance(clean_wav, (list, tuple)):
        import numpy as np

        c = np.asarray(clean_wav, dtype=np.float64).reshape(-1)
        y = np.asarray(noisy_wav, dtype=np.float64).reshape(-1)
        if c.size != y.size or c.size == 0:
            raise ValueError("clean_wav and noisy_wav must be non-empty and equal length")
        diff = y - c
        p_sig = float(np.mean(c * c))
        p_noise = float(np.mean(diff * diff))
        if p_noise <= 1e-18:
            return 120.0
        return 10.0 * math.log10(max(p_sig, 1e-18) / p_noise)

    c_list = [float(v) for v in clean_wav]
    y_list = [float(v) for v in noisy_wav]
    if len(c_list) != len(y_list) or not c_list:
        raise ValueError("clean_wav and noisy_wav must be non-empty and equal length")
    n = float(len(c_list))
    p_sig = sum(v * v for v in c_list) / n
    p_noise = sum((yi - ci) * (yi - ci) for ci, yi in zip(c_list, y_list)) / n
    if p_noise <= 1e-18:
        return 120.0
    return 10.0 * math.log10(max(p_sig, 1e-18) / p_noise)


# ---------------------------------------------------------------------------
# OCR Visual Stress Perturbations (PIL live path + pure-Python dry-run fallback)
# ---------------------------------------------------------------------------


def apply_ocr_visual_stress_pil(img: Any, condition: str, *, item_idx: int = 0) -> Any:
    """Apply exact visual stress perturbation to a PIL RGB image."""
    from PIL import Image, ImageEnhance, ImageFilter

    rgb = img.convert("RGB")
    if condition == "clean":
        return rgb.copy()
    if condition == "gaussian_blur_sigma1_2":
        return rgb.filter(ImageFilter.GaussianBlur(radius=1.2))
    if condition == "rotation_pm5deg":
        angle = 5.0 if (item_idx % 2 == 0) else -5.0
        # Estimate border background luminance so rotated corners match page background
        corners = [rgb.getpixel((0, 0)), rgb.getpixel((rgb.width - 1, 0)), rgb.getpixel((0, rgb.height - 1))]
        bg = tuple(int(round(sum(c[ch] for c in corners) / len(corners))) for ch in range(3))
        rot = rgb.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=bg)
        return rot
    if condition == "low_contrast_0_45x":
        return ImageEnhance.Contrast(rgb).enhance(0.45)
    if condition == "jpeg_q25":
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=25, subsampling=2)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(f"Unknown OCR stress condition: {condition!r}")


def _pure_bitmap_perturb(grid: list[list[float]], condition: str, item_idx: int = 0) -> list[list[float]]:
    """Deterministic pure-Python grayscale [H][W] visual perturbation fallback for bare-Python --dry-run."""
    h = len(grid)
    w = len(grid[0]) if h else 0
    if condition == "clean" or h == 0 or w == 0:
        return [list(row) for row in grid]

    if condition == "gaussian_blur_sigma1_2":
        sigma = 1.2
        offs = (-2, -1, 0, 1, 2)
        k1d = [math.exp(-(d * d) / (2.0 * sigma * sigma)) for d in offs]
        ksum = sum(k1d)
        k1d = [v / ksum for v in k1d]
        tmp = [[0.0] * w for _ in range(h)]
        for r in range(h):
            for c in range(w):
                tmp[r][c] = sum(k1d[i] * grid[r][min(max(c + d, 0), w - 1)] for i, d in enumerate(offs))
        out = [[0.0] * w for _ in range(h)]
        for r in range(h):
            for c in range(w):
                out[r][c] = sum(k1d[i] * tmp[min(max(r + d, 0), h - 1)][c] for i, d in enumerate(offs))
        return out

    if condition == "rotation_pm5deg":
        angle_rad = math.radians(5.0 if (item_idx % 2 == 0) else -5.0)
        ca, sa = math.cos(angle_rad), math.sin(angle_rad)
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        out = [[240.0] * w for _ in range(h)]
        for r in range(h):
            dy = r - cy
            for c in range(w):
                dx = c - cx
                src_x = int(round(ca * dx + sa * dy + cx))
                src_y = int(round(-sa * dx + ca * dy + cy))
                if 0 <= src_y < h and 0 <= src_x < w:
                    out[r][c] = grid[src_y][src_x]
        return out

    if condition == "low_contrast_0_45x":
        mean_val = sum(sum(row) for row in grid) / float(h * w)
        return [[min(255.0, max(0.0, mean_val + 0.45 * (px - mean_val))) for px in row] for row in grid]

    if condition == "jpeg_q25":
        # 8x8 block quantization + coarse step rounding mimicking low-quality JPEG artifacts
        out = [[0.0] * w for _ in range(h)]
        step = 18.0
        for r0 in range(0, h, 8):
            for c0 in range(0, w, 8):
                r1, c1 = min(h, r0 + 8), min(w, c0 + 8)
                blk = [grid[r][c] for r in range(r0, r1) for c in range(c0, c1)]
                blk_mean = sum(blk) / float(len(blk))
                for r in range(r0, r1):
                    for c in range(c0, c1):
                        val = 0.65 * grid[r][c] + 0.35 * blk_mean
                        out[r][c] = min(255.0, max(0.0, round(val / step) * step))
        return out

    raise ValueError(f"Unknown OCR stress condition: {condition!r}")


# ---------------------------------------------------------------------------
# Text Scoring Aggregation Helper
# ---------------------------------------------------------------------------


def score_predictions(
    refs: list[str],
    hyps: list[str],
    *,
    normalizer=normalize_transcript_nfc,
) -> dict[str, Any]:
    """Compute micro CER%, micro WER%, exact%, and per-item CER%/WER% vectors."""
    if len(refs) != len(hyps) or not refs:
        raise ValueError("refs and hyps must be non-empty and equal length")
    tot_c_ed = tot_c_len = 0
    tot_w_ed = tot_w_len = 0
    exact_hits = 0
    item_cers: list[float] = []
    item_wers: list[float] = []

    for r_raw, h_raw in zip(refs, hyps):
        r = normalizer(r_raw)
        h = normalizer(h_raw)
        rc, hc = list(r.replace(" ", "")), list(h.replace(" ", ""))
        rw, hw = r.split(), h.split()
        c_ed = _edit_distance(rc, hc)
        w_ed = _edit_distance(rw, hw)
        c_len = max(len(rc), 1)
        w_len = max(len(rw), 1)
        tot_c_ed += c_ed
        tot_c_len += c_len
        tot_w_ed += w_ed
        tot_w_len += w_len
        if r == h:
            exact_hits += 1
        item_cers.append(100.0 * c_ed / float(c_len))
        item_wers.append(100.0 * w_ed / float(w_len))

    return {
        "n": len(refs),
        "cer_pct": round(100.0 * tot_c_ed / float(max(tot_c_len, 1)), 2),
        "wer_pct": round(100.0 * tot_w_ed / float(max(tot_w_len, 1)), 2),
        "exact_pct": round(100.0 * exact_hits / float(len(refs)), 2),
        "item_cers_pct": item_cers,
        "item_wers_pct": item_wers,
    }


# ---------------------------------------------------------------------------
# Live Audio / OCR Loading & Inference Helpers
# ---------------------------------------------------------------------------

_FB_NP = None
_WIN_NP = None


def _decode_audio_16k(aud_bytes: bytes, max_sec: float = 14.0):
    import numpy as np
    import soundfile as sf

    wav, sr = sf.read(io.BytesIO(aud_bytes), dtype="float64", always_2d=True)
    wav = wav.mean(axis=1) if wav.shape[1] > 1 else wav[:, 0]
    if int(sr) != 16000:
        try:
            from scipy.signal import resample_poly

            g = math.gcd(int(sr), 16000)
            wav = resample_poly(wav, 16000 // g, int(sr) // g)
        except ImportError:
            from shobdo_ear.frontend import resample_fir

            wav = np.asarray(resample_fir(wav.tolist(), int(sr), 16000), dtype=np.float64)
    dur = len(wav) / 16000.0
    if dur < 0.7 or dur > max_sec:
        return None, 0.0
    peak = float(np.abs(wav).max()) if wav.size else 0.0
    if peak < 1e-4:
        return None, 0.0
    return (0.95 * wav / peak).astype(np.float32), dur


def _fast_log_mel_16k(pcm16_np):
    global _FB_NP, _WIN_NP
    import numpy as np
    from shobdo_ear.frontend import HOP, LOG_FLOOR, N_BINS, N_FFT, N_MELS, PREEMPH, SR, WIN, build_hann_window, build_htk_mel_bank

    x = np.asarray(pcm16_np, dtype=np.float32)
    if x.size < WIN:
        return np.zeros((0, N_MELS), dtype=np.float32)
    if _WIN_NP is None:
        _WIN_NP = np.asarray(build_hann_window(WIN), dtype=np.float32)
    if _FB_NP is None:
        fb = np.zeros((N_MELS, N_BINS), dtype=np.float32)
        for m, sparse in enumerate(build_htk_mel_bank(SR, N_FFT, N_MELS)):
            for k, w in sparse:
                fb[m, k] = w
        _FB_NP = fb
    pe = np.empty_like(x)
    pe[0] = x[0]
    pe[1:] = x[1:] - PREEMPH * x[:-1]
    n_frames = 1 + (len(pe) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + (np.arange(n_frames) * HOP)[:, None]
    frames = pe[idx] * _WIN_NP[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    return np.log(np.maximum(power @ _FB_NP.T, LOG_FLOOR)).astype(np.float32)


def _stream_ear_log_probs(ear_engine: Any, pcm16_np) -> tuple[list[list[float]], float, int]:
    """Run EarONNX in 320 ms causal chunks and return (active_log_probs, total_ms, n_chunks)."""
    import numpy as np
    from shobdo_ear.frontend import LOG_FLOOR

    t0 = time.perf_counter()
    mel = _fast_log_mel_16k(pcm16_np)
    if len(mel) == 0:
        return [], 0.0, 0
    log_floor = math.log(LOG_FLOOR)
    if (m_mean := ear_engine.meta.get("mel_mean")) and (m_inv := ear_engine.meta.get("mel_inv_std")):
        mean_v = np.asarray(m_mean, dtype=np.float32)
        inv_v = np.asarray(m_inv, dtype=np.float32)
        mel = (mel - mean_v[None, :]) * inv_v[None, :]
        pad_vec = ((log_floor - mean_v) * inv_v).astype(np.float32)
    else:
        pad_vec = np.full((mel.shape[1],), log_floor, dtype=np.float32)

    chunk_frames = int(ear_engine.meta.get("chunk_mel_frames", 32))
    caches = ear_engine.reset_caches()
    lp_rows: list[list[float]] = []
    raw_len = len(mel)
    out_index = {name: idx for idx, name in enumerate(getattr(ear_engine, "_output_names", ()))}
    lp_idx = out_index.get("log_probs", 0)
    n_chunks = 0
    for st in range(0, raw_len, chunk_frames):
        chunk = mel[st : st + chunk_frames]
        if len(chunk) < chunk_frames:
            pad_n = chunk_frames - len(chunk)
            chunk = np.concatenate((chunk, np.broadcast_to(pad_vec[None, :], (pad_n, mel.shape[1]))), axis=0)
        outs = ear_engine.session.run(None, {"mel": chunk[None, :, :], **caches})
        caches = {k: outs[out_index.get(f"next_{k}", i + 1)] for i, k in enumerate(ear_engine._cache_names)}
        lp_rows.extend(outs[lp_idx][0].tolist())
        n_chunks += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return lp_rows[: max(raw_len // 8, 1)], elapsed_ms, n_chunks


def _load_subakko_heldout(work_dir: Path, n_samples: int) -> list[dict[str, Any]]:
    """Load held-out SUST-CSE-Speech/SUBAK.KO test split utterances (excluding YT rows)."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from shobdo_voice.ingest import is_allowed_subak_row

    api = HfApi()
    sub_files = sorted(
        f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset")
        if f.startswith("data/") and "/test-" in f and f.endswith(".parquet")
    )
    if not sub_files:
        sub_files = sorted(
            f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset")
            if "test" in f.lower() and f.endswith(".parquet")
        )
    items: list[dict[str, Any]] = []
    for rel in sub_files[:3]:
        if len(items) >= n_samples:
            break
        lp = Path(
            hf_hub_download(
                "SUST-CSE-Speech/SUBAK.KO",
                rel,
                repo_type="dataset",
                local_dir=str(work_dir / "hf_subak"),
            )
        )
        tbl = pq.read_table(lp)
        cols = set(tbl.column_names)
        tcol = next((c for c in ("transcription", "sentence", "text", "transcript") if c in cols), "transcription")
        for idx, row in enumerate(tbl.to_pylist()):
            if len(items) >= n_samples:
                break
            if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}):
                continue
            txt = normalize_transcript_nfc(str(row.get(tcol) or ""))
            aud = row.get("audio")
            if not txt or len(txt) < 4 or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=14.0)
            if pcm is not None:
                items.append({"pcm": pcm, "dur": dur, "ref": txt})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
    if not items:
        raise RuntimeError("Failed to load any held-out SUBAK.KO test utterances")
    return items


def _load_ocr_heldout_lines(work_dir: Path, n_lines: int, seed: int) -> tuple[list[tuple[Any, str]], str]:
    """Load real held-out printed/UI Bangla OCR lines (HarfBuzz OFL primary, bengali-ocr-synthetic fallback)."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from PIL import Image
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Primary: clean printed/UI HarfBuzz-shaped lines on held-out BanglaTLit + Vashantor test sentences
    try:
        from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil

        assert_raqm_available()
        fonts = fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")
        if fonts:
            tlit_dir = Path(
                snapshot_download(
                    "aplycaebous/BanglaTLit",
                    repo_type="dataset",
                    local_dir=str(work_dir / "tlit"),
                )
            )
            vash_dir = Path(
                snapshot_download(
                    "zmsali/bangla-dialect-normalization",
                    repo_type="dataset",
                    local_dir=str(work_dir / "vash"),
                )
            )
            texts: list[str] = []
            tlit_csv = tlit_dir / "BanglaTLiT_test.csv"
            if tlit_csv.is_file():
                with tlit_csv.open(encoding="utf-8", errors="replace") as fh:
                    for row in csv.DictReader(fh):
                        t = normalize_ocr_nfc(row.get("text_bengali", ""))
                        if 6 <= len(t) <= 64:
                            texts.append(t)
            vash_jsonl = vash_dir / "test.jsonl"
            if vash_jsonl.is_file():
                for line in vash_jsonl.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    t = normalize_ocr_nfc(json.loads(line).get("standard_bangla", ""))
                    if 6 <= len(t) <= 64:
                        texts.append(t)
            texts = list(dict.fromkeys(texts))
            start_off = 500 if len(texts) >= 500 + n_lines else 0
            rng = random.Random(int(seed))
            lines: list[tuple[Any, str]] = []
            for i in range(min(n_lines, max(0, len(texts) - start_off))):
                im, lbl = render_bangla_line_pil(
                    texts[start_off + i],
                    fonts[i % len(fonts)],
                    rng,
                    target_h=48,
                    max_w=480,
                    augment=False,
                )
                lines.append((im, lbl))
            if lines:
                return lines, "printed_ui_ofl_harfbuzz_heldout"
    except Exception as exc:
        print(f"[EXP-STRESS-001][OCR] HarfBuzz OFL primary loader skipped: {exc}", flush=True)

    # Fallback: held-out test parquet from rifathridoy/bengali-ocr-synthetic
    api = HfApi()
    syn_files = sorted(
        f for f in api.list_repo_files("rifathridoy/bengali-ocr-synthetic", repo_type="dataset")
        if "test" in f.lower() and f.endswith(".parquet")
    )
    lines = []
    for rel in syn_files[:2]:
        if len(lines) >= n_lines:
            break
        lp = Path(
            hf_hub_download(
                "rifathridoy/bengali-ocr-synthetic",
                rel,
                repo_type="dataset",
                local_dir=str(work_dir / "hf_syn_ocr"),
            )
        )
        tbl = pq.read_table(lp)
        cols = set(tbl.column_names)
        lcol = next((c for c in ("text", "label", "transcription", "sentence") if c in cols), None)
        icol = next((c for c in ("image", "img") if c in cols), None)
        if lcol and icol:
            for row in tbl.to_pylist():
                if len(lines) >= n_lines:
                    break
                lbl = normalize_ocr_nfc(str(row.get(lcol) or ""))
                img_obj = row.get(icol)
                raw_b = img_obj.get("bytes") if isinstance(img_obj, dict) else (img_obj if isinstance(img_obj, (bytes, bytearray)) else None)
                if not lbl or not raw_b:
                    continue
                im = Image.open(io.BytesIO(raw_b)).convert("RGB")
                lines.append((im, lbl))
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    if not lines:
        raise RuntimeError("Failed to load held-out Bangla OCR test lines")
    return lines, "bengali_ocr_synthetic_test"


# ---------------------------------------------------------------------------
# Live Benchmark Task 1: Speech Multi-SNR Curve (Ear v1.4 Greedy vs Beam-8 vs KN3-LM)
# ---------------------------------------------------------------------------


def run_speech_snr_stress(
    models_dir: Path,
    work_dir: Path,
    *,
    n_utterances: int = 80,
    seed: int = DEFAULT_SEED,
    bootstrap_resamples: int = 1000,
    lm_weight: float = 0.20,
    word_bonus: float = 0.15,
    char_backoff_weight: float = 0.0,
) -> dict[str, Any]:
    """Run live multi-SNR acoustic stress curve on held-out SUBAK.KO with Ear v1.4 + KN3-LM v2."""
    from shobdo.ear import EarONNX
    from shobdo.kn_lm import ModifiedKneserNeyLM, rescore_ctc_nbest_with_kn_lm
    from shobdo_ear.decode import ctc_confidence_metrics, ctc_greedy_decode
    from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm

    ear_onnx_path = models_dir / "shobdo-ear-fc22-int8.onnx"
    kn3_path = models_dir / "shobdo-ear-kn3-lm.json.gz"
    if not ear_onnx_path.is_file():
        raise FileNotFoundError(f"Missing shipped Ear ONNX model: {ear_onnx_path}")
    if not kn3_path.is_file():
        raise FileNotFoundError(f"Missing shipped KN3-LM artifact: {kn3_path}")

    print(f"[EXP-STRESS-001][Speech] Loading SUBAK.KO held-out test (N={n_utterances})...", flush=True)
    items = _load_subakko_heldout(work_dir, n_samples=n_utterances)
    refs = [it["ref"] for it in items]
    total_audio_s = round(sum(float(it["dur"]) for it in items), 2)

    ear = EarONNX(ear_onnx_path, threads=1, nbest_lm=False)
    kn3_lm = ModifiedKneserNeyLM.load(kn3_path)
    pieces = ear.pieces
    blank_id = ear.blank_id

    def _eval_condition(noise_type: str, lvl_key: str, snr_db: float | None, seed_offset: int) -> dict[str, Any]:
        hyps_greedy: list[str] = []
        hyps_beam8: list[str] = []
        hyps_kn3: list[str] = []
        confs: list[float] = []
        achieved_snrs: list[float] = []
        abs_snr_errs: list[float] = []
        total_enc_ms = 0.0
        total_beam_ms = 0.0
        total_kn3_ms = 0.0

        for idx, it in enumerate(items):
            clean_pcm = it["pcm"]
            if snr_db is None:
                noisy_pcm = clean_pcm
            else:
                noisy_pcm = add_noise_at_exact_snr_db(
                    clean_pcm,
                    snr_db,
                    noise_type=noise_type,
                    seed=int(seed) + seed_offset + idx * 17,
                    sample_rate=16000,
                )
                emp_snr = measure_snr_db(clean_pcm, noisy_pcm)
                achieved_snrs.append(emp_snr)
                abs_snr_errs.append(abs(emp_snr - float(snr_db)))

            lp_rows, enc_ms, _chunks = _stream_ear_log_probs(ear, noisy_pcm)
            total_enc_ms += enc_ms
            if not lp_rows:
                hyps_greedy.append("")
                hyps_beam8.append("")
                hyps_kn3.append("")
                confs.append(0.0)
                continue

            c_meta = ctc_confidence_metrics(lp_rows, blank_id=blank_id, temperature=1.0)
            confs.append(float(c_meta["calibrated_confidence"]))

            # 1. Greedy
            g_ids = [max(range(len(r)), key=lambda i: r[i]) for r in lp_rows]
            hyps_greedy.append(ctc_greedy_decode(g_ids, pieces, blank_id=blank_id))

            # 2. Acoustic-only Beam-8 N-best
            tb0 = time.perf_counter()
            nbest = ctc_prefix_beam_with_lm(
                lp_rows,
                pieces,
                blank_id=blank_id,
                beam_size=8,
                lm=None,
                lm_weight=0.0,
                word_bonus=0.0,
                return_nbest=True,
            )
            total_beam_ms += (time.perf_counter() - tb0) * 1000.0
            b8_text = str(nbest[0]["text"]) if nbest else ""
            hyps_beam8.append(b8_text)

            # 3. Beam-8 + KN3-LM v2 rescoring
            tk0 = time.perf_counter()
            pairs = [(str(h["text"]), float(h["acoustic_score"])) for h in nbest]
            if pairs:
                ranked = rescore_ctc_nbest_with_kn_lm(
                    pairs,
                    kn3_lm,
                    lm_weight=lm_weight,
                    word_bonus=word_bonus,
                    char_backoff_weight=char_backoff_weight,
                )
                kn3_text = str(ranked[0]["text"]) if ranked else b8_text
            else:
                kn3_text = ""
            total_kn3_ms += (time.perf_counter() - tk0) * 1000.0
            hyps_kn3.append(kn3_text)

        sc_g = score_predictions(refs, hyps_greedy, normalizer=normalize_transcript_nfc)
        sc_b = score_predictions(refs, hyps_beam8, normalizer=normalize_transcript_nfc)
        sc_k = score_predictions(refs, hyps_kn3, normalizer=normalize_transcript_nfc)

        ci_cer_vs_b8 = paired_bootstrap_ci(
            sc_k["item_cers_pct"], sc_b["item_cers_pct"], n_resamples=bootstrap_resamples, seed=seed + seed_offset + 1
        )
        ci_wer_vs_b8 = paired_bootstrap_ci(
            sc_k["item_wers_pct"], sc_b["item_wers_pct"], n_resamples=bootstrap_resamples, seed=seed + seed_offset + 2
        )
        ci_cer_vs_g = paired_bootstrap_ci(
            sc_k["item_cers_pct"], sc_g["item_cers_pct"], n_resamples=bootstrap_resamples, seed=seed + seed_offset + 3
        )
        ci_wer_vs_g = paired_bootstrap_ci(
            sc_k["item_wers_pct"], sc_g["item_wers_pct"], n_resamples=bootstrap_resamples, seed=seed + seed_offset + 4
        )

        examples = [
            {
                "ref": refs[i],
                "greedy": hyps_greedy[i],
                "beam8": hyps_beam8[i],
                "beam8_kn3_lm": hyps_kn3[i],
                "conf": round(confs[i], 4),
            }
            for i in range(min(3, len(refs)))
        ]

        return {
            "status": "ok",
            "n": len(items),
            "snr_db": snr_db,
            "achieved_mean_snr_db": round(statistics.mean(achieved_snrs), 4) if achieved_snrs else None,
            "max_abs_snr_err_db": round(max(abs_snr_errs), 6) if abs_snr_errs else 0.0,
            "mean_calibrated_confidence": round(statistics.mean(confs), 4) if confs else 0.0,
            "enc_ms_per_utt": round(total_enc_ms / max(len(items), 1), 2),
            "beam8_ms_per_utt": round(total_beam_ms / max(len(items), 1), 2),
            "kn3_rescore_ms_per_utt": round(total_kn3_ms / max(len(items), 1), 3),
            "greedy": {"cer_pct": sc_g["cer_pct"], "wer_pct": sc_g["wer_pct"], "exact_pct": sc_g["exact_pct"]},
            "beam8": {"cer_pct": sc_b["cer_pct"], "wer_pct": sc_b["wer_pct"], "exact_pct": sc_b["exact_pct"]},
            "beam8_kn3_lm": {"cer_pct": sc_k["cer_pct"], "wer_pct": sc_k["wer_pct"], "exact_pct": sc_k["exact_pct"]},
            "kn3_rescue_vs_beam8_cer_pp": round(sc_b["cer_pct"] - sc_k["cer_pct"], 4),
            "kn3_rescue_vs_beam8_wer_pp": round(sc_b["wer_pct"] - sc_k["wer_pct"], 4),
            "kn3_rescue_vs_greedy_cer_pp": round(sc_g["cer_pct"] - sc_k["cer_pct"], 4),
            "kn3_rescue_vs_greedy_wer_pp": round(sc_g["wer_pct"] - sc_k["wer_pct"], 4),
            "paired_bootstrap_kn3_minus_beam8_cer": ci_cer_vs_b8,
            "paired_bootstrap_kn3_minus_beam8_wer": ci_wer_vs_b8,
            "paired_bootstrap_kn3_minus_greedy_cer": ci_cer_vs_g,
            "paired_bootstrap_kn3_minus_greedy_wer": ci_wer_vs_g,
            "examples": examples,
        }

    print("[EXP-STRESS-001][Speech] Evaluating Clean reference...", flush=True)
    clean_result = _eval_condition("white", "clean", None, seed_offset=0)
    print(
        f"[EXP-STRESS-001][Speech] Clean: greedy CER={clean_result['greedy']['cer_pct']}%, "
        f"beam8={clean_result['beam8']['cer_pct']}%, kn3={clean_result['beam8_kn3_lm']['cer_pct']}%",
        flush=True,
    )

    noise_types_out: dict[str, Any] = {}
    for n_idx, ntype in enumerate(NOISE_TYPES):
        levels_map: dict[str, Any] = {"clean": clean_result}
        for l_idx, (lvl_key, snr_db) in enumerate(SNR_LEVELS):
            if lvl_key == "clean":
                continue
            print(f"[EXP-STRESS-001][Speech] Evaluating {ntype} @ {lvl_key}...", flush=True)
            row = _eval_condition(ntype, lvl_key, snr_db, seed_offset=(n_idx + 1) * 10000 + l_idx * 1000)
            row["degradation_vs_clean_cer_pp"] = {
                "greedy": round(row["greedy"]["cer_pct"] - clean_result["greedy"]["cer_pct"], 4),
                "beam8": round(row["beam8"]["cer_pct"] - clean_result["beam8"]["cer_pct"], 4),
                "beam8_kn3_lm": round(row["beam8_kn3_lm"]["cer_pct"] - clean_result["beam8_kn3_lm"]["cer_pct"], 4),
            }
            levels_map[lvl_key] = row
            print(
                f"  -> {ntype} {lvl_key}: greedy={row['greedy']['cer_pct']}% | "
                f"beam8={row['beam8']['cer_pct']}% | kn3={row['beam8_kn3_lm']['cer_pct']}% "
                f"(KN3 rescue: CER {row['kn3_rescue_vs_beam8_cer_pp']:+.2f}pp, "
                f"WER {row['kn3_rescue_vs_beam8_wer_pp']:+.2f}pp)",
                flush=True,
            )

        noisy_rows = [levels_map[k] for k, _ in SNR_LEVELS if k != "clean"]
        noise_types_out[ntype] = {
            "noise_type": ntype,
            "mean_noisy_kn3_rescue_vs_beam8_cer_pp": round(
                statistics.mean(r["kn3_rescue_vs_beam8_cer_pp"] for r in noisy_rows), 4
            ),
            "mean_noisy_kn3_rescue_vs_beam8_wer_pp": round(
                statistics.mean(r["kn3_rescue_vs_beam8_wer_pp"] for r in noisy_rows), 4
            ),
            "max_abs_snr_err_db": round(max(r["max_abs_snr_err_db"] for r in noisy_rows), 6),
            "levels": levels_map,
        }

    return {
        "status": "ok",
        "split": "subakko_bd_test",
        "n": len(items),
        "total_audio_s": total_audio_s,
        "ear_model": ear_onnx_path.name,
        "ear_disk_mb": round(ear_onnx_path.stat().st_size / 1_000_000.0, 2),
        "kn3_lm_artifact": kn3_path.name,
        "kn3_lm_disk_mb": round(kn3_path.stat().st_size / 1_000_000.0, 2),
        "kn3_lm_params": {
            "lm_weight": lm_weight,
            "word_bonus": word_bonus,
            "char_backoff_weight": char_backoff_weight,
        },
        "snr_levels": [k for k, _ in SNR_LEVELS],
        "noise_types": noise_types_out,
    }


# ---------------------------------------------------------------------------
# Live Benchmark Task 2: OCR Visual Stress Curve (Read v2.2 Rec INT8)
# ---------------------------------------------------------------------------


def run_ocr_visual_stress(
    models_dir: Path,
    work_dir: Path,
    *,
    n_lines: int = 100,
    seed: int = DEFAULT_SEED,
    bootstrap_resamples: int = 1000,
) -> dict[str, Any]:
    """Run live OCR visual degradation curve on held-out printed/UI Bangla lines with Read v2.2."""
    import numpy as np
    import onnxruntime as ort
    from shobdo_read.postprocess import resize_and_normalize_line_rgb
    from shobdo_read.vocab import ctc_decode_with_conf

    rec_path = models_dir / "shobdo-read-rec-int8.onnx"
    if not rec_path.is_file():
        raise FileNotFoundError(f"Missing shipped Read Rec ONNX model: {rec_path}")

    print(f"[EXP-STRESS-001][OCR] Loading held-out printed/UI Bangla lines (N={n_lines})...", flush=True)
    lines, source_split = _load_ocr_heldout_lines(work_dir, n_lines=n_lines, seed=seed)
    refs = [lbl for _, lbl in lines]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    rec_sess = ort.InferenceSession(str(rec_path), opts, providers=["CPUExecutionProvider"])

    conditions_out: dict[str, Any] = {}
    clean_item_cers: list[float] | None = None
    clean_cer_pct: float | None = None

    for c_idx, cond in enumerate(OCR_STRESS_CONDITIONS):
        print(f"[EXP-STRESS-001][OCR] Evaluating visual condition: {cond}...", flush=True)
        hyps: list[str] = []
        confs: list[float] = []
        lats_ms: list[float] = []
        for idx, (im, _lbl) in enumerate(lines):
            stressed = apply_ocr_visual_stress_pil(im, cond, item_idx=idx)
            w, h = stressed.size
            flat_rgb = [v for pix in stressed.getdata() for v in pix]
            chw, out_h, out_w = resize_and_normalize_line_rgb(flat_rgb, w, h, target_h=48, max_w=480)
            rec_in = np.asarray(chw, dtype=np.float32).reshape(1, 3, out_h, out_w)
            t0 = time.perf_counter()
            lp = rec_sess.run(None, {"line_img": rec_in})[0][0]
            lats_ms.append((time.perf_counter() - t0) * 1000.0)
            ids = np.argmax(lp, axis=-1).tolist()
            probs = np.exp(np.max(lp, axis=-1)).tolist()
            txt, conf = ctc_decode_with_conf(list(zip(ids, probs)))
            hyps.append(txt)
            confs.append(float(conf))

        sc = score_predictions(refs, hyps, normalizer=normalize_ocr_nfc)
        if cond == "clean":
            clean_item_cers = list(sc["item_cers_pct"])
            clean_cer_pct = float(sc["cer_pct"])
            paired_ci = None
            delta_cer_pp = 0.0
            ratio_vs_clean = 1.0
        else:
            assert clean_item_cers is not None and clean_cer_pct is not None
            paired_ci = paired_bootstrap_ci(
                sc["item_cers_pct"],
                clean_item_cers,
                n_resamples=bootstrap_resamples,
                seed=seed + 500 + c_idx,
            )
            delta_cer_pp = round(float(sc["cer_pct"]) - clean_cer_pct, 4)
            ratio_vs_clean = round(float(sc["cer_pct"]) / max(clean_cer_pct, 1e-6), 4)

        conditions_out[cond] = {
            "status": "ok",
            "condition": cond,
            "n": len(lines),
            "cer_pct": sc["cer_pct"],
            "wer_pct": sc["wer_pct"],
            "exact_pct": sc["exact_pct"],
            "mean_confidence": round(statistics.mean(confs), 4) if confs else 0.0,
            "ms_per_line_1t": round(statistics.mean(lats_ms), 3) if lats_ms else 0.0,
            "p50_ms_1t": round(_percentile(lats_ms, 50.0), 3),
            "delta_cer_vs_clean_pp": delta_cer_pp,
            "cer_ratio_vs_clean": ratio_vs_clean,
            "paired_bootstrap_stressed_minus_clean_cer": paired_ci,
            "examples": [
                {"ref": refs[i], "hyp": hyps[i], "conf": round(confs[i], 4)}
                for i in range(min(3, len(refs)))
            ],
        }
        print(
            f"  -> {cond}: CER={sc['cer_pct']}% (delta {delta_cer_pp:+.2f}pp, {ratio_vs_clean:.2f}x), "
            f"exact={sc['exact_pct']}%, conf={conditions_out[cond]['mean_confidence']:.4f}",
            flush=True,
        )

    return {
        "status": "ok",
        "source_split": source_split,
        "n": len(lines),
        "read_rec_model": rec_path.name,
        "read_rec_disk_mb": round(rec_path.stat().st_size / 1_000_000.0, 2),
        "conditions_evaluated": list(OCR_STRESS_CONDITIONS),
        "conditions": conditions_out,
    }


# ---------------------------------------------------------------------------
# Live Benchmark Task 3: 4-Modality 1T/2T/4T CPU Latency & Memory Roofline
# ---------------------------------------------------------------------------


def _summarize_thread_roofline(
    lats_by_t: dict[int, list[float]],
    rss_by_t: dict[int, tuple[float, float]],
    extra_by_t: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ordered_ts = sorted(lats_by_t.keys())
    base_mean = statistics.mean(lats_by_t[ordered_ts[0]]) if ordered_ts and lats_by_t[ordered_ts[0]] else 1.0
    per_thread: dict[str, dict[str, Any]] = {}
    best_t = ordered_ts[0]
    best_p50 = float("inf")
    peak_rss_max = 0.0

    for t in ordered_ts:
        xs = lats_by_t[t]
        mean_ms = statistics.mean(xs)
        p50 = _percentile(xs, 50.0)
        p95 = _percentile(xs, 95.0)
        p99 = _percentile(xs, 99.0)
        std_ms = statistics.stdev(xs) if len(xs) > 1 else 0.0
        qps = 1000.0 / max(mean_ms, 1e-6)
        speedup = base_mean / max(mean_ms, 1e-6)
        eff_pct = (speedup / float(t)) * 100.0
        cur_rss, peak_rss = rss_by_t[t]
        peak_rss_max = max(peak_rss_max, peak_rss)
        if p50 < best_p50:
            best_p50 = p50
            best_t = t
        row: dict[str, Any] = {
            "threads": t,
            "n_samples": len(xs),
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "p99_ms": round(p99, 3),
            "mean_ms": round(mean_ms, 3),
            "std_ms": round(std_ms, 3),
            "throughput_qps": round(qps, 3),
            "speedup_vs_1t": round(speedup, 4),
            "parallel_efficiency_pct": round(eff_pct, 2),
            "rss_mb": cur_rss,
            "peak_rss_mb": peak_rss,
        }
        if extra_by_t and t in extra_by_t:
            row.update(extra_by_t[t])
        per_thread[str(t)] = row

    return {
        "recommended_threads": best_t,
        "recommended_p50_ms": round(best_p50, 3),
        "peak_rss_mb": round(peak_rss_max, 2),
        "per_thread": per_thread,
    }


def _prepare_sense_act_shards(models_dir: Path, work_dir: Path) -> dict[int, Path]:
    """Discover shipped Sense ACT shards or dynamically slice Loop-2/3 via ONNX graph surgery."""
    from shobdo import discover_sense_act_encoders

    found = discover_sense_act_encoders(models_dir)
    if 2 in found and 3 in found:
        return found

    enc_path = models_dir / "shobdo-sense-encoder-int8.onnx"
    if not enc_path.is_file():
        return found

    try:
        from scripts.colab_exp_causal_interp import build_early_exit_encoder_onnx, discover_sense_encoder_loops

        discovery = discover_sense_encoder_loops(enc_path)
        shards_dir = work_dir / "sense_act_shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        for loop in (2, 3):
            if loop in found:
                continue
            dst = shards_dir / f"shobdo-sense-encoder-loop{loop}-int8.onnx"
            if not dst.is_file():
                build_early_exit_encoder_onnx(enc_path, dst, discovery, exit_loop=loop)
            if dst.is_file():
                found[loop] = dst
    except Exception as exc:
        print(f"[EXP-STRESS-001][Roofline] Sense ACT dynamic shard slicing skipped: {exc}", flush=True)
    return found


def run_4modality_roofline(
    models_dir: Path,
    work_dir: Path,
    *,
    threads: list[int],
    repeats: int = 15,
    warmup: int = 2,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run 1T/2T/4T CPU latency & memory roofline across Voice, Sense (+ACT Loop 2/3), Ear, and Read."""
    import numpy as np
    from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX

    engines: dict[str, Any] = {}

    # 1 & 2. Voice v2 Lite and Voice v2 Pro
    for eid, fname in (
        ("voice_v2_lite", "shobdo-voice-v2-lite-int8.onnx"),
        ("voice_v2_pro", "shobdo-voice-v2-pro-int8.onnx"),
    ):
        vpath = models_dir / fname
        if not vpath.is_file():
            engines[eid] = {"status": "missing_model", "file": fname}
            continue
        print(f"[EXP-STRESS-001][Roofline] Benchmarking {eid} across threads={threads}...", flush=True)
        lats_by_t: dict[int, list[float]] = {}
        rss_by_t: dict[int, tuple[float, float]] = {}
        extra_by_t: dict[int, dict[str, Any]] = {}
        for t in threads:
            eng = VoiceONNX(vpath, threads=t)
            for w in range(warmup):
                eng.speak(VOICE_ROOFLINE_PROBES[w % len(VOICE_ROOFLINE_PROBES)], voice="in_female")
            lats: list[float] = []
            audio_s = 0.0
            wall_s = 0.0
            for r in range(repeats):
                txt = VOICE_ROOFLINE_PROBES[r % len(VOICE_ROOFLINE_PROBES)]
                t0 = time.perf_counter()
                pcm, sr = eng.speak(txt, voice="in_female")
                dt = time.perf_counter() - t0
                lats.append(dt * 1000.0)
                wall_s += dt
                audio_s += len(pcm) / float(sr)
            lats_by_t[t] = lats
            rss_by_t[t] = get_process_rss_mb()
            extra_by_t[t] = {
                "rtf": round(wall_s / max(audio_s, 1e-9), 4),
                "realtime_factor_x": round(audio_s / max(wall_s, 1e-9), 2),
            }
        engines[eid] = {
            "status": "ok",
            "modality": "voice",
            "file": fname,
            "disk_mb": round(vpath.stat().st_size / 1_000_000.0, 2),
            **_summarize_thread_roofline(lats_by_t, rss_by_t, extra_by_t),
        }

    # 3. Sense v2 Encoder/Decoder (Loop-4 baseline + ACT Loop-3 & Loop-2 early-exit)
    sense_enc = models_dir / "shobdo-sense-encoder-int8.onnx"
    sense_dec = models_dir / "shobdo-sense-decoder-int8.onnx"
    if sense_enc.is_file() and sense_dec.is_file():
        act_shards = _prepare_sense_act_shards(models_dir, work_dir)
        sense_configs: list[tuple[str, int, bool, Path | None]] = [
            ("sense_v2_loop4", 4, False, None),
            ("sense_v2_act_loop3", 3, True, act_shards.get(3)),
            ("sense_v2_act_loop2", 2, True, act_shards.get(2)),
        ]
        for eid, exit_loop, use_act, shard_path in sense_configs:
            if use_act and shard_path is None:
                engines[eid] = {"status": "act_shard_unavailable", "modality": "sense", "exit_loop": exit_loop}
                continue
            print(f"[EXP-STRESS-001][Roofline] Benchmarking {eid} (loop={exit_loop}) across threads={threads}...", flush=True)
            lats_by_t = {}
            rss_by_t = {}
            extra_by_t = {}
            for t in threads:
                eng = SenseONNX(
                    models_dir,
                    threads=t,
                    act_early_exit=use_act,
                    loop2_encoder_path=act_shards.get(2),
                    loop3_encoder_path=act_shards.get(3),
                )
                for w in range(warmup):
                    m, txt = SENSE_ROOFLINE_PROBES[w % len(SENSE_ROOFLINE_PROBES)]
                    eng.run(txt, mode=m, max_new_tokens=32, act_early_exit=use_act, exit_loop=exit_loop)
                lats = []
                enc_lats: list[float] = []
                dec_lats: list[float] = []
                for r in range(repeats):
                    m, txt = SENSE_ROOFLINE_PROBES[r % len(SENSE_ROOFLINE_PROBES)]
                    t0 = time.perf_counter()
                    det = eng.run_with_details(
                        txt, mode=m, max_new_tokens=32, act_early_exit=use_act, exit_loop=exit_loop
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    lats.append(dt_ms)
                    enc_lats.append(float(det.get("encode_ms", 0.0)))
                    dec_lats.append(float(det.get("decode_ms", 0.0)))
                lats_by_t[t] = lats
                rss_by_t[t] = get_process_rss_mb()
                extra_by_t[t] = {
                    "mean_encode_ms": round(statistics.mean(enc_lats), 3),
                    "mean_decode_ms": round(statistics.mean(dec_lats), 3),
                }
            enc_disk = shard_path.stat().st_size if shard_path is not None else sense_enc.stat().st_size
            engines[eid] = {
                "status": "ok",
                "modality": "sense",
                "exit_loop": exit_loop,
                "relative_encoder_flops": round(exit_loop / 4.0, 2),
                "file": f"{(shard_path or sense_enc).name}+{sense_dec.name}",
                "disk_mb": round((enc_disk + sense_dec.stat().st_size) / 1_000_000.0, 2),
                **_summarize_thread_roofline(lats_by_t, rss_by_t, extra_by_t),
            }
    else:
        engines["sense_v2_loop4"] = {"status": "missing_model", "modality": "sense"}

    # 4. Ear v1.4 320 ms streaming chunk
    ear_path = models_dir / "shobdo-ear-fc22-int8.onnx"
    if ear_path.is_file():
        print(f"[EXP-STRESS-001][Roofline] Benchmarking ear_v14_chunk_320ms across threads={threads}...", flush=True)
        rng_np = np.random.default_rng(seed)
        lats_by_t = {}
        rss_by_t = {}
        extra_by_t = {}
        for t in threads:
            eng = EarONNX(ear_path, threads=t)
            chunk_frames = int(eng.meta.get("chunk_mel_frames", 32))
            chunk_mel = (rng_np.standard_normal((1, chunk_frames, 80)) * 0.5).astype(np.float32)
            caches = eng.reset_caches()
            out_index = {name: idx for idx, name in enumerate(getattr(eng, "_output_names", ()))}
            for _ in range(warmup):
                outs = eng.session.run(None, {"mel": chunk_mel, **caches})
                caches = {k: outs[out_index.get(f"next_{k}", i + 1)] for i, k in enumerate(eng._cache_names)}
            lats = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                outs = eng.session.run(None, {"mel": chunk_mel, **caches})
                lats.append((time.perf_counter() - t0) * 1000.0)
                caches = {k: outs[out_index.get(f"next_{k}", i + 1)] for i, k in enumerate(eng._cache_names)}
            mean_ms = statistics.mean(lats)
            lats_by_t[t] = lats
            rss_by_t[t] = get_process_rss_mb()
            extra_by_t[t] = {
                "streaming_rtf": round(mean_ms / 320.0, 5),
                "realtime_factor_x": round(320.0 / max(mean_ms, 1e-6), 2),
            }
        engines["ear_v14_chunk_320ms"] = {
            "status": "ok",
            "modality": "ear",
            "file": ear_path.name,
            "disk_mb": round(ear_path.stat().st_size / 1_000_000.0, 2),
            **_summarize_thread_roofline(lats_by_t, rss_by_t, extra_by_t),
        }
    else:
        engines["ear_v14_chunk_320ms"] = {"status": "missing_model", "modality": "ear"}

    # 5. Read v2.2 Det (512x512) + Rec (10 lines)
    det_path = models_dir / "shobdo-read-det-int8.onnx"
    rec_path = models_dir / "shobdo-read-rec-int8.onnx"
    if det_path.is_file() and rec_path.is_file():
        print(f"[EXP-STRESS-001][Roofline] Benchmarking read_v22_det_rec across threads={threads}...", flush=True)
        det_in = np.zeros((1, 3, 512, 512), dtype=np.float32)
        det_in[:, :, 120:160, 40:460] = 0.85
        rec_in = np.zeros((1, 3, 48, 320), dtype=np.float32)
        rec_in[:, :, 12:36, 16:304] = 0.75
        lats_by_t = {}
        rss_by_t = {}
        extra_by_t = {}
        for t in threads:
            eng = ReadONNX(models_dir, threads=t)
            for _ in range(warmup):
                eng.det.run(None, {"image": det_in})
                eng.rec.run(None, {"line_img": rec_in})
            lats = []
            det_lats: list[float] = []
            rec_lats: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                eng.det.run(None, {"image": det_in})
                dt_det = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                for _line in range(10):
                    eng.rec.run(None, {"line_img": rec_in})
                dt_rec = (time.perf_counter() - t1) * 1000.0
                det_lats.append(dt_det)
                rec_lats.append(dt_rec)
                lats.append(dt_det + dt_rec)
            lats_by_t[t] = lats
            rss_by_t[t] = get_process_rss_mb()
            extra_by_t[t] = {
                "mean_det_512_ms": round(statistics.mean(det_lats), 3),
                "mean_rec_10lines_ms": round(statistics.mean(rec_lats), 3),
            }
        engines["read_v22_det_rec"] = {
            "status": "ok",
            "modality": "read",
            "file": f"{det_path.name}+{rec_path.name}",
            "disk_mb": round((det_path.stat().st_size + rec_path.stat().st_size) / 1_000_000.0, 2),
            **_summarize_thread_roofline(lats_by_t, rss_by_t, extra_by_t),
        }
    else:
        engines["read_v22_det_rec"] = {"status": "missing_model", "modality": "read"}

    # Compute ACT encoder speedup ratios vs Loop-4 baseline
    act_speedups: dict[str, Any] = {}
    l4 = engines.get("sense_v2_loop4") or {}
    if l4.get("status") == "ok":
        for loop_key, tag in (("sense_v2_act_loop3", "loop3_vs_loop4"), ("sense_v2_act_loop2", "loop2_vs_loop4")):
            lx = engines.get(loop_key) or {}
            if lx.get("status") != "ok":
                continue
            per_t_sp: dict[str, dict[str, float]] = {}
            for t in threads:
                k = str(t)
                r4 = (l4.get("per_thread") or {}).get(k) or {}
                rx = (lx.get("per_thread") or {}).get(k) or {}
                if "mean_encode_ms" in r4 and "mean_encode_ms" in rx:
                    per_t_sp[k] = {
                        "encoder_speedup_x": round(r4["mean_encode_ms"] / max(rx["mean_encode_ms"], 1e-6), 4),
                        "total_speedup_x": round(r4["p50_ms"] / max(rx["p50_ms"], 1e-6), 4),
                    }
            act_speedups[tag] = per_t_sp

    return {
        "status": "ok",
        "threads_requested": threads,
        "warmup": warmup,
        "repeats": repeats,
        "engines": engines,
        "act_speedups": act_speedups,
    }


# ---------------------------------------------------------------------------
# Fast <5s Dry-Run Validation Mode (Zero Third-Party Dependencies Required!)
# ---------------------------------------------------------------------------


def _dry_corrupt_text(text: str, rate: float, rng: random.Random) -> str:
    """Deterministic character perturbation purely for --dry-run metrics pipeline smoke checks."""
    if rate <= 0.0 or not text:
        return text
    chars = list(text)
    bn_pool = "অআইউকখগঘচছজটডতদধনপফবভমযরলশসহািীুেো"
    out: list[str] = []
    for ch in chars:
        if ch == " " or rng.random() >= rate:
            out.append(ch)
        else:
            op = rng.random()
            if op < 0.55:
                out.append(rng.choice(bn_pool))
            elif op < 0.85:
                continue  # deletion
            else:
                out.append(ch)
                out.append(rng.choice(bn_pool))
    return "".join(out).strip() or text[:1]


def run_dry_run_validation(
    *,
    seed: int = DEFAULT_SEED,
    threads: list[int] | None = None,
) -> dict[str, Any]:
    """Execute fast <5s --dry-run validating SNR mixing, image perturbations, aggregation & finite JSON."""
    t0 = time.perf_counter()
    eff_threads = threads or [1, 2, 4]
    rng = random.Random(int(seed))

    # 1. Exact SNR mixing validation across white + babble noise on 6 speech-like waveforms
    sr = 16000
    n_wav = 3200  # 0.2 s @ 16 kHz -> fast pure Python
    refs = list(DRY_RUN_BANGLA_REFS)
    clean_wavs = [
        [
            0.45 * math.sin(2.0 * math.pi * (180.0 + 35.0 * idx) * i / sr)
            + 0.30 * math.sin(2.0 * math.pi * (540.0 + 60.0 * idx) * i / sr)
            + 0.15 * math.sin(2.0 * math.pi * (1420.0 + 90.0 * idx) * i / sr)
            for i in range(n_wav)
        ]
        for idx in range(len(refs))
    ]

    # Also validate NumPy path if NumPy is installed in current Python
    numpy_snr_checked = False
    numpy_max_err = 0.0
    try:
        import numpy as np

        c_np = np.asarray(clean_wavs[0], dtype=np.float32)
        for ntype in NOISE_TYPES:
            for _lk, snr_val in SNR_LEVELS:
                if snr_val is None:
                    continue
                y_np = add_noise_at_exact_snr_db(c_np, snr_val, noise_type=ntype, seed=seed + 77)
                err_np = abs(measure_snr_db(c_np, y_np) - float(snr_val))
                numpy_max_err = max(numpy_max_err, err_np)
        numpy_snr_checked = True
    except ImportError:
        pass

    rate_table = {"clean": 0.04, "20db": 0.07, "10db": 0.16, "5db": 0.30, "0db": 0.52}
    noise_types_out: dict[str, Any] = {}
    overall_max_snr_err = numpy_max_err

    for n_idx, ntype in enumerate(NOISE_TYPES):
        levels_map: dict[str, Any] = {}
        for l_idx, (lvl_key, snr_db) in enumerate(SNR_LEVELS):
            achieved: list[float] = []
            errs: list[float] = []
            for w_idx, cw in enumerate(clean_wavs):
                nw = add_noise_at_exact_snr_db(
                    cw,
                    snr_db,
                    noise_type=ntype,
                    seed=int(seed) + n_idx * 1000 + l_idx * 100 + w_idx,
                    sample_rate=sr,
                )
                if snr_db is not None:
                    emp = measure_snr_db(cw, nw)
                    achieved.append(emp)
                    errs.append(abs(emp - float(snr_db)))
            max_err = max(errs) if errs else 0.0
            overall_max_snr_err = max(overall_max_snr_err, max_err)

            base_r = rate_table[lvl_key] + (0.015 if ntype == "babble" and snr_db is not None else 0.0)
            hyps_g = [_dry_corrupt_text(r, base_r * 1.15, rng) for r in refs]
            hyps_b = [_dry_corrupt_text(r, base_r, rng) for r in refs]
            hyps_k = [_dry_corrupt_text(r, base_r * 0.85, rng) for r in refs]
            sc_g = score_predictions(refs, hyps_g, normalizer=normalize_transcript_nfc)
            sc_b = score_predictions(refs, hyps_b, normalizer=normalize_transcript_nfc)
            sc_k = score_predictions(refs, hyps_k, normalizer=normalize_transcript_nfc)
            ci_cer = paired_bootstrap_ci(sc_k["item_cers_pct"], sc_b["item_cers_pct"], n_resamples=100, seed=seed + l_idx)
            ci_wer = paired_bootstrap_ci(sc_k["item_wers_pct"], sc_b["item_wers_pct"], n_resamples=100, seed=seed + l_idx + 10)
            levels_map[lvl_key] = {
                "status": "dry_run_ok",
                "n": len(refs),
                "snr_db": snr_db,
                "achieved_mean_snr_db": round(statistics.mean(achieved), 4) if achieved else None,
                "max_abs_snr_err_db": round(max_err, 6),
                "greedy": {"cer_pct": sc_g["cer_pct"], "wer_pct": sc_g["wer_pct"], "exact_pct": sc_g["exact_pct"]},
                "beam8": {"cer_pct": sc_b["cer_pct"], "wer_pct": sc_b["wer_pct"], "exact_pct": sc_b["exact_pct"]},
                "beam8_kn3_lm": {"cer_pct": sc_k["cer_pct"], "wer_pct": sc_k["wer_pct"], "exact_pct": sc_k["exact_pct"]},
                "kn3_rescue_vs_beam8_cer_pp": round(sc_b["cer_pct"] - sc_k["cer_pct"], 4),
                "kn3_rescue_vs_beam8_wer_pp": round(sc_b["wer_pct"] - sc_k["wer_pct"], 4),
                "paired_bootstrap_kn3_minus_beam8_cer": ci_cer,
                "paired_bootstrap_kn3_minus_beam8_wer": ci_wer,
            }
        noise_types_out[ntype] = {
            "noise_type": ntype,
            "max_abs_snr_err_db": round(max(levels_map[k]["max_abs_snr_err_db"] for k, _ in SNR_LEVELS), 6),
            "levels": levels_map,
        }

    # 2. Image perturbation validation (PIL if installed, plus pure-Python bitmap fallback)
    pil_used = False
    ocr_conditions_out: dict[str, Any] = {}
    ocr_perturbation_checks: dict[str, Any] = {}

    try:
        from PIL import Image, ImageDraw

        base_img = Image.new("RGB", (192, 48), color=(248, 248, 248))
        draw = ImageDraw.Draw(base_img)
        for x0 in range(12, 180, 14):
            draw.rectangle((x0, 14, x0 + 7, 34), fill=(18, 18, 18))
            draw.line((x0 - 2, 13, x0 + 10, 13), fill=(12, 12, 12), width=2)
        base_pixels = list(base_img.getdata())
        pil_used = True
    except ImportError:
        base_img = None
        base_pixels = []

    # Pure-Python 48x160 synthetic Bangla-like stroke bitmap
    pure_grid = [
        [20.0 if (12 <= r <= 34 and ((c % 12) < 5 or r == 13)) else 245.0 for c in range(160)]
        for r in range(48)
    ]
    ocr_rates = {
        "clean": 0.02,
        "gaussian_blur_sigma1_2": 0.08,
        "rotation_pm5deg": 0.11,
        "low_contrast_0_45x": 0.07,
        "jpeg_q25": 0.09,
    }
    clean_ocr_cer = None
    for c_idx, cond in enumerate(OCR_STRESS_CONDITIONS):
        if pil_used and base_img is not None:
            perturbed = apply_ocr_visual_stress_pil(base_img, cond, item_idx=c_idx)
            pw, ph = perturbed.size
            p_resized = perturbed.resize(base_img.size)
            p_px = list(p_resized.getdata())
            mean_abs_diff = sum(
                abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2]) for a, b in zip(base_pixels, p_px)
            ) / float(3 * len(base_pixels))
            vals = [0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2] for p in p_px]
            pix_std = statistics.pstdev(vals)
            ocr_perturbation_checks[cond] = {
                "backend": "pil",
                "output_size": [pw, ph],
                "mean_abs_pixel_diff": round(mean_abs_diff, 4),
                "luma_std": round(pix_std, 4),
            }
        else:
            p_grid = _pure_bitmap_perturb(pure_grid, cond, item_idx=c_idx)
            flat_base = [v for row in pure_grid for v in row]
            flat_pert = [v for row in p_grid for v in row]
            mean_abs_diff = sum(abs(a - b) for a, b in zip(flat_base, flat_pert)) / float(len(flat_base))
            pix_std = statistics.pstdev(flat_pert)
            ocr_perturbation_checks[cond] = {
                "backend": "pure_python",
                "output_size": [len(p_grid[0]), len(p_grid)],
                "mean_abs_pixel_diff": round(mean_abs_diff, 4),
                "luma_std": round(pix_std, 4),
            }

        hyps = [_dry_corrupt_text(r, ocr_rates[cond], rng) for r in refs]
        sc = score_predictions(refs, hyps, normalizer=normalize_ocr_nfc)
        if cond == "clean":
            clean_ocr_cer = float(sc["cer_pct"])
        ocr_conditions_out[cond] = {
            "status": "dry_run_ok",
            "condition": cond,
            "n": len(refs),
            "cer_pct": sc["cer_pct"],
            "wer_pct": sc["wer_pct"],
            "exact_pct": sc["exact_pct"],
            "mean_confidence": round(max(0.5, 0.96 - ocr_rates[cond]), 4),
            "delta_cer_vs_clean_pp": round(float(sc["cer_pct"]) - float(clean_ocr_cer or 0.0), 4),
            "cer_ratio_vs_clean": round(float(sc["cer_pct"]) / max(float(clean_ocr_cer or 1.0), 1e-6), 4),
            "perturbation_probe": ocr_perturbation_checks[cond],
        }

    # Verify visual stress perturbations are genuinely active
    clean_std = float(ocr_perturbation_checks["clean"]["luma_std"])
    low_c_std = float(ocr_perturbation_checks["low_contrast_0_45x"]["luma_std"])
    perturbations_ok = bool(
        ocr_perturbation_checks["clean"]["mean_abs_pixel_diff"] == 0.0
        and all(
            ocr_perturbation_checks[c]["mean_abs_pixel_diff"] > 0.5
            for c in OCR_STRESS_CONDITIONS
            if c != "clean"
        )
        and low_c_std < clean_std * 0.65
    )

    # 3. Roofline aggregation schema smoke check across all 7 4-modality configs
    cur_rss, peak_rss = get_process_rss_mb()
    roofline_engines: dict[str, Any] = {}
    for eid, modality, base_ms in (
        ("voice_v2_lite", "voice", 92.0),
        ("voice_v2_pro", "voice", 138.0),
        ("sense_v2_loop4", "sense", 108.0),
        ("sense_v2_act_loop3", "sense", 84.0),
        ("sense_v2_act_loop2", "sense", 62.0),
        ("ear_v14_chunk_320ms", "ear", 9.5),
        ("read_v22_det_rec", "read", 132.0),
    ):
        lats_by_t = {
            t: [round(base_ms * (1.0 + 0.12 * (t - 1)) + 0.1 * r, 3) for r in range(5)]
            for t in eff_threads
        }
        rss_by_t = {t: (cur_rss, peak_rss) for t in eff_threads}
        roofline_engines[eid] = {
            "status": "dry_run_ok",
            "modality": modality,
            **_summarize_thread_roofline(lats_by_t, rss_by_t),
        }

    act_speedups = {
        "loop3_vs_loop4": {
            str(t): {
                "total_speedup_x": round(
                    roofline_engines["sense_v2_loop4"]["per_thread"][str(t)]["p50_ms"]
                    / roofline_engines["sense_v2_act_loop3"]["per_thread"][str(t)]["p50_ms"],
                    4,
                )
            }
            for t in eff_threads
        },
        "loop2_vs_loop4": {
            str(t): {
                "total_speedup_x": round(
                    roofline_engines["sense_v2_loop4"]["per_thread"][str(t)]["p50_ms"]
                    / roofline_engines["sense_v2_act_loop2"]["per_thread"][str(t)]["p50_ms"],
                    4,
                )
            }
            for t in eff_threads
        },
    }

    elapsed_s = round(time.perf_counter() - t0, 3)
    gates = {
        "snr_mixing_within_0_25db": bool(overall_max_snr_err <= SNR_TOLERANCE_DB),
        "ocr_perturbations_active_and_valid": bool(perturbations_ok),
        "roofline_4modality_schema_valid": bool(len(roofline_engines) == 7),
        "strict_json_finite": True,
    }
    payload: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": SCHEMA_VERSION,
        "dry_run": True,
        "data_provenance": "dry_run_smoke_validation",
        "seed": int(seed),
        "elapsed_s": elapsed_s,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count() or 1,
            "pil_available": pil_used,
            "numpy_snr_checked": numpy_snr_checked,
        },
        "provenance": verify_stress_provenance(REPO_ROOT),
        "speech_snr_stress": {
            "status": "dry_run_ok",
            "split": "dry_run_smoke_6utts",
            "n": len(refs),
            "snr_levels": [k for k, _ in SNR_LEVELS],
            "max_abs_snr_err_db": round(overall_max_snr_err, 6),
            "noise_types": noise_types_out,
        },
        "ocr_visual_stress": {
            "status": "dry_run_ok",
            "source_split": "dry_run_smoke_bitmap",
            "n": len(refs),
            "conditions_evaluated": list(OCR_STRESS_CONDITIONS),
            "conditions": ocr_conditions_out,
        },
        "roofline_4modality": {
            "status": "dry_run_ok",
            "threads_requested": eff_threads,
            "warmup": 0,
            "repeats": 5,
            "engines": roofline_engines,
            "act_speedups": act_speedups,
        },
        "gates": gates,
    }
    gates["strict_json_finite"] = _all_finite(payload)
    if not all(gates.values()):
        raise RuntimeError(f"EXP-STRESS-001 dry-run gate failed: {gates}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Fast <5s validation of SNR mixing, image stress, & JSON")
    p.add_argument("--tasks", default="all", help="Comma-separated tasks: all or subset of speech,ocr,roofline")
    p.add_argument("--models-dir", type=Path, default=REPO_ROOT / "web" / "models", help="Path to shipped ONNX models")
    p.add_argument("--work-dir", type=Path, default=None, help="Scratch dir for HF downloads and ACT shards")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for multimodal_robustness_v1.json")
    p.add_argument("--speech-n", type=int, default=80, help="Number of held-out SUBAK.KO test utterances (default: 80)")
    p.add_argument("--ocr-n", type=int, default=100, help="Number of held-out printed/UI Bangla lines (default: 100)")
    p.add_argument("--threads", default="1,2,4", help="CPU thread counts for 4-modality roofline (default: 1,2,4)")
    p.add_argument("--roofline-repeats", type=int, default=15, help="Repeats per thread count in roofline")
    p.add_argument("--bootstrap-resamples", type=int, default=1000, help="Paired bootstrap resamples for 95% CIs")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    threads = parse_csv_ints(args.threads)
    tasks = parse_tasks_arg(args.tasks)

    if args.dry_run:
        out_dir = args.out_dir if args.out_dir is not None else Path(tempfile.gettempdir()) / "shobdo_stress_dry_run"
        payload = run_dry_run_validation(seed=args.seed, threads=threads)
        out_path = out_dir / DEFAULT_OUTPUT_FILENAME
        write_strict_json(out_path, payload)
        print(
            f"[EXP-STRESS-001] DRY-RUN OK in {payload['elapsed_s']:.3f}s | "
            f"max_snr_err={payload['speech_snr_stress']['max_abs_snr_err_db']:.6f} dB | "
            f"wrote {out_path}",
            flush=True,
        )
        return 0

    t_start = time.perf_counter()
    prov = verify_stress_provenance(REPO_ROOT)
    models_dir = args.models_dir.expanduser().resolve()
    out_dir = args.out_dir if args.out_dir is not None else (REPO_ROOT / "results" / "telemetry")
    work_dir = args.work_dir if args.work_dir is not None else Path(tempfile.gettempdir()) / "shobdo_exp_stress_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    speech_out: dict[str, Any] = {"status": "skipped"}
    ocr_out: dict[str, Any] = {"status": "skipped"}
    roofline_out: dict[str, Any] = {"status": "skipped"}

    if "speech" in tasks:
        speech_out = run_speech_snr_stress(
            models_dir,
            work_dir,
            n_utterances=int(args.speech_n),
            seed=int(args.seed),
            bootstrap_resamples=int(args.bootstrap_resamples),
        )
    if "ocr" in tasks:
        ocr_out = run_ocr_visual_stress(
            models_dir,
            work_dir,
            n_lines=int(args.ocr_n),
            seed=int(args.seed),
            bootstrap_resamples=int(args.bootstrap_resamples),
        )
    if "roofline" in tasks:
        roofline_out = run_4modality_roofline(
            models_dir,
            work_dir,
            threads=threads,
            repeats=int(args.roofline_repeats),
            seed=int(args.seed),
        )

    elapsed_s = round(time.perf_counter() - t_start, 2)
    max_snr_err = 0.0
    if speech_out.get("status") == "ok":
        for nt in (speech_out.get("noise_types") or {}).values():
            max_snr_err = max(max_snr_err, float(nt.get("max_abs_snr_err_db", 0.0)))

    payload = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": SCHEMA_VERSION,
        "dry_run": False,
        "data_provenance": "live_measured_multimodal_stress",
        "seed": int(args.seed),
        "tasks_requested": tasks,
        "models_dir": str(models_dir),
        "elapsed_s": elapsed_s,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count() or 1,
        },
        "provenance": prov,
        "speech_snr_stress": speech_out,
        "ocr_visual_stress": ocr_out,
        "roofline_4modality": roofline_out,
        "gates": {
            "speech_ok": bool(speech_out.get("status") == "ok") if "speech" in tasks else True,
            "snr_within_0_25db": bool(max_snr_err <= SNR_TOLERANCE_DB),
            "ocr_ok": bool(ocr_out.get("status") == "ok") if "ocr" in tasks else True,
            "roofline_ok": bool(roofline_out.get("status") == "ok") if "roofline" in tasks else True,
            "strict_json_finite": True,
        },
    }
    payload["gates"]["strict_json_finite"] = _all_finite(payload)

    out_path = out_dir / DEFAULT_OUTPUT_FILENAME
    write_strict_json(out_path, payload)
    print(f"[EXP-STRESS-001] LIVE COMPLETE in {elapsed_s:.2f}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
