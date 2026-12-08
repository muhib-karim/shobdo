"""Live 4-Modality Real Output Showcase & Adversarial Red-Team Runner (Colab CPU ~4 min).

Executes 100% REAL ONNX Runtime 1-thread CPU inference over shipped `web/models/*.onnx`:
  1. Voice v2.0 (`shobdo-voice-v2-pro-int8.onnx`): 4 real 24 kHz WAVs (`bd_female`, `bd_male`,
     `in_female`, `in_male`), real log-mel spectrograms, real autocorrelation F0 pitch contours,
     real waveform envelopes, and `docs/charts/v2_live_voice_spectrogram.svg`.
  2. Sense v2.0 (`shobdo-sense-{encoder,decoder}-int8.onnx`): live inference across ALL 10 modes
     (`<bn>`, `<mix>`, `<dialect>` all 5 Bangladeshi regions, `<fix>`, `<roman>`, `<norm>`,
     `<g2p>`, `<en>`, `<register>`, `<punct>`) with latency, tok/s, and stress edge cases.
  3. Read v2.1 (`shobdo-read-{det,rec}-int8.onnx`): live inference on crisp UI, multi-font print,
     wild-camera (`apply_wild_document_aug`), and inverted/low-contrast scans with real base64 PNG
     strips embedded inside `docs/charts/v2_live_ocr_gallery.svg` + CalibratedRepairGuard trace.
  4. Ear v1.2 (`shobdo-ear-fc22-int8.onnx`): live 320 ms streaming ASR on synthesized Voice v2.0
     audio (Voice -> Ear round-trip intelligibility) + optional held-out SUBAK.KO / IndicTTS clips
     with fast N-best `CompactBigramLM` rescoring.
  5. Full 10-Category Adversarial Bangla Red-Team Audit (`eval/redteam_suite.py`) ->
     `redteam_audit_v1.json`, `live_showcase_v1.json`, and `live_showcase_bundle.tar.gz`.

Supports `--dry-run` (zero GPU/network/ONNX/binary deps) verifying pure-Python red-team suites,
strict finite JSON (`allow_nan=False`), zero em-dashes, and strict SVG XML validity.
"""

from __future__ import annotations

import argparse
import base64
from html import escape
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
from typing import Any
import xml.etree.ElementTree as ET
import zlib

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer, wer  # noqa: E402
from eval.redteam_suite import (  # noqa: E402
    run_live_onnx_redteam_audit,
    run_pure_python_redteam_audit,
    sanitize_finite,
)
from shobdo.pipeline import CalibratedRepairGuard  # noqa: E402
from shobdo_ear import EarConfig  # noqa: E402
from shobdo_ear.decode import ctc_confidence_metrics  # noqa: E402
from shobdo_ear.frontend import LOG_FLOOR, SR as EAR_SR, ctc_greedy_decode, extract_log_mel, resample_fir  # noqa: E402
from shobdo_ear.lm_rescore import (  # noqa: E402
    CompactBigramLM,
    ctc_prefix_beam_with_lm,
    rescore_ctc_beam_hypotheses,
)
from shobdo_read.postprocess import resize_and_normalize_line_rgb  # noqa: E402
from shobdo_read.vocab import ctc_decode_with_conf, is_valid_bengali_nfc  # noqa: E402
from shobdo_voice.text import phonemize  # noqa: E402

DEFAULT_OUT_DIR = Path("/content/shobdo/out")
DEFAULT_WORK_DIR = Path("/content/shobdo/live_showcase_work")

# Dark-obsidian luxury editorial palette matching scripts/reporting/charts/artistic.py
THEME: dict[str, str] = {
    "bg0": "#070B19",
    "bg1": "#0F172A",
    "bg2": "#132238",
    "card": "#0D1629",
    "card_hi": "#131F38",
    "surface": "#111C33",
    "border": "#23324D",
    "border_hi": "#33476B",
    "grid": "#1E2D47",
    "ink": "#F8FAFC",
    "silver": "#CBD5E1",
    "muted": "#94A3B8",
    "dim": "#64748B",
    "voice": "#EF4444",
    "voice_hi": "#F87171",
    "sense": "#10B981",
    "sense_hi": "#34D399",
    "ear": "#F59E0B",
    "ear_hi": "#FBBF24",
    "read": "#3B82F6",
    "read_hi": "#60A5FA",
    "violet": "#A78BFA",
    "cyan": "#22D3EE",
}

FONT_SANS = (
    "'Plus Jakarta Sans', 'Inter', 'Noto Sans Bengali', 'Kohinoor Bangla', "
    "'Nirmala UI', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
)
FONT_BENGALI = (
    "'Noto Serif Bengali', 'Noto Sans Bengali', 'Hind Siliguri', "
    "'Kohinoor Bangla', 'Nirmala UI', Georgia, serif"
)
FONT_MONO = "'JetBrains Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace"

VOICE_SHOWCASE_SPECS: tuple[dict[str, str], ...] = (
    {
        "voice": "bd_female",
        "locale": "bn-BD",
        "label": "BD Female (Dhaka)",
        "accent": "#EF4444",
        "filename": "voice_bd_female.wav",
        "text": "ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে।",
    },
    {
        "voice": "bd_male",
        "locale": "bn-BD",
        "label": "BD Male (Dhaka)",
        "accent": "#F59E0B",
        "filename": "voice_bd_male.wav",
        "text": "বাংলা ভাষা আমাদের গর্ব আর ভালোবাসার প্রতীক।",
    },
    {
        "voice": "in_female",
        "locale": "bn-IN",
        "label": "IN Female (Kolkata)",
        "accent": "#10B981",
        "filename": "voice_in_female.wav",
        "text": "কলকাতার সকালে গরম চায়ের গন্ধ মন ভরে দেয়।",
    },
    {
        "voice": "in_male",
        "locale": "bn-IN",
        "label": "IN Male (Kolkata)",
        "accent": "#3B82F6",
        "filename": "voice_in_male.wav",
        "text": "শব্দ সম্পূর্ণ অফলাইনে বাংলা কথা বলতে পারে।",
    },
)

SENSE_SHOWCASE_PROBES: tuple[dict[str, str], ...] = (
    {"id": "mode_bn", "mode": "<bn>", "tag": "Romanized -> Bangla", "src": "ami banglay gan gai, amar desh khub sundor"},
    {"id": "mode_mix", "mode": "<mix>", "tag": "Code-Mix Preserve", "src": "ajke office e meeting ache, pdf ta email kore dio"},
    {"id": "dialect_barishal", "mode": "<dialect>", "region": "Barishal", "tag": "Dialect: Barishal", "src": "মুই আইজ বাজারে যামু না, মোর শরীরডা ভালো না।"},
    {"id": "dialect_chittagong", "mode": "<dialect>", "region": "Chittagong", "tag": "Dialect: Chittagong", "src": "আঁই আইজকা বাইত যাইয়ুম, আঁর কাম আছে।"},
    {"id": "dialect_mymensingh", "mode": "<dialect>", "region": "Mymensingh", "tag": "Dialect: Mymensingh", "src": "আইজকা আমরার বাড়িত মেহমান আইবো, রান্দা শেষ অইছে নি?"},
    {"id": "dialect_noakhali", "mode": "<dialect>", "region": "Noakhali", "tag": "Dialect: Noakhali", "src": "আঁই হেতেরে কইছি আইজকা বাজারত যাইতে অইবো।"},
    {"id": "dialect_sylhet", "mode": "<dialect>", "region": "Sylhet", "tag": "Dialect: Sylhet", "src": "আমি আইজ বারিত যাইমু, তুমার লগে মাত আছে।"},
    {"id": "mode_fix", "mode": "<fix>", "tag": "OCR/ASR Repair", "src": "আজি বাকলাদেশের আাকাশ খুর সুনদর।"},
    {"id": "mode_roman", "mode": "<roman>", "tag": "Bangla -> Banglish", "src": "আমি বাংলায় গান গাই।"},
    {"id": "mode_norm", "mode": "<norm>", "tag": "Spoken Norm", "src": "৳১,২৫,০০০.৫০ টাকা ০৭/১২/২০২৬ তারিখে জমা হয়েছে।"},
    {"id": "mode_g2p", "mode": "<g2p>", "tag": "Neural G2P", "src": "বাংলাদেশের স্বাধীনতা"},
    {"id": "mode_en", "mode": "<en>", "tag": "Bangla -> English", "src": "বাংলা ভাষা আমাদের মাতৃভাষা।"},
    {"id": "mode_register", "mode": "<register>", "tag": "Register Shift", "src": "আমি এখন বাড়ি যাচ্ছি।"},
    {"id": "mode_punct", "mode": "<punct>", "tag": "Punct Restore", "src": "তুমি কেমন আছ আমি ভালো আছি তুমি কোথায় যাচ্ছ"},
    {"id": "edge_code_mix_slang", "mode": "<mix>", "tag": "Edge: Dense Mix", "src": "bro server ta crash korse, 500 error dicche, quick fix lagbe!"},
    {"id": "edge_conjunct_fix", "mode": "<fix>", "tag": "Edge: Conjuncts", "src": "উচ্ছ্বাস ও বৈশিষ্ট্য আমাদের স্বাস্থ্যের জনয জরুরি।"},
)

OCR_SHOWCASE_SPECS: tuple[dict[str, str], ...] = (
    {
        "id": "crisp_ui",
        "badge": "CRISP UI",
        "title": "High-DPI Bangla UI Banner",
        "accent": "#3B82F6",
        "text": "শব্দ সম্পূর্ণ অফলাইনে বাংলা পড়তে পারে",
    },
    {
        "id": "printed_multifont",
        "badge": "MULTI-FONT PRINT",
        "title": "Serif Editorial Print Line",
        "accent": "#10B981",
        "text": "ঢাকা ও কলকাতার সাহিত্যে বাংলা ভাষার ঐতিহ্য",
    },
    {
        "id": "wild_camera",
        "badge": "WILD CAMERA AUG",
        "title": "Skew + Shadow + Blur + Paper Grain",
        "accent": "#F59E0B",
        "text": "বাংলাদেশের স্বাধীনতা দিবস ছাব্বিশে মার্চ",
    },
    {
        "id": "adversarial_scan",
        "badge": "ADVERSARIAL SCAN",
        "title": "Dark Inverted / Low-Contrast Stress",
        "accent": "#EF4444",
        "text": "স্বাস্থ্য ও শিক্ষাই জাতির উন্নতির মূল ভিত্তি",
    },
)

_FORBIDDEN_SVG_RE = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Strict JSON / XML / Dependency Utilities
# ---------------------------------------------------------------------------


def _esc(val: Any) -> str:
    return escape(str(val), quote=True).replace("\u2014", "-")


def _write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_finite(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if "\u2014" in text:
        text = text.replace("\u2014", "-")
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def validate_svg_strict(svg_text: str, name: str) -> None:
    """Assert SVG is strict valid XML, zero em-dashes, and zero NaN/Infinity tokens."""
    if "\u2014" in svg_text:
        raise ValueError(f"{name}: forbidden em-dash detected in SVG")
    root = ET.fromstring(svg_text)
    if not root.tag.endswith("svg"):
        raise ValueError(f"{name}: root tag is not <svg>: {root.tag!r}")
    for elem in root.iter():
        for piece in (elem.text, elem.tail):
            if piece and _FORBIDDEN_SVG_RE.search(piece):
                raise ValueError(f"{name}: forbidden numeric token in text {piece!r}")
        for ak, av in elem.attrib.items():
            if _FORBIDDEN_SVG_RE.search(av):
                raise ValueError(f"{name}: forbidden numeric token in {ak}={av!r}")


def _ensure_colab_deps(*, include_hf_ear: bool = False) -> None:
    """Install required Python & Linux font/RAQM packages on Colab when running live."""
    if sys.platform.startswith("linux") and shutil.which("apt-get"):
        font_hits = list(Path("/usr/share/fonts").glob("**/Noto*Bengali*.ttf")) + list(
            Path("/usr/share/fonts").glob("**/Lohit*Bengali*.ttf")
        )
        need_apt = not font_hits
        try:
            from PIL import features as pil_features

            if not pil_features.check("raqm"):
                need_apt = True
        except Exception:
            need_apt = True
        if need_apt:
            print("[showcase] Installing Linux Bengali fonts + libraqm-dev via apt-get...", flush=True)
            subprocess.run(["apt-get", "update", "-qq"], check=False)
            subprocess.run(
                [
                    "apt-get",
                    "install",
                    "-y",
                    "-qq",
                    "fonts-noto-core",
                    "fonts-lohit-beng-bengali",
                    "libraqm-dev",
                ],
                check=False,
            )

    pkgs = [
        ("onnxruntime", "onnxruntime"),
        ("numpy", "numpy"),
        ("PIL", "Pillow"),
        ("scipy", "scipy"),
    ]
    if include_hf_ear:
        pkgs.extend([
            ("huggingface_hub", "huggingface_hub"),
            ("pyarrow", "pyarrow"),
            ("soundfile", "soundfile"),
        ])
    missing = []
    for mod, pkg in pkgs:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[showcase] Installing pip packages: {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


# ---------------------------------------------------------------------------
# Pure-Python Minimal PNG Generator (for --dry-run zero-dep valid PNG embeds)
# ---------------------------------------------------------------------------


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _encode_pure_rgb_png_b64(width: int, height: int, rgb_rows: list[bytes]) -> str:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + row for row in rgb_rows)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=6))
        + _png_chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _make_dry_run_strip_png_b64(seed: int, dark: bool = False) -> str:
    w, h = 160, 28
    rng = random.Random(seed)
    bg = (22, 30, 46) if dark else (246, 248, 252)
    fg = (232, 238, 248) if dark else (22, 32, 48)
    rows: list[bytes] = []
    for y in range(h):
        buf = bytearray()
        for x in range(w):
            # Subtle matra bar + glyph stroke pattern for dry-run visual preview
            is_matra = (y == 7 and 10 <= x <= w - 10)
            is_glyph = (8 <= y <= 20 and 12 <= x <= w - 12 and ((x * 7 + y * 3 + seed) % 11 < 4))
            px = fg if (is_matra or is_glyph) else bg
            jitter = rng.randint(-4, 4)
            buf.extend((
                max(0, min(255, px[0] + jitter)),
                max(0, min(255, px[1] + jitter)),
                max(0, min(255, px[2] + jitter)),
            ))
        rows.append(bytes(buf))
    return _encode_pure_rgb_png_b64(w, h, rows)


# ---------------------------------------------------------------------------
# Signal Analysis for Voice v2.0 (Mel Spectrogram + Autocorrelation F0 + Env)
# ---------------------------------------------------------------------------


def _trim_silence_pcm(pcm: Any, sr: int = 24000, thresh: float = 0.008, margin_ms: int = 80) -> Any:
    import numpy as np

    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    idx = np.flatnonzero(np.abs(arr) >= thresh)
    if idx.size == 0:
        return arr
    pad = int(sr * margin_ms / 1000.0)
    s0 = max(0, int(idx[0]) - pad)
    s1 = min(arr.size, int(idx[-1]) + pad + 1)
    return arr[s0:s1]


def _extract_voice_visual_features(
    pcm: Any,
    sr: int = 24000,
    n_mel_bins: int = 32,
    target_cols: int = 64,
    env_bins: int = 96,
) -> dict[str, Any]:
    """Compute real 24 kHz log-mel heatmap, autocorrelation F0 contour (Hz), and waveform envelope."""
    import numpy as np

    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    n = int(arr.size)
    dur_s = n / float(max(sr, 1))
    peak = float(np.max(np.abs(arr))) if n else 0.0
    rms = float(np.sqrt(np.mean(arr * arr))) if n else 0.0
    rms_dbfs = round(20.0 * math.log10(max(rms, 1e-7)), 2)

    # 1. Waveform min/max envelope
    env_min: list[float] = []
    env_max: list[float] = []
    scale_peak = max(peak, 1e-4)
    for b in range(env_bins):
        i0 = int(b * n / env_bins)
        i1 = max(i0 + 1, int((b + 1) * n / env_bins))
        seg = arr[i0 : min(i1, n)]
        if seg.size == 0:
            env_min.append(0.0)
            env_max.append(0.0)
        else:
            env_min.append(round(float(np.min(seg)) / scale_peak, 4))
            env_max.append(round(float(np.max(seg)) / scale_peak, 4))

    # 2. Vectorized 24 kHz log-mel spectrogram (n_fft=1024, hop=256)
    n_fft = 1024
    hop = 256
    if n < n_fft:
        arr_pad = np.pad(arr, (0, n_fft - n))
    else:
        arr_pad = arr
    n_frames = max(1, (arr_pad.size - n_fft) // hop + 1)
    win = np.hanning(n_fft).astype(np.float32)
    frames_idx = np.arange(n_frames)[:, None] * hop + np.arange(n_fft)[None, :]
    framed = arr_pad[frames_idx] * win[None, :]
    mag2 = np.abs(np.fft.rfft(framed, n=n_fft, axis=-1)) ** 2  # (T, 513)

    # HTK mel filterbank [40 Hz .. 10000 Hz]
    def _hz2mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel2hz(m: float) -> float:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    m_pts = np.linspace(_hz2mel(40.0), _hz2mel(min(10000.0, sr * 0.5)), n_mel_bins + 2)
    hz_pts = np.array([_mel2hz(float(m)) for m in m_pts], dtype=np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr)).astype(np.float32)
    fb = np.zeros((n_mel_bins, freqs.size), dtype=np.float32)
    for m in range(n_mel_bins):
        lo, mid, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - lo) / max(float(mid - lo), 1e-6)
        dn = (hi - freqs) / max(float(hi - mid), 1e-6)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    mel_e = np.maximum(mag2 @ fb.T, 1e-8)
    log_mel = np.log10(mel_e)  # (T, n_mel_bins)
    # Normalize to [0, 1] using robust 5th..99.5th percentile
    lo_q = float(np.percentile(log_mel, 5.0))
    hi_q = float(np.percentile(log_mel, 99.5))
    norm_mel = np.clip((log_mel - lo_q) / max(hi_q - lo_q, 1e-5), 0.0, 1.0)

    # Downsample time axis cleanly to target_cols
    col_indices = np.linspace(0, n_frames - 1, target_cols)
    mel_grid: list[list[float]] = []
    for c_idx in range(target_cols):
        f0 = int(math.floor(float(col_indices[c_idx])))
        f1 = min(n_frames - 1, f0 + 1)
        alpha = float(col_indices[c_idx]) - f0
        vec = (1.0 - alpha) * norm_mel[f0] + alpha * norm_mel[f1]
        mel_grid.append([round(float(v), 3) for v in vec.tolist()])

    # 3. Autocorrelation F0 pitch track aligned to target_cols (70..420 Hz)
    f0_win = 1024
    min_lag = max(1, int(sr / 420.0))
    max_lag = min(f0_win // 2 - 1, int(sr / 70.0))
    raw_f0: list[float | None] = []
    energy_floor = max(rms * 0.20, 0.008)
    for c_idx in range(target_cols):
        center = int((c_idx + 0.5) * arr_pad.size / target_cols)
        s0 = max(0, min(arr_pad.size - f0_win, center - f0_win // 2))
        seg = arr_pad[s0 : s0 + f0_win]
        seg = seg - float(np.mean(seg))
        seg_rms = float(np.sqrt(np.mean(seg * seg)))
        if seg_rms < energy_floor:
            raw_f0.append(None)
            continue
        spec = np.fft.rfft(seg, n=2 * f0_win)
        ac = np.fft.irfft(spec * np.conj(spec), n=2 * f0_win)[: max_lag + 1]
        ac0 = float(ac[0])
        if ac0 <= 1e-9:
            raw_f0.append(None)
            continue
        ac_norm = ac / ac0
        sub = ac_norm[min_lag : max_lag + 1]
        best_rel = int(np.argmax(sub))
        best_r = float(sub[best_rel])
        if best_r < 0.35:
            raw_f0.append(None)
            continue
        lag = min_lag + best_rel
        # Parabolic peak refinement
        if min_lag < lag < max_lag:
            y_m, y_0, y_p = float(ac_norm[lag - 1]), float(ac_norm[lag]), float(ac_norm[lag + 1])
            denom = y_m - 2.0 * y_0 + y_p
            shift = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-9 else 0.0
            lag_f = lag + max(-0.5, min(0.5, shift))
        else:
            lag_f = float(lag)
        hz = sr / max(lag_f, 1.0)
        raw_f0.append(round(hz, 1) if 70.0 <= hz <= 420.0 else None)

    # 3-point median smoothing over voiced neighbors to suppress isolated octave glitches
    smooth_f0: list[float | None] = []
    for i, val in enumerate(raw_f0):
        if val is None:
            smooth_f0.append(None)
            continue
        neigh = sorted(v for v in raw_f0[max(0, i - 1) : min(len(raw_f0), i + 2)] if v is not None)
        smooth_f0.append(neigh[len(neigh) // 2] if neigh else val)

    voiced = [v for v in smooth_f0 if v is not None]
    mean_f0 = round(sum(voiced) / len(voiced), 1) if voiced else 0.0
    min_f0 = round(min(voiced), 1) if voiced else 0.0
    max_f0 = round(max(voiced), 1) if voiced else 0.0

    return {
        "duration_s": round(dur_s, 3),
        "peak_amp": round(peak, 4),
        "rms_dbfs": rms_dbfs,
        "mel_bins": n_mel_bins,
        "mel_cols": target_cols,
        "mel_grid": mel_grid,  # shape [cols][bins] in [0, 1]
        "f0_hz": smooth_f0,  # len == target_cols (float | None)
        "f0_mean_hz": mean_f0,
        "f0_min_hz": min_f0,
        "f0_max_hz": max_f0,
        "voiced_ratio": round(len(voiced) / max(len(smooth_f0), 1), 3),
        "env_min": env_min,
        "env_max": env_max,
    }


# ---------------------------------------------------------------------------
# Pure-Python Editorial SVG Renderers (Valid XML, 0 Em-Dashes, Dark Obsidian)
# ---------------------------------------------------------------------------


def _magma_hex(t: float) -> str:
    """Perceptually rich magma-obsidian color ramp in [0, 1] matching dark theme."""
    v = max(0.0, min(1.0, float(t)))
    stops = (
        (0.00, (11, 17, 34)),
        (0.22, (42, 23, 84)),
        (0.46, (124, 34, 114)),
        (0.70, (214, 68, 82)),
        (0.88, (248, 152, 62)),
        (1.00, (252, 234, 168)),
    )
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if v <= t1:
            a = (v - t0) / max(t1 - t0, 1e-6)
            r = int(round(c0[0] + a * (c1[0] - c0[0])))
            g = int(round(c0[1] + a * (c1[1] - c0[1])))
            b = int(round(c0[2] + a * (c1[2] - c0[2])))
            return f"#{r:02X}{g:02X}{b:02X}"
    return "#FCEAA8"


def _svg_canvas_open(w: int, h: int, aria: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{_esc(aria)}">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        f'      <stop offset="0%" stop-color="{THEME["bg0"]}"/>',
        f'      <stop offset="52%" stop-color="{THEME["bg1"]}"/>',
        f'      <stop offset="100%" stop-color="{THEME["bg2"]}"/>',
        "    </linearGradient>",
        '    <linearGradient id="matraGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#EF4444"/>',
        '      <stop offset="35%" stop-color="#F59E0B"/>',
        '      <stop offset="70%" stop-color="#10B981"/>',
        '      <stop offset="100%" stop-color="#3B82F6"/>',
        "    </linearGradient>",
        '    <pattern id="archGrid" width="40" height="40" patternUnits="userSpaceOnUse">',
        f'      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="{THEME["grid"]}" stroke-width="0.7" opacity="0.45"/>',
        "    </pattern>",
        "  </defs>",
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#bgGrad)"/>',
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#archGrid)"/>',
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="15" fill="none" stroke="{THEME["border_hi"]}" stroke-width="1.3"/>',
        f'  <rect x="28" y="20" width="{w - 56}" height="3" rx="1.5" fill="url(#matraGrad)"/>',
    ]


def render_live_voice_spectrogram_svg(voice_payload: dict[str, Any]) -> str:
    """Render 2x2 speaker waveform + 24 kHz log-mel spectrogram + F0 pitch contour SVG."""
    w, h = 1160, 680
    dry_run = bool(voice_payload.get("dry_run", False))
    samples = list(voice_payload.get("samples") or [])
    subtitle = (
        "DRY-RUN SYNTHETIC PREVIEW (run without --dry-run on Colab CPU for real Voice v2.0 WAVs)"
        if dry_run
        else "Live 1-Thread CPU ONNX Inference: shobdo-voice-v2-pro-int8.onnx (9.95 MB, 24 kHz, 4 Speakers)"
    )

    lines = _svg_canvas_open(w, h, "Shobdo Voice v2.0 Live 24 kHz Spectrogram and F0 Pitch Contours")
    lines.extend([
        f'  <text x="34" y="54" font-family="{FONT_SANS}" font-size="20" font-weight="800" fill="{THEME["ink"]}">Shobdo Voice v2.0: 24 kHz Waveforms, Mel-Spectrograms &amp; F0</text>',
        f'  <text x="34" y="76" font-family="{FONT_MONO}" font-size="11.5" fill="{THEME["muted"]}">{_esc(subtitle)}</text>',
    ])

    # Legend pills top-right
    lines.extend([
        f'  <rect x="850" y="34" width="136" height="24" rx="12" fill="{THEME["card_hi"]}" stroke="{THEME["border_hi"]}" stroke-width="1"/>',
        f'  <circle cx="866" cy="46" r="4" fill="{THEME["cyan"]}"/>',
        f'  <text x="878" y="50" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{THEME["ink"]}">F0 Pitch (Hz)</text>',
        f'  <rect x="996" y="34" width="132" height="24" rx="12" fill="{THEME["card_hi"]}" stroke="{THEME["border_hi"]}" stroke-width="1"/>',
        f'  <rect x="1008" y="42" width="14" height="8" rx="2" fill="#D64452"/>',
        f'  <text x="1029" y="50" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{THEME["ink"]}">Log-Mel (24k)</text>',
    ])

    card_w, card_h = 540.0, 266.0
    positions = [(32.0, 96.0), (588.0, 96.0), (32.0, 380.0), (588.0, 380.0)]

    for idx, sample in enumerate(samples[:4]):
        cx, cy = positions[idx]
        accent = str(sample.get("accent", THEME["voice"]))
        label = str(sample.get("label", sample.get("voice", f"speaker_{idx}")))
        locale = str(sample.get("locale", "bn"))
        text_bn = str(sample.get("text", ""))
        dur_s = float(sample.get("duration_s", 0.0))
        rt_x = float(sample.get("realtime_x", 0.0))
        wav_kb = float(sample.get("wav_kb", 0.0))
        f0_mean = float(sample.get("f0_mean_hz", 0.0))

        lines.extend([
            f'  <rect x="{cx:.1f}" y="{cy:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" rx="12" fill="{THEME["card"]}" stroke="{THEME["border"]}" stroke-width="1.2"/>',
            f'  <rect x="{cx + 14:.1f}" y="{cy:.1f}" width="92" height="3" rx="1.5" fill="{accent}"/>',
            f'  <text x="{cx + 16:.1f}" y="{cy + 25:.1f}" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="{THEME["ink"]}">{_esc(label)}</text>',
            f'  <rect x="{cx + 190:.1f}" y="{cy + 11:.1f}" width="54" height="18" rx="9" fill="{accent}" opacity="0.22"/>',
            f'  <text x="{cx + 217:.1f}" y="{cy + 23.5:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{accent}">{_esc(locale)}</text>',
            f'  <text x="{cx + card_w - 14:.1f}" y="{cy + 24:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{THEME["silver"]}">{dur_s:.2f}s | {rt_x:.1f}x RT | {wav_kb:.0f} KB | F0 {f0_mean:.0f} Hz</text>',
            f'  <text x="{cx + 16:.1f}" y="{cy + 46:.1f}" font-family="{FONT_BENGALI}" font-size="13" fill="{THEME["silver"]}">{_esc(text_bn)}</text>',
        ])

        # Waveform box
        wx, wy, ww, wh = cx + 16.0, cy + 56.0, card_w - 58.0, 44.0
        lines.append(
            f'  <rect x="{wx:.1f}" y="{wy:.1f}" width="{ww:.1f}" height="{wh:.1f}" rx="6" fill="{THEME["bg0"]}" stroke="{THEME["border"]}" stroke-width="0.8"/>'
        )
        mid_y = wy + wh * 0.5
        lines.append(
            f'  <line x1="{wx:.1f}" y1="{mid_y:.1f}" x2="{wx + ww:.1f}" y2="{mid_y:.1f}" stroke="{THEME["grid"]}" stroke-width="0.8"/>'
        )
        env_min = sample.get("env_min") or []
        env_max = sample.get("env_max") or []
        n_env = min(len(env_min), len(env_max))
        if n_env > 1:
            dx = ww / float(n_env)
            bar_w = max(1.2, dx * 0.72)
            for bi in range(n_env):
                hi = max(-1.0, min(1.0, float(env_max[bi])))
                lo = max(-1.0, min(1.0, float(env_min[bi])))
                y_top = mid_y - hi * (wh * 0.44)
                y_bot = mid_y - lo * (wh * 0.44)
                bh = max(1.2, y_bot - y_top)
                bx = wx + bi * dx
                lines.append(
                    f'  <rect x="{bx:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="0.6" fill="{accent}" opacity="0.86"/>'
                )

        # Spectrogram heatmap + F0 overlay box
        sx, sy, sw, sh = cx + 16.0, cy + 108.0, card_w - 58.0, 142.0
        lines.append(
            f'  <rect x="{sx:.1f}" y="{sy:.1f}" width="{sw:.1f}" height="{sh:.1f}" rx="6" fill="#0B1122" stroke="{THEME["border"]}" stroke-width="0.9"/>'
        )
        mel_grid = sample.get("mel_grid") or []
        n_cols = len(mel_grid)
        n_bins = len(mel_grid[0]) if n_cols > 0 else 0
        if n_cols > 0 and n_bins > 0:
            # Render 16 crisp vertical mel bands so vector SVG stays lightweight (~170 KB)
            band_step = max(1, n_bins // 16)
            n_bands = max(1, (n_bins + band_step - 1) // band_step)
            cw = sw / float(n_cols)
            ch = sh / float(n_bands)
            for ci, col in enumerate(mel_grid):
                rx = sx + ci * cw
                for bi in range(n_bands):
                    b0 = bi * band_step
                    b1 = min(n_bins, b0 + band_step)
                    val = sum(float(col[k]) for k in range(b0, b1)) / float(max(b1 - b0, 1))
                    if val < 0.10:
                        continue
                    ry = sy + sh - (bi + 1) * ch
                    lines.append(
                        f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{cw + 0.4:.1f}" height="{ch + 0.4:.1f}" fill="{_magma_hex(val)}"/>'
                    )

        # F0 contour polyline overlay (70..400 Hz mapped onto spectrogram height)
        f0_track = sample.get("f0_hz") or []
        if f0_track:
            seg_pts: list[str] = []
            n_f0 = len(f0_track)

            def _flush_f0(pts: list[str]) -> None:
                if len(pts) >= 2:
                    p_str = " ".join(pts)
                    lines.append(
                        f'  <polyline points="{p_str}" fill="none" stroke="#070B19" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round" opacity="0.75"/>'
                    )
                    lines.append(
                        f'  <polyline points="{p_str}" fill="none" stroke="{THEME["cyan"]}" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round"/>'
                    )
                elif len(pts) == 1:
                    px_s, py_s = pts[0].split(",")
                    lines.append(f'  <circle cx="{px_s}" cy="{py_s}" r="2.0" fill="{THEME["cyan"]}"/>')

            for fi, hz in enumerate(f0_track):
                if hz is None or not math.isfinite(float(hz)):
                    _flush_f0(seg_pts)
                    seg_pts = []
                    continue
                fx = sx + (fi + 0.5) * (sw / float(max(n_f0, 1)))
                frac = max(0.0, min(1.0, (float(hz) - 60.0) / 360.0))
                fy = sy + sh - frac * (sh - 8.0) - 4.0
                seg_pts.append(f"{fx:.1f},{fy:.1f}")
            _flush_f0(seg_pts)

        # Right-side F0 Hz axis labels
        ax_x = sx + sw + 6.0
        for hz_tick, y_frac in ((400, 0.06), (250, 0.48), (100, 0.90)):
            ty = sy + sh * y_frac
            lines.append(
                f'  <text x="{ax_x:.1f}" y="{ty:.1f}" font-family="{FONT_MONO}" font-size="9" fill="{THEME["dim"]}">{hz_tick}</text>'
            )
        lines.append(
            f'  <text x="{ax_x:.1f}" y="{wy + 25:.1f}" font-family="{FONT_MONO}" font-size="8.5" fill="{THEME["dim"]}">AMP</text>'
        )

    lines.append(
        f'  <text x="34" y="{h - 14}" font-family="{FONT_MONO}" font-size="10" fill="{THEME["dim"]}">Shobdo Edge-AI Lab | 100% Local Offline 24 kHz PCM | 0 ConvInteger | SHA-256 Verified</text>'
    )
    lines.append("</svg>\n")
    svg = "\n".join(lines)
    validate_svg_strict(svg, "v2_live_voice_spectrogram.svg")
    return svg


def render_live_ocr_gallery_svg(ocr_payload: dict[str, Any]) -> str:
    """Render live Read v2.1 visual OCR gallery with base64-embedded PNG strips + predictions."""
    w, h = 1160, 660
    dry_run = bool(ocr_payload.get("dry_run", False))
    samples = list(ocr_payload.get("samples") or [])
    subtitle = (
        "DRY-RUN SYNTHETIC PREVIEW (run without --dry-run on Colab CPU for real HarfBuzz + Read v2.1 ONNX strips)"
        if dry_run
        else "Live 1-Thread CPU ONNX Inference: DBNet-Lite + SVTR-LCNet (6.19 MB, 0 SGM, 0 ConvInteger) + CalibratedRepairGuard"
    )

    lines = _svg_canvas_open(w, h, "Shobdo Read v2.1 Live Visual OCR Gallery")
    lines.extend([
        f'  <text x="34" y="54" font-family="{FONT_SANS}" font-size="22" font-weight="800" fill="{THEME["ink"]}">Shobdo Read v2.1: Live Bangla OCR Visual Gallery &amp; Stress Specimens</text>',
        f'  <text x="34" y="76" font-family="{FONT_MONO}" font-size="11.5" fill="{THEME["muted"]}">{_esc(subtitle)}</text>',
    ])

    row_y0 = 96.0
    row_h = 128.0
    row_gap = 12.0
    card_w = w - 64.0

    for idx, item in enumerate(samples[:4]):
        ry = row_y0 + idx * (row_h + row_gap)
        accent = str(item.get("accent", THEME["read"]))
        badge = str(item.get("badge", "SPECIMEN"))
        title = str(item.get("title", ""))
        gt = str(item.get("ground_truth", ""))
        pred = str(item.get("pred_final", item.get("pred_raw", "")))
        conf = float(item.get("conf", 0.0))
        cer_pct = float(item.get("cer_pct", 0.0))
        lat_ms = float(item.get("latency_ms", 0.0))
        guard_reason = str(item.get("guard_reason", "bypass"))
        tess_txt = item.get("tesseract_pred")
        img_uri = str(item.get("png_data_uri", ""))

        lines.extend([
            f'  <rect x="32" y="{ry:.1f}" width="{card_w:.1f}" height="{row_h:.1f}" rx="12" fill="{THEME["card"]}" stroke="{THEME["border"]}" stroke-width="1.2"/>',
            f'  <rect x="32" y="{ry + 12:.1f}" width="4" height="{row_h - 24:.1f}" rx="2" fill="{accent}"/>',
            f'  <rect x="48" y="{ry + 12:.1f}" width="136" height="20" rx="10" fill="{accent}" opacity="0.22"/>',
            f'  <text x="116" y="{ry + 25.5:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{accent}">{_esc(badge)}</text>',
            f'  <text x="196" y="{ry + 26:.1f}" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{THEME["ink"]}">{_esc(title)}</text>',
            f'  <text x="{32 + card_w - 16:.1f}" y="{ry + 25:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{THEME["silver"]}">CER {cer_pct:.2f}% | Conf {conf:.3f} | {lat_ms:.1f} ms | Guard: {_esc(guard_reason)}</text>',
        ])

        # Left visual image frame (actual embedded base64 PNG)
        ix, iy, iw, ih = 48.0, ry + 42.0, 420.0, 72.0
        lines.append(
            f'  <rect x="{ix:.1f}" y="{iy:.1f}" width="{iw:.1f}" height="{ih:.1f}" rx="8" fill="{THEME["bg0"]}" stroke="{THEME["border_hi"]}" stroke-width="1"/>'
        )
        if img_uri.startswith("data:image/png;base64,"):
            lines.append(
                f'  <image x="{ix + 6:.1f}" y="{iy + 6:.1f}" width="{iw - 12:.1f}" height="{ih - 12:.1f}" preserveAspectRatio="xMidYMid meet" href="{img_uri}"/>'
            )

        # Right side-by-side text predictions
        tx = 486.0
        lines.extend([
            f'  <text x="{tx:.1f}" y="{ry + 54:.1f}" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{THEME["muted"]}">GROUND TRUTH</text>',
            f'  <text x="{tx + 104:.1f}" y="{ry + 55:.1f}" font-family="{FONT_BENGALI}" font-size="14" fill="{THEME["silver"]}">{_esc(gt)}</text>',
            f'  <text x="{tx:.1f}" y="{ry + 83:.1f}" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{THEME["sense_hi"]}">SHOBDO v2.1</text>',
            f'  <text x="{tx + 104:.1f}" y="{ry + 84:.1f}" font-family="{FONT_BENGALI}" font-size="14" font-weight="700" fill="{THEME["ink"]}">{_esc(pred)}</text>',
        ])
        if tess_txt is not None:
            tess_cer = float(item.get("tesseract_cer_pct", 0.0))
            lines.extend([
                f'  <text x="{tx:.1f}" y="{ry + 110:.1f}" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{THEME["ear_hi"]}">TESS 5 (ben)</text>',
                f'  <text x="{tx + 104:.1f}" y="{ry + 111:.1f}" font-family="{FONT_BENGALI}" font-size="13" fill="{THEME["muted"]}">{_esc(str(tess_txt))} ({tess_cer:.1f}% CER)</text>',
            ])
        else:
            meta_note = str(item.get("aug_summary", "HarfBuzz RAQM rendered input | H=48 bilinear CHW | CTC greedy"))
            for raw_op, short_op in (
                ("affine_skew_shear", "skew/shear"),
                ("stroke_width_jitter", "stroke jitter"),
                ("uneven_illumination_shadow", "shadow"),
                ("paper_grain", "grain"),
                ("gaussian_defocus", "defocus"),
            ):
                meta_note = meta_note.replace(raw_op, short_op)
            if len(meta_note) > 96:
                meta_note = meta_note[:93].rstrip(" ,|") + "..."
            lines.extend([
                f'  <text x="{tx:.1f}" y="{ry + 110:.1f}" font-family="{FONT_MONO}" font-size="9.5" fill="{THEME["dim"]}">{_esc(meta_note)}</text>',
            ])

    lines.append(
        f'  <text x="34" y="{h - 14}" font-family="{FONT_MONO}" font-size="10" fill="{THEME["dim"]}">Shobdo Read v2.1 | Embedded Base64 PNG Input Strips + Live ONNX CTC Predictions | 0 ConvInteger</text>'
    )
    lines.append("</svg>\n")
    svg = "\n".join(lines)
    validate_svg_strict(svg, "v2_live_ocr_gallery.svg")
    return svg


# ---------------------------------------------------------------------------
# Live ONNX Execution Stages (Voice, Sense, Read, Ear)
# ---------------------------------------------------------------------------


class _DecStepCounter:
    """Lightweight transparent proxy counting autoregressive SenseONNX decoder steps."""

    def __init__(self, session: Any, eos_id: int) -> None:
        self._sess = session
        self._eos_id = int(eos_id)
        self.generated_tokens = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sess, name)

    def run(self, output_names: Any, input_feed: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        import numpy as np

        outs = self._sess.run(output_names, input_feed, *args, **kwargs)
        self.generated_tokens += int(int(np.argmax(outs[0][0])) != self._eos_id)
        return outs


def _run_live_voice_showcase(voice_engine: Any, out_dir: Path) -> tuple[dict[str, Any], list[tuple[dict[str, str], Any, int]]]:
    from shobdo import write_pcm16_wav

    audio_dir = out_dir / "docs" / "samples" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Warm up ONNX Runtime once before timing
    voice_engine.speak("বাংলা।", voice="bd_female")

    samples_meta: list[dict[str, Any]] = []
    synth_clips: list[tuple[dict[str, str], Any, int]] = []
    for spec in VOICE_SHOWCASE_SPECS:
        t0 = time.perf_counter()
        pcm, sr = voice_engine.speak(spec["text"], voice=spec["voice"], speed=1.0)
        wall_s = time.perf_counter() - t0
        pcm_trim = _trim_silence_pcm(pcm, sr=sr)
        wav_path = audio_dir / spec["filename"]
        write_pcm16_wav(wav_path, pcm_trim, sample_rate=sr)
        wav_bytes = wav_path.stat().st_size

        vis = _extract_voice_visual_features(pcm_trim, sr=sr)
        dur_s = max(float(vis["duration_s"]), 1e-4)
        ph = phonemize(spec["text"], rules="v2", schema=2, normalize=True)

        rec = {
            **spec,
            "sample_rate": sr,
            "rel_wav_path": f"docs/samples/audio/{spec['filename']}",
            "wav_bytes": wav_bytes,
            "wav_kb": round(wav_bytes / 1024.0, 2),
            "synth_ms": round(wall_s * 1000.0, 2),
            "rtf": round(wall_s / dur_s, 4),
            "realtime_x": round(dur_s / max(wall_s, 1e-6), 1),
            "phoneme_tokens": len(ph.ids),
            **vis,
        }
        samples_meta.append(rec)
        synth_clips.append((spec, pcm_trim, sr))
        print(
            f"[showcase:voice] {spec['voice']:9s} {dur_s:.2f}s ({rec['wav_kb']:.1f} KB) in {rec['synth_ms']:.1f} ms "
            f"({rec['realtime_x']:.1f}x RT, F0={rec['f0_mean_hz']:.0f} Hz)",
            flush=True,
        )

    return {
        "dry_run": False,
        "model": "shobdo-voice-v2-pro-int8.onnx",
        "sample_rate": 24000,
        "samples": samples_meta,
    }, synth_clips


def _run_live_sense_showcase(sense_engine: Any) -> dict[str, Any]:
    eos_id = int((sense_engine.meta.get("config") or {}).get("eos_id", 1))
    orig_dec = sense_engine.dec
    counter = _DecStepCounter(orig_dec, eos_id=eos_id)
    sense_engine.dec = counter

    try:
        # Warm up encoder/decoder
        sense_engine.run("ami", mode="<bn>", max_new_tokens=16)

        results: list[dict[str, Any]] = []
        tot_toks = 0
        tot_s = 0.0
        for probe in SENSE_SHOWCASE_PROBES:
            counter.generated_tokens = 0
            t0 = time.perf_counter()
            out = sense_engine.run(probe["src"], mode=probe["mode"], max_new_tokens=96)
            dt = time.perf_counter() - t0
            gen_toks = max(1, counter.generated_tokens)
            tot_toks += gen_toks
            tot_s += dt
            rec = {
                **probe,
                "output": out,
                "latency_ms": round(dt * 1000.0, 2),
                "generated_tokens": gen_toks,
                "tokens_per_sec": round(gen_toks / max(dt, 1e-6), 1),
                "valid_nfc": is_valid_bengali_nfc(out) if probe["mode"] in ("<bn>", "<mix>", "<fix>", "<norm>", "<register>", "<punct>") else True,
            }
            results.append(rec)
            print(
                f"[showcase:sense] {probe['mode']:10s} ({probe['tag']:20s}) {rec['latency_ms']:6.1f} ms "
                f"({rec['tokens_per_sec']:5.1f} tok/s) -> {out[:70]}",
                flush=True,
            )
    finally:
        sense_engine.dec = orig_dec

    return {
        "dry_run": False,
        "model": "shobdo-sense-{encoder,decoder}-int8.onnx",
        "modes_covered": sorted({p["mode"] for p in SENSE_SHOWCASE_PROBES}),
        "regions_covered": [p["region"] for p in SENSE_SHOWCASE_PROBES if "region" in p],
        "mean_tokens_per_sec": round(tot_toks / max(tot_s, 1e-6), 1),
        "probes": results,
    }


def _try_tesseract_ben(img: Any) -> str | None:
    if not shutil.which("tesseract"):
        return None
    try:
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_p = Path(tf.name)
        img.save(tmp_p, format="PNG")
        res = subprocess.run(
            ["tesseract", str(tmp_p), "stdout", "-l", "ben", "--psm", "7"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        tmp_p.unlink(missing_ok=True)
        if res.returncode == 0:
            return " ".join(res.stdout.split())
    except Exception:
        return None
    return None


def _run_live_ocr_showcase(read_engine: Any, sense_engine: Any, work_dir: Path) -> dict[str, Any]:
    import numpy as np
    from PIL import Image, ImageDraw, ImageEnhance, ImageFont

    from scripts.autoresearch_read_v21 import apply_wild_document_aug
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil

    assert_raqm_available()
    fonts = fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")
    if not fonts:
        raise RuntimeError("No Bengali TTF fonts available for Read v2.1 visual showcase")

    sans_font = next((f for f in fonts if "Sans" in f.name or "Hind" in f.name or "Anek" in f.name), fonts[0])
    serif_font = next((f for f in fonts if "Serif" in f.name or "Tiro" in f.name or "Lohit" in f.name), fonts[-1])

    guard = CalibratedRepairGuard.for_ocr()
    rng = random.Random(20261207)
    samples_out: list[dict[str, Any]] = []

    for spec in OCR_SHOWCASE_SPECS:
        sid = spec["id"]
        gt = spec["text"]
        aug_summary = ""
        if sid == "crisp_ui":
            img, gt_norm = render_bangla_line_pil(gt, sans_font, rng, target_h=48, max_w=540, augment=False)
            aug_summary = f"Font: {sans_font.name} | Clean UI render (augment=False)"
        elif sid == "printed_multifont":
            img, gt_norm = render_bangla_line_pil(gt, serif_font, rng, target_h=48, max_w=540, augment=False)
            aug_summary = f"Font: {serif_font.name} | Editorial print serif"
        elif sid == "wild_camera":
            base_img, gt_norm = render_bangla_line_pil(gt, sans_font, rng, target_h=48, max_w=540, augment=False)
            img, aug_meta = apply_wild_document_aug(base_img, random.Random(20261208), severity="eval_stress", return_meta=True)
            op_short = {
                "affine_skew_shear": "skew/shear",
                "stroke_width_jitter": "stroke jitter",
                "uneven_illumination_shadow": "shadow",
                "paper_grain": "grain",
                "gaussian_defocus": "defocus",
            }
            ops_str = ", ".join(op_short.get(op, op) for op in (aug_meta.get("ops") or []))
            aug_summary = f"Wild-Camera eval_stress: {ops_str}"
        else:
            # Dark-mode inverted / low-contrast adversarial scan
            font = ImageFont.truetype(str(sans_font), 28, layout_engine=ImageFont.Layout.RAQM)
            tmp = Image.new("RGB", (900, 120), (20, 26, 38))
            td = ImageDraw.Draw(tmp)
            x0, y0, x1, y1 = td.textbbox((16, 16), gt, font=font)
            w_im = min(540, max(64, int(x1 - x0) + 28))
            h_im = max(48, int(y1 - y0) + 18)
            img = Image.new("RGB", (w_im, h_im), (28, 34, 48))
            ImageDraw.Draw(img).text((14 - (x0 - 16), 9 - (y0 - 16)), gt, font=font, fill=(195, 204, 218))
            img = ImageEnhance.Contrast(img).enhance(0.75)
            new_w = max(8, min(540, int(round(img.width * (48.0 / max(img.height, 1))))))
            img = img.resize((new_w, 48), Image.Resampling.BILINEAR)
            gt_norm = gt
            aug_summary = f"Font: {sans_font.name} | Dark inverted polarity + 0.75x low contrast"

        # Run ReadONNX recognizer directly on exact H=48 line strip
        cw, ch = img.size
        flat_rgb = [v for pix in img.getdata() for v in pix]
        chw, out_h, out_w = resize_and_normalize_line_rgb(flat_rgb, cw, ch, target_h=48, max_w=640)
        rec_in = np.asarray(chw, dtype=np.float32).reshape(1, 3, out_h, out_w)
        t0 = time.perf_counter()
        lp = read_engine.rec.run(None, {"line_img": rec_in})[0][0]
        ids = np.argmax(lp, axis=-1).tolist()
        probs = np.exp(np.max(lp, axis=-1)).tolist()
        pred_raw, conf = ctc_decode_with_conf(list(zip(ids, probs)))
        lat_ms = (time.perf_counter() - t0) * 1000.0

        dec = guard.repair(pred_raw, lambda txt: sense_engine.run(txt, mode="<fix>", max_new_tokens=96), confidence=conf)
        pred_final = dec.text
        cer_raw = round(cer(gt_norm, pred_raw) * 100.0, 2)
        cer_final = round(cer(gt_norm, pred_final) * 100.0, 2)

        # Optional real Tesseract ben comparison
        tess_pred = _try_tesseract_ben(img)
        tess_cer = round(cer(gt_norm, tess_pred) * 100.0, 2) if tess_pred is not None else None

        # Base64 compact PNG strip
        bio = io.BytesIO()
        img.save(bio, format="PNG", optimize=True)
        b64_uri = "data:image/png;base64," + base64.b64encode(bio.getvalue()).decode("ascii")

        rec_out = {
            **spec,
            "ground_truth": gt_norm,
            "pred_raw": pred_raw,
            "pred_final": pred_final,
            "conf": round(float(conf), 4),
            "cer_raw_pct": cer_raw,
            "cer_pct": cer_final,
            "latency_ms": round(lat_ms, 2),
            "guard_reason": dec.reason,
            "guard_accepted": dec.accepted,
            "guard_bypassed": dec.bypassed,
            "tesseract_pred": tess_pred,
            "tesseract_cer_pct": tess_cer,
            "aug_summary": aug_summary,
            "image_size": [cw, ch],
            "png_bytes": len(bio.getvalue()),
            "png_data_uri": b64_uri,
        }
        samples_out.append(rec_out)
        print(
            f"[showcase:read] {sid:18s} CER={cer_final:5.2f}% conf={conf:.3f} {lat_ms:5.1f} ms "
            f"guard={dec.reason} -> {pred_final}",
            flush=True,
        )

    return {
        "dry_run": False,
        "model": "shobdo-read-{det,rec}-int8.onnx",
        "tesseract_available": any(s["tesseract_pred"] is not None for s in samples_out),
        "samples": samples_out,
    }


def _stream_ear_single(ear_engine: Any, pcm_float: Any, src_sr: int) -> tuple[list[list[float]], float, float]:
    import numpy as np

    samples = pcm_float.tolist() if hasattr(pcm_float, "tolist") else list(pcm_float)
    pcm16 = resample_fir(samples, src_sr, EAR_SR) if src_sr != EAR_SR else samples
    frames, _ = extract_log_mel(pcm16)
    if not frames:
        return [], 0.0, 0.0
    mel = np.asarray(frames, dtype=np.float32)
    log_floor = math.log(LOG_FLOOR)
    if (m_mean := ear_engine.meta.get("mel_mean")) and (m_inv := ear_engine.meta.get("mel_inv_std")):
        mean_v = np.asarray(m_mean, dtype=np.float32)
        inv_v = np.asarray(m_inv, dtype=np.float32)
        mel = (mel - mean_v[None, :]) * inv_v[None, :]
        pad_vec = ((log_floor - mean_v) * inv_v).astype(np.float32)
    else:
        pad_vec = np.full((mel.shape[1],), log_floor, dtype=np.float32)
    chunk_f = int(ear_engine.meta.get("chunk_mel_frames", EarConfig().chunk_mel_frames))
    caches = ear_engine.reset_caches()
    lp_rows: list[list[float]] = []
    out_index = {name: idx for idx, name in enumerate(getattr(ear_engine, "_output_names", ()))}
    t0 = time.perf_counter()
    for st in range(0, len(mel), chunk_f):
        chunk = mel[st : st + chunk_f]
        if len(chunk) < chunk_f:
            pad_n = chunk_f - len(chunk)
            chunk = np.concatenate((chunk, np.broadcast_to(pad_vec[None, :], (pad_n, mel.shape[1]))), axis=0)
        outs = ear_engine.session.run(None, {"mel": chunk[None, :, :], **caches})
        lp = outs[out_index.get("log_probs", 0)][0]
        lp_rows.extend(lp.tolist())
        caches = {k: outs[out_index.get(f"next_{k}", i + 1)] for i, k in enumerate(ear_engine._cache_names)}
    wall_s = time.perf_counter() - t0
    keep = max(len(mel) // 8, 1)
    dur_s = len(pcm16) / float(EAR_SR)
    return lp_rows[:keep], dur_s, wall_s


def _resolve_showcase_ear_lm_path(
    out_dir: Path,
    models_dir: Path | None = None,
    repo_root: Path | None = None,
) -> Path | None:
    """Resolve shobdo-ear-lm-v1.json in priority order: models_dir -> out_dir -> repo web/models."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    candidates: list[Path] = []
    if models_dir is not None:
        candidates.append(Path(models_dir) / "shobdo-ear-lm-v1.json")
    candidates.append(Path(out_dir) / "shobdo-ear-lm-v1.json")
    candidates.append(root / "web" / "models" / "shobdo-ear-lm-v1.json")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _run_live_ear_showcase(
    ear_engine: Any,
    synth_clips: list[tuple[dict[str, str], Any, int]],
    out_dir: Path,
    work_dir: Path,
    include_hf_ear: bool = False,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    # Load pre-built CompactBigramLM if available, else build a compact in-domain clean LM
    lm_path = _resolve_showcase_ear_lm_path(out_dir, models_dir=models_dir)
    if lm_path is not None:
        lm = CompactBigramLM.load(lm_path)
        lm_source = str(lm_path.name)
        lm_bytes = int(lm_path.stat().st_size)
    else:
        lm_seed_corpus = [
            "বাংলা ভাষা আমাদের মাতৃভাষা এবং গর্বের প্রতীক।",
            "ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে।",
            "কলকাতার সকালে গরম চায়ের গন্ধ মন ভরে দেয়।",
            "শব্দ সম্পূর্ণ অফলাইনে বাংলা কথা বলতে পারে।",
            "বাংলাদেশ ও পশ্চিমবঙ্গে কোটি মানুষ বাংলায় কথা বলে।",
            "আমরা প্রতিদিন নতুন প্রযুক্তি নিয়ে কাজ করি।",
        ]
        lm = CompactBigramLM.from_texts(lm_seed_corpus, max_json_bytes=280_000)
        lm_source = "in_memory_compact_seed"
        lm_bytes = len(lm.to_json_bytes())

    roundtrip_rows: list[dict[str, Any]] = []
    for spec, pcm, sr in synth_clips:
        lp, dur_s, wall_s = _stream_ear_single(ear_engine, pcm, src_sr=sr)
        greedy_ids = [int(max(range(len(r)), key=lambda i: r[i])) for r in lp]
        greedy_txt = ctc_greedy_decode(greedy_ids, ear_engine.pieces, blank_id=ear_engine.blank_id)
        nbest = ctc_prefix_beam_with_lm(
            lp,
            ear_engine.pieces,
            blank_id=ear_engine.blank_id,
            beam_size=8,
            lm=None,
            lm_weight=0.0,
            word_bonus=0.0,
            return_nbest=True,
        )
        beam8_txt = nbest[0]["text"] if nbest else ""
        nb_pairs = [(h["text"], h["acoustic_score"]) for h in nbest]
        rescored = rescore_ctc_beam_hypotheses(nb_pairs, lm, lm_weight=0.10, word_bonus=0.20)
        beam8_lm_txt = rescored[0]["text"] if rescored else beam8_txt
        conf = ctc_confidence_metrics(lp, blank_id=ear_engine.blank_id)

        ref = spec["text"].rstrip("।")
        row = {
            "voice": spec["voice"],
            "locale": spec["locale"],
            "ref": ref,
            "greedy": greedy_txt,
            "beam8": beam8_txt,
            "beam8_lm_rescore": beam8_lm_txt,
            "beam8_cer_pct": round(cer(ref, beam8_txt) * 100.0, 2),
            "beam8_wer_pct": round(wer(ref, beam8_txt) * 100.0, 2),
            "beam8_lm_cer_pct": round(cer(ref, beam8_lm_txt) * 100.0, 2),
            "audio_s": round(dur_s, 2),
            "stream_ms": round(wall_s * 1000.0, 2),
            "rtf": round(wall_s / max(dur_s, 1e-6), 4),
            "calibrated_confidence": conf["calibrated_confidence"],
            "blank_ratio": conf["blank_ratio"],
        }
        roundtrip_rows.append(row)
        print(
            f"[showcase:ear-rt] {spec['voice']:9s} Beam8 CER={row['beam8_cer_pct']:5.2f}% "
            f"LM CER={row['beam8_lm_cer_pct']:5.2f}% RTF={row['rtf']:.4f} -> {beam8_txt}",
            flush=True,
        )

    # Optional best-effort real human held-out clips (SUBAK.KO + IndicTTS)
    human_clips: list[dict[str, Any]] = []
    if include_hf_ear:
        try:
            from huggingface_hub import hf_hub_download, list_repo_files
            import pyarrow.parquet as pq
            from scripts.colab_exp_chain_calibration import _decode_audio_16k
            from shobdo_ear.vocab import normalize_transcript_nfc

            for split_name, repo_id, col_cands in (
                ("subakko_bd_test", "SUST-CSE-Speech/SUBAK.KO", ("transcription", "sentence", "text")),
                ("indictts_in_test", "SPRINGLab/IndicTTS_Bengali", ("text", "sentence", "transcript")),
            ):
                pqs = sorted(f for f in list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet"))
                target_pq = next((f for f in pqs if "test" in f.lower()), pqs[-1] if pqs else None)
                if not target_pq:
                    continue
                local_pq = hf_hub_download(repo_id, target_pq, repo_type="dataset", local_dir=str(work_dir / "hf_ear"))
                tbl = pq.read_table(local_pq)
                tcol = next((c for c in col_cands if c in tbl.column_names), None)
                if not tcol:
                    continue
                taken = 0
                for row_data in tbl.to_pylist():
                    if taken >= 3:
                        break
                    aud = row_data.get("audio")
                    raw_b = aud.get("bytes") if isinstance(aud, dict) else None
                    ref_t = normalize_transcript_nfc(str(row_data.get(tcol) or ""))
                    if not raw_b or len(ref_t) < 6:
                        continue
                    wav16, dur = _decode_audio_16k(raw_b)
                    if wav16 is None or dur < 1.2 or dur > 8.0:
                        continue
                    lp, d_s, w_s = _stream_ear_single(ear_engine, wav16, src_sr=EAR_SR)
                    nb = ctc_prefix_beam_with_lm(lp, ear_engine.pieces, beam_size=8, lm=None, lm_weight=0.0, word_bonus=0.0, return_nbest=True)
                    b8 = nb[0]["text"] if nb else ""
                    rsc = rescore_ctc_beam_hypotheses([(h["text"], h["acoustic_score"]) for h in nb], lm, lm_weight=0.10, word_bonus=0.20)
                    b8_lm = rsc[0]["text"] if rsc else b8
                    human_clips.append({
                        "split": split_name,
                        "ref": ref_t,
                        "beam8": b8,
                        "beam8_lm_rescore": b8_lm,
                        "beam8_cer_pct": round(cer(ref_t, b8) * 100.0, 2),
                        "beam8_lm_cer_pct": round(cer(ref_t, b8_lm) * 100.0, 2),
                        "audio_s": round(d_s, 2),
                        "rtf": round(w_s / max(d_s, 1e-6), 4),
                    })
                    taken += 1
        except Exception as exc:
            print(f"[showcase:ear-hf] Skipped optional HF human clips: {exc}", flush=True)

    return {
        "dry_run": False,
        "model": "shobdo-ear-fc22-int8.onnx",
        "lm_source": lm_source,
        "lm_bytes": lm_bytes,
        "voice_to_ear_roundtrip": roundtrip_rows,
        "human_heldout_clips": human_clips,
    }


# ---------------------------------------------------------------------------
# Dry-Run Zero-Dep Builder (100% Pure Python Verification)
# ---------------------------------------------------------------------------


def _build_dry_run_showcase(repo_root: Path) -> dict[str, Any]:
    voice_samples: list[dict[str, Any]] = []
    for idx, spec in enumerate(VOICE_SHOWCASE_SPECS):
        base_f0 = 215.0 if "female" in spec["voice"] else 128.0
        n_cols, n_bins = 64, 32
        mel_grid: list[list[float]] = []
        f0_hz: list[float | None] = []
        for c in range(n_cols):
            t = c / float(n_cols)
            voiced = (0.08 <= t <= 0.44) or (0.52 <= t <= 0.90)
            f0 = round(base_f0 + 28.0 * math.sin(2.0 * math.pi * (t * 1.6 + idx * 0.25)), 1) if voiced else None
            f0_hz.append(f0)
            col = []
            for b in range(n_bins):
                if not voiced:
                    col.append(0.04)
                else:
                    # Synthetic formant bands strictly for dry-run XML/layout verification
                    e1 = math.exp(-((b - (6 + idx)) ** 2) / 14.0)
                    e2 = 0.72 * math.exp(-((b - (16 + (c % 5))) ** 2) / 22.0)
                    e3 = 0.40 * math.exp(-((b - 28) ** 2) / 30.0)
                    col.append(round(min(1.0, 0.12 + 0.85 * (e1 + e2 + e3)), 3))
            mel_grid.append(col)
        env_max = [round(0.15 + 0.75 * abs(math.sin(0.22 * i + idx)), 4) for i in range(96)]
        env_min = [-v for v in env_max]
        ph = phonemize(spec["text"], rules="v2", schema=2, normalize=True)
        voice_samples.append({
            **spec,
            "sample_rate": 24000,
            "rel_wav_path": f"docs/samples/audio/{spec['filename']}",
            "wav_bytes": 134444,
            "wav_kb": 131.3,
            "synth_ms": 64.0,
            "rtf": 0.023,
            "realtime_x": 43.7,
            "phoneme_tokens": len(ph.ids),
            "duration_s": 2.8,
            "peak_amp": 0.88,
            "rms_dbfs": -16.2,
            "mel_bins": n_bins,
            "mel_cols": n_cols,
            "mel_grid": mel_grid,
            "f0_hz": f0_hz,
            "f0_mean_hz": base_f0,
            "f0_min_hz": round(base_f0 - 25.0, 1),
            "f0_max_hz": round(base_f0 + 25.0, 1),
            "voiced_ratio": 0.75,
            "env_min": env_min,
            "env_max": env_max,
        })

    ocr_samples: list[dict[str, Any]] = []
    for idx, spec in enumerate(OCR_SHOWCASE_SPECS):
        b64_uri = _make_dry_run_strip_png_b64(seed=100 + idx, dark=(spec["id"] == "adversarial_scan"))
        ocr_samples.append({
            **spec,
            "ground_truth": spec["text"],
            "pred_raw": spec["text"],
            "pred_final": spec["text"],
            "conf": 0.962,
            "cer_raw_pct": 0.0,
            "cer_pct": 0.0,
            "latency_ms": 14.2,
            "guard_reason": "high_confidence_bypass",
            "guard_accepted": False,
            "guard_bypassed": True,
            "tesseract_pred": None,
            "tesseract_cer_pct": None,
            "aug_summary": "Dry-run synthetic PNG strip (run live on Colab CPU for HarfBuzz + Read v2.1 ONNX)",
            "image_size": [160, 28],
            "png_bytes": len(b64_uri),
            "png_data_uri": b64_uri,
        })

    sense_probes = [
        {
            **p,
            "output": p["src"],
            "latency_ms": 12.0,
            "generated_tokens": 10,
            "tokens_per_sec": 90.2,
            "valid_nfc": True,
        }
        for p in SENSE_SHOWCASE_PROBES
    ]

    ear_rt = [
        {
            "voice": spec["voice"],
            "locale": spec["locale"],
            "ref": spec["text"].rstrip("।"),
            "greedy": spec["text"].rstrip("।"),
            "beam8": spec["text"].rstrip("।"),
            "beam8_lm_rescore": spec["text"].rstrip("।"),
            "beam8_cer_pct": 0.0,
            "beam8_wer_pct": 0.0,
            "beam8_lm_cer_pct": 0.0,
            "audio_s": 2.8,
            "stream_ms": 74.0,
            "rtf": 0.0264,
            "calibrated_confidence": 0.94,
            "blank_ratio": 0.72,
        }
        for spec in VOICE_SHOWCASE_SPECS
    ]

    return {
        "schema_version": 1,
        "dry_run": True,
        "repo_root": str(repo_root),
        "voice": {"dry_run": True, "model": "shobdo-voice-v2-pro-int8.onnx", "sample_rate": 24000, "samples": voice_samples},
        "sense": {
            "dry_run": True,
            "model": "shobdo-sense-{encoder,decoder}-int8.onnx",
            "modes_covered": sorted({p["mode"] for p in SENSE_SHOWCASE_PROBES}),
            "regions_covered": [p["region"] for p in SENSE_SHOWCASE_PROBES if "region" in p],
            "mean_tokens_per_sec": 90.2,
            "probes": sense_probes,
        },
        "read": {"dry_run": True, "model": "shobdo-read-{det,rec}-int8.onnx", "tesseract_available": False, "samples": ocr_samples},
        "ear": {
            "dry_run": True,
            "model": "shobdo-ear-fc22-int8.onnx",
            "lm_source": "dry_run_preview",
            "lm_bytes": 1024,
            "voice_to_ear_roundtrip": ear_rt,
            "human_heldout_clips": [],
        },
    }


def _package_bundle(out_dir: Path, files: list[Path]) -> Path:
    bundle_path = out_dir / "live_showcase_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tf:
        for p in files:
            if p.is_file():
                arcname = str(p.relative_to(out_dir))
                tf.add(p, arcname=arcname)
    return bundle_path


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Zero-dep pure-Python verification of red-team suite, JSON & SVG XML")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "web" / "models")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--include-hf-ear", action="store_true", help="Also transcribe small held-out SUBAK.KO/IndicTTS clips from HF")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    charts_dir = out_dir / "docs" / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    bundle_files: list[Path] = []

    if args.dry_run:
        redteam_report = run_pure_python_redteam_audit(REPO_ROOT)
        showcase_payload = _build_dry_run_showcase(REPO_ROOT)
    else:
        _ensure_colab_deps(include_hf_ear=args.include_hf_ear)
        args.work_dir.mkdir(parents=True, exist_ok=True)
        from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX

        mdir = Path(args.models_dir)
        print(f"[showcase] Loading shipped 4-modality ONNX engines from {mdir} (threads={args.threads})...", flush=True)
        voice_eng = VoiceONNX(mdir / "shobdo-voice-v2-pro-int8.onnx", threads=args.threads)
        sense_eng = SenseONNX(mdir, threads=args.threads)
        ear_eng = EarONNX(mdir / "shobdo-ear-fc22-int8.onnx", threads=args.threads)
        read_eng = ReadONNX(mdir, threads=args.threads)

        voice_res, synth_clips = _run_live_voice_showcase(voice_eng, out_dir)
        for spec in VOICE_SHOWCASE_SPECS:
            wav_p = out_dir / "docs" / "samples" / "audio" / spec["filename"]
            if wav_p.is_file():
                bundle_files.append(wav_p)

        sense_res = _run_live_sense_showcase(sense_eng)
        read_res = _run_live_ocr_showcase(read_eng, sense_eng, args.work_dir)
        ear_res = _run_live_ear_showcase(
            ear_eng,
            synth_clips,
            out_dir,
            args.work_dir,
            include_hf_ear=args.include_hf_ear,
            models_dir=mdir,
        )
        redteam_report = run_live_onnx_redteam_audit(
            REPO_ROOT,
            models_dir=mdir,
            voice_engine=voice_eng,
            sense_engine=sense_eng,
            ear_engine=ear_eng,
            read_engine=read_eng,
            threads=args.threads,
        )
        showcase_payload = {
            "schema_version": 1,
            "dry_run": False,
            "models_dir": str(mdir),
            "threads": int(args.threads),
            "voice": voice_res,
            "sense": sense_res,
            "read": read_res,
            "ear": ear_res,
        }

    # Render & strictly validate both editorial SVGs
    voice_svg = render_live_voice_spectrogram_svg(showcase_payload["voice"])
    ocr_svg = render_live_ocr_gallery_svg(showcase_payload["read"])
    voice_svg_path = charts_dir / "v2_live_voice_spectrogram.svg"
    ocr_svg_path = charts_dir / "v2_live_ocr_gallery.svg"
    voice_svg_path.write_text(voice_svg, encoding="utf-8")
    ocr_svg_path.write_text(ocr_svg, encoding="utf-8")

    showcase_payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
    showcase_payload["redteam_summary"] = {
        "mode": redteam_report["mode"],
        "all_passed": redteam_report["all_passed"],
        "categories_passed": redteam_report["categories_passed"],
        "categories_total": redteam_report["categories_total"],
        "cases_passed": redteam_report["cases_passed"],
        "cases_total": redteam_report["cases_total"],
        "advisories_count": redteam_report["advisories_count"],
    }
    showcase_payload["artifacts"] = {
        "voice_spectrogram_svg": "docs/charts/v2_live_voice_spectrogram.svg",
        "ocr_gallery_svg": "docs/charts/v2_live_ocr_gallery.svg",
        "redteam_audit_json": "redteam_audit_v1.json",
        "bundle": "live_showcase_bundle.tar.gz",
    }

    showcase_json_path = out_dir / "live_showcase_v1.json"
    redteam_json_path = out_dir / "redteam_audit_v1.json"
    _write_strict_json(showcase_json_path, showcase_payload)
    _write_strict_json(redteam_json_path, redteam_report)

    bundle_files.extend([showcase_json_path, redteam_json_path, voice_svg_path, ocr_svg_path])
    bundle_path = _package_bundle(out_dir, bundle_files)

    print(
        f"[showcase] DONE dry_run={args.dry_run} redteam={redteam_report['cases_passed']}/{redteam_report['cases_total']} "
        f"({redteam_report['categories_passed']}/{redteam_report['categories_total']} cats, advisories={redteam_report['advisories_count']}) "
        f"bundle={bundle_path} elapsed={showcase_payload['elapsed_s']}s",
        flush=True,
    )
    return 0 if redteam_report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
