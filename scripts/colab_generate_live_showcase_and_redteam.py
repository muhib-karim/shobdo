"""Live 4-Modality Real Output Showcase & Adversarial Red-Team Runner (Colab CPU ~4 min)."""

from __future__ import annotations

import argparse
import base64
from html import escape
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any
import xml.etree.ElementTree as ET
import zlib

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer, wer  # noqa: E402
from eval.redteam_suite import run_live_onnx_redteam_audit, run_pure_python_redteam_audit, sanitize_finite  # noqa: E402
from scripts._train_core import atomic_write_text, decode_audio_16k, ensure_pkgs  # noqa: E402
from shobdo.pipeline import CalibratedRepairGuard  # noqa: E402
from shobdo_ear import EarConfig  # noqa: E402
from shobdo_ear.decode import ctc_confidence_metrics  # noqa: E402
from shobdo_ear.frontend import LOG_FLOOR, SR as EAR_SR, ctc_greedy_decode, extract_log_mel, resample_fir  # noqa: E402
from shobdo_ear.lm_rescore import CompactBigramLM, ctc_prefix_beam_with_lm, rescore_ctc_beam_hypotheses  # noqa: E402
from shobdo_read.postprocess import resize_and_normalize_line_rgb  # noqa: E402
from shobdo_read.vocab import ctc_decode_with_conf, is_valid_bengali_nfc  # noqa: E402
from shobdo_voice.text import phonemize  # noqa: E402

DEFAULT_OUT_DIR, DEFAULT_WORK_DIR = Path("/content/shobdo/out"), Path("/content/shobdo/live_showcase_work")
THEME: dict[str, str] = {
    "bg0": "#070B19", "bg1": "#0F172A", "bg2": "#132238", "card": "#0D1629", "card_hi": "#131F38",
    "surface": "#111C33", "border": "#23324D", "border_hi": "#33476B", "grid": "#1E2D47", "ink": "#F8FAFC",
    "silver": "#CBD5E1", "muted": "#94A3B8", "dim": "#64748B", "voice": "#EF4444", "voice_hi": "#F87171",
    "sense": "#10B981", "sense_hi": "#34D399", "ear": "#F59E0B", "ear_hi": "#FBBF24",
    "read": "#3B82F6", "read_hi": "#60A5FA", "violet": "#A78BFA", "cyan": "#22D3EE",
}
FONT_SANS = "'Plus Jakarta Sans', 'Inter', 'Noto Sans Bengali', 'Kohinoor Bangla', 'Nirmala UI', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_BENGALI = "'Noto Serif Bengali', 'Noto Sans Bengali', 'Hind Siliguri', 'Kohinoor Bangla', 'Nirmala UI', Georgia, serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace"

VOICE_SHOWCASE_SPECS: tuple[dict[str, str], ...] = (
    {"voice": "bd_female", "locale": "bn-BD", "label": "BD Female (Dhaka)", "accent": "#EF4444", "filename": "voice_bd_female.wav", "text": "ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে।"},
    {"voice": "bd_male", "locale": "bn-BD", "label": "BD Male (Dhaka)", "accent": "#F59E0B", "filename": "voice_bd_male.wav", "text": "বাংলা ভাষা আমাদের গর্ব আর ভালোবাসার প্রতীক।"},
    {"voice": "in_female", "locale": "bn-IN", "label": "IN Female (Kolkata)", "accent": "#10B981", "filename": "voice_in_female.wav", "text": "কলকাতার সকালে গরম চায়ের গন্ধ মন ভরে দেয়।"},
    {"voice": "in_male", "locale": "bn-IN", "label": "IN Male (Kolkata)", "accent": "#3B82F6", "filename": "voice_in_male.wav", "text": "শব্দ সম্পূর্ণ অফলাইনে বাংলা কথা বলতে পারে।"},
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
    {"id": "crisp_ui", "badge": "CRISP UI", "title": "High-DPI Bangla UI Banner", "accent": "#3B82F6", "text": "শব্দ সম্পূর্ণ অফলাইনে বাংলা পড়তে পারে"},
    {"id": "printed_multifont", "badge": "MULTI-FONT PRINT", "title": "Serif Editorial Print Line", "accent": "#10B981", "text": "ঢাকা ও কলকাতার সাহিত্যে বাংলা ভাষার ঐতিহ্য"},
    {"id": "wild_camera", "badge": "WILD CAMERA AUG", "title": "Skew + Shadow + Blur + Paper Grain", "accent": "#F59E0B", "text": "বাংলাদেশের স্বাধীনতা দিবস ছাব্বিশে মার্চ"},
    {"id": "adversarial_scan", "badge": "ADVERSARIAL SCAN", "title": "Dark Inverted / Low-Contrast Stress", "accent": "#EF4444", "text": "স্বাস্থ্য ও শিক্ষাই জাতির উন্নতির মূল ভিত্তি"},
)
_FORBIDDEN_SVG_RE = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b)", re.IGNORECASE)
_AUG_SHORT = {"affine_skew_shear": "skew/shear", "stroke_width_jitter": "stroke jitter", "uneven_illumination_shadow": "shadow", "paper_grain": "grain", "gaussian_defocus": "defocus"}


def _esc(val: Any) -> str:
    return escape(str(val), quote=True).replace("\u2014", "-")


def _write_strict_json(path: Path, payload: Any) -> None:
    atomic_write_text(Path(path), json.dumps(sanitize_finite(payload), ensure_ascii=False, indent=2, allow_nan=False).replace("\u2014", "-") + "\n")


def validate_svg_strict(svg_text: str, name: str) -> None:
    """Assert SVG is strict valid XML, zero em-dashes, and zero NaN/Infinity tokens."""
    if "\u2014" in svg_text:
        raise ValueError(f"{name}: forbidden em-dash detected in SVG")
    root = ET.fromstring(svg_text)
    if not root.tag.endswith("svg"):
        raise ValueError(f"{name}: root tag is not <svg>: {root.tag!r}")
    for elem in root.iter():
        for val in (elem.text, elem.tail, *elem.attrib.values()):
            if val and _FORBIDDEN_SVG_RE.search(val):
                raise ValueError(f"{name}: forbidden numeric token in {val!r}")


def _ensure_colab_deps(*, include_hf_ear: bool = False) -> None:
    if sys.platform.startswith("linux") and shutil.which("apt-get"):
        need_apt = not (list(Path("/usr/share/fonts").glob("**/Noto*Bengali*.ttf")) + list(Path("/usr/share/fonts").glob("**/Lohit*Bengali*.ttf")))
        try:
            from PIL import features as pil_features
            need_apt = need_apt or not pil_features.check("raqm")
        except Exception:
            need_apt = True
        if need_apt:
            subprocess.run(["apt-get", "update", "-qq"], check=False)
            subprocess.run(["apt-get", "install", "-y", "-qq", "fonts-noto-core", "fonts-lohit-beng-bengali", "libraqm-dev"], check=False)
    pkgs = ["onnxruntime", "numpy", "Pillow", "scipy"] + (["huggingface_hub", "pyarrow", "soundfile"] if include_hf_ear else [])
    ensure_pkgs(pkgs, tag="showcase")


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _encode_pure_rgb_png_b64(width: int, height: int, rgb_rows: list[bytes]) -> str:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(b"".join(b"\x00" + r for r in rgb_rows), level=6)) + _png_chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _make_dry_run_strip_png_b64(seed: int, dark: bool = False) -> str:
    w, h, rng = 160, 28, random.Random(seed)
    bg, fg = ((22, 30, 46), (232, 238, 248)) if dark else ((246, 248, 252), (22, 32, 48))
    rows = [
        bytes(v for x in range(w) for px in (fg if ((y == 7 and 10 <= x <= w - 10) or (8 <= y <= 20 and 12 <= x <= w - 12 and (x * 7 + y * 3 + seed) % 11 < 4)) else bg,) for j in (rng.randint(-4, 4),) for v in (max(0, min(255, px[0] + j)), max(0, min(255, px[1] + j)), max(0, min(255, px[2] + j))))
        for y in range(h)
    ]
    return _encode_pure_rgb_png_b64(w, h, rows)


def _trim_silence_pcm(pcm: Any, sr: int = 24000, thresh: float = 0.008, margin_ms: int = 80) -> Any:
    import numpy as np
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    idx = np.flatnonzero(np.abs(arr) >= thresh) if arr.size else np.empty(0, dtype=np.int64)
    if idx.size == 0:
        return arr
    pad = int(sr * margin_ms / 1000.0)
    return arr[max(0, int(idx[0]) - pad) : min(arr.size, int(idx[-1]) + pad + 1)]


def _extract_voice_visual_features(pcm: Any, sr: int = 24000, n_mel_bins: int = 32, target_cols: int = 64, env_bins: int = 96) -> dict[str, Any]:
    """Compute real 24 kHz log-mel heatmap, autocorrelation F0 contour (Hz), and waveform envelope."""
    import numpy as np
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    n = int(arr.size)
    dur_s, peak = n / float(max(sr, 1)), float(np.max(np.abs(arr))) if n else 0.0
    rms, scale_peak = (float(np.sqrt(np.mean(arr * arr))) if n else 0.0), max(peak, 1e-4)
    env_min, env_max = [], []
    for b in range(env_bins):
        i0, i1 = int(b * n / env_bins), max(int(b * n / env_bins) + 1, int((b + 1) * n / env_bins))
        seg = arr[i0 : min(i1, n)]
        env_min.append(round(float(np.min(seg)) / scale_peak, 4) if seg.size else 0.0)
        env_max.append(round(float(np.max(seg)) / scale_peak, 4) if seg.size else 0.0)

    n_fft, hop = 1024, 256
    arr_pad = np.pad(arr, (0, n_fft - n)) if n < n_fft else arr
    n_frames = max(1, (arr_pad.size - n_fft) // hop + 1)
    framed = arr_pad[np.arange(n_frames)[:, None] * hop + np.arange(n_fft)[None, :]] * np.hanning(n_fft).astype(np.float32)[None, :]
    mag2 = np.abs(np.fft.rfft(framed, n=n_fft, axis=-1)) ** 2
    m_pts = np.linspace(2595.0 * math.log10(1.0 + 40.0 / 700.0), 2595.0 * math.log10(1.0 + min(10000.0, sr * 0.5) / 700.0), n_mel_bins + 2)
    hz_pts = np.array([700.0 * (10.0 ** (float(m) / 2595.0) - 1.0) for m in m_pts], dtype=np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr)).astype(np.float32)
    fb = np.array([np.maximum(0.0, np.minimum((freqs - hz_pts[m]) / max(float(hz_pts[m + 1] - hz_pts[m]), 1e-6), (hz_pts[m + 2] - freqs) / max(float(hz_pts[m + 2] - hz_pts[m + 1]), 1e-6))) for m in range(n_mel_bins)], dtype=np.float32)
    log_mel = np.log10(np.maximum(mag2 @ fb.T, 1e-8))
    lo_q, hi_q = float(np.percentile(log_mel, 5.0)), float(np.percentile(log_mel, 99.5))
    norm_mel = np.clip((log_mel - lo_q) / max(hi_q - lo_q, 1e-5), 0.0, 1.0)
    mel_grid = [[round(float(v), 3) for v in ((1.0 - (float(ci) - int(ci))) * norm_mel[int(ci)] + (float(ci) - int(ci)) * norm_mel[min(n_frames - 1, int(ci) + 1)]).tolist()] for ci in np.linspace(0, n_frames - 1, target_cols)]

    f0_win, min_lag, max_lag, raw_f0, e_floor = 1024, max(1, int(sr / 420.0)), min(511, int(sr / 70.0)), [], max(rms * 0.20, 0.008)
    for c_idx in range(target_cols):
        s0 = max(0, min(arr_pad.size - f0_win, int((c_idx + 0.5) * arr_pad.size / target_cols) - f0_win // 2))
        seg = arr_pad[s0 : s0 + f0_win] - float(np.mean(arr_pad[s0 : s0 + f0_win]))
        if float(np.sqrt(np.mean(seg * seg))) < e_floor:
            raw_f0.append(None); continue
        spec = np.fft.rfft(seg, n=2 * f0_win)
        ac = np.fft.irfft(spec * np.conj(spec), n=2 * f0_win)[: max_lag + 1]
        if (ac0 := float(ac[0])) <= 1e-9:
            raw_f0.append(None); continue
        acn = ac / ac0
        br = int(np.argmax(acn[min_lag : max_lag + 1]))
        if float(acn[lag := min_lag + br]) < 0.35:
            raw_f0.append(None); continue
        sh = 0.5 * (float(acn[lag - 1]) - float(acn[lag + 1])) / dn if (min_lag < lag < max_lag and abs(dn := float(acn[lag - 1]) - 2.0 * float(acn[lag]) + float(acn[lag + 1])) > 1e-9) else 0.0
        hz = sr / max(lag + max(-0.5, min(0.5, sh)), 1.0)
        raw_f0.append(round(hz, 1) if 70.0 <= hz <= 420.0 else None)

    smooth_f0 = [None if val is None else sorted(nb := [v for v in raw_f0[max(0, i - 1) : min(len(raw_f0), i + 2)] if v is not None])[len(nb) // 2] for i, val in enumerate(raw_f0)]
    voiced = [v for v in smooth_f0 if v is not None]
    return {
        "duration_s": round(dur_s, 3), "peak_amp": round(peak, 4), "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-7)), 2),
        "mel_bins": n_mel_bins, "mel_cols": target_cols, "mel_grid": mel_grid, "f0_hz": smooth_f0,
        "f0_mean_hz": round(sum(voiced) / len(voiced), 1) if voiced else 0.0,
        "f0_min_hz": round(min(voiced), 1) if voiced else 0.0, "f0_max_hz": round(max(voiced), 1) if voiced else 0.0,
        "voiced_ratio": round(len(voiced) / max(len(smooth_f0), 1), 3), "env_min": env_min, "env_max": env_max,
    }


def _magma_hex(t: float) -> str:
    v = max(0.0, min(1.0, float(t)))
    stops = ((0.00, (11, 17, 34)), (0.22, (42, 23, 84)), (0.46, (124, 34, 114)), (0.70, (214, 68, 82)), (0.88, (248, 152, 62)), (1.00, (252, 234, 168)))
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if v <= t1:
            a = (v - t0) / max(t1 - t0, 1e-6)
            return f"#{int(round(c0[0] + a * (c1[0] - c0[0]))):02X}{int(round(c0[1] + a * (c1[1] - c0[1]))):02X}{int(round(c0[2] + a * (c1[2] - c0[2]))):02X}"
    return "#FCEAA8"


def _svg_canvas_open(w: int, h: int, aria: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{_esc(aria)}">',
        f'  <defs><linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="{THEME["bg0"]}"/><stop offset="52%" stop-color="{THEME["bg1"]}"/><stop offset="100%" stop-color="{THEME["bg2"]}"/></linearGradient>'
        '<linearGradient id="matraGrad" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#EF4444"/><stop offset="35%" stop-color="#F59E0B"/><stop offset="70%" stop-color="#10B981"/><stop offset="100%" stop-color="#3B82F6"/></linearGradient>'
        f'<pattern id="archGrid" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M 40 0 L 0 0 0 40" fill="none" stroke="{THEME["grid"]}" stroke-width="0.7" opacity="0.45"/></pattern></defs>',
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#bgGrad)"/><rect width="{w}" height="{h}" rx="16" fill="url(#archGrid)"/>',
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="15" fill="none" stroke="{THEME["border_hi"]}" stroke-width="1.3"/><rect x="28" y="20" width="{w - 56}" height="3" rx="1.5" fill="url(#matraGrad)"/>',
    ]


def render_live_voice_spectrogram_svg(voice_payload: dict[str, Any]) -> str:
    """Render 2x2 speaker waveform + 24 kHz log-mel spectrogram + F0 pitch contour SVG."""
    w, h = 1160, 680
    subtitle = "DRY-RUN SYNTHETIC PREVIEW (run without --dry-run on Colab CPU for real Voice v2.0 WAVs)" if bool(voice_payload.get("dry_run", False)) else "Live 1-Thread CPU ONNX Inference: shobdo-voice-v2-pro-int8.onnx (9.95 MB, 24 kHz, 4 Speakers)"
    lines = _svg_canvas_open(w, h, "Shobdo Voice v2.0 Live 24 kHz Spectrogram and F0 Pitch Contours") + [
        f'  <text x="34" y="54" font-family="{FONT_SANS}" font-size="20" font-weight="800" fill="{THEME["ink"]}">Shobdo Voice v2.0: 24 kHz Waveforms, Mel-Spectrograms &amp; F0</text>',
        f'  <text x="34" y="76" font-family="{FONT_MONO}" font-size="11.5" fill="{THEME["muted"]}">{_esc(subtitle)}</text>',
        f'  <rect x="850" y="34" width="136" height="24" rx="12" fill="{THEME["card_hi"]}" stroke="{THEME["border_hi"]}" stroke-width="1"/><circle cx="866" cy="46" r="4" fill="{THEME["cyan"]}"/><text x="878" y="50" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{THEME["ink"]}">F0 Pitch (Hz)</text>',
        f'  <rect x="996" y="34" width="132" height="24" rx="12" fill="{THEME["card_hi"]}" stroke="{THEME["border_hi"]}" stroke-width="1"/><rect x="1008" y="42" width="14" height="8" rx="2" fill="#D64452"/><text x="1029" y="50" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{THEME["ink"]}">Log-Mel (24k)</text>',
    ]
    cw_, ch_, pos = 540.0, 266.0, [(32.0, 96.0), (588.0, 96.0), (32.0, 380.0), (588.0, 380.0)]
    for idx, sample in enumerate(list(voice_payload.get("samples") or [])[:4]):
        cx, cy = pos[idx]
        acc, lbl, loc = str(sample.get("accent", THEME["voice"])), str(sample.get("label", sample.get("voice", f"speaker_{idx}"))), str(sample.get("locale", "bn"))
        lines.extend([
            f'  <rect x="{cx:.1f}" y="{cy:.1f}" width="{cw_:.1f}" height="{ch_:.1f}" rx="12" fill="{THEME["card"]}" stroke="{THEME["border"]}" stroke-width="1.2"/><rect x="{cx + 14:.1f}" y="{cy:.1f}" width="92" height="3" rx="1.5" fill="{acc}"/>',
            f'  <text x="{cx + 16:.1f}" y="{cy + 25:.1f}" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="{THEME["ink"]}">{_esc(lbl)}</text>',
            f'  <rect x="{cx + 190:.1f}" y="{cy + 11:.1f}" width="54" height="18" rx="9" fill="{acc}" opacity="0.22"/><text x="{cx + 217:.1f}" y="{cy + 23.5:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{acc}">{_esc(loc)}</text>',
            f'  <text x="{cx + cw_ - 14:.1f}" y="{cy + 24:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{THEME["silver"]}">{float(sample.get("duration_s", 0.0)):.2f}s | {float(sample.get("realtime_x", 0.0)):.1f}x RT | {float(sample.get("wav_kb", 0.0)):.0f} KB | F0 {float(sample.get("f0_mean_hz", 0.0)):.0f} Hz</text>',
            f'  <text x="{cx + 16:.1f}" y="{cy + 46:.1f}" font-family="{FONT_BENGALI}" font-size="13" fill="{THEME["silver"]}">{_esc(sample.get("text", ""))}</text>',
        ])
        wx, wy, ww, wh = cx + 16.0, cy + 56.0, cw_ - 58.0, 44.0
        mid_y = wy + wh * 0.5
        lines.extend([f'  <rect x="{wx:.1f}" y="{wy:.1f}" width="{ww:.1f}" height="{wh:.1f}" rx="6" fill="{THEME["bg0"]}" stroke="{THEME["border"]}" stroke-width="0.8"/>', f'  <line x1="{wx:.1f}" y1="{mid_y:.1f}" x2="{wx + ww:.1f}" y2="{mid_y:.1f}" stroke="{THEME["grid"]}" stroke-width="0.8"/>'])
        emin, emax = sample.get("env_min") or [], sample.get("env_max") or []
        if (n_env := min(len(emin), len(emax))) > 1:
            dx, bw = ww / float(n_env), max(1.2, (ww / float(n_env)) * 0.72)
            for bi in range(n_env):
                yt, yb = mid_y - max(-1.0, min(1.0, float(emax[bi]))) * (wh * 0.44), mid_y - max(-1.0, min(1.0, float(emin[bi]))) * (wh * 0.44)
                lines.append(f'  <rect x="{wx + bi * dx:.1f}" y="{yt:.1f}" width="{bw:.1f}" height="{max(1.2, yb - yt):.1f}" rx="0.6" fill="{acc}" opacity="0.86"/>')
        sx, sy, sw, sh = cx + 16.0, cy + 108.0, cw_ - 58.0, 142.0
        lines.append(f'  <rect x="{sx:.1f}" y="{sy:.1f}" width="{sw:.1f}" height="{sh:.1f}" rx="6" fill="#0B1122" stroke="{THEME["border"]}" stroke-width="0.9"/>')
        mel_grid = sample.get("mel_grid") or []
        if (ncols := len(mel_grid)) > 0 and (nbins := len(mel_grid[0])) > 0:
            step = max(1, nbins // 16)
            nbands = max(1, (nbins + step - 1) // step)
            cw, ch = sw / float(ncols), sh / float(nbands)
            for ci, col in enumerate(mel_grid):
                for bi in range(nbands):
                    b0, b1 = bi * step, min(nbins, (bi + 1) * step)
                    if (val := sum(float(col[k]) for k in range(b0, b1)) / float(max(b1 - b0, 1))) >= 0.10:
                        lines.append(f'  <rect x="{sx + ci * cw:.1f}" y="{sy + sh - (bi + 1) * ch:.1f}" width="{cw + 0.4:.1f}" height="{ch + 0.4:.1f}" fill="{_magma_hex(val)}"/>')
        if f0_t := (sample.get("f0_hz") or []):
            pts, nf0 = [], len(f0_t)
            def _flush(p: list[str]) -> None:
                if len(p) >= 2:
                    ps = " ".join(p)
                    lines.extend([f'  <polyline points="{ps}" fill="none" stroke="#070B19" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round" opacity="0.75"/>', f'  <polyline points="{ps}" fill="none" stroke="{THEME["cyan"]}" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round"/>'])
                elif len(p) == 1:
                    px_s, py_s = p[0].split(",")
                    lines.append(f'  <circle cx="{px_s}" cy="{py_s}" r="2.0" fill="{THEME["cyan"]}"/>')
            for fi, hz in enumerate(f0_t):
                if hz is None or not math.isfinite(float(hz)):
                    _flush(pts); pts = []
                else:
                    pts.append(f"{sx + (fi + 0.5) * (sw / float(max(nf0, 1))):.1f},{sy + sh - max(0.0, min(1.0, (float(hz) - 60.0) / 360.0)) * (sh - 8.0) - 4.0:.1f}")
            _flush(pts)
        ax_x = sx + sw + 6.0
        lines.extend(f'  <text x="{ax_x:.1f}" y="{sy + sh * yf:.1f}" font-family="{FONT_MONO}" font-size="9" fill="{THEME["dim"]}">{hz}</text>' for hz, yf in ((400, 0.06), (250, 0.48), (100, 0.90)))
        lines.append(f'  <text x="{ax_x:.1f}" y="{wy + 25:.1f}" font-family="{FONT_MONO}" font-size="8.5" fill="{THEME["dim"]}">AMP</text>')
    lines.extend([f'  <text x="34" y="{h - 14}" font-family="{FONT_MONO}" font-size="10" fill="{THEME["dim"]}">Shobdo Edge-AI Lab | 100% Local Offline 24 kHz PCM | 0 ConvInteger | SHA-256 Verified</text>', "</svg>\n"])
    svg = "\n".join(lines)
    validate_svg_strict(svg, "v2_live_voice_spectrogram.svg")
    return svg


def render_live_ocr_gallery_svg(ocr_payload: dict[str, Any]) -> str:
    """Render live Read v2.1 visual OCR gallery with base64-embedded PNG strips + predictions."""
    w, h = 1160, 660
    sub = "DRY-RUN SYNTHETIC PREVIEW (run without --dry-run on Colab CPU for real HarfBuzz + Read v2.1 ONNX strips)" if bool(ocr_payload.get("dry_run", False)) else "Live 1-Thread CPU ONNX Inference: DBNet-Lite + SVTR-LCNet (6.19 MB, 0 SGM, 0 ConvInteger) + CalibratedRepairGuard"
    lines = _svg_canvas_open(w, h, "Shobdo Read v2.1 Live Visual OCR Gallery") + [
        f'  <text x="34" y="54" font-family="{FONT_SANS}" font-size="22" font-weight="800" fill="{THEME["ink"]}">Shobdo Read v2.1: Live Bangla OCR Visual Gallery &amp; Stress Specimens</text>',
        f'  <text x="34" y="76" font-family="{FONT_MONO}" font-size="11.5" fill="{THEME["muted"]}">{_esc(sub)}</text>',
    ]
    ry0, rh, rgap, card_w = 96.0, 128.0, 12.0, w - 64.0
    for idx, it in enumerate(list(ocr_payload.get("samples") or [])[:4]):
        ry, acc, bdg, tit = ry0 + idx * (rh + rgap), str(it.get("accent", THEME["read"])), str(it.get("badge", "SPECIMEN")), str(it.get("title", ""))
        gt, pred = str(it.get("ground_truth", "")), str(it.get("pred_final", it.get("pred_raw", "")))
        lines.extend([
            f'  <rect x="32" y="{ry:.1f}" width="{card_w:.1f}" height="{rh:.1f}" rx="12" fill="{THEME["card"]}" stroke="{THEME["border"]}" stroke-width="1.2"/><rect x="32" y="{ry + 12:.1f}" width="4" height="{rh - 24:.1f}" rx="2" fill="{acc}"/>',
            f'  <rect x="48" y="{ry + 12:.1f}" width="136" height="20" rx="10" fill="{acc}" opacity="0.22"/><text x="116" y="{ry + 25.5:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{acc}">{_esc(bdg)}</text>',
            f'  <text x="196" y="{ry + 26:.1f}" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{THEME["ink"]}">{_esc(tit)}</text>',
            f'  <text x="{32 + card_w - 16:.1f}" y="{ry + 25:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{THEME["silver"]}">CER {float(it.get("cer_pct", 0.0)):.2f}% | Conf {float(it.get("conf", 0.0)):.3f} | {float(it.get("latency_ms", 0.0)):.1f} ms | Guard: {_esc(it.get("guard_reason", "bypass"))}</text>',
        ])
        ix, iy, iw, ih = 48.0, ry + 42.0, 420.0, 72.0
        lines.append(f'  <rect x="{ix:.1f}" y="{iy:.1f}" width="{iw:.1f}" height="{ih:.1f}" rx="8" fill="{THEME["bg0"]}" stroke="{THEME["border_hi"]}" stroke-width="1"/>')
        if (uri := str(it.get("png_data_uri", ""))).startswith("data:image/png;base64,"):
            lines.append(f'  <image x="{ix + 6:.1f}" y="{iy + 6:.1f}" width="{iw - 12:.1f}" height="{ih - 12:.1f}" preserveAspectRatio="xMidYMid meet" href="{uri}"/>')
        tx = 486.0
        lines.extend([
            f'  <text x="{tx:.1f}" y="{ry + 54:.1f}" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{THEME["muted"]}">GROUND TRUTH</text><text x="{tx + 104:.1f}" y="{ry + 55:.1f}" font-family="{FONT_BENGALI}" font-size="14" fill="{THEME["silver"]}">{_esc(gt)}</text>',
            f'  <text x="{tx:.1f}" y="{ry + 83:.1f}" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{THEME["sense_hi"]}">SHOBDO v2.1</text><text x="{tx + 104:.1f}" y="{ry + 84:.1f}" font-family="{FONT_BENGALI}" font-size="14" font-weight="700" fill="{THEME["ink"]}">{_esc(pred)}</text>',
        ])
        if (tess := it.get("tesseract_pred")) is not None:
            lines.append(f'  <text x="{tx:.1f}" y="{ry + 110:.1f}" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{THEME["ear_hi"]}">TESS 5 (ben)</text><text x="{tx + 104:.1f}" y="{ry + 111:.1f}" font-family="{FONT_BENGALI}" font-size="13" fill="{THEME["muted"]}">{_esc(tess)} ({float(it.get("tesseract_cer_pct", 0.0)):.1f}% CER)</text>')
        else:
            note = str(it.get("aug_summary", "HarfBuzz RAQM rendered input | H=48 bilinear CHW | CTC greedy"))
            for k, v in _AUG_SHORT.items():
                note = note.replace(k, v)
            lines.append(f'  <text x="{tx:.1f}" y="{ry + 110:.1f}" font-family="{FONT_MONO}" font-size="9.5" fill="{THEME["dim"]}">{_esc(note[:93].rstrip(" ,|") + "..." if len(note) > 96 else note)}</text>')
    lines.extend([f'  <text x="34" y="{h - 14}" font-family="{FONT_MONO}" font-size="10" fill="{THEME["dim"]}">Shobdo Read v2.1 | Embedded Base64 PNG Input Strips + Live ONNX CTC Predictions | 0 ConvInteger</text>', "</svg>\n"])
    svg = "\n".join(lines)
    validate_svg_strict(svg, "v2_live_ocr_gallery.svg")
    return svg


class _DecStepCounter:
    def __init__(self, session: Any, eos_id: int) -> None:
        self._sess, self._eos_id, self.generated_tokens = session, int(eos_id), 0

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
    voice_engine.speak("বাংলা।", voice="bd_female")
    samples_meta, synth_clips = [], []
    for sp in VOICE_SHOWCASE_SPECS:
        t0 = time.perf_counter()
        pcm, sr = voice_engine.speak(sp["text"], voice=sp["voice"], speed=1.0)
        ws, pcm_t = time.perf_counter() - t0, _trim_silence_pcm(pcm, sr=sr)
        wp = audio_dir / sp["filename"]
        write_pcm16_wav(wp, pcm_t, sample_rate=sr)
        wb, vis = wp.stat().st_size, _extract_voice_visual_features(pcm_t, sr=sr)
        ds = max(float(vis["duration_s"]), 1e-4)
        rec = {**sp, "sample_rate": sr, "rel_wav_path": f"docs/samples/audio/{sp['filename']}", "wav_bytes": wb, "wav_kb": round(wb / 1024.0, 2), "synth_ms": round(ws * 1000.0, 2), "rtf": round(ws / ds, 4), "realtime_x": round(ds / max(ws, 1e-6), 1), "phoneme_tokens": len(phonemize(sp["text"], rules="v2", schema=2, normalize=True).ids), **vis}
        samples_meta.append(rec); synth_clips.append((sp, pcm_t, sr))
        print(f"[showcase:voice] {sp['voice']:9s} {ds:.2f}s ({rec['wav_kb']:.1f} KB) in {rec['synth_ms']:.1f} ms ({rec['realtime_x']:.1f}x RT, F0={rec['f0_mean_hz']:.0f} Hz)", flush=True)
    return {"dry_run": False, "model": "shobdo-voice-v2-pro-int8.onnx", "sample_rate": 24000, "samples": samples_meta}, synth_clips


def _run_live_sense_showcase(sense_engine: Any) -> dict[str, Any]:
    counter = _DecStepCounter(sense_engine.dec, eos_id=int((sense_engine.meta.get("config") or {}).get("eos_id", 1)))
    orig_dec, sense_engine.dec = sense_engine.dec, counter
    try:
        sense_engine.run("ami", mode="<bn>", max_new_tokens=16)
        results, tot_t, tot_s = [], 0, 0.0
        for p in SENSE_SHOWCASE_PROBES:
            counter.generated_tokens = 0
            t0 = time.perf_counter()
            out = sense_engine.run(p["src"], mode=p["mode"], max_new_tokens=96)
            dt = time.perf_counter() - t0
            gt = max(1, counter.generated_tokens); tot_t += gt; tot_s += dt
            rec = {**p, "output": out, "latency_ms": round(dt * 1000.0, 2), "generated_tokens": gt, "tokens_per_sec": round(gt / max(dt, 1e-6), 1), "valid_nfc": is_valid_bengali_nfc(out) if p["mode"] in ("<bn>", "<mix>", "<fix>", "<norm>", "<register>", "<punct>") else True}
            results.append(rec)
            print(f"[showcase:sense] {p['mode']:10s} ({p['tag']:20s}) {rec['latency_ms']:6.1f} ms ({rec['tokens_per_sec']:5.1f} tok/s) -> {out[:70]}", flush=True)
    finally:
        sense_engine.dec = orig_dec
    return {"dry_run": False, "model": "shobdo-sense-{encoder,decoder}-int8.onnx", "modes_covered": sorted({p["mode"] for p in SENSE_SHOWCASE_PROBES}), "regions_covered": [p["region"] for p in SENSE_SHOWCASE_PROBES if "region" in p], "mean_tokens_per_sec": round(tot_t / max(tot_s, 1e-6), 1), "probes": results}


def _try_tesseract_ben(img: Any) -> str | None:
    if not shutil.which("tesseract"):
        return None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tp = Path(tf.name)
        img.save(tp, format="PNG")
        res = subprocess.run(["tesseract", str(tp), "stdout", "-l", "ben", "--psm", "7"], capture_output=True, text=True, timeout=15)
        tp.unlink(missing_ok=True)
        return " ".join(res.stdout.split()) if res.returncode == 0 else None
    except Exception:
        return None


def _run_live_ocr_showcase(read_engine: Any, sense_engine: Any, work_dir: Path) -> dict[str, Any]:
    import numpy as np
    from PIL import Image, ImageDraw, ImageEnhance, ImageFont
    from scripts.autoresearch_read_v21 import apply_wild_document_aug
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil

    assert_raqm_available()
    if not (fonts := fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")):
        raise RuntimeError("No Bengali TTF fonts available for Read v2.1 visual showcase")
    sans_f = next((f for f in fonts if any(k in f.name for k in ("Sans", "Hind", "Anek"))), fonts[0])
    serif_f = next((f for f in fonts if any(k in f.name for k in ("Serif", "Tiro", "Lohit"))), fonts[-1])
    guard, rng, samples_out = CalibratedRepairGuard.for_ocr(), random.Random(20261207), []

    for sp in OCR_SHOWCASE_SPECS:
        sid, gt = sp["id"], sp["text"]
        if sid in ("crisp_ui", "printed_multifont", "wild_camera"):
            fnt = serif_f if sid == "printed_multifont" else sans_f
            base_im, gt_norm = render_bangla_line_pil(gt, fnt, rng, target_h=48, max_w=540, augment=False)
            if sid == "wild_camera":
                img, meta = apply_wild_document_aug(base_im, random.Random(20261208), severity="eval_stress", return_meta=True)
                aug_sum = f"Wild-Camera eval_stress: {', '.join(_AUG_SHORT.get(op, op) for op in (meta.get('ops') or []))}"
            else:
                img, aug_sum = base_im, f"Font: {fnt.name} | " + ("Clean UI render (augment=False)" if sid == "crisp_ui" else "Editorial print serif")
        else:
            font = ImageFont.truetype(str(sans_f), 28, layout_engine=ImageFont.Layout.RAQM)
            x0, y0, x1, y1 = ImageDraw.Draw(Image.new("RGB", (900, 120), (20, 26, 38))).textbbox((16, 16), gt, font=font)
            img = Image.new("RGB", (min(540, max(64, int(x1 - x0) + 28)), max(48, int(y1 - y0) + 18)), (28, 34, 48))
            ImageDraw.Draw(img).text((14 - (x0 - 16), 9 - (y0 - 16)), gt, font=font, fill=(195, 204, 218))
            img = ImageEnhance.Contrast(img).enhance(0.75).resize((max(8, min(540, int(round(img.width * (48.0 / max(img.height, 1)))))), 48), Image.Resampling.BILINEAR)
            gt_norm, aug_sum = gt, f"Font: {sans_f.name} | Dark inverted polarity + 0.75x low contrast"

        cw, ch = img.size
        chw, oh, ow = resize_and_normalize_line_rgb([v for pix in img.getdata() for v in pix], cw, ch, target_h=48, max_w=640)
        t0 = time.perf_counter()
        lp = read_engine.rec.run(None, {"line_img": np.asarray(chw, dtype=np.float32).reshape(1, 3, oh, ow)})[0][0]
        pred_raw, conf = ctc_decode_with_conf(list(zip(np.argmax(lp, axis=-1).tolist(), np.exp(np.max(lp, axis=-1)).tolist())))
        lat_ms = (time.perf_counter() - t0) * 1000.0
        dec, tess = guard.repair(pred_raw, lambda txt: sense_engine.run(txt, mode="<fix>", max_new_tokens=96), confidence=conf), _try_tesseract_ben(img)
        bio = io.BytesIO(); img.save(bio, format="PNG", optimize=True); png_b = bio.getvalue()
        cer_fin = round(cer(gt_norm, dec.text) * 100.0, 2)
        samples_out.append({
            **sp, "ground_truth": gt_norm, "pred_raw": pred_raw, "pred_final": dec.text, "conf": round(float(conf), 4),
            "cer_raw_pct": round(cer(gt_norm, pred_raw) * 100.0, 2), "cer_pct": cer_fin, "latency_ms": round(lat_ms, 2),
            "guard_reason": dec.reason, "guard_accepted": dec.accepted, "guard_bypassed": dec.bypassed,
            "tesseract_pred": tess, "tesseract_cer_pct": round(cer(gt_norm, tess) * 100.0, 2) if tess is not None else None,
            "aug_summary": aug_sum, "image_size": [cw, ch], "png_bytes": len(png_b), "png_data_uri": "data:image/png;base64," + base64.b64encode(png_b).decode("ascii"),
        })
        print(f"[showcase:read] {sid:18s} CER={cer_fin:5.2f}% conf={conf:.3f} {lat_ms:5.1f} ms guard={dec.reason} -> {dec.text}", flush=True)
    return {"dry_run": False, "model": "shobdo-read-{det,rec}-int8.onnx", "tesseract_available": any(s["tesseract_pred"] is not None for s in samples_out), "samples": samples_out}


def _stream_ear_single(ear_engine: Any, pcm_float: Any, src_sr: int) -> tuple[list[list[float]], float, float]:
    import numpy as np
    samples = pcm_float.tolist() if hasattr(pcm_float, "tolist") else list(pcm_float)
    pcm16 = resample_fir(samples, src_sr, EAR_SR) if src_sr != EAR_SR else samples
    frames, _ = extract_log_mel(pcm16)
    if not frames:
        return [], 0.0, 0.0
    mel, lf = np.asarray(frames, dtype=np.float32), math.log(LOG_FLOOR)
    if (mm := ear_engine.meta.get("mel_mean")) and (mi := ear_engine.meta.get("mel_inv_std")):
        mv, iv = np.asarray(mm, dtype=np.float32), np.asarray(mi, dtype=np.float32)
        mel, pad_v = (mel - mv[None, :]) * iv[None, :], ((lf - mv) * iv).astype(np.float32)
    else:
        pad_v = np.full((mel.shape[1],), lf, dtype=np.float32)
    cf, caches, lps = int(ear_engine.meta.get("chunk_mel_frames", EarConfig().chunk_mel_frames)), ear_engine.reset_caches(), []
    oidx = {nm: i for i, nm in enumerate(getattr(ear_engine, "_output_names", ()))}
    t0 = time.perf_counter()
    for st in range(0, len(mel), cf):
        ch = mel[st : st + cf]
        if len(ch) < cf:
            ch = np.concatenate((ch, np.broadcast_to(pad_v[None, :], (cf - len(ch), mel.shape[1]))), axis=0)
        outs = ear_engine.session.run(None, {"mel": ch[None, :, :], **caches})
        lps.extend(outs[oidx.get("log_probs", 0)][0].tolist())
        caches = {k: outs[oidx.get(f"next_{k}", i + 1)] for i, k in enumerate(ear_engine._cache_names)}
    return lps[: max(len(mel) // 8, 1)], len(pcm16) / float(EAR_SR), time.perf_counter() - t0


def _resolve_showcase_ear_lm_path(out_dir: Path, models_dir: Path | None = None, repo_root: Path | None = None) -> Path | None:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    cands = ([Path(models_dir) / "shobdo-ear-lm-v1.json"] if models_dir is not None else []) + [Path(out_dir) / "shobdo-ear-lm-v1.json", root / "web" / "models" / "shobdo-ear-lm-v1.json"]
    return next((c for c in cands if c.is_file()), None)


def _run_live_ear_showcase(ear_engine: Any, synth_clips: list[tuple[dict[str, str], Any, int]], out_dir: Path, work_dir: Path, include_hf_ear: bool = False, models_dir: Path | None = None) -> dict[str, Any]:
    if (lmp := _resolve_showcase_ear_lm_path(out_dir, models_dir=models_dir)) is not None:
        lm, lm_src, lm_b = CompactBigramLM.load(lmp), str(lmp.name), int(lmp.stat().st_size)
    else:
        lm = CompactBigramLM.from_texts([
            "বাংলা ভাষা আমাদের মাতৃভাষা এবং গর্বের প্রতীক।", "ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে।",
            "কলকাতার সকালে গরম চায়ের গন্ধ মন ভরে দেয়।", "শব্দ সম্পূর্ণ অফলাইনে বাংলা কথা বলতে পারে।",
            "বাংলাদেশ ও পশ্চিমবঙ্গে কোটি মানুষ বাংলায় কথা বলে।", "আমরা প্রতিদিন নতুন প্রযুক্তি নিয়ে কাজ করি।",
        ], max_json_bytes=280_000)
        lm_src, lm_b = "in_memory_compact_seed", len(lm.to_json_bytes())

    rt_rows = []
    for sp, pcm, sr in synth_clips:
        lp, ds, ws = _stream_ear_single(ear_engine, pcm, src_sr=sr)
        greedy = ctc_greedy_decode([int(max(range(len(r)), key=lambda i: r[i])) for r in lp], ear_engine.pieces, blank_id=ear_engine.blank_id)
        nbest = ctc_prefix_beam_with_lm(lp, ear_engine.pieces, blank_id=ear_engine.blank_id, beam_size=8, lm=None, lm_weight=0.0, word_bonus=0.0, return_nbest=True)
        b8 = nbest[0]["text"] if nbest else ""
        rsc = rescore_ctc_beam_hypotheses([(h["text"], h["acoustic_score"]) for h in nbest], lm, lm_weight=0.10, word_bonus=0.20)
        b8_lm = rsc[0]["text"] if rsc else b8
        conf, ref = ctc_confidence_metrics(lp, blank_id=ear_engine.blank_id), sp["text"].rstrip("।")
        row = {"voice": sp["voice"], "locale": sp["locale"], "ref": ref, "greedy": greedy, "beam8": b8, "beam8_lm_rescore": b8_lm, "beam8_cer_pct": round(cer(ref, b8) * 100.0, 2), "beam8_wer_pct": round(wer(ref, b8) * 100.0, 2), "beam8_lm_cer_pct": round(cer(ref, b8_lm) * 100.0, 2), "audio_s": round(ds, 2), "stream_ms": round(ws * 1000.0, 2), "rtf": round(ws / max(ds, 1e-6), 4), "calibrated_confidence": conf["calibrated_confidence"], "blank_ratio": conf["blank_ratio"]}
        rt_rows.append(row)
        print(f"[showcase:ear-rt] {sp['voice']:9s} Beam8 CER={row['beam8_cer_pct']:5.2f}% LM CER={row['beam8_lm_cer_pct']:5.2f}% RTF={row['rtf']:.4f} -> {b8}", flush=True)

    human_clips: list[dict[str, Any]] = []
    if include_hf_ear:
        try:
            from huggingface_hub import hf_hub_download, list_repo_files
            import pyarrow.parquet as pq
            from shobdo_ear.vocab import normalize_transcript_nfc
            for sp_name, rid, cands in (("subakko_bd_test", "SUST-CSE-Speech/SUBAK.KO", ("transcription", "sentence", "text")), ("indictts_in_test", "SPRINGLab/IndicTTS_Bengali", ("text", "sentence", "transcript"))):
                pqs = sorted(f for f in list_repo_files(rid, repo_type="dataset") if f.endswith(".parquet"))
                if not (tpq := next((f for f in pqs if "test" in f.lower()), pqs[-1] if pqs else None)):
                    continue
                tbl = pq.read_table(hf_hub_download(rid, tpq, repo_type="dataset", local_dir=str(work_dir / "hf_ear")))
                if not (tc := next((c for c in cands if c in tbl.column_names), None)):
                    continue
                taken = 0
                for rd in tbl.to_pylist():
                    if taken >= 3:
                        break
                    aud = rd.get("audio")
                    raw_b = aud.get("bytes") if isinstance(aud, dict) else None
                    ref_t = normalize_transcript_nfc(str(rd.get(tc) or ""))
                    if not raw_b or len(ref_t) < 6:
                        continue
                    wav16 = decode_audio_16k(raw_b)
                    dur = (len(wav16) / float(EAR_SR)) if wav16 is not None else 0.0
                    if wav16 is None or not (1.2 <= dur <= 8.0):
                        continue
                    lp, d_s, w_s = _stream_ear_single(ear_engine, wav16, src_sr=EAR_SR)
                    nb = ctc_prefix_beam_with_lm(lp, ear_engine.pieces, beam_size=8, lm=None, lm_weight=0.0, word_bonus=0.0, return_nbest=True)
                    b8 = nb[0]["text"] if nb else ""
                    rsc = rescore_ctc_beam_hypotheses([(h["text"], h["acoustic_score"]) for h in nb], lm, lm_weight=0.10, word_bonus=0.20)
                    b8_lm = rsc[0]["text"] if rsc else b8
                    human_clips.append({"split": sp_name, "ref": ref_t, "beam8": b8, "beam8_lm_rescore": b8_lm, "beam8_cer_pct": round(cer(ref_t, b8) * 100.0, 2), "beam8_lm_cer_pct": round(cer(ref_t, b8_lm) * 100.0, 2), "audio_s": round(d_s, 2), "rtf": round(w_s / max(d_s, 1e-6), 4)})
                    taken += 1
        except Exception as exc:
            print(f"[showcase:ear-hf] Skipped optional HF human clips: {exc}", flush=True)
    return {"dry_run": False, "model": "shobdo-ear-fc22-int8.onnx", "lm_source": lm_src, "lm_bytes": lm_b, "voice_to_ear_roundtrip": rt_rows, "human_heldout_clips": human_clips}


def _build_dry_run_showcase(repo_root: Path) -> dict[str, Any]:
    voice_samples = []
    for idx, sp in enumerate(VOICE_SHOWCASE_SPECS):
        f0, nc, nb = (215.0 if "female" in sp["voice"] else 128.0), 64, 32
        ts = [c / float(nc) for c in range(nc)]
        voiced_b = [(0.08 <= t <= 0.44) or (0.52 <= t <= 0.90) for t in ts]
        f0_hz = [round(f0 + 28.0 * math.sin(2.0 * math.pi * (t * 1.6 + idx * 0.25)), 1) if v else None for t, v in zip(ts, voiced_b)]
        mel_grid = [[0.04 if not v else round(min(1.0, 0.12 + 0.85 * (math.exp(-((b - (6 + idx)) ** 2) / 14.0) + 0.72 * math.exp(-((b - (16 + (c % 5))) ** 2) / 22.0) + 0.40 * math.exp(-((b - 28) ** 2) / 30.0))), 3) for b in range(nb)] for c, v in enumerate(voiced_b)]
        emax = [round(0.15 + 0.75 * abs(math.sin(0.22 * i + idx)), 4) for i in range(96)]
        voice_samples.append({**sp, "sample_rate": 24000, "rel_wav_path": f"docs/samples/audio/{sp['filename']}", "wav_bytes": 134444, "wav_kb": 131.3, "synth_ms": 64.0, "rtf": 0.023, "realtime_x": 43.7, "phoneme_tokens": len(phonemize(sp["text"], rules="v2", schema=2, normalize=True).ids), "duration_s": 2.8, "peak_amp": 0.88, "rms_dbfs": -16.2, "mel_bins": nb, "mel_cols": nc, "mel_grid": mel_grid, "f0_hz": f0_hz, "f0_mean_hz": f0, "f0_min_hz": round(f0 - 25.0, 1), "f0_max_hz": round(f0 + 25.0, 1), "voiced_ratio": 0.75, "env_min": [-v for v in emax], "env_max": emax})
    ocr_samples = [{**sp, "ground_truth": sp["text"], "pred_raw": sp["text"], "pred_final": sp["text"], "conf": 0.962, "cer_raw_pct": 0.0, "cer_pct": 0.0, "latency_ms": 14.2, "guard_reason": "high_confidence_bypass", "guard_accepted": False, "guard_bypassed": True, "tesseract_pred": None, "tesseract_cer_pct": None, "aug_summary": "Dry-run synthetic PNG strip (run live on Colab CPU for HarfBuzz + Read v2.1 ONNX)", "image_size": [160, 28], "png_bytes": len(uri), "png_data_uri": uri} for i, sp in enumerate(OCR_SHOWCASE_SPECS) if (uri := _make_dry_run_strip_png_b64(seed=100 + i, dark=(sp["id"] == "adversarial_scan")))]
    return {
        "schema_version": 1, "dry_run": True, "repo_root": str(repo_root),
        "voice": {"dry_run": True, "model": "shobdo-voice-v2-pro-int8.onnx", "sample_rate": 24000, "samples": voice_samples},
        "sense": {"dry_run": True, "model": "shobdo-sense-{encoder,decoder}-int8.onnx", "modes_covered": sorted({p["mode"] for p in SENSE_SHOWCASE_PROBES}), "regions_covered": [p["region"] for p in SENSE_SHOWCASE_PROBES if "region" in p], "mean_tokens_per_sec": 90.2, "probes": [{**p, "output": p["src"], "latency_ms": 12.0, "generated_tokens": 10, "tokens_per_sec": 90.2, "valid_nfc": True} for p in SENSE_SHOWCASE_PROBES]},
        "read": {"dry_run": True, "model": "shobdo-read-{det,rec}-int8.onnx", "tesseract_available": False, "samples": ocr_samples},
        "ear": {"dry_run": True, "model": "shobdo-ear-fc22-int8.onnx", "lm_source": "dry_run_preview", "lm_bytes": 1024, "voice_to_ear_roundtrip": [{"voice": s["voice"], "locale": s["locale"], "ref": s["text"].rstrip("।"), "greedy": s["text"].rstrip("।"), "beam8": s["text"].rstrip("।"), "beam8_lm_rescore": s["text"].rstrip("।"), "beam8_cer_pct": 0.0, "beam8_wer_pct": 0.0, "beam8_lm_cer_pct": 0.0, "audio_s": 2.8, "stream_ms": 74.0, "rtf": 0.0264, "calibrated_confidence": 0.94, "blank_ratio": 0.72} for s in VOICE_SHOWCASE_SPECS], "human_heldout_clips": []},
    }


def _package_bundle(out_dir: Path, files: list[Path]) -> Path:
    import tarfile
    bp = out_dir / "live_showcase_bundle.tar.gz"
    with tarfile.open(bp, "w:gz") as tf:
        for p in files:
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(out_dir)))
    return bp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Zero-dep pure-Python verification of red-team suite, JSON & SVG XML")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "web" / "models")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--include-hf-ear", action="store_true", help="Also transcribe small held-out SUBAK.KO/IndicTTS clips from HF")
    args = parser.parse_args(argv)
    t0, out_dir, charts_dir, bundle_files = time.perf_counter(), Path(args.out_dir), Path(args.out_dir) / "docs" / "charts", []
    charts_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        redteam_report, showcase = run_pure_python_redteam_audit(REPO_ROOT), _build_dry_run_showcase(REPO_ROOT)
    else:
        _ensure_colab_deps(include_hf_ear=args.include_hf_ear)
        args.work_dir.mkdir(parents=True, exist_ok=True)
        from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX
        mdir = Path(args.models_dir)
        voice_eng, sense_eng = VoiceONNX(mdir / "shobdo-voice-v2-pro-int8.onnx", threads=args.threads), SenseONNX(mdir, threads=args.threads)
        ear_eng, read_eng = EarONNX(mdir / "shobdo-ear-fc22-int8.onnx", threads=args.threads), ReadONNX(mdir, threads=args.threads)
        voice_res, clips = _run_live_voice_showcase(voice_eng, out_dir)
        bundle_files.extend(p for sp in VOICE_SHOWCASE_SPECS if (p := out_dir / "docs" / "samples" / "audio" / sp["filename"]).is_file())
        showcase = {"schema_version": 1, "dry_run": False, "models_dir": str(mdir), "threads": int(args.threads), "voice": voice_res, "sense": _run_live_sense_showcase(sense_eng), "read": _run_live_ocr_showcase(read_eng, sense_eng, args.work_dir), "ear": _run_live_ear_showcase(ear_eng, clips, out_dir, args.work_dir, include_hf_ear=args.include_hf_ear, models_dir=mdir)}
        redteam_report = run_live_onnx_redteam_audit(REPO_ROOT, models_dir=mdir, voice_engine=voice_eng, sense_engine=sense_eng, ear_engine=ear_eng, read_engine=read_eng, threads=args.threads)
    v_svg, o_svg = charts_dir / "v2_live_voice_spectrogram.svg", charts_dir / "v2_live_ocr_gallery.svg"
    atomic_write_text(v_svg, render_live_voice_spectrogram_svg(showcase["voice"]))
    atomic_write_text(o_svg, render_live_ocr_gallery_svg(showcase["read"]))
    showcase["elapsed_s"] = round(time.perf_counter() - t0, 2)
    showcase["redteam_summary"] = {k: redteam_report[k] for k in ("mode", "all_passed", "categories_passed", "categories_total", "cases_passed", "cases_total", "advisories_count")}
    showcase["artifacts"] = {"voice_spectrogram_svg": "docs/charts/v2_live_voice_spectrogram.svg", "ocr_gallery_svg": "docs/charts/v2_live_ocr_gallery.svg", "redteam_audit_json": "redteam_audit_v1.json", "bundle": "live_showcase_bundle.tar.gz"}
    s_json, r_json = out_dir / "live_showcase_v1.json", out_dir / "redteam_audit_v1.json"
    _write_strict_json(s_json, showcase); _write_strict_json(r_json, redteam_report)
    bp = _package_bundle(out_dir, [*bundle_files, s_json, r_json, v_svg, o_svg])
    print(f"[showcase] DONE dry_run={args.dry_run} redteam={redteam_report['cases_passed']}/{redteam_report['cases_total']} ({redteam_report['categories_passed']}/{redteam_report['categories_total']} cats, advisories={redteam_report['advisories_count']}) bundle={bp} elapsed={showcase['elapsed_s']}s", flush=True)
    return 0 if redteam_report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
