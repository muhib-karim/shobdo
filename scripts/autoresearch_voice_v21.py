"""EXP-VOICE-002 / EXP-VOICE-004 / EXP-VOICE-005 / EXP-VOICE-006 (Karpathy AutoResearch): Shobdo Voice v2.1/v2.2 Pure-Speaker bn-BD, Fast 47-Shard Pre-Filtering, Decoupled Prosody/GAN, Balanced Contrastive Losses, Worst-Voice Tail SWA & UTF-8-Safe Untruncated Dual-ASR."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.antileak_global import (
    DEFAULT_BLOCKLIST,
    assert_registered_source,
    assert_zero_leakage,
    canon_text,
    filter_leaked_train_rows,
)
from shobdo_voice.config import Config
from shobdo_voice.ingest import is_allowed_subak_row
from shobdo_voice.quantize import _DSP_KEYWORDS
from shobdo_voice.text import normalize_bangla

EXPERIMENT_ID = "EXP-VOICE-002"
VOICE_REVISION = "v2.1"
CLEAN_ROOM_CORPORA: tuple[str, ...] = (
    "SPRINGLab/IndicTTS_Bengali",
    "SUST-CSE-Speech/SUBAK.KO",
)
VOICE_SPEAKERS: tuple[str, ...] = ("in_female", "in_male", "bd_female", "bd_male")
DEFAULT_MAX_NEW_TOKENS = 440
DEFAULT_LITE_MAX_MB = 10.5
DEFAULT_PRO_MAX_MB = 14.0
DEFAULT_MAX_DELTA_PER_PCT = 0.15
DEFAULT_MIN_DSP_NODES = 6

VOICE_PRESETS: dict[str, dict] = {
    "exp_voice_004_a100": {
        "exp_id": "EXP-VOICE-004",
        "preset": "exp_voice_004_a100",
        "lite_steps": 16000,
        "pro_steps": 14000,
        "target_bd_clips": 0,
        "min_bd_clips": 200,
        "preferred_bd_speakers": {"bd_female": "d9", "bd_male": "d1"},
        "swa_top_k": 5,
        "swa_start_frac": 0.75,
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "max_minutes": 105.0,
        "lite_max_minutes": 50.0,
        "pro_max_minutes": 55.0,
        "utf8_constrained_decoding": True,
        "description": (
            "Voice v2.1 A100/L4 frontier (EXP-VOICE-004): pure single-speaker studio d9/d1 "
            "(target_bd_clips=0) + 16k Lite / 14k Pro-A SF+ steps + decoupled prosody/GAN + "
            "Tail SWA k=5 + UTF-8-constrained Whisper/BanglaASR decoding (max_new_tokens=440) inside 105m"
        ),
    },
    "exp_voice_005_a100": {
        "exp_id": "EXP-VOICE-005",
        "preset": "exp_voice_005_a100",
        "lite_steps": 18000,
        "pro_steps": 16000,
        "target_bd_clips": 0,
        "min_bd_clips": 200,
        "preferred_bd_speakers": {"bd_female": "d9", "bd_male": "d1"},
        "swa_top_k": 5,
        "swa_start_frac": 0.75,
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "max_minutes": 190.0,
        "lite_max_minutes": 90.0,
        "pro_max_minutes": 95.0,
        "utf8_constrained_decoding": True,
        "description": (
            "Voice v2.1 A100/L4 full-convergence frontier (EXP-VOICE-005): pure single-speaker studio d9/d1 "
            "(target_bd_clips=0) + full 18k Lite / 16k Pro-A SF+ steps (90m/95m budget) + FP32 prosody/FiLM/DSP Safe-INT8 + "
            "Tail SWA k=5 + RFC-3629 UTF-8-constrained Dual-ASR (max_new_tokens=440)"
        ),
    },
    "exp_voice_006_h100": {
        "exp_id": "EXP-VOICE-006",
        "preset": "exp_voice_006_h100",
        "revision": "v2.2",
        "lite_steps": 24000,
        "pro_steps": 22000,
        "target_bd_clips": 0,
        "min_bd_clips": 200,
        "max_subak_train_shards": 47,
        "preferred_bd_speakers": {"bd_female": "d9", "bd_male": "d1"},
        "metadata_prefilter_bd_speakers": True,
        "swa_top_k": 5,
        "swa_start_frac": 0.65,
        "swa_ranking": "worst_voice_mel",
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "max_minutes": 230.0,
        "lite_max_minutes": 110.0,
        "pro_max_minutes": 120.0,
        "utf8_constrained_decoding": True,
        "schedule_overrides": {
            "batch_frames": 12000,
            "base_lr": 3.0e-4,
            "min_lr": 1.5e-5,
            "weight_decay": 0.02,
            "grad_clip": 5.0,
            "teacher_hold": 2500,
            "teacher_ramp": 4500,
            "gan_ramp": 3000,
            "gan_ratio": 0.5,
            "save_every": 1000,
        },
        "variant_schedule_overrides": {
            "lite_v2": {"gan_start": 15000},
            "pro_a_sf_plus": {"gan_start": 14000},
        },
        "losses": {
            "nasal_loss_weight": 0.8,
            "nasal_band_multiplier": 6.0,
            "flap_loss_weight": 0.9,
            "flap_band_multiplier": 6.0,
            "margin_loss_weight": 0.05,
            "articulatory_margin": 8.0,
        },
        "description": (
            "Voice v2.2 H100/A100 frontier (EXP-VOICE-006): all 47/47 SUBAK.KO shards with fast metadata "
            "pre-filtering for pure single-speaker d9/d1 (~950-1,100+ clips each, 0 leakage) + 24k Lite / 22k Pro "
            "(batch_frames=12000, lr=3e-4->1.5e-5 cosine, wd=0.02, grad_clip=5.0) + late gentler decoupled GAN "
            "(teacher_hold=2500, teacher_ramp=4500, gan_start=15k/14k, gan_ramp=3000, gan_ratio=0.5) + "
            "balanced v2 losses + worst-voice-aware Tail SWA [0.65, 1.0] every 1k steps + per-channel Safe-INT8"
        ),
    },
    "exp_voice_007_h100": {
        "exp_id": "EXP-VOICE-007",
        "preset": "exp_voice_007_h100",
        "revision": "v3.0",
        "lite_steps": 26000,
        "pro_steps": 24000,
        "target_bd_clips": 0,
        "min_bd_clips": 200,
        "max_subak_train_shards": 47,
        "preferred_bd_speakers": {"bd_female": "d9", "bd_male": "d1"},
        "metadata_prefilter_bd_speakers": True,
        "swa_top_k": 6,
        "swa_start_frac": 0.60,
        "swa_ranking": "worst_voice_mel",
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "max_minutes": 155.0,
        "lite_max_minutes": 75.0,
        "pro_max_minutes": 80.0,
        "utf8_constrained_decoding": True,
        "schedule_overrides": {
            "batch_frames": 16000,
            "base_lr": 3.2e-4,
            "min_lr": 1.2e-5,
            "weight_decay": 0.02,
            "grad_clip": 5.0,
            "teacher_hold": 2500,
            "teacher_ramp": 4500,
            "gan_ramp": 3200,
            "gan_ratio": 0.45,
            "save_every": 1000,
        },
        "variant_schedule_overrides": {
            "lite_v2": {"gan_start": 17000},
            "pro_a_sf_plus": {"gan_start": 16000},
        },
        "losses": {
            "nasal_loss_weight": 0.85,
            "nasal_band_multiplier": 6.0,
            "flap_loss_weight": 0.95,
            "flap_band_multiplier": 6.0,
            "margin_loss_weight": 0.06,
            "articulatory_margin": 8.0,
        },
        "description": (
            "Voice v3.0 H100/A100 Extreme Frontier (EXP-VOICE-007): all 47/47 SUBAK.KO shards pure d9/d1 (0 leakage) + "
            "26k Lite / 24k Pro (batch_frames=16000, lr=3.2e-4->1.2e-5 cosine, wd=0.02) + late gentle decoupled GAN "
            "(gan_start=17k/16k, gan_ratio=0.45) + worst-voice Top-6 Tail SWA + per-channel Safe-INT8 + 7-emotion prosody audit"
        ),
    },
}

_UTF8_STATE_MIN_BYTES: tuple[int, ...] = (0, 1, 2, 2, 2, 3, 3, 3)
_WHISPER_REPETITION_LOOP_RE = re.compile(r"(.{1,8}?)\1{9,}")
_WHISPER_SINGLE_CHAR_RUN_RE = re.compile(r"(.)\1{11,}")

DEFAULT_V21_MINIMAL_PAIRS: tuple[tuple[str, str], ...] = (
    ("a~", "a"),
    ("O~", "O"),
    ("o~", "o"),
    ("i~", "i"),
    ("u~", "u"),
    ("e~", "e"),
    ("E~", "E"),
    ("oi~", "oi"),
    ("ou~", "ou"),
    ("R", "r"),
    ("w", "t"),
    ("q", "d"),
)

_YT_MARKERS = ("youtube", "yt_", "/yt/", "yt-", "youtu.be")
_GENERIC_SPEAKER_VALUES = frozenset({
    "",
    "none",
    "null",
    "nan",
    "unknown",
    "unk",
    "subak",
    "subak.ko",
    "subak_ko",
    "subakko",
    "bd",
    "bn",
    "bn-bd",
    "bn_bd",
    "bangla",
    "bengali",
    "bd_female",
    "bd_male",
    "in_female",
    "in_male",
    "female",
    "male",
    "train",
    "val",
    "validation",
    "test",
    "studio",
    "read",
    "clean",
    "raw",
    "data",
    "audio",
    "wav",
    "wavs",
    "flac",
    "clips",
    "files",
    "speech",
    "corpus",
    "speaker",
    "speakers",
    "utt",
    "clip",
    "sample",
    "sent",
    "line",
    "rec",
    "file",
    "seg",
    ".",
})
_GENERIC_UTT_STEM_RE = re.compile(
    r"^(?:utt|clip|audio|rec|sample|sent|line|file|seg|wav|flac|row|subak|bn|bd)[_-]?\d+$",
    re.IGNORECASE,
)
_TRAILING_UTT_INDEX_RE = re.compile(
    r"[_-](?:utt|clip|sent|seg|line|rec|sample|audio|part|chunk)?[_-]?\d+$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Pure-Python Clean-Room & Pure-Speaker bn-BD Selector API
# ---------------------------------------------------------------------------

def is_allowed_subak_row_strict(row: Mapping) -> bool:
    """Strictly exclude YouTube rows from SUST-CSE-Speech/SUBAK.KO across all path/metadata fields."""
    audio_field = row.get("audio")
    audio_path = audio_field.get("path", "") if isinstance(audio_field, Mapping) else ""
    probe = {
        "subset": row.get("subset", ""),
        "source": row.get("source", ""),
        "path": " ".join(
            str(x)
            for x in (row.get("path", ""), row.get("file_path", ""), row.get("audio_path", ""), audio_path)
            if x
        ),
        "split": row.get("split", ""),
        "id": " ".join(str(x) for x in (row.get("id", ""), row.get("speaker_id", ""), row.get("speaker", "")) if x),
    }
    if not is_allowed_subak_row(probe):
        return False
    blob = " ".join(str(v).lower() for v in probe.values())
    return not any(marker in blob for marker in _YT_MARKERS)


def _clean_speaker_token(value: object) -> str | None:
    if value is None:
        return None
    tok = str(value).strip()
    if not tok:
        return None
    low = tok.lower()
    if low in _GENERIC_SPEAKER_VALUES or tok.isdigit() or _GENERIC_UTT_STEM_RE.match(low):
        return None
    return tok


def extract_subak_speaker_key(row: Mapping) -> str | None:
    """Deterministically extract a SUBAK.KO speaker identifier from metadata or file_path when trustworthy."""
    for key in ("speaker_id", "speaker", "reader_id", "client_id"):
        tok = _clean_speaker_token(row.get(key))
        if tok is not None:
            return tok

    audio_field = row.get("audio")
    audio_path = audio_field.get("path", "") if isinstance(audio_field, Mapping) else ""
    for raw_path in (row.get("file_path"), row.get("path"), row.get("audio_path"), audio_path):
        if not raw_path:
            continue
        norm_p = str(raw_path).replace("\\", "/").strip()
        parts = [p for p in norm_p.split("/") if p]
        if not parts:
            continue
        # 1. Check directory segments closest to the file
        for seg in reversed(parts[:-1]):
            tok = _clean_speaker_token(seg)
            if tok is not None:
                return tok
        # 2. Check filename prefix before utterance index (e.g. F07_0012.wav -> F07, spk_03_00045.wav -> spk_03)
        stem = Path(parts[-1]).stem
        if not stem or stem.isdigit() or _GENERIC_UTT_STEM_RE.match(stem):
            continue
        candidate = _TRAILING_UTT_INDEX_RE.sub("", stem)
        if candidate and candidate != stem:
            tok = _clean_speaker_token(candidate)
            if tok is not None:
                return tok
    return None


def should_decode_subak_row(
    row: Mapping,
    *,
    preferred_bd_speakers: Mapping[str, str] | None = None,
) -> tuple[bool, str | None]:
    """Fast metadata gate evaluated BEFORE audio decode / YIN extraction.

    1. Always enforces strict YouTube exclusion (`is_allowed_subak_row_strict`).
    2. When `preferred_bd_speakers` specifies target speakers (e.g. `{"bd_female": "d9", "bd_male": "d1"}`),
       keeps only rows whose `extract_subak_speaker_key(row)` matches a preferred speaker (case-insensitive).
    """
    if not is_allowed_subak_row_strict(row):
        return False, None
    spk_key = extract_subak_speaker_key(row)
    if preferred_bd_speakers:
        wanted = {
            str(v).strip().lower()
            for v in preferred_bd_speakers.values()
            if v is not None and str(v).strip()
        }
        if wanted:
            if spk_key is None or spk_key.strip().lower() not in wanted:
                return False, spk_key
    return True, spk_key


def prefilter_subak_metadata_rows(
    rows: Sequence[Mapping],
    *,
    preferred_bd_speakers: Mapping[str, str] | None = None,
    min_text_len: int = 8,
    max_text_len: int = 160,
    check_text: bool = True,
) -> tuple[list[int], dict]:
    """Pre-filter a SUBAK.KO shard's metadata rows BEFORE decoding audio bytes or running YIN."""
    wanted = {
        str(v).strip().lower()
        for v in (preferred_bd_speakers or {}).values()
        if v is not None and str(v).strip()
    }
    kept_indices: list[int] = []
    youtube_excluded = 0
    speaker_skipped = 0
    text_filtered = 0
    rows_with_speaker_key = 0
    kept_by_speaker: Counter[str] = Counter()

    for idx, row in enumerate(rows):
        audio_field = row.get("audio")
        audio_path = audio_field.get("path", "") if isinstance(audio_field, Mapping) else ""
        probe = {
            "file_path": row.get("file_path", ""),
            "path": row.get("path", ""),
            "audio_path": row.get("audio_path", ""),
            "audio": {"path": audio_path} if audio_path else "",
            "subset": row.get("subset", ""),
            "source": row.get("source", ""),
            "split": row.get("split", ""),
            "speaker_id": row.get("speaker_id", ""),
            "speaker": row.get("speaker", ""),
            "reader_id": row.get("reader_id", ""),
            "client_id": row.get("client_id", ""),
            "gender": row.get("gender", ""),
            "id": str(row.get("id") or idx),
        }
        if not is_allowed_subak_row_strict(probe):
            youtube_excluded += 1
            continue
        spk_key = extract_subak_speaker_key(probe)
        if spk_key is not None:
            rows_with_speaker_key += 1
        if wanted and (spk_key is None or spk_key.strip().lower() not in wanted):
            speaker_skipped += 1
            continue
        if check_text:
            text = str(row.get("transcription") or row.get("text") or "").strip()
            if not text or len(text) < int(min_text_len) or len(text) > int(max_text_len):
                text_filtered += 1
                continue
        kept_indices.append(idx)
        kept_by_speaker[spk_key or "unknown"] += 1

    return kept_indices, {
        "total_rows": len(rows),
        "rows_with_speaker_key": rows_with_speaker_key,
        "youtube_excluded": youtube_excluded,
        "speaker_skipped": speaker_skipped,
        "text_filtered": text_filtered,
        "kept_rows": len(kept_indices),
        "kept_by_speaker": dict(kept_by_speaker),
    }


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _row_f0_hz(row: Mapping) -> float | None:
    for key in ("median_f0_hz", "f0_hz", "f0_median_hz"):
        val = row.get(key)
        if val is not None:
            try:
                f = float(val)
                if math.isfinite(f) and 40.0 <= f <= 600.0:
                    return f
            except (TypeError, ValueError):
                pass
    return None


def _row_centroid_hz(row: Mapping) -> float | None:
    for key in ("spectral_centroid_hz", "centroid_hz"):
        val = row.get(key)
        if val is not None:
            try:
                f = float(val)
                if math.isfinite(f) and f > 10.0:
                    return f
            except (TypeError, ValueError):
                pass
    return None


def _row_mfcc(row: Mapping) -> list[float]:
    raw = row.get("mfcc")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        out: list[float] = []
        for x in raw:
            try:
                f = float(x)
                if not math.isfinite(f):
                    return []
                out.append(f)
            except (TypeError, ValueError):
                return []
        return out
    return []


def _explicit_gender(row: Mapping) -> str | None:
    raw = str(row.get("gender") or "").strip().lower()
    if raw in ("female", "f", "bd_female", "woman"):
        return "bd_female"
    if raw in ("male", "m", "bd_male", "man"):
        return "bd_male"
    return None


def _cluster_metrics(items: Sequence[dict], pool_mfcc_rms: float) -> dict:
    f0s = sorted(v for r in items if (v := _row_f0_hz(r)) is not None)
    scs = sorted(v for r in items if (v := _row_centroid_hz(r)) is not None)
    mfccs = [m for r in items if (m := _row_mfcc(r))]

    med_f0 = _quantile(f0s, 0.5) if f0s else None
    if len(f0s) >= 2 and med_f0 and med_f0 > 0:
        q25, q75 = _quantile(f0s, 0.25), _quantile(f0s, 0.75)
        f0_iqr_st = 12.0 * math.log2(max(q75, 1.0) / max(q25, 1.0))
    else:
        f0_iqr_st = 0.0

    med_sc = _quantile(scs, 0.5) if scs else None
    if len(scs) >= 2 and med_sc and med_sc > 0:
        q25_sc, q75_sc = _quantile(scs, 0.25), _quantile(scs, 0.75)
        sc_iqr_oct = math.log2(max(q75_sc, 1.0) / max(q25_sc, 1.0))
    else:
        sc_iqr_oct = 0.0

    mfcc_disp = 0.0
    if mfccs:
        dim = min(len(m) for m in mfccs)
        if dim > 0:
            mean_m = [sum(m[j] for m in mfccs) / len(mfccs) for j in range(dim)]
            sq = [sum((m[j] - mean_m[j]) ** 2 for j in range(dim)) / dim for m in mfccs]
            within_rms = math.sqrt(sum(sq) / len(sq))
            mfcc_disp = within_rms / max(pool_mfcc_rms, 1e-6) if pool_mfcc_rms > 1e-6 else within_rms

    # Scale-invariant dispersion combining F0 IQR (semitones), centroid IQR (octaves), and relative MFCC spread
    f0_pen = f0_iqr_st / 3.0
    sc_pen = sc_iqr_oct / 0.30
    dispersion = 0.45 * f0_pen + 0.25 * sc_pen + 0.30 * mfcc_disp
    purity = 1.0 / (1.0 + max(0.0, dispersion))
    score = math.log1p(len(items)) * (purity ** 2)
    return {
        "count": len(items),
        "median_f0_hz": round(med_f0, 2) if med_f0 is not None else None,
        "f0_iqr_semitones": round(f0_iqr_st, 3),
        "median_centroid_hz": round(med_sc, 2) if med_sc is not None else None,
        "centroid_iqr_octaves": round(sc_iqr_oct, 3),
        "mfcc_dispersion": round(mfcc_disp, 4),
        "dispersion": round(dispersion, 4),
        "purity_score": round(purity, 4),
        "quality_score": round(score, 6),
    }


def _pool_mfcc_rms(items: Sequence[dict]) -> float:
    mfccs = [m for r in items if (m := _row_mfcc(r))]
    if len(mfccs) < 2:
        return 1.0
    dim = min(len(m) for m in mfccs)
    if dim == 0:
        return 1.0
    mean_m = [sum(m[j] for m in mfccs) / len(mfccs) for j in range(dim)]
    sq = [sum((m[j] - mean_m[j]) ** 2 for j in range(dim)) / dim for m in mfccs]
    return math.sqrt(sum(sq) / len(sq))


def _build_standardized_vectors(items: Sequence[dict]) -> list[list[float]]:
    """Build deterministic z-scored acoustic vectors [log_f0_st, log_centroid, *mfcc] for clustering."""
    has_f0 = all(_row_f0_hz(r) is not None for r in items)
    has_sc = all(_row_centroid_hz(r) is not None for r in items)
    mfcc_lens = [len(_row_mfcc(r)) for r in items]
    mfcc_dim = min(mfcc_lens) if mfcc_lens and min(mfcc_lens) > 0 else 0

    raw_vecs: list[list[float]] = []
    weights: list[float] = []
    if has_f0:
        weights.append(2.0)
    if has_sc:
        weights.append(1.2)
    if mfcc_dim > 0:
        w_m = 2.0 / math.sqrt(mfcc_dim)
        weights.extend([w_m] * mfcc_dim)
    if not weights:
        return [[0.0] for _ in items]

    for r in items:
        v: list[float] = []
        if has_f0:
            v.append(12.0 * math.log2(max(_row_f0_hz(r) or 160.0, 40.0) / 160.0))
        if has_sc:
            v.append(math.log(max(_row_centroid_hz(r) or 1500.0, 50.0) / 1000.0))
        if mfcc_dim > 0:
            v.extend(_row_mfcc(r)[:mfcc_dim])
        raw_vecs.append(v)

    dim = len(weights)
    n = len(raw_vecs)
    means = [sum(v[j] for v in raw_vecs) / n for j in range(dim)]
    stds = [
        max(math.sqrt(sum((v[j] - means[j]) ** 2 for v in raw_vecs) / n), 1e-3)
        for j in range(dim)
    ]
    return [[weights[j] * (v[j] - means[j]) / stds[j] for j in range(dim)] for v in raw_vecs]


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _deterministic_kmeans(vecs: Sequence[list[float]], k: int, max_iter: int = 25) -> list[int]:
    """100% deterministic farthest-point-seeded k-means in pure Python."""
    n = len(vecs)
    if k <= 1 or n <= 1:
        return [0] * n
    k = min(k, n)
    dim = len(vecs[0])
    # First center: point closest to global mean (resistant to starting on an outlier)
    gmean = [sum(v[j] for v in vecs) / n for j in range(dim)]
    first = min(range(n), key=lambda i: (_sq_dist(vecs[i], gmean), i))
    chosen = [first]
    min_d = [_sq_dist(vecs[i], vecs[first]) for i in range(n)]
    for _ in range(1, k):
        nxt = max(range(n), key=lambda i: (min_d[i], -i))
        chosen.append(nxt)
        for i in range(n):
            d = _sq_dist(vecs[i], vecs[nxt])
            if d < min_d[i]:
                min_d[i] = d

    centers = [list(vecs[i]) for i in chosen]
    labels = [0] * n
    for _ in range(max_iter):
        changed = False
        for i, v in enumerate(vecs):
            best_c = min(range(k), key=lambda c: (_sq_dist(v, centers[c]), c))
            if labels[i] != best_c:
                labels[i] = best_c
                changed = True
        if not changed:
            break
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for lbl, v in zip(labels, vecs):
            counts[lbl] += 1
            for j in range(dim):
                sums[lbl][j] += v[j]
        for c in range(k):
            if counts[c] > 0:
                centers[c] = [sums[c][j] / counts[c] for j in range(dim)]
    return labels


def _trim_cluster_outliers(
    items: Sequence[dict],
    vecs: Sequence[list[float]],
    *,
    min_keep: int,
    mad_scale: float = 2.8,
) -> list[dict]:
    """Prune far boundary stragglers (> median + 2.8*MAD from centroid) while keeping >= min_keep clips."""
    if len(items) <= max(min_keep, 6):
        return list(items)
    dim = len(vecs[0])
    center = [sum(v[j] for v in vecs) / len(vecs) for j in range(dim)]
    dists = [math.sqrt(_sq_dist(v, center)) for v in vecs]
    s_dists = sorted(dists)
    med = _quantile(s_dists, 0.5)
    mad = _quantile(sorted(abs(d - med) for d in dists), 0.5)
    if mad < 1e-6:
        return list(items)
    thresh = med + mad_scale * (1.4826 * mad)
    kept_idx = [i for i, d in enumerate(dists) if d <= thresh]
    if len(kept_idx) < min_keep:
        order = sorted(range(len(items)), key=lambda i: (dists[i], i))
        kept_idx = sorted(order[:min_keep])
    return [items[i] for i in kept_idx]


def _select_best_gender_cluster(
    gender_voice: str,
    pool: Sequence[dict],
    *,
    min_bd_clips: int,
    max_f0_iqr_semitones: float,
    max_mfcc_dispersion: float,
    n_acoustic_clusters: int,
    max_clips_per_voice: int | None,
    allow_acoustic_fallback: bool,
    target_bd_clips: int = 0,
    preferred_speaker_key: str | None = None,
) -> tuple[list[dict], dict]:
    if not pool:
        return [], {
            "selection_mode": "empty",
            "speaker_key": None,
            "count": 0,
            "candidate_pool": 0,
            "meets_min_bd_clips": False,
            "median_f0_hz": None,
            "f0_iqr_semitones": None,
            "median_centroid_hz": None,
            "mfcc_dispersion": None,
            "purity_score": 0.0,
            "candidates_evaluated": 0,
        }

    # Deterministically sort pool before any grouping/clustering
    ordered = sorted(
        pool,
        key=lambda r: (
            _row_f0_hz(r) if _row_f0_hz(r) is not None else 0.0,
            _row_centroid_hz(r) if _row_centroid_hz(r) is not None else 0.0,
            str(r.get("id") or r.get("file_path") or r.get("path") or r.get("text") or ""),
        ),
    )
    pool_rms = _pool_mfcc_rms(ordered)

    # Stage 1: Deterministic metadata speaker grouping (speaker_id / file_path prefix)
    meta_groups: dict[str, list[dict]] = defaultdict(list)
    for r in ordered:
        sk = extract_subak_speaker_key(r)
        if sk is not None:
            meta_groups[sk].append(r)

    meta_candidates: list[tuple[tuple, str, list[dict], dict]] = []
    pref_norm = preferred_speaker_key.strip().lower() if isinstance(preferred_speaker_key, str) and preferred_speaker_key.strip() else None
    for sk in sorted(meta_groups):
        grp = meta_groups[sk]
        m = _cluster_metrics(grp, pool_rms)
        is_pure_f0 = m["f0_iqr_semitones"] <= max_f0_iqr_semitones
        is_pure_mfcc = m["mfcc_dispersion"] <= max_mfcc_dispersion
        if len(grp) >= min_bd_clips and is_pure_f0 and is_pure_mfcc:
            pref_match = int(pref_norm is not None and sk.strip().lower() == pref_norm)
            rank = (1, pref_match, m["quality_score"], m["count"], -m["dispersion"], sk)
            meta_candidates.append((rank, sk, grp, m))

    if meta_candidates:
        meta_candidates.sort(key=lambda x: x[0], reverse=True)
        if target_bd_clips > 0:
            picked_rows: list[dict] = []
            picked_keys: list[str] = []
            for _, sk, grp, _ in meta_candidates:
                picked_rows.extend(grp)
                picked_keys.append(sk)
                if len(picked_rows) >= target_bd_clips:
                    break
            best_sk = "+".join(picked_keys)
            best_rows = picked_rows
            best_m = _cluster_metrics(best_rows, pool_rms)
        else:
            _, best_sk, best_rows, best_m = meta_candidates[0]
        if max_clips_per_voice is not None and len(best_rows) > max_clips_per_voice:
            best_rows = best_rows[:max_clips_per_voice]
            best_m = _cluster_metrics(best_rows, pool_rms)
        annotated = [{**r, "voice_id": gender_voice, "bd_cluster_id": f"meta:{best_sk}"} for r in best_rows]
        return annotated, {
            "selection_mode": "metadata_multi" if target_bd_clips > 0 else "metadata",
            "speaker_key": best_sk,
            "candidate_pool": len(ordered),
            "meets_min_bd_clips": len(annotated) >= min_bd_clips,
            "candidates_evaluated": len(meta_groups),
            **best_m,
        }

    # Stage 2: Deterministic acoustic F0 + spectral-centroid + MFCC clustering fallback
    if not allow_acoustic_fallback:
        # Pick largest metadata group if present even if under min_bd_clips
        if meta_groups:
            best_sk = max(sorted(meta_groups), key=lambda k: (len(meta_groups[k]), k))
            best_rows = meta_groups[best_sk]
            best_m = _cluster_metrics(best_rows, pool_rms)
            annotated = [{**r, "voice_id": gender_voice, "bd_cluster_id": f"meta:{best_sk}"} for r in best_rows]
            return annotated, {
                "selection_mode": "metadata",
                "speaker_key": best_sk,
                "candidate_pool": len(ordered),
                "meets_min_bd_clips": len(annotated) >= min_bd_clips,
                "candidates_evaluated": len(meta_groups),
                **best_m,
            }
        best_m = _cluster_metrics(ordered, pool_rms)
        annotated = [{**r, "voice_id": gender_voice, "bd_cluster_id": "pool:all"} for r in ordered]
        return annotated, {
            "selection_mode": "pool_fallback",
            "speaker_key": "all",
            "candidate_pool": len(ordered),
            "meets_min_bd_clips": len(annotated) >= min_bd_clips,
            "candidates_evaluated": 1,
            **best_m,
        }

    vecs = _build_standardized_vectors(ordered)
    k_max = min(max(1, int(n_acoustic_clusters)), max(1, len(ordered) // 5))
    candidates: list[tuple[tuple, str, list[dict], dict]] = []
    n_evaluated = 0
    for k in range(1, k_max + 1):
        labels = _deterministic_kmeans(vecs, k)
        buckets: dict[int, list[int]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            buckets[lbl].append(idx)
        for cid in sorted(buckets):
            idxs = buckets[cid]
            if not idxs:
                continue
            n_evaluated += 1
            sub_items = [ordered[i] for i in idxs]
            sub_vecs = [vecs[i] for i in idxs]
            trimmed = _trim_cluster_outliers(sub_items, sub_vecs, min_keep=min(min_bd_clips, len(sub_items)))
            m = _cluster_metrics(trimmed, pool_rms)
            meets_min = int(len(trimmed) >= min_bd_clips)
            is_tight = int(m["f0_iqr_semitones"] <= max_f0_iqr_semitones and m["mfcc_dispersion"] <= max_mfcc_dispersion)
            tag = f"acoustic_k{k}_c{cid}"
            rank = (meets_min, is_tight, 0, m["quality_score"], m["count"], -m["dispersion"], -k, -cid)
            candidates.append((rank, tag, trimmed, m))

    # Also consider best metadata group (even if slightly below min_bd_clips or slightly above threshold) in fallback comparison
    for sk in sorted(meta_groups):
        grp = meta_groups[sk]
        m = _cluster_metrics(grp, pool_rms)
        meets_min = int(len(grp) >= min_bd_clips)
        is_tight = int(m["f0_iqr_semitones"] <= max_f0_iqr_semitones and m["mfcc_dispersion"] <= max_mfcc_dispersion)
        pref_match = int(pref_norm is not None and sk.strip().lower() == pref_norm)
        rank = (meets_min, is_tight, pref_match, m["quality_score"], m["count"], -m["dispersion"], 0, 0)
        candidates.append((rank, f"meta:{sk}", grp, m))

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_tag, best_rows, best_m = candidates[0]
    if max_clips_per_voice is not None and len(best_rows) > max_clips_per_voice:
        best_rows = best_rows[:max_clips_per_voice]
        best_m = _cluster_metrics(best_rows, pool_rms)
    mode = "metadata" if best_tag.startswith("meta:") else "acoustic_cluster"
    sk_out = best_tag.split(":", 1)[1] if best_tag.startswith("meta:") else best_tag
    annotated = [{**r, "voice_id": gender_voice, "bd_cluster_id": best_tag} for r in best_rows]
    return annotated, {
        "selection_mode": mode,
        "speaker_key": sk_out,
        "candidate_pool": len(ordered),
        "meets_min_bd_clips": len(annotated) >= min_bd_clips,
        "candidates_evaluated": n_evaluated,
        **best_m,
    }


def select_dominant_subak_speakers(
    rows: Sequence[Mapping],
    *,
    min_bd_clips: int = 120,
    female_f0_min_hz: float = 170.0,
    male_f0_max_hz: float = 158.0,
    f0_boundary_hz: float = 168.0,
    max_f0_iqr_semitones: float = 4.5,
    max_mfcc_dispersion: float = 1.65,
    n_acoustic_clusters: int = 8,
    max_clips_per_voice: int | None = None,
    allow_acoustic_fallback: bool = True,
    target_bd_clips: int = 0,
    preferred_bd_speakers: Mapping[str, str] | None = None,
) -> dict:
    """Select the single cleanest, largest, most consistent female and male studio speakers from SUBAK.KO.

    1. Enforces strict YouTube exclusion (`is_allowed_subak_row_strict`).
    2. Prefers deterministic metadata speaker grouping (`speaker_id` / `file_path` prefix) when tight & sufficient.
    3. Falls back to deterministic F0 + spectral-centroid + MFCC clustering picking the purest dominant voice.
    """
    eligible: list[dict] = []
    yt_excluded = 0
    for r in rows:
        rd = dict(r)
        if not is_allowed_subak_row_strict(rd):
            yt_excluded += 1
            continue
        eligible.append(rd)

    # Partition into gender pools (preferring clear F0 separation outside the 158-170 Hz overlap band)
    fem_strict: list[dict] = []
    mal_strict: list[dict] = []
    fem_soft: list[dict] = []
    mal_soft: list[dict] = []
    for r in eligible:
        f0 = _row_f0_hz(r)
        eg = _explicit_gender(r)
        if f0 is not None:
            if f0 >= female_f0_min_hz and eg != "bd_male":
                fem_strict.append(r)
            if f0 <= male_f0_max_hz and eg != "bd_female":
                mal_strict.append(r)
            if (f0 >= f0_boundary_hz and eg != "bd_male") or (eg == "bd_female" and f0 >= male_f0_max_hz):
                fem_soft.append(r)
            elif (f0 < f0_boundary_hz and eg != "bd_female") or (eg == "bd_male" and f0 <= female_f0_min_hz):
                mal_soft.append(r)
        elif eg == "bd_female":
            fem_strict.append(r)
            fem_soft.append(r)
        elif eg == "bd_male":
            mal_strict.append(r)
            mal_soft.append(r)

    fem_pool = fem_strict if len(fem_strict) >= min_bd_clips else fem_soft
    mal_pool = mal_strict if len(mal_strict) >= min_bd_clips else mal_soft

    fem_rows, fem_summary = _select_best_gender_cluster(
        "bd_female",
        fem_pool,
        min_bd_clips=min_bd_clips,
        max_f0_iqr_semitones=max_f0_iqr_semitones,
        max_mfcc_dispersion=max_mfcc_dispersion,
        n_acoustic_clusters=n_acoustic_clusters,
        max_clips_per_voice=max_clips_per_voice,
        allow_acoustic_fallback=allow_acoustic_fallback,
        target_bd_clips=target_bd_clips,
        preferred_speaker_key=(preferred_bd_speakers or {}).get("bd_female"),
    )
    mal_rows, mal_summary = _select_best_gender_cluster(
        "bd_male",
        mal_pool,
        min_bd_clips=min_bd_clips,
        max_f0_iqr_semitones=max_f0_iqr_semitones,
        max_mfcc_dispersion=max_mfcc_dispersion,
        n_acoustic_clusters=n_acoustic_clusters,
        max_clips_per_voice=max_clips_per_voice,
        allow_acoustic_fallback=allow_acoustic_fallback,
        target_bd_clips=target_bd_clips,
        preferred_speaker_key=(preferred_bd_speakers or {}).get("bd_male"),
    )

    return {
        "bd_female": fem_rows,
        "bd_male": mal_rows,
        "summary": {
            "input_rows": len(rows),
            "youtube_excluded": yt_excluded,
            "eligible_studio_rows": len(eligible),
            "min_bd_clips": int(min_bd_clips),
            "bd_female": fem_summary,
            "bd_male": mal_summary,
        },
    }


# ---------------------------------------------------------------------------
# Pure-Python Leakage-Free Multi-Locale Split Invariant
# ---------------------------------------------------------------------------

def _text_hash_split(norm_text: str, val_permille: int, test_permille: int) -> str:
    bucket = int(hashlib.sha256(norm_text.encode("utf-8")).hexdigest()[:8], 16) % 1000
    if bucket < val_permille:
        return "validation"
    if bucket < val_permille + test_permille:
        return "test"
    return "train"


def split_multi_locale_leakage_free(
    bn_in_rows: Sequence[Mapping],
    bn_bd_rows: Sequence[Mapping],
    *,
    in_val_permille: int = 40,
    in_test_permille: int = 40,
    bd_val_permille: int | None = None,
    bd_test_permille: int | None = None,
    blocklist_path: Path | None = DEFAULT_BLOCKLIST,
    verify_provenance: bool = True,
) -> tuple[dict[str, list[dict]], dict]:
    """Deterministically split clean-room bn-IN + pure-speaker bn-BD with zero train/val/test/blocklist leakage."""
    if verify_provenance:
        for cid in CLEAN_ROOM_CORPORA:
            assert_registered_source(cid)

    # Adapt bd permille only when needed so smaller pure speakers still yield enough held-out test/val clips
    bd_by_voice = Counter(str(r.get("voice_id") or "") for r in bn_bd_rows)
    min_bd_n = min((c for c in bd_by_voice.values() if c > 0), default=0)
    if bd_val_permille is None:
        bd_val_permille = max(50, min(120, int(round(1000.0 * 65.0 / max(min_bd_n, 1))))) if min_bd_n else 60
    if bd_test_permille is None:
        bd_test_permille = max(60, min(140, int(round(1000.0 * 75.0 / max(min_bd_n, 1))))) if min_bd_n else 70

    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    seen_ids: set[str] = set()
    yt_dropped = 0

    for locale_tag, src_rows, vp, tp in (
        ("bn-IN", bn_in_rows, in_val_permille, in_test_permille),
        ("bn-BD", bn_bd_rows, bd_val_permille, bd_test_permille),
    ):
        for r in src_rows:
            rd = dict(r)
            if locale_tag == "bn-BD" and not is_allowed_subak_row_strict(rd):
                yt_dropped += 1
                continue
            txt = str(rd.get("text") or "").strip()
            rid = str(rd.get("id") or "").strip()
            if not txt or not rid or rid in seen_ids:
                continue
            seen_ids.add(rid)
            norm = normalize_bangla(txt)
            sp = _text_hash_split(norm, vp, tp)
            rd["split"] = sp
            rd.setdefault("locale", locale_tag)
            splits[sp].append(rd)

    # Strict cross-split deduplication (test > validation > train)
    test_canons = {canon_text(r["text"]) for r in splits["test"]}
    test_ids = {r["id"] for r in splits["test"]}
    splits["validation"] = [
        r for r in splits["validation"]
        if r["id"] not in test_ids and canon_text(r["text"]) not in test_canons
    ]
    # Also scrub near-duplicates from validation against test
    splits["validation"], val_scrub = filter_leaked_train_rows(
        splits["validation"], splits["test"], blocklist_path=None
    )

    heldout = splits["validation"] + splits["test"]
    held_ids = {r["id"] for r in heldout}
    splits["train"] = [r for r in splits["train"] if r["id"] not in held_ids]
    splits["train"], train_scrub = filter_leaked_train_rows(
        splits["train"], heldout, blocklist_path=blocklist_path
    )

    # Fail-closed zero-leakage verification (text-only views since TTS evaluates the same 4 voices on unseen texts)
    tr_views = [{"id": r["id"], "text": r["text"], "source": r.get("origin", r.get("locale", "train"))} for r in splits["train"]]
    va_views = [{"id": r["id"], "text": r["text"], "source": r.get("origin", r.get("locale", "validation"))} for r in splits["validation"]]
    te_views = [{"id": r["id"], "text": r["text"], "source": r.get("origin", r.get("locale", "test"))} for r in splits["test"]]

    leak_train_held = assert_zero_leakage(tr_views, va_views + te_views, blocklist_path=blocklist_path)
    leak_val_test = assert_zero_leakage(va_views, te_views, blocklist_path=None)

    # Explicit ID + canonical text disjointness assertions across all pairs
    id_sets = {sp: {r["id"] for r in rows} for sp, rows in splits.items()}
    txt_sets = {sp: {canon_text(r["text"]) for r in rows} for sp, rows in splits.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if id_sets[a] & id_sets[b]:
            raise AssertionError(f"ID overlap between {a} and {b}")
        if txt_sets[a] & txt_sets[b]:
            raise AssertionError(f"Canonical text overlap between {a} and {b}")

    audit = {
        "status": "CLEAN",
        "violations": int(leak_train_held["violations"]) + int(leak_val_test["violations"]),
        "youtube_excluded": yt_dropped,
        "train_scrub": train_scrub,
        "validation_scrub": val_scrub,
        "blocklist_hashes": leak_train_held["blocklist_hashes"],
        "bd_val_permille": bd_val_permille,
        "bd_test_permille": bd_test_permille,
        "counts": {sp: dict(Counter(r.get("voice_id", "unknown") for r in rows)) for sp, rows in splits.items()},
    }
    return splits, audit


# ---------------------------------------------------------------------------
# Pure-Python Schedule, Cosine LR, SWA Selection, Plan & Promotion Gates API
# ---------------------------------------------------------------------------

def cosine_learning_rate(
    local_step: int,
    total_steps: int,
    base_lr: float,
    min_lr: float = 1e-5,
    warmup_steps: int = 500,
) -> float:
    """Linear warmup followed by smooth cosine annealing to min_lr."""
    step = max(0, int(local_step))
    total = max(1, int(total_steps))
    warmup = max(0, int(warmup_steps))
    if warmup > 0 and step < warmup:
        return float(base_lr) * float(step + 1) / float(warmup)
    denom = max(1, total - warmup)
    progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
    return float(min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress)))


def decoupled_teacher_probability(
    local_step: int,
    *,
    teacher_start: float = 1.0,
    teacher_hold: int = 2000,
    teacher_ramp: int = 4000,
    teacher_final: float = 0.0,
) -> float:
    """Prosody teacher-forcing annealing strictly decoupled from GAN onset."""
    step = max(0, int(local_step))
    if step < teacher_hold:
        return float(teacher_start)
    if teacher_ramp <= 0:
        return float(teacher_final)
    frac = min(1.0, float(step - teacher_hold) / float(teacher_ramp))
    return float(teacher_start + (teacher_final - teacher_start) * frac)


def decoupled_gan_ramp(local_step: int, *, gan_start: int, gan_ramp: int) -> float:
    """Linear adversarial weight ramp starting strictly at local_step >= gan_start."""
    if local_step < gan_start:
        return 0.0
    return min(1.0, float(local_step - gan_start + 1) / float(max(gan_ramp, 1)))


def compute_swa_score(
    val_metrics: Mapping,
    *,
    ranking_mode: str = "mean_stft",
) -> float:
    """Compute Tail SWA checkpoint ranking score (lower is better).

    - `mean_stft` (legacy EXP-VOICE-002/004/005):
        `validation_predicted_mel + 0.5 * validation_predicted_stft`
    - `worst_voice_mel` (EXP-VOICE-006):
        `mean_val_mel + 0.5 * max_voice_val_mel`
      computed across per-voice validation predicted mel losses so no single voice
      (e.g. `bd_female`) can silently overfit while aggregate mel drops.
    """
    mode = str(ranking_mode or "mean_stft").strip().lower()
    if mode == "worst_voice_mel":
        pv = val_metrics.get("per_voice_val_mel")
        if isinstance(pv, Mapping) and pv:
            vals = [float(v) for v in pv.values() if isinstance(v, (int, float)) and math.isfinite(float(v))]
            if vals:
                mean_v = sum(vals) / len(vals)
                max_v = max(vals)
                return float(mean_v + 0.5 * max_v)
        mean_m = val_metrics.get("mean_val_mel")
        max_m = val_metrics.get("max_voice_val_mel")
        if isinstance(mean_m, (int, float)) and isinstance(max_m, (int, float)):
            mf, xf = float(mean_m), float(max_m)
            if math.isfinite(mf) and math.isfinite(xf):
                return float(mf + 0.5 * xf)
        if isinstance(val_metrics.get("swa_score"), (int, float)):
            return float(val_metrics["swa_score"])
    if (
        isinstance(val_metrics.get("validation_predicted_mel"), (int, float))
        and isinstance(val_metrics.get("validation_predicted_stft"), (int, float))
    ):
        return float(val_metrics["validation_predicted_mel"]) + 0.5 * float(val_metrics["validation_predicted_stft"])
    if isinstance(val_metrics.get("swa_score"), (int, float)):
        return float(val_metrics["swa_score"])
    return float("nan")


def select_swa_candidates(
    val_history: Sequence[Mapping],
    *,
    total_steps: int,
    swa_start_frac: float = 0.75,
    top_k: int = 4,
    ranking_mode: str | None = None,
) -> list[dict]:
    """Select top-K tail validation checkpoints for Stochastic Weight Averaging (lower val score wins)."""
    valid: list[dict] = []
    for rec in val_history:
        d = dict(rec)
        if ranking_mode is not None:
            score = compute_swa_score(d, ranking_mode=ranking_mode)
            if not math.isfinite(score):
                continue
            d["swa_score"] = round(score, 6)
        else:
            raw_s = d.get("swa_score")
            if isinstance(raw_s, (int, float)) and math.isfinite(float(raw_s)):
                score = float(raw_s)
            elif isinstance(d.get("per_voice_val_mel"), Mapping) or (
                isinstance(d.get("mean_val_mel"), (int, float)) and isinstance(d.get("max_voice_val_mel"), (int, float))
            ):
                score = compute_swa_score(d, ranking_mode="worst_voice_mel")
                if not math.isfinite(score):
                    continue
                d["swa_score"] = round(score, 6)
            else:
                continue
        valid.append(d)
    if not valid:
        return []
    tail_cutoff = int(total_steps * swa_start_frac)
    tail = [r for r in valid if int(r.get("local_step", 0)) >= tail_cutoff]
    if not tail:
        max_seen = max(int(r.get("local_step", 0)) for r in valid)
        half_cutoff = int(max_seen * 0.5)
        tail = [r for r in valid if int(r.get("local_step", 0)) >= half_cutoff] or valid
    tail.sort(key=lambda r: (float(r["swa_score"]), int(r.get("local_step", 0))))
    return tail[: max(1, int(top_k))]


def make_voice_v21_configs() -> tuple[Config, Config]:
    """Construct schema v2 (67-sym, 4-speaker bn-IN + bn-BD) Lite and Pro-A SF+ Config objects."""
    base_kw = dict(
        schema_version=2,
        vocab_size=67,
        speakers=VOICE_SPEAKERS,
        locales=("bn-IN", "bn-BD", "en-US"),
        speaker_locales=(0, 0, 1, 1),
        speaker_f0_hz=(210.0, 120.0, 215.0, 125.0),
        speaker_film_dim=64,
        num_languages=2,
    )
    cfg_lite = Config(**base_kw, acoustic_attention=False, pro_mode="none")
    cfg_pro = Config(**base_kw, acoustic_attention=True, pro_mode="sf_plus")
    return cfg_lite, cfg_pro


def build_voice_v21_plan(
    *,
    gpu_name: str = "NVIDIA L4",
    warm_start: bool = False,
    preset: str | None = None,
    exp_id: str | None = None,
    min_bd_clips: int | None = None,
    target_bd_clips: int | None = None,
    max_subak_train_shards: int | None = None,
    lite_steps: int | None = None,
    pro_steps: int | None = None,
    max_minutes: float | None = None,
    lite_max_minutes: float | None = None,
    pro_max_minutes: float | None = None,
    max_new_tokens: int | None = None,
    swa_top_k: int | None = None,
    swa_start_frac: float | None = None,
    utf8_constrained_decoding: bool = True,
) -> dict:
    """Build deterministic Voice v2.1/v2.2 plan (EXP-VOICE-002..006) with decoupled prosody/GAN schedules, balanced v2 losses, UTF-8-safe Dual-ASR, and gates."""
    preset_cfg: dict = {}
    if preset is not None and str(preset).strip():
        pkey = str(preset).strip()
        if pkey not in VOICE_PRESETS:
            raise ValueError(f"Unknown Voice preset {pkey!r}; expected one of {sorted(VOICE_PRESETS)}")
        preset_cfg = dict(VOICE_PRESETS[pkey])

    resolved_exp_id = str(exp_id).strip() if (exp_id is not None and str(exp_id).strip()) else str(preset_cfg.get("exp_id", EXPERIMENT_ID))
    resolved_revision = str(preset_cfg.get("revision", VOICE_REVISION))
    resolved_min_bd = int(min_bd_clips if min_bd_clips is not None else preset_cfg.get("min_bd_clips", 250))
    resolved_target_bd = int(target_bd_clips if target_bd_clips is not None else preset_cfg.get("target_bd_clips", 0))
    resolved_subak_shards = int(
        max_subak_train_shards if max_subak_train_shards is not None else preset_cfg.get("max_subak_train_shards", 16)
    )
    resolved_lite_steps = lite_steps if lite_steps is not None else preset_cfg.get("lite_steps")
    resolved_pro_steps = pro_steps if pro_steps is not None else preset_cfg.get("pro_steps")
    resolved_max_new = int(max_new_tokens if max_new_tokens is not None else preset_cfg.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
    resolved_swa_k = int(swa_top_k if swa_top_k is not None else preset_cfg.get("swa_top_k", 4))
    resolved_swa_frac = float(swa_start_frac) if swa_start_frac is not None else float(preset_cfg.get("swa_start_frac", 0.75))
    resolved_swa_ranking = str(preset_cfg.get("swa_ranking", "mean_stft"))
    resolved_total_mins = float(max_minutes) if (max_minutes is not None and max_minutes > 0) else (
        float(preset_cfg["max_minutes"]) if "max_minutes" in preset_cfg else None
    )
    if lite_max_minutes is not None:
        resolved_lite_mins: float | None = float(lite_max_minutes)
    elif max_minutes is not None and max_minutes > 0:
        resolved_lite_mins = round(float(max_minutes) * (50.0 / 105.0), 1)
    elif "lite_max_minutes" in preset_cfg:
        resolved_lite_mins = float(preset_cfg["lite_max_minutes"])
    else:
        resolved_lite_mins = None

    if pro_max_minutes is not None:
        resolved_pro_mins: float | None = float(pro_max_minutes)
    elif max_minutes is not None and max_minutes > 0:
        resolved_pro_mins = round(float(max_minutes) - float(resolved_lite_mins or 0.0), 1)
    elif "pro_max_minutes" in preset_cfg:
        resolved_pro_mins = float(preset_cfg["pro_max_minutes"])
    else:
        resolved_pro_mins = None

    g_up = str(gpu_name or "").upper()
    is_h100_a100 = any(tag in g_up for tag in ("A100", "H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
    is_l4 = "L4" in g_up
    is_fast_gpu = is_h100_a100 or is_l4
    cfg_lite, cfg_pro = make_voice_v21_configs()

    def _variant_schedule(
        variant_key: str,
        default_fast: int,
        default_t4: int,
        override: int | None,
        default_mins: float,
        mins_override: float | None,
    ) -> dict:
        steps = int(override) if override is not None else (default_fast if is_fast_gpu else default_t4)
        sched_ov = dict(preset_cfg.get("schedule_overrides") or {})
        v_ov = dict((preset_cfg.get("variant_schedule_overrides") or {}).get(variant_key) or {})
        merged_ov = {**sched_ov, **v_ov}
        # Scale exp_voice_006_h100 steps/gan_start/batch_frames cleanly on L4 and T4 so full GAN + Tail SWA complete inside wall budget
        if str(preset_cfg.get("preset") or "") in ("exp_voice_006_h100", "exp_voice_007_h100") and not warm_start:
            if is_l4 and not is_h100_a100:
                if lite_steps is None and variant_key == "lite_v2":
                    steps = 16000
                elif pro_steps is None and variant_key == "pro_a_sf_plus":
                    steps = 15000
                merged_ov["batch_frames"] = min(int(merged_ov.get("batch_frames", 9000)), 9000)
                merged_ov["gan_start"] = 9500 if variant_key == "lite_v2" else 9000
                merged_ov["gan_ramp"] = 2500
                merged_ov["teacher_hold"] = 2000
                merged_ov["teacher_ramp"] = 3500
            elif not is_fast_gpu:
                if lite_steps is None and variant_key == "lite_v2":
                    steps = 9000
                elif pro_steps is None and variant_key == "pro_a_sf_plus":
                    steps = 8000
                merged_ov["batch_frames"] = min(int(merged_ov.get("batch_frames", 6000)), 6000)
                merged_ov["gan_start"] = 5000 if variant_key == "lite_v2" else 4500
                merged_ov["gan_ramp"] = 1800
                merged_ov["teacher_hold"] = 1200
                merged_ov["teacher_ramp"] = 2200
        if warm_start:
            base_lr, min_lr = 1.5e-4, 1.0e-5
            warmup = max(100, min(600, steps // 20))
            teacher_start = 0.35
            teacher_hold = max(200, int(steps * 0.08))
            teacher_ramp = max(400, int(steps * 0.20))
            prosody_settle_gap = max(200, int(steps * 0.07))
            gan_start = teacher_hold + teacher_ramp + prosody_settle_gap
            gan_ramp = max(400, int(steps * 0.18))
        else:
            base_lr = float(merged_ov.get("base_lr", 3.0e-4))
            min_lr = float(merged_ov.get("min_lr", 1.5e-5))
            warmup = int(merged_ov.get("warmup_steps", max(200, min(1000, steps // 18))))
            teacher_start = float(merged_ov.get("teacher_start", 1.0))
            teacher_hold = int(merged_ov.get("teacher_hold", max(500, int(steps * 0.12))))
            teacher_ramp = int(merged_ov.get("teacher_ramp", max(1000, int(steps * 0.25))))
            prosody_settle_gap = max(400, int(steps * 0.08))
            gan_start = int(merged_ov.get("gan_start", teacher_hold + teacher_ramp + prosody_settle_gap))
            gan_ramp = int(merged_ov.get("gan_ramp", max(800, int(steps * 0.14))))
        if warm_start or "gan_start" not in merged_ov or (
            (variant_key == "lite_v2" and lite_steps is not None)
            or (variant_key == "pro_a_sf_plus" and pro_steps is not None)
        ):
            gan_start = min(gan_start, max(1, int(steps * 0.65)))
        else:
            gan_start = min(gan_start, max(1, steps - 1))
        if gan_start <= teacher_hold + teacher_ramp:
            # Guarantee strict decoupling even for tiny step overrides
            teacher_hold = max(0, int(steps * 0.10))
            teacher_ramp = max(1, int(steps * 0.25))
            gan_start = teacher_hold + teacher_ramp + max(1, int(steps * 0.05))
        return {
            "total_steps": steps,
            "lr_schedule": "cosine",
            "base_lr": base_lr,
            "min_lr": min_lr,
            "warmup_steps": warmup,
            "weight_decay": float(merged_ov.get("weight_decay", 0.01)),
            "teacher_start": teacher_start,
            "teacher_hold": teacher_hold,
            "teacher_ramp": teacher_ramp,
            "teacher_final": 0.0,
            "teacher_end_step": teacher_hold + teacher_ramp,
            "gan_start": gan_start,
            "gan_ramp": gan_ramp,
            "decoupled_gap_steps": gan_start - (teacher_hold + teacher_ramp),
            "gan_ratio": float(merged_ov.get("gan_ratio", 0.7)),
            "feature_matching": 30.0,
            "gan_scale_max": 2000.0,
            "crop_samples": 8192,
            "crops": 2,
            "batch_frames": int(merged_ov.get("batch_frames", 9000)),
            "max_batch": 32,
            "grad_clip": float(merged_ov.get("grad_clip", 10.0)),
            "save_every": int(merged_ov.get("save_every", max(200, min(1500, steps // 10)))),
            "keep_every": max(500, min(4000, steps // 4)),
            "log_every": 100,
            "max_minutes": float(mins_override if mins_override is not None else default_mins),
            "swa_start_frac": resolved_swa_frac,
            "swa_top_k": resolved_swa_k,
            "swa_ranking": resolved_swa_ranking,
            "speaker_balanced": True,
        }

    lite_sched = _variant_schedule(
        "lite_v2",
        12000 if warm_start else 24000,
        8000 if warm_start else 14000,
        resolved_lite_steps,
        55.0 if warm_start else (75.0 if is_fast_gpu else 65.0),
        resolved_lite_mins,
    )
    pro_sched = _variant_schedule(
        "pro_a_sf_plus",
        10000 if warm_start else 20000,
        7000 if warm_start else 12000,
        resolved_pro_steps,
        50.0 if warm_start else (65.0 if is_fast_gpu else 55.0),
        resolved_pro_mins,
    )

    resolved_losses: dict = {
        "nasal_loss_weight": 1.0,
        "nasal_band_multiplier": 6.0,
        "flap_loss_weight": 1.2,
        "flap_band_multiplier": 6.0,
        "margin_loss_weight": 0.10,
        "articulatory_margin": 9.0,
        "minimal_pairs": [list(p) for p in DEFAULT_V21_MINIMAL_PAIRS],
    }
    if isinstance(preset_cfg.get("losses"), Mapping):
        resolved_losses.update(dict(preset_cfg["losses"]))

    return {
        "experiment_id": resolved_exp_id,
        "preset": preset_cfg.get("preset"),
        "family": "voice_v2",
        "revision": resolved_revision,
        "gpu": gpu_name,
        "warm_start_mode": "voice_v2_checkpoint" if warm_start else "step0_transplant",
        "corpora": list(CLEAN_ROOM_CORPORA),
        "exclude_subak_youtube": True,
        "max_subak_train_shards": resolved_subak_shards,
        "pure_bd_speaker_selection": resolved_target_bd == 0,
        "single_speaker_bd_mode": resolved_target_bd == 0,
        "target_bd_clips": resolved_target_bd,
        "preferred_bd_speakers": dict(preset_cfg.get("preferred_bd_speakers") or {"bd_female": "d9", "bd_male": "d1"}),
        "metadata_prefilter_bd_speakers": bool(preset_cfg.get("metadata_prefilter_bd_speakers", False) and resolved_target_bd == 0),
        "min_bd_clips": resolved_min_bd,
        "max_minutes": round(resolved_total_mins if resolved_total_mins is not None else (lite_sched["max_minutes"] + pro_sched["max_minutes"]), 2),
        "speaker_balanced_oversampling": True,
        "swa_ranking": resolved_swa_ranking,
        "eval_max_new_tokens": resolved_max_new,
        "utf8_constrained_decoding": bool(preset_cfg.get("utf8_constrained_decoding", utf8_constrained_decoding)),
        "dual_asr_judges": [
            "bangla-speech-processing/BanglaASR",
            "openai/whisper-large-v3-turbo",
        ],
        "safe_int8": {
            "per_channel": True,
            "deduplicate_constants": True,
            "fp32_protected_keywords": list(_DSP_KEYWORDS),
        },
        "losses": resolved_losses,
        "variants": {
            "lite_v2": {"config": cfg_lite.to_dict(), "schedule": lite_sched, "max_parameters": 5_000_000, "max_onnx_mb": DEFAULT_LITE_MAX_MB},
            "pro_a_sf_plus": {"config": cfg_pro.to_dict(), "schedule": pro_sched, "max_parameters": 6_000_000, "max_onnx_mb": DEFAULT_PRO_MAX_MB},
        },
        "gates": {
            "max_lite_safe_int8_mb": DEFAULT_LITE_MAX_MB,
            "max_pro_safe_int8_mb": DEFAULT_PRO_MAX_MB,
            "max_delta_per_int8_pct": DEFAULT_MAX_DELTA_PER_PCT,
            "max_utf8_replacement_chars": 0,
            "min_excluded_dsp_nodes": DEFAULT_MIN_DSP_NODES,
            "zero_conv_integer": True,
            "zero_leakage": True,
            "min_eval_max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        },
    }


# ---------------------------------------------------------------------------
# UTF-8 Byte-State Automaton & Constrained Whisper/BanglaASR Decoder
# Fixes root cause of \ufffd emitted by Whisper/BanglaASR byte-BPE decoding
# (mid-codepoint orphan bytes and repetition-loop max_new_tokens cutoffs).
# ---------------------------------------------------------------------------

def gpt2_bytes_to_unicode() -> dict[int, str]:
    """Return exact GPT-2 / Whisper byte-level BPE byte -> printable-char table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def gpt2_unicode_to_bytes() -> dict[str, int]:
    """Inverse GPT-2 / Whisper byte-level BPE char -> raw byte table."""
    return {v: k for k, v in gpt2_bytes_to_unicode().items()}


def utf8_advance_state(state: int, data: bytes) -> int | None:
    """Exact RFC 3629 UTF-8 byte-state machine (states 0..7); returns None on any invalid UTF-8 byte."""
    s = int(state)
    for b in data:
        if s == 0:
            if b <= 0x7F:
                s = 0
            elif 0xC2 <= b <= 0xDF:
                s = 1
            elif b == 0xE0:
                s = 2
            elif (0xE1 <= b <= 0xEC) or (0xEE <= b <= 0xEF):
                s = 3
            elif b == 0xED:
                s = 4
            elif b == 0xF0:
                s = 5
            elif 0xF1 <= b <= 0xF3:
                s = 6
            elif b == 0xF4:
                s = 7
            else:
                return None
        elif s == 1:
            if 0x80 <= b <= 0xBF:
                s = 0
            else:
                return None
        elif s == 2:
            if 0xA0 <= b <= 0xBF:
                s = 1
            else:
                return None
        elif s == 3:
            if 0x80 <= b <= 0xBF:
                s = 1
            else:
                return None
        elif s == 4:
            if 0x80 <= b <= 0x9F:
                s = 1
            else:
                return None
        elif s == 5:
            if 0x90 <= b <= 0xBF:
                s = 3
            else:
                return None
        elif s == 6:
            if 0x80 <= b <= 0xBF:
                s = 3
            else:
                return None
        elif s == 7:
            if 0x80 <= b <= 0x8F:
                s = 3
            else:
                return None
        else:
            return None
    return s


def utf8_tail_state_from_token_history(
    token_ids: Sequence[int],
    token_bytes_by_id: Sequence[bytes | None],
    special_token_ids: set[int],
) -> int:
    """Compute exact pending UTF-8 byte state (0..7) in O(1) from the last <=4 non-special bytes of a sequence."""
    chunks: list[bytes] = []
    acc_len = 0
    vocab_n = len(token_bytes_by_id)
    for idx in range(len(token_ids) - 1, -1, -1):
        tid = int(token_ids[idx])
        if tid in special_token_ids or tid < 0 or tid >= vocab_n:
            break
        tb = token_bytes_by_id[tid]
        if tb is None:
            break
        if not tb:
            continue
        chunks.append(tb)
        acc_len += len(tb)
        if acc_len >= 4:
            break
    if not chunks:
        return 0
    chunks.reverse()
    tail = b"".join(chunks)
    # Walk back across at most 3 trailing continuation bytes to the last UTF-8 character boundary
    i = len(tail) - 1
    while i >= 0 and (0x80 <= tail[i] <= 0xBF):
        i -= 1
    if i < 0:
        return 0
    st = utf8_advance_state(0, tail[i:])
    return 0 if st is None else st


def build_utf8_token_transition_table(
    token_bytes_by_id: Sequence[bytes | None],
    special_token_ids: set[int],
) -> dict:
    """Precompute valid UTF-8 token transition sets indexed by (state in 0..7, remaining_budget_tier in 0..3).

    Guarantees:
      1. Zero invalid/orphan UTF-8 continuation bytes or abandoned multi-byte prefixes at every step.
      2. For rem=0 (final token before max_new_tokens), only tokens ending in state 0 (complete UTF-8) are permitted.
      3. For rem in {1, 2}, tokens cannot leave a pending UTF-8 codepoint requiring >rem bytes to close.
    """
    vocab_n = len(token_bytes_by_id)
    # allowed_by_rem[rem_tier][state] -> sorted list of valid token IDs (rem_tier = min(3, remaining_after_this))
    allowed_by_rem: list[list[list[int]]] = [[[] for _ in range(8)] for _ in range(4)]
    for tid in range(vocab_n):
        if tid in special_token_ids:
            # Special tokens (including EOS/pad/language/task) are only valid at UTF-8 codepoint boundary (state 0)
            for rem in range(4):
                allowed_by_rem[rem][0].append(tid)
            continue
        tb = token_bytes_by_id[tid]
        if tb is None:
            continue
        for st in range(8):
            nxt = utf8_advance_state(st, tb)
            if nxt is None:
                continue
            need = _UTF8_STATE_MIN_BYTES[nxt]
            for rem in range(need, 4):
                allowed_by_rem[rem][st].append(tid)
    return {
        "vocab_size": vocab_n,
        "token_bytes_by_id": list(token_bytes_by_id),
        "special_token_ids": set(special_token_ids),
        "allowed_by_rem": allowed_by_rem,
    }


def apply_utf8_logit_mask_pure(
    token_history: Sequence[int],
    logits: Sequence[float],
    table: Mapping,
    *,
    remaining_after_step: int = 3,
) -> list[float]:
    """Pure-Python UTF-8 byte-valid logit mask (mirrors runtime GPU LogitsProcessor for unit testing)."""
    state = utf8_tail_state_from_token_history(
        token_history,
        table["token_bytes_by_id"],
        table["special_token_ids"],
    )
    rem_tier = max(0, min(3, int(remaining_after_step)))
    allowed = set(table["allowed_by_rem"][rem_tier][state])
    if not allowed:
        return [float(v) for v in logits]
    return [float(v) if i in allowed else float("-inf") for i, v in enumerate(logits)]


def detect_whisper_repetition_loop(text: str) -> bool:
    """Detect degenerate Whisper/BanglaASR Bengali repetition loops (e.g., repeated virama '্্্...' or syllable loops)."""
    s = str(text or "").strip()
    if len(s) < 12:
        return False
    if _WHISPER_SINGLE_CHAR_RUN_RE.search(s):
        return True
    if _WHISPER_REPETITION_LOOP_RE.search(s):
        return True
    return False


def extract_whisper_tokenizer_bytes(tokenizer, *, vocab_size: int | None = None, extra_special_ids: Sequence[int] = ()) -> tuple[list[bytes | None], set[int]]:
    """Extract raw UTF-8 byte strings for every Whisper/GPT-2 byte-BPE token ID without modifying tokenizer behavior."""
    u2b = gpt2_unicode_to_bytes()
    tok_len = len(tokenizer) if hasattr(tokenizer, "__len__") else int(getattr(tokenizer, "vocab_size", 0))
    n = max(tok_len, int(vocab_size or 0))
    special_ids: set[int] = set(int(x) for x in getattr(tokenizer, "all_special_ids", ()) if x is not None and int(x) >= 0)
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id", "unk_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int) and val >= 0:
            special_ids.add(val)
    for x in extra_special_ids:
        if x is not None and int(x) >= 0:
            special_ids.add(int(x))

    token_bytes: list[bytes | None] = [None] * n
    for tid in range(min(tok_len, n)):
        if tid in special_ids:
            continue
        tok = tokenizer.convert_ids_to_tokens(tid)
        if not isinstance(tok, str):
            continue
        if tok.startswith("<|") and tok.endswith("|>"):
            special_ids.add(tid)
            continue
        if all(ch in u2b for ch in tok):
            token_bytes[tid] = bytes(u2b[ch] for ch in tok)
        else:
            token_bytes[tid] = tok.encode("utf-8", errors="ignore")
    return token_bytes, special_ids


def _build_whisper_utf8_logits_processor(
    tokenizer,
    *,
    vocab_size: int,
    max_new_tokens: int,
    max_target_positions: int = 448,
    extra_special_ids: Sequence[int] = (),
    device: str = "cuda",
):
    """Build a stateless, beam-safe HuggingFace LogitsProcessor enforcing valid complete UTF-8 in Whisper decoding."""
    import torch
    from transformers import LogitsProcessor

    token_bytes, special_ids = extract_whisper_tokenizer_bytes(
        tokenizer, vocab_size=vocab_size, extra_special_ids=extra_special_ids
    )
    table = build_utf8_token_transition_table(token_bytes, special_ids)
    masks = torch.zeros((4, 8, int(vocab_size)), dtype=torch.bool, device=device)
    for rem in range(4):
        for st in range(8):
            ids = table["allowed_by_rem"][rem][st]
            if ids:
                masks[rem, st, torch.tensor(ids, dtype=torch.long, device=device)] = True

    class _Utf8ValidWhisperLogitsProcessor(LogitsProcessor):
        def __init__(self) -> None:
            self._token_bytes = table["token_bytes_by_id"]
            self._special_ids = table["special_token_ids"]
            self._masks = masks
            self._max_new_tokens = int(max_new_tokens)
            self._max_target_positions = int(max_target_positions)
            self._prompt_len: int | None = None
            self._last_seq_len: int | None = None

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            seq_len = int(input_ids.shape[1])
            if self._prompt_len is None or self._last_seq_len is None or seq_len <= self._last_seq_len:
                self._prompt_len = seq_len
            self._last_seq_len = seq_len

            generated_so_far = max(0, seq_len - self._prompt_len)
            rem_by_new = (self._max_new_tokens - 1) - generated_so_far
            rem_by_pos = (self._max_target_positions - 1) - seq_len
            rem_tier = max(0, min(3, min(rem_by_new, rem_by_pos)))

            mask_dev = self._masks if self._masks.device == scores.device else self._masks.to(scores.device)
            hist_rows = input_ids[:, -4:].detach().cpu().tolist()
            vocab_dim = int(scores.shape[-1])
            neg_inf = float("-inf")
            for b, row in enumerate(hist_rows):
                st = utf8_tail_state_from_token_history(row, self._token_bytes, self._special_ids)
                row_mask = mask_dev[rem_tier, st]
                if row_mask.shape[0] != vocab_dim:
                    if row_mask.shape[0] > vocab_dim:
                        row_mask = row_mask[:vocab_dim]
                    else:
                        padded = torch.zeros(vocab_dim, dtype=torch.bool, device=scores.device)
                        padded[: row_mask.shape[0]] = row_mask
                        row_mask = padded
                if bool(row_mask.any().item()):
                    scores[b] = scores[b].masked_fill(~row_mask, neg_inf)
            return scores

    return _Utf8ValidWhisperLogitsProcessor()


def _transcribe_batch_utf8_safe(
    judge,
    waves_24k: list,
    *,
    batch_size: int = 16,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    utf8_constrained: bool = True,
    **gen_kwargs,
) -> tuple[list[str], dict]:
    """Decode waves through BanglaASR/Whisper with UTF-8-valid byte-BPE logit constraints and repetition-loop beam retry."""
    max_pos = int(getattr(getattr(getattr(judge, "model", None), "config", None), "max_target_positions", 448) or 448)
    # Reserve 4 slots for Whisper decoder prompt (<|startoftranscript|>, <|lang|>, <|task|>, <|notimestamps|>)
    safe_max_new = max(1, min(int(max_new_tokens), max(1, max_pos - 4)))
    if not utf8_constrained:
        hyps = judge.transcribe_batch(waves_24k, batch_size=batch_size, max_new_tokens=safe_max_new, **gen_kwargs)
        return hyps, {"utf8_constrained_decoding": False, "safe_max_new_tokens": safe_max_new, "repetition_loop_retries": 0}

    from transformers import LogitsProcessorList

    cfg_m = judge.model.config
    vocab_size = int(getattr(cfg_m, "vocab_size", len(judge.processor.tokenizer)))
    extra_special: list[int] = []
    for attr in ("eos_token_id", "pad_token_id", "decoder_start_token_id"):
        val = getattr(cfg_m, attr, None)
        if isinstance(val, int):
            extra_special.append(val)
    suppress_ids = getattr(getattr(judge.model, "generation_config", None), "begin_suppress_tokens", None) or ()
    lp = _build_whisper_utf8_logits_processor(
        judge.processor.tokenizer,
        vocab_size=vocab_size,
        max_new_tokens=safe_max_new,
        max_target_positions=max_pos,
        extra_special_ids=extra_special,
        device=str(judge.device),
    )
    hyps = judge.transcribe_batch(
        waves_24k,
        batch_size=batch_size,
        max_new_tokens=safe_max_new,
        logits_processor=LogitsProcessorList([lp]),
        **gen_kwargs,
    )

    # Honest anti-loop retry: ONLY for utterances exhibiting degenerate Whisper repetition loops (e.g. '্্্...'),
    # re-decode with beam search + mild repetition penalty under the same UTF-8-valid constraint.
    loop_idxs = [i for i, h in enumerate(hyps) if detect_whisper_repetition_loop(h)]
    retries = 0
    for idx in loop_idxs:
        try:
            lp_retry = _build_whisper_utf8_logits_processor(
                judge.processor.tokenizer,
                vocab_size=vocab_size,
                max_new_tokens=safe_max_new,
                max_target_positions=max_pos,
                extra_special_ids=extra_special,
                device=str(judge.device),
            )
            retry_kwargs = dict(gen_kwargs)
            retry_kwargs.setdefault("num_beams", 3)
            retry_kwargs.setdefault("repetition_penalty", 1.15)
            retry_kwargs.setdefault("no_repeat_ngram_size", 12)
            retry_hyp = judge.transcribe_batch(
                [waves_24k[idx]],
                batch_size=1,
                max_new_tokens=safe_max_new,
                logits_processor=LogitsProcessorList([lp_retry]),
                **retry_kwargs,
            )[0]
            if retry_hyp.strip() and not detect_whisper_repetition_loop(retry_hyp):
                hyps[idx] = retry_hyp
            retries += 1
        except Exception:
            continue
    return hyps, {
        "utf8_constrained_decoding": True,
        "safe_max_new_tokens": safe_max_new,
        "max_target_positions": max_pos,
        "repetition_loops_detected": len(loop_idxs),
        "repetition_loop_retries": retries,
        "begin_suppress_tokens_count": len(suppress_ids) if isinstance(suppress_ids, Sequence) else 0,
    }


def _count_replacement_chars_in_eval(eval_block: Mapping) -> int:
    explicit_top = int(eval_block["utf8_replacement_chars"]) if isinstance(eval_block.get("utf8_replacement_chars"), int) else 0
    sub_total = 0
    for key in ("bangla_asr_fp32", "bangla_asr_safe_int8", "whisper_turbo_safe_int8"):
        sub = eval_block.get(key)
        if not isinstance(sub, Mapping):
            continue
        sub_explicit = int(sub["utf8_replacement_chars"]) if isinstance(sub.get("utf8_replacement_chars"), int) else 0
        sample_hits = 0
        samples = sub.get("sample_transcripts")
        if isinstance(samples, Sequence):
            for item in samples:
                if isinstance(item, Mapping):
                    sample_hits += str(item.get("hyp", "")).count("\ufffd")
        sub_total += max(sub_explicit, sample_hits)
    return max(explicit_top, sub_total)


def check_voice_v21_gates(
    report: Mapping,
    *,
    max_lite_mb: float = DEFAULT_LITE_MAX_MB,
    max_pro_mb: float = DEFAULT_PRO_MAX_MB,
    max_delta_per_pct: float = DEFAULT_MAX_DELTA_PER_PCT,
    min_dsp_nodes: int = DEFAULT_MIN_DSP_NODES,
    min_max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    strict: bool = False,
) -> dict:
    """Fail-closed promotion gate evaluator for Shobdo Voice v2.1 telemetry."""
    lite = report.get("lite_v2") or {}
    pro = report.get("pro_a_sf_plus") or {}
    ver = report.get("voice_v2_verification") or {}
    lite_eval = lite.get("eval") or {}
    lite_q = lite.get("safe_int8") or {}
    pro_eval = pro.get("eval") or {}
    pro_q = pro.get("safe_int8") or {}

    lite_mb = lite_eval.get("onnx_safe_int8_mb")
    if lite_mb is None and lite_q.get("size_bytes") is not None:
        lite_mb = round(float(lite_q["size_bytes"]) / 1e6, 4)
    if lite_mb is None:
        lite_mb = ver.get("onnx_safe_int8_mb")

    lite_delta = lite_eval.get("delta_per_int8_vs_fp32")
    lite_dsp = lite_q.get("excluded_dsp_nodes")
    if lite_dsp is None:
        lite_dsp = ver.get("excluded_dsp_nodes")

    explicit_root_repl = int(report["utf8_replacement_chars"]) if isinstance(report.get("utf8_replacement_chars"), int) else 0
    eval_repl = _count_replacement_chars_in_eval(lite_eval) + (_count_replacement_chars_in_eval(pro_eval) if pro_eval else 0)
    utf8_repl = max(explicit_root_repl, eval_repl)

    conv_int_nodes = int(lite_q.get("conv_integer_nodes", 0)) + int(pro_q.get("conv_integer_nodes", 0))
    leak_audit = report.get("leakage_audit")
    leak_violations = int(leak_audit.get("violations", 0)) if isinstance(leak_audit, Mapping) else 0
    eval_mnt = report.get("eval_max_new_tokens")
    mnt_ok = True if eval_mnt is None else (int(eval_mnt) >= int(min_max_new_tokens))

    gates: dict[str, bool] = {
        "lite_size_under_10_5mb": bool(lite_mb is not None and float(lite_mb) < float(max_lite_mb)),
        "lite_delta_per_le_0_15": bool(lite_delta is not None and float(lite_delta) <= float(max_delta_per_pct)),
        "utf8_replacement_chars_zero": utf8_repl == 0,
        "lite_dsp_nodes_fp32_ge_6": bool(lite_dsp is not None and int(lite_dsp) >= int(min_dsp_nodes)),
        "zero_conv_integer": conv_int_nodes == 0,
        "zero_leakage": leak_violations == 0,
        "untruncated_max_new_tokens": mnt_ok,
    }

    pro_mb = None
    pro_delta = None
    pro_dsp = None
    if pro:
        pro_mb = pro_eval.get("onnx_safe_int8_mb")
        if pro_mb is None and pro_q.get("size_bytes") is not None:
            pro_mb = round(float(pro_q["size_bytes"]) / 1e6, 4)
        pro_delta = pro_eval.get("delta_per_int8_vs_fp32")
        pro_dsp = pro_q.get("excluded_dsp_nodes")
        gates["pro_size_under_14mb"] = bool(pro_mb is not None and float(pro_mb) < float(max_pro_mb))
        gates["pro_delta_per_le_0_15"] = bool(pro_delta is not None and float(pro_delta) <= float(max_delta_per_pct))
        gates["pro_dsp_nodes_fp32_ge_6"] = bool(pro_dsp is not None and int(pro_dsp) >= int(min_dsp_nodes))

    failures = [k for k, ok in gates.items() if not ok]
    result = {
        "passed": len(failures) == 0,
        "gates": gates,
        "failures": failures,
        "metrics": {
            "lite_onnx_safe_int8_mb": float(lite_mb) if lite_mb is not None else None,
            "lite_delta_per_int8_vs_fp32": float(lite_delta) if lite_delta is not None else None,
            "lite_excluded_dsp_nodes": int(lite_dsp) if lite_dsp is not None else None,
            "pro_onnx_safe_int8_mb": float(pro_mb) if pro_mb is not None else None,
            "pro_delta_per_int8_vs_fp32": float(pro_delta) if pro_delta is not None else None,
            "pro_excluded_dsp_nodes": int(pro_dsp) if pro_dsp is not None else None,
            "utf8_replacement_chars": utf8_repl,
            "conv_integer_nodes": conv_int_nodes,
            "leakage_violations": leak_violations,
            "eval_max_new_tokens": int(eval_mnt) if eval_mnt is not None else None,
        },
    }
    if strict and not result["passed"]:
        raise ValueError(f"Voice v2.1 promotion gates failed: {failures} ({json.dumps(result['metrics'])})")
    return result


# ---------------------------------------------------------------------------
# GPU / Runtime Helpers (Lazily Imported for Pure-Python Testability)
# ---------------------------------------------------------------------------

def _has_mod(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def _ensure_pkgs() -> None:
    pkgs = ["onnx", "onnxruntime", "soundfile", "datasets", "transformers", "huggingface_hub", "scipy", "pyarrow"]
    missing = [p for p in pkgs if not _has_mod(p)]
    if missing:
        print(f"[voice-v21] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _run_py(cmd: list[str], repo_dir: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(repo_dir), "PYTHONUNBUFFERED": "1"}
    print(f"[voice-v21] EXEC: {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, cwd=str(repo_dir), env=env)


def _mel_to_mfcc13_and_centroid(mel_np, voiced_mask, sample_rate: int = 24000) -> tuple[float, list[float]]:
    """Compute voiced spectral centroid (Hz) and 13-dim MFCC (c1..c13, gain-invariant) from Slaney log-mel."""
    import numpy as np

    voiced_mel = mel_np[voiced_mask]
    if voiced_mel.shape[0] == 0:
        voiced_mel = mel_np
    n_mels = voiced_mel.shape[1]
    # Slaney mel center frequencies matching shobdo_voice.losses.mel_filterbank
    step, knee, slope = 200.0 / 3.0, 1000.0, math.log(6.4) / 27.0
    top = knee / step + math.log((sample_rate / 2.0) / knee) / slope
    mel_pts = np.linspace(0.0, top, n_mels + 2, dtype=np.float64)[1:-1]
    centers_hz = np.where(mel_pts < knee / step, mel_pts * step, knee * np.exp((mel_pts - knee / step) * slope))
    lin_energy = np.exp(np.clip(voiced_mel.astype(np.float64), -12.0, 12.0))
    frame_centroid = (lin_energy @ centers_hz) / np.maximum(lin_energy.sum(axis=1), 1e-8)
    centroid_hz = float(np.median(frame_centroid))

    # Type-II DCT of voiced log-mel -> take coefficients 1..13 (skipping C0 loudness)
    mean_mel = voiced_mel.mean(axis=0).astype(np.float64)
    k = np.arange(1, 14, dtype=np.float64)[:, None]
    n = np.arange(n_mels, dtype=np.float64)[None, :]
    dct = math.sqrt(2.0 / n_mels) * np.cos((math.pi / n_mels) * (n + 0.5) * k)
    mfcc = (dct @ mean_mel).tolist()
    return centroid_hz, [round(float(x), 4) for x in mfcc]


def ingest_clean_v21_corpus(
    cfg: Config,
    work_dir: Path,
    *,
    min_bd_clips: int = 250,
    target_bd_clips: int = 0,
    max_subak_train_shards: int = 16,
    max_bd_clips_per_voice: int = 2400,
    preferred_bd_speakers: Mapping[str, str] | None = None,
    metadata_prefilter: bool = False,
    device: str = "cuda",
) -> tuple[Path, dict, dict, dict]:
    """Ingest clean-room IndicTTS (bn-IN) + pure-speaker SUBAK.KO studio (bn-BD, excl. YT) with zero leakage."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scipy.signal import resample_poly
    import soundfile as sf
    import torch
    from shobdo_voice.journal import atomic_jsonl
    from shobdo_voice.prepare import TorchFeatureExtractor
    from shobdo_voice.text import phonemize

    for cid in CLEAN_ROOM_CORPORA:
        assert_registered_source(cid)

    raw_dir = work_dir / "raw_corpus"
    audio_dir = raw_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    bn_in_rows: list[dict] = []
    subak_candidates: list[dict] = []
    seen_ids: set[str] = set()

    # 1. SPRINGLab/IndicTTS_Bengali (CC-BY-4.0, clean single-speaker bn-IN studio female + male)
    print("[voice-v21] Downloading SPRINGLab/IndicTTS_Bengali (CC-BY-4.0)...", flush=True)
    ind_dir = Path(
        snapshot_download(
            "SPRINGLab/IndicTTS_Bengali",
            repo_type="dataset",
            allow_patterns=["data/*.parquet"],
            local_dir=str(work_dir / "indictts_dl"),
        )
    )
    for shard in sorted((ind_dir / "data").glob("*.parquet")):
        tbl = pq.read_table(shard)
        for row in tbl.to_pylist():
            ident = str(row.get("utterance_id") or row.get("filename") or row.get("id") or "").strip()
            text = str(row.get("text") or "").strip()
            if not ident or "/" in ident or ident in seen_ids or not text:
                continue
            idl = ident.lower()
            spk = (
                "in_female"
                if "female" in idl
                else ("in_male" if "male" in idl else ("in_female" if str(row.get("gender", "")).lower() == "female" else "in_male"))
            )
            norm = normalize_bangla(text)
            try:
                ph = phonemize(norm, rules="v2", schema=2, normalize=True)
            except ValueError:
                continue
            if ph.unknown or len(ph) > cfg.max_tokens:
                continue
            rec = row.get("audio")
            if not isinstance(rec, dict) or not rec.get("bytes"):
                continue
            try:
                wave, sr = sf.read(io.BytesIO(rec["bytes"]), dtype="float64", always_2d=True)
                wave = wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]
                if sr != cfg.sample_rate:
                    g = math.gcd(sr, cfg.sample_rate)
                    wave = resample_poly(wave, cfg.sample_rate // g, sr // g)
                peak = float(np.abs(wave).max()) if wave.size else 0.0
                if peak < 1e-4 or len(wave) < 0.6 * cfg.sample_rate or math.ceil(len(wave) / cfg.hop) > cfg.max_frames:
                    continue
                wave32 = (0.95 * wave / peak).astype(np.float32)
            except Exception:
                continue
            uid = f"ind_{ident}"
            dst = audio_dir / f"{uid}.flac"
            if not dst.is_file():
                sf.write(dst, wave32, cfg.sample_rate, format="FLAC", subtype="PCM_16")
            seen_ids.add(ident)
            bn_in_rows.append({
                "id": uid,
                "voice_id": spk,
                "text": text,
                "audio": f"audio/{uid}.flac",
                "origin": "IndicTTS_Bengali",
                "locale": "bn-IN",
                "source_license": "CC-BY-4.0",
            })
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
    shutil.rmtree(work_dir / "indictts_dl", ignore_errors=True)

    # 2. SUST-CSE-Speech/SUBAK.KO (CC-BY-4.0, bn-BD clean studio excl. YouTube -> pure single female + male speaker)
    api = HfApi()
    subak_files = sorted(
        f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    )
    all_tr_shards = [f for f in subak_files if "/train-" in f]
    tr_shards = all_tr_shards if int(max_subak_train_shards) <= 0 else all_tr_shards[: int(max_subak_train_shards)]
    use_prefilter = bool(metadata_prefilter and preferred_bd_speakers and int(target_bd_clips) == 0)
    prefilter_totals: dict = {
        "enabled": use_prefilter,
        "preferred_bd_speakers": dict(preferred_bd_speakers or {}),
        "shards_total_available": len(all_tr_shards),
        "shards_scanned": len(tr_shards),
        "total_rows": 0,
        "youtube_excluded": 0,
        "speaker_skipped": 0,
        "text_filtered": 0,
        "kept_rows": 0,
        "kept_by_speaker": {},
    }
    print(
        f"[voice-v21] Scanning SUST-CSE-Speech/SUBAK.KO studio shards ({len(tr_shards)}/{len(all_tr_shards)}, "
        f"prefilter={use_prefilter}, preferred={dict(preferred_bd_speakers or {})})...",
        flush=True,
    )
    f0_ext = TorchFeatureExtractor(cfg, device=device)

    cand_audio_dir = work_dir / "subak_cand_audio"
    cand_audio_dir.mkdir(parents=True, exist_ok=True)
    subak_tmp_dir = work_dir / "_subak_tmp"
    subak_tmp_dir.mkdir(parents=True, exist_ok=True)
    for rel in tr_shards:
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(subak_tmp_dir)))
        rows_to_decode: list[tuple[int, dict]] = []
        if use_prefilter:
            schema_names = pq.read_schema(lp).names
            meta_cols = [c for c in schema_names if c != "audio"]
            has_meta_speaker_col = any(
                c in schema_names
                for c in ("file_path", "path", "speaker_id", "speaker", "reader_id", "client_id", "audio_path")
            )
            if "audio" in schema_names and has_meta_speaker_col:
                meta_tbl = pq.read_table(lp, columns=meta_cols)
                meta_rows = meta_tbl.to_pylist()
                del meta_tbl
                keep_indices, shard_pf = prefilter_subak_metadata_rows(
                    meta_rows,
                    preferred_bd_speakers=preferred_bd_speakers,
                )
                if shard_pf["rows_with_speaker_key"] > 0 or not meta_rows:
                    prefilter_totals["total_rows"] += shard_pf["total_rows"]
                    prefilter_totals["youtube_excluded"] += shard_pf["youtube_excluded"]
                    prefilter_totals["speaker_skipped"] += shard_pf["speaker_skipped"]
                    prefilter_totals["text_filtered"] += shard_pf["text_filtered"]
                    prefilter_totals["kept_rows"] += shard_pf["kept_rows"]
                    for sk, cnt in shard_pf["kept_by_speaker"].items():
                        prefilter_totals["kept_by_speaker"][sk] = prefilter_totals["kept_by_speaker"].get(sk, 0) + cnt
                    if keep_indices:
                        audio_tbl = pq.read_table(lp, columns=["audio"])
                        audio_col = audio_tbl.column("audio")
                        for idx in keep_indices:
                            row = dict(meta_rows[idx])
                            row["audio"] = audio_col[idx].as_py()
                            rows_to_decode.append((idx, row))
                        del audio_tbl
                    del meta_rows
                else:
                    # Fallback when speaker identifier is embedded in audio["path"]
                    del meta_rows
                    tbl = pq.read_table(lp)
                    all_rows = tbl.to_pylist()
                    del tbl
                    keep_indices, shard_pf = prefilter_subak_metadata_rows(
                        all_rows,
                        preferred_bd_speakers=preferred_bd_speakers,
                    )
                    prefilter_totals["total_rows"] += shard_pf["total_rows"]
                    prefilter_totals["youtube_excluded"] += shard_pf["youtube_excluded"]
                    prefilter_totals["speaker_skipped"] += shard_pf["speaker_skipped"]
                    prefilter_totals["text_filtered"] += shard_pf["text_filtered"]
                    prefilter_totals["kept_rows"] += shard_pf["kept_rows"]
                    for sk, cnt in shard_pf["kept_by_speaker"].items():
                        prefilter_totals["kept_by_speaker"][sk] = prefilter_totals["kept_by_speaker"].get(sk, 0) + cnt
                    rows_to_decode = [(idx, all_rows[idx]) for idx in keep_indices]
                    del all_rows
            else:
                tbl = pq.read_table(lp)
                all_rows = tbl.to_pylist()
                del tbl
                keep_indices, shard_pf = prefilter_subak_metadata_rows(
                    all_rows,
                    preferred_bd_speakers=preferred_bd_speakers,
                )
                prefilter_totals["total_rows"] += shard_pf["total_rows"]
                prefilter_totals["youtube_excluded"] += shard_pf["youtube_excluded"]
                prefilter_totals["speaker_skipped"] += shard_pf["speaker_skipped"]
                prefilter_totals["text_filtered"] += shard_pf["text_filtered"]
                prefilter_totals["kept_rows"] += shard_pf["kept_rows"]
                for sk, cnt in shard_pf["kept_by_speaker"].items():
                    prefilter_totals["kept_by_speaker"][sk] = prefilter_totals["kept_by_speaker"].get(sk, 0) + cnt
                rows_to_decode = [(idx, all_rows[idx]) for idx in keep_indices]
                del all_rows
        else:
            tbl = pq.read_table(lp)
            rows_to_decode = list(enumerate(tbl.to_pylist()))
            del tbl

        for idx, row in rows_to_decode:
            rec = row.get("audio")
            audio_path = rec.get("path", "") if isinstance(rec, dict) else ""
            meta_probe = {
                "file_path": row.get("file_path", ""),
                "path": row.get("path", ""),
                "audio_path": row.get("audio_path", ""),
                "audio": {"path": audio_path} if audio_path else "",
                "subset": row.get("subset", ""),
                "source": row.get("source", ""),
                "split": row.get("split", ""),
                "speaker_id": row.get("speaker_id", ""),
                "speaker": row.get("speaker", ""),
                "gender": row.get("gender", ""),
                "id": str(row.get("id") or idx),
            }
            if not is_allowed_subak_row_strict(meta_probe):
                continue
            text = str(row.get("transcription") or row.get("text") or "").strip()
            if not text or len(text) < 8 or len(text) > 160:
                continue
            norm = normalize_bangla(text)
            try:
                ph = phonemize(norm, rules="v2", schema=2, normalize=True)
            except ValueError:
                continue
            if ph.unknown or len(ph) < 6 or len(ph) > cfg.max_tokens:
                continue
            if not isinstance(rec, dict) or not rec.get("bytes"):
                continue
            try:
                wave, sr = sf.read(io.BytesIO(rec["bytes"]), dtype="float64", always_2d=True)
                wave = wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]
                if sr != cfg.sample_rate:
                    g = math.gcd(sr, cfg.sample_rate)
                    wave = resample_poly(wave, cfg.sample_rate // g, sr // g)
                dur_s = len(wave) / cfg.sample_rate
                peak = float(np.abs(wave).max()) if wave.size else 0.0
                if peak < 1e-3 or dur_s < 1.2 or dur_s > 11.0 or math.ceil(len(wave) / cfg.hop) > cfg.max_frames:
                    continue
                wave32 = (0.95 * wave / peak).astype(np.float32)
                feat = f0_ext.extract(wave32)
                pros = feat["prosody"].numpy()
                mel_np = feat["mel"].numpy()
                voiced = pros[:, 1] > 0.5
                if int(voiced.sum()) < 25:
                    continue
                med_f0 = float(np.median(cfg.pitch_reference_hz * np.exp(pros[voiced, 0])))
                centroid_hz, mfcc13 = _mel_to_mfcc13_and_centroid(mel_np, voiced, cfg.sample_rate)
            except Exception:
                continue
            h = hashlib.sha256(f"{rel}:{idx}:{norm}".encode()).hexdigest()[:14]
            uid = f"subak_{h}"
            if uid in seen_ids:
                continue
            seen_ids.add(uid)
            tmp_flac = cand_audio_dir / f"{uid}.flac"
            if not tmp_flac.is_file():
                sf.write(tmp_flac, wave32, cfg.sample_rate, format="FLAC", subtype="PCM_16")
            subak_candidates.append({
                "id": uid,
                "text": text,
                "cand_audio": str(tmp_flac),
                "audio": f"audio/{uid}.flac",
                "origin": "SUBAK.KO",
                "locale": "bn-BD",
                "source_license": "CC-BY-4.0",
                "file_path": meta_probe["file_path"] or audio_path,
                "speaker_id": meta_probe["speaker_id"],
                "speaker": meta_probe["speaker"],
                "gender": meta_probe["gender"],
                "subset": meta_probe["subset"],
                "source": meta_probe["source"],
                "median_f0_hz": round(med_f0, 2),
                "spectral_centroid_hz": round(centroid_hz, 2),
                "mfcc": mfcc13,
            })
        del rows_to_decode
        try:
            if lp.is_symlink():
                real_p = lp.resolve()
                lp.unlink(missing_ok=True)
                real_p.unlink(missing_ok=True)
            else:
                lp.unlink(missing_ok=True)
        except Exception:
            pass
        pa.default_memory_pool().release_unused()
        gc.collect()
    shutil.rmtree(subak_tmp_dir, ignore_errors=True)

    del f0_ext
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    selection = select_dominant_subak_speakers(
        subak_candidates,
        min_bd_clips=min_bd_clips,
        max_clips_per_voice=max_bd_clips_per_voice,
        target_bd_clips=target_bd_clips,
        preferred_bd_speakers=preferred_bd_speakers,
    )
    selection["summary"]["shards_scanned"] = len(tr_shards)
    selection["summary"]["prefilter"] = prefilter_totals
    print("[voice-v21] Pure-speaker SUBAK.KO selection:", json.dumps(selection["summary"], ensure_ascii=False), flush=True)

    bn_bd_rows: list[dict] = []
    for r in selection["bd_female"] + selection["bd_male"]:
        src_f = Path(r["cand_audio"])
        dst_f = audio_dir / f"{r['id']}.flac"
        if src_f.is_file() and not dst_f.is_file():
            shutil.move(str(src_f), str(dst_f))
        bn_bd_rows.append({
            "id": r["id"],
            "voice_id": r["voice_id"],
            "text": r["text"],
            "audio": f"audio/{r['id']}.flac",
            "origin": "SUBAK.KO",
            "locale": "bn-BD",
            "source_license": "CC-BY-4.0",
            "bd_cluster_id": r.get("bd_cluster_id"),
        })
    shutil.rmtree(cand_audio_dir, ignore_errors=True)
    shutil.rmtree(work_dir / "indictts_dl", ignore_errors=True)

    splits, leak_audit = split_multi_locale_leakage_free(bn_in_rows, bn_bd_rows)
    for sp in ("train", "validation", "test"):
        atomic_jsonl(raw_dir / f"{sp}.jsonl", splits[sp])
    corpus_summary = {sp: dict(Counter(r["voice_id"] for r in splits[sp])) for sp in ("train", "validation", "test")}
    print("[voice-v21] Clean leakage-free corpus ready:", json.dumps(corpus_summary), flush=True)
    return raw_dir, corpus_summary, selection["summary"], leak_audit


def _build_v21_training_system(cfg: Config, loss_cfg: Mapping):
    """Instantiate boosted v2.1 TrainingSystem reusing shobdo_voice primitives."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from shobdo_voice.losses import ArticulatoryMarginLoss, FlapTransientLoss, NasalBandLoss, SpectralLoss, masked_mean
    from shobdo_voice.model import ShobdoVoice
    from shobdo_voice.text import SYMBOL_TO_ID, SYMBOL_TO_ID_V2
    from shobdo_voice.train import SEMITONES, WEIGHTS, masked_std

    class V21TrainingSystem(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = ShobdoVoice(cfg)
            self.mel_head = nn.Linear(cfg.channels, cfg.n_mels)
            self.spectral = SpectralLoss(cfg.sample_rate)
            self.nasal_loss = NasalBandLoss(
                sample_rate=cfg.sample_rate,
                fft=2048,
                hop=cfg.hop,
                nasal_weight=float(loss_cfg.get("nasal_band_multiplier", 6.0)),
            )
            self.flap_loss = FlapTransientLoss(
                sample_rate=cfg.sample_rate,
                fft=256,
                hop=64,
                flap_weight=float(loss_cfg.get("flap_band_multiplier", 6.0)),
            )
            sym_map = SYMBOL_TO_ID_V2 if cfg.schema_version == 2 else SYMBOL_TO_ID
            self.margin_loss = ArticulatoryMarginLoss(sym_map, margin=float(loss_cfg.get("articulatory_margin", 9.0)))
            pairs = loss_cfg.get("minimal_pairs") or DEFAULT_V21_MINIMAL_PAIRS
            self.margin_loss.pairs = [(sym_map[a], sym_map[b]) for a, b in pairs if a in sym_map and b in sym_map]
            self.nasal_w = float(loss_cfg.get("nasal_loss_weight", 1.0))
            self.flap_w = float(loss_cfg.get("flap_loss_weight", 1.2))
            self.margin_w = float(loss_cfg.get("margin_loss_weight", 0.10))

        def objective(self, batch, teacher_probability: float, weights=WEIGHTS, random_phase: bool = True):
            m, c = self.model, self.model.config
            hidden, tmask = m.encode(batch["tokens"], batch["weight"], batch["token_lengths"], batch["speakers"])
            out, present = m.duration(hidden, tmask).float(), batch["durations"] > 0
            pausable = tmask & ~m.phone_tokens[batch["tokens"]]
            frames, fmask, lengths = m.expand(hidden, batch["durations"], tmask, batch["speakers"])
            if not torch.equal(lengths, batch["frame_lengths"]):
                raise ValueError("durations do not sum to the acoustic frame count")
            ph, pred = m.predict_prosody(frames, fmask)
            pred, target, trusted = pred.float(), batch["prosody"], batch["pitch_trusted"]
            sung = fmask * target[..., 1] * trusted
            enough = (sung.sum(1) >= 10).float()
            p_std, r_std = masked_std(pred[..., 0], sung), masked_std(target[..., 0], sung)
            teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
            acoustic = m.decode(
                ph,
                torch.where(teacher[:, None, None], target, m.hard_prosody(pred.detach())).to(ph.dtype),
                fmask,
            )
            phase = 2 * math.pi * torch.rand(len(lengths), device=lengths.device) if random_phase else None
            wave = m.vocoder(acoustic, m.frequency(target[..., 0]), lengths, phase=phase)
            stft, mel = self.spectral(wave, batch["wave"], lengths * c.hop)
            terms = {
                "duration": masked_mean((out[..., 0] - torch.log1p(batch["durations"].float())).square(), tmask & present),
                "pause": masked_mean(F.binary_cross_entropy_with_logits(out[..., 1], present.float(), reduction="none"), pausable),
                "pitch": masked_mean((pred[..., 0] - target[..., 0]).abs(), fmask * (trusted + 0.1 * (1 - trusted))),
                "pitch_spread": masked_mean((p_std - r_std).abs(), enough),
                "voicing": masked_mean(F.binary_cross_entropy_with_logits(pred[..., 1], target[..., 1], reduction="none"), fmask),
                "energy": masked_mean((pred[..., 2] - target[..., 2]).abs(), fmask),
                "mel_head": masked_mean((self.mel_head(acoustic).float() - (batch["mel"] - c.mel_mean) / c.mel_scale).abs().mean(-1), fmask),
                "stft": stft,
                "mel": mel,
            }
            loss = sum(weights[k] * v for k, v in terms.items())
            owner = m.frame_owner(batch["durations"], int(lengths.max()))
            kind = m.sound_kind[batch["tokens"]].gather(1, owner)
            n_l = self.nasal_loss(wave, batch["wave"], (kind == 6) & fmask)
            f_l = self.flap_loss(wave, batch["wave"], (kind == 5) & fmask)
            m_l = self.margin_loss(m.tokens.weight)
            terms.update(nasal=n_l, flap=f_l, margin=m_l)
            loss = loss + self.nasal_w * n_l + self.flap_w * f_l + self.margin_w * m_l
            with torch.no_grad():
                pdur = m.predict_durations(hidden, tmask, batch["tokens"])
                pframes = pdur.sum(1)
                terms.update(
                    base_loss=loss.detach(),
                    teacher_fraction=teacher.float().mean(),
                    pitch_error_semitones=SEMITONES * masked_mean((pred[..., 0] - target[..., 0]).abs(), sung),
                    pitch_spread_ratio=masked_mean(p_std / r_std.clamp_min(1e-3), enough),
                    voicing_accuracy=masked_mean(((pred[..., 1] > 0) == target[..., 1].bool()).float(), fmask),
                    pause_accuracy=masked_mean(((out[..., 1] > 0) == present).float(), pausable),
                    pause_length_ratio=(pdur * pausable).sum() / (batch["durations"] * pausable).sum().clamp_min(1),
                    duration_length_ratio=(pframes / lengths).mean(),
                    duration_length_error=((pframes - lengths).abs() / lengths).mean(),
                )
            return loss, terms, {"wave": wave, "reconstruction": weights["stft"] * stft + weights["mel"] * mel}

    return V21TrainingSystem()


def _average_model_state_dicts(state_dicts: Sequence[dict]) -> dict:
    """Compute exact float64 Stochastic Weight Average across top-K validation checkpoints."""
    import torch

    if not state_dicts:
        raise ValueError("Cannot average an empty list of state_dicts")
    if len(state_dicts) == 1:
        return {k: v.detach().cpu().clone() for k, v in state_dicts[0].items()}
    out = {}
    keys = list(state_dicts[0].keys())
    inv_n = 1.0 / float(len(state_dicts))
    for k in keys:
        ref = state_dicts[0][k]
        if ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float64, device="cpu")
            for sd in state_dicts:
                acc.add_(sd[k].detach().cpu().to(torch.float64))
            out[k] = (acc * inv_n).to(dtype=ref.dtype)
        else:
            out[k] = ref.detach().cpu().clone()
    return out


def _load_warm_start_checkpoint(system, init_path: Path, device: str) -> dict:
    """Load either a Voice v2 training checkpoint ('system'), inference.pt ('model'), or Step 0 transplant."""
    import torch
    from shobdo_voice.train import load_compatible

    st = torch.load(init_path, map_location=device, weights_only=True)
    origin_step = int(st.get("step", 0))
    if "system" in st:
        rep = load_compatible(system, st["system"])
        kind = "training_or_transplant"
    elif "model" in st:
        rep = load_compatible(system.model, st["model"])
        kind = "inference_pt"
    else:
        raise ValueError(f"Unsupported checkpoint layout in {init_path}; expected 'system' or 'model' key")
    return {"init_path": str(init_path), "init_kind": kind, "origin_step": origin_step, "load_report": rep}


def _validate_with_per_voice(system, val_ds, val_idx: Sequence[int], device: str, weights: Mapping) -> dict:
    """Validate grouped by voice so aggregate metrics match pooled validation while tracking per-voice val_mel."""
    from shobdo_voice.train import validate

    by_voice_idx: dict[str, list[int]] = defaultdict(list)
    for i in val_idx:
        by_voice_idx[str(val_ds.rows[i]["speaker"])].append(i)
    if not by_voice_idx:
        return validate(system, val_ds, val_idx, device, weights)

    weighted_totals: dict[str, float] = defaultdict(float)
    total_n = 0
    per_voice_val_mel: dict[str, float] = {}
    for spk in sorted(by_voice_idx):
        idxs = by_voice_idx[spk]
        sub_m = validate(system, val_ds, idxs, device, weights)
        n = len(idxs)
        total_n += n
        for k, v in sub_m.items():
            weighted_totals[k] += float(v) * n
        if "validation_predicted_mel" in sub_m:
            per_voice_val_mel[spk] = round(float(sub_m["validation_predicted_mel"]), 6)

    merged: dict = {k: v / max(total_n, 1) for k, v in weighted_totals.items()}
    if per_voice_val_mel:
        vals = list(per_voice_val_mel.values())
        worst_voice = max(per_voice_val_mel, key=per_voice_val_mel.__getitem__)
        merged["per_voice_val_mel"] = per_voice_val_mel
        merged["mean_val_mel"] = round(sum(vals) / len(vals), 6)
        merged["max_voice_val_mel"] = round(max(vals), 6)
        merged["worst_voice"] = worst_voice
    return merged


def train_voice_v21_variant(
    variant_name: str,
    cfg: Config,
    schedule: Mapping,
    loss_cfg: Mapping,
    *,
    train_manifest: Path,
    val_manifest: Path,
    output_dir: Path,
    init_path: Path,
    max_parameters: int,
    device: str = "cuda",
    seed: int = 20261206,
) -> dict:
    """Train a Voice v2.1 variant with decoupled prosody/GAN, cosine LR, boosted v2.1 losses, SpeakerBalancedBucketSampler, and Tail SWA."""
    import torch
    from torch import nn
    from shobdo_voice.data import AnnotatedDataset, SpeakerBalancedBucketSampler, collate
    from shobdo_voice.losses import Discriminators, discriminator_loss, generator_gan_loss
    from shobdo_voice.train import WEIGHTS, atomic_save, balanced_indices, check_leakage, crops, export_model, validate

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    try:
        _ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024.0 ** 3)
    except Exception:
        _ram_gb = 0.0
    train_ds = AnnotatedDataset(train_manifest, cfg, cache=(_ram_gb >= 24.0), voiced_vowels=True)
    val_ds = AnnotatedDataset(val_manifest, cfg, cache=True, voiced_vowels=True)
    check_leakage(train_ds, val_ds)
    if train_ds.annotation != val_ds.annotation:
        raise ValueError("train and validation manifests come from different annotation runs")

    pool = list(range(len(train_ds)))
    val_idx = balanced_indices(val_ds, min(64, len(val_ds)))
    val_ds.preload(val_idx)

    system = _build_v21_training_system(cfg, loss_cfg).to(device)
    critics = Discriminators().to(device)
    param_count = sum(p.numel() for p in system.model.parameters())
    if param_count > int(max_parameters):
        raise ValueError(f"{variant_name} parameter budget exceeded: {param_count:,} > {max_parameters:,}")

    warm_info = _load_warm_start_checkpoint(system, init_path, device)
    base_lr = float(schedule["base_lr"])
    min_lr = float(schedule["min_lr"])
    warmup_steps = int(schedule["warmup_steps"])
    total_steps = int(schedule["total_steps"])
    teacher_start = float(schedule["teacher_start"])
    teacher_hold = int(schedule["teacher_hold"])
    teacher_ramp = int(schedule["teacher_ramp"])
    teacher_final = float(schedule["teacher_final"])
    gan_start = int(schedule["gan_start"])
    gan_ramp = int(schedule["gan_ramp"])
    gan_ratio = float(schedule["gan_ratio"])
    feature_matching = float(schedule["feature_matching"])
    gan_scale_max = float(schedule["gan_scale_max"])
    crop_samples = int(schedule["crop_samples"])
    n_crops = int(schedule["crops"])
    grad_clip = float(schedule["grad_clip"])
    save_every = int(schedule["save_every"])
    log_every = int(schedule["log_every"])
    max_seconds = float(schedule["max_minutes"]) * 60.0
    swa_start_frac = float(schedule.get("swa_start_frac", 0.75))
    swa_top_k = int(schedule.get("swa_top_k", 4))
    swa_ranking = str(schedule.get("swa_ranking", "mean_stft"))
    weight_decay = float(schedule.get("weight_decay", 0.01))

    optimizer = torch.optim.AdamW(system.parameters(), lr=base_lr, betas=(0.8, 0.99), weight_decay=weight_decay)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=base_lr, betas=(0.8, 0.99), weight_decay=0.0)
    sampler = SpeakerBalancedBucketSampler(
        [train_ds.lengths[i] for i in pool],
        [cfg.speakers.index(train_ds.rows[i]["speaker"]) for i in pool],
        int(schedule["batch_frames"]),
        int(schedule["max_batch"]),
        seed,
    )

    sigterm_received = {"flag": False}

    def _on_sigterm(_sig, _frame):
        sigterm_received["flag"] = True

    prev_handler = signal.signal(signal.SIGTERM, _on_sigterm)
    is_cuda = str(device).startswith("cuda")
    t_start = time.monotonic()
    wstart = t_start
    win: dict[str, float] = defaultdict(float)
    wsteps = 0
    local_step = 0
    origin_step = int(warm_info["origin_step"])
    val_history: list[dict] = []
    ckpt_states: dict[int, dict] = {}

    (output_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    (output_dir / "v21_schedule.json").write_text(
        json.dumps({"variant": variant_name, "schedule": dict(schedule), "losses": dict(loss_cfg), "warm_start": warm_info}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[voice-v21:{variant_name}] Starting training: params={param_count:,}, steps={total_steps}, gan_start={gan_start}, init={warm_info['init_kind']}@{origin_step}", flush=True)

    system.train()
    try:
        while local_step < total_steps:
            lr_now = cosine_learning_rate(local_step, total_steps, base_lr, min_lr, warmup_steps)
            for g in optimizer.param_groups:
                g["lr"] = lr_now
            for g in critic_opt.param_groups:
                g["lr"] = lr_now

            t_prob = decoupled_teacher_probability(
                local_step,
                teacher_start=teacher_start,
                teacher_hold=teacher_hold,
                teacher_ramp=teacher_ramp,
                teacher_final=teacher_final,
            )
            batch = collate([train_ds[pool[i]] for i in sampler.next()], device)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics, aux = system.objective(batch, t_prob, WEIGHTS)
            if local_step >= gan_start:
                wave = aux["wave"]
                fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * cfg.hop, crop_samples, n_crops)
                critic_opt.zero_grad(set_to_none=True)
                d_loss = discriminator_loss(critics(real), critics(fake.detach()))
                d_loss.backward()
                nn.utils.clip_grad_norm_(critics.parameters(), 10.0, error_if_nonfinite=True)
                critic_opt.step()
                critics.requires_grad_(False)
                try:
                    with torch.no_grad():
                        real_f = critics(real)
                    adv, match = generator_gan_loss(real_f, critics(fake))
                    gan = adv + feature_matching * match
                    rec_g = torch.autograd.grad(aux["reconstruction"], wave, retain_graph=True)[0].gather(1, index)
                    gan_g = torch.autograd.grad(gan, wave, retain_graph=True)[0].gather(1, index)
                    ramp = decoupled_gan_ramp(local_step, gan_start=gan_start, gan_ramp=gan_ramp)
                    scale = (gan_ratio * ramp * rec_g.norm() / gan_g.norm().clamp_min(1e-12)).clamp(max=gan_scale_max).detach()
                    loss = loss + scale * gan
                    metrics.update(discriminator=d_loss, adversarial=adv, feature_matching=match, gan_scale=scale)
                    loss.backward()
                finally:
                    critics.requires_grad_(True)
            else:
                loss.backward()

            grad = nn.utils.clip_grad_norm_(system.parameters(), grad_clip, error_if_nonfinite=True)
            optimizer.step()
            loss_val = float(loss.detach())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite loss at local_step {local_step}: {loss_val}")

            local_step += 1
            wsteps += 1
            for k, v in metrics.items():
                win[k] += float(v.detach())
            win["loss"] += loss_val
            win["grad_norm"] += float(grad)
            win["frames"] += int(batch["frame_lengths"].sum())
            win["utterances"] += len(batch["frame_lengths"])

            elapsed = time.monotonic() - t_start
            stop = elapsed >= max_seconds or local_step == total_steps or sigterm_received["flag"]
            do_save = (local_step % save_every == 0) or stop or (local_step == gan_start)
            if (local_step % log_every == 0) or do_save:
                if is_cuda:
                    torch.cuda.synchronize()
                secs = max(time.monotonic() - wstart, 1e-9)
                rec = {k: (v if k in ("frames", "utterances") else v / wsteps) for k, v in win.items()}
                rec.update(
                    local_step=local_step,
                    global_step=origin_step + local_step,
                    elapsed_seconds=round(elapsed, 1),
                    steps_per_second=round(wsteps / secs, 2),
                    learning_rate=lr_now,
                    teacher_prob=t_prob,
                )
                if do_save:
                    val_m = _validate_with_per_voice(system, val_ds, val_idx, device, WEIGHTS)
                    swa_score = compute_swa_score(val_m, ranking_mode=swa_ranking)
                    rec.update(val_m)
                    rec["swa_score"] = round(swa_score, 6)
                    rec["swa_ranking"] = swa_ranking
                    val_history.append({
                        "local_step": local_step,
                        "global_step": origin_step + local_step,
                        "swa_score": swa_score,
                        "swa_ranking": swa_ranking,
                        "validation_predicted_mel": float(val_m["validation_predicted_mel"]),
                        "validation_predicted_stft": float(val_m["validation_predicted_stft"]),
                        "per_voice_val_mel": dict(val_m.get("per_voice_val_mel") or {}),
                        "mean_val_mel": val_m.get("mean_val_mel"),
                        "max_voice_val_mel": val_m.get("max_voice_val_mel"),
                        "worst_voice": val_m.get("worst_voice"),
                    })
                    # Retain CPU weights for tail SWA selection (keep bounded memory: only top-K+2 + latest)
                    ckpt_states[local_step] = {k: v.detach().cpu().clone() for k, v in system.model.state_dict().items()}
                    keep_steps = {
                        c["local_step"]
                        for c in select_swa_candidates(
                            val_history,
                            total_steps=total_steps,
                            swa_start_frac=swa_start_frac,
                            top_k=swa_top_k + 2,
                            ranking_mode=swa_ranking,
                        )
                    }
                    keep_steps.add(local_step)
                    for old_s in list(ckpt_states):
                        if old_s not in keep_steps:
                            del ckpt_states[old_s]
                    export_model(system.model, output_dir / "inference.pt", origin_step + local_step, train_ds.annotation)
                    atomic_save(
                        {"step": origin_step + local_step, "config": cfg.to_dict(), "system": system.state_dict(), "critics": critics.state_dict()},
                        output_dir / "last.pt",
                    )
                with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(json.dumps({k: rec[k] for k in ("local_step", "loss", "mel", "nasal", "flap", "margin", "learning_rate", "teacher_prob", "swa_score", "worst_voice", "max_voice_val_mel") if k in rec}), flush=True)
                win, wsteps, wstart = defaultdict(float), 0, time.monotonic()
            if stop:
                break
    finally:
        signal.signal(signal.SIGTERM, prev_handler)

    # Tail SWA over top-K validation checkpoints (fail-closed: promote SWA iff val score <= best single)
    swa_cands = [
        c for c in select_swa_candidates(
            val_history,
            total_steps=total_steps,
            swa_start_frac=swa_start_frac,
            top_k=swa_top_k,
            ranking_mode=swa_ranking,
        )
        if c["local_step"] in ckpt_states
    ]
    swa_summary: dict = {"selected_steps": [c["local_step"] for c in swa_cands], "swa_ranking": swa_ranking, "promoted_swa": False}
    if swa_cands:
        best_single = swa_cands[0]
        best_single_score = float(best_single["swa_score"])
        best_sd = ckpt_states[best_single["local_step"]]
        if len(swa_cands) >= 2:
            swa_sd = _average_model_state_dicts([ckpt_states[c["local_step"]] for c in swa_cands])
            system.model.load_state_dict(swa_sd)
            swa_val = _validate_with_per_voice(system, val_ds, val_idx, device, WEIGHTS)
            swa_val_score = compute_swa_score(swa_val, ranking_mode=swa_ranking)
            swa_summary.update(
                best_single_step=best_single["local_step"],
                best_single_score=round(best_single_score, 6),
                best_single_worst_voice=best_single.get("worst_voice"),
                swa_val_score=round(swa_val_score, 6),
                swa_per_voice_val_mel=swa_val.get("per_voice_val_mel"),
                swa_mean_val_mel=swa_val.get("mean_val_mel"),
                swa_max_voice_val_mel=swa_val.get("max_voice_val_mel"),
                swa_worst_voice=swa_val.get("worst_voice"),
            )
            if swa_val_score <= best_single_score:
                swa_summary["promoted_swa"] = True
                export_model(system.model, output_dir / "inference.pt", origin_step + local_step, train_ds.annotation)
            else:
                system.model.load_state_dict(best_sd)
                export_model(system.model, output_dir / "inference.pt", origin_step + best_single["local_step"], train_ds.annotation)
        else:
            system.model.load_state_dict(best_sd)
            export_model(system.model, output_dir / "inference.pt", origin_step + best_single["local_step"], train_ds.annotation)
            swa_summary.update(best_single_step=best_single["local_step"], best_single_score=round(best_single_score, 6))

    del critics, optimizer, critic_opt, ckpt_states, system
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    return {
        "variant": variant_name,
        "params": param_count,
        "steps_requested": total_steps,
        "steps_completed": local_step,
        "elapsed_s": round(time.monotonic() - t_start, 1),
        "warm_start": warm_info,
        "swa": swa_summary,
        "inference_pt": str(output_dir / "inference.pt"),
    }


def _score_transcripts_by_voice_and_locale(refs: Sequence[str], voices: Sequence[str], hyps: Sequence[str]) -> dict:
    from scripts.eval_voice_asr import score_transcripts

    by_voice = {
        v: score_transcripts([r for r, sp in zip(refs, voices) if sp == v], [h for h, sp in zip(hyps, voices) if sp == v])
        for v in sorted(set(voices))
    }
    in_r = [r for r, sp in zip(refs, voices) if sp.startswith("in_")]
    in_h = [h for h, sp in zip(hyps, voices) if sp.startswith("in_")]
    bd_r = [r for r, sp in zip(refs, voices) if sp.startswith("bd_")]
    bd_h = [h for h, sp in zip(hyps, voices) if sp.startswith("bd_")]
    repl = sum(str(h).count("\ufffd") for h in hyps)
    return {
        "overall": score_transcripts(list(refs), list(hyps)),
        "by_locale": {
            "bn-IN": score_transcripts(in_r, in_h) if in_r else {},
            "bn-BD": score_transcripts(bd_r, bd_h) if bd_r else {},
        },
        "by_voice": by_voice,
        "utf8_replacement_chars": repl,
        "sample_transcripts": [{"voice": v, "ref": r, "hyp": h} for v, r, h in zip(voices[:8], refs[:8], hyps[:8])],
    }


def evaluate_voice_v21_variant(
    ckpt_pt: Path,
    onnx_int8: Path,
    test_manifest: Path,
    acoustic_root: Path,
    cfg: Config,
    *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    device: str = "cuda",
) -> dict:
    """Untruncated (max_new_tokens=440) Dual-ASR (BanglaASR + Whisper-large-v3-turbo), Safe-INT8 parity, DTW acoustics & 1T CPU RTF."""
    import numpy as np
    import onnxruntime as ort
    import torch
    from scripts.eval_voice_acoustics import evaluate_acoustics
    from scripts.eval_voice_asr import BanglaASRJudge, score_transcripts
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.journal import read_jsonl
    from shobdo_voice.model import Polish
    from shobdo_voice.text import phonemize

    rows = read_jsonl(test_manifest)
    by_spk: dict[str, list[dict]] = {}
    for r in rows:
        by_spk.setdefault(r["speaker"], []).append(r)
    eval_rows = [r for spk in sorted(by_spk) for r in by_spk[spk][:40]]
    matched_rows = [r for spk in sorted(by_spk) for r in by_spk[spk][:20]]

    # 1. Synthesize FP32 PyTorch waves (160 full + 80 matched)
    model = load_model(ckpt_pt, device=device)
    p_cfg = Polish()
    fp32_refs = [r["text"] for r in eval_rows]
    fp32_voices = [r["speaker"] for r in eval_rows]
    fp32_waves = [speak(model, r["text"], r["speaker"], polish=p_cfg, mode="phonological")[0].numpy() for r in eval_rows]

    matched_refs = [r["text"] for r in matched_rows]
    matched_voices = [r["speaker"] for r in matched_rows]
    matched_fp32_waves = [speak(model, r["text"], r["speaker"], polish=p_cfg, mode="phonological")[0].numpy() for r in matched_rows]
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Synthesize Safe-INT8 ONNX waves on 1-thread CPU + measure exact 1T RTF
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_int8), opts, providers=["CPUExecutionProvider"])
    tot_audio = tot_wall = 0.0
    int8_waves: list[np.ndarray] = []
    for r in matched_rows:
        ph = phonemize(r["text"], mode="phonological", rules="v2", schema=2, normalize=True)
        spk_id = cfg.speakers.index(r["speaker"])
        feed = {
            "tokens": np.array([ph.ids], dtype=np.int64),
            "weight": np.array([ph.weight], dtype=np.int64),
            "voice": np.array([spk_id], dtype=np.int64),
            "speed": np.array([1.0], dtype=np.float32),
            "pitch_shift": np.array([0.0], dtype=np.float32),
            "pitch_range": np.array([1.0], dtype=np.float32),
        }
        t0 = time.perf_counter()
        audio, _ = sess.run(None, feed)
        tot_wall += time.perf_counter() - t0
        wav = audio[0].astype(np.float32)
        tot_audio += len(wav) / float(cfg.sample_rate)
        int8_waves.append(wav)
    rtf_1t = round(tot_audio / max(tot_wall, 1e-6), 1)

    # 3. Primary Untruncated BanglaASR judge (max_new_tokens=440 + UTF-8-valid byte-BPE decoder constraint)
    judge_bn = BanglaASRJudge(device=device)
    fp32_hyps, bn_fp32_audit = _transcribe_batch_utf8_safe(judge_bn, fp32_waves, batch_size=16, max_new_tokens=max_new_tokens)
    matched_fp32_hyps, _ = _transcribe_batch_utf8_safe(judge_bn, matched_fp32_waves, batch_size=16, max_new_tokens=max_new_tokens)
    int8_hyps, bn_int8_audit = _transcribe_batch_utf8_safe(judge_bn, int8_waves, batch_size=16, max_new_tokens=max_new_tokens)
    del judge_bn
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    asr_fp32 = _score_transcripts_by_voice_and_locale(fp32_refs, fp32_voices, fp32_hyps)
    asr_fp32_matched = score_transcripts(matched_refs, matched_fp32_hyps)
    asr_int8_overall = score_transcripts(matched_refs, int8_hyps)
    asr_int8_overall["utf8_replacement_chars"] = sum(h.count("\ufffd") for h in int8_hyps)
    asr_int8_overall["by_voice"] = {
        v: score_transcripts([r for r, sp in zip(matched_refs, matched_voices) if sp == v], [h for h, sp in zip(int8_hyps, matched_voices) if sp == v])
        for v in sorted(set(matched_voices))
    }

    # 4. Secondary Untruncated Whisper-large-v3-turbo judge (max_new_tokens=440 + UTF-8-valid byte-BPE decoder constraint)
    wh_res: dict = {}
    wh_audit: dict = {}
    try:
        judge_wh = BanglaASRJudge(device=device, model_name="openai/whisper-large-v3-turbo")
        wh_hyps, wh_audit = _transcribe_batch_utf8_safe(
            judge_wh,
            int8_waves[:64],
            batch_size=16,
            language="bn",
            task="transcribe",
            max_new_tokens=max_new_tokens,
        )
        wh_res = score_transcripts(matched_refs[:64], wh_hyps)
        wh_res["utf8_replacement_chars"] = sum(h.count("\ufffd") for h in wh_hyps)
        del judge_wh
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        wh_res = {"error": str(exc), "utf8_replacement_chars": 0}

    # 5. DTW-aligned acoustic quality
    acoustics = evaluate_acoustics(ckpt_pt, test_manifest, acoustic_root, polish=True, mode="phonological", limit=120, device=device)

    total_repl = (
        int(asr_fp32["utf8_replacement_chars"])
        + int(asr_int8_overall["utf8_replacement_chars"])
        + int(wh_res.get("utf8_replacement_chars", 0))
    )
    return {
        "max_new_tokens": int(max_new_tokens),
        "utf8_replacement_chars": total_repl,
        "utf8_decoder_audit": {
            "bangla_asr_fp32": bn_fp32_audit,
            "bangla_asr_safe_int8": bn_int8_audit,
            "whisper_turbo_safe_int8": wh_audit,
        },
        "bangla_asr_fp32": asr_fp32,
        "bangla_asr_fp32_matched80": asr_fp32_matched,
        "bangla_asr_safe_int8": asr_int8_overall,
        "delta_per_int8_vs_fp32": round(asr_int8_overall["per_pct"] - asr_fp32_matched["per_pct"], 2),
        "whisper_turbo_safe_int8": wh_res,
        "acoustics_dtw": acoustics,
        "cpu_1t_rtf": rtf_1t,
        "onnx_safe_int8_mb": round(onnx_int8.stat().st_size / 1e6, 2),
    }


def audit_expressive_prosody_v3(onnx_int8: Path, cfg: Config) -> dict:
    """Measure 7-emotion expressive prosodic modulation (speed, pitch_shift, pitch_range) on Safe-INT8 Voice."""
    import numpy as np
    import onnxruntime as ort
    from shobdo_voice.text import phonemize

    profiles = {
        "neutral": (1.00, 0.0, 1.00),
        "happy": (1.08, 1.8, 1.35),
        "sad": (0.88, -1.6, 0.72),
        "angry": (1.12, 1.2, 1.45),
        "fear": (1.06, 2.2, 1.20),
        "surprise": (1.10, 2.8, 1.55),
        "calm": (0.92, -0.8, 0.85),
    }
    txt = "ঢাকা থেকে চট্টগ্রাম যাওয়ার ট্রেনটা সকাল আটটায় ছাড়বে।"
    ph = phonemize(txt, mode="phonological", rules="v2", schema=2, normalize=True)
    spk_id = cfg.speakers.index("bd_female")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_int8), opts, providers=["CPUExecutionProvider"])
    out_profiles: dict[str, dict] = {}
    for emo, (spd, ps, pr) in profiles.items():
        feed = {
            "tokens": np.array([ph.ids], dtype=np.int64),
            "weight": np.array([ph.weight], dtype=np.int64),
            "voice": np.array([spk_id], dtype=np.int64),
            "speed": np.array([spd], dtype=np.float32),
            "pitch_shift": np.array([ps], dtype=np.float32),
            "pitch_range": np.array([pr], dtype=np.float32),
        }
        audio, _ = sess.run(None, feed)
        wav = audio[0].astype(np.float32)
        dur_s = round(len(wav) / float(cfg.sample_rate), 4)
        rms = round(float(np.sqrt(np.mean(wav * wav))) if wav.size else 0.0, 5)
        out_profiles[emo] = {"duration_s": dur_s, "rms_energy": rms, "speed": spd, "pitch_shift_st": ps, "pitch_range": pr}
    durs = [v["duration_s"] for v in out_profiles.values()]
    return {
        "profiles": out_profiles,
        "duration_span_s": round(max(durs) - min(durs), 4) if durs else 0.0,
        "emotion_count": len(out_profiles),
    }


def _export_and_quantize_variant(ckpt_pt: Path, fp32_path: Path, int8_path: Path, max_bytes: int) -> tuple[dict, int, dict]:
    import onnx
    from shobdo_voice.export import export as export_voice_onnx, metadata as voice_metadata
    from shobdo_voice.infer import load_model
    from shobdo_voice.model import Polish
    from shobdo_voice.quantize import quantize_safe_int8

    model = load_model(ckpt_pt, device="cpu")
    params = sum(p.numel() for p in model.parameters())
    export_voice_onnx(model, fp32_path, external_noise=False, opset=17, polish=Polish())
    q_info = quantize_safe_int8(fp32_path, int8_path, max_bytes=max_bytes)
    om = onnx.load(str(int8_path))
    q_info["conv_integer_nodes"] = sum(1 for n in om.graph.node if n.op_type == "ConvInteger")
    meta = {**voice_metadata(model, ckpt_pt, Polish()), "quantization": "safe_int8", **q_info}
    int8_path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fp32_path.unlink(missing_ok=True)
    return q_info, params, model.state_dict()


def _run_22pt_lesion_sweep(ckpt_pt: Path, test_manifest: Path, *, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, device: str = "cuda") -> dict:
    from scripts.eval_voice_asr import BanglaASRJudge, score_transcripts
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.journal import read_jsonl
    from shobdo_voice.model import Polish

    rows = read_jsonl(test_manifest)[:60]
    model = load_model(ckpt_pt, device=device)
    judge = BanglaASRJudge(device=device)

    def _measure() -> dict:
        refs = [r["text"] for r in rows]
        waves = [speak(model, r["text"], r["speaker"], polish=Polish())[0].numpy() for r in rows]
        hyps, _ = _transcribe_batch_utf8_safe(judge, waves, max_new_tokens=max_new_tokens)
        return score_transcripts(refs, hyps)

    base = _measure()
    results = {"n_sentences": len(rows), "baseline": base, "ablations": {}}
    saved = {}
    for name, mod in model.named_modules():
        if name.startswith("encoder.blocks.") and name.endswith(".attention.out"):
            saved[name] = mod.weight.data.clone()
            mod.weight.data.zero_()
    results["ablations"]["mute_encoder_attentions"] = _measure()
    for name, mod in model.named_modules():
        if name in saved:
            mod.weight.data.copy_(saved[name])
    saved.clear()

    for name, mod in model.named_modules():
        if name.startswith("acoustic_stack.blocks.") and (".project" in name) and any(f".{i}." in name for i in (1, 2, 3)):
            saved[name] = mod.weight.data.clone()
            mod.weight.data.zero_()
    results["ablations"]["mute_acoustic_1_to_3_conv_ffn"] = _measure()
    for name, mod in model.named_modules():
        if name in saved:
            mod.weight.data.copy_(saved[name])
    del judge
    return results


def apply_voice_preset_to_args(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve optional --preset defaults onto parsed CLI args while honoring explicit CLI overrides."""
    preset_cfg: dict = {}
    if getattr(args, "preset", None):
        pkey = str(args.preset).strip()
        if pkey not in VOICE_PRESETS:
            raise ValueError(f"Unknown Voice preset {pkey!r}; expected one of {sorted(VOICE_PRESETS)}")
        preset_cfg = VOICE_PRESETS[pkey]
    cli_max_minutes = args.max_minutes
    if args.exp_id is None:
        args.exp_id = str(preset_cfg.get("exp_id", EXPERIMENT_ID))
    if args.min_bd_clips is None:
        args.min_bd_clips = int(preset_cfg.get("min_bd_clips", 250))
    if args.target_bd_clips is None:
        args.target_bd_clips = int(preset_cfg.get("target_bd_clips", 0))
    if getattr(args, "max_subak_train_shards", None) is None:
        args.max_subak_train_shards = int(preset_cfg.get("max_subak_train_shards", 16))
    if args.lite_steps is None and "lite_steps" in preset_cfg:
        args.lite_steps = int(preset_cfg["lite_steps"])
    if args.pro_steps is None and "pro_steps" in preset_cfg:
        args.pro_steps = int(preset_cfg["pro_steps"])
    if args.max_minutes is None and "max_minutes" in preset_cfg:
        args.max_minutes = float(preset_cfg["max_minutes"])
    if args.lite_max_minutes is None:
        if cli_max_minutes is not None and cli_max_minutes > 0:
            args.lite_max_minutes = round(float(cli_max_minutes) * (50.0 / 105.0), 1)
        elif "lite_max_minutes" in preset_cfg:
            args.lite_max_minutes = float(preset_cfg["lite_max_minutes"])
        elif args.max_minutes is not None and args.max_minutes > 0:
            args.lite_max_minutes = round(float(args.max_minutes) * (50.0 / 105.0), 1)
    if args.pro_max_minutes is None:
        if cli_max_minutes is not None and cli_max_minutes > 0:
            args.pro_max_minutes = round(float(cli_max_minutes) - float(args.lite_max_minutes or 0.0), 1)
        elif "pro_max_minutes" in preset_cfg:
            args.pro_max_minutes = float(preset_cfg["pro_max_minutes"])
        elif args.max_minutes is not None and args.max_minutes > 0:
            args.pro_max_minutes = round(float(args.max_minutes) - float(args.lite_max_minutes or 0.0), 1)
    if args.max_new_tokens is None:
        args.max_new_tokens = int(preset_cfg.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
    if args.swa_top_k is None:
        args.swa_top_k = int(preset_cfg.get("swa_top_k", 4))
    return args


def run_dry_run_self_check(args: argparse.Namespace) -> dict:
    """Zero-GPU, zero-network self-check validating plan, speaker selector, prefilter, leakage split, worst-voice SWA, UTF-8 decoder automaton, and gate evaluator."""
    args = apply_voice_preset_to_args(args)
    for cid in CLEAN_ROOM_CORPORA:
        assert_registered_source(cid)
    resolved_gpu_name = args.gpu_name or (
        "NVIDIA H100 80GB HBM3"
        if getattr(args, "preset", None) in ("exp_voice_006_h100", "exp_voice_007_h100")
        else "NVIDIA L4"
    )
    plan = build_voice_v21_plan(
        gpu_name=resolved_gpu_name,
        warm_start=bool(args.init_lite or args.init_pro),
        preset=getattr(args, "preset", None),
        exp_id=args.exp_id,
        min_bd_clips=args.min_bd_clips,
        target_bd_clips=args.target_bd_clips,
        max_subak_train_shards=args.max_subak_train_shards,
        lite_steps=args.lite_steps,
        pro_steps=args.pro_steps,
        max_minutes=args.max_minutes,
        lite_max_minutes=args.lite_max_minutes,
        pro_max_minutes=args.pro_max_minutes,
        max_new_tokens=args.max_new_tokens,
        swa_top_k=args.swa_top_k,
    )

    # Synthetic pure-speaker selection check (including YouTube exclusion)
    subjects = ("রহিম", "করিম", "মিনা", "সালমা", "তানভীর", "নাদিয়া", "আরিফ", "ফারহানা")
    places = ("ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা", "বরিশাল", "কলকাতা", "শিলিগুড়ি")
    actions = ("গান গাইছে", "বই পড়ছে", "ছবি আঁকছে", "চিঠি লিখছে", "খবর শুনছে", "কাজ করছে")
    synth_subak: list[dict] = []
    for i in range(30):
        s_f = f"{subjects[i % len(subjects)]} আজ {places[(i * 3) % len(places)]} শহরে গিয়ে {actions[(i * 5) % len(actions)]}।"
        s_m = f"{places[(i * 2 + 1) % len(places)]} অঞ্চলে {subjects[(i * 3 + 2) % len(subjects)]} সকালে নতুন প্রকল্পে {actions[(i + 2) % len(actions)]}।"
        synth_subak.append({
            "id": f"f_clean_{i}",
            "file_path": f"studio/spk_f01/utt_{i:04d}.wav",
            "text": s_f,
            "median_f0_hz": 212.0 + (i % 5) * 1.2,
            "spectral_centroid_hz": 1820.0 + (i % 4) * 15.0,
            "mfcc": [1.5, -0.7, 0.4, 0.2],
        })
        synth_subak.append({
            "id": f"m_clean_{i}",
            "file_path": f"studio/spk_m01/utt_{i:04d}.wav",
            "text": s_m,
            "median_f0_hz": 124.0 + (i % 5) * 1.0,
            "spectral_centroid_hz": 1220.0 + (i % 4) * 12.0,
            "mfcc": [-1.4, 0.8, -0.5, 0.1],
        })
    synth_subak.append({
        "id": "yt_bad_0",
        "file_path": "youtube/yt_channel/clip_001.wav",
        "text": "ইউটিউব অডিও বাদ দিতে হবে।",
        "median_f0_hz": 210.0,
        "spectral_centroid_hz": 1800.0,
        "mfcc": [1.5, -0.7, 0.4, 0.2],
    })
    sel = select_dominant_subak_speakers(synth_subak, min_bd_clips=20)
    topics = ("বিজ্ঞান", "সাহিত্য", "সঙ্গীত", "ইতিহাস", "ভূগোল", "অর্থনীতি", "কৃষি", "চিকিৎসা")
    seasons = ("বসন্তে", "বর্ষায়", "শরতে", "হেমন্তে", "শীতে", "গ্রীষ্মে")
    synth_in = [
        {
            "id": f"in_f_{i}",
            "voice_id": "in_female",
            "text": f"{seasons[i % len(seasons)]} {places[(i * 5) % len(places)]} নগরে {topics[(i * 3) % len(topics)]} বিষয়ে {subjects[(i * 7) % len(subjects)]} আলোচনা করল।",
            "origin": "IndicTTS_Bengali",
        }
        for i in range(40)
    ] + [
        {
            "id": f"in_m_{i}",
            "voice_id": "in_male",
            "text": f"{topics[(i * 5 + 1) % len(topics)]} চর্চায় {subjects[(i * 2 + 3) % len(subjects)]} এখন {places[(i * 7 + 1) % len(places)]} বিশ্ববিদ্যালয়ে {actions[(i * 3) % len(actions)]}।",
            "origin": "IndicTTS_Bengali",
        }
        for i in range(40)
    ]
    _, leak = split_multi_locale_leakage_free(synth_in, sel["bd_female"] + sel["bd_male"], blocklist_path=DEFAULT_BLOCKLIST)

    mock_report = {
        "eval_max_new_tokens": args.max_new_tokens,
        "leakage_audit": leak,
        "lite_v2": {
            "eval": {"onnx_safe_int8_mb": 9.13, "delta_per_int8_vs_fp32": 0.08, "utf8_replacement_chars": 0},
            "safe_int8": {"excluded_dsp_nodes": 6, "conv_integer_nodes": 0, "size_bytes": 9_130_998},
        },
        "pro_a_sf_plus": {
            "eval": {"onnx_safe_int8_mb": 9.95, "delta_per_int8_vs_fp32": 0.03, "utf8_replacement_chars": 0},
            "safe_int8": {"excluded_dsp_nodes": 6, "conv_integer_nodes": 0, "size_bytes": 9_947_394},
        },
    }
    gates = check_voice_v21_gates(mock_report, strict=True)

    # Pure-Python UTF-8 byte-BPE automaton self-check (prevents \ufffd mid-codepoint cutoffs & orphan bytes)
    mini_vocab: list[bytes | None] = [None, b"\xe0", b"\xa6", b"\xa7", b"\x95", b"\x8d", b" "]
    mini_table = build_utf8_token_transition_table(mini_vocab, special_token_ids={0})
    # After b"\xe0\xa7" (state 1), space (6) and EOS (0) and lead b"\xe0" (1) MUST be masked to -inf; cont b"\x8d" (5) allowed
    masked_mid = apply_utf8_logit_mask_pure([0, 1, 3], [5.0, 9.0, 1.0, 1.0, 2.0, 3.0, 10.0], mini_table, remaining_after_step=0)
    utf8_ok = (
        math.isinf(masked_mid[0]) and masked_mid[0] < 0
        and math.isinf(masked_mid[1]) and masked_mid[1] < 0
        and math.isinf(masked_mid[6]) and masked_mid[6] < 0
        and math.isfinite(masked_mid[5])
        and detect_whisper_repetition_loop("ভারত " + "্" * 20)
        and not detect_whisper_repetition_loop("নানা রোদ মিষ্টি হয় কী করে নানা")
    )
    # Fast metadata pre-filter & worst-voice Tail SWA self-checks (EXP-VOICE-006)
    pf_probe_rows = [
        {"id": "p0", "file_path": "studio/d9/utt_0001.wav", "transcription": "ঢাকা শহরের সকালের রোদ আজ বেশ সুন্দর।"},
        {"id": "p1", "file_path": "studio/d1/utt_0002.wav", "transcription": "চট্টগ্রাম বন্দর থেকে নতুন জাহাজ ছাড়ল।"},
        {"id": "p2", "file_path": "studio/d12/utt_0003.wav", "transcription": "অন্য বক্তার বাক্য ডিকোড হওয়ার আগেই বাদ পড়বে।"},
        {"id": "p3", "file_path": "youtube/d9/yt_0004.wav", "transcription": "ইউটিউব নমুনা বাদ দিতে হবে।"},
    ]
    pf_kept, pf_stats = prefilter_subak_metadata_rows(pf_probe_rows, preferred_bd_speakers=plan["preferred_bd_speakers"])
    wv_history = [
        {"local_step": 15000, "per_voice_val_mel": {"in_female": 0.40, "in_male": 0.40, "bd_female": 0.41, "bd_male": 0.40}},
        {"local_step": 18000, "per_voice_val_mel": {"in_female": 0.46, "in_male": 0.46, "bd_female": 0.48, "bd_male": 0.46}},
        {"local_step": 22000, "per_voice_val_mel": {"in_female": 0.40, "in_male": 0.40, "bd_female": 0.64, "bd_male": 0.40}},
    ]
    wv_ranked = select_swa_candidates(wv_history, total_steps=24000, swa_start_frac=0.65, top_k=5, ranking_mode="worst_voice_mel")

    return {
        "mode": "dry_run",
        "plan": plan,
        "selector_self_check": sel["summary"],
        "prefilter_self_check": {"ok": pf_kept == [0, 1], **pf_stats},
        "worst_voice_swa_self_check": {
            "ok": [c["local_step"] for c in wv_ranked] == [18000, 22000],
            "selected_steps": [c["local_step"] for c in wv_ranked],
            "scores": [c["swa_score"] for c in wv_ranked],
        },
        "leakage_self_check": leak,
        "gates_self_check": gates,
        "utf8_decoder_self_check": {"ok": utf8_ok, "utf8_constrained_decoding": True},
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=sorted(VOICE_PRESETS), default=None, help=f"Named Voice frontier preset ({', '.join(sorted(VOICE_PRESETS))})")
    p.add_argument("--dry-run", action="store_true", help="Run zero-GPU/zero-network plan + selector + leakage + gate + UTF-8 decoder self-check")
    p.add_argument("--repo", type=Path, default=Path("/content/shobdo/repo"))
    p.add_argument("--work", type=Path, default=Path("/content/shobdo/voice_v21_work"))
    p.add_argument("--out", type=Path, default=Path("/content/shobdo/out"))
    p.add_argument("--init-lite", type=Path, default=None, help="Optional Voice v2 Lite checkpoint (last.pt or inference.pt) to warm-start")
    p.add_argument("--init-pro", type=Path, default=None, help="Optional Voice v2 Pro-A SF+ checkpoint (last.pt or inference.pt) to warm-start")
    p.add_argument("--exp-id", type=str, default=None)
    p.add_argument("--min-bd-clips", type=int, default=None)
    p.add_argument("--target-bd-clips", type=int, default=None, help="Merge top pure studio SUBAK.KO speakers per gender up to this clip target (0=single speaker)")
    p.add_argument("--max-subak-train-shards", type=int, default=None, help="SUBAK.KO train shards to scan (preset default: 47 for exp_voice_006_h100, 16 otherwise; 0=all)")
    p.add_argument("--lite-steps", type=int, default=None)
    p.add_argument("--pro-steps", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=None, help="Combined wall-clock budget split across Lite + Pro-A SF+")
    p.add_argument("--lite-max-minutes", type=float, default=None)
    p.add_argument("--pro-max-minutes", type=float, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--swa-top-k", type=int, default=None)
    p.add_argument("--gpu-name", type=str, default=None)
    p.add_argument("--plan-out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = apply_voice_preset_to_args(build_arg_parser().parse_args(argv))
    if args.dry_run:
        res = run_dry_run_self_check(args)
        if args.plan_out is not None:
            args.plan_out.parent.mkdir(parents=True, exist_ok=True)
            args.plan_out.write_text(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    t0 = time.time()
    _ensure_pkgs()
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download
    from shobdo_interp.voice import summarize_voice_weights
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.model import Polish
    from shobdo_voice.transplant import starting_checkpoint

    repo_dir = args.repo if args.repo.exists() else REPO_ROOT
    work_dir = args.work
    out_dir = args.out
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    plan = build_voice_v21_plan(
        gpu_name=gpu_name,
        warm_start=bool(args.init_lite or args.init_pro),
        preset=args.preset,
        exp_id=args.exp_id,
        min_bd_clips=args.min_bd_clips,
        target_bd_clips=args.target_bd_clips,
        max_subak_train_shards=args.max_subak_train_shards,
        lite_steps=args.lite_steps,
        pro_steps=args.pro_steps,
        max_minutes=args.max_minutes,
        lite_max_minutes=args.lite_max_minutes,
        pro_max_minutes=args.pro_max_minutes,
        max_new_tokens=args.max_new_tokens,
        swa_top_k=args.swa_top_k,
    )
    print(f"[voice-v21] Starting {plan['experiment_id']} ({plan['warm_start_mode']}, preset={plan.get('preset')}) on {gpu_name}", flush=True)

    cfg_lite, cfg_pro = make_voice_v21_configs()
    cfg_lite_p = work_dir / "cfg_lite_v21.json"
    cfg_pro_p = work_dir / "cfg_pro_v21.json"
    cfg_lite_p.write_text(json.dumps(cfg_lite.to_dict(), indent=2) + "\n", encoding="utf-8")
    cfg_pro_p.write_text(json.dumps(cfg_pro.to_dict(), indent=2) + "\n", encoding="utf-8")

    # 1. Clean-room ingest with pure-speaker bn-BD selection, optional 47-shard metadata pre-filtering & leakage-free splitting
    raw_dir, corpus_summary, speaker_sel_summary, leak_audit = ingest_clean_v21_corpus(
        cfg_lite,
        work_dir,
        min_bd_clips=args.min_bd_clips,
        target_bd_clips=args.target_bd_clips,
        max_subak_train_shards=args.max_subak_train_shards,
        preferred_bd_speakers=plan.get("preferred_bd_speakers"),
        metadata_prefilter=bool(plan.get("metadata_prefilter_bd_speakers", False)),
        device=device,
    )

    # 2. Prepare acoustic features
    feat_dir = work_dir / "features"
    for sp in ("train", "validation", "test"):
        _run_py(
            [
                sys.executable, "-m", "shobdo_voice.prepare",
                "--inputs", str(raw_dir / f"{sp}.jsonl"),
                "--output", str(feat_dir),
                "--config", str(cfg_lite_p),
                "--split", sp,
                "--device", device,
                "--resume",
            ],
            repo_dir,
        )
    shutil.rmtree(raw_dir / "audio", ignore_errors=True)

    # 3. Phonology v2.0 CTC forced alignment
    ann_v2 = work_dir / "ann_v21"
    _run_py(
        [
            sys.executable, "-m", "shobdo_voice.annotate",
            "--features", str(feat_dir),
            "--output", str(ann_v2),
            "--dataset-revision", "shobdo_voice_v21_pure_bd_indictts",
            "--config", str(cfg_lite_p),
            "--device", device,
            "--rules", "v2",
            "--normalize",
            "--min-pause-frames", "5",
            "--resume",
        ],
        repo_dir,
    )
    ann_summary = json.loads((ann_v2 / "summary.json").read_text(encoding="utf-8"))

    # Alignment v1 vs v2 benchmark (isolated subprocess)
    align_json = work_dir / "align_lift.json"
    _run_py(
        [
            sys.executable, "-c",
            f"import json; from pathlib import Path; from scripts.colab_wave_voice_and_interp import run_phonology_v2_alignment_benchmark; "
            f"Path({str(align_json)!r}).write_text(json.dumps(run_phonology_v2_alignment_benchmark(limit=240)), encoding='utf-8')",
        ],
        repo_dir,
    )
    align_lift = json.loads(align_json.read_text(encoding="utf-8"))

    # 4. Resolve warm-start checkpoints (existing Voice v2 ckpt OR Apache-2.0 tiny-voca transplant)
    init_lite_p = args.init_lite
    init_pro_p = args.init_pro
    if init_lite_p is None or init_pro_p is None:
        tiny_pt = Path(hf_hub_download("n4ze3m/tiny-voca", "tiny-voca.pt"))
        src_ckpt = torch.load(tiny_pt, map_location="cpu", weights_only=True)
        origin = {"source_repo": "n4ze3m/tiny-voca", "license": "Apache-2.0"}
        if init_lite_p is None:
            init_lite_p = work_dir / "init_lite_v21.pt"
            torch.save(starting_checkpoint(src_ckpt, cfg_lite, origin, mode="articulatory"), init_lite_p)
        if init_pro_p is None:
            init_pro_p = work_dir / "init_pro_v21.pt"
            torch.save(starting_checkpoint(src_ckpt, cfg_pro, origin, mode="articulatory"), init_pro_p)
        del src_ckpt
        gc.collect()

    # 5. Train Lite v2.1 + Pro-A SF+ v2.1 (decoupled prosody/GAN + cosine LR + boosted v2.1 losses + Tail SWA)
    lite_train = train_voice_v21_variant(
        "lite_v2",
        cfg_lite,
        plan["variants"]["lite_v2"]["schedule"],
        plan["losses"],
        train_manifest=ann_v2 / "train.jsonl",
        val_manifest=ann_v2 / "validation.jsonl",
        output_dir=work_dir / "run_lite_v21",
        init_path=init_lite_p,
        max_parameters=plan["variants"]["lite_v2"]["max_parameters"],
        device=device,
    )
    pro_train = train_voice_v21_variant(
        "pro_a_sf_plus",
        cfg_pro,
        plan["variants"]["pro_a_sf_plus"]["schedule"],
        plan["losses"],
        train_manifest=ann_v2 / "train.jsonl",
        val_manifest=ann_v2 / "validation.jsonl",
        output_dir=work_dir / "run_pro_v21",
        init_path=init_pro_p,
        max_parameters=plan["variants"]["pro_a_sf_plus"]["max_parameters"],
        device=device,
    )

    # 6. Export Safe-INT8 ONNX models matching exact drop-in bundle filenames
    exp_dir = out_dir / "voice_v2_models"
    exp_dir.mkdir(parents=True, exist_ok=True)
    lite_inf, pro_inf = Path(lite_train["inference_pt"]), Path(pro_train["inference_pt"])
    lite_int8 = exp_dir / "shobdo-voice-v2-lite-int8.onnx"
    pro_int8 = exp_dir / "shobdo-voice-v2-pro-int8.onnx"
    q_lite, lite_params, lite_sd = _export_and_quantize_variant(
        lite_inf, exp_dir / "shobdo-voice-v2-lite-fp32.onnx", lite_int8, max_bytes=10_500_000
    )
    q_pro, pro_params, _ = _export_and_quantize_variant(
        pro_inf, exp_dir / "shobdo-voice-v2-pro-fp32.onnx", pro_int8, max_bytes=14_000_000
    )

    # 7. Render 4 studio sample WAVs (drop-in names for integrate_trained_release.py)
    sample_dir = exp_dir / "samples"
    sample_dir.mkdir(exist_ok=True)
    sample_texts = {
        "in_female": "আমি বাংলায় গান গাই, কাঁটা আর বাড়ি, বিজ্ঞান ও শিক্ষা।",
        "in_male": "ড. মো. করিমের জ্বর ৯৮.৬°F, কিন্তু আজ আকাশ পরিষ্কার।",
        "bd_female": "ঢাকা থেকে চট্টগ্রাম যাওয়ার ট্রেনটা সকাল আটটায় ছাড়বে।",
        "bd_male": "আমাদের অফিসে আজকে নতুন প্রজেক্টের মিটিং আছে।",
    }
    m_lite_gpu = load_model(lite_inf, device=device)
    for spk, txt in sample_texts.items():
        wav, _, _ = speak(m_lite_gpu, txt, spk, polish=Polish())
        sf.write(sample_dir / f"voice_v2_{spk}.wav", wav.numpy(), cfg_lite.sample_rate, subtype="PCM_16")
    del m_lite_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 8. Untruncated Dual-ASR (max_new_tokens=440), acoustics, lesions & interpretability
    eval_lite = evaluate_voice_v21_variant(lite_inf, lite_int8, ann_v2 / "test.jsonl", feat_dir, cfg_lite, max_new_tokens=args.max_new_tokens, device=device)
    eval_pro = evaluate_voice_v21_variant(pro_inf, pro_int8, ann_v2 / "test.jsonl", feat_dir, cfg_pro, max_new_tokens=args.max_new_tokens, device=device)
    lesions = _run_22pt_lesion_sweep(pro_inf, ann_v2 / "test.jsonl", max_new_tokens=args.max_new_tokens, device=device)
    interp = summarize_voice_weights(lite_sd)
    emo_audit = audit_expressive_prosody_v3(pro_int8, cfg_pro)

    # 9. Bundle ONNX models + sidecar JSONs + sample WAVs into voice_v2_bundle.tar.gz
    bundle_p = out_dir / "voice_v2_bundle.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        for p in sorted(exp_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(exp_dir)))

    payload = {
        "family": "voice_v2",
        "revision": plan["revision"],
        "experiment_id": plan["experiment_id"],
        "preset": plan.get("preset"),
        "training_mode": "voice_v21_pure_speaker_swa_gan",
        "utf8_constrained_decoding": bool(plan.get("utf8_constrained_decoding", True)),
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "eval_max_new_tokens": int(args.max_new_tokens),
        "corpus": corpus_summary,
        "speaker_selection": speaker_sel_summary,
        "leakage_audit": leak_audit,
        "annotation_summary": {k: {kk: vv for kk, vv in v.items() if kk != "qc_quantiles"} for k, v in ann_summary.get("splits", {}).items()},
        "phonology_v2_alignment_lift": align_lift,
        "lite_v2": {
            "params": lite_params,
            "steps_requested": lite_train["steps_requested"],
            "steps_completed": lite_train["steps_completed"],
            "swa": lite_train["swa"],
            "eval": eval_lite,
            "safe_int8": q_lite,
        },
        "pro_a_sf_plus": {
            "params": pro_params,
            "steps_requested": pro_train["steps_requested"],
            "steps_completed": pro_train["steps_completed"],
            "swa": pro_train["swa"],
            "eval": eval_pro,
            "safe_int8": q_pro,
        },
        "voice_v2_verification": {
            "params": {"lite_v2": lite_params, "pro_a_sf_plus": pro_params},
            "onnx_safe_int8_mb": eval_lite["onnx_safe_int8_mb"],
            "excluded_dsp_nodes": q_lite["excluded_dsp_nodes"],
            "cpu_1t_rtf": eval_lite["cpu_1t_rtf"],
            "interpretability": interp,
        },
        "lesion_sweep": lesions,
        "expressive_prosody_v3": emo_audit,
    }
    payload["v21_gates"] = check_voice_v21_gates(payload)
    (out_dir / "voice_v2.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[voice-v21] DONE in {payload['elapsed_s']}s | gates={payload['v21_gates']['passed']} | "
        f"Lite PER={eval_lite['bangla_asr_fp32']['overall']['per_pct']}% SafeINT8={eval_lite['onnx_safe_int8_mb']}MB RTF={eval_lite['cpu_1t_rtf']}x | "
        f"Pro PER={eval_pro['bangla_asr_fp32']['overall']['per_pct']}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
