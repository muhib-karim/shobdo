"""EXP-VOICE-002 / EXP-VOICE-004 / EXP-VOICE-005 / EXP-VOICE-006 / EXP-VOICE-007: Shobdo Voice v2.1-v3.0 AutoResearch."""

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
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._train_core import (  # noqa: E402
    cosine_lr_with_warmup,
    ensure_pkgs as _core_ensure_pkgs,
    ort_cpu_session as _core_ort_session,
    run_py_cmd as _core_run_py,
    write_strict_json as _core_write_strict_json,
    write_tar_gz_from_dir as _core_write_tar_gz,
)
from scripts.antileak_global import (  # noqa: E402
    DEFAULT_BLOCKLIST,
    assert_registered_source,
    assert_zero_leakage,
    canon_text,
    filter_leaked_train_rows,
)
from shobdo_voice.config import Config  # noqa: E402
from shobdo_voice.ingest import is_allowed_subak_row  # noqa: E402
from shobdo_voice.quantize import _DSP_KEYWORDS  # noqa: E402
from shobdo_voice.text import normalize_bangla  # noqa: E402

EXPERIMENT_ID = "EXP-VOICE-002"
VOICE_REVISION = "v2.1"
CLEAN_ROOM_CORPORA: tuple[str, ...] = ("SPRINGLab/IndicTTS_Bengali", "SUST-CSE-Speech/SUBAK.KO")
VOICE_SPEAKERS: tuple[str, ...] = ("in_female", "in_male", "bd_female", "bd_male")
DEFAULT_MAX_NEW_TOKENS = 440
DEFAULT_LITE_MAX_MB = 10.5
DEFAULT_PRO_MAX_MB = 14.0
DEFAULT_MAX_DELTA_PER_PCT = 0.15
DEFAULT_MIN_DSP_NODES = 6

_PREF_BD = {"bd_female": "d9", "bd_male": "d1"}
VOICE_PRESETS: dict[str, dict] = {
    "exp_voice_004_a100": {
        "exp_id": "EXP-VOICE-004", "preset": "exp_voice_004_a100", "lite_steps": 16000, "pro_steps": 14000,
        "target_bd_clips": 0, "min_bd_clips": 200, "preferred_bd_speakers": dict(_PREF_BD),
        "swa_top_k": 5, "swa_start_frac": 0.75, "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "max_minutes": 105.0, "lite_max_minutes": 50.0, "pro_max_minutes": 55.0, "utf8_constrained_decoding": True,
        "description": "Voice v2.1 A100/L4 frontier (EXP-VOICE-004): pure single-speaker studio d9/d1 (target_bd_clips=0) + 16k Lite / 14k Pro-A SF+ steps + decoupled prosody/GAN + Tail SWA k=5 + UTF-8-constrained Whisper/BanglaASR decoding (max_new_tokens=440) inside 105m",
    },
    "exp_voice_005_a100": {
        "exp_id": "EXP-VOICE-005", "preset": "exp_voice_005_a100", "lite_steps": 18000, "pro_steps": 16000,
        "target_bd_clips": 0, "min_bd_clips": 200, "preferred_bd_speakers": dict(_PREF_BD),
        "swa_top_k": 5, "swa_start_frac": 0.75, "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "max_minutes": 190.0, "lite_max_minutes": 90.0, "pro_max_minutes": 95.0, "utf8_constrained_decoding": True,
        "description": "Voice v2.1 A100/L4 full-convergence frontier (EXP-VOICE-005): pure single-speaker studio d9/d1 (target_bd_clips=0) + full 18k Lite / 16k Pro-A SF+ steps (90m/95m budget) + FP32 prosody/FiLM/DSP Safe-INT8 + Tail SWA k=5 + RFC-3629 UTF-8-constrained Dual-ASR (max_new_tokens=440)",
    },
    "exp_voice_006_h100": {
        "exp_id": "EXP-VOICE-006", "preset": "exp_voice_006_h100", "revision": "v2.2", "lite_steps": 24000, "pro_steps": 22000,
        "target_bd_clips": 0, "min_bd_clips": 200, "max_subak_train_shards": 47, "preferred_bd_speakers": dict(_PREF_BD),
        "metadata_prefilter_bd_speakers": True, "swa_top_k": 5, "swa_start_frac": 0.65, "swa_ranking": "worst_voice_mel",
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS, "max_minutes": 230.0, "lite_max_minutes": 110.0, "pro_max_minutes": 120.0,
        "utf8_constrained_decoding": True,
        "schedule_overrides": {"batch_frames": 12000, "base_lr": 3.0e-4, "min_lr": 1.5e-5, "weight_decay": 0.02, "grad_clip": 5.0, "teacher_hold": 2500, "teacher_ramp": 4500, "gan_ramp": 3000, "gan_ratio": 0.5, "save_every": 1000},
        "variant_schedule_overrides": {"lite_v2": {"gan_start": 15000}, "pro_a_sf_plus": {"gan_start": 14000}},
        "losses": {"nasal_loss_weight": 0.8, "nasal_band_multiplier": 6.0, "flap_loss_weight": 0.9, "flap_band_multiplier": 6.0, "margin_loss_weight": 0.05, "articulatory_margin": 8.0},
        "description": "Voice v2.2 H100/A100 frontier (EXP-VOICE-006): all 47/47 SUBAK.KO shards with fast metadata pre-filtering for pure single-speaker d9/d1 (~950-1,100+ clips each, 0 leakage) + 24k Lite / 22k Pro (batch_frames=12000, lr=3e-4->1.5e-5 cosine, wd=0.02, grad_clip=5.0) + late gentler decoupled GAN (teacher_hold=2500, teacher_ramp=4500, gan_start=15k/14k, gan_ramp=3000, gan_ratio=0.5) + balanced v2 losses + worst-voice-aware Tail SWA [0.65, 1.0] every 1k steps + per-channel Safe-INT8",
    },
    "exp_voice_007_h100": {
        "exp_id": "EXP-VOICE-007", "preset": "exp_voice_007_h100", "revision": "v3.0", "lite_steps": 26000, "pro_steps": 24000,
        "target_bd_clips": 0, "min_bd_clips": 200, "max_subak_train_shards": 47, "preferred_bd_speakers": dict(_PREF_BD),
        "metadata_prefilter_bd_speakers": True, "swa_top_k": 6, "swa_start_frac": 0.60, "swa_ranking": "worst_voice_mel",
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS, "max_minutes": 155.0, "lite_max_minutes": 75.0, "pro_max_minutes": 80.0,
        "utf8_constrained_decoding": True,
        "schedule_overrides": {"batch_frames": 16000, "base_lr": 3.2e-4, "min_lr": 1.2e-5, "weight_decay": 0.02, "grad_clip": 5.0, "teacher_hold": 2500, "teacher_ramp": 4500, "gan_ramp": 3200, "gan_ratio": 0.45, "save_every": 1000},
        "variant_schedule_overrides": {"lite_v2": {"gan_start": 17000}, "pro_a_sf_plus": {"gan_start": 16000}},
        "losses": {"nasal_loss_weight": 0.85, "nasal_band_multiplier": 6.0, "flap_loss_weight": 0.95, "flap_band_multiplier": 6.0, "margin_loss_weight": 0.06, "articulatory_margin": 8.0},
        "description": "Voice v3.0 H100/A100 Extreme Frontier (EXP-VOICE-007): all 47/47 SUBAK.KO shards pure d9/d1 (0 leakage) + 26k Lite / 24k Pro (batch_frames=16000, lr=3.2e-4->1.2e-5 cosine, wd=0.02) + late gentle decoupled GAN (gan_start=17k/16k, gan_ratio=0.45) + worst-voice Top-6 Tail SWA + per-channel Safe-INT8 + 7-emotion prosody audit",
    },
}

_UTF8_STATE_MIN_BYTES: tuple[int, ...] = (0, 1, 2, 2, 2, 3, 3, 3)
_UTF8_TRANSITIONS: tuple[tuple[tuple[int, int, int], ...], ...] = (
    ((0x00, 0x7F, 0), (0xC2, 0xDF, 1), (0xE0, 0xE0, 2), (0xE1, 0xEC, 3), (0xEE, 0xEF, 3), (0xED, 0xED, 4), (0xF0, 0xF0, 5), (0xF1, 0xF3, 6), (0xF4, 0xF4, 7)),
    ((0x80, 0xBF, 0),), ((0xA0, 0xBF, 1),), ((0x80, 0xBF, 1),), ((0x80, 0x9F, 1),), ((0x90, 0xBF, 3),), ((0x80, 0xBF, 3),), ((0x80, 0x8F, 3),),
)
_WHISPER_REPETITION_LOOP_RE = re.compile(r"(.{1,8}?)\1{9,}")
_WHISPER_SINGLE_CHAR_RUN_RE = re.compile(r"(.)\1{11,}")
DEFAULT_V21_MINIMAL_PAIRS: tuple[tuple[str, str], ...] = (
    ("a~", "a"), ("O~", "O"), ("o~", "o"), ("i~", "i"), ("u~", "u"), ("e~", "e"),
    ("E~", "E"), ("oi~", "oi"), ("ou~", "ou"), ("R", "r"), ("w", "t"), ("q", "d"),
)
_YT_MARKERS = ("youtube", "yt_", "/yt/", "yt-", "youtu.be")
_GENERIC_SPEAKER_VALUES = frozenset({
    "", "none", "null", "nan", "unknown", "unk", "subak", "subak.ko", "subak_ko", "subakko", "bd", "bn",
    "bn-bd", "bn_bd", "bangla", "bengali", "bd_female", "bd_male", "in_female", "in_male", "female", "male",
    "train", "val", "validation", "test", "studio", "read", "clean", "raw", "data", "audio", "wav", "wavs",
    "flac", "clips", "files", "speech", "corpus", "speaker", "speakers", "utt", "clip", "sample", "sent",
    "line", "rec", "file", "seg", ".",
})
_GENERIC_UTT_STEM_RE = re.compile(r"^(?:utt|clip|audio|rec|sample|sent|line|file|seg|wav|flac|row|subak|bn|bd)[_-]?\d+$", re.IGNORECASE)
_TRAILING_UTT_INDEX_RE = re.compile(r"[_-](?:utt|clip|sent|seg|line|rec|sample|audio|part|chunk)?[_-]?\d+$", re.IGNORECASE)


def _clear_cuda() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _audio_path_from_row(row: Mapping) -> str:
    af = row.get("audio")
    return str(af.get("path", "")) if isinstance(af, Mapping) else ""


def _subak_probe(row: Mapping, default_id: str = "") -> dict:
    ap = _audio_path_from_row(row)
    out = {k: row.get(k, "") for k in ("file_path", "path", "audio_path", "subset", "source", "split", "speaker_id", "speaker", "reader_id", "client_id", "gender")}
    out["audio"] = {"path": ap} if ap else ""
    out["id"] = str(row.get("id") or default_id)
    return out


def is_allowed_subak_row_strict(row: Mapping) -> bool:
    """Strictly exclude YouTube rows from SUST-CSE-Speech/SUBAK.KO across all path/metadata fields."""
    ap = _audio_path_from_row(row)
    probe = {
        "subset": row.get("subset", ""), "source": row.get("source", ""), "split": row.get("split", ""),
        "path": " ".join(str(x) for x in (row.get("path", ""), row.get("file_path", ""), row.get("audio_path", ""), ap) if x),
        "id": " ".join(str(x) for x in (row.get("id", ""), row.get("speaker_id", ""), row.get("speaker", "")) if x),
    }
    if not is_allowed_subak_row(probe):
        return False
    blob = " ".join(str(v).lower() for v in probe.values())
    return not any(m in blob for m in _YT_MARKERS)


def _clean_speaker_token(value: object) -> str | None:
    if value is None:
        return None
    tok = str(value).strip()
    low = tok.lower()
    return None if (not tok or low in _GENERIC_SPEAKER_VALUES or tok.isdigit() or _GENERIC_UTT_STEM_RE.match(low)) else tok


def extract_subak_speaker_key(row: Mapping) -> str | None:
    """Deterministically extract a SUBAK.KO speaker identifier from metadata or file_path when trustworthy."""
    for key in ("speaker_id", "speaker", "reader_id", "client_id"):
        if (tok := _clean_speaker_token(row.get(key))) is not None:
            return tok
    ap = _audio_path_from_row(row)
    for raw_path in (row.get("file_path"), row.get("path"), row.get("audio_path"), ap):
        if not raw_path or not (parts := [p for p in str(raw_path).replace("\\", "/").strip().split("/") if p]):
            continue
        for seg in reversed(parts[:-1]):
            if (tok := _clean_speaker_token(seg)) is not None:
                return tok
        stem = Path(parts[-1]).stem
        if stem and not stem.isdigit() and not _GENERIC_UTT_STEM_RE.match(stem):
            cand = _TRAILING_UTT_INDEX_RE.sub("", stem)
            if cand and cand != stem and (tok := _clean_speaker_token(cand)) is not None:
                return tok
    return None


def _wanted_speakers(preferred_bd_speakers: Mapping[str, str] | None) -> set[str]:
    return {str(v).strip().lower() for v in (preferred_bd_speakers or {}).values() if v is not None and str(v).strip()}


def should_decode_subak_row(row: Mapping, *, preferred_bd_speakers: Mapping[str, str] | None = None) -> tuple[bool, str | None]:
    """Fast metadata gate evaluated BEFORE audio decode / YIN extraction."""
    if not is_allowed_subak_row_strict(row):
        return False, None
    spk_key = extract_subak_speaker_key(row)
    wanted = _wanted_speakers(preferred_bd_speakers)
    if wanted and (spk_key is None or spk_key.strip().lower() not in wanted):
        return False, spk_key
    return True, spk_key


def prefilter_subak_metadata_rows(
    rows: Sequence[Mapping], *, preferred_bd_speakers: Mapping[str, str] | None = None,
    min_text_len: int = 8, max_text_len: int = 160, check_text: bool = True,
) -> tuple[list[int], dict]:
    """Pre-filter a SUBAK.KO shard's metadata rows BEFORE decoding audio bytes or running YIN."""
    wanted, kept, kept_by_spk = _wanted_speakers(preferred_bd_speakers), [], Counter()
    yt_ex = spk_skip = txt_flt = has_spk = 0
    for idx, row in enumerate(rows):
        probe = _subak_probe(row, default_id=str(idx))
        if not is_allowed_subak_row_strict(probe):
            yt_ex += 1; continue
        sk = extract_subak_speaker_key(probe)
        if sk is not None:
            has_spk += 1
        if wanted and (sk is None or sk.strip().lower() not in wanted):
            spk_skip += 1; continue
        if check_text:
            text = str(row.get("transcription") or row.get("text") or "").strip()
            if not text or not (int(min_text_len) <= len(text) <= int(max_text_len)):
                txt_flt += 1; continue
        kept.append(idx); kept_by_spk[sk or "unknown"] += 1
    return kept, {"total_rows": len(rows), "rows_with_speaker_key": has_spk, "youtube_excluded": yt_ex, "speaker_skipped": spk_skip, "text_filtered": txt_flt, "kept_rows": len(kept), "kept_by_speaker": dict(kept_by_spk)}


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    return float(sorted_vals[lo] * (1.0 - (pos - lo)) + sorted_vals[hi] * (pos - lo))


def _row_num(row: Mapping, keys: tuple[str, ...], lo: float, hi: float | None = None) -> float | None:
    for k in keys:
        if (val := row.get(k)) is not None:
            try:
                f = float(val)
                if math.isfinite(f) and (f >= lo if hi is None else lo <= f <= hi):
                    return f
            except (TypeError, ValueError):
                pass
    return None


def _row_f0_hz(row: Mapping) -> float | None:
    return _row_num(row, ("median_f0_hz", "f0_hz", "f0_median_hz"), 40.0, 600.0)


def _row_centroid_hz(row: Mapping) -> float | None:
    return _row_num(row, ("spectral_centroid_hz", "centroid_hz"), 10.000001)


def _row_mfcc(row: Mapping) -> list[float]:
    raw = row.get("mfcc")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        try:
            out = [float(x) for x in raw]
            return out if all(math.isfinite(f) for f in out) else []
        except (TypeError, ValueError):
            return []
    return []


def _explicit_gender(row: Mapping) -> str | None:
    raw = str(row.get("gender") or "").strip().lower()
    return "bd_female" if raw in ("female", "f", "bd_female", "woman") else ("bd_male" if raw in ("male", "m", "bd_male", "man") else None)


def _mfcc_within_rms(mfccs: list[list[float]]) -> float:
    dim = min((len(m) for m in mfccs), default=0)
    if not mfccs or dim == 0:
        return 0.0
    means = [sum(m[j] for m in mfccs) / len(mfccs) for j in range(dim)]
    return math.sqrt(sum(sum((m[j] - means[j]) ** 2 for j in range(dim)) / dim for m in mfccs) / len(mfccs))


def _pool_mfcc_rms(items: Sequence[dict]) -> float:
    mfccs = [m for r in items if (m := _row_mfcc(r))]
    return 1.0 if len(mfccs) < 2 or min(len(m) for m in mfccs) == 0 else _mfcc_within_rms(mfccs)


def _cluster_metrics(items: Sequence[dict], pool_mfcc_rms: float) -> dict:
    f0s, scs = sorted(v for r in items if (v := _row_f0_hz(r)) is not None), sorted(v for r in items if (v := _row_centroid_hz(r)) is not None)
    mfccs = [m for r in items if (m := _row_mfcc(r))]
    med_f0 = _quantile(f0s, 0.5) if f0s else None
    f0_iqr = 12.0 * math.log2(max(_quantile(f0s, 0.75), 1.0) / max(_quantile(f0s, 0.25), 1.0)) if len(f0s) >= 2 and med_f0 and med_f0 > 0 else 0.0
    med_sc = _quantile(scs, 0.5) if scs else None
    sc_iqr = math.log2(max(_quantile(scs, 0.75), 1.0) / max(_quantile(scs, 0.25), 1.0)) if len(scs) >= 2 and med_sc and med_sc > 0 else 0.0
    w_rms = _mfcc_within_rms(mfccs)
    mfcc_disp = (w_rms / max(pool_mfcc_rms, 1e-6) if pool_mfcc_rms > 1e-6 else w_rms) if w_rms > 0 else 0.0
    disp = 0.45 * (f0_iqr / 3.0) + 0.25 * (sc_iqr / 0.30) + 0.30 * mfcc_disp
    purity = 1.0 / (1.0 + max(0.0, disp))
    return {"count": len(items), "median_f0_hz": round(med_f0, 2) if med_f0 is not None else None, "f0_iqr_semitones": round(f0_iqr, 3), "median_centroid_hz": round(med_sc, 2) if med_sc is not None else None, "centroid_iqr_octaves": round(sc_iqr, 3), "mfcc_dispersion": round(mfcc_disp, 4), "dispersion": round(disp, 4), "purity_score": round(purity, 4), "quality_score": round(math.log1p(len(items)) * (purity ** 2), 6)}


def _build_standardized_vectors(items: Sequence[dict]) -> list[list[float]]:
    """Build deterministic z-scored acoustic vectors [log_f0_st, log_centroid, *mfcc] for clustering."""
    has_f0, has_sc = all(_row_f0_hz(r) is not None for r in items), all(_row_centroid_hz(r) is not None for r in items)
    mlens = [len(_row_mfcc(r)) for r in items]
    mdim = min(mlens) if mlens and min(mlens) > 0 else 0
    weights = ([2.0] if has_f0 else []) + ([1.2] if has_sc else []) + ([2.0 / math.sqrt(mdim)] * mdim if mdim > 0 else [])
    if not weights:
        return [[0.0] for _ in items]
    raw = [([12.0 * math.log2(max(_row_f0_hz(r) or 160.0, 40.0) / 160.0)] if has_f0 else []) + ([math.log(max(_row_centroid_hz(r) or 1500.0, 50.0) / 1000.0)] if has_sc else []) + (_row_mfcc(r)[:mdim] if mdim > 0 else []) for r in items]
    dim, n = len(weights), len(raw)
    means = [sum(v[j] for v in raw) / n for j in range(dim)]
    stds = [max(math.sqrt(sum((v[j] - means[j]) ** 2 for v in raw) / n), 1e-3) for j in range(dim)]
    return [[weights[j] * (v[j] - means[j]) / stds[j] for j in range(dim)] for v in raw]


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _deterministic_kmeans(vecs: Sequence[list[float]], k: int, max_iter: int = 25) -> list[int]:
    """100% deterministic farthest-point-seeded k-means in pure Python."""
    n = len(vecs)
    if k <= 1 or n <= 1:
        return [0] * n
    k, dim = min(k, n), len(vecs[0])
    gmean = [sum(v[j] for v in vecs) / n for j in range(dim)]
    first = min(range(n), key=lambda i: (_sq_dist(vecs[i], gmean), i))
    chosen, min_d = [first], [_sq_dist(vecs[i], vecs[first]) for i in range(n)]
    for _ in range(1, k):
        nxt = max(range(n), key=lambda i: (min_d[i], -i))
        chosen.append(nxt)
        for i in range(n):
            min_d[i] = min(min_d[i], _sq_dist(vecs[i], vecs[nxt]))
    centers, labels = [list(vecs[i]) for i in chosen], [0] * n
    for _ in range(max_iter):
        changed = False
        for i, v in enumerate(vecs):
            if labels[i] != (bc := min(range(k), key=lambda c: (_sq_dist(v, centers[c]), c))):
                labels[i], changed = bc, True
        if not changed:
            break
        sums, counts = [[0.0] * dim for _ in range(k)], [0] * k
        for lbl, v in zip(labels, vecs):
            counts[lbl] += 1
            for j in range(dim):
                sums[lbl][j] += v[j]
        for c in range(k):
            if counts[c] > 0:
                centers[c] = [sums[c][j] / counts[c] for j in range(dim)]
    return labels


def _trim_cluster_outliers(items: Sequence[dict], vecs: Sequence[list[float]], *, min_keep: int, mad_scale: float = 2.8) -> list[dict]:
    """Prune far boundary stragglers (> median + 2.8*MAD from centroid) while keeping >= min_keep clips."""
    if len(items) <= max(min_keep, 6):
        return list(items)
    dim = len(vecs[0])
    center = [sum(v[j] for v in vecs) / len(vecs) for j in range(dim)]
    dists = [math.sqrt(_sq_dist(v, center)) for v in vecs]
    med = _quantile(sorted(dists), 0.5)
    mad = _quantile(sorted(abs(d - med) for d in dists), 0.5)
    if mad < 1e-6:
        return list(items)
    thresh = med + mad_scale * (1.4826 * mad)
    kept = [i for i, d in enumerate(dists) if d <= thresh]
    if len(kept) < min_keep:
        kept = sorted(sorted(range(len(items)), key=lambda i: (dists[i], i))[:min_keep])
    return [items[i] for i in kept]


def _select_best_gender_cluster(
    gender_voice: str, pool: Sequence[dict], *, min_bd_clips: int, max_f0_iqr_semitones: float, max_mfcc_dispersion: float,
    n_acoustic_clusters: int, max_clips_per_voice: int | None, allow_acoustic_fallback: bool, target_bd_clips: int = 0, preferred_speaker_key: str | None = None,
) -> tuple[list[dict], dict]:
    if not pool:
        return [], {"selection_mode": "empty", "speaker_key": None, "count": 0, "candidate_pool": 0, "meets_min_bd_clips": False, "median_f0_hz": None, "f0_iqr_semitones": None, "median_centroid_hz": None, "mfcc_dispersion": None, "purity_score": 0.0, "candidates_evaluated": 0}
    ordered = sorted(pool, key=lambda r: (_row_f0_hz(r) or 0.0, _row_centroid_hz(r) or 0.0, str(r.get("id") or r.get("file_path") or r.get("path") or r.get("text") or "")))
    pool_rms = _pool_mfcc_rms(ordered)
    meta_groups: dict[str, list[dict]] = defaultdict(list)
    for r in ordered:
        if (sk := extract_subak_speaker_key(r)) is not None:
            meta_groups[sk].append(r)
    pref_norm = preferred_speaker_key.strip().lower() if isinstance(preferred_speaker_key, str) and preferred_speaker_key.strip() else None

    def _cap_and_return(rows: list[dict], mode: str, sk: str, cands_eval: int, tag: str):
        if max_clips_per_voice is not None and len(rows) > max_clips_per_voice:
            rows = rows[:max_clips_per_voice]
        m = _cluster_metrics(rows, pool_rms)
        ann = [{**r, "voice_id": gender_voice, "bd_cluster_id": tag} for r in rows]
        return ann, {"selection_mode": mode, "speaker_key": sk, "candidate_pool": len(ordered), "meets_min_bd_clips": len(ann) >= min_bd_clips, "candidates_evaluated": cands_eval, **m}

    meta_cands = []
    for sk in sorted(meta_groups):
        grp, m = meta_groups[sk], _cluster_metrics(meta_groups[sk], pool_rms)
        if len(grp) >= min_bd_clips and m["f0_iqr_semitones"] <= max_f0_iqr_semitones and m["mfcc_dispersion"] <= max_mfcc_dispersion:
            pm = int(pref_norm is not None and sk.strip().lower() == pref_norm)
            meta_cands.append(((1, pm, m["quality_score"], m["count"], -m["dispersion"], sk), sk, grp, m))
    if meta_cands:
        meta_cands.sort(key=lambda x: x[0], reverse=True)
        if target_bd_clips > 0:
            picked, keys = [], []
            for _, sk, grp, _ in meta_cands:
                picked.extend(grp); keys.append(sk)
                if len(picked) >= target_bd_clips:
                    break
            best_sk, best_rows = "+".join(keys), picked
        else:
            _, best_sk, best_rows, _ = meta_cands[0]
        return _cap_and_return(best_rows, "metadata_multi" if target_bd_clips > 0 else "metadata", best_sk, len(meta_groups), f"meta:{best_sk}")

    if not allow_acoustic_fallback:
        if meta_groups:
            bsk = max(sorted(meta_groups), key=lambda k: (len(meta_groups[k]), k))
            return _cap_and_return(meta_groups[bsk], "metadata", bsk, len(meta_groups), f"meta:{bsk}")
        return _cap_and_return(ordered, "pool_fallback", "all", 1, "pool:all")

    vecs = _build_standardized_vectors(ordered)
    k_max = min(max(1, int(n_acoustic_clusters)), max(1, len(ordered) // 5))
    cands, n_eval = [], 0
    for k in range(1, k_max + 1):
        buckets: dict[int, list[int]] = defaultdict(list)
        for idx, lbl in enumerate(_deterministic_kmeans(vecs, k)):
            buckets[lbl].append(idx)
        for cid in sorted(buckets):
            if not (idxs := buckets[cid]):
                continue
            n_eval += 1
            trimmed = _trim_cluster_outliers([ordered[i] for i in idxs], [vecs[i] for i in idxs], min_keep=min(min_bd_clips, len(idxs)))
            m = _cluster_metrics(trimmed, pool_rms)
            tight = int(m["f0_iqr_semitones"] <= max_f0_iqr_semitones and m["mfcc_dispersion"] <= max_mfcc_dispersion)
            cands.append(((int(len(trimmed) >= min_bd_clips), tight, 0, m["quality_score"], m["count"], -m["dispersion"], -k, -cid), f"acoustic_k{k}_c{cid}", trimmed))
    for sk in sorted(meta_groups):
        grp = meta_groups[sk]
        m = _cluster_metrics(grp, pool_rms)
        tight = int(m["f0_iqr_semitones"] <= max_f0_iqr_semitones and m["mfcc_dispersion"] <= max_mfcc_dispersion)
        pm = int(pref_norm is not None and sk.strip().lower() == pref_norm)
        cands.append(((int(len(grp) >= min_bd_clips), tight, pm, m["quality_score"], m["count"], -m["dispersion"], 0, 0), f"meta:{sk}", grp))
    cands.sort(key=lambda x: x[0], reverse=True)
    _, best_tag, best_rows = cands[0]
    is_meta = best_tag.startswith("meta:")
    return _cap_and_return(best_rows, "metadata" if is_meta else "acoustic_cluster", best_tag.split(":", 1)[1] if is_meta else best_tag, n_eval, best_tag)


def select_dominant_subak_speakers(
    rows: Sequence[Mapping], *, min_bd_clips: int = 120, female_f0_min_hz: float = 170.0, male_f0_max_hz: float = 158.0,
    f0_boundary_hz: float = 168.0, max_f0_iqr_semitones: float = 4.5, max_mfcc_dispersion: float = 1.65,
    n_acoustic_clusters: int = 8, max_clips_per_voice: int | None = None, allow_acoustic_fallback: bool = True,
    target_bd_clips: int = 0, preferred_bd_speakers: Mapping[str, str] | None = None,
) -> dict:
    """Select the single cleanest, largest, most consistent female and male studio speakers from SUBAK.KO."""
    eligible, yt_excluded = [], 0
    for r in rows:
        rd = dict(r)
        if not is_allowed_subak_row_strict(rd):
            yt_excluded += 1
        else:
            eligible.append(rd)
    fem_s, mal_s, fem_soft, mal_soft = [], [], [], []
    for r in eligible:
        f0, eg = _row_f0_hz(r), _explicit_gender(r)
        if f0 is not None:
            if f0 >= female_f0_min_hz and eg != "bd_male":
                fem_s.append(r)
            if f0 <= male_f0_max_hz and eg != "bd_female":
                mal_s.append(r)
            if (f0 >= f0_boundary_hz and eg != "bd_male") or (eg == "bd_female" and f0 >= male_f0_max_hz):
                fem_soft.append(r)
            elif (f0 < f0_boundary_hz and eg != "bd_female") or (eg == "bd_male" and f0 <= female_f0_min_hz):
                mal_soft.append(r)
        elif eg == "bd_female":
            fem_s.append(r); fem_soft.append(r)
        elif eg == "bd_male":
            mal_s.append(r); mal_soft.append(r)
    fem_pool = fem_s if len(fem_s) >= min_bd_clips else fem_soft
    mal_pool = mal_s if len(mal_s) >= min_bd_clips else mal_soft
    kw = dict(min_bd_clips=min_bd_clips, max_f0_iqr_semitones=max_f0_iqr_semitones, max_mfcc_dispersion=max_mfcc_dispersion,
              n_acoustic_clusters=n_acoustic_clusters, max_clips_per_voice=max_clips_per_voice,
              allow_acoustic_fallback=allow_acoustic_fallback, target_bd_clips=target_bd_clips)
    fem_rows, fem_sum = _select_best_gender_cluster("bd_female", fem_pool, preferred_speaker_key=(preferred_bd_speakers or {}).get("bd_female"), **kw)
    mal_rows, mal_sum = _select_best_gender_cluster("bd_male", mal_pool, preferred_speaker_key=(preferred_bd_speakers or {}).get("bd_male"), **kw)
    return {"bd_female": fem_rows, "bd_male": mal_rows, "summary": {"input_rows": len(rows), "youtube_excluded": yt_excluded, "eligible_studio_rows": len(eligible), "min_bd_clips": int(min_bd_clips), "bd_female": fem_sum, "bd_male": mal_sum}}


def _text_hash_split(norm_text: str, val_permille: int, test_permille: int) -> str:
    b = int(hashlib.sha256(norm_text.encode("utf-8")).hexdigest()[:8], 16) % 1000
    return "validation" if b < val_permille else ("test" if b < val_permille + test_permille else "train")


def split_multi_locale_leakage_free(
    bn_in_rows: Sequence[Mapping], bn_bd_rows: Sequence[Mapping], *, in_val_permille: int = 40, in_test_permille: int = 40,
    bd_val_permille: int | None = None, bd_test_permille: int | None = None, blocklist_path: Path | None = DEFAULT_BLOCKLIST, verify_provenance: bool = True,
) -> tuple[dict[str, list[dict]], dict]:
    """Deterministically split clean-room bn-IN + pure-speaker bn-BD with zero train/val/test/blocklist leakage."""
    if verify_provenance:
        for cid in CLEAN_ROOM_CORPORA:
            assert_registered_source(cid)
    bd_by_v = Counter(str(r.get("voice_id") or "") for r in bn_bd_rows)
    min_bd = min((c for c in bd_by_v.values() if c > 0), default=0)
    if bd_val_permille is None:
        bd_val_permille = max(50, min(120, int(round(1000.0 * 65.0 / max(min_bd, 1))))) if min_bd else 60
    if bd_test_permille is None:
        bd_test_permille = max(60, min(140, int(round(1000.0 * 75.0 / max(min_bd, 1))))) if min_bd else 70

    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    seen_ids, yt_drop = set(), 0
    for loc, srows, vp, tp in (("bn-IN", bn_in_rows, in_val_permille, in_test_permille), ("bn-BD", bn_bd_rows, bd_val_permille, bd_test_permille)):
        for r in srows:
            rd = dict(r)
            if loc == "bn-BD" and not is_allowed_subak_row_strict(rd):
                yt_drop += 1; continue
            txt, rid = str(rd.get("text") or "").strip(), str(rd.get("id") or "").strip()
            if not txt or not rid or rid in seen_ids:
                continue
            seen_ids.add(rid)
            sp = _text_hash_split(normalize_bangla(txt), vp, tp)
            rd["split"] = sp; rd.setdefault("locale", loc); splits[sp].append(rd)

    test_c, test_ids = {canon_text(r["text"]) for r in splits["test"]}, {r["id"] for r in splits["test"]}
    splits["validation"] = [r for r in splits["validation"] if r["id"] not in test_ids and canon_text(r["text"]) not in test_c]
    splits["validation"], val_scrub = filter_leaked_train_rows(splits["validation"], splits["test"], blocklist_path=None)
    heldout = splits["validation"] + splits["test"]
    held_ids = {r["id"] for r in heldout}
    splits["train"], train_scrub = filter_leaked_train_rows([r for r in splits["train"] if r["id"] not in held_ids], heldout, blocklist_path=blocklist_path)
    views = {sp: [{"id": r["id"], "text": r["text"], "source": r.get("origin", r.get("locale", sp))} for r in rows] for sp, rows in splits.items()}
    leak_tr = assert_zero_leakage(views["train"], views["validation"] + views["test"], blocklist_path=blocklist_path)
    leak_vt = assert_zero_leakage(views["validation"], views["test"], blocklist_path=None)
    id_sets = {sp: {r["id"] for r in rows} for sp, rows in splits.items()}
    txt_sets = {sp: {canon_text(r["text"]) for r in rows} for sp, rows in splits.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if id_sets[a] & id_sets[b]:
            raise AssertionError(f"ID overlap between {a} and {b}")
        if txt_sets[a] & txt_sets[b]:
            raise AssertionError(f"Canonical text overlap between {a} and {b}")
    return splits, {
        "status": "CLEAN", "violations": int(leak_tr["violations"]) + int(leak_vt["violations"]), "youtube_excluded": yt_drop,
        "train_scrub": train_scrub, "validation_scrub": val_scrub, "blocklist_hashes": leak_tr["blocklist_hashes"],
        "bd_val_permille": bd_val_permille, "bd_test_permille": bd_test_permille,
        "counts": {sp: dict(Counter(r.get("voice_id", "unknown") for r in rows)) for sp, rows in splits.items()},
    }


def cosine_learning_rate(local_step: int, total_steps: int, base_lr: float, min_lr: float = 1e-5, warmup_steps: int = 500) -> float:
    """Linear warmup followed by smooth cosine annealing to min_lr."""
    return cosine_lr_with_warmup(local_step, total_steps, base_lr, min_lr=min_lr, warmup_steps=warmup_steps)


def decoupled_teacher_probability(local_step: int, *, teacher_start: float = 1.0, teacher_hold: int = 2000, teacher_ramp: int = 4000, teacher_final: float = 0.0) -> float:
    """Prosody teacher-forcing annealing strictly decoupled from GAN onset."""
    s = max(0, int(local_step))
    if s < teacher_hold:
        return float(teacher_start)
    return float(teacher_final) if teacher_ramp <= 0 else float(teacher_start + (teacher_final - teacher_start) * min(1.0, float(s - teacher_hold) / float(teacher_ramp)))


def decoupled_gan_ramp(local_step: int, *, gan_start: int, gan_ramp: int) -> float:
    """Linear adversarial weight ramp starting strictly at local_step >= gan_start."""
    return 0.0 if local_step < gan_start else min(1.0, float(local_step - gan_start + 1) / float(max(gan_ramp, 1)))


def compute_swa_score(val_metrics: Mapping, *, ranking_mode: str = "mean_stft") -> float:
    """Compute Tail SWA checkpoint ranking score (lower is better)."""
    if str(ranking_mode or "mean_stft").strip().lower() == "worst_voice_mel":
        pv = val_metrics.get("per_voice_val_mel")
        if isinstance(pv, Mapping) and pv:
            if vals := [float(v) for v in pv.values() if isinstance(v, (int, float)) and math.isfinite(float(v))]:
                return float(sum(vals) / len(vals) + 0.5 * max(vals))
        mm, xm = val_metrics.get("mean_val_mel"), val_metrics.get("max_voice_val_mel")
        if isinstance(mm, (int, float)) and isinstance(xm, (int, float)) and math.isfinite(float(mm)) and math.isfinite(float(xm)):
            return float(float(mm) + 0.5 * float(xm))
        if isinstance(val_metrics.get("swa_score"), (int, float)):
            return float(val_metrics["swa_score"])
    if isinstance(val_metrics.get("validation_predicted_mel"), (int, float)) and isinstance(val_metrics.get("validation_predicted_stft"), (int, float)):
        return float(val_metrics["validation_predicted_mel"]) + 0.5 * float(val_metrics["validation_predicted_stft"])
    return float(val_metrics["swa_score"]) if isinstance(val_metrics.get("swa_score"), (int, float)) else float("nan")


def select_swa_candidates(val_history: Sequence[Mapping], *, total_steps: int, swa_start_frac: float = 0.75, top_k: int = 4, ranking_mode: str | None = None) -> list[dict]:
    """Select top-K tail validation checkpoints for Stochastic Weight Averaging (lower val score wins)."""
    valid = []
    for rec in val_history:
        d = dict(rec)
        mode = ranking_mode or ("worst_voice_mel" if (isinstance(d.get("per_voice_val_mel"), Mapping) or (isinstance(d.get("mean_val_mel"), (int, float)) and isinstance(d.get("max_voice_val_mel"), (int, float)))) else None)
        if mode is not None and not (ranking_mode is None and isinstance(d.get("swa_score"), (int, float)) and math.isfinite(float(d["swa_score"]))):
            sc = compute_swa_score(d, ranking_mode=mode)
            if not math.isfinite(sc):
                continue
            d["swa_score"] = round(sc, 6)
        elif not (isinstance(d.get("swa_score"), (int, float)) and math.isfinite(float(d["swa_score"]))):
            continue
        valid.append(d)
    if not valid:
        return []
    tail = [r for r in valid if int(r.get("local_step", 0)) >= int(total_steps * swa_start_frac)]
    if not tail:
        half = int(max(int(r.get("local_step", 0)) for r in valid) * 0.5)
        tail = [r for r in valid if int(r.get("local_step", 0)) >= half] or valid
    tail.sort(key=lambda r: (float(r["swa_score"]), int(r.get("local_step", 0))))
    return tail[: max(1, int(top_k))]


def make_voice_v21_configs() -> tuple[Config, Config]:
    """Construct schema v2 (67-sym, 4-speaker bn-IN + bn-BD) Lite and Pro-A SF+ Config objects."""
    kw = dict(schema_version=2, vocab_size=67, speakers=VOICE_SPEAKERS, locales=("bn-IN", "bn-BD", "en-US"),
              speaker_locales=(0, 0, 1, 1), speaker_f0_hz=(210.0, 120.0, 215.0, 125.0), speaker_film_dim=64, num_languages=2)
    return Config(**kw, acoustic_attention=False, pro_mode="none"), Config(**kw, acoustic_attention=True, pro_mode="sf_plus")


def build_voice_v21_plan(
    *, gpu_name: str = "NVIDIA L4", warm_start: bool = False, preset: str | None = None, exp_id: str | None = None,
    min_bd_clips: int | None = None, target_bd_clips: int | None = None, max_subak_train_shards: int | None = None,
    lite_steps: int | None = None, pro_steps: int | None = None, max_minutes: float | None = None,
    lite_max_minutes: float | None = None, pro_max_minutes: float | None = None, max_new_tokens: int | None = None,
    swa_top_k: int | None = None, swa_start_frac: float | None = None, utf8_constrained_decoding: bool = True,
) -> dict:
    """Build deterministic Voice v2.1/v2.2 plan with decoupled prosody/GAN schedules, balanced v2 losses, and gates."""
    pc: dict = {}
    if preset is not None and str(preset).strip():
        pk = str(preset).strip()
        if pk not in VOICE_PRESETS:
            raise ValueError(f"Unknown Voice preset {pk!r}; expected one of {sorted(VOICE_PRESETS)}")
        pc = dict(VOICE_PRESETS[pk])
    r_exp = str(exp_id).strip() if (exp_id is not None and str(exp_id).strip()) else str(pc.get("exp_id", EXPERIMENT_ID))
    r_rev = str(pc.get("revision", VOICE_REVISION))
    r_min_bd = int(min_bd_clips if min_bd_clips is not None else pc.get("min_bd_clips", 250))
    r_tgt_bd = int(target_bd_clips if target_bd_clips is not None else pc.get("target_bd_clips", 0))
    r_shards = int(max_subak_train_shards if max_subak_train_shards is not None else pc.get("max_subak_train_shards", 16))
    r_lsteps, r_psteps = lite_steps if lite_steps is not None else pc.get("lite_steps"), pro_steps if pro_steps is not None else pc.get("pro_steps")
    r_max_new = int(max_new_tokens if max_new_tokens is not None else pc.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
    r_swa_k, r_swa_f = int(swa_top_k if swa_top_k is not None else pc.get("swa_top_k", 4)), float(swa_start_frac if swa_start_frac is not None else pc.get("swa_start_frac", 0.75))
    r_swa_rank = str(pc.get("swa_ranking", "mean_stft"))
    has_mm = max_minutes is not None and max_minutes > 0
    r_tot_m = float(max_minutes) if has_mm else (float(pc["max_minutes"]) if "max_minutes" in pc else None)
    r_lm = float(lite_max_minutes) if lite_max_minutes is not None else (round(float(max_minutes) * (50.0 / 105.0), 1) if has_mm else (float(pc["lite_max_minutes"]) if "lite_max_minutes" in pc else None))
    r_pm = float(pro_max_minutes) if pro_max_minutes is not None else (round(float(max_minutes) - float(r_lm or 0.0), 1) if has_mm else (float(pc["pro_max_minutes"]) if "pro_max_minutes" in pc else None))

    g_up = str(gpu_name or "").upper()
    is_big = any(t in g_up for t in ("A100", "H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
    is_l4 = "L4" in g_up
    is_fast = is_big or is_l4
    cfg_lite, cfg_pro = make_voice_v21_configs()

    def _sched(vk: str, df: int, dt: int, ov: int | None, dm: float, mo: float | None) -> dict:
        steps = int(ov) if ov is not None else (df if is_fast else dt)
        mov = {**dict(pc.get("schedule_overrides") or {}), **dict((pc.get("variant_schedule_overrides") or {}).get(vk) or {})}
        if str(pc.get("preset") or "") in ("exp_voice_006_h100", "exp_voice_007_h100") and not warm_start and not is_big:
            if is_l4:
                if (lite_steps if vk == "lite_v2" else pro_steps) is None:
                    steps = 16000 if vk == "lite_v2" else 15000
                mov.update(batch_frames=min(int(mov.get("batch_frames", 9000)), 9000), gan_start=9500 if vk == "lite_v2" else 9000, gan_ramp=2500, teacher_hold=2000, teacher_ramp=3500)
            else:
                if (lite_steps if vk == "lite_v2" else pro_steps) is None:
                    steps = 9000 if vk == "lite_v2" else 8000
                mov.update(batch_frames=min(int(mov.get("batch_frames", 6000)), 6000), gan_start=5000 if vk == "lite_v2" else 4500, gan_ramp=1800, teacher_hold=1200, teacher_ramp=2200)
        if warm_start:
            blr, mlr, warm, ts, th, tr = 1.5e-4, 1.0e-5, max(100, min(600, steps // 20)), 0.35, max(200, int(steps * 0.08)), max(400, int(steps * 0.20))
            gs, gr = th + tr + max(200, int(steps * 0.07)), max(400, int(steps * 0.18))
        else:
            blr, mlr = float(mov.get("base_lr", 3.0e-4)), float(mov.get("min_lr", 1.5e-5))
            warm = int(mov.get("warmup_steps", max(200, min(1000, steps // 18))))
            ts, th, tr = float(mov.get("teacher_start", 1.0)), int(mov.get("teacher_hold", max(500, int(steps * 0.12)))), int(mov.get("teacher_ramp", max(1000, int(steps * 0.25))))
            gs, gr = int(mov.get("gan_start", th + tr + max(400, int(steps * 0.08)))), int(mov.get("gan_ramp", max(800, int(steps * 0.14))))
        if warm_start or "gan_start" not in mov or (vk == "lite_v2" and lite_steps is not None) or (vk == "pro_a_sf_plus" and pro_steps is not None):
            gs = min(gs, max(1, int(steps * 0.65)))
        else:
            gs = min(gs, max(1, steps - 1))
        if gs <= th + tr:
            th, tr = max(0, int(steps * 0.10)), max(1, int(steps * 0.25))
            gs = th + tr + max(1, int(steps * 0.05))
        return {
            "total_steps": steps, "lr_schedule": "cosine", "base_lr": blr, "min_lr": mlr, "warmup_steps": warm,
            "weight_decay": float(mov.get("weight_decay", 0.01)), "teacher_start": ts, "teacher_hold": th, "teacher_ramp": tr,
            "teacher_final": 0.0, "teacher_end_step": th + tr, "gan_start": gs, "gan_ramp": gr, "decoupled_gap_steps": gs - (th + tr),
            "gan_ratio": float(mov.get("gan_ratio", 0.7)), "feature_matching": 30.0, "gan_scale_max": 2000.0, "crop_samples": 8192,
            "crops": 2, "batch_frames": int(mov.get("batch_frames", 9000)), "max_batch": 32, "grad_clip": float(mov.get("grad_clip", 10.0)),
            "save_every": int(mov.get("save_every", max(200, min(1500, steps // 10)))), "keep_every": max(500, min(4000, steps // 4)),
            "log_every": 100, "max_minutes": float(mo if mo is not None else dm), "swa_start_frac": r_swa_f,
            "swa_top_k": r_swa_k, "swa_ranking": r_swa_rank, "speaker_balanced": True,
        }

    lite_sc = _sched("lite_v2", 12000 if warm_start else 24000, 8000 if warm_start else 14000, r_lsteps, 55.0 if warm_start else (75.0 if is_fast else 65.0), r_lm)
    pro_sc = _sched("pro_a_sf_plus", 10000 if warm_start else 20000, 7000 if warm_start else 12000, r_psteps, 50.0 if warm_start else (65.0 if is_fast else 55.0), r_pm)
    losses = {"nasal_loss_weight": 1.0, "nasal_band_multiplier": 6.0, "flap_loss_weight": 1.2, "flap_band_multiplier": 6.0, "margin_loss_weight": 0.10, "articulatory_margin": 9.0, "minimal_pairs": [list(p) for p in DEFAULT_V21_MINIMAL_PAIRS]}
    if isinstance(pc.get("losses"), Mapping):
        losses.update(dict(pc["losses"]))
    return {
        "experiment_id": r_exp, "preset": pc.get("preset"), "family": "voice_v2", "revision": r_rev, "gpu": gpu_name,
        "warm_start_mode": "voice_v2_checkpoint" if warm_start else "step0_transplant", "corpora": list(CLEAN_ROOM_CORPORA),
        "exclude_subak_youtube": True, "max_subak_train_shards": r_shards, "pure_bd_speaker_selection": r_tgt_bd == 0,
        "single_speaker_bd_mode": r_tgt_bd == 0, "target_bd_clips": r_tgt_bd,
        "preferred_bd_speakers": dict(pc.get("preferred_bd_speakers") or _PREF_BD),
        "metadata_prefilter_bd_speakers": bool(pc.get("metadata_prefilter_bd_speakers", False) and r_tgt_bd == 0),
        "min_bd_clips": r_min_bd, "max_minutes": round(r_tot_m if r_tot_m is not None else (lite_sc["max_minutes"] + pro_sc["max_minutes"]), 2),
        "speaker_balanced_oversampling": True, "swa_ranking": r_swa_rank, "eval_max_new_tokens": r_max_new,
        "utf8_constrained_decoding": bool(pc.get("utf8_constrained_decoding", utf8_constrained_decoding)),
        "dual_asr_judges": ["bangla-speech-processing/BanglaASR", "openai/whisper-large-v3-turbo"],
        "safe_int8": {"per_channel": True, "deduplicate_constants": True, "fp32_protected_keywords": list(_DSP_KEYWORDS)},
        "losses": losses,
        "variants": {
            "lite_v2": {"config": cfg_lite.to_dict(), "schedule": lite_sc, "max_parameters": 5_000_000, "max_onnx_mb": DEFAULT_LITE_MAX_MB},
            "pro_a_sf_plus": {"config": cfg_pro.to_dict(), "schedule": pro_sc, "max_parameters": 6_000_000, "max_onnx_mb": DEFAULT_PRO_MAX_MB},
        },
        "gates": {
            "max_lite_safe_int8_mb": DEFAULT_LITE_MAX_MB, "max_pro_safe_int8_mb": DEFAULT_PRO_MAX_MB,
            "max_delta_per_int8_pct": DEFAULT_MAX_DELTA_PER_PCT, "max_utf8_replacement_chars": 0,
            "min_excluded_dsp_nodes": DEFAULT_MIN_DSP_NODES, "zero_conv_integer": True, "zero_leakage": True, "min_eval_max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        },
    }


def gpt2_bytes_to_unicode() -> dict[int, str]:
    """Return exact GPT-2 / Whisper byte-level BPE byte -> printable-char table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + len(cs) - 188)
    return dict(zip(bs, map(chr, cs)))


def gpt2_unicode_to_bytes() -> dict[str, int]:
    """Inverse GPT-2 / Whisper byte-level BPE char -> raw byte table."""
    return {v: k for k, v in gpt2_bytes_to_unicode().items()}


def utf8_advance_state(state: int, data: bytes) -> int | None:
    """Exact RFC 3629 UTF-8 byte-state machine (states 0..7); returns None on any invalid UTF-8 byte."""
    s = int(state)
    for b in data:
        if not (0 <= s < 8) or (s := next((ns for lo, hi, ns in _UTF8_TRANSITIONS[s] if lo <= b <= hi), None)) is None:
            return None
    return s


def utf8_tail_state_from_token_history(token_ids: Sequence[int], token_bytes_by_id: Sequence[bytes | None], special_token_ids: set[int]) -> int:
    """Compute exact pending UTF-8 byte state (0..7) in O(1) from the last <=4 non-special bytes of a sequence."""
    chunks, acc, n = [], 0, len(token_bytes_by_id)
    for tid_r in reversed(token_ids):
        tid = int(tid_r)
        if tid in special_token_ids or tid < 0 or tid >= n or (tb := token_bytes_by_id[tid]) is None:
            break
        if tb:
            chunks.append(tb); acc += len(tb)
            if acc >= 4:
                break
    if not chunks:
        return 0
    tail = b"".join(reversed(chunks))
    i = len(tail) - 1
    while i >= 0 and (0x80 <= tail[i] <= 0xBF):
        i -= 1
    return 0 if i < 0 or (st := utf8_advance_state(0, tail[i:])) is None else st


def build_utf8_token_transition_table(token_bytes_by_id: Sequence[bytes | None], special_token_ids: set[int]) -> dict:
    """Precompute valid UTF-8 token transition sets indexed by (state in 0..7, remaining_budget_tier in 0..3)."""
    vocab_n, allowed = len(token_bytes_by_id), [[[] for _ in range(8)] for _ in range(4)]
    for tid in range(vocab_n):
        if tid in special_token_ids:
            for rem in range(4):
                allowed[rem][0].append(tid)
        elif (tb := token_bytes_by_id[tid]) is not None:
            for st in range(8):
                if (nxt := utf8_advance_state(st, tb)) is not None:
                    for rem in range(_UTF8_STATE_MIN_BYTES[nxt], 4):
                        allowed[rem][st].append(tid)
    return {"vocab_size": vocab_n, "token_bytes_by_id": list(token_bytes_by_id), "special_token_ids": set(special_token_ids), "allowed_by_rem": allowed}


def apply_utf8_logit_mask_pure(token_history: Sequence[int], logits: Sequence[float], table: Mapping, *, remaining_after_step: int = 3) -> list[float]:
    """Pure-Python UTF-8 byte-valid logit mask (mirrors runtime GPU LogitsProcessor for unit testing)."""
    st = utf8_tail_state_from_token_history(token_history, table["token_bytes_by_id"], table["special_token_ids"])
    allowed = set(table["allowed_by_rem"][max(0, min(3, int(remaining_after_step)))][st])
    return [float(v) for v in logits] if not allowed else [float(v) if i in allowed else float("-inf") for i, v in enumerate(logits)]


def detect_whisper_repetition_loop(text: str) -> bool:
    """Detect degenerate Whisper/BanglaASR Bengali repetition loops (repeated virama or syllable loops)."""
    s = str(text or "").strip()
    return len(s) >= 12 and bool(_WHISPER_SINGLE_CHAR_RUN_RE.search(s) or _WHISPER_REPETITION_LOOP_RE.search(s))


def extract_whisper_tokenizer_bytes(tokenizer, *, vocab_size: int | None = None, extra_special_ids: Sequence[int] = ()) -> tuple[list[bytes | None], set[int]]:
    """Extract raw UTF-8 byte strings for every Whisper/GPT-2 byte-BPE token ID without modifying tokenizer behavior."""
    u2b = gpt2_unicode_to_bytes()
    tok_len = len(tokenizer) if hasattr(tokenizer, "__len__") else int(getattr(tokenizer, "vocab_size", 0))
    n = max(tok_len, int(vocab_size or 0))
    special = {int(x) for x in getattr(tokenizer, "all_special_ids", ()) if x is not None and int(x) >= 0}
    special.update(v for a in ("eos_token_id", "bos_token_id", "pad_token_id", "unk_token_id") if isinstance(v := getattr(tokenizer, a, None), int) and v >= 0)
    special.update(int(x) for x in extra_special_ids if x is not None and int(x) >= 0)
    tbytes: list[bytes | None] = [None] * n
    for tid in range(min(tok_len, n)):
        if tid in special or not isinstance(tok := tokenizer.convert_ids_to_tokens(tid), str):
            continue
        if tok.startswith("<|") and tok.endswith("|>"):
            special.add(tid)
        else:
            tbytes[tid] = bytes(u2b[ch] for ch in tok) if all(ch in u2b for ch in tok) else tok.encode("utf-8", errors="ignore")
    return tbytes, special


def _build_whisper_utf8_logits_processor(tokenizer, *, vocab_size: int, max_new_tokens: int, max_target_positions: int = 448, extra_special_ids: Sequence[int] = (), device: str = "cuda"):
    import torch
    from transformers import LogitsProcessor

    tb, sp = extract_whisper_tokenizer_bytes(tokenizer, vocab_size=vocab_size, extra_special_ids=extra_special_ids)
    table = build_utf8_token_transition_table(tb, sp)
    masks = torch.zeros((4, 8, int(vocab_size)), dtype=torch.bool, device=device)
    for rem in range(4):
        for st in range(8):
            if (ids := table["allowed_by_rem"][rem][st]):
                masks[rem, st, torch.tensor(ids, dtype=torch.long, device=device)] = True

    class _Utf8Proc(LogitsProcessor):
        def __init__(self) -> None:
            self._tb, self._sp, self._masks = table["token_bytes_by_id"], table["special_token_ids"], masks
            self._mnt, self._mtp, self._pl, self._last = int(max_new_tokens), int(max_target_positions), None, None

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            sl = int(input_ids.shape[1])
            if self._pl is None or self._last is None or sl <= self._last:
                self._pl = sl
            self._last = sl
            rt = max(0, min(3, min((self._mnt - 1) - max(0, sl - self._pl), (self._mtp - 1) - sl)))
            mdev, vdim = (self._masks if self._masks.device == scores.device else self._masks.to(scores.device)), int(scores.shape[-1])
            for b, row in enumerate(input_ids[:, -4:].detach().cpu().tolist()):
                rm = mdev[rt, utf8_tail_state_from_token_history(row, self._tb, self._sp)]
                if rm.shape[0] > vdim:
                    rm = rm[:vdim]
                elif rm.shape[0] < vdim:
                    pad = torch.zeros(vdim, dtype=torch.bool, device=scores.device); pad[: rm.shape[0]] = rm; rm = pad
                if bool(rm.any().item()):
                    scores[b] = scores[b].masked_fill(~rm, float("-inf"))
            return scores

    return _Utf8Proc()


def _transcribe_batch_utf8_safe(judge, waves_24k: list, *, batch_size: int = 16, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, utf8_constrained: bool = True, **gen_kwargs) -> tuple[list[str], dict]:
    """Decode waves through BanglaASR/Whisper with UTF-8-valid byte-BPE logit constraints and repetition-loop beam retry."""
    max_pos = int(getattr(getattr(getattr(judge, "model", None), "config", None), "max_target_positions", 448) or 448)
    safe_mnt = max(1, min(int(max_new_tokens), max(1, max_pos - 4)))
    if not utf8_constrained:
        return judge.transcribe_batch(waves_24k, batch_size=batch_size, max_new_tokens=safe_mnt, **gen_kwargs), {"utf8_constrained_decoding": False, "safe_max_new_tokens": safe_mnt, "repetition_loop_retries": 0}
    from transformers import LogitsProcessorList

    cfg_m = judge.model.config
    vs = int(getattr(cfg_m, "vocab_size", len(judge.processor.tokenizer)))
    esp = [v for a in ("eos_token_id", "pad_token_id", "decoder_start_token_id") if isinstance(v := getattr(cfg_m, a, None), int)]
    sup = getattr(getattr(judge.model, "generation_config", None), "begin_suppress_tokens", None) or ()
    _mk_lp = lambda: _build_whisper_utf8_logits_processor(judge.processor.tokenizer, vocab_size=vs, max_new_tokens=safe_mnt, max_target_positions=max_pos, extra_special_ids=esp, device=str(judge.device))
    hyps = judge.transcribe_batch(waves_24k, batch_size=batch_size, max_new_tokens=safe_mnt, logits_processor=LogitsProcessorList([_mk_lp()]), **gen_kwargs)
    loop_idxs, retries = [i for i, h in enumerate(hyps) if detect_whisper_repetition_loop(h)], 0
    for idx in loop_idxs:
        try:
            rk = {"num_beams": 3, "repetition_penalty": 1.15, "no_repeat_ngram_size": 12, **gen_kwargs}
            if (rh := judge.transcribe_batch([waves_24k[idx]], batch_size=1, max_new_tokens=safe_mnt, logits_processor=LogitsProcessorList([_mk_lp()]), **rk)[0]).strip() and not detect_whisper_repetition_loop(rh):
                hyps[idx] = rh
            retries += 1
        except Exception:
            continue
    return hyps, {"utf8_constrained_decoding": True, "safe_max_new_tokens": safe_mnt, "max_target_positions": max_pos, "repetition_loops_detected": len(loop_idxs), "repetition_loop_retries": retries, "begin_suppress_tokens_count": len(sup) if isinstance(sup, Sequence) else 0}


def _count_replacement_chars_in_eval(eval_block: Mapping) -> int:
    top = int(eval_block["utf8_replacement_chars"]) if isinstance(eval_block.get("utf8_replacement_chars"), int) else 0
    sub_tot = 0
    for key in ("bangla_asr_fp32", "bangla_asr_safe_int8", "whisper_turbo_safe_int8"):
        if isinstance(sub := eval_block.get(key), Mapping):
            se = int(sub["utf8_replacement_chars"]) if isinstance(sub.get("utf8_replacement_chars"), int) else 0
            hits = sum(str(it.get("hyp", "")).count("\ufffd") for it in (sub.get("sample_transcripts") or ()) if isinstance(it, Mapping)) if isinstance(sub.get("sample_transcripts"), Sequence) else 0
            sub_tot += max(se, hits)
    return max(top, sub_tot)


def check_voice_v21_gates(
    report: Mapping, *, max_lite_mb: float = DEFAULT_LITE_MAX_MB, max_pro_mb: float = DEFAULT_PRO_MAX_MB,
    max_delta_per_pct: float = DEFAULT_MAX_DELTA_PER_PCT, min_dsp_nodes: int = DEFAULT_MIN_DSP_NODES,
    min_max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, strict: bool = False,
) -> dict:
    """Fail-closed promotion gate evaluator for Shobdo Voice v2.1 telemetry."""
    lite, pro, ver = report.get("lite_v2") or {}, report.get("pro_a_sf_plus") or {}, report.get("voice_v2_verification") or {}
    le, lq, pe, pq = lite.get("eval") or {}, lite.get("safe_int8") or {}, pro.get("eval") or {}, pro.get("safe_int8") or {}
    lmb = le.get("onnx_safe_int8_mb")
    lmb = round(float(lq["size_bytes"]) / 1e6, 4) if lmb is None and lq.get("size_bytes") is not None else (ver.get("onnx_safe_int8_mb") if lmb is None else lmb)
    ldelta = le.get("delta_per_int8_vs_fp32")
    ldsp = lq.get("excluded_dsp_nodes") if lq.get("excluded_dsp_nodes") is not None else ver.get("excluded_dsp_nodes")
    utf8_repl = max(int(report["utf8_replacement_chars"]) if isinstance(report.get("utf8_replacement_chars"), int) else 0, _count_replacement_chars_in_eval(le) + (_count_replacement_chars_in_eval(pe) if pe else 0))
    conv_n = int(lq.get("conv_integer_nodes", 0)) + int(pq.get("conv_integer_nodes", 0))
    leak_v = int(report["leakage_audit"].get("violations", 0)) if isinstance(report.get("leakage_audit"), Mapping) else 0
    mnt = report.get("eval_max_new_tokens")
    gates = {
        "lite_size_under_10_5mb": bool(lmb is not None and float(lmb) < float(max_lite_mb)),
        "lite_delta_per_le_0_15": bool(ldelta is not None and float(ldelta) <= float(max_delta_per_pct)),
        "utf8_replacement_chars_zero": utf8_repl == 0,
        "lite_dsp_nodes_fp32_ge_6": bool(ldsp is not None and int(ldsp) >= int(min_dsp_nodes)),
        "zero_conv_integer": conv_n == 0, "zero_leakage": leak_v == 0,
        "untruncated_max_new_tokens": True if mnt is None else (int(mnt) >= int(min_max_new_tokens)),
    }
    pmb = pdelta = pdsp = None
    if pro:
        pmb = pe.get("onnx_safe_int8_mb") if pe.get("onnx_safe_int8_mb") is not None else (round(float(pq["size_bytes"]) / 1e6, 4) if pq.get("size_bytes") is not None else None)
        pdelta, pdsp = pe.get("delta_per_int8_vs_fp32"), pq.get("excluded_dsp_nodes")
        gates.update(pro_size_under_14mb=bool(pmb is not None and float(pmb) < float(max_pro_mb)),
                     pro_delta_per_le_0_15=bool(pdelta is not None and float(pdelta) <= float(max_delta_per_pct)),
                     pro_dsp_nodes_fp32_ge_6=bool(pdsp is not None and int(pdsp) >= int(min_dsp_nodes)))
    failures = [k for k, ok in gates.items() if not ok]
    res = {
        "passed": not failures, "gates": gates, "failures": failures,
        "metrics": {
            "lite_onnx_safe_int8_mb": float(lmb) if lmb is not None else None, "lite_delta_per_int8_vs_fp32": float(ldelta) if ldelta is not None else None,
            "lite_excluded_dsp_nodes": int(ldsp) if ldsp is not None else None, "pro_onnx_safe_int8_mb": float(pmb) if pmb is not None else None,
            "pro_delta_per_int8_vs_fp32": float(pdelta) if pdelta is not None else None, "pro_excluded_dsp_nodes": int(pdsp) if pdsp is not None else None,
            "utf8_replacement_chars": utf8_repl, "conv_integer_nodes": conv_n, "leakage_violations": leak_v, "eval_max_new_tokens": int(mnt) if mnt is not None else None,
        },
    }
    if strict and not res["passed"]:
        raise ValueError(f"Voice v2.1 promotion gates failed: {failures} ({json.dumps(res['metrics'])})")
    return res


def _ensure_pkgs() -> None:
    _core_ensure_pkgs(["onnx", "onnxruntime", "soundfile", "datasets", "transformers", "huggingface_hub", "scipy", "pyarrow"], tag="voice-v21")


def _run_py(cmd: list[str], repo_dir: Path) -> None:
    _core_run_py(cmd, repo_dir, tag="voice-v21")


def _mel_to_mfcc13_and_centroid(mel_np, voiced_mask, sample_rate: int = 24000) -> tuple[float, list[float]]:
    """Compute voiced spectral centroid (Hz) and 13-dim MFCC (c1..c13, gain-invariant) from Slaney log-mel."""
    import numpy as np

    vm = mel_np[voiced_mask] if int(voiced_mask.sum()) else mel_np
    nm, step, knee, slope = vm.shape[1], 200.0 / 3.0, 1000.0, math.log(6.4) / 27.0
    pts = np.linspace(0.0, knee / step + math.log((sample_rate / 2.0) / knee) / slope, nm + 2, dtype=np.float64)[1:-1]
    centers = np.where(pts < knee / step, pts * step, knee * np.exp((pts - knee / step) * slope))
    lin = np.exp(np.clip(vm.astype(np.float64), -12.0, 12.0))
    chz = float(np.median((lin @ centers) / np.maximum(lin.sum(axis=1), 1e-8)))
    dct = math.sqrt(2.0 / nm) * np.cos((math.pi / nm) * (np.arange(nm, dtype=np.float64)[None, :] + 0.5) * np.arange(1, 14, dtype=np.float64)[:, None])
    return chz, [round(float(x), 4) for x in (dct @ vm.mean(axis=0).astype(np.float64)).tolist()]


def _accum_prefilter(totals: dict, shard_pf: dict) -> None:
    for k in ("total_rows", "youtube_excluded", "speaker_skipped", "text_filtered", "kept_rows"):
        totals[k] += shard_pf[k]
    for sk, cnt in shard_pf["kept_by_speaker"].items():
        totals["kept_by_speaker"][sk] = totals["kept_by_speaker"].get(sk, 0) + cnt


def _load_subak_shard_rows(lp: Path, use_pf: bool, preferred_bd_speakers: Mapping[str, str] | None, pf_totals: dict, pq) -> list[tuple[int, dict]]:
    if use_pf:
        snames = pq.read_schema(lp).names
        if "audio" in snames and any(c in snames for c in ("file_path", "path", "speaker_id", "speaker", "reader_id", "client_id", "audio_path")):
            m_rows = pq.read_table(lp, columns=[c for c in snames if c != "audio"]).to_pylist()
            k_idx, spf = prefilter_subak_metadata_rows(m_rows, preferred_bd_speakers=preferred_bd_speakers)
            if spf["rows_with_speaker_key"] > 0 or not m_rows:
                _accum_prefilter(pf_totals, spf)
                if not k_idx:
                    return []
                acol = pq.read_table(lp, columns=["audio"]).column("audio")
                out = [((i, {**m_rows[i], "audio": acol[i].as_py()})) for i in k_idx]
                del acol
                return out
        all_r = pq.read_table(lp).to_pylist()
        k_idx, spf = prefilter_subak_metadata_rows(all_r, preferred_bd_speakers=preferred_bd_speakers)
        _accum_prefilter(pf_totals, spf)
        return [(i, all_r[i]) for i in k_idx]
    return list(enumerate(pq.read_table(lp).to_pylist()))


def ingest_clean_v21_corpus(
    cfg: Config, work_dir: Path, *, min_bd_clips: int = 250, target_bd_clips: int = 0, max_subak_train_shards: int = 16,
    max_bd_clips_per_voice: int = 2400, preferred_bd_speakers: Mapping[str, str] | None = None, metadata_prefilter: bool = False, device: str = "cuda",
) -> tuple[Path, dict, dict, dict]:
    """Ingest clean-room IndicTTS (bn-IN) + pure-speaker SUBAK.KO studio (bn-BD, excl. YT) with zero leakage."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    import numpy as np, pyarrow as pa, pyarrow.parquet as pq, soundfile as sf
    from scipy.signal import resample_poly
    from shobdo_voice.journal import atomic_jsonl
    from shobdo_voice.prepare import TorchFeatureExtractor
    from shobdo_voice.text import phonemize

    for cid in CLEAN_ROOM_CORPORA:
        assert_registered_source(cid)
    raw_dir, audio_dir = work_dir / "raw_corpus", work_dir / "raw_corpus" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    bn_in_rows, subak_cands, seen_ids = [], [], set()

    def _read_wave(aud_bytes: bytes):
        w, sr = sf.read(io.BytesIO(aud_bytes), dtype="float64", always_2d=True)
        w = w.mean(axis=1) if w.shape[1] > 1 else w[:, 0]
        return resample_poly(w, cfg.sample_rate // (g := math.gcd(sr, cfg.sample_rate)), sr // g) if sr != cfg.sample_rate else w

    print("[voice-v21] Downloading SPRINGLab/IndicTTS_Bengali (CC-BY-4.0)...", flush=True)
    ind_dir = Path(snapshot_download("SPRINGLab/IndicTTS_Bengali", repo_type="dataset", allow_patterns=["data/*.parquet"], local_dir=str(work_dir / "indictts_dl")))
    for shard in sorted((ind_dir / "data").glob("*.parquet")):
        tbl = pq.read_table(shard)
        for row in tbl.to_pylist():
            ident, text = str(row.get("utterance_id") or row.get("filename") or row.get("id") or "").strip(), str(row.get("text") or "").strip()
            if not ident or "/" in ident or ident in seen_ids or not text:
                continue
            idl = ident.lower()
            spk = "in_female" if "female" in idl else ("in_male" if "male" in idl else ("in_female" if str(row.get("gender", "")).lower() == "female" else "in_male"))
            try:
                ph = phonemize(normalize_bangla(text), rules="v2", schema=2, normalize=True)
                rec = row.get("audio")
                if ph.unknown or len(ph) > cfg.max_tokens or not isinstance(rec, dict) or not rec.get("bytes"):
                    continue
                w = _read_wave(rec["bytes"])
                pk = float(np.abs(w).max()) if w.size else 0.0
                if pk < 1e-4 or len(w) < 0.6 * cfg.sample_rate or math.ceil(len(w) / cfg.hop) > cfg.max_frames:
                    continue
                w32 = (0.95 * w / pk).astype(np.float32)
            except Exception:
                continue
            uid = f"ind_{ident}"
            if not (dst := audio_dir / f"{uid}.flac").is_file():
                sf.write(dst, w32, cfg.sample_rate, format="FLAC", subtype="PCM_16")
            seen_ids.add(ident)
            bn_in_rows.append({"id": uid, "voice_id": spk, "text": text, "audio": f"audio/{uid}.flac", "origin": "IndicTTS_Bengali", "locale": "bn-IN", "source_license": "CC-BY-4.0"})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    shutil.rmtree(work_dir / "indictts_dl", ignore_errors=True)

    all_tr = [f for f in sorted(f for f in HfApi().list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet")) if "/train-" in f]
    tr_shards = all_tr if int(max_subak_train_shards) <= 0 else all_tr[: int(max_subak_train_shards)]
    use_pf = bool(metadata_prefilter and preferred_bd_speakers and int(target_bd_clips) == 0)
    pf_totals = {"enabled": use_pf, "preferred_bd_speakers": dict(preferred_bd_speakers or {}), "shards_total_available": len(all_tr), "shards_scanned": len(tr_shards), "total_rows": 0, "youtube_excluded": 0, "speaker_skipped": 0, "text_filtered": 0, "kept_rows": 0, "kept_by_speaker": {}}
    print(f"[voice-v21] Scanning SUST-CSE-Speech/SUBAK.KO studio shards ({len(tr_shards)}/{len(all_tr)}, prefilter={use_pf}, preferred={dict(preferred_bd_speakers or {})})...", flush=True)
    f0_ext = TorchFeatureExtractor(cfg, device=device)
    cand_dir, tmp_dir = work_dir / "subak_cand_audio", work_dir / "_subak_tmp"
    cand_dir.mkdir(parents=True, exist_ok=True); tmp_dir.mkdir(parents=True, exist_ok=True)
    for rel in tr_shards:
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(tmp_dir)))
        rows_dec = _load_subak_shard_rows(lp, use_pf, preferred_bd_speakers, pf_totals, pq)
        for idx, row in rows_dec:
            mp, text, rec = _subak_probe(row, default_id=str(idx)), str(row.get("transcription") or row.get("text") or "").strip(), row.get("audio")
            ap = rec.get("path", "") if isinstance(rec, dict) else ""
            if not is_allowed_subak_row_strict(mp) or not (8 <= len(text) <= 160) or not isinstance(rec, dict) or not rec.get("bytes"):
                continue
            norm = normalize_bangla(text)
            try:
                ph = phonemize(norm, rules="v2", schema=2, normalize=True)
                if ph.unknown or len(ph) < 6 or len(ph) > cfg.max_tokens:
                    continue
                w = _read_wave(rec["bytes"])
                dur, pk = len(w) / cfg.sample_rate, float(np.abs(w).max()) if w.size else 0.0
                if pk < 1e-3 or not (1.2 <= dur <= 11.0) or math.ceil(len(w) / cfg.hop) > cfg.max_frames:
                    continue
                w32 = (0.95 * w / pk).astype(np.float32)
                feat = f0_ext.extract(w32)
                pros, mel_np = feat["prosody"].numpy(), feat["mel"].numpy()
                voiced = pros[:, 1] > 0.5
                if int(voiced.sum()) < 25:
                    continue
                med_f0 = float(np.median(cfg.pitch_reference_hz * np.exp(pros[voiced, 0])))
                chz, mfcc13 = _mel_to_mfcc13_and_centroid(mel_np, voiced, cfg.sample_rate)
            except Exception:
                continue
            uid = f"subak_{hashlib.sha256(f'{rel}:{idx}:{norm}'.encode()).hexdigest()[:14]}"
            if uid in seen_ids:
                continue
            seen_ids.add(uid)
            if not (tfl := cand_dir / f"{uid}.flac").is_file():
                sf.write(tfl, w32, cfg.sample_rate, format="FLAC", subtype="PCM_16")
            subak_cands.append({"id": uid, "text": text, "cand_audio": str(tfl), "audio": f"audio/{uid}.flac", "origin": "SUBAK.KO", "locale": "bn-BD", "source_license": "CC-BY-4.0", "file_path": mp["file_path"] or ap, "speaker_id": mp["speaker_id"], "speaker": mp["speaker"], "gender": mp["gender"], "subset": mp["subset"], "source": mp["source"], "median_f0_hz": round(med_f0, 2), "spectral_centroid_hz": round(chz, 2), "mfcc": mfcc13})
        del rows_dec
        try:
            if lp.is_symlink():
                lp.resolve().unlink(missing_ok=True)
            lp.unlink(missing_ok=True)
        except Exception:
            pass
        pa.default_memory_pool().release_unused(); gc.collect()
    shutil.rmtree(tmp_dir, ignore_errors=True); del f0_ext; _clear_cuda()

    sel = select_dominant_subak_speakers(subak_cands, min_bd_clips=min_bd_clips, max_clips_per_voice=max_bd_clips_per_voice, target_bd_clips=target_bd_clips, preferred_bd_speakers=preferred_bd_speakers)
    sel["summary"]["shards_scanned"], sel["summary"]["prefilter"] = len(tr_shards), pf_totals
    print("[voice-v21] Pure-speaker SUBAK.KO selection:", json.dumps(sel["summary"], ensure_ascii=False), flush=True)
    bn_bd_rows = []
    for r in sel["bd_female"] + sel["bd_male"]:
        sf_p, df_p = Path(r["cand_audio"]), audio_dir / f"{r['id']}.flac"
        if sf_p.is_file() and not df_p.is_file():
            shutil.move(str(sf_p), str(df_p))
        bn_bd_rows.append({"id": r["id"], "voice_id": r["voice_id"], "text": r["text"], "audio": f"audio/{r['id']}.flac", "origin": "SUBAK.KO", "locale": "bn-BD", "source_license": "CC-BY-4.0", "bd_cluster_id": r.get("bd_cluster_id")})
    shutil.rmtree(cand_dir, ignore_errors=True); shutil.rmtree(work_dir / "indictts_dl", ignore_errors=True)
    splits, leak_audit = split_multi_locale_leakage_free(bn_in_rows, bn_bd_rows)
    for sp in ("train", "validation", "test"):
        atomic_jsonl(raw_dir / f"{sp}.jsonl", splits[sp])
    csum = {sp: dict(Counter(r["voice_id"] for r in splits[sp])) for sp in ("train", "validation", "test")}
    print("[voice-v21] Clean leakage-free corpus ready:", json.dumps(csum), flush=True)
    return raw_dir, csum, sel["summary"], leak_audit


def _build_v21_training_system(cfg: Config, loss_cfg: Mapping):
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
            self.model, self.mel_head, self.spectral = ShobdoVoice(cfg), nn.Linear(cfg.channels, cfg.n_mels), SpectralLoss(cfg.sample_rate)
            self.nasal_loss = NasalBandLoss(sample_rate=cfg.sample_rate, fft=2048, hop=cfg.hop, nasal_weight=float(loss_cfg.get("nasal_band_multiplier", 6.0)))
            self.flap_loss = FlapTransientLoss(sample_rate=cfg.sample_rate, fft=256, hop=64, flap_weight=float(loss_cfg.get("flap_band_multiplier", 6.0)))
            sm = SYMBOL_TO_ID_V2 if cfg.schema_version == 2 else SYMBOL_TO_ID
            self.margin_loss = ArticulatoryMarginLoss(sm, margin=float(loss_cfg.get("articulatory_margin", 9.0)))
            self.margin_loss.pairs = [(sm[a], sm[b]) for a, b in (loss_cfg.get("minimal_pairs") or DEFAULT_V21_MINIMAL_PAIRS) if a in sm and b in sm]
            self.nasal_w, self.flap_w, self.margin_w = float(loss_cfg.get("nasal_loss_weight", 1.0)), float(loss_cfg.get("flap_loss_weight", 1.2)), float(loss_cfg.get("margin_loss_weight", 0.10))

        def objective(self, batch, teacher_probability: float, weights=WEIGHTS, random_phase: bool = True):
            m, c = self.model, self.model.config
            hidden, tmask = m.encode(batch["tokens"], batch["weight"], batch["token_lengths"], batch["speakers"])
            out, present, pausable = m.duration(hidden, tmask).float(), batch["durations"] > 0, tmask & ~m.phone_tokens[batch["tokens"]]
            frames, fmask, lengths = m.expand(hidden, batch["durations"], tmask, batch["speakers"])
            if not torch.equal(lengths, batch["frame_lengths"]):
                raise ValueError("durations do not sum to the acoustic frame count")
            ph, pred = m.predict_prosody(frames, fmask)
            pred, target, trusted = pred.float(), batch["prosody"], batch["pitch_trusted"]
            sung = fmask * target[..., 1] * trusted; enough = (sung.sum(1) >= 10).float()
            p_std, r_std = masked_std(pred[..., 0], sung), masked_std(target[..., 0], sung)
            teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
            acoustic = m.decode(ph, torch.where(teacher[:, None, None], target, m.hard_prosody(pred.detach())).to(ph.dtype), fmask)
            wave = m.vocoder(acoustic, m.frequency(target[..., 0]), lengths, phase=(2 * math.pi * torch.rand(len(lengths), device=lengths.device) if random_phase else None))
            stft, mel = self.spectral(wave, batch["wave"], lengths * c.hop)
            terms = {
                "duration": masked_mean((out[..., 0] - torch.log1p(batch["durations"].float())).square(), tmask & present),
                "pause": masked_mean(F.binary_cross_entropy_with_logits(out[..., 1], present.float(), reduction="none"), pausable),
                "pitch": masked_mean((pred[..., 0] - target[..., 0]).abs(), fmask * (trusted + 0.1 * (1 - trusted))),
                "pitch_spread": masked_mean((p_std - r_std).abs(), enough),
                "voicing": masked_mean(F.binary_cross_entropy_with_logits(pred[..., 1], target[..., 1], reduction="none"), fmask),
                "energy": masked_mean((pred[..., 2] - target[..., 2]).abs(), fmask),
                "mel_head": masked_mean((self.mel_head(acoustic).float() - (batch["mel"] - c.mel_mean) / c.mel_scale).abs().mean(-1), fmask),
                "stft": stft, "mel": mel,
            }
            loss = sum(weights[k] * v for k, v in terms.items())
            kind = m.sound_kind[batch["tokens"]].gather(1, m.frame_owner(batch["durations"], int(lengths.max())))
            n_l, f_l, m_l = self.nasal_loss(wave, batch["wave"], (kind == 6) & fmask), self.flap_loss(wave, batch["wave"], (kind == 5) & fmask), self.margin_loss(m.tokens.weight)
            terms.update(nasal=n_l, flap=f_l, margin=m_l)
            loss = loss + self.nasal_w * n_l + self.flap_w * f_l + self.margin_w * m_l
            with torch.no_grad():
                pdur = m.predict_durations(hidden, tmask, batch["tokens"]); pf = pdur.sum(1)
                terms.update(
                    base_loss=loss.detach(), teacher_fraction=teacher.float().mean(),
                    pitch_error_semitones=SEMITONES * masked_mean((pred[..., 0] - target[..., 0]).abs(), sung),
                    pitch_spread_ratio=masked_mean(p_std / r_std.clamp_min(1e-3), enough),
                    voicing_accuracy=masked_mean(((pred[..., 1] > 0) == target[..., 1].bool()).float(), fmask),
                    pause_accuracy=masked_mean(((out[..., 1] > 0) == present).float(), pausable),
                    pause_length_ratio=(pdur * pausable).sum() / (batch["durations"] * pausable).sum().clamp_min(1),
                    duration_length_ratio=(pf / lengths).mean(), duration_length_error=((pf - lengths).abs() / lengths).mean(),
                )
            return loss, terms, {"wave": wave, "reconstruction": weights["stft"] * stft + weights["mel"] * mel}

    return V21TrainingSystem()


def _average_model_state_dicts(state_dicts: Sequence[dict]) -> dict:
    import torch
    if not state_dicts:
        raise ValueError("Cannot average an empty list of state_dicts")
    if len(state_dicts) == 1:
        return {k: v.detach().cpu().clone() for k, v in state_dicts[0].items()}
    inv_n, out = 1.0 / float(len(state_dicts)), {}
    for k, ref in state_dicts[0].items():
        if ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float64, device="cpu")
            for sd in state_dicts:
                acc.add_(sd[k].detach().cpu().to(torch.float64))
            out[k] = (acc * inv_n).to(dtype=ref.dtype)
        else:
            out[k] = ref.detach().cpu().clone()
    return out


def _load_warm_start_checkpoint(system, init_path: Path, device: str) -> dict:
    import torch
    from shobdo_voice.train import load_compatible
    st = torch.load(init_path, map_location=device, weights_only=True)
    if "system" in st:
        rep, kind = load_compatible(system, st["system"]), "training_or_transplant"
    elif "model" in st:
        rep, kind = load_compatible(system.model, st["model"]), "inference_pt"
    else:
        raise ValueError(f"Unsupported checkpoint layout in {init_path}; expected 'system' or 'model' key")
    return {"init_path": str(init_path), "init_kind": kind, "origin_step": int(st.get("step", 0)), "load_report": rep}


def _validate_with_per_voice(system, val_ds, val_idx: Sequence[int], device: str, weights: Mapping) -> dict:
    from shobdo_voice.train import validate
    by_v: dict[str, list[int]] = defaultdict(list)
    for i in val_idx:
        by_v[str(val_ds.rows[i]["speaker"])].append(i)
    if not by_v:
        return validate(system, val_ds, val_idx, device, weights)
    wtot, tot_n, pv = defaultdict(float), 0, {}
    for spk in sorted(by_v):
        sm, n = validate(system, val_ds, by_v[spk], device, weights), len(by_v[spk])
        tot_n += n
        for k, v in sm.items():
            wtot[k] += float(v) * n
        if "validation_predicted_mel" in sm:
            pv[spk] = round(float(sm["validation_predicted_mel"]), 6)
    merged = {k: v / max(tot_n, 1) for k, v in wtot.items()}
    if pv:
        vals = list(pv.values())
        merged.update(per_voice_val_mel=pv, mean_val_mel=round(sum(vals) / len(vals), 6), max_voice_val_mel=round(max(vals), 6), worst_voice=max(pv, key=pv.__getitem__))
    return merged


def train_voice_v21_variant(
    variant_name: str, cfg: Config, schedule: Mapping, loss_cfg: Mapping, *, train_manifest: Path, val_manifest: Path,
    output_dir: Path, init_path: Path, max_parameters: int, device: str = "cuda", seed: int = 20261206,
) -> dict:
    """Train a Voice v2.1 variant with decoupled prosody/GAN, cosine LR, boosted v2.1 losses, and Tail SWA."""
    import torch
    from torch import nn
    from shobdo_voice.data import AnnotatedDataset, SpeakerBalancedBucketSampler, collate
    from shobdo_voice.losses import Discriminators, discriminator_loss, generator_gan_loss
    from shobdo_voice.train import WEIGHTS, atomic_save, balanced_indices, check_leakage, crops, export_model

    output_dir.mkdir(parents=True, exist_ok=True); torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    try:
        ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024.0 ** 3)
    except Exception:
        ram_gb = 0.0
    train_ds = AnnotatedDataset(train_manifest, cfg, cache=(ram_gb >= 24.0), voiced_vowels=True)
    val_ds = AnnotatedDataset(val_manifest, cfg, cache=True, voiced_vowels=True)
    check_leakage(train_ds, val_ds)
    if train_ds.annotation != val_ds.annotation:
        raise ValueError("train and validation manifests come from different annotation runs")

    pool, val_idx = list(range(len(train_ds))), balanced_indices(val_ds, min(64, len(val_ds)))
    val_ds.preload(val_idx)
    system, critics = _build_v21_training_system(cfg, loss_cfg).to(device), Discriminators().to(device)
    param_count = sum(p.numel() for p in system.model.parameters())
    if param_count > int(max_parameters):
        raise ValueError(f"{variant_name} parameter budget exceeded: {param_count:,} > {max_parameters:,}")
    warm_info = _load_warm_start_checkpoint(system, init_path, device)
    sc = dict(schedule)
    blr, mlr, warm, tot = float(sc["base_lr"]), float(sc["min_lr"]), int(sc["warmup_steps"]), int(sc["total_steps"])
    ts, th, tr, tf = float(sc["teacher_start"]), int(sc["teacher_hold"]), int(sc["teacher_ramp"]), float(sc["teacher_final"])
    gs, gr, gratio, fm, gs_max = int(sc["gan_start"]), int(sc["gan_ramp"]), float(sc["gan_ratio"]), float(sc["feature_matching"]), float(sc["gan_scale_max"])
    crop_s, n_crops, gclip, save_ev, log_ev, max_s = int(sc["crop_samples"]), int(sc["crops"]), float(sc["grad_clip"]), int(sc["save_every"]), int(sc["log_every"]), float(sc["max_minutes"]) * 60.0
    swa_frac, swa_k, swa_rank = float(sc.get("swa_start_frac", 0.75)), int(sc.get("swa_top_k", 4)), str(sc.get("swa_ranking", "mean_stft"))

    opt = torch.optim.AdamW(system.parameters(), lr=blr, betas=(0.8, 0.99), weight_decay=float(sc.get("weight_decay", 0.01)))
    c_opt = torch.optim.AdamW(critics.parameters(), lr=blr, betas=(0.8, 0.99), weight_decay=0.0)
    sampler = SpeakerBalancedBucketSampler([train_ds.lengths[i] for i in pool], [cfg.speakers.index(train_ds.rows[i]["speaker"]) for i in pool], int(sc["batch_frames"]), int(sc["max_batch"]), seed)
    sigterm = {"flag": False}
    prev_h = signal.signal(signal.SIGTERM, lambda *_: sigterm.__setitem__("flag", True))
    is_cuda, t_start = str(device).startswith("cuda"), time.monotonic()
    wstart, win, wsteps, local_step, origin_step = t_start, defaultdict(float), 0, 0, int(warm_info["origin_step"])
    val_hist, ckpt_states = [], {}
    _core_write_strict_json(output_dir / "config.json", cfg.to_dict(), sanitize=False)
    _core_write_strict_json(output_dir / "v21_schedule.json", {"variant": variant_name, "schedule": sc, "losses": dict(loss_cfg), "warm_start": warm_info}, sanitize=False)
    print(f"[voice-v21:{variant_name}] Starting training: params={param_count:,}, steps={tot}, gan_start={gs}, init={warm_info['init_kind']}@{origin_step}", flush=True)

    system.train()
    try:
        while local_step < tot:
            lr_now = cosine_learning_rate(local_step, tot, blr, mlr, warm)
            for grp in (*opt.param_groups, *c_opt.param_groups):
                grp["lr"] = lr_now
            t_prob = decoupled_teacher_probability(local_step, teacher_start=ts, teacher_hold=th, teacher_ramp=tr, teacher_final=tf)
            batch = collate([train_ds[pool[i]] for i in sampler.next()], device)
            opt.zero_grad(set_to_none=True)
            loss, metrics, aux = system.objective(batch, t_prob, WEIGHTS)
            if local_step >= gs:
                wave = aux["wave"]
                fake, real, idx = crops(wave, batch["wave"], batch["frame_lengths"] * cfg.hop, crop_s, n_crops)
                c_opt.zero_grad(set_to_none=True)
                d_loss = discriminator_loss(critics(real), critics(fake.detach()))
                d_loss.backward(); nn.utils.clip_grad_norm_(critics.parameters(), 10.0, error_if_nonfinite=True); c_opt.step()
                critics.requires_grad_(False)
                try:
                    with torch.no_grad():
                        real_f = critics(real)
                    adv, match = generator_gan_loss(real_f, critics(fake))
                    gan = adv + fm * match
                    rec_g = torch.autograd.grad(aux["reconstruction"], wave, retain_graph=True)[0].gather(1, idx)
                    gan_g = torch.autograd.grad(gan, wave, retain_graph=True)[0].gather(1, idx)
                    scale = (gratio * decoupled_gan_ramp(local_step, gan_start=gs, gan_ramp=gr) * rec_g.norm() / gan_g.norm().clamp_min(1e-12)).clamp(max=gs_max).detach()
                    loss = loss + scale * gan; metrics.update(discriminator=d_loss, adversarial=adv, feature_matching=match, gan_scale=scale)
                    loss.backward()
                finally:
                    critics.requires_grad_(True)
            else:
                loss.backward()

            grad = nn.utils.clip_grad_norm_(system.parameters(), gclip, error_if_nonfinite=True); opt.step()
            lval = float(loss.detach())
            if not math.isfinite(lval):
                raise RuntimeError(f"Non-finite loss at local_step {local_step}: {lval}")
            local_step += 1; wsteps += 1
            for k, v in metrics.items():
                win[k] += float(v.detach())
            win["loss"] += lval; win["grad_norm"] += float(grad); win["frames"] += int(batch["frame_lengths"].sum()); win["utterances"] += len(batch["frame_lengths"])

            elapsed = time.monotonic() - t_start
            stop = elapsed >= max_s or local_step == tot or sigterm["flag"]
            do_save = (local_step % save_ev == 0) or stop or (local_step == gs)
            if (local_step % log_ev == 0) or do_save:
                if is_cuda:
                    torch.cuda.synchronize()
                rec = {k: (v if k in ("frames", "utterances") else v / wsteps) for k, v in win.items()}
                rec.update(local_step=local_step, global_step=origin_step + local_step, elapsed_seconds=round(elapsed, 1), steps_per_second=round(wsteps / max(time.monotonic() - wstart, 1e-9), 2), learning_rate=lr_now, teacher_prob=t_prob)
                if do_save:
                    vm = _validate_with_per_voice(system, val_ds, val_idx, device, WEIGHTS)
                    sws = compute_swa_score(vm, ranking_mode=swa_rank)
                    rec.update(vm); rec["swa_score"], rec["swa_ranking"] = round(sws, 6), swa_rank
                    val_hist.append({"local_step": local_step, "global_step": origin_step + local_step, "swa_score": sws, "swa_ranking": swa_rank, "validation_predicted_mel": float(vm["validation_predicted_mel"]), "validation_predicted_stft": float(vm["validation_predicted_stft"]), "per_voice_val_mel": dict(vm.get("per_voice_val_mel") or {}), "mean_val_mel": vm.get("mean_val_mel"), "max_voice_val_mel": vm.get("max_voice_val_mel"), "worst_voice": vm.get("worst_voice")})
                    ckpt_states[local_step] = {k: v.detach().cpu().clone() for k, v in system.model.state_dict().items()}
                    keep = {c["local_step"] for c in select_swa_candidates(val_hist, total_steps=tot, swa_start_frac=swa_frac, top_k=swa_k + 2, ranking_mode=swa_rank)} | {local_step}
                    for os_step in [s for s in ckpt_states if s not in keep]:
                        del ckpt_states[os_step]
                    export_model(system.model, output_dir / "inference.pt", origin_step + local_step, train_ds.annotation)
                    atomic_save({"step": origin_step + local_step, "config": cfg.to_dict(), "system": system.state_dict(), "critics": critics.state_dict()}, output_dir / "last.pt")
                with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(json.dumps({k: rec[k] for k in ("local_step", "loss", "mel", "nasal", "flap", "margin", "learning_rate", "teacher_prob", "swa_score", "worst_voice", "max_voice_val_mel") if k in rec}), flush=True)
                win, wsteps, wstart = defaultdict(float), 0, time.monotonic()
            if stop:
                break
    finally:
        signal.signal(signal.SIGTERM, prev_h)

    swa_cands = [c for c in select_swa_candidates(val_hist, total_steps=tot, swa_start_frac=swa_frac, top_k=swa_k, ranking_mode=swa_rank) if c["local_step"] in ckpt_states]
    swa_sum: dict = {"selected_steps": [c["local_step"] for c in swa_cands], "swa_ranking": swa_rank, "promoted_swa": False}
    if swa_cands:
        bs, bsc, bsd = swa_cands[0], float(swa_cands[0]["swa_score"]), ckpt_states[swa_cands[0]["local_step"]]
        promoted = False
        if len(swa_cands) >= 2:
            system.model.load_state_dict(_average_model_state_dicts([ckpt_states[c["local_step"]] for c in swa_cands]))
            sv = _validate_with_per_voice(system, val_ds, val_idx, device, WEIGHTS)
            svs = compute_swa_score(sv, ranking_mode=swa_rank)
            swa_sum.update(best_single_step=bs["local_step"], best_single_score=round(bsc, 6), best_single_worst_voice=bs.get("worst_voice"), swa_val_score=round(svs, 6),
                           swa_per_voice_val_mel=sv.get("per_voice_val_mel"), swa_mean_val_mel=sv.get("mean_val_mel"), swa_max_voice_val_mel=sv.get("max_voice_val_mel"), swa_worst_voice=sv.get("worst_voice"))
            if svs <= bsc:
                promoted = swa_sum["promoted_swa"] = True
                export_model(system.model, output_dir / "inference.pt", origin_step + local_step, train_ds.annotation)
        else:
            swa_sum.update(best_single_step=bs["local_step"], best_single_score=round(bsc, 6))
        if not promoted:
            system.model.load_state_dict(bsd); export_model(system.model, output_dir / "inference.pt", origin_step + bs["local_step"], train_ds.annotation)
    del critics, opt, c_opt, ckpt_states, system; gc.collect(); _clear_cuda()
    return {"variant": variant_name, "params": param_count, "steps_requested": tot, "steps_completed": local_step, "elapsed_s": round(time.monotonic() - t_start, 1), "warm_start": warm_info, "swa": swa_sum, "inference_pt": str(output_dir / "inference.pt")}


def _score_transcripts_by_voice_and_locale(refs: Sequence[str], voices: Sequence[str], hyps: Sequence[str]) -> dict:
    from scripts.eval_voice_asr import score_transcripts
    ov = score_transcripts(list(refs), list(hyps))
    ov["utf8_replacement_chars"] = sum(h.count("\ufffd") for h in hyps)
    ov["sample_transcripts"] = [{"voice": v, "ref": r, "hyp": h} for r, v, h in zip(refs[:24], voices[:24], hyps[:24])]
    by_v = {v: score_transcripts([r for r, sp in zip(refs, voices) if sp == v], [h for h, sp in zip(hyps, voices) if sp == v]) for v in sorted(set(voices))}
    by_l = {loc: score_transcripts([r for r, sp in zip(refs, voices) if sp.startswith(pf)], [h for h, sp in zip(hyps, voices) if sp.startswith(pf)]) for loc, pf in (("bn-IN", "in_"), ("bn-BD", "bd_")) if any(sp.startswith(pf) for sp in voices)}
    return {"overall": ov, "by_voice": by_v, "by_locale": by_l, "utf8_replacement_chars": ov["utf8_replacement_chars"]}


def _voice_onnx_feed(ph, voice_idx: int, speed: float = 1.0, pitch_shift: float = 0.0, pitch_range: float = 1.0) -> dict:
    import numpy as np
    return {"tokens": np.array([ph.ids], dtype=np.int64), "weight": np.array([ph.weight], dtype=np.int64), "voice": np.array([voice_idx], dtype=np.int64),
            "speed": np.array([speed], dtype=np.float32), "pitch_shift": np.array([pitch_shift], dtype=np.float32), "pitch_range": np.array([pitch_range], dtype=np.float32)}


def evaluate_voice_v21_variant(ckpt_pt: Path, onnx_int8: Path, test_manifest: Path, acoustic_root: Path, cfg: Config, *, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, device: str = "cuda") -> dict:
    """Untruncated Dual-ASR (BanglaASR + Whisper-large-v3-turbo), Safe-INT8 parity, DTW acoustics & 1T CPU RTF."""
    import numpy as np
    from scripts.eval_voice_acoustics import evaluate_acoustics
    from scripts.eval_voice_asr import BanglaASRJudge, score_transcripts
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.journal import read_jsonl
    from shobdo_voice.model import Polish
    from shobdo_voice.text import phonemize

    by_spk: dict[str, list[dict]] = {}
    for r in read_jsonl(test_manifest):
        by_spk.setdefault(r["speaker"], []).append(r)
    erows, mrows = [r for s in sorted(by_spk) for r in by_spk[s][:40]], [r for s in sorted(by_spk) for r in by_spk[s][:20]]
    model, p_cfg = load_model(ckpt_pt, device=device), Polish()
    fp32_refs, fp32_v, fp32_waves = [r["text"] for r in erows], [r["speaker"] for r in erows], [speak(model, r["text"], r["speaker"], polish=p_cfg, mode="phonological")[0].numpy() for r in erows]
    m_refs, m_v, m_fp32_w = [r["text"] for r in mrows], [r["speaker"] for r in mrows], [speak(model, r["text"], r["speaker"], polish=p_cfg, mode="phonological")[0].numpy() for r in mrows]
    del model; _clear_cuda()

    sess, tot_a, tot_w, int8_w = _core_ort_session(onnx_int8, num_threads=1), 0.0, 0.0, []
    for r in mrows:
        ph = phonemize(r["text"], mode="phonological", rules="v2", schema=2, normalize=True)
        t0 = time.perf_counter(); audio, _ = sess.run(None, _voice_onnx_feed(ph, cfg.speakers.index(r["speaker"]))); tot_w += time.perf_counter() - t0
        wav = audio[0].astype(np.float32); tot_a += len(wav) / float(cfg.sample_rate); int8_w.append(wav)
    rtf_1t = round(tot_a / max(tot_w, 1e-6), 1)

    jbn = BanglaASRJudge(device=device)
    fp32_h, bn_f_au = _transcribe_batch_utf8_safe(jbn, fp32_waves, batch_size=16, max_new_tokens=max_new_tokens)
    m_fp32_h, _ = _transcribe_batch_utf8_safe(jbn, m_fp32_w, batch_size=16, max_new_tokens=max_new_tokens)
    int8_h, bn_i_au = _transcribe_batch_utf8_safe(jbn, int8_w, batch_size=16, max_new_tokens=max_new_tokens)
    del jbn; gc.collect(); _clear_cuda()
    asr_fp32, asr_m, asr_i8 = _score_transcripts_by_voice_and_locale(fp32_refs, fp32_v, fp32_h), score_transcripts(m_refs, m_fp32_h), score_transcripts(m_refs, int8_h)
    asr_i8["utf8_replacement_chars"] = sum(h.count("\ufffd") for h in int8_h)
    asr_i8["by_voice"] = {v: score_transcripts([r for r, sp in zip(m_refs, m_v) if sp == v], [h for h, sp in zip(int8_h, m_v) if sp == v]) for v in sorted(set(m_v))}

    wh_res, wh_au = {}, {}
    try:
        jwh = BanglaASRJudge(device=device, model_name="openai/whisper-large-v3-turbo")
        wh_h, wh_au = _transcribe_batch_utf8_safe(jwh, int8_w[:64], batch_size=16, language="bn", task="transcribe", max_new_tokens=max_new_tokens)
        wh_res = score_transcripts(m_refs[:64], wh_h); wh_res["utf8_replacement_chars"] = sum(h.count("\ufffd") for h in wh_h)
        del jwh; gc.collect(); _clear_cuda()
    except Exception as exc:
        wh_res = {"error": str(exc), "utf8_replacement_chars": 0}
    acoustics = evaluate_acoustics(ckpt_pt, test_manifest, acoustic_root, polish=True, mode="phonological", limit=120, device=device)
    return {
        "max_new_tokens": int(max_new_tokens),
        "utf8_replacement_chars": int(asr_fp32["utf8_replacement_chars"]) + int(asr_i8["utf8_replacement_chars"]) + int(wh_res.get("utf8_replacement_chars", 0)),
        "utf8_decoder_audit": {"bangla_asr_fp32": bn_f_au, "bangla_asr_safe_int8": bn_i_au, "whisper_turbo_safe_int8": wh_au},
        "bangla_asr_fp32": asr_fp32, "bangla_asr_fp32_matched80": asr_m, "bangla_asr_safe_int8": asr_i8,
        "delta_per_int8_vs_fp32": round(asr_i8["per_pct"] - asr_m["per_pct"], 2), "whisper_turbo_safe_int8": wh_res,
        "acoustics_dtw": acoustics, "cpu_1t_rtf": rtf_1t, "onnx_safe_int8_mb": round(onnx_int8.stat().st_size / 1e6, 2),
    }


def audit_expressive_prosody_v3(onnx_int8: Path, cfg: Config) -> dict:
    """Measure 7-emotion expressive prosodic modulation (speed, pitch_shift, pitch_range) on Safe-INT8 Voice."""
    import numpy as np
    from shobdo_voice.text import phonemize
    profiles = {"neutral": (1.00, 0.0, 1.00), "happy": (1.08, 1.8, 1.35), "sad": (0.88, -1.6, 0.72), "angry": (1.12, 1.2, 1.45), "fear": (1.06, 2.2, 1.20), "surprise": (1.10, 2.8, 1.55), "calm": (0.92, -0.8, 0.85)}
    ph, sess, bd_idx, out = phonemize("ঢাকা থেকে চট্টগ্রাম যাওয়ার ট্রেনটা সকাল আটটায় ছাড়বে।", mode="phonological", rules="v2", schema=2, normalize=True), _core_ort_session(onnx_int8, num_threads=1), cfg.speakers.index("bd_female"), {}
    for emo, (spd, ps, pr) in profiles.items():
        wav = sess.run(None, _voice_onnx_feed(ph, bd_idx, spd, ps, pr))[0][0].astype(np.float32)
        out[emo] = {"duration_s": round(len(wav) / float(cfg.sample_rate), 4), "rms_energy": round(float(np.sqrt(np.mean(wav * wav))) if wav.size else 0.0, 5), "speed": spd, "pitch_shift_st": ps, "pitch_range": pr}
    durs = [v["duration_s"] for v in out.values()]
    return {"profiles": out, "duration_span_s": round(max(durs) - min(durs), 4) if durs else 0.0, "emotion_count": len(out)}


def _export_and_quantize_variant(ckpt_pt: Path, fp32_path: Path, int8_path: Path, max_bytes: int) -> tuple[dict, int, dict]:
    import onnx
    from shobdo_voice.export import export as export_voice_onnx, metadata as voice_metadata
    from shobdo_voice.infer import load_model
    from shobdo_voice.model import Polish
    from shobdo_voice.quantize import quantize_safe_int8

    m = load_model(ckpt_pt, device="cpu"); params = sum(p.numel() for p in m.parameters())
    export_voice_onnx(m, fp32_path, external_noise=False, opset=17, polish=Polish())
    qi = quantize_safe_int8(fp32_path, int8_path, max_bytes=max_bytes)
    qi["conv_integer_nodes"] = sum(1 for n in onnx.load(str(int8_path)).graph.node if n.op_type == "ConvInteger")
    _core_write_strict_json(int8_path.with_suffix(".json"), {**voice_metadata(m, ckpt_pt, Polish()), "quantization": "safe_int8", **qi}, sanitize=False)
    fp32_path.unlink(missing_ok=True)
    return qi, params, m.state_dict()


def _run_22pt_lesion_sweep(ckpt_pt: Path, test_manifest: Path, *, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, device: str = "cuda") -> dict:
    from scripts.eval_voice_asr import BanglaASRJudge, score_transcripts
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.journal import read_jsonl
    from shobdo_voice.model import Polish

    rows, m, j = read_jsonl(test_manifest)[:60], load_model(ckpt_pt, device=device), BanglaASRJudge(device=device)
    _measure = lambda: score_transcripts([r["text"] for r in rows], _transcribe_batch_utf8_safe(j, [speak(m, r["text"], r["speaker"], polish=Polish())[0].numpy() for r in rows], max_new_tokens=max_new_tokens)[0])
    res = {"n_sentences": len(rows), "baseline": _measure(), "ablations": {}}
    for key, pred in (("mute_encoder_attentions", lambda n: n.startswith("encoder.blocks.") and n.endswith(".attention.out")),
                      ("mute_acoustic_1_to_3_conv_ffn", lambda n: n.startswith("acoustic_stack.blocks.") and ".project" in n and any(f".{i}." in n for i in (1, 2, 3)))):
        saved = {n: mod.weight.data.clone() for n, mod in m.named_modules() if pred(n)}
        for mod in (m.get_submodule(n) for n in saved):
            mod.weight.data.zero_()
        res["ablations"][key] = _measure()
        for n, t in saved.items():
            m.get_submodule(n).weight.data.copy_(t)
    del j
    return res


def apply_voice_preset_to_args(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve optional --preset defaults onto parsed CLI args while honoring explicit CLI overrides."""
    pc: dict = {}
    if getattr(args, "preset", None):
        if (pk := str(args.preset).strip()) not in VOICE_PRESETS:
            raise ValueError(f"Unknown Voice preset {pk!r}; expected one of {sorted(VOICE_PRESETS)}")
        pc = VOICE_PRESETS[pk]
    cli_mm = args.max_minutes
    args.exp_id = str(pc.get("exp_id", EXPERIMENT_ID)) if args.exp_id is None else args.exp_id
    args.min_bd_clips = int(pc.get("min_bd_clips", 250)) if args.min_bd_clips is None else args.min_bd_clips
    args.target_bd_clips = int(pc.get("target_bd_clips", 0)) if args.target_bd_clips is None else args.target_bd_clips
    args.max_subak_train_shards = int(pc.get("max_subak_train_shards", 16)) if getattr(args, "max_subak_train_shards", None) is None else args.max_subak_train_shards
    for k, fn in (("lite_steps", int), ("pro_steps", int), ("max_minutes", float)):
        if getattr(args, k) is None and k in pc:
            setattr(args, k, fn(pc[k]))
    for mk, comp in (("lite_max_minutes", lambda tot: round(float(tot) * (50.0 / 105.0), 1)), ("pro_max_minutes", lambda tot: round(float(tot) - float(args.lite_max_minutes or 0.0), 1))):
        if getattr(args, mk) is None:
            if cli_mm is not None and cli_mm > 0:
                setattr(args, mk, comp(cli_mm))
            elif mk in pc:
                setattr(args, mk, float(pc[mk]))
            elif args.max_minutes is not None and args.max_minutes > 0:
                setattr(args, mk, comp(args.max_minutes))
    args.max_new_tokens = int(pc.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)) if args.max_new_tokens is None else args.max_new_tokens
    args.swa_top_k = int(pc.get("swa_top_k", 4)) if args.swa_top_k is None else args.swa_top_k
    return args


def _plan_from_args(args: argparse.Namespace, gpu_name: str) -> dict:
    return build_voice_v21_plan(
        gpu_name=gpu_name, warm_start=bool(args.init_lite or args.init_pro), preset=getattr(args, "preset", None), exp_id=args.exp_id,
        min_bd_clips=args.min_bd_clips, target_bd_clips=args.target_bd_clips, max_subak_train_shards=args.max_subak_train_shards,
        lite_steps=args.lite_steps, pro_steps=args.pro_steps, max_minutes=args.max_minutes, lite_max_minutes=args.lite_max_minutes,
        pro_max_minutes=args.pro_max_minutes, max_new_tokens=args.max_new_tokens, swa_top_k=args.swa_top_k,
    )


def run_dry_run_self_check(args: argparse.Namespace) -> dict:
    """Zero-GPU, zero-network self-check validating plan, speaker selector, prefilter, leakage split, SWA, UTF-8 decoder, and gates."""
    args = apply_voice_preset_to_args(args)
    for cid in CLEAN_ROOM_CORPORA:
        assert_registered_source(cid)
    plan = _plan_from_args(args, args.gpu_name or ("NVIDIA H100 80GB HBM3" if getattr(args, "preset", None) in ("exp_voice_006_h100", "exp_voice_007_h100") else "NVIDIA L4"))
    sub, pl, act = ("রহিম", "করিম", "মিনা", "সালমা", "তানভীর", "নাদিয়া", "আরিফ", "ফারহানা"), ("ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা", "বরিশাল", "কলকাতা", "শিলিগুড়ি"), ("গান গাইছে", "বই পড়ছে", "ছবি আঁকছে", "চিঠি লিখছে", "খবর শুনছে", "কাজ করছে")
    synth_subak = [{"id": f"f_clean_{i}", "file_path": f"studio/spk_f01/utt_{i:04d}.wav", "text": f"{sub[i%8]} আজ {pl[(i*3)%8]} শহরে গিয়ে {act[(i*5)%6]}।", "median_f0_hz": 212.0 + (i % 5) * 1.2, "spectral_centroid_hz": 1820.0 + (i % 4) * 15.0, "mfcc": [1.5, -0.7, 0.4, 0.2]} for i in range(30)] + [
        {"id": f"m_clean_{i}", "file_path": f"studio/spk_m01/utt_{i:04d}.wav", "text": f"{pl[(i*2+1)%8]} অঞ্চলে {sub[(i*3+2)%8]} সকালে নতুন প্রকল্পে {act[(i+2)%6]}।", "median_f0_hz": 124.0 + (i % 5) * 1.0, "spectral_centroid_hz": 1220.0 + (i % 4) * 12.0, "mfcc": [-1.4, 0.8, -0.5, 0.1]} for i in range(30)
    ] + [{"id": "yt_bad_0", "file_path": "youtube/yt_channel/clip_001.wav", "text": "ইউটিউব অডিও বাদ দিতে হবে।", "median_f0_hz": 210.0, "spectral_centroid_hz": 1800.0, "mfcc": [1.5, -0.7, 0.4, 0.2]}]
    sel = select_dominant_subak_speakers(synth_subak, min_bd_clips=20)
    top, sea = ("বিজ্ঞান", "সাহিত্য", "সঙ্গীত", "ইতিহাস", "ভূগোল", "অর্থনীতি", "কৃষি", "চিকিৎসা"), ("বসন্তে", "বর্ষায়", "শরতে", "হেমন্তে", "শীতে", "গ্রীষ্মে")
    synth_in = [{"id": f"in_f_{i}", "voice_id": "in_female", "text": f"{sea[i%6]} {pl[(i*5)%8]} নগরে {top[(i*3)%8]} বিষয়ে {sub[(i*7)%8]} আলোচনা করল।", "origin": "IndicTTS_Bengali"} for i in range(40)] + [
        {"id": f"in_m_{i}", "voice_id": "in_male", "text": f"{top[(i*5+1)%8]} চর্চায় {sub[(i*2+3)%8]} এখন {pl[(i*7+1)%8]} বিশ্ববিদ্যালয়ে {act[(i*3)%6]}।", "origin": "IndicTTS_Bengali"} for i in range(40)
    ]
    _, leak = split_multi_locale_leakage_free(synth_in, sel["bd_female"] + sel["bd_male"], blocklist_path=DEFAULT_BLOCKLIST)
    gates = check_voice_v21_gates({"eval_max_new_tokens": args.max_new_tokens, "leakage_audit": leak,
                                   "lite_v2": {"eval": {"onnx_safe_int8_mb": 9.13, "delta_per_int8_vs_fp32": 0.08, "utf8_replacement_chars": 0}, "safe_int8": {"excluded_dsp_nodes": 6, "conv_integer_nodes": 0, "size_bytes": 9_130_998}},
                                   "pro_a_sf_plus": {"eval": {"onnx_safe_int8_mb": 9.95, "delta_per_int8_vs_fp32": 0.03, "utf8_replacement_chars": 0}, "safe_int8": {"excluded_dsp_nodes": 6, "conv_integer_nodes": 0, "size_bytes": 9_947_394}}}, strict=True)
    mtbl = build_utf8_token_transition_table([None, b"\xe0", b"\xa6", b"\xa7", b"\x95", b"\x8d", b" "], special_token_ids={0})
    mm = apply_utf8_logit_mask_pure([0, 1, 3], [5.0, 9.0, 1.0, 1.0, 2.0, 3.0, 10.0], mtbl, remaining_after_step=0)
    utf8_ok = math.isinf(mm[0]) and mm[0] < 0 and math.isinf(mm[1]) and mm[1] < 0 and math.isinf(mm[6]) and mm[6] < 0 and math.isfinite(mm[5]) and detect_whisper_repetition_loop("ভারত " + "্" * 20) and not detect_whisper_repetition_loop("নানা রোদ মিষ্টি হয় কী করে নানা")
    pf_rows = [{"id": "p0", "file_path": "studio/d9/utt_0001.wav", "transcription": "ঢাকা শহরের সকালের রোদ আজ বেশ সুন্দর।"}, {"id": "p1", "file_path": "studio/d1/utt_0002.wav", "transcription": "চট্টগ্রাম বন্দর থেকে নতুন জাহাজ ছাড়ল।"},
               {"id": "p2", "file_path": "studio/d12/utt_0003.wav", "transcription": "অন্য বক্তার বাক্য ডিকোড হওয়ার আগেই বাদ পড়বে।"}, {"id": "p3", "file_path": "youtube/d9/yt_0004.wav", "transcription": "ইউটিউব নমুনা বাদ দিতে হবে।"}]
    pf_k, pf_st = prefilter_subak_metadata_rows(pf_rows, preferred_bd_speakers=plan["preferred_bd_speakers"])
    wv = select_swa_candidates([{"local_step": 15000, "per_voice_val_mel": {"in_female": 0.40, "in_male": 0.40, "bd_female": 0.41, "bd_male": 0.40}},
                                {"local_step": 18000, "per_voice_val_mel": {"in_female": 0.46, "in_male": 0.46, "bd_female": 0.48, "bd_male": 0.46}},
                                {"local_step": 22000, "per_voice_val_mel": {"in_female": 0.40, "in_male": 0.40, "bd_female": 0.64, "bd_male": 0.40}}],
                               total_steps=24000, swa_start_frac=0.65, top_k=5, ranking_mode="worst_voice_mel")
    return {
        "mode": "dry_run", "plan": plan, "selector_self_check": sel["summary"], "prefilter_self_check": {"ok": pf_k == [0, 1], **pf_st},
        "worst_voice_swa_self_check": {"ok": [c["local_step"] for c in wv] == [18000, 22000], "selected_steps": [c["local_step"] for c in wv], "scores": [c["swa_score"] for c in wv]},
        "leakage_self_check": leak, "gates_self_check": gates, "utf8_decoder_self_check": {"ok": utf8_ok, "utf8_constrained_decoding": True},
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=sorted(VOICE_PRESETS), default=None, help=f"Named Voice frontier preset ({', '.join(sorted(VOICE_PRESETS))})")
    p.add_argument("--dry-run", action="store_true", help="Run zero-GPU/zero-network self-check")
    p.add_argument("--repo", type=Path, default=Path("/content/shobdo/repo"))
    p.add_argument("--work", type=Path, default=Path("/content/shobdo/voice_v21_work"))
    p.add_argument("--out", type=Path, default=Path("/content/shobdo/out"))
    p.add_argument("--init-lite", type=Path, default=None); p.add_argument("--init-pro", type=Path, default=None)
    p.add_argument("--exp-id", type=str, default=None); p.add_argument("--min-bd-clips", type=int, default=None)
    p.add_argument("--target-bd-clips", type=int, default=None); p.add_argument("--max-subak-train-shards", type=int, default=None)
    p.add_argument("--lite-steps", type=int, default=None); p.add_argument("--pro-steps", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=None); p.add_argument("--lite-max-minutes", type=float, default=None)
    p.add_argument("--pro-max-minutes", type=float, default=None); p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--swa-top-k", type=int, default=None); p.add_argument("--gpu-name", type=str, default=None)
    p.add_argument("--plan-out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = apply_voice_preset_to_args(build_arg_parser().parse_args(argv))
    if args.dry_run:
        res = run_dry_run_self_check(args)
        if args.plan_out is not None:
            _core_write_strict_json(args.plan_out, res, sanitize=False)
        print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    t0 = time.time(); _ensure_pkgs()
    import soundfile as sf, torch
    from huggingface_hub import hf_hub_download
    from shobdo_interp.voice import summarize_voice_weights
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.model import Polish
    from shobdo_voice.transplant import starting_checkpoint

    repo_dir, work_dir, out_dir = args.repo if args.repo.exists() else REPO_ROOT, args.work, args.out
    work_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    device, gpu_name = ("cuda" if torch.cuda.is_available() else "cpu"), (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    plan = _plan_from_args(args, gpu_name)
    print(f"[voice-v21] Starting {plan['experiment_id']} ({plan['warm_start_mode']}, preset={plan.get('preset')}) on {gpu_name}", flush=True)
    cfg_lite, cfg_pro = make_voice_v21_configs()
    cfg_lite_p, cfg_pro_p = work_dir / "cfg_lite_v21.json", work_dir / "cfg_pro_v21.json"
    _core_write_strict_json(cfg_lite_p, cfg_lite.to_dict(), sanitize=False); _core_write_strict_json(cfg_pro_p, cfg_pro.to_dict(), sanitize=False)

    raw_dir, corpus_sum, spk_sum, leak_audit = ingest_clean_v21_corpus(cfg_lite, work_dir, min_bd_clips=args.min_bd_clips, target_bd_clips=args.target_bd_clips, max_subak_train_shards=args.max_subak_train_shards, preferred_bd_speakers=plan.get("preferred_bd_speakers"), metadata_prefilter=bool(plan.get("metadata_prefilter_bd_speakers", False)), device=device)
    feat_dir, ann_v2 = work_dir / "features", work_dir / "ann_v21"
    for sp in ("train", "validation", "test"):
        _run_py([sys.executable, "-m", "shobdo_voice.prepare", "--inputs", str(raw_dir / f"{sp}.jsonl"), "--output", str(feat_dir), "--config", str(cfg_lite_p), "--split", sp, "--device", device, "--resume"], repo_dir)
    shutil.rmtree(raw_dir / "audio", ignore_errors=True)
    _run_py([sys.executable, "-m", "shobdo_voice.annotate", "--features", str(feat_dir), "--output", str(ann_v2), "--dataset-revision", "shobdo_voice_v21_pure_bd_indictts", "--config", str(cfg_lite_p), "--device", device, "--rules", "v2", "--normalize", "--min-pause-frames", "5", "--resume"], repo_dir)
    ann_sum = json.loads((ann_v2 / "summary.json").read_text(encoding="utf-8"))
    align_json = work_dir / "align_lift.json"
    _run_py([sys.executable, "-c", f"import json; from pathlib import Path; from scripts.colab_wave_voice_and_interp import run_phonology_v2_alignment_benchmark; Path({str(align_json)!r}).write_text(json.dumps(run_phonology_v2_alignment_benchmark(limit=240)), encoding='utf-8')"], repo_dir)
    align_lift = json.loads(align_json.read_text(encoding="utf-8"))

    init_lite_p, init_pro_p = args.init_lite, args.init_pro
    if init_lite_p is None or init_pro_p is None:
        src_ckpt, origin = torch.load(Path(hf_hub_download("n4ze3m/tiny-voca", "tiny-voca.pt")), map_location="cpu", weights_only=True), {"source_repo": "n4ze3m/tiny-voca", "license": "Apache-2.0"}
        for attr, nm, cfg_x in (("init_lite_p", "init_lite_v21.pt", cfg_lite), ("init_pro_p", "init_pro_v21.pt", cfg_pro)):
            if (init_lite_p if attr == "init_lite_p" else init_pro_p) is None:
                p = work_dir / nm; torch.save(starting_checkpoint(src_ckpt, cfg_x, origin, mode="articulatory"), p)
                if attr == "init_lite_p": init_lite_p = p
                else: init_pro_p = p
        del src_ckpt; gc.collect()

    lite_tr = train_voice_v21_variant("lite_v2", cfg_lite, plan["variants"]["lite_v2"]["schedule"], plan["losses"], train_manifest=ann_v2 / "train.jsonl", val_manifest=ann_v2 / "validation.jsonl", output_dir=work_dir / "run_lite_v21", init_path=init_lite_p, max_parameters=plan["variants"]["lite_v2"]["max_parameters"], device=device)
    pro_tr = train_voice_v21_variant("pro_a_sf_plus", cfg_pro, plan["variants"]["pro_a_sf_plus"]["schedule"], plan["losses"], train_manifest=ann_v2 / "train.jsonl", val_manifest=ann_v2 / "validation.jsonl", output_dir=work_dir / "run_pro_v21", init_path=init_pro_p, max_parameters=plan["variants"]["pro_a_sf_plus"]["max_parameters"], device=device)

    exp_dir = out_dir / "voice_v2_models"; exp_dir.mkdir(parents=True, exist_ok=True)
    lite_inf, pro_inf = Path(lite_tr["inference_pt"]), Path(pro_tr["inference_pt"])
    lite_i8, pro_i8 = exp_dir / "shobdo-voice-v2-lite-int8.onnx", exp_dir / "shobdo-voice-v2-pro-int8.onnx"
    q_lite, lite_p, lite_sd = _export_and_quantize_variant(lite_inf, exp_dir / "shobdo-voice-v2-lite-fp32.onnx", lite_i8, 10_500_000)
    q_pro, pro_p, _ = _export_and_quantize_variant(pro_inf, exp_dir / "shobdo-voice-v2-pro-fp32.onnx", pro_i8, 14_000_000)

    sample_dir = exp_dir / "samples"; sample_dir.mkdir(exist_ok=True)
    m_gpu = load_model(lite_inf, device=device)
    for spk, txt in {"in_female": "আমি বাংলায় গান গাই, কাঁটা আর বাড়ি, বিজ্ঞান ও শিক্ষা।", "in_male": "ড. মো. করিমের জ্বর ৯৮.৬°F, কিন্তু আজ আকাশ পরিষ্কার।", "bd_female": "ঢাকা থেকে চট্টগ্রাম যাওয়ার ট্রেনটা সকাল আটটায় ছাড়বে।", "bd_male": "আমাদের অফিসে আজকে নতুন প্রজেক্টের মিটিং আছে।"}.items():
        sf.write(sample_dir / f"voice_v2_{spk}.wav", speak(m_gpu, txt, spk, polish=Polish())[0].numpy(), cfg_lite.sample_rate, subtype="PCM_16")
    del m_gpu; _clear_cuda()

    eval_l = evaluate_voice_v21_variant(lite_inf, lite_i8, ann_v2 / "test.jsonl", feat_dir, cfg_lite, max_new_tokens=args.max_new_tokens, device=device)
    eval_p = evaluate_voice_v21_variant(pro_inf, pro_i8, ann_v2 / "test.jsonl", feat_dir, cfg_pro, max_new_tokens=args.max_new_tokens, device=device)
    lesions, interp, emo_audit = _run_22pt_lesion_sweep(pro_inf, ann_v2 / "test.jsonl", max_new_tokens=args.max_new_tokens, device=device), summarize_voice_weights(lite_sd), audit_expressive_prosody_v3(pro_i8, cfg_pro)
    _core_write_tar_gz(out_dir / "voice_v2_bundle.tar.gz", exp_dir)

    payload = {
        "family": "voice_v2", "revision": plan["revision"], "experiment_id": plan["experiment_id"], "preset": plan.get("preset"),
        "training_mode": "voice_v21_pure_speaker_swa_gan", "utf8_constrained_decoding": bool(plan.get("utf8_constrained_decoding", True)),
        "gpu": gpu_name, "elapsed_s": round(time.time() - t0, 1), "eval_max_new_tokens": int(args.max_new_tokens),
        "corpus": corpus_sum, "speaker_selection": spk_sum, "leakage_audit": leak_audit,
        "annotation_summary": {k: {kk: vv for kk, vv in v.items() if kk != "qc_quantiles"} for k, v in ann_sum.get("splits", {}).items()},
        "phonology_v2_alignment_lift": align_lift,
        "lite_v2": {"params": lite_p, "steps_requested": lite_tr["steps_requested"], "steps_completed": lite_tr["steps_completed"], "swa": lite_tr["swa"], "eval": eval_l, "safe_int8": q_lite},
        "pro_a_sf_plus": {"params": pro_p, "steps_requested": pro_tr["steps_requested"], "steps_completed": pro_tr["steps_completed"], "swa": pro_tr["swa"], "eval": eval_p, "safe_int8": q_pro},
        "voice_v2_verification": {"params": {"lite_v2": lite_p, "pro_a_sf_plus": pro_p}, "onnx_safe_int8_mb": eval_l["onnx_safe_int8_mb"], "excluded_dsp_nodes": q_lite["excluded_dsp_nodes"], "cpu_1t_rtf": eval_l["cpu_1t_rtf"], "interpretability": interp},
        "lesion_sweep": lesions, "expressive_prosody_v3": emo_audit,
    }
    payload["v21_gates"] = check_voice_v21_gates(payload)
    _core_write_strict_json(out_dir / "voice_v2.json", payload, sanitize=False)
    print(f"[voice-v21] DONE in {payload['elapsed_s']}s | gates={payload['v21_gates']['passed']} | Lite PER={eval_l['bangla_asr_fp32']['overall']['per_pct']}% SafeINT8={eval_l['onnx_safe_int8_mb']}MB RTF={eval_l['cpu_1t_rtf']}x | Pro PER={eval_p['bangla_asr_fp32']['overall']['per_pct']}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
