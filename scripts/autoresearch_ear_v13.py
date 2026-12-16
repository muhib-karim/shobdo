"""EXP-EAR-005 / EXP-EAR-007 (Karpathy AutoResearch): ShobdoEar-FC22 v1.3 Clean-Room Scale + CompactBigramLM + SpecAugment v2 (RIR-Free Default & Early Blank-Collapse Watchdog).

Extends `scripts/autoresearch_ear_scale.py` with:
  1. Strict clean-room Apache-2.0 provenance (`assert_registered_source` on SUBAK.KO,
     IndicTTS_Bengali, Ben-10, and FLEURS held-out eval).
  2. Zero-dependency `CompactBigramLM` (<300 KB JSON) trained strictly on de-leaked train
     transcripts (0 overlap with val/test/frozen_blocklist) for Python/JS/Android shallow fusion.
  3. Optional hard-phoneme / numbers / Banglish technical synthetic studio replay via
     `shobdo-voice-v2-lite-int8.onnx` mixed at configurable train ratio when present (cleanly skipped if absent).
  4. Hardened SpecAugment v2: RIR disabled by default (`rir_prob=0.0`; when explicitly enabled,
     strictly gated after `step >= 4000` with per-utterance mean/std renormalization), proven
     `lr=1.5e-3`, delayed SpecAugment (`spec_aug_start_step=1200`), Gaussian SNR noise, and EMA (0.999).
  5. Early Blank-Collapse Watchdog (`--collapse-watchdog-step 4500`): terminates early if
     `step >= 4500` and `val_cer >= 98.0%` on 2 consecutive evals so GPU CU is never wasted.
  6. 320 ms streaming INT8 1T CPU evaluation across Greedy, Beam-8, and Beam-8 + CompactBigramLM
     shallow fusion + calibrated CTC confidence histograms, drop-in `ear_v1.json` &
     `ear_v1_bundle.tar.gz`, fail-closed gates (<25 MB, 0 ConvInteger, <=1e-3 parity), and
     Karpathy KEEP/DISCARD evaluation against `autoresearch/results.tsv`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import copy
import gc
import json
import math
import os
from pathlib import Path
import random
import signal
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
    best_by_track,
    decide_keep_or_discard,
    load_results,
)
from shobdo_ear import EarConfig
from shobdo_ear.lm_rescore import (
    DEFAULT_MAX_LM_BYTES,
    CompactBigramLM,
    ctc_prefix_beam_with_lm,
    rescore_ctc_beam_hypotheses,
)
from shobdo_ear.vocab import normalize_transcript_nfc

# ---------------------------------------------------------------------------
# Experiment Constants & Gate Defaults
# ---------------------------------------------------------------------------

EXPERIMENT_ID = "EXP-EAR-005"
EAR_REVISION = "v1.3"
TRACK = "ear"

VERIFIED_PUBLIC_CORPORA: tuple[str, ...] = (
    "SUST-CSE-Speech/SUBAK.KO",
    "SPRINGLab/IndicTTS_Bengali",
    "bengaliAI/Ben-10",
    "fsicoli/common_voice_17_0",
    "google/fleurs",
)

EAR_V20_REVISION = "v2.0"
DEFAULT_SC_CTC_LAYERS: tuple[int, ...] = (5, 10)
DEFAULT_SC_CTC_WEIGHT = 0.15
DEFAULT_AUG_START_STEP = 2000
DEFAULT_ACOUSTIC_AUG_PROB = 0.0
DEFAULT_SWA_TAIL_K = 3
DEFAULT_MAX_SEC = 12.0
DEFAULT_MEL_STAT_SAMPLES = 3000

DEFAULT_MAX_ONNX_BYTES = 25_000_000
DEFAULT_MAX_ONNX_MB = 25.0
DEFAULT_MAX_PARITY_ERR = 1e-3
DEFAULT_MAX_LM_BYTES = DEFAULT_MAX_LM_BYTES
DEFAULT_FRONTIER_SUBAK_CER_PCT = 16.59
DEFAULT_EMA_DECAY = 0.999
DEFAULT_LR = 1.5e-3
DEFAULT_RIR_PROB = 0.0
DEFAULT_RIR_START_STEP = 4000
DEFAULT_SPEC_AUG_START_STEP = 1200
DEFAULT_COLLAPSE_WATCHDOG_STEP = 4500
DEFAULT_COLLAPSE_WATCHDOG_CER_PCT = 98.0
DEFAULT_COLLAPSE_WATCHDOG_PATIENCE = 2
DEFAULT_SYNTH_REPLAY_RATIO = 0.08
DEFAULT_LM_WEIGHT = 0.25
DEFAULT_WORD_BONUS = 0.15
DEFAULT_BEAM_SIZE = 8
SPEED_PERTURB_RATES: tuple[float, ...] = (0.9, 1.0, 1.1)

EAR_PRESETS: dict[str, dict[str, Any]] = {
    "exp_ear_007_a100": {
        "exp_id": "EXP-EAR-007",
        "preset": "exp_ear_007_a100",
        "revision": EAR_REVISION,
        "steps": 28000,
        "batch_size": 32,
        "lr": 1.5e-3,
        "rir_prob": 0.0,
        "rir_start_step": 4000,
        "spec_aug_start_step": 1200,
        "subak_shards": 36,
        "target_hours": 100.0,
        "synth_replay_ratio": 0.05,
        "ema_decay": 0.999,
        "max_minutes": 105.0,
        "collapse_watchdog_step": 4500,
        "description": (
            "Ear v1.3 A100/L4 RIR-free frontier (EXP-EAR-007): 100h clean-room scale (36 SUBAK shards) + "
            "28k steps bsz=32 lr=1.5e-3 rir_prob=0.0 spec_aug_start=1200 replay=5% EMA=0.999 + "
            "Early Blank-Collapse Watchdog (>=4500) + CompactBigramLM shallow fusion inside 105m"
        ),
    },
    "exp_ear_008_a100": {
        "exp_id": "EXP-EAR-008",
        "preset": "exp_ear_008_a100",
        "revision": "v1.4",
        "steps": 42000,
        "batch_size": 32,
        "lr": 1.5e-3,
        "min_lr": 7.5e-5,
        "warmup_steps": 1000,
        "rir_prob": 0.0,
        "rir_start_step": 4000,
        "spec_aug_start_step": 1200,
        "aug_start_step": 2000,
        "acoustic_aug_prob": 0.0,
        "sc_ctc_layers": (5, 10),
        "sc_ctc_weight": 0.15,
        "swa_tail_k": 3,
        "subak_shards": 47,
        "subak_cap": 48000,
        "indictts_cap": 12000,
        "ben10_cap": 1500,
        "common_voice_cap": 0,
        "max_sec": 12.0,
        "target_hours": 135.0,
        "synth_replay_ratio": 0.05,
        "ema_decay": 0.999,
        "max_minutes": 175.0,
        "collapse_watchdog_step": 4500,
        "mel_stat_samples": 3000,
        "balanced_bpe_vocab": False,
        "description": (
            "Ear v1.4 A100/L4 full-SUBAK frontier (EXP-EAR-008): 47/47 SUBAK shards + IndicTTS + Ben-10 + "
            "5% Voice replay, 42k steps bsz=32 lr=1.5e-3 rir_prob=0.0 EMA=0.999 inside 175m"
        ),
    },
    "exp_ear_010_h100": {
        "exp_id": "EXP-EAR-010",
        "preset": "exp_ear_010_h100",
        "revision": EAR_V20_REVISION,
        "steps": 80000,
        "batch_size": 64,
        "lr": 2.0e-3,
        "min_lr": 5.0e-5,
        "warmup_steps": 2000,
        "rir_prob": 0.0,
        "rir_start_step": 4000,
        "spec_aug_start_step": 1500,
        "aug_start_step": 2000,
        "acoustic_aug_prob": 0.65,
        "sc_ctc_layers": (4, 8, 12),
        "sc_ctc_weight": 0.30,
        "swa_tail_k": 8,
        "subak_shards": 47,
        "subak_cap": 0,
        "indictts_cap": 20000,
        "ben10_cap": 15000,
        "common_voice_cap": 45000,
        "max_sec": 20.0,
        "target_hours": 0.0,
        "synth_replay_ratio": 0.05,
        "ema_decay": 0.9995,
        "max_minutes": 175.0,
        "collapse_watchdog_step": 4500,
        "mel_stat_samples": 3000,
        "balanced_bpe_vocab": True,
        "cold_start": True,
        "description": (
            "Ear v2.0 H100/A100 frontier (EXP-EAR-010): ALL 47 SUBAK shards (max_sec=20s, uncapped ~175h) + "
            "IndicTTS + ALL Ben-10 folder_1+2 (<=15k CC0) + CommonVoice 17.0 bn (<=45k CC0 crowd-mic), "
            "stratified 3000-clip mel stats, cold-start balanced BPE-1024, bsz=64 bf16 80k steps "
            "lr=2.0e-3->5e-5 cosine (warmup=2000), EMA=0.9995, top-8 tail SWA, SC-CTC (4,8,12)@0.30, "
            "VTLP+micEQ+gain+colored-noise (aug_start=2000, rir_prob=0.0), spec_aug_start=1500, 175m"
        ),
    },
    "exp_ear_012_h100": {
        "exp_id": "EXP-EAR-012",
        "preset": "exp_ear_012_h100",
        "revision": EAR_V20_REVISION,
        "steps": 80000,
        "batch_size": 64,
        "lr": 2.0e-3,
        "min_lr": 5.0e-5,
        "warmup_steps": 2000,
        "rir_prob": 0.0,
        "rir_start_step": 4000,
        "spec_aug_start_step": 1500,
        "aug_start_step": 2000,
        "acoustic_aug_prob": 0.65,
        "sc_ctc_layers": (4, 8, 12),
        "sc_ctc_weight": 0.30,
        "swa_tail_k": 8,
        "subak_shards": 47,
        "subak_cap": 0,
        "indictts_cap": 20000,
        "ben10_cap": 15000,
        "common_voice_cap": 45000,
        "include_subesco": True,
        "kathbath_cap": 20000,
        "max_sec": 20.0,
        "target_hours": 0.0,
        "synth_replay_ratio": 0.05,
        "ema_decay": 0.9995,
        "max_minutes": 155.0,
        "collapse_watchdog_step": 4500,
        "mel_stat_samples": 3000,
        "balanced_bpe_vocab": True,
        "cold_start": True,
        "description": (
            "Ear v2.0 H100/A100 Extreme Scale (EXP-EAR-012): OOM-safe dynamic micro-batching + ALL 47 SUBAK (20s) + "
            "IndicTTS + Ben-10 f1+f2 + CommonVoice 17.0 bn (<=45k) + SUBESCO + optional Kathbath + 5% Voice replay, "
            "stratified 3k mel stats, balanced BPE-1024, bsz=64 bf16 80k steps, SC-CTC (4,8,12)@0.30, top-8 SWA, 155m"
        ),
    },
}

# Clean-room synthetic studio prompts targeting hard Bengali conjuncts, numbers, flaps/nasals, and Banglish tech terms
HARD_PHONEME_BANGLISH_PROMPTS: tuple[str, ...] = (
    "আজ সকাল নয়টা ত্রিশ মিনিটে office meeting শুরু হবে",
    "অনুগ্রহ করে নতুন PDF report টা WhatsApp এ পাঠিয়ে দিন",
    "আমাদের production server deploy এর deadline আগামীকাল বিকেল পাঁচটায়",
    "ডাক্তার সাহেব hospital থেকে prescription email করে দিয়েছেন",
    "বিশ্ববিদ্যালয়ের project এর জন্য laptop এবং browser update করতে হবে",
    "ব্যাংক card থেকে দুই হাজার পাঁচশো টাকা payment সফল হয়েছে",
    "আপনার online order এর delivery আগামী চব্বিশ ঘণ্টার মধ্যে পৌঁছাবে",
    "বিজ্ঞান ও প্রযুক্তির উন্নতিতে বাংলাদেশের শিক্ষার্থীরা এগিয়ে যাচ্ছে",
    "বৃষ্টির দিনে রাস্তায় গাড়ি চালানোর সময় সাবধানতা অবলম্বন করুন",
    "পশ্চিমবঙ্গ এবং ঢাকার সংস্কৃতিতে বাংলা ভাষার ঐতিহ্য অত্যন্ত সমৃদ্ধ",
    "চাঁদের আলোয় নদীর পাড়ে বাতাস বইছে এবং পাখিরা গান গাইছে",
    "নতুন software version download এবং upload করার গতি অনেক বেড়েছে",
    "আগামী সোমবার college এবং university এর পরীক্ষা অনুষ্ঠিত হবে",
    "রেলওয়ে ticket booking এর জন্য phone number verify করতে হবে",
    "ক্ষুদ্র ও মাঝারি উদ্যোক্তাদের জন্য বিশেষ ঋণ সুবিধা ঘোষণা করা হয়েছে",
    "তত্ত্বাবধায়ক দলের সদস্যরা সম্পূর্ণ প্রতিবেদনটি পর্যালোচনা করেছেন",
    "ষোলো ডিসেম্বর বিজয় দিবস উপলক্ষে বিশেষ সাংস্কৃতিক অনুষ্ঠান রয়েছে",
    "গুরুত্বপূর্ণ document backup রাখতে cloud storage ব্যবহার করুন",
    "ক্লায়েন্ট এর feedback অনুযায়ী design এবং code ঠিক করা হয়েছে",
    "পঞ্চাশ শতাংশ ছাড়ে বইমেলার নতুন সংস্করণ সংগ্রহ করা যাচ্ছে",
    "চিকিৎসক এবং নার্সদের অক্লান্ত পরিশ্রমে রোগীরা দ্রুত সুস্থ হচ্ছেন",
    "আন্তর্জাতিক সম্মেলনে কৃত্রিম বুদ্ধিমত্তা নিয়ে গুরুত্বপূর্ণ আলোচনা হয়েছে",
    "প্রতিদিন সকালে নিয়মিত ব্যায়াম করলে শরীর ও মন ভালো থাকে",
    "মোবাইল network দুর্বল থাকায় voice call কেটে গিয়েছিল",
)


# ---------------------------------------------------------------------------
# Strict JSON Sanitization (allow_nan=False)
# ---------------------------------------------------------------------------

def sanitize_json_value(value: Any) -> Any:
    """Recursively convert non-finite floats to None and coerce scalar wrappers for strict JSON."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return sanitize_json_value(value.item())
        except Exception:
            pass
    return str(value)


def write_strict_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write strict JSON (`allow_nan=False`) after recursive non-finite sanitization."""
    clean = sanitize_json_value(payload)
    text = json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Pure-Python Provenance, Clean-Room LM Builder, SpecAugment v2, Confidence & Gates
# ---------------------------------------------------------------------------

def verify_ear_v13_provenance(registry_path: Path | None = None) -> dict[str, Any]:
    """Assert every Ear v1.3 training/eval corpus is registered clean-room Apache-2.0/CC-BY/CC0."""
    entries: dict[str, dict[str, Any]] = {}
    kwargs = {"registry_path": registry_path} if registry_path is not None else {}
    for cid in VERIFIED_PUBLIC_CORPORA:
        ent = assert_registered_source(cid, **kwargs)
        entries[cid] = {"spdx": ent["spdx"], "kind": ent["kind"]}
    return {"verified_corpora": list(VERIFIED_PUBLIC_CORPORA), "entries": entries, "ok": True}


def build_clean_room_ear_lm(
    train_texts: Sequence[str],
    heldout_texts: Sequence[str],
    *,
    blocklist_path: Path | None = DEFAULT_BLOCKLIST,
    max_unigrams: int = 5500,
    max_bigrams: int = 7500,
    min_unigram_count: int = 1,
    min_bigram_count: int = 1,
    max_json_bytes: int = DEFAULT_MAX_LM_BYTES,
) -> tuple[CompactBigramLM, dict[str, Any]]:
    """Build CompactBigramLM strictly from de-leaked train transcripts (0 overlap w/ val/test/blocklist)."""
    tr_rows = [{"src": normalize_transcript_nfc(t), "tgt": normalize_transcript_nfc(t)} for t in train_texts if str(t or "").strip()]
    held_rows = [{"src": normalize_transcript_nfc(t), "tgt": normalize_transcript_nfc(t)} for t in heldout_texts if str(t or "").strip()]

    clean_rows, scrub = filter_leaked_train_rows(tr_rows, held_rows, blocklist_path=blocklist_path)
    leak = assert_zero_leakage(clean_rows, held_rows, blocklist_path=blocklist_path)
    if leak["violations"] != 0:
        raise RuntimeError(f"Ear LM anti-leakage violated: {leak}")

    clean_texts = [r["src"] for r in clean_rows]
    lm = CompactBigramLM.from_texts(
        clean_texts,
        max_unigrams=max_unigrams,
        max_bigrams=max_bigrams,
        min_unigram_count=min_unigram_count,
        min_bigram_count=min_bigram_count,
        max_json_bytes=max_json_bytes,
    )
    json_bytes = len(lm.to_json_bytes())
    if json_bytes >= 300_000:
        raise ValueError(f"CompactBigramLM JSON exceeds 300 KB cap: {json_bytes:,} bytes")
    return lm, {
        "input_sentences": len(tr_rows),
        "clean_sentences": len(clean_texts),
        "scrub": scrub,
        "leakage_violations": int(leak["violations"]),
        "vocab_size": lm.vocab_size,
        "bigram_count": lm.bigram_count,
        "json_bytes": json_bytes,
        "json_kb": round(json_bytes / 1024.0, 2),
    }


def spec_augment_v2_config(
    *,
    freq_masks: int = 2,
    max_f: int = 22,
    min_time_masks: int = 2,
    max_time_masks: int = 10,
    time_mask_density: float = 0.035,
    max_t_ratio: float = 0.08,
    speed_rates: tuple[float, ...] = SPEED_PERTURB_RATES,
    rir_prob: float = DEFAULT_RIR_PROB,
    rir_start_step: int = DEFAULT_RIR_START_STEP,
    rir_decay_range: tuple[float, float] = (0.20, 0.55),
    snr_sigma_range: tuple[float, float] = (0.01, 0.07),
    spec_aug_start_step: int = DEFAULT_SPEC_AUG_START_STEP,
    ema_decay: float = DEFAULT_EMA_DECAY,
) -> dict[str, Any]:
    """Return canonical SpecAugment v2 hyperparameter dictionary (RIR disabled by default on normalized log-mel)."""
    return {
        "freq_masks": int(freq_masks),
        "max_f": int(max_f),
        "min_time_masks": int(min_time_masks),
        "max_time_masks": int(max_time_masks),
        "time_mask_density": float(time_mask_density),
        "max_t_ratio": float(max_t_ratio),
        "speed_rates": [float(r) for r in speed_rates],
        "rir_prob": float(rir_prob),
        "rir_start_step": int(rir_start_step),
        "rir_renormalize": True,
        "rir_decay_range": [float(rir_decay_range[0]), float(rir_decay_range[1])],
        "snr_sigma_range": [float(snr_sigma_range[0]), float(snr_sigma_range[1])],
        "spec_aug_start_step": int(spec_aug_start_step),
        "ema_decay": float(ema_decay),
    }


class BlankCollapseWatchdog:
    """Fail-fast guard against CTC blank collapse (val_cer >= 98.0% on 2 consecutive evals after start_step)."""

    def __init__(
        self,
        *,
        start_step: int = DEFAULT_COLLAPSE_WATCHDOG_STEP,
        cer_threshold_pct: float = DEFAULT_COLLAPSE_WATCHDOG_CER_PCT,
        consecutive_evals: int = DEFAULT_COLLAPSE_WATCHDOG_PATIENCE,
    ) -> None:
        self.start_step = max(0, int(start_step))
        self.cer_threshold_pct = float(cer_threshold_pct)
        self.consecutive_evals = max(1, int(consecutive_evals))
        self.streak = 0
        self.max_streak = 0
        self.triggered = False
        self.trigger_step: int | None = None
        self.trigger_cer_pct: float | None = None
        self.collapsed_events: list[dict[str, Any]] = []
        self.eval_count = 0

    def observe(self, step: int, val_cer_pct: float, loss_val: float | None = None) -> dict[str, Any]:
        self.eval_count += 1
        st = int(step)
        cer = float(val_cer_pct)
        if self.start_step <= 0 or st < self.start_step:
            self.streak = 0
            return {
                "triggered": self.triggered,
                "streak": self.streak,
                "step": st,
                "val_cer_pct": cer if math.isfinite(cer) else None,
            }
        is_collapsed = (not math.isfinite(cer)) or (cer >= self.cer_threshold_pct)
        if is_collapsed:
            self.streak += 1
            self.max_streak = max(self.max_streak, self.streak)
            self.collapsed_events.append({
                "step": st,
                "val_cer_pct": round(cer, 2) if math.isfinite(cer) else None,
                "loss": round(float(loss_val), 4) if (loss_val is not None and math.isfinite(float(loss_val))) else None,
                "streak": self.streak,
            })
            if not self.triggered and self.streak >= self.consecutive_evals:
                self.triggered = True
                self.trigger_step = st
                self.trigger_cer_pct = round(cer, 2) if math.isfinite(cer) else None
        else:
            self.streak = 0
        return {
            "triggered": self.triggered,
            "streak": self.streak,
            "step": st,
            "val_cer_pct": round(cer, 2) if math.isfinite(cer) else None,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.start_step > 0,
            "start_step": self.start_step,
            "cer_threshold_pct": self.cer_threshold_pct,
            "consecutive_evals": self.consecutive_evals,
            "triggered": self.triggered,
            "trigger_step": self.trigger_step,
            "trigger_cer_pct": self.trigger_cer_pct,
            "max_consecutive_collapsed": self.max_streak,
            "eval_count": self.eval_count,
            "collapsed_events": list(self.collapsed_events),
        }


def compute_adaptive_time_mask_params(
    seq_len: int,
    *,
    min_time_masks: int = 2,
    max_time_masks: int = 10,
    time_mask_density: float = 0.035,
    max_t_ratio: float = 0.08,
) -> tuple[int, int]:
    """Pure-Python SpecAugment v2 adaptive (num_time_masks, max_mask_width) scaled to utterance length."""
    ti = max(1, int(seq_len))
    n_masks = max(int(min_time_masks), min(int(max_time_masks), int(round(ti * float(time_mask_density)))))
    max_w = max(2, min(ti, int(round(ti * float(max_t_ratio)))))
    return n_masks, max_w


def compute_replay_mix_count(real_count: int, target_ratio: float = DEFAULT_SYNTH_REPLAY_RATIO) -> int:
    """Number of synthetic studio replay samples to append to reach `target_ratio` of final train pool."""
    n = max(0, int(real_count))
    r = max(0.0, min(0.50, float(target_ratio)))
    if n == 0 or r <= 0.0:
        return 0
    return max(1, int(round(n * r / (1.0 - r))))


def discover_voice_v2_lite_onnx(explicit_path: Path | None = None) -> Path | None:
    """Locate `shobdo-voice-v2-lite-int8.onnx` with sidecar `.json` if present; return None cleanly otherwise."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    candidates.extend([
        REPO_ROOT / "web" / "models" / "shobdo-voice-v2-lite-int8.onnx",
        Path("/content/shobdo/out/voice_v2_models/shobdo-voice-v2-lite-int8.onnx"),
        REPO_ROOT / "out" / "voice_v2" / "voice_v2_models" / "shobdo-voice-v2-lite-int8.onnx",
    ])
    for cand in candidates:
        if cand.is_file() and cand.with_suffix(".json").is_file():
            return cand
    return None


def compute_ctc_confidence_histogram(
    utterance_log_probs: Sequence[Sequence[Sequence[float]]],
    *,
    blank_id: int = 0,
    num_bins: int = 10,
    utterance_accuracies: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute calibrated CTC confidence histogram & ECE across utterances (pure Python)."""
    try:
        from shobdo_ear.decode import ctc_confidence_metrics as _decode_conf
    except Exception:
        _decode_conf = None

    confs: list[float] = []
    for lp_2d in utterance_log_probs:
        if _decode_conf is not None:
            cm = _decode_conf(lp_2d, blank_id=blank_id)
            confs.append(float(cm["calibrated_confidence"]))
            continue
        rows = lp_2d.tolist() if hasattr(lp_2d, "tolist") else lp_2d
        peaks: list[float] = []
        all_peaks: list[float] = []
        for row in rows:
            if not row:
                continue
            best_i = max(range(len(row)), key=lambda i: float(row[i]))
            best_v = float(row[best_i])
            p = math.exp(best_v) if best_v <= 0.0 else (1.0 / (1.0 + math.exp(-min(20.0, best_v))))
            p = min(1.0, max(0.0, p))
            all_peaks.append(p)
            if best_i != blank_id:
                peaks.append(p)
        confs.append((sum(peaks) / len(peaks)) if peaks else (sum(all_peaks) / max(len(all_peaks), 1) if all_peaks else 0.0))

    n = len(confs)
    n_bins = max(2, int(num_bins))
    bins: list[dict[str, Any]] = []
    edges = [i / float(n_bins) for i in range(n_bins + 1)]
    ece = 0.0

    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        idxs = [i for i, c in enumerate(confs) if (lo <= c <= hi if bi == n_bins - 1 else lo <= c < hi)]
        cnt = len(idxs)
        mean_c = (sum(confs[i] for i in idxs) / cnt) if cnt else 0.0
        entry: dict[str, Any] = {
            "bin_lo": round(lo, 2),
            "bin_hi": round(hi, 2),
            "count": cnt,
            "fraction": round(cnt / float(max(n, 1)), 4),
            "mean_confidence": round(mean_c, 4),
        }
        if utterance_accuracies is not None and cnt > 0:
            accs = [min(1.0, max(0.0, float(utterance_accuracies[i]))) for i in idxs if i < len(utterance_accuracies)]
            if accs:
                mean_acc = sum(accs) / len(accs)
                entry["empirical_accuracy"] = round(mean_acc, 4)
                ece += (cnt / float(max(n, 1))) * abs(mean_acc - mean_c)
        bins.append(entry)

    sorted_c = sorted(confs)

    def _pct(q: float) -> float:
        if not sorted_c:
            return 0.0
        pos = min(len(sorted_c) - 1, max(0, int(round(q * (len(sorted_c) - 1)))))
        return round(sorted_c[pos], 4)

    return {
        "num_utterances": n,
        "mean_confidence": round(sum(confs) / max(n, 1), 4) if n else 0.0,
        "p10_confidence": _pct(0.10),
        "p50_confidence": _pct(0.50),
        "p90_confidence": _pct(0.90),
        "ece": round(ece, 4) if utterance_accuracies is not None else None,
        "bins": bins,
    }


def parse_sc_ctc_layers(raw: str | Sequence[int] | None, *, num_layers: int = 14) -> tuple[int, ...]:
    """Parse and validate intermediate SC-CTC layer depths (e.g. `(4, 8, 12)` or `'4,8,12'`)."""
    if raw is None:
        return DEFAULT_SC_CTC_LAYERS
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        layers = tuple(int(p) for p in parts)
    else:
        layers = tuple(int(x) for x in raw)
    if not layers or any(i < 1 or i >= num_layers for i in layers):
        raise ValueError(f"Invalid sc_ctc_layers={layers!r}; must be non-empty ints in 1..{num_layers - 1}")
    return tuple(sorted(set(layers)))


def compute_cosine_lr(
    step: int,
    total_steps: int,
    *,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay from `peak_lr` down to `min_lr`."""
    st = max(0, int(step))
    tot = max(1, int(total_steps))
    wu = max(1, int(warmup_steps))
    lo = max(0.0, min(float(peak_lr), float(min_lr)))
    if st < wu:
        return float(peak_lr) * ((st + 1) / float(wu))
    if st >= tot:
        return lo
    progress = (st - wu) / float(max(tot - wu, 1))
    return lo + (float(peak_lr) - lo) * 0.5 * (1.0 + math.cos(math.pi * progress))


def compute_swa_tail_steps(total_steps: int, swa_tail_k: int = DEFAULT_SWA_TAIL_K) -> list[int]:
    """Return sorted tail checkpoint steps for SWA (3 legacy points, or K evenly spaced across final 20%)."""
    tot = max(1, int(total_steps))
    k = max(1, int(swa_tail_k))
    if k == 1:
        return [tot]
    if k == 3:
        return sorted({max(1, int(tot * 0.85)), max(1, int(tot * 0.93)), tot})
    start = max(1, int(round(tot * 0.80)))
    if tot <= start:
        return [tot]
    steps_set = {
        max(1, min(tot, int(round(start + (tot - start) * i / float(k - 1)))))
        for i in range(k)
    }
    return sorted(steps_set)


def build_balanced_bpe_corpus_texts(
    items: Sequence[Mapping[str, Any]],
    *,
    max_per_source: int = 50000,
    max_repeat: int = 4,
    replay_max_share: float = 0.10,
    seed: int = 20261215,
) -> tuple[list[str], dict[str, Any]]:
    """Build balanced multi-domain transcript list for cold-start BPE-1024 vocab training."""
    grouped: dict[str, list[str]] = {}
    for it in items:
        txt = normalize_transcript_nfc(str(it.get("text") or ""))
        if not txt:
            continue
        src = str(it.get("source") or "unknown").strip().lower()
        key = "voice_replay" if src.startswith("voice_v2_replay") else (src or "unknown")
        grouped.setdefault(key, []).append(txt)

    real_keys = sorted(k for k in grouped if k != "voice_replay")
    rng = random.Random(seed)
    out: list[str] = []
    counts: dict[str, int] = {}
    if real_keys:
        target = min(int(max_per_source), max(len(grouped[k]) for k in real_keys))
        for k in real_keys:
            pool = list(grouped[k])
            rng.shuffle(pool)
            n = len(pool)
            want = min(target, n * max(1, int(max_repeat)))
            if want <= n:
                chosen = pool[:want]
            else:
                chosen = (pool * ((want // n) + 1))[:want]
            counts[k] = len(chosen)
            out.extend(chosen)

    replay_pool = grouped.get("voice_replay") or []
    if replay_pool:
        rng.shuffle(replay_pool)
        cap_rep = int(round(len(out) * float(replay_max_share) / max(1.0 - float(replay_max_share), 0.1))) if out else len(replay_pool)
        chosen_rep = replay_pool[: max(1, min(len(replay_pool), cap_rep))]
        counts["voice_replay"] = len(chosen_rep)
        out.extend(chosen_rep)
    rng.shuffle(out)
    return out, {"total_lines": len(out), "per_source": counts}


def build_ear_v13_plan(
    *,
    gpu_name: str = "Tesla T4",
    preset: str | None = None,
    exp_id: str | None = None,
    steps: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    min_lr: float | None = None,
    warmup_steps: int | None = None,
    rir_prob: float | None = None,
    rir_start_step: int | None = None,
    spec_aug_start_step: int | None = None,
    aug_start_step: int | None = None,
    acoustic_aug_prob: float | None = None,
    sc_ctc_layers: str | Sequence[int] | None = None,
    sc_ctc_weight: float | None = None,
    swa_tail_k: int | None = None,
    subak_shards: int | None = None,
    subak_cap: int | None = None,
    indictts_cap: int | None = None,
    ben10_cap: int | None = None,
    common_voice_cap: int | None = None,
    max_sec: float | None = None,
    target_hours: float | None = None,
    mel_stat_samples: int | None = None,
    balanced_bpe_vocab: bool | None = None,
    max_minutes: float | None = None,
    collapse_watchdog_step: int | None = None,
    ema_decay: float | None = None,
    beam_size: int = DEFAULT_BEAM_SIZE,
    lm_weight: float = DEFAULT_LM_WEIGHT,
    word_bonus: float = DEFAULT_WORD_BONUS,
    synth_replay_ratio: float | None = None,
    voice_onnx_path: Path | None = None,
) -> dict[str, Any]:
    """Build deterministic Ear v1.3/v1.4/v2.0 training, LM, SpecAugment v2, watchdog, and promotion-gate plan."""
    preset_cfg: dict[str, Any] = {}
    if preset is not None and str(preset).strip():
        pkey = str(preset).strip()
        if pkey not in EAR_PRESETS:
            raise ValueError(f"Unknown Ear preset {pkey!r}; expected one of {sorted(EAR_PRESETS)}")
        preset_cfg = dict(EAR_PRESETS[pkey])

    resolved_exp_id = str(exp_id).strip() if (exp_id is not None and str(exp_id).strip()) else str(preset_cfg.get("exp_id", EXPERIMENT_ID))
    resolved_revision = str(preset_cfg.get("revision", EAR_REVISION))
    resolved_steps = int(steps if (steps is not None and steps > 0) else preset_cfg.get("steps", 22000))
    resolved_bsz = int(batch_size if (batch_size is not None and batch_size > 0) else preset_cfg.get("batch_size", 16))
    resolved_lr = float(lr if lr is not None else preset_cfg.get("lr", DEFAULT_LR))
    resolved_min_lr = float(min_lr if min_lr is not None else preset_cfg.get("min_lr", round(resolved_lr * 0.05, 8)))
    resolved_warmup = int(warmup_steps if warmup_steps is not None else preset_cfg.get("warmup_steps", max(200, min(1000, resolved_steps // 10))))
    resolved_rir_prob = float(rir_prob if rir_prob is not None else preset_cfg.get("rir_prob", DEFAULT_RIR_PROB))
    resolved_rir_start = int(rir_start_step if rir_start_step is not None else preset_cfg.get("rir_start_step", DEFAULT_RIR_START_STEP))
    resolved_spec_start = int(spec_aug_start_step if spec_aug_start_step is not None else preset_cfg.get("spec_aug_start_step", DEFAULT_SPEC_AUG_START_STEP))
    resolved_aug_start = int(aug_start_step if aug_start_step is not None else preset_cfg.get("aug_start_step", DEFAULT_AUG_START_STEP))
    resolved_aug_prob = float(acoustic_aug_prob if acoustic_aug_prob is not None else preset_cfg.get("acoustic_aug_prob", DEFAULT_ACOUSTIC_AUG_PROB))
    resolved_sc_layers = parse_sc_ctc_layers(sc_ctc_layers if sc_ctc_layers is not None else preset_cfg.get("sc_ctc_layers", DEFAULT_SC_CTC_LAYERS))
    resolved_sc_weight = float(sc_ctc_weight if sc_ctc_weight is not None else preset_cfg.get("sc_ctc_weight", DEFAULT_SC_CTC_WEIGHT))
    resolved_swa_k = int(swa_tail_k if swa_tail_k is not None else preset_cfg.get("swa_tail_k", DEFAULT_SWA_TAIL_K))
    resolved_shards = int(subak_shards if subak_shards is not None else preset_cfg.get("subak_shards", 36))
    resolved_subak_cap = int(subak_cap if subak_cap is not None else preset_cfg.get("subak_cap", 48000))
    resolved_ind_cap = int(indictts_cap if indictts_cap is not None else preset_cfg.get("indictts_cap", 12000))
    resolved_ben10_cap = int(ben10_cap if ben10_cap is not None else preset_cfg.get("ben10_cap", 1500))
    resolved_cv_cap = int(common_voice_cap if common_voice_cap is not None else preset_cfg.get("common_voice_cap", 0))
    resolved_max_sec = float(max_sec if max_sec is not None else preset_cfg.get("max_sec", DEFAULT_MAX_SEC))
    resolved_hours = float(target_hours if target_hours is not None else preset_cfg.get("target_hours", 120.0))
    resolved_stat_n = int(mel_stat_samples if mel_stat_samples is not None else preset_cfg.get("mel_stat_samples", DEFAULT_MEL_STAT_SAMPLES))
    resolved_bal_bpe = bool(balanced_bpe_vocab if balanced_bpe_vocab is not None else preset_cfg.get("balanced_bpe_vocab", False))
    resolved_max_mins = float(max_minutes if max_minutes is not None else preset_cfg.get("max_minutes", 115.0))
    resolved_watchdog_step = int(collapse_watchdog_step if collapse_watchdog_step is not None else preset_cfg.get("collapse_watchdog_step", DEFAULT_COLLAPSE_WATCHDOG_STEP))
    resolved_ema = float(ema_decay if ema_decay is not None else preset_cfg.get("ema_decay", DEFAULT_EMA_DECAY))
    resolved_replay = float(synth_replay_ratio if synth_replay_ratio is not None else preset_cfg.get("synth_replay_ratio", DEFAULT_SYNTH_REPLAY_RATIO))

    cfg = EarConfig(sc_ctc_layers=resolved_sc_layers)
    voice_found = discover_voice_v2_lite_onnx(voice_onnx_path)
    bf16_gpu = any(tag in str(gpu_name).upper() for tag in ("H100", "A100", "L4", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
    return {
        "experiment_id": resolved_exp_id,
        "preset": preset_cfg.get("preset"),
        "family": "ear_v1",
        "revision": resolved_revision,
        "track": TRACK,
        "gpu": gpu_name,
        "corpora": list(VERIFIED_PUBLIC_CORPORA),
        "data_scale": {
            "subak_shards": resolved_shards,
            "subak_cap": resolved_subak_cap,
            "indictts_cap": resolved_ind_cap,
            "ben10_cap": resolved_ben10_cap,
            "common_voice_cap": resolved_cv_cap,
            "max_sec": resolved_max_sec,
            "target_hours": resolved_hours,
            "mel_stat_samples": resolved_stat_n,
            "balanced_bpe_vocab": resolved_bal_bpe,
        },
        "architecture": {
            "model": "ShobdoEarFC22",
            "d_model": cfg.d_model,
            "num_layers": cfg.num_layers,
            "num_heads": cfg.num_heads,
            "d_ff": cfg.d_ff,
            "vocab_size": cfg.vocab_size,
            "chunk_mel_frames": cfg.chunk_mel_frames,
            "sc_ctc_layers": list(resolved_sc_layers),
            "sc_ctc_weight": resolved_sc_weight,
            "cache_ram_mb": round(cfg.cache_ram_bytes(dtype_bytes=2) / 1e6, 2),
        },
        "training": {
            "precision": "bf16" if bf16_gpu else "fp16",
            "cold_start": bool(preset_cfg.get("cold_start", False)),
            "steps": resolved_steps,
            "batch_size": resolved_bsz,
            "lr": resolved_lr,
            "min_lr": resolved_min_lr,
            "warmup_steps": resolved_warmup,
            "ema_decay": resolved_ema,
            "swa_tail_k": resolved_swa_k,
            "swa_tail_steps": compute_swa_tail_steps(resolved_steps, resolved_swa_k),
            "rir_prob": resolved_rir_prob,
            "rir_start_step": resolved_rir_start,
            "spec_aug_start_step": resolved_spec_start,
            "aug_start_step": resolved_aug_start,
            "acoustic_aug_prob": resolved_aug_prob,
            "sc_ctc_layers": list(resolved_sc_layers),
            "sc_ctc_weight": resolved_sc_weight,
            "max_minutes": resolved_max_mins,
            "collapse_watchdog": {
                "enabled": resolved_watchdog_step > 0,
                "start_step": resolved_watchdog_step,
                "cer_threshold_pct": DEFAULT_COLLAPSE_WATCHDOG_CER_PCT,
                "consecutive_evals": DEFAULT_COLLAPSE_WATCHDOG_PATIENCE,
            },
            "spec_augment_v2": spec_augment_v2_config(
                rir_prob=resolved_rir_prob,
                rir_start_step=resolved_rir_start,
                spec_aug_start_step=resolved_spec_start,
                ema_decay=resolved_ema,
            ),
        },
        "synth_replay": {
            "target_ratio": resolved_replay,
            "voice_v2_lite_onnx": str(voice_found) if voice_found is not None else None,
            "enabled_if_present": voice_found is not None,
            "prompt_pool_size": len(HARD_PHONEME_BANGLISH_PROMPTS),
        },
        "shallow_fusion_lm": {
            "class": "CompactBigramLM",
            "max_json_bytes": DEFAULT_MAX_LM_BYTES,
            "beam_size": int(beam_size),
            "lm_weight": float(lm_weight),
            "word_bonus": float(word_bonus),
        },
        "gates": {
            "max_onnx_bytes": DEFAULT_MAX_ONNX_BYTES,
            "max_onnx_mb": DEFAULT_MAX_ONNX_MB,
            "zero_conv_integer": True,
            "max_streaming_parity_err": DEFAULT_MAX_PARITY_ERR,
            "zero_leakage": True,
            "max_lm_json_bytes": 300_000,
            "frontier_subakko_stream_int8_cer_pct": DEFAULT_FRONTIER_SUBAK_CER_PCT,
        },
    }


def _extract_primary_subak_cer(report: Mapping[str, Any]) -> tuple[float | None, str]:
    """Select best streaming INT8 CER on `subakko_bd_test` across Beam8+LM, Beam8, or Greedy."""
    cands: list[tuple[float, str]] = []
    for key, lbl in (
        ("benchmarks_streaming_int8_beam8_lm", "beam8_lm"),
        ("benchmarks_streaming_int8_beam8", "beam8"),
        ("benchmarks_streaming_int8", "greedy"),
    ):
        val = ((report.get(key) or {}).get("subakko_bd_test") or {}).get("cer_pct")
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            cands.append((float(val), lbl))
    if not cands:
        return None, "missing"
    cands.sort(key=lambda x: x[0])
    return cands[0]


def evaluate_ear_v13_gates(
    report: Mapping[str, Any],
    *,
    max_onnx_bytes: int = DEFAULT_MAX_ONNX_BYTES,
    max_parity_err: float = DEFAULT_MAX_PARITY_ERR,
    frontier_subak_cer_pct: float = DEFAULT_FRONTIER_SUBAK_CER_PCT,
    strict: bool = False,
) -> dict[str, Any]:
    """Fail-closed promotion gate evaluator for Shobdo Ear v1.3 (`EXP-EAR-005`)."""
    exp = report.get("onnx_export") or {}
    size_bytes = exp.get("size_bytes")
    size_mb = exp.get("size_mb")
    if size_mb is None and size_bytes is not None:
        size_mb = round(int(size_bytes) / 1e6, 2)
    conv_int = exp.get("conv_integer_nodes")
    parity_err = report.get("streaming_parity_max_err")
    leak_v = report.get("leakage_violations")
    lm_bytes = (report.get("lm_summary") or {}).get("json_bytes")
    primary_cer, primary_decoder = _extract_primary_subak_cer(report)
    wd_info = (report.get("training") or {}).get("collapse_watchdog") or report.get("collapse_watchdog") or {}
    blank_collapsed = bool(wd_info.get("triggered", False))

    export_gates: dict[str, bool] = {
        "size_under_25mb": bool(size_bytes is not None and 0 < int(size_bytes) <= int(max_onnx_bytes)),
        "zero_conv_integer": bool(conv_int is not None and int(conv_int) == 0),
        "streaming_parity_le_1e3": bool(parity_err is not None and math.isfinite(float(parity_err)) and float(parity_err) <= float(max_parity_err)),
        "zero_leakage": bool(leak_v is not None and int(leak_v) == 0),
    }
    if blank_collapsed:
        export_gates["no_blank_collapse"] = False
    if lm_bytes is not None:
        export_gates["lm_json_under_300kb"] = 0 < int(lm_bytes) < 300_000

    gates = {
        **export_gates,
        "subakko_stream_int8_beats_frontier": bool(
            primary_cer is not None and float(primary_cer) < float(frontier_subak_cer_pct)
        ),
    }
    export_failures = [k for k, ok in export_gates.items() if not ok]
    failures = [k for k, ok in gates.items() if not ok]
    result = {
        "passed": len(failures) == 0,
        "export_gates_passed": len(export_failures) == 0,
        "gates": gates,
        "failures": failures,
        "export_failures": export_failures,
        "metrics": {
            "size_bytes": int(size_bytes) if size_bytes is not None else None,
            "size_mb": float(size_mb) if size_mb is not None else None,
            "conv_integer_nodes": int(conv_int) if conv_int is not None else None,
            "streaming_parity_max_err": float(parity_err) if parity_err is not None else None,
            "leakage_violations": int(leak_v) if leak_v is not None else None,
            "lm_json_bytes": int(lm_bytes) if lm_bytes is not None else None,
            "primary_subakko_cer_pct": primary_cer,
            "primary_decoder": primary_decoder,
            "frontier_subakko_cer_pct": float(frontier_subak_cer_pct),
        },
    }
    if strict and not result["passed"]:
        raise ValueError(f"Ear v1.3 promotion gates failed: {failures}")
    return result


def decide_ear_v13_experiment(
    report: Mapping[str, Any],
    *,
    tsv_path: Path = DEFAULT_TSV,
    exp_id: str = EXPERIMENT_ID,
    commit: str = "HEAD",
) -> dict[str, Any]:
    """Compute Karpathy KEEP/DISCARD decision for `EXP-EAR-005` against `autoresearch/results.tsv`."""
    rows = load_results(tsv_path) if tsv_path.is_file() else []
    frontier = best_by_track(rows).get(TRACK)
    frontier_val = float(frontier.primary_val) if frontier is not None else DEFAULT_FRONTIER_SUBAK_CER_PCT
    frontier_exp = frontier.exp_id if frontier is not None else "EXP-EAR-004"

    gate_res = evaluate_ear_v13_gates(report, frontier_subak_cer_pct=frontier_val)
    cand_cer = gate_res["metrics"]["primary_subakko_cer_pct"]
    if cand_cer is None:
        status = "DISCARD"
    else:
        status = decide_keep_or_discard(
            rows,
            TRACK,
            float(cand_cer),
            gates_passed=bool(gate_res["export_gates_passed"]),
            lower_is_better=True,
        )

    b_g = report.get("benchmarks_streaming_int8") or {}
    b_b8 = report.get("benchmarks_streaming_int8_beam8") or {}
    b_lm = report.get("benchmarks_streaming_int8_beam8_lm") or {}
    sec_parts: list[str] = []
    if (sg := (b_g.get("subakko_bd_test") or {}).get("cer_pct")) is not None:
        sec_parts.append(f"greedy={float(sg):.2f}%")
    if (sb := (b_b8.get("subakko_bd_test") or {}).get("cer_pct")) is not None:
        sec_parts.append(f"beam8={float(sb):.2f}%")
    if (sl := (b_lm.get("subakko_bd_test") or {}).get("cer_pct")) is not None:
        sec_parts.append(f"beam8_lm={float(sl):.2f}%")
    if (ib := (b_lm.get("indictts_in_test") or b_b8.get("indictts_in_test") or {}).get("cer_pct")) is not None:
        sec_parts.append(f"indictts={float(ib):.2f}%")
    if (fb := (b_lm.get("fleurs_bn_test") or b_b8.get("fleurs_bn_test") or {}).get("cer_pct")) is not None:
        sec_parts.append(f"fleurs={float(fb):.2f}%")
    if (rtf := report.get("cpu_1t_rtf")) is not None:
        sec_parts.append(f"rtf={float(rtf):.4f}")
    if (lm_kb := (report.get("lm_summary") or {}).get("json_kb")) is not None:
        sec_parts.append(f"lm_kb={float(lm_kb):.1f}")
    secondary_summary = ";".join(sec_parts) or "ear_v13_shallow_fusion"

    delta_pp = round(float(cand_cer) - frontier_val, 2) if cand_cer is not None else None
    tsv_row = {
        "exp_id": exp_id,
        "track": TRACK,
        "commit": commit,
        "gpu": str(report.get("gpu") or "Tesla T4"),
        "budget_s": round(float(report.get("elapsed_s") or 0.0), 1),
        "primary_metric": "subakko_stream_int8_cer_pct",
        "primary_val": round(float(cand_cer), 2) if cand_cer is not None else 100.0,
        "secondary_summary": secondary_summary,
        "onnx_mb": round(float(gate_res["metrics"]["size_mb"] or 0.0), 2),
        "status": status,
        "description": (
            "Ear v2.0 ShobdoEar-FC22 (ALL 47 SUBAK max_sec=20s + IndicTTS + Ben-10 f1+f2 + CommonVoice 17.0 bn CC0, "
            "stratified 3k mel stats, balanced BPE-1024, SC-CTC (4,8,12)@0.30, VTLP+micEQ+noise, EMA 0.9995, top-8 SWA)"
            if str(report.get("revision") or "") == EAR_V20_REVISION
            else (
                "Ear v1.3 ShobdoEar-FC22 + de-leaked CompactBigramLM (<300KB) shallow fusion + "
                "SpecAugment v2 (adaptive masks, 0.9/1.0/1.1 speed, RIR/SNR, EMA 0.999) + optional Voice v2.0 8% replay"
            )
        ),
    }
    return {
        "status": status,
        "frontier_exp_id": frontier_exp,
        "frontier_subakko_cer_pct": frontier_val,
        "candidate_subakko_cer_pct": cand_cer,
        "primary_decoder": gate_res["metrics"]["primary_decoder"],
        "delta_vs_frontier_pp": delta_pp,
        "gates": gate_res,
        "tsv_row": tsv_row,
    }


def run_dry_run_self_checks(
    tsv_path: Path = DEFAULT_TSV,
    *,
    args: argparse.Namespace | None = None,
) -> dict[str, Any]:
    """Zero-GPU / zero-network verification of provenance, LM shallow fusion, SpecAugment v2, watchdog, histograms & gates."""
    prov = verify_ear_v13_provenance()
    if args is not None:
        default_gpu = "NVIDIA H100 80GB HBM3" if getattr(args, "preset", None) in ("exp_ear_010_h100", "exp_ear_012_h100") else "NVIDIA A100-SXM4-40GB"
        plan = build_ear_v13_plan(
            gpu_name=getattr(args, "gpu_name", None) or default_gpu,
            preset=getattr(args, "preset", None),
            exp_id=getattr(args, "exp_id", None),
            steps=getattr(args, "steps", None),
            batch_size=getattr(args, "batch_size", None),
            lr=getattr(args, "lr", None),
            min_lr=getattr(args, "min_lr", None),
            warmup_steps=getattr(args, "warmup_steps", None),
            rir_prob=getattr(args, "rir_prob", None),
            rir_start_step=getattr(args, "rir_start_step", None),
            spec_aug_start_step=getattr(args, "spec_aug_start_step", None),
            aug_start_step=getattr(args, "aug_start_step", None),
            acoustic_aug_prob=getattr(args, "acoustic_aug_prob", None),
            sc_ctc_layers=getattr(args, "sc_ctc_layers", None),
            sc_ctc_weight=getattr(args, "sc_ctc_weight", None),
            swa_tail_k=getattr(args, "swa_tail_k", None),
            subak_shards=getattr(args, "subak_shards", None),
            subak_cap=getattr(args, "subak_cap", None),
            indictts_cap=getattr(args, "indictts_cap", None),
            ben10_cap=getattr(args, "ben10_cap", None),
            common_voice_cap=getattr(args, "common_voice_cap", None),
            max_sec=getattr(args, "max_sec", None),
            target_hours=getattr(args, "target_hours", None),
            mel_stat_samples=getattr(args, "mel_stat_samples", None),
            balanced_bpe_vocab=getattr(args, "balanced_bpe_vocab", None),
            max_minutes=getattr(args, "max_minutes", None),
            collapse_watchdog_step=getattr(args, "collapse_watchdog_step", None),
            ema_decay=getattr(args, "ema_decay", None),
            beam_size=int(getattr(args, "beam_size", DEFAULT_BEAM_SIZE)),
            lm_weight=float(getattr(args, "lm_weight", DEFAULT_LM_WEIGHT)),
            word_bonus=float(getattr(args, "word_bonus", DEFAULT_WORD_BONUS)),
            synth_replay_ratio=getattr(args, "synth_replay_ratio", None),
            voice_onnx_path=getattr(args, "voice_onnx", None),
        )
    else:
        plan = build_ear_v13_plan()

    # 1. Clean-room de-leaked CompactBigramLM self-check (verifying heldout scrub + <300KB + homophone disambiguation)
    train_corpus = list(HARD_PHONEME_BANGLISH_PROMPTS) * 6 + [
        "আমি আজ অফিসে যাব এবং meeting শেষ করব",
        "আজ অফিসে নতুন project এর কাজ আছে",
        "আমি আজ অফিসে আছি",
        "হেল্ডআউট বাক্য যা বাদ যেতে হবে",
    ]
    heldout_corpus = ["হেল্ডআউট বাক্য যা বাদ যেতে হবে"]
    lm, lm_stats = build_clean_room_ear_lm(train_corpus, heldout_corpus, blocklist_path=DEFAULT_BLOCKLIST)
    raw_bytes = lm.to_json_bytes()
    lm_roundtrip = CompactBigramLM.from_dict(json.loads(raw_bytes.decode("utf-8")))

    # Homophone/word-prior tie-break test via ctc_prefix_beam_with_lm
    pieces = ["<blank>", "\u2581আজ", "\u2581অফিসে", "\u2581আফিসে"]
    lp_tie = [
        [math.log(0.02), math.log(0.96), math.log(0.01), math.log(0.01)],
        [math.log(0.998), math.log(0.0007), math.log(0.0007), math.log(0.0006)],
        [math.log(0.02), math.log(0.01), math.log(0.47), math.log(0.50)],  # acoustic slightly favors আফিসে
    ]
    plain_hyp = ctc_prefix_beam_with_lm(lp_tie, pieces, beam_size=8, lm=None)
    fused_hyp = ctc_prefix_beam_with_lm(lp_tie, pieces, beam_size=8, lm=lm_roundtrip, lm_weight=0.35)
    rescored = rescore_ctc_beam_hypotheses([("আজ আফিসে", -0.75), ("আজ অফিসে", -0.80)], lm_roundtrip, lm_weight=0.35)

    # 2. SpecAugment v2 & Confidence histogram self-check
    adapt_short = compute_adaptive_time_mask_params(120)
    adapt_long = compute_adaptive_time_mask_params(600)
    replay_n = compute_replay_mix_count(1000, DEFAULT_SYNTH_REPLAY_RATIO)
    hist = compute_ctc_confidence_histogram([lp_tie, lp_tie], utterance_accuracies=[0.90, 0.95])

    # 3. Gates & Karpathy KEEP/DISCARD self-check against autoresearch/results.tsv
    _rows = load_results(tsv_path) if tsv_path.is_file() else []
    _fr = best_by_track(_rows).get(TRACK)
    frontier_cer = float(_fr.primary_val) if _fr is not None else DEFAULT_FRONTIER_SUBAK_CER_PCT
    pass_cer = max(1.0, round(frontier_cer - 0.80, 2))
    mock_pass = {
        "family": "ear_v1",
        "gpu": "Tesla T4",
        "elapsed_s": 5400.0,
        "leakage_violations": 0,
        "streaming_parity_max_err": 1.8e-5,
        "cpu_1t_rtf": 0.0265,
        "lm_summary": lm_stats,
        "onnx_export": {"ok": True, "size_bytes": 23_305_558, "size_mb": 23.31, "conv_integer_nodes": 0},
        "benchmarks_streaming_int8": {"subakko_bd_test": {"n": 200, "cer_pct": round(pass_cer + 0.60, 2)}},
        "benchmarks_streaming_int8_beam8": {"subakko_bd_test": {"n": 200, "cer_pct": round(pass_cer + 0.25, 2)}},
        "benchmarks_streaming_int8_beam8_lm": {
            "subakko_bd_test": {"n": 200, "cer_pct": pass_cer},
            "indictts_in_test": {"n": 200, "cer_pct": max(1.0, round(pass_cer - 1.50, 2))},
            "fleurs_bn_test": {"n": 200, "cer_pct": 33.20},
        },
    }
    keep_dec = decide_ear_v13_experiment(mock_pass, tsv_path=tsv_path)
    mock_bad = copy.deepcopy(mock_pass)
    mock_bad["onnx_export"]["conv_integer_nodes"] = 2
    mock_bad["benchmarks_streaming_int8_beam8_lm"]["subakko_bd_test"]["cer_pct"] = 18.20
    mock_bad["benchmarks_streaming_int8_beam8"]["subakko_bd_test"]["cer_pct"] = 18.40
    mock_bad["benchmarks_streaming_int8"]["subakko_bd_test"]["cer_pct"] = 18.90
    discard_dec = decide_ear_v13_experiment(mock_bad, tsv_path=tsv_path)

    # 2b. Early Blank-Collapse Watchdog self-check
    wd_test = BlankCollapseWatchdog(start_step=plan["training"]["collapse_watchdog"]["start_step"])
    wd_early = wd_test.observe(3000, 99.9)
    wd_first = wd_test.observe(4500, 99.8)
    wd_second = wd_test.observe(6000, 99.96)
    wd_healthy = BlankCollapseWatchdog(start_step=plan["training"]["collapse_watchdog"]["start_step"])
    wd_healthy.observe(4500, 99.1)
    wd_healthy.observe(6000, 42.5)
    wd_healthy.observe(7500, 98.5)

    # 2c. Ear v2.0 stratified mel stats, balanced BPE corpus, cosine schedule & multi-corpus parser self-check
    from scripts.autoresearch_ear_scale import (
        compute_stratified_mel_stats,
        parse_ben10_csv_rows,
        parse_common_voice_tsv_stream,
        sort_cv_other_tars,
    )

    synth_pool = [
        {"mel": [[float(i % 4), float((i % 4) + 1)]] * 4, "text": f"সুবাক বাক্য {i}", "source": "subakko"}
        for i in range(40)
    ] + [
        {"mel": [[1.0, 2.0]] * 4, "text": f"ইন্ডিক বাক্য {i}", "source": "indictts"}
        for i in range(10)
    ] + [
        {"mel": [[2.0, 3.0]] * 4, "text": f"বেনটেন বাক্য {i}", "source": "ben10"}
        for i in range(10)
    ] + [
        {"mel": [[3.0, 4.0]] * 4, "text": f"কমনভয়েস বাক্য {i}", "source": "common_voice"}
        for i in range(20)
    ]
    _, _, strat_summary = compute_stratified_mel_stats(synth_pool, total_n=40)
    _, bpe_summary = build_balanced_bpe_corpus_texts(synth_pool, max_per_source=40)
    tr_plan = plan["training"]
    lr_start = compute_cosine_lr(0, tr_plan["steps"], peak_lr=tr_plan["lr"], min_lr=tr_plan["min_lr"], warmup_steps=tr_plan["warmup_steps"])
    lr_peak = compute_cosine_lr(tr_plan["warmup_steps"] - 1, tr_plan["steps"], peak_lr=tr_plan["lr"], min_lr=tr_plan["min_lr"], warmup_steps=tr_plan["warmup_steps"])
    lr_end = compute_cosine_lr(tr_plan["steps"], tr_plan["steps"], peak_lr=tr_plan["lr"], min_lr=tr_plan["min_lr"], warmup_steps=tr_plan["warmup_steps"])
    b10_ok = len(parse_ben10_csv_rows(
        ["file_name,transcripts,district\na.wav,<> বাংলা বাক্য এক,barishal\n", "file_name,transcripts,district\nb.wav,বাংলা বাক্য দুই,sylhet\n"],
        {"a.wav": "train/folder_1/a.wav", "b.wav": "train/folder_2/b.wav"},
    )) == 2
    cv_ok = len(parse_common_voice_tsv_stream(
        ["path\tsentence\tup_votes\tdown_votes", "c1.mp3\tবাংলা কথা ভালো\t2\t0", "c2.mp3\tখারাপ ক্লিপ\t0\t1"],
        excluded_paths=set(), excluded_sentences=set(), min_up_votes=1, max_down_votes=0,
    )) == 1 and sort_cv_other_tars(["audio/bn/other/bn_other_10.tar", "audio/bn/other/bn_other_2.tar"]) == [
        "audio/bn/other/bn_other_2.tar", "audio/bn/other/bn_other_10.tar"
    ]

    return sanitize_json_value({
        "mode": "dry_run",
        "experiment_id": plan["experiment_id"],
        "preset": plan.get("preset"),
        "revision": plan["revision"],
        "provenance": prov,
        "plan": plan,
        "lm_self_check": {
            **lm_stats,
            "plain_beam_hyp": plain_hyp,
            "fused_beam_hyp": fused_hyp,
            "rescored_top": rescored[0]["text"] if rescored else "",
        },
        "spec_augment_v2_self_check": {
            "short_120_frames": {"time_masks": adapt_short[0], "max_width": adapt_short[1]},
            "long_600_frames": {"time_masks": adapt_long[0], "max_width": adapt_long[1]},
            "replay_count_for_1000_real": replay_n,
            "rir_prob": plan["training"]["rir_prob"],
            "spec_aug_start_step": plan["training"]["spec_aug_start_step"],
            "aug_start_step": plan["training"]["aug_start_step"],
            "acoustic_aug_prob": plan["training"]["acoustic_aug_prob"],
            "voice_v2_onnx_found": discover_voice_v2_lite_onnx() is not None,
        },
        "ear_v20_self_check": {
            "stratified_mel_stats": strat_summary,
            "balanced_bpe_vocab": bpe_summary,
            "cosine_lr": {"step0": round(lr_start, 8), "warmup_peak": round(lr_peak, 8), "end": round(lr_end, 8)},
            "sc_ctc_layers": plan["architecture"]["sc_ctc_layers"],
            "sc_ctc_weight": plan["architecture"]["sc_ctc_weight"],
            "swa_tail_k": plan["training"]["swa_tail_k"],
            "swa_tail_steps": plan["training"]["swa_tail_steps"],
            "ben10_and_cv17_parsers_ok": bool(b10_ok and cv_ok),
        },
        "watchdog_self_check": {
            "before_start_step_triggered": wd_early["triggered"],
            "first_eval_triggered": wd_first["triggered"],
            "second_consecutive_triggered": wd_second["triggered"],
            "healthy_reset_triggered": wd_healthy.triggered,
        },
        "confidence_histogram_self_check": hist,
        "gates_self_check": {
            "pass_case_passed": keep_dec["gates"]["passed"],
            "pass_case_status": keep_dec["status"],
            "fail_case_passed": discard_dec["gates"]["passed"],
            "fail_case_status": discard_dec["status"],
            "frontier_exp_id": keep_dec["frontier_exp_id"],
            "frontier_subakko_cer_pct": keep_dec["frontier_subakko_cer_pct"],
        },
    })


# ---------------------------------------------------------------------------
# GPU / Runtime SpecAugment v2, Voice v2.0 Replay, Training & Streaming Eval
# ---------------------------------------------------------------------------

def _git_short_commit(repo_dir: Path) -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(repo_dir), capture_output=True, text=True, check=True)
        return res.stdout.strip() or "HEAD"
    except Exception:
        return "HEAD"


def apply_synthetic_rir_mel_torch(
    mel_batch,
    rng: random.Random,
    *,
    valid_lens: list[int] | None = None,
    prob: float = DEFAULT_RIR_PROB,
    decay_range: tuple[float, float] = (0.20, 0.55),
    taps: int = 6,
    renormalize: bool = True,
):
    """Apply optional causal temporal reverberation on [B, T, F] mel batches with per-utterance mean/std renormalization.

    Disabled by default (`prob=0.0`) because step-0 RIR on normalized log-mel caused CTC blank collapse in EXP-EAR-005.
    When explicitly enabled, callers must also gate RIR after `step >= rir_start_step` (default 4000).
    """
    import torch
    import torch.nn.functional as F

    b, t, f = mel_batch.shape
    if t <= taps or prob <= 0.0:
        return mel_batch
    out = mel_batch.clone()
    for i in range(b):
        if rng.random() >= prob:
            continue
        ti = min(t, valid_lens[i]) if valid_lens is not None else t
        if ti <= taps:
            continue
        decay = rng.uniform(decay_range[0], decay_range[1])
        weights = [decay ** k for k in range(taps)]
        w_sum = sum(weights)
        # Causal 1D depthwise temporal kernel (reversed for conv1d cross-correlation)
        ker = torch.tensor(list(reversed([w / w_sum for w in weights])), dtype=out.dtype, device=out.device).view(1, 1, taps).expand(f, 1, taps)
        orig = out[i, :ti, :]
        seq = orig.transpose(0, 1).unsqueeze(0)  # [1, F, ti]
        padded = F.pad(seq, (taps - 1, 0), mode="replicate")
        rev = F.conv1d(padded, ker, groups=f).squeeze(0).transpose(0, 1)
        mix = rng.uniform(0.25, 0.65)
        mixed = (1.0 - mix) * orig + mix * rev
        if renormalize:
            orig_mean = orig.mean(dim=0, keepdim=True)
            orig_std = orig.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
            mix_mean = mixed.mean(dim=0, keepdim=True)
            mix_std = mixed.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
            mixed = (mixed - mix_mean) / mix_std * orig_std + orig_mean
        out[i, :ti, :] = mixed
    return out


def apply_spec_augment_v2_torch(
    mel_batch,
    rng: random.Random,
    *,
    valid_lens: list[int] | None = None,
    freq_masks: int = 2,
    max_f: int = 22,
    min_time_masks: int = 2,
    max_time_masks: int = 10,
    time_mask_density: float = 0.035,
    max_t_ratio: float = 0.08,
):
    """Apply SpecAugment v2 adaptive time-masking + frequency-masking on [B, T, F] mel tensors."""
    b, t, f = mel_batch.shape
    out = mel_batch.clone()
    for i in range(b):
        ti = min(t, valid_lens[i]) if valid_lens is not None else t
        n_tm, max_tw = compute_adaptive_time_mask_params(
            ti,
            min_time_masks=min_time_masks,
            max_time_masks=max_time_masks,
            time_mask_density=time_mask_density,
            max_t_ratio=max_t_ratio,
        )
        for _ in range(freq_masks):
            w = rng.randint(0, min(max_f, f))
            f0 = rng.randint(0, max(0, f - w))
            out[i, :, f0 : f0 + w] = 0.0
        for _ in range(n_tm):
            w = rng.randint(0, min(max_tw, ti))
            t0 = rng.randint(0, max(0, ti - w))
            out[i, t0 : t0 + w, :] = 0.0
    return out


def synthesize_voice_v2_replay_items(
    voice_onnx_path: Path | None,
    heldout_texts: Sequence[str],
    *,
    prompts: Sequence[str] = HARD_PHONEME_BANGLISH_PROMPTS,
    seed: int = 20261208,
    blocklist_path: Path | None = DEFAULT_BLOCKLIST,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Synthesize clean-room hard-phoneme/Banglish replay clips with Voice v2.0 Lite ONNX if available."""
    resolved = discover_voice_v2_lite_onnx(voice_onnx_path)
    if resolved is None:
        return [], {"enabled": False, "reason": "voice_v2_lite_onnx_not_found", "clips": 0, "hours": 0.0}

    try:
        import numpy as np
        from scipy.signal import resample_poly
        from scripts.autoresearch_ear_scale import _fast_log_mel_16k
        from shobdo import VoiceONNX
    except Exception as exc:
        return [], {"enabled": False, "reason": f"runtime_import_unavailable:{type(exc).__name__}", "clips": 0, "hours": 0.0}

    prompt_rows = [{"src": normalize_transcript_nfc(p), "tgt": normalize_transcript_nfc(p)} for p in prompts if str(p).strip()]
    held_rows = [{"src": normalize_transcript_nfc(t), "tgt": normalize_transcript_nfc(t)} for t in heldout_texts if str(t).strip()]
    clean_rows, scrub = filter_leaked_train_rows(prompt_rows, held_rows, blocklist_path=blocklist_path)
    clean_prompts = [r["src"] for r in clean_rows]

    try:
        tts = VoiceONNX(resolved, threads=1)
    except Exception as exc:
        return [], {"enabled": False, "reason": f"voice_load_failed:{type(exc).__name__}", "clips": 0, "hours": 0.0}

    voices = list(tts.meta.get("voices") or ["bd_female", "in_female"])
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    tot_sec = 0.0
    for txt in clean_prompts:
        for v_name in voices:
            for spd in (0.95, 1.05):
                try:
                    wav24, sr = tts.speak(txt, voice=v_name, speed=spd, pitch_shift=rng.uniform(-0.4, 0.4))
                    wav = np.asarray(wav24, dtype=np.float64)
                    if sr != 16000:
                        g = math.gcd(int(sr), 16000)
                        wav = resample_poly(wav, 16000 // g, int(sr) // g)
                    peak = float(np.abs(wav).max()) if wav.size else 0.0
                    if peak < 1e-4:
                        continue
                    wav = (0.95 * wav / peak).astype(np.float32)
                    dur = len(wav) / 16000.0
                    if 0.6 <= dur <= 12.0:
                        mel = _fast_log_mel_16k(wav)
                        if len(mel) >= 24:
                            items.append({"mel": mel, "text": txt, "dur": dur, "source": f"voice_v2_replay_{v_name}"})
                            tot_sec += dur
                except Exception:
                    continue
    return items, {
        "enabled": bool(items),
        "voice_onnx": str(resolved),
        "clean_prompts": len(clean_prompts),
        "scrub": scrub,
        "clips": len(items),
        "hours": round(tot_sec / 3600.0, 3),
    }


def mix_replay_training_pool(
    real_items: list[dict[str, Any]],
    replay_items: list[dict[str, Any]],
    *,
    target_ratio: float = DEFAULT_SYNTH_REPLAY_RATIO,
    seed: int = 20261208,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mix synthetic replay items into the real training pool at `target_ratio` (default 8%)."""
    if not replay_items or not real_items or target_ratio <= 0.0:
        return list(real_items), {"replay_added": 0, "effective_ratio": 0.0}
    n_add = compute_replay_mix_count(len(real_items), target_ratio=target_ratio)
    rng = random.Random(seed)
    added = [replay_items[rng.randrange(len(replay_items))] for _ in range(n_add)]
    combined = list(real_items) + added
    return combined, {
        "replay_added": n_add,
        "effective_ratio": round(n_add / float(len(combined)), 4),
    }


def train_ear_fc22_v13(
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    pieces: list[str],
    out_dir: Path,
    *,
    cfg: EarConfig = EarConfig(),
    steps: int = 22000,
    batch_size: int = 16,
    lr: float = DEFAULT_LR,
    min_lr: float | None = None,
    warmup_steps: int | None = None,
    seed: int = 20261208,
    device: str = "cuda",
    max_minutes: float = 115.0,
    init_from: Path | str | None = None,
    ema_decay: float = DEFAULT_EMA_DECAY,
    rir_prob: float = DEFAULT_RIR_PROB,
    rir_start_step: int = DEFAULT_RIR_START_STEP,
    spec_aug_start_step: int = DEFAULT_SPEC_AUG_START_STEP,
    aug_start_step: int = DEFAULT_AUG_START_STEP,
    acoustic_aug_prob: float = DEFAULT_ACOUSTIC_AUG_PROB,
    sc_ctc_weight: float = DEFAULT_SC_CTC_WEIGHT,
    swa_tail_k: int = DEFAULT_SWA_TAIL_K,
    collapse_watchdog_step: int = DEFAULT_COLLAPSE_WATCHDOG_STEP,
    collapse_watchdog_cer_pct: float = DEFAULT_COLLAPSE_WATCHDOG_CER_PCT,
    collapse_watchdog_patience: int = DEFAULT_COLLAPSE_WATCHDOG_PATIENCE,
) -> tuple[Any, dict[str, Any]]:
    """Train ShobdoEarFC22 with RIR-free default, VTLP/mic-EQ/colored-noise aug, SC-CTC, cosine LR, EMA, top-K SWA, and Watchdog."""
    import torch
    from shobdo_ear.model import ShobdoEarFC22
    from shobdo_ear.train import (
        ModelEMA,
        _atomic_save,
        _load_init_checkpoint,
        add_gaussian_snr_jitter,
        apply_acoustic_robustness_mel,
        compute_sc_ctc_loss,
        evaluate_ear_samples,
        speed_perturb_mel,
    )

    stop_flag = {"hit": False}
    signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("hit", True))
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if dev.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dtype == torch.float16))

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = ShobdoEarFC22(cfg).to(dev)
    warm_tensors = 0
    if init_from and Path(init_from).is_file():
        warm_tensors = _load_init_checkpoint(model, init_from)
        print(f"[ear-v13] Warm-started {warm_tensors}/{len(model.state_dict())} tensors from {init_from}", flush=True)
    ema = ModelEMA(model, decay=ema_decay) if (ema_decay and ema_decay > 0.0) else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
    out_dir.mkdir(parents=True, exist_ok=True)
    swa_dir = out_dir / "swa_tails"
    swa_dir.mkdir(exist_ok=True)

    order = sorted(range(len(train_samples)), key=lambda i: len(train_samples[i]["mel"]))
    buckets = [order[i : i + batch_size] for i in range(0, len(order), batch_size) if len(order[i : i + batch_size]) >= 2]
    t0 = time.time()
    deadline = t0 + max_minutes * 60.0 if max_minutes > 0 else math.inf
    warmup = int(warmup_steps) if warmup_steps is not None else max(200, min(1000, steps // 10))
    resolved_min_lr = float(min_lr) if min_lr is not None else (0.05 * float(lr))
    resolved_swa_k = max(1, int(swa_tail_k))
    tail_steps = set(compute_swa_tail_steps(steps, resolved_swa_k))
    tail_paths: list[Path] = []
    top_k_tails: list[tuple[float, int, Path]] = []
    losses: list[float] = []
    best_wer = 1e9
    best_source = "live"
    step = 0
    bad_streak = 0
    watchdog = BlankCollapseWatchdog(
        start_step=collapse_watchdog_step,
        cer_threshold_pct=collapse_watchdog_cer_pct,
        consecutive_evals=collapse_watchdog_patience,
    )
    model.train()

    while step < steps and not stop_flag["hit"] and time.time() < deadline:
        rng.shuffle(buckets)
        for b_idxs in buckets:
            if step >= steps or stop_flag["hit"] or time.time() >= deadline:
                break
            items = [train_samples[i] for i in b_idxs if len(train_samples[i]["mel"]) >= 24 and len(train_samples[i]["ids"]) >= 1]
            if len(items) < 2:
                continue
            prepared = []
            for it in items:
                raw_len = len(it["mel"])
                rate = rng.choice(SPEED_PERTURB_RATES)
                new_t = max(24, int(round(raw_len * rate))) if abs(rate - 1.0) >= 1e-4 else raw_len
                t_enc = max(1, new_t // 8)
                ids, needed = [], 0
                for tok in it["ids"]:
                    inc = 2 if (ids and ids[-1] == tok) else 1
                    if needed + inc > t_enc:
                        break
                    ids.append(tok)
                    needed += inc
                if ids:
                    prepared.append((it["mel"], rate, new_t, ids, t_enc))
            if len(prepared) < 2:
                continue

            if len(prepared) > 24 and max(x[2] for x in prepared) > 1200:
                prepared = prepared[:24]
            max_t = ((max(x[2] for x in prepared) + 7) // 8) * 8
            mel_t = torch.zeros((len(prepared), max_t, cfg.n_mels), dtype=torch.float32, device=dev)
            in_lens, tgts, tgt_lens, valid_lens = [], [], [], []
            for k, (m_raw, rate, nt, ids, t_enc) in enumerate(prepared):
                mt = torch.as_tensor(m_raw, dtype=torch.float32, device=dev)
                if nt != mt.shape[0]:
                    mt = speed_perturb_mel(mt, rate, target_len=nt)
                cur_t = min(mt.shape[0], max_t)
                mel_t[k, :cur_t] = mt[:cur_t]
                valid_lens.append(cur_t)
                in_lens.append(t_enc)
                tgts.extend(ids)
                tgt_lens.append(len(ids))

            if rir_prob > 0.0 and step >= rir_start_step:
                mel_t = apply_synthetic_rir_mel_torch(mel_t, rng, valid_lens=valid_lens, prob=rir_prob, renormalize=True)
            if acoustic_aug_prob > 0.0 and step >= aug_start_step:
                mel_t = apply_acoustic_robustness_mel(mel_t, rng, valid_lens=valid_lens, prob=acoustic_aug_prob)
            mel_t = add_gaussian_snr_jitter(mel_t, rng, sigma_min=0.01, sigma_max=0.07, valid_lens=valid_lens)
            if step >= spec_aug_start_step:
                mel_t = apply_spec_augment_v2_torch(mel_t, rng, valid_lens=valid_lens)

            tgt_t = torch.tensor(tgts, dtype=torch.long, device=dev)
            in_t = torch.tensor(in_lens, dtype=torch.long, device=dev)
            tl_t = torch.tensor(tgt_lens, dtype=torch.long, device=dev)
            opt.param_groups[0]["lr"] = compute_cosine_lr(
                step, steps, peak_lr=lr, min_lr=resolved_min_lr, warmup_steps=warmup
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                lp, inter = model(mel_t, return_inter=True)
                loss = compute_sc_ctc_loss(lp.float(), [x.float() for x in inter], tgt_t, in_t, tl_t, sc_ctc_weight=sc_ctc_weight)
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                bad_streak += 1
                if bad_streak >= 25:
                    raise RuntimeError(f"Ear v1.3 diverged: {bad_streak} non-finite losses at step {step}")
                continue
            stepped = False
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if math.isfinite(gnorm):
                    scaler.step(opt)
                    bad_streak, stepped = 0, True
                else:
                    bad_streak += 1
                    if bad_streak >= 25:
                        raise RuntimeError(f"Ear v1.3 diverged: {bad_streak} non-finite grad norms at step {step}")
                scaler.update()
            else:
                loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if not math.isfinite(gnorm):
                    bad_streak += 1
                    if bad_streak >= 25:
                        raise RuntimeError(f"Ear v1.3 diverged: {bad_streak} non-finite grad norms at step {step}")
                    continue
                opt.step()
                bad_streak, stepped = 0, True
            if stepped and ema is not None:
                ema.update(model)
            step += 1
            losses.append(loss_val)

            if step % 250 == 0 or step == 1:
                avg_l = sum(losses[-50:]) / min(len(losses), 50)
                print(f"[ear-v13] step={step}/{steps} loss={avg_l:.4f} lr={opt.param_groups[0]['lr']:.2e} elapsed={time.time()-t0:.1f}s", flush=True)
            if step in tail_steps:
                tp = swa_dir / f"tail_{step:06d}.pt"
                _atomic_save({"step": step, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, tp)
                tail_paths.append(tp)
            if step % max(1, min(1500, steps // 8)) == 0 or step == steps:
                live_sd = {k: v.detach().clone() for k, v in model.state_dict().items()} if ema is not None else None
                if ema is not None:
                    ema.copy_to(model)
                v_res = evaluate_ear_samples(model, val_samples[:160], pieces, dev)
                cur_wer = float(v_res["wer_pct"])
                if cur_wer < best_wer:
                    best_wer = cur_wer
                    best_source = "ema" if ema is not None else "live"
                    _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": best_wer, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, out_dir / "best.pt")
                if resolved_swa_k > 3 and cur_wer < 95.0:
                    qualifies = len(top_k_tails) < resolved_swa_k or cur_wer < max(x[0] for x in top_k_tails)
                    if qualifies:
                        tk_path = swa_dir / f"topk_{step:06d}.pt"
                        _atomic_save({"step": step, "val_wer": cur_wer, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, tk_path)
                        top_k_tails.append((cur_wer, step, tk_path))
                        top_k_tails.sort(key=lambda x: (x[0], -x[1]))
                        while len(top_k_tails) > resolved_swa_k:
                            _, _, evicted = top_k_tails.pop()
                            evicted.unlink(missing_ok=True)
                if live_sd is not None:
                    model.load_state_dict(live_sd)
                print(f"[ear-v13 eval] step={step}/{steps} val_cer={v_res['cer_pct']}% val_wer={v_res['wer_pct']}% best_wer={best_wer:.2f}% ({best_source})", flush=True)
                recent_loss = sum(losses[-50:]) / min(len(losses), 50) if losses else None
                wd_obs = watchdog.observe(step, float(v_res["cer_pct"]), recent_loss)
                if wd_obs["triggered"]:
                    print(
                        f"[ear-v13 WATCHDOG] Early CTC blank-collapse termination at step={step}/{steps}: "
                        f"val_cer={v_res['cer_pct']}% (>= {collapse_watchdog_cer_pct}% for {watchdog.consecutive_evals} "
                        f"consecutive evals after step {watchdog.start_step}, recent_loss={recent_loss}); "
                        f"stopping early to save GPU CU!",
                        flush=True,
                    )
                    stop_flag["hit"] = True
                    break
                model.train()

    candidates: list[tuple[str, dict]] = []
    swa_used_count = 0
    if not watchdog.triggered:
        ema_sd = ema.state_dict(model.state_dict()) if ema is not None else None
        if ema_sd is not None:
            candidates.append(("ema_final", ema_sd))
        swa_sources = [p for _, _, p in top_k_tails if p.is_file()] if len(top_k_tails) >= 2 else [p for p in tail_paths if p.is_file()]
        if len(swa_sources) >= 2:
            loaded = [torch.load(tp, map_location="cpu", weights_only=True)["model"] for tp in swa_sources]
            swa_used_count = len(loaded)
            w = 1.0 / len(loaded)
            soup = {k: sum(w * ck[k].float() for ck in loaded).to(loaded[0][k].dtype) for k in loaded[0]}
            candidates.append((f"swa_top{swa_used_count}", soup))
            if ema_sd is not None:
                blend = {k: (0.5 * ema_sd[k].float() + 0.5 * soup[k].float()).to(soup[k].dtype) for k in soup}
                candidates.append((f"ema_swa_top{swa_used_count}_blend", blend))
        for cname, csd in candidates:
            model.load_state_dict(csd)
            vc = evaluate_ear_samples(model.to(dev), val_samples[:160], pieces, dev)
            if vc["wer_pct"] <= best_wer:
                best_wer, best_source = vc["wer_pct"], cname
                _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": best_wer, "model": csd}, out_dir / "best.pt")
        if (out_dir / "best.pt").is_file():
            model.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
    _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": best_wer, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, out_dir / "last.pt")
    return model, {
        "ear_params": sum(p.numel() for p in model.parameters()),
        "steps": step,
        "loss_start_end": [round(losses[0], 4), round(losses[-1], 4)] if losses else [],
        "best_val_wer_pct": round(best_wer, 2),
        "best_source": best_source,
        "ema_decay": float(ema_decay) if ema is not None else 0.0,
        "lr": float(lr),
        "min_lr": float(resolved_min_lr),
        "warmup_steps": int(warmup),
        "sc_ctc_layers": list(cfg.sc_ctc_layers),
        "sc_ctc_weight": float(sc_ctc_weight),
        "swa_tail_k": int(resolved_swa_k),
        "swa_used_count": int(swa_used_count),
        "rir_prob": float(rir_prob),
        "rir_start_step": int(rir_start_step),
        "spec_aug_start_step": int(spec_aug_start_step),
        "aug_start_step": int(aug_start_step),
        "acoustic_aug_prob": float(acoustic_aug_prob),
        "collapse_watchdog": watchdog.summary(),
        "spec_augment_v2": spec_augment_v2_config(
            rir_prob=rir_prob,
            rir_start_step=rir_start_step,
            spec_aug_start_step=spec_aug_start_step,
            ema_decay=ema_decay,
        ),
        "warm_start_tensors": warm_tensors,
        "elapsed_s": round(time.time() - t0, 1),
    }


def _eval_onnx_ear_streaming_v13(
    onnx_path: Path,
    samples: list[dict[str, Any]],
    pieces: list[str],
    cfg: EarConfig,
    mean_vec,
    inv_std_vec,
    *,
    lm: CompactBigramLM | None = None,
    beam_size: int = DEFAULT_BEAM_SIZE,
    lm_weight: float = DEFAULT_LM_WEIGHT,
    word_bonus: float = DEFAULT_WORD_BONUS,
    already_normalized: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Evaluate 320 ms streaming INT8 ONNX across Greedy, Beam-8, and Beam-8 + CompactBigramLM + CTC confidence."""
    import numpy as np
    import onnxruntime as ort
    from shobdo_ear.frontend import LOG_FLOOR, ctc_greedy_decode, ctc_prefix_beam_decode
    from shobdo_ear.train import _edit_dist

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    cache_names = [inp.name for inp in sess.get_inputs() if inp.name != "mel"]

    acc_g = [0, 0, 0, 0]  # cerr, ctot, werr, wtot
    acc_b = [0, 0, 0, 0]
    acc_l = [0, 0, 0, 0]
    total_audio_s = total_wall_s = beam_dec_s = lm_dec_s = 0.0
    total_chunks = n_eval = 0
    g_ex, b_ex, l_ex = [], [], []
    utt_lps: list[list[list[float]]] = []
    utt_accs: list[float] = []

    chunk_f = cfg.chunk_mel_frames
    sh = cfg.cache_shapes()
    pad_vec = ((math.log(LOG_FLOOR) - mean_vec) * inv_std_vec).astype(np.float32)

    for item in samples:
        raw_mel = np.asarray(item["mel"], dtype=np.float32)
        if not already_normalized:
            raw_mel = (raw_mel - mean_vec[None, :]) * inv_std_vec[None, :]
        raw_len = len(raw_mel)
        if raw_len < 16:
            continue
        pad_rem = (-raw_len) % chunk_f
        mel = np.concatenate((raw_mel, np.broadcast_to(pad_vec[None, :], (pad_rem, raw_mel.shape[1]))), axis=0) if pad_rem else raw_mel
        caches = {k: np.zeros(sh[k], dtype=np.float32) for k in cache_names}
        lp_chunks = []
        t0 = time.perf_counter()
        for off in range(0, len(mel), chunk_f):
            outs = sess.run(None, {"mel": mel[off : off + chunk_f][None, :, :].astype(np.float32), **caches})
            lp_chunks.append(outs[0][0])
            caches = {k: outs[i + 1] for i, k in enumerate(cache_names)}
            total_chunks += 1
        total_wall_s += time.perf_counter() - t0
        total_audio_s += float(item.get("dur", raw_len * 0.01))

        lp_all = np.concatenate(lp_chunks, axis=0)[: max(raw_len // 8, 1)]
        lp_list = lp_all.tolist()
        hyp_g = ctc_greedy_decode(lp_all.argmax(axis=-1).tolist(), pieces)
        tb0 = time.perf_counter()
        hyp_b = ctc_prefix_beam_decode(lp_list, pieces, beam_size=beam_size)
        beam_dec_s += time.perf_counter() - tb0
        tl0 = time.perf_counter()
        hyp_l = str(ctc_prefix_beam_with_lm(lp_list, pieces, beam_size=beam_size, lm=lm, lm_weight=lm_weight, word_bonus=word_bonus))
        lm_dec_s += time.perf_counter() - tl0

        ref = normalize_transcript_nfc(item["text"])
        rw = ref.split()
        for acc, hyp in ((acc_g, hyp_g), (acc_b, hyp_b), (acc_l, hyp_l)):
            acc[0] += _edit_dist(list(ref), list(hyp))
            acc[1] += max(len(ref), 1)
            acc[2] += _edit_dist(rw, hyp.split())
            acc[3] += max(len(rw), 1)
        utt_cer = _edit_dist(list(ref), list(hyp_l)) / float(max(len(ref), 1))
        utt_lps.append(lp_list)
        utt_accs.append(max(0.0, 1.0 - min(1.0, utt_cer)))
        n_eval += 1
        if len(g_ex) < 6:
            g_ex.append({"ref": ref, "hyp": hyp_g})
            b_ex.append({"ref": ref, "hyp": hyp_b})
            l_ex.append({"ref": ref, "hyp": hyp_l})

    chunk_ms = round(1000.0 * total_wall_s / max(total_chunks, 1), 2)
    rtf = round(total_wall_s / max(total_audio_s, 1e-6), 4)
    beam_ms = round(1000.0 * beam_dec_s / max(n_eval, 1), 3)
    lm_ms = round(1000.0 * lm_dec_s / max(n_eval, 1), 3)

    greedy_res = {
        "n": n_eval,
        "cer_pct": round(100.0 * acc_g[0] / max(acc_g[1], 1), 2),
        "wer_pct": round(100.0 * acc_g[2] / max(acc_g[3], 1), 2),
        "beam8_cer_pct": round(100.0 * acc_b[0] / max(acc_b[1], 1), 2),
        "beam8_wer_pct": round(100.0 * acc_b[2] / max(acc_b[3], 1), 2),
        "beam8_lm_cer_pct": round(100.0 * acc_l[0] / max(acc_l[1], 1), 2),
        "beam8_lm_wer_pct": round(100.0 * acc_l[2] / max(acc_l[3], 1), 2),
        "beam8_decode_ms_per_utt": beam_ms,
        "beam8_lm_decode_ms_per_utt": lm_ms,
        "cpu_1t_chunk_320ms_ms": chunk_ms,
        "cpu_1t_rtf": rtf,
        "examples": g_ex,
    }
    beam_res = {
        "n": n_eval,
        "beam_size": int(beam_size),
        "cer_pct": greedy_res["beam8_cer_pct"],
        "wer_pct": greedy_res["beam8_wer_pct"],
        "decode_ms_per_utt": beam_ms,
        "cpu_1t_chunk_320ms_ms": chunk_ms,
        "cpu_1t_rtf": rtf,
        "examples": b_ex,
    }
    lm_res = {
        "n": n_eval,
        "beam_size": int(beam_size),
        "lm_weight": float(lm_weight),
        "word_bonus": float(word_bonus),
        "cer_pct": greedy_res["beam8_lm_cer_pct"],
        "wer_pct": greedy_res["beam8_lm_wer_pct"],
        "decode_ms_per_utt": lm_ms,
        "cpu_1t_chunk_320ms_ms": chunk_ms,
        "cpu_1t_rtf": rtf,
        "examples": l_ex,
    }
    conf_hist = compute_ctc_confidence_histogram(utt_lps, blank_id=0, utterance_accuracies=utt_accs)
    return greedy_res, beam_res, lm_res, conf_hist


def build_arg_parser() -> argparse.ArgumentParser:
    colab_root = Path("/content/shobdo")
    default_work = (colab_root / "ear_v13_work") if colab_root.is_dir() else (REPO_ROOT / "work" / "ear_v13")
    default_out = (colab_root / "out") if colab_root.is_dir() else (REPO_ROOT / "out" / "ear_v13")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=sorted(EAR_PRESETS), default=None, help=f"Named Ear frontier preset ({', '.join(sorted(EAR_PRESETS))})")
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU / zero-network pure-Python self-checks")
    p.add_argument("--gpu-name", type=str, default=None, help="Optional GPU label override for --dry-run plan display")
    p.add_argument("--exp-id", default=None)
    p.add_argument("--work-dir", type=Path, default=default_work)
    p.add_argument("--out-dir", type=Path, default=default_out)
    p.add_argument("--results-tsv", type=Path, default=DEFAULT_TSV)
    p.add_argument("--record-ledger", action="store_true")
    p.add_argument("--subak-shards", type=int, default=None)
    p.add_argument("--subak-cap", type=int, default=None, help="0 = uncapped utterances (default 48000 for v1.3, 0 for v2.0)")
    p.add_argument("--indictts-cap", type=int, default=None)
    p.add_argument("--ben10-cap", type=int, default=None)
    p.add_argument("--common-voice-cap", type=int, default=None, help="fsicoli/common_voice_17_0 CC0 Bengali clip cap (0=off, 45000 in v2.0)")
    p.add_argument("--include-subesco", action="store_true", default=None, help="Optionally include CC-BY-4.0 SUBESCO bn-BD emotional speech")
    p.add_argument("--kathbath-cap", type=int, default=None, help="Optional Kathbath Bengali ASR cap if ungated")
    p.add_argument("--max-sec", type=float, default=None, help="Max utterance duration in seconds (12.0 default, 20.0 in v2.0)")
    p.add_argument("--target-hours", type=float, default=None, help="0 = uncapped hours")
    p.add_argument("--mel-stat-samples", type=int, default=None, help="Stratified clip count for mel_mean/mel_inv_std (default 3000)")
    p.add_argument("--balanced-bpe-vocab", action="store_true", default=None, help="Balance multi-domain transcripts for cold-start BPE-1024")
    p.add_argument("--steps", type=int, default=None, help="0 or unset = auto (28000 on A100/L4, 20000 on T4)")
    p.add_argument("--batch-size", type=int, default=None, help="0 or unset = auto (28 on A100/L4, 16 on T4)")
    p.add_argument("--lr", type=float, default=None, help=f"AdamW peak LR (default {DEFAULT_LR})")
    p.add_argument("--min-lr", type=float, default=None, help="Cosine final min LR (default 5% of peak LR; 5e-5 in v2.0)")
    p.add_argument("--warmup-steps", type=int, default=None, help="Linear LR warmup steps (default auto; 2000 in v2.0)")
    p.add_argument("--rir-prob", type=float, default=None, help=f"Optional synthetic mel RIR probability (default {DEFAULT_RIR_PROB}; disabled unless >0 and step>=rir-start-step)")
    p.add_argument("--rir-start-step", type=int, default=None, help=f"Step gate before optional RIR activates (default {DEFAULT_RIR_START_STEP})")
    p.add_argument("--spec-aug-start-step", type=int, default=None, help=f"Step gate before SpecAugment v2 activates (default {DEFAULT_SPEC_AUG_START_STEP})")
    p.add_argument("--aug-start-step", type=int, default=None, help=f"Step gate before VTLP/mic-EQ/colored-noise aug activates (default {DEFAULT_AUG_START_STEP})")
    p.add_argument("--acoustic-aug-prob", type=float, default=None, help="Probability of VTLP+micEQ+gain+colored-noise aug after aug-start-step (0.0 default, 0.65 in v2.0)")
    p.add_argument("--sc-ctc-layers", type=str, default=None, help="Comma-separated SC-CTC depths (default '5,10'; '4,8,12' in v2.0)")
    p.add_argument("--sc-ctc-weight", type=float, default=None, help=f"SC-CTC auxiliary loss weight (default {DEFAULT_SC_CTC_WEIGHT}; 0.30 in v2.0)")
    p.add_argument("--swa-tail-k", type=int, default=None, help=f"Top-K tail SWA checkpoints (default {DEFAULT_SWA_TAIL_K}; 8 in v2.0)")
    p.add_argument("--collapse-watchdog-step", type=int, default=None, help=f"Early blank-collapse watchdog start step (default {DEFAULT_COLLAPSE_WATCHDOG_STEP}; 0=disabled)")
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--beam-size", type=int, default=DEFAULT_BEAM_SIZE)
    p.add_argument("--lm-weight", type=float, default=DEFAULT_LM_WEIGHT)
    p.add_argument("--word-bonus", type=float, default=DEFAULT_WORD_BONUS)
    p.add_argument("--synth-replay-ratio", type=float, default=None)
    p.add_argument("--voice-onnx", type=Path, default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--init-from", type=Path, default=None)
    return p


def apply_ear_preset_to_args(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve optional --preset defaults onto parsed CLI args while honoring explicit CLI overrides."""
    preset_cfg: dict[str, Any] = {}
    if getattr(args, "preset", None):
        pkey = str(args.preset).strip()
        if pkey not in EAR_PRESETS:
            raise ValueError(f"Unknown Ear preset {pkey!r}; expected one of {sorted(EAR_PRESETS)}")
        preset_cfg = EAR_PRESETS[pkey]
    args.revision = str(preset_cfg.get("revision", EAR_REVISION))
    if args.exp_id is None:
        args.exp_id = str(preset_cfg.get("exp_id", EXPERIMENT_ID))
    if args.subak_shards is None:
        args.subak_shards = int(preset_cfg.get("subak_shards", 36))
    if args.subak_cap is None:
        args.subak_cap = int(preset_cfg.get("subak_cap", 48000))
    if args.indictts_cap is None:
        args.indictts_cap = int(preset_cfg.get("indictts_cap", 12000))
    if args.ben10_cap is None:
        args.ben10_cap = int(preset_cfg.get("ben10_cap", 1500))
    if args.common_voice_cap is None:
        args.common_voice_cap = int(preset_cfg.get("common_voice_cap", 0))
    if args.include_subesco is None:
        args.include_subesco = bool(preset_cfg.get("include_subesco", False))
    if args.kathbath_cap is None:
        args.kathbath_cap = int(preset_cfg.get("kathbath_cap", 0))
    if args.max_sec is None:
        args.max_sec = float(preset_cfg.get("max_sec", DEFAULT_MAX_SEC))
    if args.target_hours is None:
        args.target_hours = float(preset_cfg.get("target_hours", 120.0))
    if args.mel_stat_samples is None:
        args.mel_stat_samples = int(preset_cfg.get("mel_stat_samples", DEFAULT_MEL_STAT_SAMPLES))
    if args.balanced_bpe_vocab is None:
        args.balanced_bpe_vocab = bool(preset_cfg.get("balanced_bpe_vocab", False))
    if args.steps is None:
        args.steps = int(preset_cfg.get("steps", 0))
    if args.batch_size is None:
        args.batch_size = int(preset_cfg.get("batch_size", 0))
    if args.lr is None:
        args.lr = float(preset_cfg.get("lr", DEFAULT_LR))
    if args.min_lr is None:
        args.min_lr = float(preset_cfg["min_lr"]) if "min_lr" in preset_cfg else None
    if args.warmup_steps is None:
        args.warmup_steps = int(preset_cfg["warmup_steps"]) if "warmup_steps" in preset_cfg else None
    if args.rir_prob is None:
        args.rir_prob = float(preset_cfg.get("rir_prob", DEFAULT_RIR_PROB))
    if args.rir_start_step is None:
        args.rir_start_step = int(preset_cfg.get("rir_start_step", DEFAULT_RIR_START_STEP))
    if args.spec_aug_start_step is None:
        args.spec_aug_start_step = int(preset_cfg.get("spec_aug_start_step", DEFAULT_SPEC_AUG_START_STEP))
    if args.aug_start_step is None:
        args.aug_start_step = int(preset_cfg.get("aug_start_step", DEFAULT_AUG_START_STEP))
    if args.acoustic_aug_prob is None:
        args.acoustic_aug_prob = float(preset_cfg.get("acoustic_aug_prob", DEFAULT_ACOUSTIC_AUG_PROB))
    args.sc_ctc_layers = parse_sc_ctc_layers(
        args.sc_ctc_layers if args.sc_ctc_layers is not None else preset_cfg.get("sc_ctc_layers", DEFAULT_SC_CTC_LAYERS)
    )
    if args.sc_ctc_weight is None:
        args.sc_ctc_weight = float(preset_cfg.get("sc_ctc_weight", DEFAULT_SC_CTC_WEIGHT))
    if args.swa_tail_k is None:
        args.swa_tail_k = int(preset_cfg.get("swa_tail_k", DEFAULT_SWA_TAIL_K))
    if args.collapse_watchdog_step is None:
        args.collapse_watchdog_step = int(preset_cfg.get("collapse_watchdog_step", DEFAULT_COLLAPSE_WATCHDOG_STEP))
    if args.ema_decay is None:
        args.ema_decay = float(preset_cfg.get("ema_decay", DEFAULT_EMA_DECAY))
    if args.synth_replay_ratio is None:
        args.synth_replay_ratio = float(preset_cfg.get("synth_replay_ratio", DEFAULT_SYNTH_REPLAY_RATIO))
    if args.max_minutes is None:
        args.max_minutes = float(preset_cfg.get("max_minutes", 115.0))
    return args


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return apply_ear_preset_to_args(build_arg_parser().parse_args(argv))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        res = run_dry_run_self_checks(tsv_path=args.results_tsv, args=args)
        print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return 0

    t0 = time.time()
    verify_ear_v13_provenance()
    from scripts.autoresearch_ear_scale import (
        _ensure_pkgs,
        _load_scale_asr_corpora,
        _system_ram_gb,
        compute_stratified_mel_stats,
    )

    _ensure_pkgs()
    import numpy as np
    import onnx
    import sentencepiece as spm
    import torch
    from shobdo_ear.export import export_ear_streaming_onnx
    from shobdo_ear.train import evaluate_ear_samples
    from shobdo_ear.vocab import train_ear_bpe_vocab
    from shobdo_interp.ear import ear_ctc_spike_summary

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    is_fast = any(tag in str(gpu_name).upper() for tag in ("A100", "L4", "H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
    resolved_revision = getattr(args, "revision", EAR_REVISION)
    print(
        f"[ear-{resolved_revision}] Starting {args.exp_id} on {gpu_name} "
        f"(RAM={_system_ram_gb():.1f}GB, sc_ctc={args.sc_ctc_layers}@{args.sc_ctc_weight}, "
        f"max_sec={args.max_sec}s, cv_cap={args.common_voice_cap}, ben10_cap={args.ben10_cap})",
        flush=True,
    )

    ram_gb = _system_ram_gb()
    eff_subak_cap = int(args.subak_cap)
    eff_ben10_cap = int(args.ben10_cap)
    eff_cv_cap = int(args.common_voice_cap)
    if ram_gb < 18.0:
        eff_subak_cap = min(eff_subak_cap, 16000) if eff_subak_cap > 0 else 16000
        eff_ben10_cap = min(eff_ben10_cap, 4000) if eff_ben10_cap > 0 else 4000
        eff_cv_cap = min(eff_cv_cap, 6000) if eff_cv_cap > 0 else 6000
        print(
            f"[ear-{resolved_revision}] Tight RAM guard ({ram_gb:.1f}GB < 18GB): "
            f"capped subak={eff_subak_cap}, ben10={eff_ben10_cap}, cv={eff_cv_cap}",
            flush=True,
        )
    elif ram_gb < 28.0 and (eff_cv_cap > 15000 or eff_subak_cap == 0):
        eff_cv_cap = min(eff_cv_cap, 15000)
        eff_ben10_cap = min(eff_ben10_cap, 5000)
        if eff_subak_cap == 0:
            eff_subak_cap = 35000
        print(f"[ear-{resolved_revision}] RAM guard ({ram_gb:.1f}GB < 28GB): capped subak={eff_subak_cap}, ben10={eff_ben10_cap}, cv={eff_cv_cap}", flush=True)

    data = _load_scale_asr_corpora(
        args.work_dir,
        subak_shards=args.subak_shards,
        subak_cap=eff_subak_cap,
        indictts_cap=args.indictts_cap,
        ben10_cap=eff_ben10_cap,
        common_voice_cap=eff_cv_cap,
        target_hours=args.target_hours,
        max_sec=args.max_sec,
        include_subesco=bool(getattr(args, "include_subesco", False)),
        kathbath_cap=int(getattr(args, "kathbath_cap", 0) or 0),
    )
    train_items, val_items, test_sets = data["train"], data["val"], data["tests"]
    del data
    gc.collect()
    heldout_texts = [x["text"] for x in val_items] + [x["text"] for items in test_sets.values() for x in items]

    # 1. Optional Voice v2.0 synthetic hard-phoneme / Banglish replay
    replay_items, replay_summary = synthesize_voice_v2_replay_items(args.voice_onnx, heldout_texts)
    train_mixed, mix_info = mix_replay_training_pool(train_items, replay_items, target_ratio=args.synth_replay_ratio)
    replay_summary.update(mix_info)
    print(f"[ear-{resolved_revision}] Voice v2.0 synthetic replay: {replay_summary}", flush=True)

    # 2. Build clean-room de-leaked CompactBigramLM (<300 KB JSON)
    lm, lm_summary = build_clean_room_ear_lm([x["text"] for x in train_mixed], heldout_texts)
    print(f"[ear-{resolved_revision}] CompactBigramLM ready: {lm_summary}", flush=True)

    # 3. Compute stratified log-mel normalization stats across ALL sources & fresh BPE-1024 vocab
    mean_vec, inv_std_vec, mel_stat_summary = compute_stratified_mel_stats(
        train_mixed, total_n=args.mel_stat_samples
    )
    print(f"[ear-{resolved_revision}] Stratified mel stats: {mel_stat_summary}", flush=True)
    gc.collect()

    vocab_dir = args.work_dir / "vocab"
    vocab_dir.mkdir(parents=True, exist_ok=True)
    corpus_txt = vocab_dir / "train_transcripts.txt"
    if args.balanced_bpe_vocab:
        bpe_texts, bpe_vocab_summary = build_balanced_bpe_corpus_texts(train_mixed)
    else:
        bpe_texts = [x["text"] for x in train_mixed]
        bpe_vocab_summary = {"total_lines": len(bpe_texts), "balanced": False}
    corpus_txt.write_text("\n".join(bpe_texts) + "\n", encoding="utf-8")
    del bpe_texts
    vocab_json_p = train_ear_bpe_vocab(corpus_txt, vocab_dir, vocab_size=1025)
    pieces = json.loads(vocab_json_p.read_text(encoding="utf-8"))["pieces"]
    sp = spm.SentencePieceProcessor(model_file=str(vocab_dir / "shobdo_ear_bpe1024.model"))

    def _normalize_inplace(items: list[dict], *, require_ids: bool = True) -> list[dict]:
        out = []
        seen_ids: set[int] = set()
        while items:
            it = items.pop()
            if len(it["mel"]) < 24:
                continue
            obj_id = id(it)
            if obj_id not in seen_ids:
                ids = [i for i in sp.encode(it["text"], out_type=int) if 0 < i < len(pieces)]
                if require_ids and not ids:
                    continue
                it["mel"] = ((it["mel"].astype(np.float32) - mean_vec[None, :]) * inv_std_vec[None, :]).astype(np.float16)
                it["ids"] = ids
                seen_ids.add(obj_id)
            elif require_ids and not it.get("ids"):
                continue
            out.append(it)
        out.reverse()
        return out

    tr_prep = _normalize_inplace(train_mixed, require_ids=True)
    va_prep = _normalize_inplace(val_items, require_ids=True)
    te_prep = {k: _normalize_inplace(v, require_ids=False) for k, v in test_sets.items()}
    del train_items, val_items, test_sets
    gc.collect()

    # 4. Train ShobdoEarFC22 with RIR-free default + VTLP/mic-EQ/colored-noise + SC-CTC + EMA + Top-K SWA + Watchdog
    cfg = EarConfig(vocab_size=len(pieces), sc_ctc_layers=args.sc_ctc_layers)
    steps = args.steps if args.steps > 0 else (28000 if is_fast else 20000)
    batch_size = args.batch_size if args.batch_size > 0 else (28 if is_fast else 16)
    g_up = str(gpu_name or "").upper()
    is_h100_a100 = any(tag in g_up for tag in ("A100", "H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
    is_l4 = "L4" in g_up
    if getattr(args, "preset", None) in ("exp_ear_010_h100", "exp_ear_012_h100") and not is_h100_a100:
        if is_l4:
            batch_size = min(batch_size, 32)
            steps = min(steps, 32000)
        else:
            batch_size = min(batch_size, 16)
            steps = min(steps, 20000)
        print(f"[ear-{resolved_revision}] GPU-adaptive schedule on {gpu_name}: steps={steps}, batch_size={batch_size}", flush=True)
    model, tr_info = train_ear_fc22_v13(
        tr_prep,
        va_prep,
        pieces,
        args.work_dir / "ear_v13_run",
        cfg=cfg,
        steps=steps,
        batch_size=batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        max_minutes=args.max_minutes,
        init_from=args.init_from,
        ema_decay=args.ema_decay,
        rir_prob=args.rir_prob,
        rir_start_step=args.rir_start_step,
        spec_aug_start_step=args.spec_aug_start_step,
        aug_start_step=args.aug_start_step,
        acoustic_aug_prob=args.acoustic_aug_prob,
        sc_ctc_weight=args.sc_ctc_weight,
        swa_tail_k=args.swa_tail_k,
        collapse_watchdog_step=args.collapse_watchdog_step,
    )
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError(f"Non-finite weights detected in ShobdoEarFC22 {resolved_revision} before export")

    if (tr_info.get("collapse_watchdog") or {}).get("triggered"):
        print(
            f"[ear-{resolved_revision}] Watchdog triggered early blank-collapse exit at step={tr_info['steps']}; "
            f"writing DISCARD telemetry and skipping slow beam+LM evals to conserve GPU CU.",
            flush=True,
        )
        early_payload: dict[str, Any] = {
            "family": "ear_v1",
            "revision": resolved_revision,
            "experiment_id": args.exp_id,
            "experiment_ids": [args.exp_id],
            "preset": args.preset,
            "training_mode": f"ear_{resolved_revision}_early_blank_collapse_terminated",
            "gpu": gpu_name,
            "elapsed_s": round(time.time() - t0, 1),
            "train_utterances": len(tr_prep),
            "train_hours": round(sum(x["dur"] for x in tr_prep) / 3600.0, 2),
            "source_hours": data["source_hours"],
            "mel_stat_summary": mel_stat_summary,
            "bpe_vocab_summary": bpe_vocab_summary,
            "leakage_violations": int(data["leakage_violations"]) + int(lm_summary["leakage_violations"]),
            "params": tr_info["ear_params"],
            "training": tr_info,
            "collapse_watchdog": tr_info["collapse_watchdog"],
            "lm_summary": lm_summary,
            "synth_replay_summary": replay_summary,
        }
        decision = decide_ear_v13_experiment(early_payload, tsv_path=args.results_tsv, exp_id=args.exp_id, commit=_git_short_commit(REPO_ROOT))
        early_payload["ear_v13_gates"] = decision["gates"]
        early_payload["karpathy_decision"] = decision
        write_strict_json(args.out_dir / "ear_v1.json", early_payload)
        return 0

    # 5. Bit-exact streaming parity gate (<= 1e-3)
    model.cpu().eval()
    with torch.inference_mode():
        probe_mel = torch.randn(1, cfg.chunk_mel_frames * 6, cfg.n_mels)
        full_lp = model(probe_mel)
        sh = cfg.cache_shapes()
        ck, cv, cc, cl = (torch.zeros(*sh[k]) for k in ("cache_k", "cache_v", "cache_conv", "cache_len"))
        cs1, cs2, cs3 = (torch.zeros(*sh[k]) for k in ("cache_s1", "cache_s2", "cache_s3"))
        chunks_lp = []
        for s in range(0, probe_mel.shape[1], cfg.chunk_mel_frames):
            lp_c, ck, cv, cc, cl, cs1, cs2, cs3 = model(probe_mel[:, s : s + cfg.chunk_mel_frames, :], ck, cv, cc, cl, cs1, cs2, cs3)
            chunks_lp.append(lp_c)
        parity_max_err = float((full_lp - torch.cat(chunks_lp, dim=1)).abs().max().item())
        if parity_max_err > DEFAULT_MAX_PARITY_ERR:
            raise RuntimeError(f"Ear v1.3 streaming parity violated: {parity_max_err} > {DEFAULT_MAX_PARITY_ERR}")

    # 6. Export Selective MatMul-only INT8 ONNX + CompactBigramLM JSON + Drop-In Bundle
    exp_dir = args.out_dir / "ear_v1_models"
    exp_dir.mkdir(parents=True, exist_ok=True)
    ear_int8 = exp_dir / "shobdo-ear-fc22-int8.onnx"
    qres = export_ear_streaming_onnx(model, ear_int8)
    onnx_g = onnx.load(str(ear_int8))
    qres["conv_integer_nodes"] = sum(1 for n in onnx_g.graph.node if n.op_type == "ConvInteger")

    lm_path = exp_dir / "shobdo-ear-lm.json"
    lm_bytes = lm.save(lm_path)
    lm_summary["json_bytes"] = lm_bytes
    lm_summary["json_kb"] = round(lm_bytes / 1024.0, 2)

    meta = {
        "model": "shobdo-ear-fc22",
        "version": resolved_revision.lstrip("v"),
        "experiment_id": args.exp_id,
        "onnx_file": ear_int8.name,
        "lm_file": lm_path.name,
        "lm_weight_default": float(args.lm_weight),
        "word_bonus_default": float(args.word_bonus),
        "vocab_size": len(pieces),
        "blank_id": 0,
        "beam_size_default": int(args.beam_size),
        "pieces": pieces,
        "cache_shapes": {k: list(v) for k, v in cfg.cache_shapes().items()},
        "streaming_parity_max_err": parity_max_err,
        "mel_mean": [round(float(v), 6) for v in mean_vec.tolist()],
        "mel_inv_std": [round(float(v), 6) for v in inv_std_vec.tolist()],
        **cfg.to_dict(),
    }
    write_strict_json(exp_dir / "shobdo-ear-meta.json", meta)

    # 7. Evaluate FP32 + Streaming INT8 (Greedy, Beam-8, Beam-8 + CompactBigramLM) + CTC Confidence Histograms
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_gpu = model.to(dev).eval()
    bench_fp32, bench_fp32_b8 = {}, {}
    bench_int8, bench_int8_b8, bench_int8_lm, conf_hists = {}, {}, {}, {}
    for name, items in te_prep.items():
        if not items:
            continue
        fp_g = evaluate_ear_samples(model_gpu, items, pieces, dev, beam_size=1)
        fp_b = evaluate_ear_samples(model_gpu, items, pieces, dev, beam_size=args.beam_size)
        fp_g["beam8_cer_pct"] = fp_b["cer_pct"]
        fp_g["beam8_wer_pct"] = fp_b["wer_pct"]
        bench_fp32[name], bench_fp32_b8[name] = fp_g, fp_b
        i8_g, i8_b, i8_l, chist = _eval_onnx_ear_streaming_v13(
            ear_int8,
            items[:200],
            pieces,
            cfg,
            mean_vec,
            inv_std_vec,
            lm=lm,
            beam_size=args.beam_size,
            lm_weight=args.lm_weight,
            word_bonus=args.word_bonus,
            already_normalized=True,
        )
        bench_int8[name], bench_int8_b8[name], bench_int8_lm[name], conf_hists[name] = i8_g, i8_b, i8_l, chist
        print(
            f"[ear-v13] EVAL {name}: INT8 Greedy={i8_g['cer_pct']}% Beam8={i8_b['cer_pct']}% "
            f"Beam8+LM={i8_l['cer_pct']}% ECE={chist['ece']} RTF={i8_g['cpu_1t_rtf']}",
            flush=True,
        )

    sample_lp = []
    if te_prep.get("fleurs_bn_test"):
        with torch.inference_mode():
            m0 = torch.as_tensor(te_prep["fleurs_bn_test"][0]["mel"], dtype=torch.float32, device=dev)[None]
            sample_lp = model_gpu(m0)[0].cpu().float().tolist()
    interp = ear_ctc_spike_summary(sample_lp) if sample_lp else {}

    bundle_p = args.out_dir / "ear_v1_bundle.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        for p in sorted(exp_dir.glob("*")):
            if p.is_file():
                tf.add(p, arcname=p.name)

    ref_int8 = bench_int8.get("subakko_bd_test") or bench_int8.get("fleurs_bn_test") or {}
    payload: dict[str, Any] = {
        "family": "ear_v1",
        "revision": resolved_revision,
        "experiment_id": args.exp_id,
        "experiment_ids": [args.exp_id],
        "preset": args.preset,
        "training_mode": (
            "ear_v20_full_subak_ben10_cv17_stratified_vtlp_eq_sc_ctc3_ema9995_top8swa"
            if resolved_revision == EAR_V20_REVISION
            else "ear_v13_rir_free_specaug_v2_snr_ema999_voice_replay_compact_bigram_lm"
        ),
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "train_utterances": len(tr_prep),
        "train_hours": round(sum(x["dur"] for x in tr_prep) / 3600.0, 2),
        "source_hours": data["source_hours"],
        "mel_stat_summary": mel_stat_summary,
        "bpe_vocab_summary": bpe_vocab_summary,
        "leakage_violations": int(data["leakage_violations"]) + int(lm_summary["leakage_violations"]),
        "streaming_parity_max_err": parity_max_err,
        "params": tr_info["ear_params"],
        "cache_ram_mb": round(cfg.cache_ram_bytes(dtype_bytes=2) / 1e6, 2),
        "training": tr_info,
        "canary_sc_ctc_loss_start_end": tr_info["loss_start_end"],
        "lm_summary": lm_summary,
        "synth_replay_summary": replay_summary,
        "onnx_export": qres,
        "cpu_1t_chunk_320ms_latency_ms": ref_int8.get("cpu_1t_chunk_320ms_ms", 0.0),
        "cpu_1t_rtf": ref_int8.get("cpu_1t_rtf", 0.0),
        "benchmarks_fp32": bench_fp32,
        "benchmarks_fp32_beam8": bench_fp32_b8,
        "benchmarks_streaming_int8": bench_int8,
        "benchmarks_streaming_int8_beam8": bench_int8_b8,
        "benchmarks_streaming_int8_beam8_lm": bench_int8_lm,
        "ctc_confidence_histograms": conf_hists,
        "interpretability": interp,
    }
    decision = decide_ear_v13_experiment(payload, tsv_path=args.results_tsv, exp_id=args.exp_id, commit=_git_short_commit(REPO_ROOT))
    payload["ear_v13_gates"] = decision["gates"]
    payload["karpathy_decision"] = decision
    write_strict_json(args.out_dir / "ear_v1.json", payload)

    if args.record_ledger and args.results_tsv.is_file():
        r = decision["tsv_row"]
        append_experiment(
            ExperimentRow(
                exp_id=r["exp_id"], track=r["track"], commit=r["commit"], gpu=r["gpu"],
                budget_s=float(r["budget_s"]), primary_metric=r["primary_metric"],
                primary_val=float(r["primary_val"]), secondary_summary=r["secondary_summary"],
                onnx_mb=float(r["onnx_mb"]), status=r["status"], description=r["description"],
            ),
            tsv_path=args.results_tsv,
        )
    print(f"[ear-v13] DONE decision={decision['status']} SUBAK={decision['candidate_subakko_cer_pct']}% (frontier={decision['frontier_subakko_cer_pct']}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
