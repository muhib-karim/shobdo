"""EXP-EAR-005 / EXP-EAR-007 (Karpathy AutoResearch): ShobdoEar-FC22 v1.3 Clean-Room Scale + CompactBigramLM + SpecAugment v2."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import copy
import gc
import json
import math
from pathlib import Path
import random
import signal
import sys
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._train_core import (
    cosine_lr_with_warmup as _core_cosine_lr,
    git_short_commit as _git_short_commit,
    sanitize_json_value,
    write_strict_json,
    write_tar_gz_from_dir,
)
from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_registered_source, assert_zero_leakage, filter_leaked_train_rows
from scripts.autoresearch_ledger import DEFAULT_TSV, ExperimentRow, append_experiment, best_by_track, decide_keep_or_discard, load_results
from shobdo_ear import EarConfig
from shobdo_ear.lm_rescore import DEFAULT_MAX_LM_BYTES, CompactBigramLM, ctc_prefix_beam_with_lm, rescore_ctc_beam_hypotheses
from shobdo_ear.vocab import normalize_transcript_nfc

EXPERIMENT_ID, EAR_REVISION, TRACK = "EXP-EAR-005", "v1.3", "ear"
VERIFIED_PUBLIC_CORPORA: tuple[str, ...] = ("SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali", "bengaliAI/Ben-10", "fsicoli/common_voice_17_0", "google/fleurs")
EAR_V20_REVISION = "v2.0"
DEFAULT_SC_CTC_LAYERS: tuple[int, ...] = (5, 10)
DEFAULT_SC_CTC_WEIGHT, DEFAULT_AUG_START_STEP, DEFAULT_ACOUSTIC_AUG_PROB = 0.15, 2000, 0.0
DEFAULT_SWA_TAIL_K, DEFAULT_MAX_SEC, DEFAULT_MEL_STAT_SAMPLES = 3, 12.0, 3000
DEFAULT_MAX_ONNX_BYTES, DEFAULT_MAX_ONNX_MB, DEFAULT_MAX_PARITY_ERR = 25_000_000, 25.0, 1e-3
DEFAULT_FRONTIER_SUBAK_CER_PCT, DEFAULT_EMA_DECAY, DEFAULT_LR = 16.59, 0.999, 1.5e-3
DEFAULT_RIR_PROB, DEFAULT_RIR_START_STEP, DEFAULT_SPEC_AUG_START_STEP = 0.0, 4000, 1200
DEFAULT_COLLAPSE_WATCHDOG_STEP, DEFAULT_COLLAPSE_WATCHDOG_CER_PCT, DEFAULT_COLLAPSE_WATCHDOG_PATIENCE = 4500, 98.0, 2
DEFAULT_SYNTH_REPLAY_RATIO, DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS, DEFAULT_BEAM_SIZE = 0.08, 0.25, 0.15, 8
SPEED_PERTURB_RATES: tuple[float, ...] = (0.9, 1.0, 1.1)

_EAR_V20_BASE: dict[str, Any] = {
    "revision": EAR_V20_REVISION, "steps": 80000, "batch_size": 64, "lr": 2.0e-3, "min_lr": 5.0e-5, "warmup_steps": 2000,
    "rir_prob": 0.0, "rir_start_step": 4000, "spec_aug_start_step": 1500, "aug_start_step": 2000, "acoustic_aug_prob": 0.65,
    "sc_ctc_layers": (4, 8, 12), "sc_ctc_weight": 0.30, "swa_tail_k": 8, "subak_shards": 47, "subak_cap": 0, "indictts_cap": 20000,
    "ben10_cap": 15000, "common_voice_cap": 45000, "max_sec": 20.0, "target_hours": 0.0, "synth_replay_ratio": 0.05,
    "ema_decay": 0.9995, "collapse_watchdog_step": 4500, "mel_stat_samples": 3000, "balanced_bpe_vocab": True, "cold_start": True,
}
EAR_PRESETS: dict[str, dict[str, Any]] = {
    "exp_ear_007_a100": {
        "exp_id": "EXP-EAR-007", "preset": "exp_ear_007_a100", "revision": EAR_REVISION, "steps": 28000, "batch_size": 32, "lr": 1.5e-3,
        "rir_prob": 0.0, "rir_start_step": 4000, "spec_aug_start_step": 1200, "subak_shards": 36, "target_hours": 100.0,
        "synth_replay_ratio": 0.05, "ema_decay": 0.999, "max_minutes": 105.0, "collapse_watchdog_step": 4500,
        "description": "Ear v1.3 A100/L4 RIR-free frontier (EXP-EAR-007): 100h clean-room scale (36 SUBAK shards) + 28k steps bsz=32 lr=1.5e-3 rir_prob=0.0 spec_aug_start=1200 replay=5% EMA=0.999 + Early Blank-Collapse Watchdog (>=4500) + CompactBigramLM shallow fusion inside 105m",
    },
    "exp_ear_008_a100": {
        "exp_id": "EXP-EAR-008", "preset": "exp_ear_008_a100", "revision": "v1.4", "steps": 42000, "batch_size": 32, "lr": 1.5e-3, "min_lr": 7.5e-5,
        "warmup_steps": 1000, "rir_prob": 0.0, "rir_start_step": 4000, "spec_aug_start_step": 1200, "aug_start_step": 2000,
        "acoustic_aug_prob": 0.0, "sc_ctc_layers": (5, 10), "sc_ctc_weight": 0.15, "swa_tail_k": 3, "subak_shards": 47, "subak_cap": 48000,
        "indictts_cap": 12000, "ben10_cap": 1500, "common_voice_cap": 0, "max_sec": 12.0, "target_hours": 135.0,
        "synth_replay_ratio": 0.05, "ema_decay": 0.999, "max_minutes": 175.0, "collapse_watchdog_step": 4500, "mel_stat_samples": 3000, "balanced_bpe_vocab": False,
        "description": "Ear v1.4 A100/L4 full-SUBAK frontier (EXP-EAR-008): 47/47 SUBAK shards + IndicTTS + Ben-10 + 5% Voice replay, 42k steps bsz=32 lr=1.5e-3 rir_prob=0.0 EMA=0.999 inside 175m",
    },
    "exp_ear_010_h100": {
        "exp_id": "EXP-EAR-010", "preset": "exp_ear_010_h100", **_EAR_V20_BASE, "max_minutes": 175.0,
        "description": "Ear v2.0 H100/A100 frontier (EXP-EAR-010): ALL 47 SUBAK shards (max_sec=20s, uncapped ~175h) + IndicTTS + ALL Ben-10 folder_1+2 (<=15k CC0) + CommonVoice 17.0 bn (<=45k CC0 crowd-mic), stratified 3000-clip mel stats, cold-start balanced BPE-1024, bsz=64 bf16 80k steps lr=2.0e-3->5e-5 cosine (warmup=2000), EMA=0.9995, top-8 tail SWA, SC-CTC (4,8,12)@0.30, VTLP+micEQ+gain+colored-noise (aug_start=2000, rir_prob=0.0), spec_aug_start=1500, 175m",
    },
    "exp_ear_012_h100": {
        "exp_id": "EXP-EAR-012", "preset": "exp_ear_012_h100", **_EAR_V20_BASE, "include_subesco": True, "kathbath_cap": 20000, "max_minutes": 155.0,
        "description": "Ear v2.0 H100/A100 Extreme Scale (EXP-EAR-012): OOM-safe dynamic micro-batching + ALL 47 SUBAK (20s) + IndicTTS + Ben-10 f1+f2 + CommonVoice 17.0 bn (<=45k) + SUBESCO + optional Kathbath + 5% Voice replay, stratified 3k mel stats, balanced BPE-1024, bsz=64 bf16 80k steps, SC-CTC (4,8,12)@0.30, top-8 SWA, 155m",
    },
}

HARD_PHONEME_BANGLISH_PROMPTS: tuple[str, ...] = (
    "আজ সকাল নয়টা ত্রিশ মিনিটে office meeting শুরু হবে", "অনুগ্রহ করে নতুন PDF report টা WhatsApp এ পাঠিয়ে দিন",
    "আমাদের production server deploy এর deadline আগামীকাল বিকেল পাঁচটায়", "ডাক্তার সাহেব hospital থেকে prescription email করে দিয়েছেন",
    "বিশ্ববিদ্যালয়ের project এর জন্য laptop এবং browser update করতে হবে", "ব্যাংক card থেকে দুই হাজার পাঁচশো টাকা payment সফল হয়েছে",
    "আপনার online order এর delivery আগামী চব্বিশ ঘণ্টার মধ্যে পৌঁছাবে", "বিজ্ঞান ও প্রযুক্তির উন্নতিতে বাংলাদেশের শিক্ষার্থীরা এগিয়ে যাচ্ছে",
    "বৃষ্টির দিনে রাস্তায় গাড়ি চালানোর সময় সাবধানতা অবলম্বন করুন", "পশ্চিমবঙ্গ এবং ঢাকার সংস্কৃতিতে বাংলা ভাষার ঐতিহ্য অত্যন্ত সমৃদ্ধ",
    "চাঁদের আলোয় নদীর পাড়ে বাতাস বইছে এবং পাখিরা গান গাইছে", "নতুন software version download এবং upload করার গতি অনেক বেড়েছে",
    "আগামী সোমবার college এবং university এর পরীক্ষা অনুষ্ঠিত হবে", "রেলওয়ে ticket booking এর জন্য phone number verify করতে হবে",
    "ক্ষুদ্র ও মাঝারি উদ্যোক্তাদের জন্য বিশেষ ঋণ সুবিধা ঘোষণা করা হয়েছে", "তত্ত্বাবধায়ক দলের সদস্যরা সম্পূর্ণ প্রতিবেদনটি পর্যালোচনা করেছেন",
    "ষোলো ডিসেম্বর বিজয় দিবস উপলক্ষে বিশেষ সাংস্কৃতিক অনুষ্ঠান রয়েছে", "গুরুত্বপূর্ণ document backup রাখতে cloud storage ব্যবহার করুন",
    "ক্লায়েন্ট এর feedback অনুযায়ী design এবং code ঠিক করা হয়েছে", "পঞ্চাশ শতাংশ ছাড়ে বইমেলার নতুন সংস্করণ সংগ্রহ করা যাচ্ছে",
    "চিকিৎসক এবং নার্সদের অক্লান্ত পরিশ্রমে রোগীরা দ্রুত সুস্থ হচ্ছেন", "আন্তর্জাতিক সম্মেলনে কৃত্রিম বুদ্ধিমত্তা নিয়ে গুরুত্বপূর্ণ আলোচনা হয়েছে",
    "প্রতিদিন সকালে নিয়মিত ব্যায়াম করলে শরীর ও মন ভালো থাকে", "মোবাইল network দুর্বল থাকায় voice call কেটে গিয়েছিল",
)

# (flag, attr, type_or_action, preset_default, preset_only)
_EAR_ARG_SPECS: tuple[tuple[str, str, Any, Any, bool], ...] = (
    ("--subak-shards", "subak_shards", int, 36, False), ("--subak-cap", "subak_cap", int, 48000, False),
    ("--indictts-cap", "indictts_cap", int, 12000, False), ("--ben10-cap", "ben10_cap", int, 1500, False),
    ("--common-voice-cap", "common_voice_cap", int, 0, False), ("--kathbath-cap", "kathbath_cap", int, 0, False),
    ("--max-sec", "max_sec", float, DEFAULT_MAX_SEC, False), ("--target-hours", "target_hours", float, 120.0, False),
    ("--mel-stat-samples", "mel_stat_samples", int, DEFAULT_MEL_STAT_SAMPLES, False),
    ("--steps", "steps", int, 0, False), ("--batch-size", "batch_size", int, 0, False),
    ("--lr", "lr", float, DEFAULT_LR, False), ("--min-lr", "min_lr", float, None, True),
    ("--warmup-steps", "warmup_steps", int, None, True), ("--rir-prob", "rir_prob", float, DEFAULT_RIR_PROB, False),
    ("--rir-start-step", "rir_start_step", int, DEFAULT_RIR_START_STEP, False),
    ("--spec-aug-start-step", "spec_aug_start_step", int, DEFAULT_SPEC_AUG_START_STEP, False),
    ("--aug-start-step", "aug_start_step", int, DEFAULT_AUG_START_STEP, False),
    ("--acoustic-aug-prob", "acoustic_aug_prob", float, DEFAULT_ACOUSTIC_AUG_PROB, False),
    ("--sc-ctc-layers", "sc_ctc_layers", str, DEFAULT_SC_CTC_LAYERS, False),
    ("--sc-ctc-weight", "sc_ctc_weight", float, DEFAULT_SC_CTC_WEIGHT, False),
    ("--swa-tail-k", "swa_tail_k", int, DEFAULT_SWA_TAIL_K, False),
    ("--collapse-watchdog-step", "collapse_watchdog_step", int, DEFAULT_COLLAPSE_WATCHDOG_STEP, False),
    ("--ema-decay", "ema_decay", float, DEFAULT_EMA_DECAY, False),
    ("--synth-replay-ratio", "synth_replay_ratio", float, DEFAULT_SYNTH_REPLAY_RATIO, False),
    ("--max-minutes", "max_minutes", float, 115.0, False),
)


def verify_ear_v13_provenance(registry_path: Path | None = None) -> dict[str, Any]:
    """Assert every Ear v1.3 training/eval corpus is registered clean-room Apache-2.0/CC-BY/CC0."""
    kw = {"registry_path": registry_path} if registry_path is not None else {}
    return {"verified_corpora": list(VERIFIED_PUBLIC_CORPORA), "entries": {cid: {"spdx": (e := assert_registered_source(cid, **kw))["spdx"], "kind": e["kind"]} for cid in VERIFIED_PUBLIC_CORPORA}, "ok": True}


def build_clean_room_ear_lm(train_texts: Sequence[str], heldout_texts: Sequence[str], *, blocklist_path: Path | None = DEFAULT_BLOCKLIST, max_unigrams: int = 5500, max_bigrams: int = 7500, min_unigram_count: int = 1, min_bigram_count: int = 1, max_json_bytes: int = DEFAULT_MAX_LM_BYTES) -> tuple[CompactBigramLM, dict[str, Any]]:
    """Build CompactBigramLM strictly from de-leaked train transcripts (0 overlap w/ val/test/blocklist)."""
    tr_rows = [{"src": normalize_transcript_nfc(t), "tgt": normalize_transcript_nfc(t)} for t in train_texts if str(t or "").strip()]
    held_rows = [{"src": normalize_transcript_nfc(t), "tgt": normalize_transcript_nfc(t)} for t in heldout_texts if str(t or "").strip()]
    clean_rows, scrub = filter_leaked_train_rows(tr_rows, held_rows, blocklist_path=blocklist_path)
    leak = assert_zero_leakage(clean_rows, held_rows, blocklist_path=blocklist_path)
    if leak["violations"] != 0: raise RuntimeError(f"Ear LM anti-leakage violated: {leak}")
    clean_texts = [r["src"] for r in clean_rows]
    lm = CompactBigramLM.from_texts(clean_texts, max_unigrams=max_unigrams, max_bigrams=max_bigrams, min_unigram_count=min_unigram_count, min_bigram_count=min_bigram_count, max_json_bytes=max_json_bytes)
    if (json_bytes := len(lm.to_json_bytes())) >= 300_000:
        raise ValueError(f"CompactBigramLM JSON exceeds 300 KB cap: {json_bytes:,} bytes")
    return lm, {"input_sentences": len(tr_rows), "clean_sentences": len(clean_texts), "scrub": scrub, "leakage_violations": int(leak["violations"]), "vocab_size": lm.vocab_size, "bigram_count": lm.bigram_count, "json_bytes": json_bytes, "json_kb": round(json_bytes / 1024.0, 2)}


def spec_augment_v2_config(*, freq_masks: int = 2, max_f: int = 22, min_time_masks: int = 2, max_time_masks: int = 10, time_mask_density: float = 0.035, max_t_ratio: float = 0.08, speed_rates: tuple[float, ...] = SPEED_PERTURB_RATES, rir_prob: float = DEFAULT_RIR_PROB, rir_start_step: int = DEFAULT_RIR_START_STEP, rir_decay_range: tuple[float, float] = (0.20, 0.55), snr_sigma_range: tuple[float, float] = (0.01, 0.07), spec_aug_start_step: int = DEFAULT_SPEC_AUG_START_STEP, ema_decay: float = DEFAULT_EMA_DECAY) -> dict[str, Any]:
    """Return canonical SpecAugment v2 hyperparameter dictionary."""
    return {"freq_masks": int(freq_masks), "max_f": int(max_f), "min_time_masks": int(min_time_masks), "max_time_masks": int(max_time_masks), "time_mask_density": float(time_mask_density), "max_t_ratio": float(max_t_ratio), "speed_rates": [float(r) for r in speed_rates], "rir_prob": float(rir_prob), "rir_start_step": int(rir_start_step), "rir_renormalize": True, "rir_decay_range": [float(rir_decay_range[0]), float(rir_decay_range[1])], "snr_sigma_range": [float(snr_sigma_range[0]), float(snr_sigma_range[1])], "spec_aug_start_step": int(spec_aug_start_step), "ema_decay": float(ema_decay)}


class BlankCollapseWatchdog:
    """Fail-fast guard against CTC blank collapse (val_cer >= 98.0% on 2 consecutive evals after start_step)."""

    def __init__(self, *, start_step: int = DEFAULT_COLLAPSE_WATCHDOG_STEP, cer_threshold_pct: float = DEFAULT_COLLAPSE_WATCHDOG_CER_PCT, consecutive_evals: int = DEFAULT_COLLAPSE_WATCHDOG_PATIENCE) -> None:
        self.start_step, self.cer_threshold_pct, self.consecutive_evals = max(0, int(start_step)), float(cer_threshold_pct), max(1, int(consecutive_evals))
        self.streak = self.max_streak = self.eval_count = 0
        self.triggered, self.trigger_step, self.trigger_cer_pct, self.collapsed_events = False, None, None, []

    def observe(self, step: int, val_cer_pct: float, loss_val: float | None = None) -> dict[str, Any]:
        self.eval_count += 1; st, cer = int(step), float(val_cer_pct)
        if self.start_step <= 0 or st < self.start_step:
            self.streak = 0
            return {"triggered": self.triggered, "streak": 0, "step": st, "val_cer_pct": cer if math.isfinite(cer) else None}
        c_rnd = round(cer, 2) if math.isfinite(cer) else None
        if (not math.isfinite(cer)) or cer >= self.cer_threshold_pct:
            self.streak += 1; self.max_streak = max(self.max_streak, self.streak)
            self.collapsed_events.append({"step": st, "val_cer_pct": c_rnd, "loss": round(float(loss_val), 4) if (loss_val is not None and math.isfinite(float(loss_val))) else None, "streak": self.streak})
            if not self.triggered and self.streak >= self.consecutive_evals:
                self.triggered, self.trigger_step, self.trigger_cer_pct = True, st, c_rnd
        else:
            self.streak = 0
        return {"triggered": self.triggered, "streak": self.streak, "step": st, "val_cer_pct": c_rnd}

    def summary(self) -> dict[str, Any]:
        return {"enabled": self.start_step > 0, "start_step": self.start_step, "cer_threshold_pct": self.cer_threshold_pct, "consecutive_evals": self.consecutive_evals, "triggered": self.triggered, "trigger_step": self.trigger_step, "trigger_cer_pct": self.trigger_cer_pct, "max_consecutive_collapsed": self.max_streak, "eval_count": self.eval_count, "collapsed_events": list(self.collapsed_events)}


def compute_adaptive_time_mask_params(seq_len: int, *, min_time_masks: int = 2, max_time_masks: int = 10, time_mask_density: float = 0.035, max_t_ratio: float = 0.08) -> tuple[int, int]:
    """Pure-Python SpecAugment v2 adaptive (num_time_masks, max_mask_width) scaled to utterance length."""
    ti = max(1, int(seq_len))
    return max(int(min_time_masks), min(int(max_time_masks), int(round(ti * float(time_mask_density))))), max(2, min(ti, int(round(ti * float(max_t_ratio)))))


def compute_replay_mix_count(real_count: int, target_ratio: float = DEFAULT_SYNTH_REPLAY_RATIO) -> int:
    """Number of synthetic studio replay samples to append to reach `target_ratio` of final train pool."""
    n, r = max(0, int(real_count)), max(0.0, min(0.50, float(target_ratio)))
    return max(1, int(round(n * r / (1.0 - r)))) if (n > 0 and r > 0.0) else 0


def discover_voice_v2_lite_onnx(explicit_path: Path | None = None) -> Path | None:
    """Locate `shobdo-voice-v2-lite-int8.onnx` with sidecar `.json` if present; return None cleanly otherwise."""
    if explicit_path is not None:
        cands = [Path(explicit_path)]
    else:
        cands = [
            REPO_ROOT / "web" / "models" / "shobdo-voice-v2-lite-int8.onnx",
            Path("/content/shobdo/out/voice_v2_models/shobdo-voice-v2-lite-int8.onnx"),
            REPO_ROOT / "out" / "voice_v2" / "voice_v2_models" / "shobdo-voice-v2-lite-int8.onnx",
        ]
    return next((c for c in cands if c.is_file() and c.with_suffix(".json").is_file()), None)


def compute_ctc_confidence_histogram(utterance_log_probs: Sequence[Sequence[Sequence[float]]], *, blank_id: int = 0, num_bins: int = 10, utterance_accuracies: Sequence[float] | None = None) -> dict[str, Any]:
    """Compute calibrated CTC confidence histogram & ECE across utterances (pure Python)."""
    try: from shobdo_ear.decode import ctc_confidence_metrics as _decode_conf
    except Exception: _decode_conf = None
    confs: list[float] = []
    for lp_2d in utterance_log_probs:
        if _decode_conf is not None: confs.append(float(_decode_conf(lp_2d, blank_id=blank_id)["calibrated_confidence"])); continue
        peaks, all_peaks = [], []
        for row in (lp_2d.tolist() if hasattr(lp_2d, "tolist") else lp_2d):
            if not row: continue
            bv = float(row[best_i := max(range(len(row)), key=lambda i: float(row[i]))])
            p = min(1.0, max(0.0, math.exp(bv) if bv <= 0.0 else (1.0 / (1.0 + math.exp(-min(20.0, bv))))))
            all_peaks.append(p)
            if best_i != blank_id: peaks.append(p)
        confs.append((sum(peaks) / len(peaks)) if peaks else (sum(all_peaks) / max(len(all_peaks), 1) if all_peaks else 0.0))

    n, nb, bins, ece = len(confs), max(2, int(num_bins)), [], 0.0
    for bi in range(nb):
        lo, hi = bi / float(nb), (bi + 1) / float(nb)
        idxs = [i for i, c in enumerate(confs) if (lo <= c <= hi if bi == nb - 1 else lo <= c < hi)]
        cnt = len(idxs); mean_c = (sum(confs[i] for i in idxs) / cnt) if cnt else 0.0
        entry: dict[str, Any] = {"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "count": cnt, "fraction": round(cnt / float(max(n, 1)), 4), "mean_confidence": round(mean_c, 4)}
        if utterance_accuracies is not None and cnt > 0 and (accs := [min(1.0, max(0.0, float(utterance_accuracies[i]))) for i in idxs if i < len(utterance_accuracies)]):
            mean_acc = sum(accs) / len(accs); entry["empirical_accuracy"] = round(mean_acc, 4); ece += (cnt / float(max(n, 1))) * abs(mean_acc - mean_c)
        bins.append(entry)
    sc = sorted(confs)
    _pct = lambda q: round(sc[min(len(sc) - 1, max(0, int(round(q * (len(sc) - 1)))))], 4) if sc else 0.0
    return {"num_utterances": n, "mean_confidence": round(sum(confs) / max(n, 1), 4) if n else 0.0, "p10_confidence": _pct(0.10), "p50_confidence": _pct(0.50), "p90_confidence": _pct(0.90), "ece": round(ece, 4) if utterance_accuracies is not None else None, "bins": bins}


def parse_sc_ctc_layers(raw: str | Sequence[int] | None, *, num_layers: int = 14) -> tuple[int, ...]:
    """Parse and validate intermediate SC-CTC layer depths."""
    if raw is None: return DEFAULT_SC_CTC_LAYERS
    layers = tuple(int(p) for p in raw.split(",") if p.strip()) if isinstance(raw, str) else tuple(int(x) for x in raw)
    if not layers or any(i < 1 or i >= num_layers for i in layers):
        raise ValueError(f"Invalid sc_ctc_layers={layers!r}; must be non-empty ints in 1..{num_layers - 1}")
    return tuple(sorted(set(layers)))


def compute_cosine_lr(step: int, total_steps: int, *, peak_lr: float, min_lr: float, warmup_steps: int) -> float:
    """Linear warmup followed by cosine decay from `peak_lr` down to `min_lr`."""
    return _core_cosine_lr(max(0, int(step)), max(1, int(total_steps)), float(peak_lr), min_lr=max(0.0, min(float(peak_lr), float(min_lr))), warmup_steps=max(1, int(warmup_steps)))


def compute_swa_tail_steps(total_steps: int, swa_tail_k: int = DEFAULT_SWA_TAIL_K) -> list[int]:
    """Return sorted tail checkpoint steps for SWA (3 legacy points, or K evenly spaced across final 20%)."""
    tot, k = max(1, int(total_steps)), max(1, int(swa_tail_k))
    if k == 1: return [tot]
    if k == 3: return sorted({max(1, int(tot * 0.85)), max(1, int(tot * 0.93)), tot})
    start = max(1, int(round(tot * 0.80)))
    return [tot] if tot <= start else sorted({max(1, min(tot, int(round(start + (tot - start) * i / float(k - 1))))) for i in range(k)})


def build_balanced_bpe_corpus_texts(items: Sequence[Mapping[str, Any]], *, max_per_source: int = 50000, max_repeat: int = 4, replay_max_share: float = 0.10, seed: int = 20261215) -> tuple[list[str], dict[str, Any]]:
    """Build balanced multi-domain transcript list for cold-start BPE-1024 vocab training."""
    grouped: dict[str, list[str]] = {}
    for it in items:
        if txt := normalize_transcript_nfc(str(it.get("text") or "")):
            src = str(it.get("source") or "unknown").strip().lower()
            grouped.setdefault("voice_replay" if src.startswith("voice_v2_replay") else (src or "unknown"), []).append(txt)
    real_keys, rng, out, counts = sorted(k for k in grouped if k != "voice_replay"), random.Random(seed), [], {}
    if real_keys:
        target = min(int(max_per_source), max(len(grouped[k]) for k in real_keys))
        for k in real_keys:
            pool = list(grouped[k]); rng.shuffle(pool); want = min(target, len(pool) * max(1, int(max_repeat)))
            chosen = pool[:want] if want <= len(pool) else (pool * ((want // len(pool)) + 1))[:want]
            counts[k] = len(chosen); out.extend(chosen)
    if replay_pool := (grouped.get("voice_replay") or []):
        rng.shuffle(replay_pool); cap_rep = int(round(len(out) * float(replay_max_share) / max(1.0 - float(replay_max_share), 0.1))) if out else len(replay_pool)
        chosen_rep = replay_pool[: max(1, min(len(replay_pool), cap_rep))]; counts["voice_replay"] = len(chosen_rep); out.extend(chosen_rep)
    rng.shuffle(out)
    return out, {"total_lines": len(out), "per_source": counts}


def build_ear_v13_plan(
    *, gpu_name: str = "Tesla T4", preset: str | None = None, exp_id: str | None = None, steps: int | None = None, batch_size: int | None = None,
    lr: float | None = None, min_lr: float | None = None, warmup_steps: int | None = None, rir_prob: float | None = None, rir_start_step: int | None = None,
    spec_aug_start_step: int | None = None, aug_start_step: int | None = None, acoustic_aug_prob: float | None = None, sc_ctc_layers: str | Sequence[int] | None = None,
    sc_ctc_weight: float | None = None, swa_tail_k: int | None = None, subak_shards: int | None = None, subak_cap: int | None = None,
    indictts_cap: int | None = None, ben10_cap: int | None = None, common_voice_cap: int | None = None, max_sec: float | None = None,
    target_hours: float | None = None, mel_stat_samples: int | None = None, balanced_bpe_vocab: bool | None = None, max_minutes: float | None = None,
    collapse_watchdog_step: int | None = None, ema_decay: float | None = None, beam_size: int = DEFAULT_BEAM_SIZE,
    lm_weight: float = DEFAULT_LM_WEIGHT, word_bonus: float = DEFAULT_WORD_BONUS, synth_replay_ratio: float | None = None, voice_onnx_path: Path | None = None,
) -> dict[str, Any]:
    """Build deterministic Ear v1.3/v1.4/v2.0 training, LM, SpecAugment v2, watchdog, and promotion-gate plan."""
    preset_cfg: dict[str, Any] = {}
    if preset is not None and str(preset).strip():
        if (pkey := str(preset).strip()) not in EAR_PRESETS: raise ValueError(f"Unknown Ear preset {pkey!r}; expected one of {sorted(EAR_PRESETS)}")
        preset_cfg = dict(EAR_PRESETS[pkey])

    _pick = lambda v, k, d: d if (v is None and k not in preset_cfg) else (v if v is not None else preset_cfg[k])
    r_exp = str(exp_id).strip() if (exp_id is not None and str(exp_id).strip()) else str(preset_cfg.get("exp_id", EXPERIMENT_ID))
    r_steps = int(steps if (steps is not None and steps > 0) else preset_cfg.get("steps", 22000))
    r_bsz = int(batch_size if (batch_size is not None and batch_size > 0) else preset_cfg.get("batch_size", 16))
    r_lr = float(_pick(lr, "lr", DEFAULT_LR)); r_min_lr = float(_pick(min_lr, "min_lr", round(r_lr * 0.05, 8)))
    r_warmup = int(_pick(warmup_steps, "warmup_steps", max(200, min(1000, r_steps // 10))))
    r_rir_p, r_rir_s, r_spec_s = float(_pick(rir_prob, "rir_prob", DEFAULT_RIR_PROB)), int(_pick(rir_start_step, "rir_start_step", DEFAULT_RIR_START_STEP)), int(_pick(spec_aug_start_step, "spec_aug_start_step", DEFAULT_SPEC_AUG_START_STEP))
    r_aug_s, r_aug_p = int(_pick(aug_start_step, "aug_start_step", DEFAULT_AUG_START_STEP)), float(_pick(acoustic_aug_prob, "acoustic_aug_prob", DEFAULT_ACOUSTIC_AUG_PROB))
    r_sc_l, r_sc_w = parse_sc_ctc_layers(_pick(sc_ctc_layers, "sc_ctc_layers", DEFAULT_SC_CTC_LAYERS)), float(_pick(sc_ctc_weight, "sc_ctc_weight", DEFAULT_SC_CTC_WEIGHT))
    r_swa_k, r_ema, r_wd_s = int(_pick(swa_tail_k, "swa_tail_k", DEFAULT_SWA_TAIL_K)), float(_pick(ema_decay, "ema_decay", DEFAULT_EMA_DECAY)), int(_pick(collapse_watchdog_step, "collapse_watchdog_step", DEFAULT_COLLAPSE_WATCHDOG_STEP))
    cfg, voice_found = EarConfig(sc_ctc_layers=r_sc_l), discover_voice_v2_lite_onnx(voice_onnx_path)
    bf16_gpu = any(t in str(gpu_name).upper() for t in ("H100", "A100", "L4", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
    return {
        "experiment_id": r_exp, "preset": preset_cfg.get("preset"), "family": "ear_v1", "revision": str(preset_cfg.get("revision", EAR_REVISION)), "track": TRACK, "gpu": gpu_name,
        "corpora": list(VERIFIED_PUBLIC_CORPORA),
        "data_scale": {"subak_shards": int(_pick(subak_shards, "subak_shards", 36)), "subak_cap": int(_pick(subak_cap, "subak_cap", 48000)), "indictts_cap": int(_pick(indictts_cap, "indictts_cap", 12000)), "ben10_cap": int(_pick(ben10_cap, "ben10_cap", 1500)), "common_voice_cap": int(_pick(common_voice_cap, "common_voice_cap", 0)), "max_sec": float(_pick(max_sec, "max_sec", DEFAULT_MAX_SEC)), "target_hours": float(_pick(target_hours, "target_hours", 120.0)), "mel_stat_samples": int(_pick(mel_stat_samples, "mel_stat_samples", DEFAULT_MEL_STAT_SAMPLES)), "balanced_bpe_vocab": bool(_pick(balanced_bpe_vocab, "balanced_bpe_vocab", False))},
        "architecture": {"model": "ShobdoEarFC22", "d_model": cfg.d_model, "num_layers": cfg.num_layers, "num_heads": cfg.num_heads, "d_ff": cfg.d_ff, "vocab_size": cfg.vocab_size, "chunk_mel_frames": cfg.chunk_mel_frames, "sc_ctc_layers": list(r_sc_l), "sc_ctc_weight": r_sc_w, "cache_ram_mb": round(cfg.cache_ram_bytes(dtype_bytes=2) / 1e6, 2)},
        "training": {"precision": "bf16" if bf16_gpu else "fp16", "cold_start": bool(preset_cfg.get("cold_start", False)), "steps": r_steps, "batch_size": r_bsz, "lr": r_lr, "min_lr": r_min_lr, "warmup_steps": r_warmup, "ema_decay": r_ema, "swa_tail_k": r_swa_k, "swa_tail_steps": compute_swa_tail_steps(r_steps, r_swa_k), "rir_prob": r_rir_p, "rir_start_step": r_rir_s, "spec_aug_start_step": r_spec_s, "aug_start_step": r_aug_s, "acoustic_aug_prob": r_aug_p, "sc_ctc_layers": list(r_sc_l), "sc_ctc_weight": r_sc_w, "max_minutes": float(_pick(max_minutes, "max_minutes", 115.0)), "collapse_watchdog": {"enabled": r_wd_s > 0, "start_step": r_wd_s, "cer_threshold_pct": DEFAULT_COLLAPSE_WATCHDOG_CER_PCT, "consecutive_evals": DEFAULT_COLLAPSE_WATCHDOG_PATIENCE}, "spec_augment_v2": spec_augment_v2_config(rir_prob=r_rir_p, rir_start_step=r_rir_s, spec_aug_start_step=r_spec_s, ema_decay=r_ema)},
        "synth_replay": {"target_ratio": float(_pick(synth_replay_ratio, "synth_replay_ratio", DEFAULT_SYNTH_REPLAY_RATIO)), "voice_v2_lite_onnx": str(voice_found) if voice_found is not None else None, "enabled_if_present": voice_found is not None, "prompt_pool_size": len(HARD_PHONEME_BANGLISH_PROMPTS)},
        "shallow_fusion_lm": {"class": "CompactBigramLM", "max_json_bytes": DEFAULT_MAX_LM_BYTES, "beam_size": int(beam_size), "lm_weight": float(lm_weight), "word_bonus": float(word_bonus)},
        "gates": {"max_onnx_bytes": DEFAULT_MAX_ONNX_BYTES, "max_onnx_mb": DEFAULT_MAX_ONNX_MB, "zero_conv_integer": True, "max_streaming_parity_err": DEFAULT_MAX_PARITY_ERR, "zero_leakage": True, "max_lm_json_bytes": 300_000, "frontier_subakko_stream_int8_cer_pct": DEFAULT_FRONTIER_SUBAK_CER_PCT},
    }


def _extract_primary_subak_cer(report: Mapping[str, Any]) -> tuple[float | None, str]:
    cands = [(float(val), lbl) for key, lbl in (("benchmarks_streaming_int8_beam8_lm", "beam8_lm"), ("benchmarks_streaming_int8_beam8", "beam8"), ("benchmarks_streaming_int8", "greedy")) if isinstance(val := ((report.get(key) or {}).get("subakko_bd_test") or {}).get("cer_pct"), (int, float)) and math.isfinite(float(val))]
    return min(cands, key=lambda x: x[0]) if cands else (None, "missing")


def evaluate_ear_v13_gates(report: Mapping[str, Any], *, max_onnx_bytes: int = DEFAULT_MAX_ONNX_BYTES, max_parity_err: float = DEFAULT_MAX_PARITY_ERR, frontier_subak_cer_pct: float = DEFAULT_FRONTIER_SUBAK_CER_PCT, strict: bool = False) -> dict[str, Any]:
    """Fail-closed promotion gate evaluator for Shobdo Ear v1.3 (`EXP-EAR-005`)."""
    exp = report.get("onnx_export") or {}
    sb, sm, ci = exp.get("size_bytes"), exp.get("size_mb"), exp.get("conv_integer_nodes")
    if sm is None and sb is not None: sm = round(int(sb) / 1e6, 2)
    pe, lv, lmb = report.get("streaming_parity_max_err"), report.get("leakage_violations"), (report.get("lm_summary") or {}).get("json_bytes")
    pcer, pdec = _extract_primary_subak_cer(report)
    wd_info = (report.get("training") or {}).get("collapse_watchdog") or report.get("collapse_watchdog") or {}
    export_gates: dict[str, bool] = {"size_under_25mb": bool(sb is not None and 0 < int(sb) <= int(max_onnx_bytes)), "zero_conv_integer": bool(ci is not None and int(ci) == 0), "streaming_parity_le_1e3": bool(pe is not None and math.isfinite(float(pe)) and float(pe) <= float(max_parity_err)), "zero_leakage": bool(lv is not None and int(lv) == 0)}
    if wd_info.get("triggered", False): export_gates["no_blank_collapse"] = False
    if lmb is not None: export_gates["lm_json_under_300kb"] = 0 < int(lmb) < 300_000
    gates = {**export_gates, "subakko_stream_int8_beats_frontier": bool(pcer is not None and float(pcer) < float(frontier_subak_cer_pct))}
    efail, fail = [k for k, ok in export_gates.items() if not ok], [k for k, ok in gates.items() if not ok]
    result = {"passed": len(fail) == 0, "export_gates_passed": len(efail) == 0, "gates": gates, "failures": fail, "export_failures": efail, "metrics": {"size_bytes": int(sb) if sb is not None else None, "size_mb": float(sm) if sm is not None else None, "conv_integer_nodes": int(ci) if ci is not None else None, "streaming_parity_max_err": float(pe) if pe is not None else None, "leakage_violations": int(lv) if lv is not None else None, "lm_json_bytes": int(lmb) if lmb is not None else None, "primary_subakko_cer_pct": pcer, "primary_decoder": pdec, "frontier_subakko_cer_pct": float(frontier_subak_cer_pct)}}
    if strict and not result["passed"]: raise ValueError(f"Ear v1.3 promotion gates failed: {fail}")
    return result


def decide_ear_v13_experiment(report: Mapping[str, Any], *, tsv_path: Path = DEFAULT_TSV, exp_id: str = EXPERIMENT_ID, commit: str = "HEAD") -> dict[str, Any]:
    """Compute Karpathy KEEP/DISCARD decision for `EXP-EAR-005` against `autoresearch/results.tsv`."""
    rows = load_results(tsv_path) if tsv_path.is_file() else []
    fr = best_by_track(rows).get(TRACK)
    fval, fexp = (float(fr.primary_val), fr.exp_id) if fr is not None else (DEFAULT_FRONTIER_SUBAK_CER_PCT, "EXP-EAR-004")
    gres = evaluate_ear_v13_gates(report, frontier_subak_cer_pct=fval); cand = gres["metrics"]["primary_subakko_cer_pct"]
    status = "DISCARD" if cand is None else decide_keep_or_discard(rows, TRACK, float(cand), gates_passed=bool(gres["export_gates_passed"]), lower_is_better=True)
    b_g, b_b8, b_lm = report.get("benchmarks_streaming_int8") or {}, report.get("benchmarks_streaming_int8_beam8") or {}, report.get("benchmarks_streaming_int8_beam8_lm") or {}
    parts = [f"{lbl}={float(v):.2f}%" for lbl, v in (("greedy", (b_g.get("subakko_bd_test") or {}).get("cer_pct")), ("beam8", (b_b8.get("subakko_bd_test") or {}).get("cer_pct")), ("beam8_lm", (b_lm.get("subakko_bd_test") or {}).get("cer_pct")), ("indictts", (b_lm.get("indictts_in_test") or b_b8.get("indictts_in_test") or {}).get("cer_pct")), ("fleurs", (b_lm.get("fleurs_bn_test") or b_b8.get("fleurs_bn_test") or {}).get("cer_pct"))) if v is not None]
    if (rtf := report.get("cpu_1t_rtf")) is not None: parts.append(f"rtf={float(rtf):.4f}")
    if (lm_kb := (report.get("lm_summary") or {}).get("json_kb")) is not None: parts.append(f"lm_kb={float(lm_kb):.1f}")
    desc = ("Ear v2.0 ShobdoEar-FC22 (ALL 47 SUBAK max_sec=20s + IndicTTS + Ben-10 f1+f2 + CommonVoice 17.0 bn CC0, stratified 3k mel stats, balanced BPE-1024, SC-CTC (4,8,12)@0.30, VTLP+micEQ+noise, EMA 0.9995, top-8 SWA)" if str(report.get("revision") or "") == EAR_V20_REVISION else "Ear v1.3 ShobdoEar-FC22 + de-leaked CompactBigramLM (<300KB) shallow fusion + SpecAugment v2 (adaptive masks, 0.9/1.0/1.1 speed, RIR/SNR, EMA 0.999) + optional Voice v2.0 8% replay")
    return {"status": status, "frontier_exp_id": fexp, "frontier_subakko_cer_pct": fval, "candidate_subakko_cer_pct": cand, "primary_decoder": gres["metrics"]["primary_decoder"], "delta_vs_frontier_pp": round(float(cand) - fval, 2) if cand is not None else None, "gates": gres, "tsv_row": {"exp_id": exp_id, "track": TRACK, "commit": commit, "gpu": str(report.get("gpu") or "Tesla T4"), "budget_s": round(float(report.get("elapsed_s") or 0.0), 1), "primary_metric": "subakko_stream_int8_cer_pct", "primary_val": round(float(cand), 2) if cand is not None else 100.0, "secondary_summary": ";".join(parts) or "ear_v13_shallow_fusion", "onnx_mb": round(float(gres["metrics"]["size_mb"] or 0.0), 2), "status": status, "description": desc}}


def run_dry_run_self_checks(tsv_path: Path = DEFAULT_TSV, *, args: argparse.Namespace | None = None) -> dict[str, Any]:
    """Zero-GPU / zero-network verification of provenance, LM shallow fusion, SpecAugment v2, watchdog, histograms & gates."""
    from scripts.autoresearch_ear_scale import compute_stratified_mel_stats, parse_ben10_csv_rows, parse_common_voice_tsv_stream, sort_cv_other_tars
    prov = verify_ear_v13_provenance()
    if args is not None:
        default_gpu = "NVIDIA H100 80GB HBM3" if getattr(args, "preset", None) in ("exp_ear_010_h100", "exp_ear_012_h100") else "NVIDIA A100-SXM4-40GB"
        pick_keys = ("preset", "exp_id", *(a for _, a, _, _, _ in _EAR_ARG_SPECS if a != "kathbath_cap"))
        plan = build_ear_v13_plan(gpu_name=getattr(args, "gpu_name", None) or default_gpu, **{k: getattr(args, k, None) for k in pick_keys}, beam_size=int(getattr(args, "beam_size", DEFAULT_BEAM_SIZE)), lm_weight=float(getattr(args, "lm_weight", DEFAULT_LM_WEIGHT)), word_bonus=float(getattr(args, "word_bonus", DEFAULT_WORD_BONUS)), voice_onnx_path=getattr(args, "voice_onnx", None))
    else:
        plan = build_ear_v13_plan()

    heldout = ["হেল্ডআউট বাক্য যা বাদ যেতে হবে"]
    lm, lm_stats = build_clean_room_ear_lm(list(HARD_PHONEME_BANGLISH_PROMPTS) * 6 + ["আমি আজ অফিসে যাব এবং meeting শেষ করব", "আজ অফিসে নতুন project এর কাজ আছে", "আমি আজ অফিসে আছি", heldout[0]], heldout, blocklist_path=DEFAULT_BLOCKLIST)
    lm_rt = CompactBigramLM.from_dict(json.loads(lm.to_json_bytes().decode("utf-8")))
    pieces = ["<blank>", "\u2581আজ", "\u2581অফিসে", "\u2581আফিসে"]
    lp_tie = [[math.log(0.02), math.log(0.96), math.log(0.01), math.log(0.01)], [math.log(0.998), math.log(0.0007), math.log(0.0007), math.log(0.0006)], [math.log(0.02), math.log(0.01), math.log(0.47), math.log(0.50)]]
    plain_hyp, fused_hyp = ctc_prefix_beam_with_lm(lp_tie, pieces, beam_size=8, lm=None), ctc_prefix_beam_with_lm(lp_tie, pieces, beam_size=8, lm=lm_rt, lm_weight=0.35)
    rescored = rescore_ctc_beam_hypotheses([("আজ আফিসে", -0.75), ("আজ অফিসে", -0.80)], lm_rt, lm_weight=0.35)
    adapt_short, adapt_long = compute_adaptive_time_mask_params(120), compute_adaptive_time_mask_params(600)
    replay_n, hist = compute_replay_mix_count(1000, DEFAULT_SYNTH_REPLAY_RATIO), compute_ctc_confidence_histogram([lp_tie, lp_tie], utterance_accuracies=[0.90, 0.95])

    _fr = best_by_track(load_results(tsv_path) if tsv_path.is_file() else []).get(TRACK)
    pass_cer = max(1.0, round((float(_fr.primary_val) if _fr is not None else DEFAULT_FRONTIER_SUBAK_CER_PCT) - 0.80, 2))
    mock_pass = {"family": "ear_v1", "gpu": "Tesla T4", "elapsed_s": 5400.0, "leakage_violations": 0, "streaming_parity_max_err": 1.8e-5, "cpu_1t_rtf": 0.0265, "lm_summary": lm_stats, "onnx_export": {"ok": True, "size_bytes": 23_305_558, "size_mb": 23.31, "conv_integer_nodes": 0}, "benchmarks_streaming_int8": {"subakko_bd_test": {"n": 200, "cer_pct": round(pass_cer + 0.60, 2)}}, "benchmarks_streaming_int8_beam8": {"subakko_bd_test": {"n": 200, "cer_pct": round(pass_cer + 0.25, 2)}}, "benchmarks_streaming_int8_beam8_lm": {"subakko_bd_test": {"n": 200, "cer_pct": pass_cer}, "indictts_in_test": {"n": 200, "cer_pct": max(1.0, round(pass_cer - 1.50, 2))}, "fleurs_bn_test": {"n": 200, "cer_pct": 33.20}}}
    keep_dec = decide_ear_v13_experiment(mock_pass, tsv_path=tsv_path)
    mock_bad = copy.deepcopy(mock_pass); mock_bad["onnx_export"]["conv_integer_nodes"] = 2
    for key, val in (("benchmarks_streaming_int8_beam8_lm", 18.20), ("benchmarks_streaming_int8_beam8", 18.40), ("benchmarks_streaming_int8", 18.90)):
        mock_bad[key]["subakko_bd_test"]["cer_pct"] = val
    discard_dec = decide_ear_v13_experiment(mock_bad, tsv_path=tsv_path)

    wd_t = BlankCollapseWatchdog(start_step=plan["training"]["collapse_watchdog"]["start_step"])
    wd_early, wd_first, wd_second = wd_t.observe(3000, 99.9), wd_t.observe(4500, 99.8), wd_t.observe(6000, 99.96)
    wd_ok = BlankCollapseWatchdog(start_step=plan["training"]["collapse_watchdog"]["start_step"])
    for st_cer in ((4500, 99.1), (6000, 42.5), (7500, 98.5)): wd_ok.observe(*st_cer)

    synth_pool = [{"mel": [[float(i % 4), float((i % 4) + 1)]] * 4, "text": f"সুবাক বাক্য {i}", "source": "subakko"} for i in range(40)] + [{"mel": [[1.0, 2.0]] * 4, "text": f"ইন্ডিক বাক্য {i}", "source": "indictts"} for i in range(10)] + [{"mel": [[2.0, 3.0]] * 4, "text": f"বেনটেন বাক্য {i}", "source": "ben10"} for i in range(10)] + [{"mel": [[3.0, 4.0]] * 4, "text": f"কমনভয়েস বাক্য {i}", "source": "common_voice"} for i in range(20)]
    _, _, strat_summary = compute_stratified_mel_stats(synth_pool, total_n=40)
    _, bpe_summary = build_balanced_bpe_corpus_texts(synth_pool, max_per_source=40)
    tr_plan = plan["training"]
    lr_start, lr_peak, lr_end = (compute_cosine_lr(st, tr_plan["steps"], peak_lr=tr_plan["lr"], min_lr=tr_plan["min_lr"], warmup_steps=tr_plan["warmup_steps"]) for st in (0, tr_plan["warmup_steps"] - 1, tr_plan["steps"]))
    b10_ok = len(parse_ben10_csv_rows(["file_name,transcripts,district\na.wav,<> বাংলা বাক্য এক,barishal\n", "file_name,transcripts,district\nb.wav,বাংলা বাক্য দুই,sylhet\n"], {"a.wav": "train/folder_1/a.wav", "b.wav": "train/folder_2/b.wav"})) == 2
    cv_ok = len(parse_common_voice_tsv_stream(["path\tsentence\tup_votes\tdown_votes", "c1.mp3\tবাংলা কথা ভালো\t2\t0", "c2.mp3\tখারাপ ক্লিপ\t0\t1"], excluded_paths=set(), excluded_sentences=set(), min_up_votes=1, max_down_votes=0)) == 1 and sort_cv_other_tars(["audio/bn/other/bn_other_10.tar", "audio/bn/other/bn_other_2.tar"]) == ["audio/bn/other/bn_other_2.tar", "audio/bn/other/bn_other_10.tar"]

    return sanitize_json_value({
        "mode": "dry_run", "experiment_id": plan["experiment_id"], "preset": plan.get("preset"), "revision": plan["revision"], "provenance": prov, "plan": plan,
        "lm_self_check": {**lm_stats, "plain_beam_hyp": plain_hyp, "fused_beam_hyp": fused_hyp, "rescored_top": rescored[0]["text"] if rescored else ""},
        "spec_augment_v2_self_check": {"short_120_frames": {"time_masks": adapt_short[0], "max_width": adapt_short[1]}, "long_600_frames": {"time_masks": adapt_long[0], "max_width": adapt_long[1]}, "replay_count_for_1000_real": replay_n, "rir_prob": tr_plan["rir_prob"], "spec_aug_start_step": tr_plan["spec_aug_start_step"], "aug_start_step": tr_plan["aug_start_step"], "acoustic_aug_prob": tr_plan["acoustic_aug_prob"], "voice_v2_onnx_found": discover_voice_v2_lite_onnx() is not None},
        "ear_v20_self_check": {"stratified_mel_stats": strat_summary, "balanced_bpe_vocab": bpe_summary, "cosine_lr": {"step0": round(lr_start, 8), "warmup_peak": round(lr_peak, 8), "end": round(lr_end, 8)}, "sc_ctc_layers": plan["architecture"]["sc_ctc_layers"], "sc_ctc_weight": plan["architecture"]["sc_ctc_weight"], "swa_tail_k": tr_plan["swa_tail_k"], "swa_tail_steps": tr_plan["swa_tail_steps"], "ben10_and_cv17_parsers_ok": bool(b10_ok and cv_ok)},
        "watchdog_self_check": {"before_start_step_triggered": wd_early["triggered"], "first_eval_triggered": wd_first["triggered"], "second_consecutive_triggered": wd_second["triggered"], "healthy_reset_triggered": wd_ok.triggered},
        "confidence_histogram_self_check": hist,
        "gates_self_check": {"pass_case_passed": keep_dec["gates"]["passed"], "pass_case_status": keep_dec["status"], "fail_case_passed": discard_dec["gates"]["passed"], "fail_case_status": discard_dec["status"], "frontier_exp_id": keep_dec["frontier_exp_id"], "frontier_subakko_cer_pct": keep_dec["frontier_subakko_cer_pct"]},
    })


def apply_synthetic_rir_mel_torch(mel_batch, rng: random.Random, *, valid_lens: list[int] | None = None, prob: float = DEFAULT_RIR_PROB, decay_range: tuple[float, float] = (0.20, 0.55), taps: int = 6, renormalize: bool = True):
    """Apply optional causal temporal reverberation on [B, T, F] mel batches with per-utterance mean/std renormalization."""
    import torch, torch.nn.functional as F
    b, t, f = mel_batch.shape
    if t <= taps or prob <= 0.0: return mel_batch
    out = mel_batch.clone()
    for i in range(b):
        ti = min(t, valid_lens[i]) if valid_lens is not None else t
        if rng.random() >= prob or ti <= taps: continue
        decay = rng.uniform(decay_range[0], decay_range[1]); weights = [decay ** k for k in range(taps)]; w_sum = sum(weights)
        ker = torch.tensor(list(reversed([w / w_sum for w in weights])), dtype=out.dtype, device=out.device).view(1, 1, taps).expand(f, 1, taps)
        orig = out[i, :ti, :]; rev = F.conv1d(F.pad(orig.transpose(0, 1).unsqueeze(0), (taps - 1, 0), mode="replicate"), ker, groups=f).squeeze(0).transpose(0, 1)
        mix = rng.uniform(0.25, 0.65); mixed = (1.0 - mix) * orig + mix * rev
        if renormalize:
            mixed = (mixed - mixed.mean(dim=0, keepdim=True)) / mixed.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4) * orig.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4) + orig.mean(dim=0, keepdim=True)
        out[i, :ti, :] = mixed
    return out


def apply_spec_augment_v2_torch(mel_batch, rng: random.Random, *, valid_lens: list[int] | None = None, freq_masks: int = 2, max_f: int = 22, min_time_masks: int = 2, max_time_masks: int = 10, time_mask_density: float = 0.035, max_t_ratio: float = 0.08):
    """Apply SpecAugment v2 adaptive time-masking + frequency-masking on [B, T, F] mel tensors."""
    b, t, f = mel_batch.shape; out = mel_batch.clone()
    for i in range(b):
        ti = min(t, valid_lens[i]) if valid_lens is not None else t
        n_tm, max_tw = compute_adaptive_time_mask_params(ti, min_time_masks=min_time_masks, max_time_masks=max_time_masks, time_mask_density=time_mask_density, max_t_ratio=max_t_ratio)
        for _ in range(freq_masks):
            w = rng.randint(0, min(max_f, f)); f0 = rng.randint(0, max(0, f - w)); out[i, :, f0 : f0 + w] = 0.0
        for _ in range(n_tm):
            w = rng.randint(0, min(max_tw, ti)); t0 = rng.randint(0, max(0, ti - w)); out[i, t0 : t0 + w, :] = 0.0
    return out


def synthesize_voice_v2_replay_items(voice_onnx_path: Path | None, heldout_texts: Sequence[str], *, prompts: Sequence[str] = HARD_PHONEME_BANGLISH_PROMPTS, seed: int = 20261208, blocklist_path: Path | None = DEFAULT_BLOCKLIST) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Synthesize clean-room hard-phoneme/Banglish replay clips with Voice v2.0 Lite ONNX if available."""
    if (resolved := discover_voice_v2_lite_onnx(voice_onnx_path)) is None:
        return [], {"enabled": False, "reason": "voice_v2_lite_onnx_not_found", "clips": 0, "hours": 0.0}
    try:
        import numpy as np
        from scipy.signal import resample_poly
        from scripts.autoresearch_ear_scale import _fast_log_mel_16k
        from shobdo import VoiceONNX
    except Exception as exc:
        return [], {"enabled": False, "reason": f"runtime_import_unavailable:{type(exc).__name__}", "clips": 0, "hours": 0.0}
    clean_rows, scrub = filter_leaked_train_rows([{"src": normalize_transcript_nfc(p), "tgt": normalize_transcript_nfc(p)} for p in prompts if str(p).strip()], [{"src": normalize_transcript_nfc(t), "tgt": normalize_transcript_nfc(t)} for t in heldout_texts if str(t).strip()], blocklist_path=blocklist_path)
    clean_prompts = [r["src"] for r in clean_rows]
    try: tts = VoiceONNX(resolved, threads=1)
    except Exception as exc: return [], {"enabled": False, "reason": f"voice_load_failed:{type(exc).__name__}", "clips": 0, "hours": 0.0}
    voices, rng, items, tot_sec = list(tts.meta.get("voices") or ["bd_female", "in_female"]), random.Random(seed), [], 0.0
    for txt in clean_prompts:
        for v_name in voices:
            for spd in (0.95, 1.05):
                try:
                    wav24, sr = tts.speak(txt, voice=v_name, speed=spd, pitch_shift=rng.uniform(-0.4, 0.4))
                    wav = np.asarray(wav24, dtype=np.float64)
                    if sr != 16000: g = math.gcd(int(sr), 16000); wav = resample_poly(wav, 16000 // g, int(sr) // g)
                    peak, dur = (float(np.abs(wav).max()) if wav.size else 0.0), len(wav) / 16000.0
                    if peak >= 1e-4 and 0.6 <= dur <= 12.0 and len(mel := _fast_log_mel_16k((0.95 * wav / peak).astype(np.float32))) >= 24:
                        items.append({"mel": mel, "text": txt, "dur": dur, "source": f"voice_v2_replay_{v_name}"}); tot_sec += dur
                except Exception: continue
    return items, {"enabled": bool(items), "voice_onnx": str(resolved), "clean_prompts": len(clean_prompts), "scrub": scrub, "clips": len(items), "hours": round(tot_sec / 3600.0, 3)}


def mix_replay_training_pool(real_items: list[dict[str, Any]], replay_items: list[dict[str, Any]], *, target_ratio: float = DEFAULT_SYNTH_REPLAY_RATIO, seed: int = 20261208) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mix synthetic replay items into the real training pool at `target_ratio` (default 8%)."""
    if not replay_items or not real_items or target_ratio <= 0.0: return list(real_items), {"replay_added": 0, "effective_ratio": 0.0}
    n_add, rng = compute_replay_mix_count(len(real_items), target_ratio=target_ratio), random.Random(seed)
    combined = list(real_items) + [replay_items[rng.randrange(len(replay_items))] for _ in range(n_add)]
    return combined, {"replay_added": n_add, "effective_ratio": round(n_add / float(len(combined)), 4)}


def train_ear_fc22_v13(
    train_samples: list[dict[str, Any]], val_samples: list[dict[str, Any]], pieces: list[str], out_dir: Path,
    *, cfg: EarConfig = EarConfig(), steps: int = 22000, batch_size: int = 16, lr: float = DEFAULT_LR,
    min_lr: float | None = None, warmup_steps: int | None = None, seed: int = 20261208, device: str = "cuda",
    max_minutes: float = 115.0, init_from: Path | str | None = None, ema_decay: float = DEFAULT_EMA_DECAY,
    rir_prob: float = DEFAULT_RIR_PROB, rir_start_step: int = DEFAULT_RIR_START_STEP,
    spec_aug_start_step: int = DEFAULT_SPEC_AUG_START_STEP, aug_start_step: int = DEFAULT_AUG_START_STEP,
    acoustic_aug_prob: float = DEFAULT_ACOUSTIC_AUG_PROB, sc_ctc_weight: float = DEFAULT_SC_CTC_WEIGHT,
    swa_tail_k: int = DEFAULT_SWA_TAIL_K, collapse_watchdog_step: int = DEFAULT_COLLAPSE_WATCHDOG_STEP,
    collapse_watchdog_cer_pct: float = DEFAULT_COLLAPSE_WATCHDOG_CER_PCT, collapse_watchdog_patience: int = DEFAULT_COLLAPSE_WATCHDOG_PATIENCE,
) -> tuple[Any, dict[str, Any]]:
    """Train ShobdoEarFC22 with RIR-free default, VTLP/mic-EQ/colored-noise aug, SC-CTC, cosine LR, EMA, top-K SWA, and Watchdog."""
    import torch
    from shobdo_ear.model import ShobdoEarFC22
    from shobdo_ear.train import ModelEMA, _atomic_save, _load_init_checkpoint, add_gaussian_snr_jitter, apply_acoustic_robustness_mel, compute_sc_ctc_loss, evaluate_ear_samples, speed_perturb_mel

    stop_flag = {"hit": False}; signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("hit", True))
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else (torch.float16 if dev.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dtype == torch.float16))
    torch.manual_seed(seed); rng = random.Random(seed); model = ShobdoEarFC22(cfg).to(dev)
    warm_tensors = _load_init_checkpoint(model, init_from) if (init_from and Path(init_from).is_file()) else 0
    ema = ModelEMA(model, decay=ema_decay) if (ema_decay and ema_decay > 0.0) else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
    out_dir.mkdir(parents=True, exist_ok=True); swa_dir = out_dir / "swa_tails"; swa_dir.mkdir(exist_ok=True)
    order = sorted(range(len(train_samples)), key=lambda i: len(train_samples[i]["mel"]))
    buckets = [order[i : i + batch_size] for i in range(0, len(order), batch_size) if len(order[i : i + batch_size]) >= 2]
    t0, warmup = time.time(), int(warmup_steps) if warmup_steps is not None else max(200, min(1000, steps // 10))
    deadline = t0 + max_minutes * 60.0 if max_minutes > 0 else math.inf
    resolved_min_lr, resolved_swa_k = float(min_lr) if min_lr is not None else (0.05 * float(lr)), max(1, int(swa_tail_k))
    tail_steps, tail_paths, top_k_tails, losses, best_wer, best_source, step, bad_streak = set(compute_swa_tail_steps(steps, resolved_swa_k)), [], [], [], 1e9, "live", 0, 0
    watchdog = BlankCollapseWatchdog(start_step=collapse_watchdog_step, cer_threshold_pct=collapse_watchdog_cer_pct, consecutive_evals=collapse_watchdog_patience)
    model.train()

    while step < steps and not stop_flag["hit"] and time.time() < deadline:
        rng.shuffle(buckets)
        for b_idxs in buckets:
            if step >= steps or stop_flag["hit"] or time.time() >= deadline: break
            items = [train_samples[i] for i in b_idxs if len(train_samples[i]["mel"]) >= 24 and len(train_samples[i]["ids"]) >= 1]
            if len(items) < 2: continue
            prepared = []
            for it in items:
                raw_len, rate = len(it["mel"]), rng.choice(SPEED_PERTURB_RATES)
                new_t = max(24, int(round(raw_len * rate))) if abs(rate - 1.0) >= 1e-4 else raw_len
                t_enc, ids, needed = max(1, new_t // 8), [], 0
                for tok in it["ids"]:
                    if needed + (inc := 2 if (ids and ids[-1] == tok) else 1) > t_enc: break
                    ids.append(tok); needed += inc
                if ids: prepared.append((it["mel"], rate, new_t, ids, t_enc))
            if len(prepared) < 2: continue
            if len(prepared) > 24 and max(x[2] for x in prepared) > 1200: prepared = prepared[:24]
            max_t = ((max(x[2] for x in prepared) + 7) // 8) * 8
            mel_t = torch.zeros((len(prepared), max_t, cfg.n_mels), dtype=torch.float32, device=dev)
            in_lens, tgts, tgt_lens, valid_lens = [], [], [], []
            for k, (m_raw, rate, nt, ids, t_enc) in enumerate(prepared):
                mt = torch.as_tensor(m_raw, dtype=torch.float32, device=dev)
                if nt != mt.shape[0]: mt = speed_perturb_mel(mt, rate, target_len=nt)
                cur_t = min(mt.shape[0], max_t); mel_t[k, :cur_t] = mt[:cur_t]
                valid_lens.append(cur_t); in_lens.append(t_enc); tgts.extend(ids); tgt_lens.append(len(ids))

            if rir_prob > 0.0 and step >= rir_start_step:
                mel_t = apply_synthetic_rir_mel_torch(mel_t, rng, valid_lens=valid_lens, prob=rir_prob, renormalize=True)
            if acoustic_aug_prob > 0.0 and step >= aug_start_step:
                mel_t = apply_acoustic_robustness_mel(mel_t, rng, valid_lens=valid_lens, prob=acoustic_aug_prob)
            mel_t = add_gaussian_snr_jitter(mel_t, rng, sigma_min=0.01, sigma_max=0.07, valid_lens=valid_lens)
            if step >= spec_aug_start_step:
                mel_t = apply_spec_augment_v2_torch(mel_t, rng, valid_lens=valid_lens)

            opt.param_groups[0]["lr"] = compute_cosine_lr(step, steps, peak_lr=lr, min_lr=resolved_min_lr, warmup_steps=warmup)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                lp, inter = model(mel_t, return_inter=True)
                loss = compute_sc_ctc_loss(lp.float(), [x.float() for x in inter], torch.tensor(tgts, dtype=torch.long, device=dev), torch.tensor(in_lens, dtype=torch.long, device=dev), torch.tensor(tgt_lens, dtype=torch.long, device=dev), sc_ctc_weight=sc_ctc_weight)
            if not math.isfinite(loss_val := float(loss.item())):
                bad_streak += 1
                if bad_streak >= 25: raise RuntimeError(f"Ear v1.3 diverged: {bad_streak} non-finite losses at step {step}")
                continue
            stepped = False
            if scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                if math.isfinite(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))): scaler.step(opt); bad_streak, stepped = 0, True
                else: bad_streak += 1
                scaler.update()
            else:
                loss.backward()
                if not math.isfinite(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))):
                    bad_streak += 1
                    if bad_streak >= 25: raise RuntimeError(f"Ear v1.3 diverged: {bad_streak} non-finite grad norms at step {step}")
                    continue
                opt.step(); bad_streak, stepped = 0, True
            if bad_streak >= 25: raise RuntimeError(f"Ear v1.3 diverged: {bad_streak} non-finite grad norms at step {step}")
            if stepped and ema is not None: ema.update(model)
            step += 1; losses.append(loss_val)

            if step % 250 == 0 or step == 1:
                print(f"[ear-v13] step={step}/{steps} loss={sum(losses[-50:]) / min(len(losses), 50):.4f} lr={opt.param_groups[0]['lr']:.2e} elapsed={time.time()-t0:.1f}s", flush=True)
            if step in tail_steps:
                tp = swa_dir / f"tail_{step:06d}.pt"; _atomic_save({"step": step, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, tp); tail_paths.append(tp)
            if step % max(1, min(1500, steps // 8)) == 0 or step == steps:
                live_sd = {k: v.detach().clone() for k, v in model.state_dict().items()} if ema is not None else None
                if ema is not None: ema.copy_to(model)
                v_res = evaluate_ear_samples(model, val_samples[:160], pieces, dev); cur_wer = float(v_res["wer_pct"])
                if cur_wer < best_wer:
                    best_wer, best_source = cur_wer, ("ema" if ema is not None else "live")
                    _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": best_wer, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, out_dir / "best.pt")
                if resolved_swa_k > 3 and cur_wer < 95.0 and (len(top_k_tails) < resolved_swa_k or cur_wer < max(x[0] for x in top_k_tails)):
                    tk_path = swa_dir / f"topk_{step:06d}.pt"; _atomic_save({"step": step, "val_wer": cur_wer, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, tk_path)
                    top_k_tails.append((cur_wer, step, tk_path)); top_k_tails.sort(key=lambda x: (x[0], -x[1]))
                    while len(top_k_tails) > resolved_swa_k: top_k_tails.pop()[2].unlink(missing_ok=True)
                if live_sd is not None: model.load_state_dict(live_sd)
                recent_loss = sum(losses[-50:]) / min(len(losses), 50) if losses else None
                print(f"[ear-v13 eval] step={step}/{steps} val_cer={v_res['cer_pct']}% val_wer={v_res['wer_pct']}% best_wer={best_wer:.2f}% ({best_source})", flush=True)
                if watchdog.observe(step, float(v_res["cer_pct"]), recent_loss)["triggered"]:
                    stop_flag["hit"] = True; break
                model.train()

    candidates, swa_used_count = [], 0
    if not watchdog.triggered:
        ema_sd = ema.state_dict(model.state_dict()) if ema is not None else None
        if ema_sd is not None: candidates.append(("ema_final", ema_sd))
        swa_sources = [p for _, _, p in top_k_tails if p.is_file()] if len(top_k_tails) >= 2 else [p for p in tail_paths if p.is_file()]
        if len(swa_sources) >= 2:
            loaded = [torch.load(tp, map_location="cpu", weights_only=True)["model"] for tp in swa_sources]
            swa_used_count, w = len(loaded), 1.0 / len(loaded)
            soup = {k: sum(w * ck[k].float() for ck in loaded).to(loaded[0][k].dtype) for k in loaded[0]}
            candidates.append((f"swa_top{swa_used_count}", soup))
            if ema_sd is not None: candidates.append((f"ema_swa_top{swa_used_count}_blend", {k: (0.5 * ema_sd[k].float() + 0.5 * soup[k].float()).to(soup[k].dtype) for k in soup}))
        for cname, csd in candidates:
            model.load_state_dict(csd); vc = evaluate_ear_samples(model.to(dev), val_samples[:160], pieces, dev)
            if vc["wer_pct"] <= best_wer:
                best_wer, best_source = vc["wer_pct"], cname; _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": best_wer, "model": csd}, out_dir / "best.pt")
        if (out_dir / "best.pt").is_file(): model.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
    _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": best_wer, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, out_dir / "last.pt")
    return model, {
        "ear_params": sum(p.numel() for p in model.parameters()), "steps": step, "loss_start_end": [round(losses[0], 4), round(losses[-1], 4)] if losses else [],
        "best_val_wer_pct": round(best_wer, 2), "best_source": best_source, "ema_decay": float(ema_decay) if ema is not None else 0.0,
        "lr": float(lr), "min_lr": float(resolved_min_lr), "warmup_steps": int(warmup), "sc_ctc_layers": list(cfg.sc_ctc_layers), "sc_ctc_weight": float(sc_ctc_weight),
        "swa_tail_k": int(resolved_swa_k), "swa_used_count": int(swa_used_count), "rir_prob": float(rir_prob), "rir_start_step": int(rir_start_step),
        "spec_aug_start_step": int(spec_aug_start_step), "aug_start_step": int(aug_start_step), "acoustic_aug_prob": float(acoustic_aug_prob),
        "collapse_watchdog": watchdog.summary(), "spec_augment_v2": spec_augment_v2_config(rir_prob=rir_prob, rir_start_step=rir_start_step, spec_aug_start_step=spec_aug_start_step, ema_decay=ema_decay),
        "warm_start_tensors": warm_tensors, "elapsed_s": round(time.time() - t0, 1),
    }


def _eval_onnx_ear_streaming_v13(onnx_path: Path, samples: list[dict[str, Any]], pieces: list[str], cfg: EarConfig, mean_vec, inv_std_vec, *, lm: CompactBigramLM | None = None, beam_size: int = DEFAULT_BEAM_SIZE, lm_weight: float = DEFAULT_LM_WEIGHT, word_bonus: float = DEFAULT_WORD_BONUS, already_normalized: bool = True) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Evaluate 320 ms streaming INT8 ONNX across Greedy, Beam-8, and Beam-8 + CompactBigramLM + CTC confidence."""
    from scripts.autoresearch_ear_scale import eval_onnx_ear_streaming
    g_res, b_res, lm_res, utt_lps, utt_accs = eval_onnx_ear_streaming(onnx_path, samples, pieces, cfg, mean_vec, inv_std_vec, beam_size=beam_size, lm=lm, lm_weight=lm_weight, word_bonus=word_bonus, already_normalized=already_normalized, with_lm=True)
    return g_res, b_res, lm_res, compute_ctc_confidence_histogram(utt_lps, blank_id=0, utterance_accuracies=utt_accs)


def build_arg_parser() -> argparse.ArgumentParser:
    cr = Path("/content/shobdo"); p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=sorted(EAR_PRESETS), default=None, help=f"Named Ear frontier preset ({', '.join(sorted(EAR_PRESETS))})")
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--gpu-name", type=str, default=None); p.add_argument("--exp-id", default=None)
    p.add_argument("--work-dir", type=Path, default=(cr / "ear_v13_work") if cr.is_dir() else (REPO_ROOT / "work" / "ear_v13"))
    p.add_argument("--out-dir", type=Path, default=(cr / "out") if cr.is_dir() else (REPO_ROOT / "out" / "ear_v13"))
    p.add_argument("--results-tsv", type=Path, default=DEFAULT_TSV); p.add_argument("--record-ledger", action="store_true")
    for flag, _attr, typ, _dflt, _po in _EAR_ARG_SPECS:
        p.add_argument(flag, default=None, type=typ)
    p.add_argument("--include-subesco", action="store_true", default=None); p.add_argument("--balanced-bpe-vocab", action="store_true", default=None)
    p.add_argument("--beam-size", type=int, default=DEFAULT_BEAM_SIZE); p.add_argument("--lm-weight", type=float, default=DEFAULT_LM_WEIGHT)
    p.add_argument("--word-bonus", type=float, default=DEFAULT_WORD_BONUS)
    p.add_argument("--voice-onnx", type=Path, default=None); p.add_argument("--init-from", type=Path, default=None)
    return p


def apply_ear_preset_to_args(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve optional --preset defaults onto parsed CLI args while honoring explicit CLI overrides."""
    preset_cfg: dict[str, Any] = {}
    if getattr(args, "preset", None):
        if (pkey := str(args.preset).strip()) not in EAR_PRESETS: raise ValueError(f"Unknown Ear preset {pkey!r}; expected one of {sorted(EAR_PRESETS)}")
        preset_cfg = EAR_PRESETS[pkey]
    args.revision = str(preset_cfg.get("revision", EAR_REVISION))
    if getattr(args, "exp_id") is None: args.exp_id = str(preset_cfg.get("exp_id", EXPERIMENT_ID))
    for _fl, attr, cast, dflt, preset_only in _EAR_ARG_SPECS:
        if attr == "sc_ctc_layers": continue
        if getattr(args, attr) is None and (not preset_only or attr in preset_cfg):
            setattr(args, attr, cast(preset_cfg.get(attr, dflt)))
    for b_attr in ("include_subesco", "balanced_bpe_vocab"):
        if getattr(args, b_attr) is None: setattr(args, b_attr, bool(preset_cfg.get(b_attr, False)))
    args.sc_ctc_layers = parse_sc_ctc_layers(args.sc_ctc_layers if args.sc_ctc_layers is not None else preset_cfg.get("sc_ctc_layers", DEFAULT_SC_CTC_LAYERS))
    return args


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return apply_ear_preset_to_args(build_arg_parser().parse_args(argv))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        print(json.dumps(run_dry_run_self_checks(tsv_path=args.results_tsv, args=args), ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return 0
    t0 = time.time(); verify_ear_v13_provenance()
    from scripts.autoresearch_ear_scale import _ensure_pkgs, _load_scale_asr_corpora, _prep_ear_items, _system_ram_gb, compute_stratified_mel_stats, verify_ear_streaming_parity
    _ensure_pkgs()
    import onnx, sentencepiece as spm, torch
    from shobdo_ear.export import export_ear_streaming_onnx
    from shobdo_ear.train import evaluate_ear_samples
    from shobdo_ear.vocab import train_ear_bpe_vocab
    from shobdo_interp.ear import ear_ctc_spike_summary

    args.work_dir.mkdir(parents=True, exist_ok=True); args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name, rev = (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"), getattr(args, "revision", EAR_REVISION)
    is_fast = any(tag in str(gpu_name).upper() for tag in ("A100", "L4", "H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
    ram_gb, eff_subak, eff_ben10, eff_cv = _system_ram_gb(), int(args.subak_cap), int(args.ben10_cap), int(args.common_voice_cap)
    if ram_gb < 18.0:
        eff_subak, eff_ben10, eff_cv = (min(eff_subak, 16000) if eff_subak > 0 else 16000), (min(eff_ben10, 4000) if eff_ben10 > 0 else 4000), (min(eff_cv, 6000) if eff_cv > 0 else 6000)
    elif ram_gb < 28.0 and (eff_cv > 15000 or eff_subak == 0):
        eff_cv, eff_ben10, eff_subak = min(eff_cv, 15000), min(eff_ben10, 5000), (35000 if eff_subak == 0 else eff_subak)

    data = _load_scale_asr_corpora(args.work_dir, subak_shards=args.subak_shards, subak_cap=eff_subak, indictts_cap=args.indictts_cap, ben10_cap=eff_ben10, common_voice_cap=eff_cv, target_hours=args.target_hours, max_sec=args.max_sec, include_subesco=bool(getattr(args, "include_subesco", False)), kathbath_cap=int(getattr(args, "kathbath_cap", 0) or 0))
    train_items, val_items, test_sets = data["train"], data["val"], data["tests"]
    heldout_texts = [x["text"] for x in val_items] + [x["text"] for items in test_sets.values() for x in items]
    replay_items, replay_summary = synthesize_voice_v2_replay_items(args.voice_onnx, heldout_texts)
    train_mixed, mix_info = mix_replay_training_pool(train_items, replay_items, target_ratio=args.synth_replay_ratio); replay_summary.update(mix_info)
    lm, lm_summary = build_clean_room_ear_lm([x["text"] for x in train_mixed], heldout_texts)
    mean_vec, inv_std_vec, mel_stat_summary = compute_stratified_mel_stats(train_mixed, total_n=args.mel_stat_samples); gc.collect()

    vocab_dir = args.work_dir / "vocab"; vocab_dir.mkdir(parents=True, exist_ok=True); corpus_txt = vocab_dir / "train_transcripts.txt"
    bpe_texts, bpe_vocab_summary = build_balanced_bpe_corpus_texts(train_mixed) if args.balanced_bpe_vocab else ([x["text"] for x in train_mixed], {"total_lines": len(train_mixed), "balanced": False})
    corpus_txt.write_text("\n".join(bpe_texts) + "\n", encoding="utf-8"); del bpe_texts
    pieces = json.loads(train_ear_bpe_vocab(corpus_txt, vocab_dir, vocab_size=1025).read_text(encoding="utf-8"))["pieces"]
    sp = spm.SentencePieceProcessor(model_file=str(vocab_dir / "shobdo_ear_bpe1024.model"))
    tr_prep, va_prep = _prep_ear_items(train_mixed, sp, pieces, mean_vec, inv_std_vec, require_ids=True), _prep_ear_items(val_items, sp, pieces, mean_vec, inv_std_vec, require_ids=True)
    te_prep = {k: _prep_ear_items(v, sp, pieces, mean_vec, inv_std_vec, require_ids=False) for k, v in test_sets.items()}
    del train_items, val_items, test_sets; gc.collect()

    cfg = EarConfig(vocab_size=len(pieces), sc_ctc_layers=args.sc_ctc_layers)
    steps, batch_size, g_up = (args.steps if args.steps > 0 else (28000 if is_fast else 20000)), (args.batch_size if args.batch_size > 0 else (28 if is_fast else 16)), str(gpu_name or "").upper()
    if getattr(args, "preset", None) in ("exp_ear_010_h100", "exp_ear_012_h100") and not any(t in g_up for t in ("A100", "H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4")):
        batch_size, steps = (min(batch_size, 32), min(steps, 32000)) if "L4" in g_up else (min(batch_size, 16), min(steps, 20000))

    model, tr_info = train_ear_fc22_v13(tr_prep, va_prep, pieces, args.work_dir / "ear_v13_run", cfg=cfg, steps=steps, batch_size=batch_size, lr=args.lr, min_lr=args.min_lr, warmup_steps=args.warmup_steps, max_minutes=args.max_minutes, init_from=args.init_from, ema_decay=args.ema_decay, rir_prob=args.rir_prob, rir_start_step=args.rir_start_step, spec_aug_start_step=args.spec_aug_start_step, aug_start_step=args.aug_start_step, acoustic_aug_prob=args.acoustic_aug_prob, sc_ctc_weight=args.sc_ctc_weight, swa_tail_k=args.swa_tail_k, collapse_watchdog_step=args.collapse_watchdog_step)
    if not all(torch.isfinite(p).all() for p in model.parameters()): raise RuntimeError(f"Non-finite weights detected in ShobdoEarFC22 {rev} before export")

    base_payload: dict[str, Any] = {"family": "ear_v1", "revision": rev, "experiment_id": args.exp_id, "experiment_ids": [args.exp_id], "preset": args.preset, "gpu": gpu_name, "elapsed_s": round(time.time() - t0, 1), "train_utterances": len(tr_prep), "train_hours": round(sum(x["dur"] for x in tr_prep) / 3600.0, 2), "source_hours": data["source_hours"], "mel_stat_summary": mel_stat_summary, "bpe_vocab_summary": bpe_vocab_summary, "leakage_violations": int(data["leakage_violations"]) + int(lm_summary["leakage_violations"]), "params": tr_info["ear_params"], "training": tr_info, "lm_summary": lm_summary, "synth_replay_summary": replay_summary}
    if (tr_info.get("collapse_watchdog") or {}).get("triggered"):
        early_payload = {**base_payload, "training_mode": f"ear_{rev}_early_blank_collapse_terminated", "collapse_watchdog": tr_info["collapse_watchdog"]}
        dec = decide_ear_v13_experiment(early_payload, tsv_path=args.results_tsv, exp_id=args.exp_id, commit=_git_short_commit(REPO_ROOT))
        early_payload.update({"ear_v13_gates": dec["gates"], "karpathy_decision": dec}); write_strict_json(args.out_dir / "ear_v1.json", early_payload); return 0

    parity_max_err = verify_ear_streaming_parity(model, cfg, max_err=DEFAULT_MAX_PARITY_ERR, strict_lt=False)
    exp_dir = args.out_dir / "ear_v1_models"; exp_dir.mkdir(parents=True, exist_ok=True); ear_int8 = exp_dir / "shobdo-ear-fc22-int8.onnx"
    qres = export_ear_streaming_onnx(model, ear_int8); qres["conv_integer_nodes"] = sum(1 for n in onnx.load(str(ear_int8)).graph.node if n.op_type == "ConvInteger")
    lm_path = exp_dir / "shobdo-ear-lm.json"; lm_bytes = lm.save(lm_path); lm_summary.update(json_bytes=lm_bytes, json_kb=round(lm_bytes / 1024.0, 2))
    write_strict_json(exp_dir / "shobdo-ear-meta.json", {"model": "shobdo-ear-fc22", "version": rev.lstrip("v"), "experiment_id": args.exp_id, "onnx_file": ear_int8.name, "lm_file": lm_path.name, "lm_weight_default": float(args.lm_weight), "word_bonus_default": float(args.word_bonus), "vocab_size": len(pieces), "blank_id": 0, "beam_size_default": int(args.beam_size), "pieces": pieces, "cache_shapes": {k: list(v) for k, v in cfg.cache_shapes().items()}, "streaming_parity_max_err": parity_max_err, "mel_mean": [round(float(v), 6) for v in mean_vec.tolist()], "mel_inv_std": [round(float(v), 6) for v in inv_std_vec.tolist()], **cfg.to_dict()})

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model_gpu = model.to(dev).eval()
    bench_fp32, bench_fp32_b8, bench_int8, bench_int8_b8, bench_int8_lm, conf_hists = {}, {}, {}, {}, {}, {}
    for name, items in te_prep.items():
        if not items: continue
        fp_g, fp_b = evaluate_ear_samples(model_gpu, items, pieces, dev, beam_size=1), evaluate_ear_samples(model_gpu, items, pieces, dev, beam_size=args.beam_size)
        fp_g.update(beam8_cer_pct=fp_b["cer_pct"], beam8_wer_pct=fp_b["wer_pct"]); bench_fp32[name], bench_fp32_b8[name] = fp_g, fp_b
        i8_g, i8_b, i8_l, chist = _eval_onnx_ear_streaming_v13(ear_int8, items[:200], pieces, cfg, mean_vec, inv_std_vec, lm=lm, beam_size=args.beam_size, lm_weight=args.lm_weight, word_bonus=args.word_bonus, already_normalized=True)
        bench_int8[name], bench_int8_b8[name], bench_int8_lm[name], conf_hists[name] = i8_g, i8_b, i8_l, chist

    sample_lp = []
    if te_prep.get("fleurs_bn_test"):
        with torch.inference_mode(): sample_lp = model_gpu(torch.as_tensor(te_prep["fleurs_bn_test"][0]["mel"], dtype=torch.float32, device=dev)[None])[0].cpu().float().tolist()
    write_tar_gz_from_dir(args.out_dir / "ear_v1_bundle.tar.gz", exp_dir)
    ref_int8 = bench_int8.get("subakko_bd_test") or bench_int8.get("fleurs_bn_test") or {}
    payload = {
        **base_payload, "elapsed_s": round(time.time() - t0, 1),
        "training_mode": "ear_v20_full_subak_ben10_cv17_stratified_vtlp_eq_sc_ctc3_ema9995_top8swa" if rev == EAR_V20_REVISION else "ear_v13_rir_free_specaug_v2_snr_ema999_voice_replay_compact_bigram_lm",
        "streaming_parity_max_err": parity_max_err, "cache_ram_mb": round(cfg.cache_ram_bytes(dtype_bytes=2) / 1e6, 2),
        "canary_sc_ctc_loss_start_end": tr_info["loss_start_end"], "onnx_export": qres,
        "cpu_1t_chunk_320ms_latency_ms": ref_int8.get("cpu_1t_chunk_320ms_ms", 0.0), "cpu_1t_rtf": ref_int8.get("cpu_1t_rtf", 0.0),
        "benchmarks_fp32": bench_fp32, "benchmarks_fp32_beam8": bench_fp32_b8, "benchmarks_streaming_int8": bench_int8,
        "benchmarks_streaming_int8_beam8": bench_int8_b8, "benchmarks_streaming_int8_beam8_lm": bench_int8_lm,
        "ctc_confidence_histograms": conf_hists, "interpretability": ear_ctc_spike_summary(sample_lp) if sample_lp else {},
    }
    dec = decide_ear_v13_experiment(payload, tsv_path=args.results_tsv, exp_id=args.exp_id, commit=_git_short_commit(REPO_ROOT))
    payload.update({"ear_v13_gates": dec["gates"], "karpathy_decision": dec}); write_strict_json(args.out_dir / "ear_v1.json", payload)
    if args.record_ledger and args.results_tsv.is_file():
        r = dec["tsv_row"]; append_experiment(ExperimentRow(exp_id=r["exp_id"], track=r["track"], commit=r["commit"], gpu=r["gpu"], budget_s=float(r["budget_s"]), primary_metric=r["primary_metric"], primary_val=float(r["primary_val"]), secondary_summary=r["secondary_summary"], onnx_mb=float(r["onnx_mb"]), status=r["status"], description=r["description"]), tsv_path=args.results_tsv)
    print(f"[ear-v13] DONE decision={dec['status']} SUBAK={dec['candidate_subakko_cer_pct']}% (frontier={dec['frontier_subakko_cer_pct']}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
