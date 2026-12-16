"""EXP-EAR-009 / EXP-EAR-011: Clean-Room Modified Kneser-Ney 3-Gram + Char-4Gram Backoff LM Builder & 24-Cell Evaluator.

Builds a zero-leakage `ModifiedKneserNeyLM` (`schema_version=2`, <= 1.5 MB `.json.gz`;
`--preset exp_ear_011_v2` targets <= 1.45 MB) for Shobdo Ear v1.4 strictly from registered
clean-room corpora:
  - `mehedihasanbijoy/BanglaPRCorpus` (MIT)
  - `nahid-hub/BanglaGEC` (CC-BY-4.0)
  - `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0, train split only, studio only)
  - `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0, train split only)
  - [exp_ear_011_v2] `aplycaebous/BanglaTLit` (MIT, train split only)
  - [exp_ear_011_v2] `zmsali/bangla-dialect-normalization` (Vashantor CC-BY-4.0 / Apache-2.0, train standard_bn only)
  - [exp_ear_011_v2] optional ungated `ai4bharat/sangraha` (CC-BY-4.0 verified bn streaming sample, graceful fallback)

Applies strict 4-layer anti-leakage scrubbing (`scripts/antileak_global.py`) against:
  - `SUST-CSE-Speech/SUBAK.KO` val/test
  - `SPRINGLab/IndicTTS_Bengali` val/test
  - `google/fleurs` (`bn_in`) test
  - [exp_ear_011_v2] `aplycaebous/BanglaTLit` & Vashantor held-out val/test splits
  - `eval/frozen_blocklist.json` (salted SHA-256 + 64-perm 13-gram MinHash)
and asserts `0` leakage violations before fitting.

Evaluates a 24-cell `(lm_weight, word_bonus, char_backoff_weight)` N-best rescoring grid on live
`shobdo-ear-fc22-int8.onnx` across `SUBAK.KO`, `IndicTTS`, and zero-shot `FLEURS-bn` (N=200 each)
with paired bootstrap 95% CIs + two-sided permutation p-values, emitting:
  - `<out_dir>/shobdo-ear-kn3-lm.json.gz` (`schema_version=2`, <= 1.5 MB; <= 1.45 MB in `exp_ear_011_v2`)
  - `<out_dir>/ear_kn_lm_eval_v1.json` (strict finite JSON, `allow_nan=False`)
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
import gc
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer, edit_distance, paired_bootstrap_ci, wer  # noqa: E402
from scripts.antileak_global import (  # noqa: E402
    DEFAULT_BLOCKLIST,
    assert_registered_source,
    assert_zero_leakage,
    filter_leaked_train_rows,
)
from shobdo_ear import EarConfig  # noqa: E402
from shobdo_ear.decode import ctc_confidence_metrics  # noqa: E402
from shobdo_ear.frontend import LOG_FLOOR, ctc_greedy_decode  # noqa: E402
from shobdo.kn_lm import (  # noqa: E402
    DEFAULT_MAX_BIGRAMS,
    DEFAULT_MAX_GZIP_BYTES,
    DEFAULT_MAX_TRIGRAMS,
    DEFAULT_MAX_UNIGRAMS,
    ModifiedKneserNeyLM,
    normalize_kn_text,
    rescore_ctc_nbest_with_kn_lm,
    tokenize_kn_text,
)
from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm  # noqa: E402

EXPERIMENT_ID = "EXP-EAR-009"
V2_EXPERIMENT_ID = "EXP-EAR-011"
DEFAULT_PRESET = "exp_ear_009"
LM_ARTIFACT_NAME = "shobdo-ear-kn3-lm.json.gz"
EVAL_REPORT_NAME = "ear_kn_lm_eval_v1.json"

CLEAN_ROOM_LM_CORPORA: tuple[str, ...] = (
    "mehedihasanbijoy/BanglaPRCorpus",
    "nahid-hub/BanglaGEC",
    "SUST-CSE-Speech/SUBAK.KO",
    "SPRINGLab/IndicTTS_Bengali",
)
CLEAN_ROOM_LM_CORPORA_V2: tuple[str, ...] = CLEAN_ROOM_LM_CORPORA + (
    "aplycaebous/BanglaTLit",
    "zmsali/bangla-dialect-normalization",
)
OPTIONAL_LM_CORPORA_V2: tuple[str, ...] = (
    "ai4bharat/sangraha",
)
HELD_OUT_EVAL_CORPORA: tuple[str, ...] = (
    "google/fleurs",
)
ALL_REGISTERED_CORPORA: tuple[str, ...] = CLEAN_ROOM_LM_CORPORA + HELD_OUT_EVAL_CORPORA
ALL_REGISTERED_CORPORA_V2: tuple[str, ...] = (
    CLEAN_ROOM_LM_CORPORA_V2 + OPTIONAL_LM_CORPORA_V2 + HELD_OUT_EVAL_CORPORA
)

# 4 x 2 x 3 = 24-cell N-best rescoring sweep grid
LM_WEIGHTS: tuple[float, ...] = (0.10, 0.20, 0.30, 0.45)
WORD_BONUSES: tuple[float, ...] = (0.0, 0.15)
CHAR_BACKOFF_WEIGHTS: tuple[float, ...] = (0.0, 0.50, 1.00)

DEFAULT_OUT_DIR = Path("/content/shobdo/out")
DEFAULT_WORK_DIR = Path("/content/shobdo/exp_ear_kn_lm")
MAX_GZIP_BUDGET_BYTES = 1_500_000
V2_MAX_GZIP_BUDGET_BYTES = 1_450_000
V2_MAX_UNIGRAMS = 50_000
V2_MAX_BIGRAMS = 80_000
V2_MAX_TRIGRAMS = 65_000

KN_LM_PRESETS: dict[str, dict[str, Any]] = {
    "exp_ear_009": {
        "preset": "exp_ear_009",
        "experiment_id": EXPERIMENT_ID,
        "train_corpora": CLEAN_ROOM_LM_CORPORA,
        "optional_corpora": (),
        "eval_corpora": HELD_OUT_EVAL_CORPORA,
        "max_unigrams": DEFAULT_MAX_UNIGRAMS,
        "max_bigrams": DEFAULT_MAX_BIGRAMS,
        "max_trigrams": DEFAULT_MAX_TRIGRAMS,
        "min_unigram_count": 2,
        "min_bigram_count": 2,
        "min_trigram_count": 2,
        "max_gzip_bytes": DEFAULT_MAX_GZIP_BYTES,
        "banglapr_cap": 80_000,
        "banglagec_cap": 80_000,
        "subak_train_shards": 47,
        "banglatlit_cap": 0,
        "vashantor_cap": 0,
        "sangraha_cap": 0,
        "description": (
            "EXP-EAR-009 baseline KN3+Char4 LM (30k/45k/35k caps, <= 1.48 MB gz) on "
            "BanglaPRCorpus + BanglaGEC + SUBAK.KO train + IndicTTS train."
        ),
    },
    "exp_ear_011_v2": {
        "preset": "exp_ear_011_v2",
        "experiment_id": V2_EXPERIMENT_ID,
        "train_corpora": CLEAN_ROOM_LM_CORPORA_V2,
        "optional_corpora": OPTIONAL_LM_CORPORA_V2,
        "eval_corpora": HELD_OUT_EVAL_CORPORA,
        "max_unigrams": V2_MAX_UNIGRAMS,
        "max_bigrams": V2_MAX_BIGRAMS,
        "max_trigrams": V2_MAX_TRIGRAMS,
        "min_unigram_count": 2,
        "min_bigram_count": 2,
        "min_trigram_count": 2,
        "max_gzip_bytes": V2_MAX_GZIP_BUDGET_BYTES,
        "banglapr_cap": 200_000,
        "banglagec_cap": 200_000,
        "subak_train_shards": 47,
        "banglatlit_cap": 50_000,
        "vashantor_cap": 20_000,
        "sangraha_cap": 60_000,
        "description": (
            "EXP-EAR-011 v2 scaled clean-room KN3+Char4 LM (50k/80k/65k caps, <= 1.45 MB gz, "
            "schema_version=2) adding BanglaTLit train, Vashantor train standard_bn, and optional "
            "ungated ai4bharat/sangraha verified bn sample with 4-layer exact + 13-gram MinHash scrubbing."
        ),
    },
    "exp_ear_013_v3": {
        "preset": "exp_ear_013_v3",
        "experiment_id": "EXP-EAR-013",
        "train_corpora": CLEAN_ROOM_LM_CORPORA_V2,
        "optional_corpora": OPTIONAL_LM_CORPORA_V2,
        "eval_corpora": HELD_OUT_EVAL_CORPORA,
        "max_unigrams": 52_000,
        "max_bigrams": 85_000,
        "max_trigrams": 70_000,
        "min_unigram_count": 3,
        "min_bigram_count": 3,
        "min_trigram_count": 3,
        "max_gzip_bytes": V2_MAX_GZIP_BUDGET_BYTES,
        "banglapr_cap": 300_000,
        "banglagec_cap": 250_000,
        "subak_train_shards": 47,
        "banglatlit_cap": 100_000,
        "vashantor_cap": 50_000,
        "sangraha_cap": 400_000,
        "description": (
            "EXP-EAR-013 v3 1M+ sentence clean-room KN3+Char4 LM (52k/85k/70k top-MI caps, <= 1.45 MB gz, "
            "schema_version=2) trained on >1.1M de-leaked sentences across BanglaPR, BanglaGEC, SUBAK, "
            "IndicTTS, BanglaTLit, Vashantor, and Sangraha."
        ),
    },
}

_SENT_SPLIT_RE = re.compile(r"[।\n!?]+")


def get_kn_lm_preset(preset: str = DEFAULT_PRESET) -> dict[str, Any]:
    """Return a validated copy of a KN3 LM build preset config."""
    key = str(preset or DEFAULT_PRESET).strip()
    if key not in KN_LM_PRESETS:
        raise ValueError(f"Unknown KN LM preset {preset!r}; expected one of {tuple(KN_LM_PRESETS)}")
    return dict(KN_LM_PRESETS[key])


def resolve_blocklist_path(explicit: Path | None = None) -> Path:
    """Resolve frozen blocklist path (`data/frozen_blocklist.json` if present, else `eval/frozen_blocklist.json`)."""
    if explicit is not None:
        return Path(explicit)
    data_bl = REPO_ROOT / "data" / "frozen_blocklist.json"
    if data_bl.is_file():
        return data_bl
    return DEFAULT_BLOCKLIST


def verify_kn_lm_provenance(
    registry_path: Path | None = None,
    *,
    preset: str = DEFAULT_PRESET,
) -> dict[str, Any]:
    """Assert every LM training, optional, and evaluation corpus is registered clean-room with allowed SPDX."""
    cfg = get_kn_lm_preset(preset)
    train_corpora: tuple[str, ...] = tuple(cfg["train_corpora"])
    optional_corpora: tuple[str, ...] = tuple(cfg.get("optional_corpora") or ())
    eval_corpora: tuple[str, ...] = tuple(cfg["eval_corpora"])
    entries: dict[str, dict[str, Any]] = {}
    kwargs = {"registry_path": registry_path} if registry_path is not None else {}
    for cid in train_corpora + optional_corpora + eval_corpora:
        ent = assert_registered_source(cid, **kwargs)
        entries[cid] = {"spdx": ent["spdx"], "kind": ent["kind"]}
    return {
        "preset": cfg["preset"],
        "experiment_id": cfg["experiment_id"],
        "verified_train_corpora": list(train_corpora),
        "verified_optional_corpora": list(optional_corpora),
        "verified_eval_corpora": list(eval_corpora),
        "entries": entries,
        "ok": True,
    }


def _sanitize_finite(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite(v) for v in obj]
    return obj


def _write_strict_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_finite(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _ensure_deps() -> None:
    pkgs = [
        ("onnxruntime", "onnxruntime"),
        ("numpy", "numpy"),
        ("huggingface_hub", "huggingface_hub"),
        ("pyarrow", "pyarrow"),
        ("soundfile", "soundfile"),
        ("scipy", "scipy"),
    ]
    missing = []
    for mod, pkg in pkgs:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[kn-lm] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def scrub_and_fit_kn_lm(
    train_texts: Sequence[str],
    heldout_texts: Sequence[str],
    *,
    blocklist_path: Path | None = None,
    max_unigrams: int = DEFAULT_MAX_UNIGRAMS,
    max_bigrams: int = DEFAULT_MAX_BIGRAMS,
    max_trigrams: int = DEFAULT_MAX_TRIGRAMS,
    min_unigram_count: int = 1,
    min_bigram_count: int = 1,
    min_trigram_count: int = 1,
    max_gzip_bytes: int = DEFAULT_MAX_GZIP_BYTES,
) -> tuple[ModifiedKneserNeyLM, dict[str, Any]]:
    """Run strict 4-layer anti-leakage scrubbing and train `ModifiedKneserNeyLM` (<= 1.5 MB gz).

    4 anti-leakage layers:
      1. Exact canonical match filter against all held-out val/test splits.
      2. Salted SHA-256 match filter against `frozen_blocklist.json`.
      3. 64-permutation 13-gram MinHash near-duplicate filter (Jaccard >= 0.80).
      4. Final fail-closed `assert_zero_leakage(...)` asserting 0 violations.
    """
    bl_path = resolve_blocklist_path(blocklist_path)
    tr_rows = [
        {"src": norm, "tgt": norm}
        for raw in train_texts
        if (norm := normalize_kn_text(raw)) and len(norm) >= 2
    ]
    held_rows = [
        {"src": norm, "tgt": norm}
        for raw in heldout_texts
        if (norm := normalize_kn_text(raw)) and len(norm) >= 2
    ]

    clean_rows, scrub_stats = filter_leaked_train_rows(tr_rows, held_rows, blocklist_path=bl_path)
    leak_report = assert_zero_leakage(clean_rows, held_rows, blocklist_path=bl_path)
    if int(leak_report["violations"]) != 0:
        raise RuntimeError(f"KN LM anti-leakage check failed: {leak_report}")

    clean_texts = [r["src"] for r in clean_rows]
    lm = ModifiedKneserNeyLM.from_texts(
        clean_texts,
        max_unigrams=max_unigrams,
        max_bigrams=max_bigrams,
        max_trigrams=max_trigrams,
        min_unigram_count=min_unigram_count,
        min_bigram_count=min_bigram_count,
        min_trigram_count=min_trigram_count,
        max_gzip_bytes=max_gzip_bytes,
    )
    gz_bytes = len(lm.to_gzip_bytes())
    if gz_bytes > MAX_GZIP_BUDGET_BYTES:
        raise ValueError(f"ModifiedKneserNeyLM gzip exceeds 1.5 MB cap: {gz_bytes:,} bytes")
    if max_gzip_bytes > 0 and gz_bytes > int(max_gzip_bytes):
        raise ValueError(
            f"ModifiedKneserNeyLM gzip ({gz_bytes:,} B) exceeds target budget ({int(max_gzip_bytes):,} B)"
        )
    lm_schema_version = int(lm.meta.get("schema_version", 2))

    summary = {
        "input_sentences": len(tr_rows),
        "heldout_sentences_checked": len(held_rows),
        "clean_sentences": len(clean_texts),
        "blocklist_path": str(bl_path),
        "blocklist_hashes": int(leak_report["blocklist_hashes"]),
        "antileak_layers": [
            "exact_heldout_canonical_match",
            "frozen_blocklist_salted_sha256",
            "minhash64_13g_jaccard_0_80",
            "fail_closed_assert_zero_leakage",
        ],
        "scrub": scrub_stats,
        "leakage_violations": int(leak_report["violations"]),
        "lm_schema_version": lm_schema_version,
        "vocab_size": lm.vocab_size,
        "bigram_count": lm.bigram_count,
        "trigram_count": lm.trigram_count,
        "char_ngram_count": lm.char_ngram_count,
        "discounts2": list(lm.discounts2),
        "discounts3": list(lm.discounts3),
        "gzip_bytes": gz_bytes,
        "gzip_kb": round(gz_bytes / 1024.0, 2),
        "gzip_mb": round(gz_bytes / 1_000_000.0, 4),
        "max_gzip_bytes_target": int(max_gzip_bytes),
        "under_target_budget": bool(gz_bytes <= int(max_gzip_bytes)) if max_gzip_bytes > 0 else True,
        "under_1_5mb": bool(gz_bytes <= MAX_GZIP_BUDGET_BYTES),
    }
    return lm, summary


def _eval_hyp_list(refs: Sequence[str], hyps: Sequence[str], lm: ModifiedKneserNeyLM | None = None) -> dict[str, Any]:
    c_errs = [cer(r, h) * 100.0 for r, h in zip(refs, hyps)]
    w_errs = [wer(r, h) * 100.0 for r, h in zip(refs, hyps)]
    tot_c = sum(max(len(r.replace(" ", "")), 1) for r in refs)
    tot_w = sum(max(len(r.split()), 1) for r in refs)
    micro_c = 100.0 * sum(edit_distance(list(r.replace(" ", "")), list(h.replace(" ", ""))) for r, h in zip(refs, hyps)) / max(tot_c, 1)
    micro_w = 100.0 * sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps)) / max(tot_w, 1)
    exact = 100.0 * sum(1 for r, h in zip(refs, hyps) if r == h) / max(len(refs), 1)

    oov_toks = 0
    tot_toks = 0
    if lm is not None:
        for h in hyps:
            toks = tokenize_kn_text(h)
            tot_toks += len(toks)
            oov_toks += lm.count_oov_words(toks)
    oov_rate = 100.0 * oov_toks / max(tot_toks, 1)

    return {
        "n": len(refs),
        "cer_pct": round(micro_c, 2),
        "wer_pct": round(micro_w, 2),
        "exact_pct": round(exact, 2),
        "hyp_oov_rate_pct": round(oov_rate, 2),
        "per_item_cer_pct": c_errs,
        "per_item_wer_pct": w_errs,
    }


def run_24cell_nbest_sweep(
    lps: Sequence[Sequence[Sequence[float]]],
    refs: Sequence[str],
    pieces: Sequence[str],
    lm: ModifiedKneserNeyLM,
    *,
    beam_size: int = 8,
    lm_weights: Sequence[float] = LM_WEIGHTS,
    word_bonuses: Sequence[float] = WORD_BONUSES,
    char_backoff_weights: Sequence[float] = CHAR_BACKOFF_WEIGHTS,
    n_bootstrap: int = 1000,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Cache acoustic Beam-K N-best hypotheses once and sweep all 24 `(lw, wb, cw)` cells."""
    n_items = max(len(lps), 1)

    # 1. Greedy + acoustic Beam-K baseline (cached ONCE per utterance)
    greedy_hyps = [
        ctc_greedy_decode([int(max(range(len(r)), key=lambda i: r[i])) for r in lp], pieces)
        for lp in lps
    ]
    greedy_res = _eval_hyp_list(refs, greedy_hyps, lm=lm)

    t_b0 = time.perf_counter()
    nbest_lists = [
        ctc_prefix_beam_with_lm(
            lp,
            pieces,
            beam_size=beam_size,
            lm=None,
            lm_weight=0.0,
            word_bonus=0.0,
            return_nbest=True,
        )
        for lp in lps
    ]
    beam_dec_ms = 1000.0 * (time.perf_counter() - t_b0) / float(n_items)
    beam_hyps = [nb[0]["text"] if nb else "" for nb in nbest_lists]
    beam_res = _eval_hyp_list(refs, beam_hyps, lm=lm)
    nbest_pairs_all = [[(h["text"], float(h["acoustic_score"])) for h in nb] for nb in nbest_lists]

    # Reference OOV rate diagnostic
    ref_toks = [t for r in refs for t in tokenize_kn_text(r)]
    ref_oov_pct = round(100.0 * lm.count_oov_words(ref_toks) / max(len(ref_toks), 1), 2)

    # 2. Full 24-cell (lm_weight x word_bonus x char_backoff_weight) sweep
    grid: list[dict[str, Any]] = []
    cell_hyps_map: dict[tuple[float, float, float], list[str]] = {}
    cell_eval_map: dict[tuple[float, float, float], dict[str, Any]] = {}

    best_cell: dict[str, Any] | None = None
    best_hyps: list[str] = beam_hyps
    best_eval: dict[str, Any] = beam_res

    best_no_char: dict[str, Any] | None = None
    best_with_char: dict[str, Any] | None = None

    for lw in lm_weights:
        for wb in word_bonuses:
            for cw in char_backoff_weights:
                tr0 = time.perf_counter()
                hyps: list[str] = []
                for pairs in nbest_pairs_all:
                    if pairs:
                        ranked = rescore_ctc_nbest_with_kn_lm(
                            pairs,
                            lm,
                            lm_weight=float(lw),
                            word_bonus=float(wb),
                            char_backoff_weight=float(cw),
                        )
                        hyps.append(ranked[0]["text"] if ranked else "")
                    else:
                        hyps.append("")
                rescore_ms = 1000.0 * (time.perf_counter() - tr0) / float(n_items)
                ev = _eval_hyp_list(refs, hyps, lm=lm)
                row = {
                    "lm_weight": float(lw),
                    "word_bonus": float(wb),
                    "char_backoff_weight": float(cw),
                    "cer_pct": ev["cer_pct"],
                    "wer_pct": ev["wer_pct"],
                    "exact_pct": ev["exact_pct"],
                    "hyp_oov_rate_pct": ev["hyp_oov_rate_pct"],
                    "delta_cer_vs_beam8_pp": round(ev["cer_pct"] - beam_res["cer_pct"], 2),
                    "delta_wer_vs_beam8_pp": round(ev["wer_pct"] - beam_res["wer_pct"], 2),
                    "rescore_ms_per_utt": round(rescore_ms, 4),
                    "decode_ms_per_utt": round(beam_dec_ms + rescore_ms, 2),
                }
                key = (float(lw), float(wb), float(cw))
                grid.append(row)
                cell_hyps_map[key] = hyps
                cell_eval_map[key] = ev

                rank_k = (row["cer_pct"], row["wer_pct"], -row["exact_pct"], row["lm_weight"], row["word_bonus"], row["char_backoff_weight"])
                if best_cell is None or rank_k < (
                    best_cell["cer_pct"],
                    best_cell["wer_pct"],
                    -best_cell["exact_pct"],
                    best_cell["lm_weight"],
                    best_cell["word_bonus"],
                    best_cell["char_backoff_weight"],
                ):
                    best_cell = row
                    best_hyps = hyps
                    best_eval = ev

                if float(cw) == 0.0:
                    if best_no_char is None or (row["cer_pct"], row["wer_pct"]) < (best_no_char["cer_pct"], best_no_char["wer_pct"]):
                        best_no_char = row
                else:
                    if best_with_char is None or (row["cer_pct"], row["wer_pct"]) < (best_with_char["cer_pct"], best_with_char["wer_pct"]):
                        best_with_char = row

    cer_ci = paired_bootstrap_ci(
        best_eval["per_item_cer_pct"],
        beam_res["per_item_cer_pct"],
        n_resamples=n_bootstrap,
        seed=seed,
    )
    wer_ci = paired_bootstrap_ci(
        best_eval["per_item_wer_pct"],
        beam_res["per_item_wer_pct"],
        n_resamples=n_bootstrap,
        seed=seed,
    )

    char_ablation: dict[str, Any] = {}
    if best_no_char is not None and best_with_char is not None:
        k_no = (best_no_char["lm_weight"], best_no_char["word_bonus"], best_no_char["char_backoff_weight"])
        k_wi = (best_with_char["lm_weight"], best_with_char["word_bonus"], best_with_char["char_backoff_weight"])
        char_ablation = {
            "best_without_char_backoff": best_no_char,
            "best_with_char_backoff": best_with_char,
            "delta_cer_char_minus_nochar_pp": round(best_with_char["cer_pct"] - best_no_char["cer_pct"], 2),
            "delta_wer_char_minus_nochar_pp": round(best_with_char["wer_pct"] - best_no_char["wer_pct"], 2),
            "paired_bootstrap_cer_char_minus_nochar": paired_bootstrap_ci(
                cell_eval_map[k_wi]["per_item_cer_pct"],
                cell_eval_map[k_no]["per_item_cer_pct"],
                n_resamples=n_bootstrap,
                seed=seed + 1,
            ),
            "paired_bootstrap_wer_char_minus_nochar": paired_bootstrap_ci(
                cell_eval_map[k_wi]["per_item_wer_pct"],
                cell_eval_map[k_no]["per_item_wer_pct"],
                n_resamples=n_bootstrap,
                seed=seed + 1,
            ),
        }

    return {
        "ref_oov_rate_pct": ref_oov_pct,
        "greedy": {k: v for k, v in greedy_res.items() if not k.startswith("per_item_")},
        "beam8": {
            **{k: v for k, v in beam_res.items() if not k.startswith("per_item_")},
            "decode_ms_per_utt": round(beam_dec_ms, 2),
        },
        "beam8_res": beam_res,
        "beam8_hyps": beam_hyps,
        "grid_count": len(grid),
        "grid": grid,
        "optimal_cell": best_cell,
        "optimal_hyps": best_hyps,
        "optimal_eval": best_eval,
        "paired_bootstrap_cer_opt_minus_beam8": cer_ci,
        "paired_bootstrap_wer_opt_minus_beam8": wer_ci,
        "char_backoff_ablation": char_ablation,
        "cell_eval_map": cell_eval_map,
    }


def select_global_operating_point(
    split_sweeps: Mapping[str, Mapping[str, Any]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Select one shared `(lm_weight, word_bonus, char_backoff_weight)` across all splits."""
    split_names = [k for k, v in split_sweeps.items() if v.get("grid")]
    if not split_names:
        return {}
    by_key: dict[tuple[float, float, float], list[dict[str, Any]]] = {}
    for sp in split_names:
        for row in split_sweeps[sp]["grid"]:
            key = (row["lm_weight"], row["word_bonus"], row["char_backoff_weight"])
            by_key.setdefault(key, []).append(row)

    candidates: list[dict[str, Any]] = []
    for key, rows in by_key.items():
        if len(rows) != len(split_names):
            continue
        mean_dcer = sum(r["delta_cer_vs_beam8_pp"] for r in rows) / float(len(rows))
        mean_dwer = sum(r["delta_wer_vs_beam8_pp"] for r in rows) / float(len(rows))
        max_dcer = max(r["delta_cer_vs_beam8_pp"] for r in rows)
        candidates.append({
            "lm_weight": key[0],
            "word_bonus": key[1],
            "char_backoff_weight": key[2],
            "mean_delta_cer_pp": round(mean_dcer, 3),
            "mean_delta_wer_pp": round(mean_dwer, 3),
            "worst_split_delta_cer_pp": round(max_dcer, 2),
        })
    candidates.sort(key=lambda c: (c["mean_delta_cer_pp"], c["mean_delta_wer_pp"], c["worst_split_delta_cer_pp"]))
    best = candidates[0]
    best_key = (best["lm_weight"], best["word_bonus"], best["char_backoff_weight"])

    per_split: dict[str, Any] = {}
    for sp in split_names:
        sw = split_sweeps[sp]
        ev = sw["cell_eval_map"][best_key]
        b8 = sw["beam8_res"]
        per_split[sp] = {
            "cer_pct": ev["cer_pct"],
            "wer_pct": ev["wer_pct"],
            "delta_cer_vs_beam8_pp": round(ev["cer_pct"] - b8["cer_pct"], 2),
            "delta_wer_vs_beam8_pp": round(ev["wer_pct"] - b8["wer_pct"], 2),
            "paired_bootstrap_cer_vs_beam8": paired_bootstrap_ci(
                ev["per_item_cer_pct"],
                b8["per_item_cer_pct"],
                n_resamples=n_bootstrap,
                seed=seed,
            ),
            "paired_bootstrap_wer_vs_beam8": paired_bootstrap_ci(
                ev["per_item_wer_pct"],
                b8["per_item_wer_pct"],
                n_resamples=n_bootstrap,
                seed=seed,
            ),
        }
    return {
        **best,
        "per_split": per_split,
    }


def _split_clean_bn_sentences(raw_doc: str, *, min_len: int = 6, max_len: int = 240) -> list[str]:
    """Split a Bangla prose document into clean NFC-normalized sentence slices."""
    out: list[str] = []
    for part in _SENT_SPLIT_RE.split(str(raw_doc or "")):
        t = normalize_kn_text(part)
        if min_len <= len(t) <= max_len:
            out.append(t)
    return out


def _load_optional_sangraha_bn_sample(work_dir: Path, *, cap: int) -> tuple[list[str], dict[str, Any]]:
    """Stream an ungated clean-room `ai4bharat/sangraha` verified/ben sample with graceful fallback."""
    if int(cap) <= 0:
        return [], {"status": "disabled", "sentences": 0}
    assert_registered_source("ai4bharat/sangraha")
    texts: list[str] = []

    # Primary path: HuggingFace `datasets` streaming iterator (zero full-dataset download)
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("ai4bharat/sangraha", data_dir="verified/ben", split="train", streaming=True)
        for row in ds:
            raw_doc = row.get("doc") or row.get("text") or ""
            for sent in _split_clean_bn_sentences(str(raw_doc)):
                texts.append(sent)
                if len(texts) >= int(cap):
                    return texts, {"status": "ok_streaming", "sentences": len(texts)}
        return texts, {"status": "ok_streaming", "sentences": len(texts)}
    except Exception as stream_exc:
        stream_err = str(stream_exc)

    # Secondary path: single verified/ben parquet shard via huggingface_hub
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
        import pyarrow as pa
        import pyarrow.parquet as pq

        repo_files = sorted(
            f
            for f in list_repo_files("ai4bharat/sangraha", repo_type="dataset")
            if "verified/ben" in f and f.endswith(".parquet")
        )
        max_shards = max(2, int(cap) // 80_000 + 2)
        for rel in repo_files[:max_shards]:
            if len(texts) >= int(cap):
                break
            lp = Path(
                hf_hub_download(
                    "ai4bharat/sangraha",
                    rel,
                    repo_type="dataset",
                    local_dir=str(work_dir / "hf_sangraha"),
                )
            )
            sc = pq.read_schema(lp)
            tcol = next((c for c in ("doc", "text") if c in sc.names), sc.names[0])
            tbl = pq.read_table(lp, columns=[tcol])
            for raw_doc in tbl.column(tcol).to_pylist():
                for sent in _split_clean_bn_sentences(str(raw_doc or "")):
                    texts.append(sent)
                    if len(texts) >= int(cap):
                        break
                if len(texts) >= int(cap):
                    break
            del tbl
            pa.default_memory_pool().release_unused()
            gc.collect()
        if texts:
            return texts, {"status": "ok_parquet", "sentences": len(texts)}
        return [], {"status": "fallback_unavailable", "sentences": 0, "reason": f"no verified/ben shards ({stream_err})"}
    except Exception as pq_exc:
        print(f"[kn-lm] Optional ai4bharat/sangraha unavailable (graceful fallback): {pq_exc}", flush=True)
        return [], {
            "status": "fallback_unavailable",
            "sentences": 0,
            "reason": f"streaming={stream_err}; parquet={pq_exc}",
        }


def _load_clean_room_corpora_and_test_audio(
    work_dir: Path,
    *,
    max_per_split: int = 200,
    banglapr_cap: int = 80_000,
    banglagec_cap: int = 80_000,
    subak_train_shards: int = 47,
    banglatlit_cap: int = 0,
    vashantor_cap: int = 0,
    sangraha_cap: int = 0,
    preset: str = DEFAULT_PRESET,
) -> dict[str, Any]:
    """Fetch registered clean-room Bangla corpora + held-out audio splits for Ear v1.4 eval."""
    verify_kn_lm_provenance(preset=preset)

    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.colab_exp_chain_calibration import _decode_audio_16k, _fast_log_mel_16k
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.text import normalize_bangla

    train_texts: list[str] = []
    heldout_texts: list[str] = []
    source_counts: dict[str, int] = {
        "banglapr_train": 0,
        "banglagec_train": 0,
        "subakko_train": 0,
        "indictts_train": 0,
        "banglatlit_train": 0,
        "vashantor_train": 0,
        "sangraha_verified_bn": 0,
        "subakko_val_test_heldout": 0,
        "indictts_val_test_heldout": 0,
        "fleurs_test_heldout": 0,
        "banglatlit_heldout": 0,
        "vashantor_heldout": 0,
    }
    optional_source_status: dict[str, dict[str, Any]] = {}
    test_splits: dict[str, list[dict[str, Any]]] = {
        "subakko_bd_test": [],
        "indictts_in_test": [],
        "fleurs_bn_test": [],
    }

    # 1. mehedihasanbijoy/BanglaPRCorpus (MIT) - clean punctuated Bangla prose
    assert_registered_source("mehedihasanbijoy/BanglaPRCorpus")
    try:
        try:
            pr_shards = sorted(
                f
                for f in list_repo_files(
                    "mehedihasanbijoy/BanglaPRCorpus",
                    repo_type="dataset",
                    revision="refs/convert/parquet",
                )
                if f.startswith("default/train/") and f.endswith(".parquet")
            ) or ["default/train/0000.parquet"]
        except Exception:
            pr_shards = ["default/train/0000.parquet"]
        added = 0
        for rel in pr_shards:
            if added >= int(banglapr_cap):
                break
            pr_pq = Path(
                hf_hub_download(
                    "mehedihasanbijoy/BanglaPRCorpus",
                    rel,
                    repo_type="dataset",
                    revision="refs/convert/parquet",
                    local_dir=str(work_dir / "hf_banglapr"),
                )
            )
            sc = pq.read_schema(pr_pq)
            tcol = "target" if "target" in sc.names else ("source" if "source" in sc.names else sc.names[0])
            tbl = pq.read_table(pr_pq, columns=[tcol])
            for raw in tbl.column(tcol).to_pylist():
                t = normalize_kn_text(str(raw or ""))
                if 6 <= len(t) <= 240:
                    train_texts.append(t)
                    added += 1
                    if added >= int(banglapr_cap):
                        break
            del tbl
            pa.default_memory_pool().release_unused()
            gc.collect()
        source_counts["banglapr_train"] = added
        print(f"[kn-lm] Loaded BanglaPRCorpus (MIT): {added:,} train sentences", flush=True)
    except Exception as exc:
        print(f"[kn-lm] BanglaPRCorpus warning: {exc}", flush=True)

    # 2. nahid-hub/BanglaGEC (CC-BY-4.0) - grammatical Bangla sentences (Correct column only)
    assert_registered_source("nahid-hub/BanglaGEC")
    try:
        try:
            gec_shards = sorted(
                f
                for f in list_repo_files(
                    "nahid-hub/BanglaGEC",
                    repo_type="dataset",
                    revision="refs/convert/parquet",
                )
                if f.startswith("default/train/") and f.endswith(".parquet")
            ) or ["default/train/0000.parquet"]
        except Exception:
            gec_shards = ["default/train/0000.parquet"]
        added = 0
        for rel in gec_shards:
            if added >= int(banglagec_cap):
                break
            gec_pq = Path(
                hf_hub_download(
                    "nahid-hub/BanglaGEC",
                    rel,
                    repo_type="dataset",
                    revision="refs/convert/parquet",
                    local_dir=str(work_dir / "hf_banglagec"),
                )
            )
            sc = pq.read_schema(gec_pq)
            tcol = "Correct" if "Correct" in sc.names else ("correct" if "correct" in sc.names else sc.names[-1])
            tbl = pq.read_table(gec_pq, columns=[tcol])
            for raw in tbl.column(tcol).to_pylist():
                t = normalize_kn_text(str(raw or ""))
                if 6 <= len(t) <= 240:
                    train_texts.append(t)
                    added += 1
                    if added >= int(banglagec_cap):
                        break
            del tbl
            pa.default_memory_pool().release_unused()
            gc.collect()
        source_counts["banglagec_train"] = added
        print(f"[kn-lm] Loaded BanglaGEC (CC-BY-4.0): {added:,} train sentences", flush=True)
    except Exception as exc:
        print(f"[kn-lm] BanglaGEC warning: {exc}", flush=True)

    # 3. SUST-CSE-Speech/SUBAK.KO (CC-BY-4.0) - studio train texts + val/test heldout + test audio
    assert_registered_source("SUST-CSE-Speech/SUBAK.KO")
    sub_files = sorted(
        f for f in list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.endswith(".parquet")
    )
    sub_tr = [f for f in sub_files if "/train-" in f or "train" in f.lower()][: max(1, int(subak_train_shards))]
    sub_va = [f for f in sub_files if "/validation-" in f or "validation" in f.lower()]
    sub_te = [f for f in sub_files if "/test-" in f or "test" in f.lower()] or sub_files[-1:]

    print(
        f"[kn-lm] Loading SUBAK.KO: {len(sub_tr)} train shards, {len(sub_va)} val shards, {len(sub_te)} test shards...",
        flush=True,
    )
    for pf in sub_tr:
        lp = hf_hub_download("SUST-CSE-Speech/SUBAK.KO", pf, repo_type="dataset", local_dir=str(work_dir / "hf_subak"))
        sc = pq.read_schema(lp)
        tcol = next((c for c in ("transcription", "sentence", "text", "transcript") if c in sc.names), None)
        if not tcol:
            continue
        read_cols = [tcol] + (["file_path"] if "file_path" in sc.names else [])
        tbl = pq.read_table(lp, columns=read_cols)
        texts_col = tbl.column(tcol).to_pylist()
        paths_col = tbl.column("file_path").to_pylist() if "file_path" in sc.names else [""] * len(texts_col)
        for idx_r, (raw_s, fp_s) in enumerate(zip(texts_col, paths_col)):
            if fp_s and not is_allowed_subak_row({"path": str(fp_s), "id": str(idx_r)}):
                continue
            t = normalize_kn_text(str(raw_s or ""))
            if len(t) >= 4:
                train_texts.append(t)
                source_counts["subakko_train"] += 1
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    # SUBAK.KO validation transcripts -> strictly held-out scrub pool
    for pf in sub_va:
        lp = hf_hub_download("SUST-CSE-Speech/SUBAK.KO", pf, repo_type="dataset", local_dir=str(work_dir / "hf_subak"))
        sc = pq.read_schema(lp)
        tcol = next((c for c in ("transcription", "sentence", "text", "transcript") if c in sc.names), None)
        if not tcol:
            continue
        tbl = pq.read_table(lp, columns=[tcol])
        for raw_s in tbl.column(tcol).to_pylist():
            t = normalize_kn_text(str(raw_s or ""))
            if len(t) >= 4:
                heldout_texts.append(t)
                source_counts["subakko_val_test_heldout"] += 1
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    # SUBAK.KO test transcripts -> held-out scrub pool + audio for eval
    for pf in sub_te:
        lp = hf_hub_download("SUST-CSE-Speech/SUBAK.KO", pf, repo_type="dataset", local_dir=str(work_dir / "hf_subak"))
        tbl = pq.read_table(lp)
        cols = set(tbl.column_names)
        tcol = next((c for c in ("transcription", "sentence", "text", "transcript") if c in cols), "transcription")
        for idx_r, row in enumerate(tbl.to_pylist()):
            t = normalize_kn_text(str(row.get(tcol) or ""))
            if len(t) < 4:
                continue
            heldout_texts.append(t)
            source_counts["subakko_val_test_heldout"] += 1
            if len(test_splits["subakko_bd_test"]) >= max_per_split:
                continue
            if row.get("file_path") and not is_allowed_subak_row({"path": str(row.get("file_path")), "id": str(idx_r)}):
                continue
            aud = row.get("audio")
            b = aud.get("bytes") if isinstance(aud, dict) else None
            if not b:
                continue
            wav, dur = _decode_audio_16k(b)
            if wav is None:
                continue
            mel = _fast_log_mel_16k(wav)
            if len(mel) >= 24:
                test_splits["subakko_bd_test"].append({"mel": mel, "text": t, "dur": dur})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    # 4. SPRINGLab/IndicTTS_Bengali (CC-BY-4.0) - exact deterministic split_of matching Ear training
    assert_registered_source("SPRINGLab/IndicTTS_Bengali")
    ind_files = sorted(
        f for f in list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.endswith(".parquet")
    )
    print(f"[kn-lm] Loading IndicTTS_Bengali ({len(ind_files)} shards)...", flush=True)
    for pf in ind_files:
        lp = hf_hub_download("SPRINGLab/IndicTTS_Bengali", pf, repo_type="dataset", local_dir=str(work_dir / "hf_ind"))
        tbl = pq.read_table(lp)
        cols = set(tbl.column_names)
        tcol = next((c for c in ("text", "sentence", "transcript") if c in cols), None)
        if not tcol:
            continue
        for row in tbl.to_pylist():
            t = normalize_kn_text(str(row.get(tcol) or ""))
            if len(t) < 4:
                continue
            sp = split_of(normalize_bangla(t), 40, 40)
            if sp == "train":
                train_texts.append(t)
                source_counts["indictts_train"] += 1
            else:
                heldout_texts.append(t)
                source_counts["indictts_val_test_heldout"] += 1
                if sp == "test" and len(test_splits["indictts_in_test"]) < max_per_split:
                    aud = row.get("audio")
                    b = aud.get("bytes") if isinstance(aud, dict) else None
                    if b:
                        wav, dur = _decode_audio_16k(b)
                        if wav is not None:
                            mel = _fast_log_mel_16k(wav)
                            if len(mel) >= 24:
                                test_splits["indictts_in_test"].append({"mel": mel, "text": t, "dur": dur})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    # 5. google/fleurs (CC-BY-4.0) - STRICTLY held-out zero-shot OOD test audio & scrub texts
    assert_registered_source("google/fleurs")
    try:
        fl_pq = Path(
            hf_hub_download(
                "google/fleurs",
                "bn_in/test/0000.parquet",
                repo_type="dataset",
                revision="refs/convert/parquet",
                local_dir=str(work_dir / "hf_fleurs"),
            )
        )
    except Exception:
        fl_pq = Path(
            hf_hub_download(
                "google/fleurs",
                "parquet-data/bn_in/test-00000-of-00001.parquet",
                repo_type="dataset",
                local_dir=str(work_dir / "hf_fleurs"),
            )
        )
    tbl = pq.read_table(fl_pq)
    cols = set(tbl.column_names)
    tcol = next((c for c in ("transcription", "raw_transcription", "text") if c in cols), None)
    for row in tbl.to_pylist():
        t = normalize_kn_text(str(row.get(tcol) or "")) if tcol else ""
        if len(t) < 4:
            continue
        heldout_texts.append(t)
        source_counts["fleurs_test_heldout"] += 1
        if len(test_splits["fleurs_bn_test"]) >= max_per_split:
            continue
        aud = row.get("audio")
        b = aud.get("bytes") if isinstance(aud, dict) else None
        if not b:
            continue
        wav, dur = _decode_audio_16k(b)
        if wav is None:
            continue
        mel = _fast_log_mel_16k(wav)
        if len(mel) >= 24:
            test_splits["fleurs_bn_test"].append({"mel": mel, "text": t, "dur": dur})
    del tbl
    pa.default_memory_pool().release_unused()
    gc.collect()

    # 6. [exp_ear_011_v2] aplycaebous/BanglaTLit (MIT, train split only; test/val -> heldout scrub pool)
    if int(banglatlit_cap) > 0:
        assert_registered_source("aplycaebous/BanglaTLit")
        try:
            tlit_dir = Path(
                snapshot_download(
                    "aplycaebous/BanglaTLit",
                    repo_type="dataset",
                    local_dir=str(work_dir / "hf_banglatlit"),
                )
            )
            tr_csv = tlit_dir / "BanglaTLit_train.csv"
            added = 0
            if tr_csv.is_file():
                with tr_csv.open(encoding="utf-8", errors="replace") as fh:
                    for row in csv.DictReader(fh):
                        t = normalize_kn_text(str(row.get("text_bengali") or row.get("bengali") or ""))
                        if 4 <= len(t) <= 240:
                            train_texts.append(t)
                            added += 1
                            if added >= int(banglatlit_cap):
                                break
            source_counts["banglatlit_train"] = added
            for held_name in ("BanglaTLiT_test.csv", "BanglaTLit_test.csv", "BanglaTLit_val.csv", "BanglaTLit_validation.csv"):
                hp = tlit_dir / held_name
                if not hp.is_file():
                    continue
                with hp.open(encoding="utf-8", errors="replace") as fh:
                    for row in csv.DictReader(fh):
                        t = normalize_kn_text(str(row.get("text_bengali") or row.get("bengali") or ""))
                        if len(t) >= 4:
                            heldout_texts.append(t)
                            source_counts["banglatlit_heldout"] += 1
            print(
                f"[kn-lm] Loaded BanglaTLit (MIT): {added:,} train sentences, "
                f"{source_counts['banglatlit_heldout']:,} heldout scrubbed",
                flush=True,
            )
        except Exception as exc:
            print(f"[kn-lm] BanglaTLit warning: {exc}", flush=True)

    # 7. [exp_ear_011_v2] zmsali/bangla-dialect-normalization (Vashantor train standard_bn only)
    if int(vashantor_cap) > 0:
        assert_registered_source("zmsali/bangla-dialect-normalization")
        try:
            vash_dir = Path(
                snapshot_download(
                    "zmsali/bangla-dialect-normalization",
                    repo_type="dataset",
                    local_dir=str(work_dir / "hf_vashantor"),
                )
            )
            tr_jsonl = vash_dir / "train.jsonl"
            added = 0
            if tr_jsonl.is_file():
                for line in tr_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    t = normalize_kn_text(str(row.get("standard_bangla") or row.get("standard_bn") or ""))
                    if 4 <= len(t) <= 240:
                        train_texts.append(t)
                        added += 1
                        if added >= int(vashantor_cap):
                            break
            source_counts["vashantor_train"] = added
            for held_name in ("test.jsonl", "validation.jsonl", "val.jsonl"):
                hp = vash_dir / held_name
                if not hp.is_file():
                    continue
                for line in hp.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    t = normalize_kn_text(str(row.get("standard_bangla") or row.get("standard_bn") or ""))
                    if len(t) >= 4:
                        heldout_texts.append(t)
                        source_counts["vashantor_heldout"] += 1
            print(
                f"[kn-lm] Loaded Vashantor (standard_bn train): {added:,} train sentences, "
                f"{source_counts['vashantor_heldout']:,} heldout scrubbed",
                flush=True,
            )
        except Exception as exc:
            print(f"[kn-lm] Vashantor warning: {exc}", flush=True)

    # 8. [exp_ear_011_v2] Optional ungated ai4bharat/sangraha verified bn streaming sample
    if int(sangraha_cap) > 0:
        sang_texts, sang_status = _load_optional_sangraha_bn_sample(work_dir, cap=int(sangraha_cap))
        train_texts.extend(sang_texts)
        source_counts["sangraha_verified_bn"] = len(sang_texts)
        optional_source_status["ai4bharat/sangraha"] = sang_status
        print(
            f"[kn-lm] Optional ai4bharat/sangraha (CC-BY-4.0): {len(sang_texts):,} sentences "
            f"(status={sang_status['status']})",
            flush=True,
        )

    return {
        "train_texts": train_texts,
        "heldout_texts": heldout_texts,
        "source_counts": source_counts,
        "optional_source_status": optional_source_status,
        "test_splits": test_splits,
    }


def _stream_ear_log_probs(
    models_dir: Path,
    samples: Sequence[Mapping[str, Any]],
) -> tuple[list[list[list[float]]], list[str], float, float]:
    import numpy as np
    import onnxruntime as ort

    meta = json.loads((models_dir / "shobdo-ear-meta.json").read_text(encoding="utf-8"))
    pieces = list(meta["pieces"])
    mean_v = np.asarray(meta["mel_mean"], dtype=np.float32)
    inv_std_v = np.asarray(meta["mel_inv_std"], dtype=np.float32)
    cfg = EarConfig(vocab_size=len(pieces))
    chunk_f = int(meta.get("chunk_mel_frames", cfg.chunk_mel_frames))
    sh = cfg.cache_shapes()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(models_dir / "shobdo-ear-fc22-int8.onnx"), opts, providers=["CPUExecutionProvider"])
    cache_names = [inp.name for inp in sess.get_inputs() if inp.name != "mel"]
    pad_vec = ((math.log(LOG_FLOOR) - mean_v) * inv_std_v).astype(np.float32)

    all_lps: list[list[list[float]]] = []
    total_audio_s = 0.0
    total_wall_s = 0.0
    for item in samples:
        raw_mel = (np.asarray(item["mel"], dtype=np.float32) - mean_v[None, :]) * inv_std_v[None, :]
        pad_rem = (-len(raw_mel)) % chunk_f
        mel = (
            np.concatenate((raw_mel, np.broadcast_to(pad_vec[None, :], (pad_rem, raw_mel.shape[1]))), axis=0)
            if pad_rem
            else raw_mel
        )
        caches = {k: np.zeros(sh[k], dtype=np.float32) for k in cache_names}
        lp_chunks = []
        t0 = time.perf_counter()
        for s in range(0, len(mel), chunk_f):
            feed = {"mel": mel[None, s : s + chunk_f, :].astype(np.float32), **caches}
            outs = sess.run(None, feed)
            lp_chunks.append(outs[0][0])
            for k, v in zip(cache_names, outs[1:]):
                caches[k] = v
        total_wall_s += time.perf_counter() - t0
        total_audio_s += float(item.get("dur", len(raw_mel) * 0.01))
        full_lp = np.concatenate(lp_chunks, axis=0)
        all_lps.append(full_lp.tolist())
    return all_lps, pieces, total_audio_s, total_wall_s


def _probs_to_logp(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[math.log(max(float(p), 1e-9)) for p in row] for row in rows]


def _resolve_dry_run_out_dir(out_dir: Path) -> Path:
    """Create out_dir, falling back cleanly to a temp directory only when default Colab path is unwritable."""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir
    except PermissionError:
        if out_dir == DEFAULT_OUT_DIR:
            fallback = Path(tempfile.gettempdir()) / "shobdo_ear_kn_lm_dry_run"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
        raise


def run_dry_run(
    out_dir: Path,
    *,
    beam_size: int = 8,
    preset: str = DEFAULT_PRESET,
    max_unigrams: int | None = None,
    max_bigrams: int | None = None,
    max_trigrams: int | None = None,
    max_gzip_bytes: int | None = None,
) -> dict[str, Any]:
    """Zero-network / zero-GPU / zero-ORT dry run verifying full KN3+Char4 pipeline end-to-end."""
    t0 = time.perf_counter()
    preset_cfg = get_kn_lm_preset(preset)
    prov = verify_kn_lm_provenance(preset=preset_cfg["preset"])

    eff_max_u = int(preset_cfg["max_unigrams"] if max_unigrams is None else max_unigrams)
    eff_max_b = int(preset_cfg["max_bigrams"] if max_bigrams is None else max_bigrams)
    eff_max_t = int(preset_cfg["max_trigrams"] if max_trigrams is None else max_trigrams)
    eff_max_gz = int(preset_cfg["max_gzip_bytes"] if max_gzip_bytes is None else max_gzip_bytes)

    # Synthetic clean-room Bangla + Banglish corpus (with intentional leaks that MUST be scrubbed!)
    clean_base = [
        "আমি আজ অফিসে যাব এবং নতুন কাজ শুরু করব",
        "বিজ্ঞান ও প্রযুক্তির উন্নতিতে শিক্ষার্থীরা এগিয়ে যাচ্ছে",
        "বাংলা ভাষা আমাদের গর্ব এবং সাংস্কৃতিক ঐতিহ্য",
        "আগামীকাল সকালে ঢাকা শহরে বৃষ্টি হতে পারে",
        "নতুন প্রকল্পের প্রতিবেদন আজ বিকেলে জমা দিতে হবে",
        "কৃষি ও শিল্প খাতে দেশের অর্থনীতি এগিয়ে চলেছে",
        "অনুগ্রহ করে গুরুত্বপূর্ণ তথ্য সঠিকভাবে যাচাই করুন",
        "আন্তর্জাতিক সম্মেলনে গবেষকরা গুরুত্বপূর্ণ মতামত দিয়েছেন",
        "কলকাতা ও ঢাকার সাহিত্যিকরা একসাথে কাজ করছেন",
        "প্রতিদিন সকালে নিয়মিত হাঁটলে শরীর সুস্থ থাকে",
        "ডিজিটাল শিক্ষাব্যবস্থায় গ্রামের শিক্ষার্থীরা উপকৃত হচ্ছে",
        "আজকের বৈঠকে পরিবেশ সংরক্ষণ নিয়ে আলোচনা হয়েছে",
    ] * 8

    if preset_cfg["preset"] == "exp_ear_011_v2":
        clean_base = clean_base + [
            "সিলেট ও চট্টগ্রামের আঞ্চলিক ভাষা আমাদের সাংস্কৃতিক বৈচিত্র্য",
            "মোবাইল অ্যাপে দ্রুত বাংলা টাইপিং এখন অনেক সহজ হয়েছে",
            "রেলওয়ে স্টেশনে সকালের ট্রেন নির্ধারিত সময়ে ছেড়ে গেছে",
            "গবেষণাগারে নতুন মডেল প্রশিক্ষণের ফলাফল বিশ্লেষণ করা হচ্ছে",
            "অনলাইন ক্লাসে শিক্ষকরা শিক্ষার্থীদের প্রশ্নের উত্তর দিচ্ছেন",
            "সন্ধ্যায় নদীর পাড়ে মৃদু বাতাস বইছিল এবং আকাশ পরিষ্কার ছিল",
        ] * 4

    heldout_subak = [
        "বিজ্ঞান ও প্রযুক্তির উন্নতিতে",
        "বাংলা ভাষা আমাদের গর্ব",
        "আমি আজ অফিসে যাব",
    ]
    heldout_indictts = [
        "কলকাতা ও ঢাকার সাহিত্যিকরা",
        "প্রতিদিন সকালে নিয়মিত হাঁটলে",
    ]
    # OOD FLEURS-style utterances containing unseen proper nouns ("জলপাইগুড়ি", "ক্যাঙ্গারুপুর")
    heldout_fleurs = [
        "জলপাইগুড়ি শহরে বৃষ্টি",
        "ক্যাঙ্গারুপুর সম্মেলনে আলোচনা",
    ]
    heldout_near_target = "গোপন মূল্যায়ন বাক্য যা অবশ্যই বাদ যাবে এবং পরীক্ষায় থাকবে"
    # Inject exact + near-duplicate leaks into raw train pool to verify 4-layer anti-leakage scrubbing
    leaked_injections = [
        "গোপন মূল্যায়ন বাক্য যা অবশ্যই বাদ যাবে",
        "জলপাইগুড়ি শহরে বৃষ্টি",
        "গোপন মূল্যায়ন বাক্য যা অবশ্যই বাদ যাবে এবং পরীক্ষায় থাকবে।",
    ]
    raw_train = clean_base + leaked_injections
    all_heldout = (
        heldout_subak
        + heldout_indictts
        + heldout_fleurs
        + ["গোপন মূল্যায়ন বাক্য যা অবশ্যই বাদ যাবে", heldout_near_target]
    )

    lm, lm_summary = scrub_and_fit_kn_lm(
        raw_train,
        all_heldout,
        max_unigrams=eff_max_u,
        max_bigrams=eff_max_b,
        max_trigrams=eff_max_t,
        min_unigram_count=1,
        min_bigram_count=1,
        min_trigram_count=1,
        max_gzip_bytes=eff_max_gz,
    )

    resolved_out_dir = _resolve_dry_run_out_dir(out_dir)
    lm_path = resolved_out_dir / LM_ARTIFACT_NAME
    saved_bytes = lm.save(lm_path)
    reloaded = ModifiedKneserNeyLM.load(lm_path)
    roundtrip_err = abs(
        lm.score("বিজ্ঞান ও প্রযুক্তির উন্নতিতে", char_backoff_weight=0.7)
        - reloaded.score("বিজ্ঞান ও প্রযুক্তির উন্নতিতে", char_backoff_weight=0.7)
    )
    if roundtrip_err > 1e-9:
        raise RuntimeError(f"KN LM round-trip mismatch: {roundtrip_err}")
    if saved_bytes > eff_max_gz:
        raise RuntimeError(f"Saved KN LM gzip ({saved_bytes:,} B) exceeded preset budget ({eff_max_gz:,} B)")

    # Synthetic CTC log-probs across all 3 splits (including ambiguous conjunct & OOD proper noun)
    pieces = [
        "<blank>",
        "\u2581বিজ্ঞান",
        "\u2581বিগ্যান",
        "\u2581ও",
        "\u2581প্রযুক্তির",
        "\u2581বাংলা",
        "\u2581ভাষা",
        "\u2581আমাদের",
        "\u2581গর্ব",
        "\u2581জলপাইগুড়ি",
        "\u2581জ্প্্া",
        "\u2581শহরে",
        "\u2581বৃষ্টি",
    ]
    v_sz = len(pieces)

    def _frame(top_probs: Mapping[int, float]) -> list[float]:
        rem = max(1e-6, 1.0 - sum(top_probs.values()))
        other_n = max(v_sz - len(top_probs), 1)
        row = [rem / other_n] * v_sz
        for idx, p in top_probs.items():
            row[idx] = p
        return row

    # Utterance A: acoustic slightly prefers corrupted "বিগ্যান" (0.50 vs 0.46), KN3 rescues "বিজ্ঞান"
    lp_subak_1 = _probs_to_logp([
        _frame({1: 0.46, 2: 0.50, 0: 0.02}),
        _frame({0: 0.996}),
        _frame({3: 0.94, 0: 0.03}),
        _frame({4: 0.94, 0: 0.03}),
    ])
    lp_subak_2 = _probs_to_logp([
        _frame({5: 0.94, 0: 0.03}),
        _frame({6: 0.94, 0: 0.03}),
        _frame({7: 0.94, 0: 0.03}),
        _frame({8: 0.94, 0: 0.03}),
    ])
    # Utterance B (OOD FLEURS): acoustic slightly prefers CTC gibberish "জ্প্্া" (0.50 vs 0.46),
    # character 4-gram backoff rescues valid Bengali proper noun "জলপাইগুড়ি"
    lp_fleurs_1 = _probs_to_logp([
        _frame({9: 0.46, 10: 0.50, 0: 0.02}),
        _frame({0: 0.996}),
        _frame({11: 0.94, 0: 0.03}),
        _frame({12: 0.94, 0: 0.03}),
    ])

    synth_splits = {
        "subakko_bd_test": ([lp_subak_1, lp_subak_2], [normalize_kn_text("বিজ্ঞান ও প্রযুক্তির"), normalize_kn_text("বাংলা ভাষা আমাদের গর্ব")]),
        "indictts_in_test": ([lp_subak_1, lp_subak_2], [normalize_kn_text("বিজ্ঞান ও প্রযুক্তির"), normalize_kn_text("বাংলা ভাষা আমাদের গর্ব")]),
        "fleurs_bn_test": ([lp_fleurs_1, lp_subak_2], [normalize_kn_text("জলপাইগুড়ি শহরে বৃষ্টি"), normalize_kn_text("বাংলা ভাষা আমাদের গর্ব")]),
    }

    sweeps: dict[str, Any] = {}
    split_reports: dict[str, Any] = {}
    for sp_name, (sp_lps, sp_refs) in synth_splits.items():
        sw = run_24cell_nbest_sweep(
            sp_lps,
            sp_refs,
            pieces,
            reloaded,
            beam_size=min(beam_size, 8),
            n_bootstrap=200,
            seed=20261209,
        )
        sweeps[sp_name] = sw
        confs = [ctc_confidence_metrics(lp)["calibrated_confidence"] for lp in sp_lps]
        split_reports[sp_name] = {
            "n": len(sp_refs),
            "ref_oov_rate_pct": sw["ref_oov_rate_pct"],
            "mean_calibrated_confidence": round(sum(confs) / max(len(confs), 1), 4),
            "greedy": sw["greedy"],
            "beam8": sw["beam8"],
            "grid_count": sw["grid_count"],
            "optimal_cell": sw["optimal_cell"],
            "paired_bootstrap_cer_opt_minus_beam8": sw["paired_bootstrap_cer_opt_minus_beam8"],
            "paired_bootstrap_wer_opt_minus_beam8": sw["paired_bootstrap_wer_opt_minus_beam8"],
            "char_backoff_ablation": sw["char_backoff_ablation"],
            "grid": sw["grid"],
            "examples": [
                {"ref": sp_refs[i], "beam8": sw["beam8_hyps"][i], "kn3_lm": sw["optimal_hyps"][i]}
                for i in range(len(sp_refs))
            ],
        }

    global_opt = select_global_operating_point(sweeps, n_bootstrap=200, seed=20261209)
    payload = {
        "experiment_id": preset_cfg["experiment_id"],
        "preset": preset_cfg["preset"],
        "mode": "dry_run",
        "dry_run": True,
        "schema_version": 1,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "provenance": prov,
        "caps": {
            "max_unigrams": eff_max_u,
            "max_bigrams": eff_max_b,
            "max_trigrams": eff_max_t,
            "max_gzip_bytes": eff_max_gz,
            "banglapr_cap": int(preset_cfg["banglapr_cap"]),
            "banglagec_cap": int(preset_cfg["banglagec_cap"]),
            "subak_train_shards": int(preset_cfg["subak_train_shards"]),
            "banglatlit_cap": int(preset_cfg["banglatlit_cap"]),
            "vashantor_cap": int(preset_cfg["vashantor_cap"]),
            "sangraha_cap": int(preset_cfg["sangraha_cap"]),
        },
        "beam_size": min(beam_size, 8),
        "grid_dimensions": {
            "lm_weights": list(LM_WEIGHTS),
            "word_bonuses": list(WORD_BONUSES),
            "char_backoff_weights": list(CHAR_BACKOFF_WEIGHTS),
            "total_cells": len(LM_WEIGHTS) * len(WORD_BONUSES) * len(CHAR_BACKOFF_WEIGHTS),
        },
        "lm_artifact": {
            "filename": LM_ARTIFACT_NAME,
            "path": str(lm_path),
            "schema_version": int(lm.to_dict().get("schema_version", 2)),
            "gzip_bytes": saved_bytes,
            "gzip_kb": round(saved_bytes / 1024.0, 2),
            "under_1_5mb": bool(saved_bytes <= MAX_GZIP_BUDGET_BYTES),
            "roundtrip_max_abs_err": roundtrip_err,
            **lm_summary,
        },
        "global_operating_point": global_opt,
        "splits": split_reports,
    }
    _write_strict_json(resolved_out_dir / EVAL_REPORT_NAME, payload)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--preset",
        choices=tuple(KN_LM_PRESETS.keys()),
        default=DEFAULT_PRESET,
        help="KN3 LM build preset: exp_ear_009 (default) or exp_ear_011_v2 (scaled clean-room v2, <= 1.45 MB gz)",
    )
    p.add_argument("--dry-run", action="store_true", help="Zero-network / zero-GPU / zero-ORT pipeline verification")
    p.add_argument("--models-dir", type=Path, default=REPO_ROOT / "web" / "models")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--blocklist", type=Path, default=None)
    p.add_argument("--max-per-split", type=int, default=200)
    p.add_argument("--beam-size", type=int, default=8)
    p.add_argument("--max-unigrams", type=int, default=None)
    p.add_argument("--max-bigrams", type=int, default=None)
    p.add_argument("--max-trigrams", type=int, default=None)
    p.add_argument("--min-unigram-count", type=int, default=None)
    p.add_argument("--min-bigram-count", type=int, default=None)
    p.add_argument("--min-trigram-count", type=int, default=None)
    p.add_argument("--max-gzip-bytes", type=int, default=None)
    p.add_argument("--banglapr-cap", type=int, default=None)
    p.add_argument("--banglagec-cap", type=int, default=None)
    p.add_argument("--subak-train-shards", type=int, default=None)
    p.add_argument("--banglatlit-cap", type=int, default=None)
    p.add_argument("--vashantor-cap", type=int, default=None)
    p.add_argument("--sangraha-cap", type=int, default=None)
    p.add_argument("--skip-eval", action="store_true", help="Only build & verify the clean-room KN3+Char4 LM artifact")
    return p


def apply_kn_lm_preset_to_args(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve preset defaults while letting explicit CLI flags override any setting."""
    cfg = get_kn_lm_preset(getattr(args, "preset", DEFAULT_PRESET))
    args.experiment_id = str(cfg["experiment_id"])
    for key in (
        "max_unigrams",
        "max_bigrams",
        "max_trigrams",
        "min_unigram_count",
        "min_bigram_count",
        "min_trigram_count",
        "max_gzip_bytes",
        "banglapr_cap",
        "banglagec_cap",
        "subak_train_shards",
        "banglatlit_cap",
        "vashantor_cap",
        "sangraha_cap",
    ):
        if getattr(args, key, None) is None:
            setattr(args, key, int(cfg[key]))
    return args


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return apply_kn_lm_preset_to_args(build_arg_parser().parse_args(argv))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        res = run_dry_run(
            args.out_dir,
            beam_size=args.beam_size,
            preset=args.preset,
            max_unigrams=args.max_unigrams,
            max_bigrams=args.max_bigrams,
            max_trigrams=args.max_trigrams,
            max_gzip_bytes=args.max_gzip_bytes,
        )
        print(json.dumps(_sanitize_finite(res), ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return 0

    t0 = time.perf_counter()
    _ensure_deps()
    prov = verify_kn_lm_provenance(preset=args.preset)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    loaded = _load_clean_room_corpora_and_test_audio(
        args.work_dir,
        max_per_split=args.max_per_split,
        banglapr_cap=args.banglapr_cap,
        banglagec_cap=args.banglagec_cap,
        subak_train_shards=args.subak_train_shards,
        banglatlit_cap=args.banglatlit_cap,
        vashantor_cap=args.vashantor_cap,
        sangraha_cap=args.sangraha_cap,
        preset=args.preset,
    )
    lm, lm_summary = scrub_and_fit_kn_lm(
        loaded["train_texts"],
        loaded["heldout_texts"],
        blocklist_path=args.blocklist,
        max_unigrams=args.max_unigrams,
        max_bigrams=args.max_bigrams,
        max_trigrams=args.max_trigrams,
        min_unigram_count=args.min_unigram_count,
        min_bigram_count=args.min_bigram_count,
        min_trigram_count=args.min_trigram_count,
        max_gzip_bytes=args.max_gzip_bytes,
    )

    lm_out = args.out_dir / LM_ARTIFACT_NAME
    saved_bytes = lm.save(lm_out)
    print(
        f"[kn-lm] Saved {lm_out.name} (preset={args.preset}): {saved_bytes:,} B ({saved_bytes / 1024.0:.1f} KB) | "
        f"clean={lm_summary['clean_sentences']:,} | U={lm.vocab_size:,} B={lm.bigram_count:,} "
        f"T={lm.trigram_count:,} C={lm.char_ngram_count:,} | leakage={lm_summary['leakage_violations']}",
        flush=True,
    )

    sweeps: dict[str, Any] = {}
    split_reports: dict[str, Any] = {}
    if not args.skip_eval:
        for sp_name, items in loaded["test_splits"].items():
            if not items:
                continue
            print(f"[kn-lm] Streaming EarONNX on {sp_name} (n={len(items)})...", flush=True)
            lps, pieces, audio_s, wall_s = _stream_ear_log_probs(args.models_dir, items)
            refs = [it["text"] for it in items]
            confs = [ctc_confidence_metrics(lp)["calibrated_confidence"] for lp in lps]

            sw = run_24cell_nbest_sweep(
                lps,
                refs,
                pieces,
                lm,
                beam_size=args.beam_size,
                n_bootstrap=1000,
                seed=20261209,
            )
            sweeps[sp_name] = sw
            opt = sw["optimal_cell"]
            b8 = sw["beam8"]
            split_reports[sp_name] = {
                "n": len(items),
                "audio_s": round(audio_s, 1),
                "ear_1t_rtf": round(wall_s / max(audio_s, 1e-6), 4),
                "ref_oov_rate_pct": sw["ref_oov_rate_pct"],
                "mean_calibrated_confidence": round(sum(confs) / max(len(confs), 1), 4),
                "greedy": sw["greedy"],
                "beam8": b8,
                "grid_count": sw["grid_count"],
                "optimal_cell": opt,
                "paired_bootstrap_cer_opt_minus_beam8": sw["paired_bootstrap_cer_opt_minus_beam8"],
                "paired_bootstrap_wer_opt_minus_beam8": sw["paired_bootstrap_wer_opt_minus_beam8"],
                "char_backoff_ablation": sw["char_backoff_ablation"],
                "grid": sw["grid"],
                "examples": [
                    {
                        "ref": refs[i],
                        "beam8": sw["beam8_hyps"][i],
                        "kn3_lm": sw["optimal_hyps"][i],
                        "conf": round(confs[i], 4),
                    }
                    for i in range(min(10, len(items)))
                ],
            }
            print(
                f"[kn-lm] {sp_name} (n={len(items)}): Beam8={b8['cer_pct']}%/{b8['wer_pct']}% | "
                f"KN3+Char4={opt['cer_pct']}%/{opt['wer_pct']}% "
                f"(lw={opt['lm_weight']}, wb={opt['word_bonus']}, cw={opt['char_backoff_weight']}, "
                f"dCER={opt['delta_cer_vs_beam8_pp']:+.2f}pp, dWER={opt['delta_wer_vs_beam8_pp']:+.2f}pp)",
                flush=True,
            )

    global_opt = select_global_operating_point(sweeps, n_bootstrap=1000, seed=20261209) if sweeps else {}
    sub = split_reports.get("subakko_bd_test") or {}
    fl = split_reports.get("fleurs_bn_test") or {}
    sub_imp = bool(sub and float(sub["optimal_cell"]["cer_pct"]) <= float(sub["beam8"]["cer_pct"]))
    fl_nonreg = bool(fl and float(fl["optimal_cell"]["cer_pct"]) <= float(fl["beam8"]["cer_pct"]))
    target_ok = saved_bytes <= int(args.max_gzip_bytes) if int(args.max_gzip_bytes) > 0 else True
    verdict = (
        "KEEP"
        if (saved_bytes <= MAX_GZIP_BUDGET_BYTES and target_ok and int(lm_summary["leakage_violations"]) == 0 and (sub_imp or fl_nonreg))
        else "DISCARD"
    )

    payload = {
        "experiment_id": args.experiment_id,
        "preset": args.preset,
        "mode": "eval",
        "dry_run": False,
        "schema_version": 1,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": prov,
        "caps": {
            "max_unigrams": int(args.max_unigrams),
            "max_bigrams": int(args.max_bigrams),
            "max_trigrams": int(args.max_trigrams),
            "max_gzip_bytes": int(args.max_gzip_bytes),
            "banglapr_cap": int(args.banglapr_cap),
            "banglagec_cap": int(args.banglagec_cap),
            "subak_train_shards": int(args.subak_train_shards),
            "banglatlit_cap": int(args.banglatlit_cap),
            "vashantor_cap": int(args.vashantor_cap),
            "sangraha_cap": int(args.sangraha_cap),
        },
        "source_counts": loaded["source_counts"],
        "optional_source_status": loaded.get("optional_source_status", {}),
        "beam_size": args.beam_size,
        "grid_dimensions": {
            "lm_weights": list(LM_WEIGHTS),
            "word_bonuses": list(WORD_BONUSES),
            "char_backoff_weights": list(CHAR_BACKOFF_WEIGHTS),
            "total_cells": len(LM_WEIGHTS) * len(WORD_BONUSES) * len(CHAR_BACKOFF_WEIGHTS),
        },
        "lm_artifact": {
            "filename": LM_ARTIFACT_NAME,
            "path": str(lm_out),
            "schema_version": int(lm.to_dict().get("schema_version", 2)),
            "gzip_bytes": saved_bytes,
            "gzip_kb": round(saved_bytes / 1024.0, 2),
            "under_1_5mb": bool(saved_bytes <= MAX_GZIP_BUDGET_BYTES),
            **lm_summary,
        },
        "global_operating_point": global_opt,
        "splits": split_reports,
        "karpathy_verdict": verdict,
    }
    _write_strict_json(args.out_dir / EVAL_REPORT_NAME, payload)
    print(f"[kn-lm] DONE preset={args.preset} verdict={verdict} elapsed={payload['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
