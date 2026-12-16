"""EXP-EAR-009 / EXP-EAR-011 / EXP-EAR-013: Clean-Room Modified Kneser-Ney 3-Gram + Char-4Gram Backoff LM Builder & 24-Cell Evaluator."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
import gc
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer, edit_distance, paired_bootstrap_ci, wer  # noqa: E402
from scripts._train_core import (  # noqa: E402
    decode_audio_16k,
    ensure_pkgs,
    fast_log_mel_16k,
    ort_cpu_session,
    sanitize_json_value as _sanitize_finite,
    write_strict_json as _write_strict_json,
)
from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_registered_source, assert_zero_leakage, filter_leaked_train_rows  # noqa: E402
from shobdo_ear import EarConfig  # noqa: E402
from shobdo_ear.decode import ctc_confidence_metrics  # noqa: E402
from shobdo_ear.frontend import LOG_FLOOR, ctc_greedy_decode  # noqa: E402
from shobdo.kn_lm import (  # noqa: E402
    DEFAULT_MAX_BIGRAMS, DEFAULT_MAX_GZIP_BYTES, DEFAULT_MAX_TRIGRAMS, DEFAULT_MAX_UNIGRAMS,
    ModifiedKneserNeyLM, normalize_kn_text, rescore_ctc_nbest_with_kn_lm, tokenize_kn_text,
)
from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm  # noqa: E402

EXPERIMENT_ID, V2_EXPERIMENT_ID, DEFAULT_PRESET = "EXP-EAR-009", "EXP-EAR-011", "exp_ear_009"
LM_ARTIFACT_NAME, EVAL_REPORT_NAME = "shobdo-ear-kn3-lm.json.gz", "ear_kn_lm_eval_v1.json"

CLEAN_ROOM_LM_CORPORA: tuple[str, ...] = ("mehedihasanbijoy/BanglaPRCorpus", "nahid-hub/BanglaGEC", "SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali")
CLEAN_ROOM_LM_CORPORA_V2: tuple[str, ...] = CLEAN_ROOM_LM_CORPORA + ("aplycaebous/BanglaTLit", "zmsali/bangla-dialect-normalization")
OPTIONAL_LM_CORPORA_V2: tuple[str, ...] = ("ai4bharat/sangraha",)
HELD_OUT_EVAL_CORPORA: tuple[str, ...] = ("google/fleurs",)
ALL_REGISTERED_CORPORA: tuple[str, ...] = CLEAN_ROOM_LM_CORPORA + HELD_OUT_EVAL_CORPORA
ALL_REGISTERED_CORPORA_V2: tuple[str, ...] = CLEAN_ROOM_LM_CORPORA_V2 + OPTIONAL_LM_CORPORA_V2 + HELD_OUT_EVAL_CORPORA

LM_WEIGHTS: tuple[float, ...] = (0.10, 0.20, 0.30, 0.45)
WORD_BONUSES: tuple[float, ...] = (0.0, 0.15)
CHAR_BACKOFF_WEIGHTS: tuple[float, ...] = (0.0, 0.50, 1.00)

DEFAULT_OUT_DIR, DEFAULT_WORK_DIR = Path("/content/shobdo/out"), Path("/content/shobdo/exp_ear_kn_lm")
MAX_GZIP_BUDGET_BYTES, V2_MAX_GZIP_BUDGET_BYTES = 1_500_000, 1_450_000
V2_MAX_UNIGRAMS, V2_MAX_BIGRAMS, V2_MAX_TRIGRAMS = 50_000, 80_000, 65_000

KN_LM_PRESETS: dict[str, dict[str, Any]] = {
    "exp_ear_009": {
        "preset": "exp_ear_009", "experiment_id": EXPERIMENT_ID, "train_corpora": CLEAN_ROOM_LM_CORPORA,
        "optional_corpora": (), "eval_corpora": HELD_OUT_EVAL_CORPORA, "max_unigrams": DEFAULT_MAX_UNIGRAMS,
        "max_bigrams": DEFAULT_MAX_BIGRAMS, "max_trigrams": DEFAULT_MAX_TRIGRAMS, "min_unigram_count": 2,
        "min_bigram_count": 2, "min_trigram_count": 2, "max_gzip_bytes": DEFAULT_MAX_GZIP_BYTES,
        "banglapr_cap": 80_000, "banglagec_cap": 80_000, "subak_train_shards": 47, "banglatlit_cap": 0, "vashantor_cap": 0, "sangraha_cap": 0,
        "description": "EXP-EAR-009 baseline KN3+Char4 LM (30k/45k/35k caps, <= 1.48 MB gz) on BanglaPRCorpus + BanglaGEC + SUBAK.KO train + IndicTTS train.",
    },
    "exp_ear_011_v2": {
        "preset": "exp_ear_011_v2", "experiment_id": V2_EXPERIMENT_ID, "train_corpora": CLEAN_ROOM_LM_CORPORA_V2,
        "optional_corpora": OPTIONAL_LM_CORPORA_V2, "eval_corpora": HELD_OUT_EVAL_CORPORA, "max_unigrams": V2_MAX_UNIGRAMS,
        "max_bigrams": V2_MAX_BIGRAMS, "max_trigrams": V2_MAX_TRIGRAMS, "min_unigram_count": 2, "min_bigram_count": 2,
        "min_trigram_count": 2, "max_gzip_bytes": V2_MAX_GZIP_BUDGET_BYTES, "banglapr_cap": 200_000, "banglagec_cap": 200_000,
        "subak_train_shards": 47, "banglatlit_cap": 50_000, "vashantor_cap": 20_000, "sangraha_cap": 60_000,
        "description": "EXP-EAR-011 v2 scaled clean-room KN3+Char4 LM (50k/80k/65k caps, <= 1.45 MB gz, schema_version=2) with BanglaTLit, Vashantor & optional Sangraha.",
    },
    "exp_ear_013_v3": {
        "preset": "exp_ear_013_v3", "experiment_id": "EXP-EAR-013", "train_corpora": CLEAN_ROOM_LM_CORPORA_V2,
        "optional_corpora": OPTIONAL_LM_CORPORA_V2, "eval_corpora": HELD_OUT_EVAL_CORPORA, "max_unigrams": 52_000,
        "max_bigrams": 85_000, "max_trigrams": 70_000, "min_unigram_count": 3, "min_bigram_count": 3,
        "min_trigram_count": 3, "max_gzip_bytes": V2_MAX_GZIP_BUDGET_BYTES, "banglapr_cap": 300_000, "banglagec_cap": 250_000,
        "subak_train_shards": 47, "banglatlit_cap": 100_000, "vashantor_cap": 50_000, "sangraha_cap": 400_000,
        "description": "EXP-EAR-013 v3 1M+ sentence clean-room KN3+Char4 LM (52k/85k/70k top-MI caps, <= 1.45 MB gz, schema_version=2).",
    },
}
_SENT_SPLIT_RE = re.compile(r"[।\n!?]+")
_KN_CAPS = ("max_unigrams", "max_bigrams", "max_trigrams", "min_unigram_count", "min_bigram_count", "min_trigram_count", "max_gzip_bytes", "banglapr_cap", "banglagec_cap", "subak_train_shards", "banglatlit_cap", "vashantor_cap", "sangraha_cap")


def get_kn_lm_preset(preset: str = DEFAULT_PRESET) -> dict[str, Any]:
    key = str(preset or DEFAULT_PRESET).strip()
    if key not in KN_LM_PRESETS:
        raise ValueError(f"Unknown KN LM preset {preset!r}; expected one of {tuple(KN_LM_PRESETS)}")
    return dict(KN_LM_PRESETS[key])


def resolve_blocklist_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    fb = REPO_ROOT / "data" / "frozen_blocklist.json"
    return fb if fb.is_file() else DEFAULT_BLOCKLIST


def verify_kn_lm_provenance(registry_path: Path | None = None, *, preset: str = DEFAULT_PRESET) -> dict[str, Any]:
    """Assert every LM training, optional, and evaluation corpus is registered clean-room with allowed SPDX."""
    cfg = get_kn_lm_preset(preset)
    tr, opt, ev = tuple(cfg["train_corpora"]), tuple(cfg.get("optional_corpora") or ()), tuple(cfg["eval_corpora"])
    kw = {"registry_path": registry_path} if registry_path is not None else {}
    entries = {cid: {"spdx": (e := assert_registered_source(cid, **kw))["spdx"], "kind": e["kind"]} for cid in tr + opt + ev}
    return {"preset": cfg["preset"], "experiment_id": cfg["experiment_id"], "verified_train_corpora": list(tr), "verified_optional_corpora": list(opt), "verified_eval_corpora": list(ev), "entries": entries, "ok": True}


def scrub_and_fit_kn_lm(
    train_texts: Sequence[str], heldout_texts: Sequence[str], *, blocklist_path: Path | None = None,
    max_unigrams: int = DEFAULT_MAX_UNIGRAMS, max_bigrams: int = DEFAULT_MAX_BIGRAMS, max_trigrams: int = DEFAULT_MAX_TRIGRAMS,
    min_unigram_count: int = 1, min_bigram_count: int = 1, min_trigram_count: int = 1, max_gzip_bytes: int = DEFAULT_MAX_GZIP_BYTES,
) -> tuple[ModifiedKneserNeyLM, dict[str, Any]]:
    """Run strict 4-layer anti-leakage scrubbing and train `ModifiedKneserNeyLM` (<= 1.5 MB gz)."""
    bl_path = resolve_blocklist_path(blocklist_path)
    tr_rows = [{"src": n, "tgt": n} for raw in train_texts if (n := normalize_kn_text(raw)) and len(n) >= 2]
    held_rows = [{"src": n, "tgt": n} for raw in heldout_texts if (n := normalize_kn_text(raw)) and len(n) >= 2]
    clean_rows, scrub_stats = filter_leaked_train_rows(tr_rows, held_rows, blocklist_path=bl_path)
    leak_report = assert_zero_leakage(clean_rows, held_rows, blocklist_path=bl_path)
    if int(leak_report["violations"]) != 0:
        raise RuntimeError(f"KN LM anti-leakage check failed: {leak_report}")
    clean_texts = [r["src"] for r in clean_rows]
    lm = ModifiedKneserNeyLM.from_texts(clean_texts, max_unigrams=max_unigrams, max_bigrams=max_bigrams, max_trigrams=max_trigrams, min_unigram_count=min_unigram_count, min_bigram_count=min_bigram_count, min_trigram_count=min_trigram_count, max_gzip_bytes=max_gzip_bytes)
    gz_b = len(lm.to_gzip_bytes())
    if gz_b > MAX_GZIP_BUDGET_BYTES:
        raise ValueError(f"ModifiedKneserNeyLM gzip exceeds 1.5 MB cap: {gz_b:,} bytes")
    if max_gzip_bytes > 0 and gz_b > int(max_gzip_bytes):
        raise ValueError(f"ModifiedKneserNeyLM gzip ({gz_b:,} B) exceeds target budget ({int(max_gzip_bytes):,} B)")
    summary = {
        "input_sentences": len(tr_rows), "heldout_sentences_checked": len(held_rows), "clean_sentences": len(clean_texts),
        "blocklist_path": str(bl_path), "blocklist_hashes": int(leak_report["blocklist_hashes"]),
        "antileak_layers": ["exact_heldout_canonical_match", "frozen_blocklist_salted_sha256", "minhash64_13g_jaccard_0_80", "fail_closed_assert_zero_leakage"],
        "scrub": scrub_stats, "leakage_violations": int(leak_report["violations"]),
        "lm_schema_version": int(lm.meta.get("schema_version", 2)), "vocab_size": lm.vocab_size,
        "bigram_count": lm.bigram_count, "trigram_count": lm.trigram_count, "char_ngram_count": lm.char_ngram_count,
        "discounts2": list(lm.discounts2), "discounts3": list(lm.discounts3),
        "gzip_bytes": gz_b, "gzip_kb": round(gz_b / 1024.0, 2), "gzip_mb": round(gz_b / 1_000_000.0, 4),
        "max_gzip_bytes_target": int(max_gzip_bytes),
        "under_target_budget": bool(gz_b <= int(max_gzip_bytes)) if max_gzip_bytes > 0 else True,
        "under_1_5mb": bool(gz_b <= MAX_GZIP_BUDGET_BYTES),
    }
    return lm, summary


def _eval_hyp_list(refs: Sequence[str], hyps: Sequence[str], lm: ModifiedKneserNeyLM | None = None) -> dict[str, Any]:
    tc = sum(max(len(r.replace(" ", "")), 1) for r in refs)
    tw = sum(max(len(r.split()), 1) for r in refs)
    mc = 100.0 * sum(edit_distance(list(r.replace(" ", "")), list(h.replace(" ", ""))) for r, h in zip(refs, hyps)) / max(tc, 1)
    mw = 100.0 * sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps)) / max(tw, 1)
    oov_t = tot_t = 0
    if lm is not None:
        for h in hyps:
            toks = tokenize_kn_text(h); tot_t += len(toks); oov_t += lm.count_oov_words(toks)
    return {
        "n": len(refs), "cer_pct": round(mc, 2), "wer_pct": round(mw, 2),
        "exact_pct": round(100.0 * sum(r == h for r, h in zip(refs, hyps)) / max(len(refs), 1), 2),
        "hyp_oov_rate_pct": round(100.0 * oov_t / max(tot_t, 1), 2),
        "per_item_cer_pct": [cer(r, h) * 100.0 for r, h in zip(refs, hyps)],
        "per_item_wer_pct": [wer(r, h) * 100.0 for r, h in zip(refs, hyps)],
    }


def run_24cell_nbest_sweep(
    lps: Sequence[Sequence[Sequence[float]]], refs: Sequence[str], pieces: Sequence[str], lm: ModifiedKneserNeyLM, *,
    beam_size: int = 8, lm_weights: Sequence[float] = LM_WEIGHTS, word_bonuses: Sequence[float] = WORD_BONUSES,
    char_backoff_weights: Sequence[float] = CHAR_BACKOFF_WEIGHTS, n_bootstrap: int = 1000, seed: int = 20261209,
) -> dict[str, Any]:
    """Cache acoustic Beam-K N-best hypotheses once and sweep all 24 `(lw, wb, cw)` cells."""
    n_items = max(len(lps), 1)
    greedy_hyps = [ctc_greedy_decode([int(max(range(len(r)), key=lambda i: r[i])) for r in lp], pieces) for lp in lps]
    greedy_res = _eval_hyp_list(refs, greedy_hyps, lm=lm)

    tb0 = time.perf_counter()
    nbest_lists = [ctc_prefix_beam_with_lm(lp, pieces, beam_size=beam_size, lm=None, lm_weight=0.0, word_bonus=0.0, return_nbest=True) for lp in lps]
    beam_dec_ms = 1000.0 * (time.perf_counter() - tb0) / float(n_items)
    beam_hyps = [nb[0]["text"] if nb else "" for nb in nbest_lists]
    beam_res = _eval_hyp_list(refs, beam_hyps, lm=lm)
    nbest_pairs = [[(h["text"], float(h["acoustic_score"])) for h in nb] for nb in nbest_lists]
    ref_toks = [t for r in refs for t in tokenize_kn_text(r)]
    ref_oov_pct = round(100.0 * lm.count_oov_words(ref_toks) / max(len(ref_toks), 1), 2)

    grid, cell_map, best_c, best_no, best_wi = [], {}, None, None, None
    best_hyps, best_eval = beam_hyps, beam_res
    for lw in lm_weights:
        for wb in word_bonuses:
            for cw in char_backoff_weights:
                tr0 = time.perf_counter()
                hyps = [(rescore_ctc_nbest_with_kn_lm(p, lm, lm_weight=float(lw), word_bonus=float(wb), char_backoff_weight=float(cw))[0]["text"] if p else "") for p in nbest_pairs]
                rms = 1000.0 * (time.perf_counter() - tr0) / float(n_items)
                ev = _eval_hyp_list(refs, hyps, lm=lm)
                row = {"lm_weight": float(lw), "word_bonus": float(wb), "char_backoff_weight": float(cw), "cer_pct": ev["cer_pct"], "wer_pct": ev["wer_pct"], "exact_pct": ev["exact_pct"], "hyp_oov_rate_pct": ev["hyp_oov_rate_pct"], "delta_cer_vs_beam8_pp": round(ev["cer_pct"] - beam_res["cer_pct"], 2), "delta_wer_vs_beam8_pp": round(ev["wer_pct"] - beam_res["wer_pct"], 2), "rescore_ms_per_utt": round(rms, 4), "decode_ms_per_utt": round(beam_dec_ms + rms, 2)}
                key = (float(lw), float(wb), float(cw))
                grid.append(row); cell_map[key] = ev
                rk = (row["cer_pct"], row["wer_pct"], -row["exact_pct"], *key)
                if best_c is None or rk < (best_c["cer_pct"], best_c["wer_pct"], -best_c["exact_pct"], best_c["lm_weight"], best_c["word_bonus"], best_c["char_backoff_weight"]):
                    best_c, best_hyps, best_eval = row, hyps, ev
                if float(cw) == 0.0:
                    if best_no is None or (row["cer_pct"], row["wer_pct"]) < (best_no["cer_pct"], best_no["wer_pct"]):
                        best_no = row
                elif best_wi is None or (row["cer_pct"], row["wer_pct"]) < (best_wi["cer_pct"], best_wi["wer_pct"]):
                    best_wi = row

    char_abl: dict[str, Any] = {}
    if best_no is not None and best_wi is not None:
        k_no = (best_no["lm_weight"], best_no["word_bonus"], best_no["char_backoff_weight"])
        k_wi = (best_wi["lm_weight"], best_wi["word_bonus"], best_wi["char_backoff_weight"])
        char_abl = {
            "best_without_char_backoff": best_no, "best_with_char_backoff": best_wi,
            "delta_cer_char_minus_nochar_pp": round(best_wi["cer_pct"] - best_no["cer_pct"], 2),
            "delta_wer_char_minus_nochar_pp": round(best_wi["wer_pct"] - best_no["wer_pct"], 2),
            "paired_bootstrap_cer_char_minus_nochar": paired_bootstrap_ci(cell_map[k_wi]["per_item_cer_pct"], cell_map[k_no]["per_item_cer_pct"], n_resamples=n_bootstrap, seed=seed + 1),
            "paired_bootstrap_wer_char_minus_nochar": paired_bootstrap_ci(cell_map[k_wi]["per_item_wer_pct"], cell_map[k_no]["per_item_wer_pct"], n_resamples=n_bootstrap, seed=seed + 1),
        }
    return {
        "ref_oov_rate_pct": ref_oov_pct, "greedy": {k: v for k, v in greedy_res.items() if not k.startswith("per_item_")},
        "beam8": {**{k: v for k, v in beam_res.items() if not k.startswith("per_item_")}, "decode_ms_per_utt": round(beam_dec_ms, 2)},
        "beam8_res": beam_res, "beam8_hyps": beam_hyps, "grid_count": len(grid), "grid": grid, "optimal_cell": best_c,
        "optimal_hyps": best_hyps, "optimal_eval": best_eval,
        "paired_bootstrap_cer_opt_minus_beam8": paired_bootstrap_ci(best_eval["per_item_cer_pct"], beam_res["per_item_cer_pct"], n_resamples=n_bootstrap, seed=seed),
        "paired_bootstrap_wer_opt_minus_beam8": paired_bootstrap_ci(best_eval["per_item_wer_pct"], beam_res["per_item_wer_pct"], n_resamples=n_bootstrap, seed=seed),
        "char_backoff_ablation": char_abl, "cell_eval_map": cell_map,
    }


def select_global_operating_point(split_sweeps: Mapping[str, Mapping[str, Any]], *, n_bootstrap: int = 1000, seed: int = 20261209) -> dict[str, Any]:
    """Select one shared `(lm_weight, word_bonus, char_backoff_weight)` across all splits."""
    names = [k for k, v in split_sweeps.items() if v.get("grid")]
    if not names:
        return {}
    by_key: dict[tuple[float, float, float], list[dict[str, Any]]] = {}
    for sp in names:
        for row in split_sweeps[sp]["grid"]:
            by_key.setdefault((row["lm_weight"], row["word_bonus"], row["char_backoff_weight"]), []).append(row)
    cands = sorted(
        ({"lm_weight": k[0], "word_bonus": k[1], "char_backoff_weight": k[2],
          "mean_delta_cer_pp": round(sum(r["delta_cer_vs_beam8_pp"] for r in rows) / float(len(rows)), 3),
          "mean_delta_wer_pp": round(sum(r["delta_wer_vs_beam8_pp"] for r in rows) / float(len(rows)), 3),
          "worst_split_delta_cer_pp": round(max(r["delta_cer_vs_beam8_pp"] for r in rows), 2)}
         for k, rows in by_key.items() if len(rows) == len(names)),
        key=lambda c: (c["mean_delta_cer_pp"], c["mean_delta_wer_pp"], c["worst_split_delta_cer_pp"]),
    )
    best = cands[0]
    bk = (best["lm_weight"], best["word_bonus"], best["char_backoff_weight"])
    per_split = {
        sp: {
            "cer_pct": (ev := split_sweeps[sp]["cell_eval_map"][bk])["cer_pct"], "wer_pct": ev["wer_pct"],
            "delta_cer_vs_beam8_pp": round(ev["cer_pct"] - (b8 := split_sweeps[sp]["beam8_res"])["cer_pct"], 2),
            "delta_wer_vs_beam8_pp": round(ev["wer_pct"] - b8["wer_pct"], 2),
            "paired_bootstrap_cer_vs_beam8": paired_bootstrap_ci(ev["per_item_cer_pct"], b8["per_item_cer_pct"], n_resamples=n_bootstrap, seed=seed),
            "paired_bootstrap_wer_vs_beam8": paired_bootstrap_ci(ev["per_item_wer_pct"], b8["per_item_wer_pct"], n_resamples=n_bootstrap, seed=seed),
        } for sp in names
    }
    return {**best, "per_split": per_split}


def _split_clean_bn_sentences(raw_doc: str, *, min_len: int = 6, max_len: int = 240) -> list[str]:
    return [t for part in _SENT_SPLIT_RE.split(str(raw_doc or "")) if min_len <= len(t := normalize_kn_text(part)) <= max_len]


def _load_optional_sangraha_bn_sample(work_dir: Path, *, cap: int) -> tuple[list[str], dict[str, Any]]:
    if int(cap) <= 0:
        return [], {"status": "disabled", "sentences": 0}
    assert_registered_source("ai4bharat/sangraha")
    texts: list[str] = []
    try:
        from datasets import load_dataset
        for row in load_dataset("ai4bharat/sangraha", data_dir="verified/ben", split="train", streaming=True):
            for sent in _split_clean_bn_sentences(str(row.get("doc") or row.get("text") or "")):
                texts.append(sent)
                if len(texts) >= int(cap):
                    return texts, {"status": "ok_streaming", "sentences": len(texts)}
        return texts, {"status": "ok_streaming", "sentences": len(texts)}
    except Exception as stream_exc:
        stream_err = str(stream_exc)
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
        import pyarrow as pa, pyarrow.parquet as pq
        rfiles = sorted(f for f in list_repo_files("ai4bharat/sangraha", repo_type="dataset") if "verified/ben" in f and f.endswith(".parquet"))
        for rel in rfiles[: max(2, int(cap) // 80_000 + 2)]:
            if len(texts) >= int(cap):
                break
            lp = Path(hf_hub_download("ai4bharat/sangraha", rel, repo_type="dataset", local_dir=str(work_dir / "hf_sangraha")))
            sc = pq.read_schema(lp)
            tc = next((c for c in ("doc", "text") if c in sc.names), sc.names[0])
            tbl = pq.read_table(lp, columns=[tc])
            for raw_doc in tbl.column(tc).to_pylist():
                for sent in _split_clean_bn_sentences(str(raw_doc or "")):
                    texts.append(sent)
                    if len(texts) >= int(cap):
                        break
                if len(texts) >= int(cap):
                    break
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()
        return (texts, {"status": "ok_parquet", "sentences": len(texts)}) if texts else ([], {"status": "fallback_unavailable", "sentences": 0, "reason": f"no verified/ben shards ({stream_err})"})
    except Exception as pq_exc:
        print(f"[kn-lm] Optional ai4bharat/sangraha unavailable (graceful fallback): {pq_exc}", flush=True)
        return [], {"status": "fallback_unavailable", "sentences": 0, "reason": f"streaming={stream_err}; parquet={pq_exc}"}


def _load_clean_room_corpora_and_test_audio(
    work_dir: Path, *, max_per_split: int = 200, banglapr_cap: int = 80_000, banglagec_cap: int = 80_000,
    subak_train_shards: int = 47, banglatlit_cap: int = 0, vashantor_cap: int = 0, sangraha_cap: int = 0, preset: str = DEFAULT_PRESET,
) -> dict[str, Any]:
    """Fetch registered clean-room Bangla corpora + held-out audio splits for Ear v1.4 eval."""
    verify_kn_lm_provenance(preset=preset)
    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
    import pyarrow as pa, pyarrow.parquet as pq
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.text import normalize_bangla

    train_texts, heldout_texts, opt_status = [], [], {}
    counts = {k: 0 for k in ("banglapr_train", "banglagec_train", "subakko_train", "indictts_train", "banglatlit_train", "vashantor_train", "sangraha_verified_bn", "subakko_val_test_heldout", "indictts_val_test_heldout", "fleurs_test_heldout", "banglatlit_heldout", "vashantor_heldout")}
    splits: dict[str, list[dict[str, Any]]] = {"subakko_bd_test": [], "indictts_in_test": [], "fleurs_bn_test": []}

    def _add_aud(dst: str, aud: Any, txt: str) -> None:
        if len(splits[dst]) >= max_per_split or not (isinstance(aud, dict) and aud.get("bytes")):
            return
        if (wav := decode_audio_16k(aud)) is not None and len(mel := fast_log_mel_16k(wav)) >= 24:
            splits[dst].append({"mel": mel, "text": txt, "dur": len(wav) / 16000.0})

    def _load_pq(cid: str, sub: str, col_cands: tuple[str, ...], cap: int, ckey: str) -> None:
        assert_registered_source(cid)
        try:
            try:
                shards = sorted(f for f in list_repo_files(cid, repo_type="dataset", revision="refs/convert/parquet") if f.startswith("default/train/") and f.endswith(".parquet")) or ["default/train/0000.parquet"]
            except Exception:
                shards = ["default/train/0000.parquet"]
            added = 0
            for rel in shards:
                if added >= int(cap):
                    break
                lp = Path(hf_hub_download(cid, rel, repo_type="dataset", revision="refs/convert/parquet", local_dir=str(work_dir / sub)))
                sc = pq.read_schema(lp)
                tc = next((c for c in col_cands if c in sc.names), sc.names[-1])
                tbl = pq.read_table(lp, columns=[tc])
                for raw in tbl.column(tc).to_pylist():
                    if 6 <= len(t := normalize_kn_text(str(raw or ""))) <= 240:
                        train_texts.append(t); added += 1
                        if added >= int(cap):
                            break
                del tbl; pa.default_memory_pool().release_unused(); gc.collect()
            counts[ckey] = added
        except Exception as exc:
            print(f"[kn-lm] {cid} warning: {exc}", flush=True)

    _load_pq("mehedihasanbijoy/BanglaPRCorpus", "hf_banglapr", ("target", "source"), banglapr_cap, "banglapr_train")
    _load_pq("nahid-hub/BanglaGEC", "hf_banglagec", ("Correct", "correct"), banglagec_cap, "banglagec_train")

    assert_registered_source("SUST-CSE-Speech/SUBAK.KO")
    sf_all = sorted(f for f in list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.endswith(".parquet"))
    for sk, pfs in (("tr", [f for f in sf_all if "/train-" in f or "train" in f.lower()][: max(1, int(subak_train_shards))]), ("va", [f for f in sf_all if "/validation-" in f or "validation" in f.lower()]), ("te", [f for f in sf_all if "/test-" in f or "test" in f.lower()] or sf_all[-1:])):
        for pf in pfs:
            lp = hf_hub_download("SUST-CSE-Speech/SUBAK.KO", pf, repo_type="dataset", local_dir=str(work_dir / "hf_subak"))
            if sk == "te":
                tbl = pq.read_table(lp)
                tc = next((c for c in ("transcription", "sentence", "text", "transcript") if c in set(tbl.column_names)), "transcription")
                for ir, row in enumerate(tbl.to_pylist()):
                    if len(t := normalize_kn_text(str(row.get(tc) or ""))) < 4:
                        continue
                    heldout_texts.append(t); counts["subakko_val_test_heldout"] += 1
                    if not row.get("file_path") or is_allowed_subak_row({"path": str(row.get("file_path")), "id": str(ir)}):
                        _add_aud("subakko_bd_test", row.get("audio"), t)
            else:
                sc = pq.read_schema(lp)
                if not (tc := next((c for c in ("transcription", "sentence", "text", "transcript") if c in sc.names), None)):
                    continue
                cols = [tc] + (["file_path"] if (sk == "tr" and "file_path" in sc.names) else [])
                tbl = pq.read_table(lp, columns=cols)
                fps = tbl.column("file_path").to_pylist() if "file_path" in cols else [""] * len(tbl)
                for ir, (rs, fp_s) in enumerate(zip(tbl.column(tc).to_pylist(), fps)):
                    if sk == "tr" and fp_s and not is_allowed_subak_row({"path": str(fp_s), "id": str(ir)}):
                        continue
                    if len(t := normalize_kn_text(str(rs or ""))) >= 4:
                        (train_texts if sk == "tr" else heldout_texts).append(t)
                        counts["subakko_train" if sk == "tr" else "subakko_val_test_heldout"] += 1
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()

    assert_registered_source("SPRINGLab/IndicTTS_Bengali")
    for pf in sorted(f for f in list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.endswith(".parquet")):
        tbl = pq.read_table(hf_hub_download("SPRINGLab/IndicTTS_Bengali", pf, repo_type="dataset", local_dir=str(work_dir / "hf_ind")))
        if tc := next((c for c in ("text", "sentence", "transcript") if c in set(tbl.column_names)), None):
            for row in tbl.to_pylist():
                if len(t := normalize_kn_text(str(row.get(tc) or ""))) < 4:
                    continue
                if (sp := split_of(normalize_bangla(t), 40, 40)) == "train":
                    train_texts.append(t); counts["indictts_train"] += 1
                else:
                    heldout_texts.append(t); counts["indictts_val_test_heldout"] += 1
                    if sp == "test":
                        _add_aud("indictts_in_test", row.get("audio"), t)
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()

    assert_registered_source("google/fleurs")
    try:
        fl_pq = Path(hf_hub_download("google/fleurs", "bn_in/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet", local_dir=str(work_dir / "hf_fleurs")))
    except Exception:
        fl_pq = Path(hf_hub_download("google/fleurs", "parquet-data/bn_in/test-00000-of-00001.parquet", repo_type="dataset", local_dir=str(work_dir / "hf_fleurs")))
    tbl = pq.read_table(fl_pq)
    tc = next((c for c in ("transcription", "raw_transcription", "text") if c in set(tbl.column_names)), None)
    for row in tbl.to_pylist():
        t = normalize_kn_text(str(row.get(tc) or "")) if tc else ""
        if len(t) >= 4:
            heldout_texts.append(t); counts["fleurs_test_heldout"] += 1; _add_aud("fleurs_bn_test", row.get("audio"), t)
    del tbl; pa.default_memory_pool().release_unused(); gc.collect()

    if int(banglatlit_cap) > 0:
        assert_registered_source("aplycaebous/BanglaTLit")
        try:
            td = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "hf_banglatlit")))
            added = 0
            if (tr_csv := td / "BanglaTLit_train.csv").is_file():
                with tr_csv.open(encoding="utf-8", errors="replace") as fh:
                    for row in csv.DictReader(fh):
                        if 4 <= len(t := normalize_kn_text(str(row.get("text_bengali") or row.get("bengali") or ""))) <= 240:
                            train_texts.append(t); added += 1
                            if added >= int(banglatlit_cap):
                                break
            counts["banglatlit_train"] = added
            for hn in ("BanglaTLiT_test.csv", "BanglaTLit_test.csv", "BanglaTLit_val.csv", "BanglaTLit_validation.csv"):
                if (hp := td / hn).is_file():
                    with hp.open(encoding="utf-8", errors="replace") as fh:
                        for row in csv.DictReader(fh):
                            if len(t := normalize_kn_text(str(row.get("text_bengali") or row.get("bengali") or ""))) >= 4:
                                heldout_texts.append(t); counts["banglatlit_heldout"] += 1
        except Exception as exc:
            print(f"[kn-lm] BanglaTLit warning: {exc}", flush=True)

    if int(vashantor_cap) > 0:
        assert_registered_source("zmsali/bangla-dialect-normalization")
        try:
            vd = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "hf_vashantor")))
            added = 0
            if (tr_j := vd / "train.jsonl").is_file():
                for line in tr_j.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.strip() and 4 <= len(t := normalize_kn_text(str((r := json.loads(line)).get("standard_bangla") or r.get("standard_bn") or ""))) <= 240:
                        train_texts.append(t); added += 1
                        if added >= int(vashantor_cap):
                            break
            counts["vashantor_train"] = added
            for hn in ("test.jsonl", "validation.jsonl", "val.jsonl"):
                if (hp := vd / hn).is_file():
                    for line in hp.read_text(encoding="utf-8", errors="replace").splitlines():
                        if line.strip() and len(t := normalize_kn_text(str((r := json.loads(line)).get("standard_bangla") or r.get("standard_bn") or ""))) >= 4:
                            heldout_texts.append(t); counts["vashantor_heldout"] += 1
        except Exception as exc:
            print(f"[kn-lm] Vashantor warning: {exc}", flush=True)

    if int(sangraha_cap) > 0:
        sang_t, sang_st = _load_optional_sangraha_bn_sample(work_dir, cap=int(sangraha_cap))
        train_texts.extend(sang_t); counts["sangraha_verified_bn"] = len(sang_t); opt_status["ai4bharat/sangraha"] = sang_st

    return {"train_texts": train_texts, "heldout_texts": heldout_texts, "source_counts": counts, "optional_source_status": opt_status, "test_splits": splits}


def _stream_ear_log_probs(models_dir: Path, samples: Sequence[Mapping[str, Any]]) -> tuple[list[list[list[float]]], list[str], float, float]:
    import numpy as np
    meta = json.loads((models_dir / "shobdo-ear-meta.json").read_text(encoding="utf-8"))
    pieces, mv, iv = list(meta["pieces"]), np.asarray(meta["mel_mean"], dtype=np.float32), np.asarray(meta["mel_inv_std"], dtype=np.float32)
    cfg = EarConfig(vocab_size=len(pieces))
    cf, sh = int(meta.get("chunk_mel_frames", cfg.chunk_mel_frames)), cfg.cache_shapes()
    sess = ort_cpu_session(models_dir / "shobdo-ear-fc22-int8.onnx", num_threads=1)
    cnames, pad_v = [inp.name for inp in sess.get_inputs() if inp.name != "mel"], ((math.log(LOG_FLOOR) - mv) * iv).astype(np.float32)
    all_lps, tot_a, tot_w = [], 0.0, 0.0
    for item in samples:
        rmel = (np.asarray(item["mel"], dtype=np.float32) - mv[None, :]) * iv[None, :]
        prem = (-len(rmel)) % cf
        mel = np.concatenate((rmel, np.broadcast_to(pad_v[None, :], (prem, rmel.shape[1]))), axis=0) if prem else rmel
        caches, chunks = {k: np.zeros(sh[k], dtype=np.float32) for k in cnames}, []
        t0 = time.perf_counter()
        for s in range(0, len(mel), cf):
            outs = sess.run(None, {"mel": mel[None, s : s + cf, :].astype(np.float32), **caches})
            chunks.append(outs[0][0])
            for k, v in zip(cnames, outs[1:]):
                caches[k] = v
        tot_w += time.perf_counter() - t0; tot_a += float(item.get("dur", len(rmel) * 0.01))
        all_lps.append(np.concatenate(chunks, axis=0).tolist())
    return all_lps, pieces, tot_a, tot_w


def _probs_to_logp(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[math.log(max(float(p), 1e-9)) for p in row] for row in rows]


def _resolve_dry_run_out_dir(out_dir: Path) -> Path:
    try:
        out_dir.mkdir(parents=True, exist_ok=True); return out_dir
    except PermissionError:
        if out_dir == DEFAULT_OUT_DIR:
            fb = Path(tempfile.gettempdir()) / "shobdo_ear_kn_lm_dry_run"
            fb.mkdir(parents=True, exist_ok=True); return fb
        raise


def run_dry_run(out_dir: Path, *, beam_size: int = 8, preset: str = DEFAULT_PRESET, max_unigrams: int | None = None, max_bigrams: int | None = None, max_trigrams: int | None = None, max_gzip_bytes: int | None = None) -> dict[str, Any]:
    """Zero-network / zero-GPU / zero-ORT dry run verifying full KN3+Char4 pipeline end-to-end."""
    t0, pcfg = time.perf_counter(), get_kn_lm_preset(preset)
    prov = verify_kn_lm_provenance(preset=pcfg["preset"])
    eu, eb, et, egz = (int(pcfg[k] if v is None else v) for k, v in (("max_unigrams", max_unigrams), ("max_bigrams", max_bigrams), ("max_trigrams", max_trigrams), ("max_gzip_bytes", max_gzip_bytes)))
    clean_base = [
        "আমি আজ অফিসে যাব এবং নতুন কাজ শুরু করব", "বিজ্ঞান ও প্রযুক্তির উন্নতিতে শিক্ষার্থীরা এগিয়ে যাচ্ছে",
        "বাংলা ভাষা আমাদের গর্ব এবং সাংস্কৃতিক ঐতিহ্য", "আগামীকাল সকালে ঢাকা শহরে বৃষ্টি হতে পারে",
        "নতুন প্রকল্পের প্রতিবেদন আজ বিকেলে জমা দিতে হবে", "কৃষি ও শিল্প খাতে দেশের অর্থনীতি এগিয়ে চলেছে",
        "অনুগ্রহ করে গুরুত্বপূর্ণ তথ্য সঠিকভাবে যাচাই করুন", "আন্তর্জাতিক সম্মেলনে গবেষকরা গুরুত্বপূর্ণ মতামত দিয়েছেন",
        "কলকাতা ও ঢাকার সাহিত্যিকরা একসাথে কাজ করছেন", "প্রতিদিন সকালে নিয়মিত হাঁটলে শরীর সুস্থ থাকে",
        "ডিজিটাল শিক্ষাব্যবস্থায় গ্রামের শিক্ষার্থীরা উপকৃত হচ্ছে", "আজকের বৈঠকে পরিবেশ সংরক্ষণ নিয়ে আলোচনা হয়েছে",
    ] * 8 + ([
        "সিলেট ও চট্টগ্রামের আঞ্চলিক ভাষা আমাদের সাংস্কৃতিক বৈচিত্র্য", "মোবাইল অ্যাপে দ্রুত বাংলা টাইপিং এখন অনেক সহজ হয়েছে",
        "রেলওয়ে স্টেশনে সকালের ট্রেন নির্ধারিত সময়ে ছেড়ে গেছে", "গবেষণাগারে নতুন মডেল প্রশিক্ষণের ফলাফল বিশ্লেষণ করা হচ্ছে",
        "অনলাইন ক্লাসে শিক্ষকরা শিক্ষার্থীদের প্রশ্নের উত্তর দিচ্ছেন", "সন্ধ্যায় নদীর পাড়ে মৃদু বাতাস বইছিল এবং আকাশ পরিষ্কার ছিল",
    ] * 4 if pcfg["preset"] == "exp_ear_011_v2" else [])
    heldout = ["বিজ্ঞান ও প্রযুক্তির উন্নতিতে", "বাংলা ভাষা আমাদের গর্ব", "আমি আজ অফিসে যাব", "কলকাতা ও ঢাকার সাহিত্যিকরা", "প্রতিদিন সকালে নিয়মিত হাঁটলে", "জলপাইগুড়ি শহরে বৃষ্টি", "ক্যাঙ্গারুপুর সম্মেলনে আলোচনা", "গোপন মূল্যায়ন বাক্য যা অবশ্যই বাদ যাবে", "গোপন মূল্যায়ন বাক্য যা অবশ্যই বাদ যাবে এবং পরীক্ষায় থাকবে"]
    leaked = ["গোপন মূল্যায়ন বাক্য যা অবশ্যই বাদ যাবে", "জলপাইগুড়ি শহরে বৃষ্টি", "গোপন মূল্যায়ন বাক্য যা অবশ্যই বাদ যাবে এবং পরীক্ষায় থাকবে।"]

    lm, lm_sum = scrub_and_fit_kn_lm(clean_base + leaked, heldout, max_unigrams=eu, max_bigrams=eb, max_trigrams=et, min_unigram_count=1, min_bigram_count=1, min_trigram_count=1, max_gzip_bytes=egz)
    rod = _resolve_dry_run_out_dir(out_dir)
    lmp = rod / LM_ARTIFACT_NAME
    sb, reloaded = lm.save(lmp), ModifiedKneserNeyLM.load(lmp)
    rt_err = abs(lm.score("বিজ্ঞান ও প্রযুক্তির উন্নতিতে", char_backoff_weight=0.7) - reloaded.score("বিজ্ঞান ও প্রযুক্তির উন্নতিতে", char_backoff_weight=0.7))
    if rt_err > 1e-9 or sb > egz:
        raise RuntimeError(f"KN LM dry-run check failed (roundtrip={rt_err}, saved={sb}, budget={egz})")

    pieces = ["<blank>", "\u2581বিজ্ঞান", "\u2581বিগ্যান", "\u2581ও", "\u2581প্রযুক্তির", "\u2581বাংলা", "\u2581ভাষা", "\u2581আমাদের", "\u2581গর্ব", "\u2581জলপাইগুড়ি", "\u2581জ্প্্া", "\u2581শহরে", "\u2581বৃষ্টি"]
    def _frame(top: Mapping[int, float]) -> list[float]:
        row = [max(1e-6, 1.0 - sum(top.values())) / max(len(pieces) - len(top), 1)] * len(pieces)
        for i, p in top.items():
            row[i] = p
        return row
    lp1, lp2, lp3 = _probs_to_logp([_frame({1: 0.46, 2: 0.50, 0: 0.02}), _frame({0: 0.996}), _frame({3: 0.94, 0: 0.03}), _frame({4: 0.94, 0: 0.03})]), _probs_to_logp([_frame({i: 0.94, 0: 0.03}) for i in (5, 6, 7, 8)]), _probs_to_logp([_frame({9: 0.46, 10: 0.50, 0: 0.02}), _frame({0: 0.996}), _frame({11: 0.94, 0: 0.03}), _frame({12: 0.94, 0: 0.03})])
    b_t1, b_t2, b_t3 = normalize_kn_text("বিজ্ঞান ও প্রযুক্তির"), normalize_kn_text("বাংলা ভাষা আমাদের গর্ব"), normalize_kn_text("জলপাইগুড়ি শহরে বৃষ্টি")
    sweeps, sp_reps = {}, {}
    for spn, (lps, refs) in {"subakko_bd_test": ([lp1, lp2], [b_t1, b_t2]), "indictts_in_test": ([lp1, lp2], [b_t1, b_t2]), "fleurs_bn_test": ([lp3, lp2], [b_t3, b_t2])}.items():
        sw = run_24cell_nbest_sweep(lps, refs, pieces, reloaded, beam_size=min(beam_size, 8), n_bootstrap=200, seed=20261209)
        sweeps[spn] = sw
        confs = [ctc_confidence_metrics(lp)["calibrated_confidence"] for lp in lps]
        sp_reps[spn] = {"n": len(refs), "ref_oov_rate_pct": sw["ref_oov_rate_pct"], "mean_calibrated_confidence": round(sum(confs) / max(len(confs), 1), 4), "greedy": sw["greedy"], "beam8": sw["beam8"], "grid_count": sw["grid_count"], "optimal_cell": sw["optimal_cell"], "paired_bootstrap_cer_opt_minus_beam8": sw["paired_bootstrap_cer_opt_minus_beam8"], "paired_bootstrap_wer_opt_minus_beam8": sw["paired_bootstrap_wer_opt_minus_beam8"], "char_backoff_ablation": sw["char_backoff_ablation"], "grid": sw["grid"], "examples": [{"ref": refs[i], "beam8": sw["beam8_hyps"][i], "kn3_lm": sw["optimal_hyps"][i]} for i in range(len(refs))]}
    payload = {
        "experiment_id": pcfg["experiment_id"], "preset": pcfg["preset"], "mode": "dry_run", "dry_run": True, "schema_version": 1,
        "elapsed_s": round(time.perf_counter() - t0, 3), "provenance": prov,
        "caps": {"max_unigrams": eu, "max_bigrams": eb, "max_trigrams": et, "max_gzip_bytes": egz, **{c: int(pcfg[c]) for c in ("banglapr_cap", "banglagec_cap", "subak_train_shards", "banglatlit_cap", "vashantor_cap", "sangraha_cap")}},
        "beam_size": min(beam_size, 8),
        "grid_dimensions": {"lm_weights": list(LM_WEIGHTS), "word_bonuses": list(WORD_BONUSES), "char_backoff_weights": list(CHAR_BACKOFF_WEIGHTS), "total_cells": len(LM_WEIGHTS) * len(WORD_BONUSES) * len(CHAR_BACKOFF_WEIGHTS)},
        "lm_artifact": {"filename": LM_ARTIFACT_NAME, "path": str(lmp), "schema_version": int(lm.to_dict().get("schema_version", 2)), "gzip_bytes": sb, "gzip_kb": round(sb / 1024.0, 2), "under_1_5mb": bool(sb <= MAX_GZIP_BUDGET_BYTES), "roundtrip_max_abs_err": rt_err, **lm_sum},
        "global_operating_point": select_global_operating_point(sweeps, n_bootstrap=200, seed=20261209), "splits": sp_reps,
    }
    _write_strict_json(rod / EVAL_REPORT_NAME, payload)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=tuple(KN_LM_PRESETS), default=DEFAULT_PRESET)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--models-dir", type=Path, default=REPO_ROOT / "web" / "models")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--blocklist", type=Path, default=None)
    p.add_argument("--max-per-split", type=int, default=200)
    p.add_argument("--beam-size", type=int, default=8)
    for k in _KN_CAPS:
        p.add_argument("--" + k.replace("_", "-"), type=int, default=None)
    p.add_argument("--skip-eval", action="store_true")
    return p


def apply_kn_lm_preset_to_args(args: argparse.Namespace) -> argparse.Namespace:
    cfg = get_kn_lm_preset(getattr(args, "preset", DEFAULT_PRESET))
    args.experiment_id = str(cfg["experiment_id"])
    for key in _KN_CAPS:
        if getattr(args, key, None) is None:
            setattr(args, key, int(cfg[key]))
    return args


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return apply_kn_lm_preset_to_args(build_arg_parser().parse_args(argv))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        res = run_dry_run(args.out_dir, beam_size=args.beam_size, preset=args.preset, max_unigrams=args.max_unigrams, max_bigrams=args.max_bigrams, max_trigrams=args.max_trigrams, max_gzip_bytes=args.max_gzip_bytes)
        print(json.dumps(_sanitize_finite(res), ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return 0
    t0 = time.perf_counter()
    ensure_pkgs(("onnxruntime", "numpy", "huggingface_hub", "pyarrow", "soundfile", "scipy"), tag="kn-lm")
    prov = verify_kn_lm_provenance(preset=args.preset)
    args.work_dir.mkdir(parents=True, exist_ok=True); args.out_dir.mkdir(parents=True, exist_ok=True)
    loaded = _load_clean_room_corpora_and_test_audio(args.work_dir, max_per_split=args.max_per_split, banglapr_cap=args.banglapr_cap, banglagec_cap=args.banglagec_cap, subak_train_shards=args.subak_train_shards, banglatlit_cap=args.banglatlit_cap, vashantor_cap=args.vashantor_cap, sangraha_cap=args.sangraha_cap, preset=args.preset)
    lm, lm_sum = scrub_and_fit_kn_lm(loaded["train_texts"], loaded["heldout_texts"], blocklist_path=args.blocklist, max_unigrams=args.max_unigrams, max_bigrams=args.max_bigrams, max_trigrams=args.max_trigrams, min_unigram_count=args.min_unigram_count, min_bigram_count=args.min_bigram_count, min_trigram_count=args.min_trigram_count, max_gzip_bytes=args.max_gzip_bytes)
    lm_out = args.out_dir / LM_ARTIFACT_NAME
    sb = lm.save(lm_out)
    sweeps, sp_reps = {}, {}
    if not args.skip_eval:
        for spn, items in loaded["test_splits"].items():
            if not items:
                continue
            lps, pieces, audio_s, wall_s = _stream_ear_log_probs(args.models_dir, items)
            refs, confs = [it["text"] for it in items], [ctc_confidence_metrics(lp)["calibrated_confidence"] for lp in lps]
            sw = run_24cell_nbest_sweep(lps, refs, pieces, lm, beam_size=args.beam_size, n_bootstrap=1000, seed=20261209)
            sweeps[spn], opt, b8 = sw, sw["optimal_cell"], sw["beam8"]
            sp_reps[spn] = {"n": len(items), "audio_s": round(audio_s, 1), "ear_1t_rtf": round(wall_s / max(audio_s, 1e-6), 4), "ref_oov_rate_pct": sw["ref_oov_rate_pct"], "mean_calibrated_confidence": round(sum(confs) / max(len(confs), 1), 4), "greedy": sw["greedy"], "beam8": b8, "grid_count": sw["grid_count"], "optimal_cell": opt, "paired_bootstrap_cer_opt_minus_beam8": sw["paired_bootstrap_cer_opt_minus_beam8"], "paired_bootstrap_wer_opt_minus_beam8": sw["paired_bootstrap_wer_opt_minus_beam8"], "char_backoff_ablation": sw["char_backoff_ablation"], "grid": sw["grid"], "examples": [{"ref": refs[i], "beam8": sw["beam8_hyps"][i], "kn3_lm": sw["optimal_hyps"][i], "conf": round(confs[i], 4)} for i in range(min(10, len(items)))]}
            print(f"[kn-lm] {spn} (n={len(items)}): Beam8={b8['cer_pct']}%/{b8['wer_pct']}% | KN3+Char4={opt['cer_pct']}%/{opt['wer_pct']}% (lw={opt['lm_weight']}, wb={opt['word_bonus']}, cw={opt['char_backoff_weight']}, dCER={opt['delta_cer_vs_beam8_pp']:+.2f}pp)", flush=True)

    sub, fl = sp_reps.get("subakko_bd_test") or {}, sp_reps.get("fleurs_bn_test") or {}
    budget_ok = sb <= int(args.max_gzip_bytes) if int(args.max_gzip_bytes) > 0 else True
    verdict = "KEEP" if (sb <= MAX_GZIP_BUDGET_BYTES and budget_ok and int(lm_sum["leakage_violations"]) == 0 and (bool(sub and float(sub["optimal_cell"]["cer_pct"]) <= float(sub["beam8"]["cer_pct"])) or bool(fl and float(fl["optimal_cell"]["cer_pct"]) <= float(fl["beam8"]["cer_pct"])))) else "DISCARD"
    payload = {
        "experiment_id": args.experiment_id, "preset": args.preset, "mode": "eval", "dry_run": False, "schema_version": 1,
        "elapsed_s": round(time.perf_counter() - t0, 2), "provenance": prov,
        "caps": {c: int(getattr(args, c)) for c in ("max_unigrams", "max_bigrams", "max_trigrams", "max_gzip_bytes", "banglapr_cap", "banglagec_cap", "subak_train_shards", "banglatlit_cap", "vashantor_cap", "sangraha_cap")},
        "source_counts": loaded["source_counts"], "optional_source_status": loaded.get("optional_source_status", {}), "beam_size": args.beam_size,
        "grid_dimensions": {"lm_weights": list(LM_WEIGHTS), "word_bonuses": list(WORD_BONUSES), "char_backoff_weights": list(CHAR_BACKOFF_WEIGHTS), "total_cells": len(LM_WEIGHTS) * len(WORD_BONUSES) * len(CHAR_BACKOFF_WEIGHTS)},
        "lm_artifact": {"filename": LM_ARTIFACT_NAME, "path": str(lm_out), "schema_version": int(lm.to_dict().get("schema_version", 2)), "gzip_bytes": sb, "gzip_kb": round(sb / 1024.0, 2), "under_1_5mb": bool(sb <= MAX_GZIP_BUDGET_BYTES), **lm_sum},
        "global_operating_point": select_global_operating_point(sweeps, n_bootstrap=1000, seed=20261209) if sweeps else {}, "splits": sp_reps, "karpathy_verdict": verdict,
    }
    _write_strict_json(args.out_dir / EVAL_REPORT_NAME, payload)
    print(f"[kn-lm] DONE preset={args.preset} verdict={verdict} elapsed={payload['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
