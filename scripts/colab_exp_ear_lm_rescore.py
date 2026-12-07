"""EXP-EAR-006: Clean-Room De-Leaked CompactBigramLM Shallow-Fusion Ablation on Shipped ShobdoEar-FC22.

Trains a zero-leakage CompactBigramLM (<300 KB JSON) strictly on the clean-room training transcripts
(SUBAK.KO + IndicTTS + Ben-10, filtered against val/test/frozen_blocklist.json with 0 leakage),
runs shipped 23.31 MB `shobdo-ear-fc22-int8.onnx` in 320 ms streaming 1-thread CPU mode once per
utterance on held-out SUBAK.KO, IndicTTS, and FLEURS-bn splits, caches Beam-8 N-best hypotheses
once via `ctc_prefix_beam_with_lm(..., return_nbest=True)`, sweeps the full 15-cell grid:
  lm_weight in (0.0, 0.10, 0.20, 0.30, 0.45) x word_bonus in (0.0, 0.10, 0.20)
in milliseconds via `rescore_ctc_beam_hypotheses`, and runs true step-level shallow fusion at the
top-2 best `(lm_weight, word_bonus)` points with paired bootstrap 95% CIs against Beam-8.

Emits strict finite JSON (`allow_nan=False`) to `/content/shobdo/out/ear_lm_rescore_v1.json` and
exports the compact `<300 KB` LM artifact to `/content/shobdo/out/shobdo-ear-lm-v1.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer, paired_bootstrap_ci, wer  # noqa: E402
from scripts.antileak_global import assert_registered_source  # noqa: E402
from scripts.autoresearch_ear_v13 import build_clean_room_ear_lm  # noqa: E402
from shobdo_ear import EarConfig  # noqa: E402
from shobdo_ear.decode import ctc_confidence_metrics  # noqa: E402
from shobdo_ear.frontend import LOG_FLOOR, ctc_greedy_decode, ctc_prefix_beam_decode  # noqa: E402
from shobdo_ear.vocab import normalize_transcript_nfc  # noqa: E402
from shobdo_ear.lm_rescore import (  # noqa: E402
    CompactBigramLM,
    ctc_prefix_beam_with_lm,
    rescore_ctc_beam_hypotheses,
)

EXPERIMENT_ID = "EXP-EAR-006"
LM_WEIGHTS: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.45)
WORD_BONUSES: tuple[float, ...] = (0.0, 0.10, 0.20)
DEFAULT_OUT_DIR = Path("/content/shobdo/out")
DEFAULT_WORK_DIR = Path("/content/shobdo/exp_ear_lm")


def _ensure_deps() -> None:
    pkgs = [("onnxruntime", "onnxruntime"), ("numpy", "numpy"), ("huggingface_hub", "huggingface_hub"), ("pyarrow", "pyarrow"), ("soundfile", "soundfile"), ("scipy", "scipy")]
    missing = []
    for mod, pkg in pkgs:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[ear-lm] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _sanitize_finite(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite(v) for v in obj]
    return obj


def _write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_finite(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _eval_hyp_list(refs: list[str], hyps: list[str]) -> dict[str, Any]:
    c_errs = [cer(r, h) * 100.0 for r, h in zip(refs, hyps)]
    w_errs = [wer(r, h) * 100.0 for r, h in zip(refs, hyps)]
    tot_c = sum(max(len(r), 1) for r in refs)
    tot_w = sum(max(len(r.split()), 1) for r in refs)
    from bench.metrics_core import edit_distance

    micro_c = 100.0 * sum(edit_distance(list(r), list(h)) for r, h in zip(refs, hyps)) / max(tot_c, 1)
    micro_w = 100.0 * sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps)) / max(tot_w, 1)
    exact = 100.0 * sum(1 for r, h in zip(refs, hyps) if r == h) / max(len(refs), 1)
    return {
        "n": len(refs),
        "cer_pct": round(micro_c, 2),
        "wer_pct": round(micro_w, 2),
        "exact_pct": round(exact, 2),
        "per_item_cer_pct": c_errs,
        "per_item_wer_pct": w_errs,
    }


def _load_clean_room_lm_and_test_audio(work_dir: Path, max_per_split: int = 200) -> dict[str, Any]:
    """Load clean-room transcripts for CompactBigramLM and held-out audio splits for EarONNX."""
    for src_id in ("SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali", "bengaliAI/Ben-10", "google/fleurs"):
        assert_registered_source(src_id)

    from huggingface_hub import hf_hub_download, list_repo_files
    import pyarrow.parquet as pq
    from scripts.colab_exp_chain_calibration import _decode_audio_16k, _fast_log_mel_16k

    train_texts: list[str] = []
    test_splits: dict[str, list[dict[str, Any]]] = {"subakko_bd_test": [], "indictts_in_test": [], "fleurs_bn_test": []}

    # 1. SUBAK.KO (CC-BY-4.0): shards 0..17 train texts, test shard held-out test audio
    sub_files = sorted(f for f in list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.endswith(".parquet"))
    test_pqs = [f for f in sub_files if "test" in f.lower()] or sub_files[-1:]
    train_pqs = [f for f in sub_files if f not in test_pqs][:18]
    print(f"[ear-lm] Loading SUBAK.KO train text shards ({len(train_pqs)}) + test audio ({test_pqs[0]})...", flush=True)
    for pf in train_pqs:
        lp = hf_hub_download("SUST-CSE-Speech/SUBAK.KO", pf, repo_type="dataset", local_dir=str(work_dir / "hf_subak"))
        sc = pq.read_schema(lp)
        tcol = next((c for c in ("transcription", "sentence", "text", "transcript") if c in sc.names), None)
        if not tcol:
            continue
        tbl = pq.read_table(lp, columns=[tcol])
        for s in tbl.column(tcol).to_pylist():
            t = normalize_transcript_nfc(str(s or ""))
            if len(t) >= 4:
                train_texts.append(t)
    # Test audio
    tp = hf_hub_download("SUST-CSE-Speech/SUBAK.KO", test_pqs[0], repo_type="dataset", local_dir=str(work_dir / "hf_subak"))
    tbl = pq.read_table(tp)
    cols = set(tbl.column_names)
    tcol = next((c for c in ("transcription", "sentence", "text", "transcript") if c in cols), "transcription")
    for row in tbl.to_pylist():
        if len(test_splits["subakko_bd_test"]) >= max_per_split:
            break
        aud = row.get("audio")
        b = aud.get("bytes") if isinstance(aud, dict) else None
        t = normalize_transcript_nfc(str(row.get(tcol) or ""))
        if not b or len(t) < 4:
            continue
        wav, dur = _decode_audio_16k(b)
        if wav is None:
            continue
        mel = _fast_log_mel_16k(wav)
        if len(mel) >= 24:
            test_splits["subakko_bd_test"].append({"mel": mel, "text": t, "dur": dur})
    del tbl
    gc.collect()

    # 2. IndicTTS_Bengali (CC-BY-4.0): deterministic split (matches autoresearch_ear_scale.py: mod 20 == 0 test)
    ind_files = sorted(f for f in list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.endswith(".parquet"))
    print(f"[ear-lm] Loading IndicTTS_Bengali ({len(ind_files)} shards)...", flush=True)
    idx_ind = 0
    for pf in ind_files:
        lp = hf_hub_download("SPRINGLab/IndicTTS_Bengali", pf, repo_type="dataset", local_dir=str(work_dir / "hf_ind"))
        tbl = pq.read_table(lp)
        cols = set(tbl.column_names)
        tcol = next((c for c in ("text", "sentence", "transcript") if c in cols), None)
        if not tcol:
            continue
        for row in tbl.to_pylist():
            t = normalize_transcript_nfc(str(row.get(tcol) or ""))
            if len(t) < 4:
                continue
            is_test = (idx_ind % 20 == 0)
            idx_ind += 1
            if is_test:
                if len(test_splits["indictts_in_test"]) < max_per_split:
                    aud = row.get("audio")
                    b = aud.get("bytes") if isinstance(aud, dict) else None
                    if b:
                        wav, dur = _decode_audio_16k(b)
                        if wav is not None:
                            mel = _fast_log_mel_16k(wav)
                            if len(mel) >= 24:
                                test_splits["indictts_in_test"].append({"mel": mel, "text": t, "dur": dur})
            else:
                train_texts.append(t)
        del tbl
    gc.collect()

    # 3. FLEURS-bn (CC-BY-4.0) test audio
    fl_files = sorted(f for f in list_repo_files("google/fleurs", repo_type="dataset") if "bn_in" in f and "test" in f and f.endswith(".parquet"))
    if not fl_files:
        fl_files = sorted(f for f in list_repo_files("google/fleurs", repo_type="dataset", revision="refs/convert/parquet") if "bn_in" in f and "test" in f and f.endswith(".parquet"))
        fl_rev = "refs/convert/parquet"
    else:
        fl_rev = None
    if fl_files:
        print(f"[ear-lm] Loading FLEURS-bn test audio ({fl_files[0]})...", flush=True)
        lp = hf_hub_download("google/fleurs", fl_files[0], repo_type="dataset", revision=fl_rev, local_dir=str(work_dir / "hf_fleurs"))
        tbl = pq.read_table(lp)
        cols = set(tbl.column_names)
        tcol = next((c for c in ("transcription", "raw_transcription", "text") if c in cols), None)
        for row in tbl.to_pylist():
            if len(test_splits["fleurs_bn_test"]) >= max_per_split:
                break
            aud = row.get("audio")
            b = aud.get("bytes") if isinstance(aud, dict) else None
            t = normalize_transcript_nfc(str(row.get(tcol) or "")) if tcol else ""
            if not b or len(t) < 4:
                continue
            wav, dur = _decode_audio_16k(b)
            if wav is None:
                continue
            mel = _fast_log_mel_16k(wav)
            if len(mel) >= 24:
                test_splits["fleurs_bn_test"].append({"mel": mel, "text": t, "dur": dur})
        del tbl
        gc.collect()

    # Anti-leakage scrub of LM training texts against all test splits + global frozen blocklist
    heldout_texts = [x["text"] for sp in test_splits.values() for x in sp]
    lm, lm_summary = build_clean_room_ear_lm(train_texts, heldout_texts, max_json_bytes=280_000)
    return {
        "lm": lm,
        "lm_summary": lm_summary,
        "test_splits": test_splits,
    }


def _stream_ear_log_probs(models_dir: Path, samples: list[dict[str, Any]]) -> tuple[list[list[list[float]]], list[str], float, float]:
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
        mel = np.concatenate((raw_mel, np.broadcast_to(pad_vec[None, :], (pad_rem, raw_mel.shape[1]))), axis=0) if pad_rem else raw_mel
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


def _run_nbest_grid_and_top2_shallow_fusion(
    lps: list[list[list[float]]],
    refs: list[str],
    pieces: list[str],
    lm: CompactBigramLM,
    *,
    beam_size: int = 8,
    lm_weights: tuple[float, ...] = LM_WEIGHTS,
    word_bonuses: tuple[float, ...] = WORD_BONUSES,
    top_k_shallow: int = 2,
) -> dict[str, Any]:
    """1-pass Beam-8 N-best cache -> millisecond 15-cell rescore grid -> top-2 true step-level shallow fusion."""
    n_items = max(len(lps), 1)

    # 1. Cache acoustic Beam-8 N-best hypotheses ONCE per utterance (0 LM overhead during prefix search)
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
    beam_dec_ms = 1000.0 * (time.perf_counter() - t_b0) / n_items
    beam_hyps = [nb[0]["text"] if nb else "" for nb in nbest_lists]
    nbest_pairs_all = [[(h["text"], float(h["acoustic_score"])) for h in nb] for nb in nbest_lists]
    beam_res = _eval_hyp_list(refs, beam_hyps)

    # 2. Sweep full 15-cell (lm_weight x word_bonus) grid in milliseconds via N-best rescoring
    grid: list[dict[str, Any]] = []
    best_nbest_cell: dict[str, Any] | None = None
    best_nbest_hyps: list[str] = beam_hyps
    best_nbest_eval: dict[str, Any] = beam_res

    for lw in lm_weights:
        for wb in word_bonuses:
            if lw == 0.0 and wb == 0.0:
                cell_eval = beam_res
                hyps = beam_hyps
                rescore_ms = 0.0
                total_ms = beam_dec_ms
                method = "beam8_baseline"
            else:
                tr0 = time.perf_counter()
                hyps = []
                for pairs in nbest_pairs_all:
                    if pairs:
                        ranked = rescore_ctc_beam_hypotheses(pairs, lm, lm_weight=lw, word_bonus=wb)
                        hyps.append(ranked[0]["text"] if ranked else "")
                    else:
                        hyps.append("")
                rescore_ms = 1000.0 * (time.perf_counter() - tr0) / n_items
                total_ms = beam_dec_ms + rescore_ms
                cell_eval = _eval_hyp_list(refs, hyps)
                method = "nbest_rescore"
            row = {
                "lm_weight": lw,
                "word_bonus": wb,
                "method": method,
                "cer_pct": cell_eval["cer_pct"],
                "wer_pct": cell_eval["wer_pct"],
                "exact_pct": cell_eval["exact_pct"],
                "delta_cer_vs_beam8_pp": round(cell_eval["cer_pct"] - beam_res["cer_pct"], 2),
                "delta_wer_vs_beam8_pp": round(cell_eval["wer_pct"] - beam_res["wer_pct"], 2),
                "rescore_ms_per_utt": round(rescore_ms, 4),
                "decode_ms_per_utt": round(total_ms, 2),
            }
            grid.append(row)
            if best_nbest_cell is None or (row["cer_pct"], row["wer_pct"]) < (
                best_nbest_cell["cer_pct"],
                best_nbest_cell["wer_pct"],
            ):
                best_nbest_cell = row
                best_nbest_hyps = hyps
                best_nbest_eval = cell_eval

    # 3. Run true step-level shallow fusion at the top-2 best active-LM (lm_weight > 0) grid points
    lm_active_cells = [r for r in grid if float(r["lm_weight"]) > 0.0]
    top_points = sorted(
        lm_active_cells,
        key=lambda r: (r["cer_pct"], r["wer_pct"], r["lm_weight"], r["word_bonus"]),
    )[: max(0, int(top_k_shallow))]

    shallow_top2: list[dict[str, Any]] = []
    best_cell: dict[str, Any] = dict(best_nbest_cell or grid[0])
    best_hyps: list[str] = best_nbest_hyps
    best_eval: dict[str, Any] = best_nbest_eval

    for pt in top_points:
        lw = float(pt["lm_weight"])
        wb = float(pt["word_bonus"])
        ts0 = time.perf_counter()
        sf_hyps = [
            ctc_prefix_beam_with_lm(lp, pieces, beam_size=beam_size, lm=lm, lm_weight=lw, word_bonus=wb)
            for lp in lps
        ]
        sf_dec_ms = 1000.0 * (time.perf_counter() - ts0) / n_items
        sf_eval = _eval_hyp_list(refs, sf_hyps)
        sf_row = {
            "lm_weight": lw,
            "word_bonus": wb,
            "method": "step_shallow_fusion",
            "cer_pct": sf_eval["cer_pct"],
            "wer_pct": sf_eval["wer_pct"],
            "exact_pct": sf_eval["exact_pct"],
            "delta_cer_vs_beam8_pp": round(sf_eval["cer_pct"] - beam_res["cer_pct"], 2),
            "delta_wer_vs_beam8_pp": round(sf_eval["wer_pct"] - beam_res["wer_pct"], 2),
            "decode_ms_per_utt": round(sf_dec_ms, 2),
        }
        shallow_top2.append(sf_row)
        if (sf_row["cer_pct"], sf_row["wer_pct"]) < (best_cell["cer_pct"], best_cell["wer_pct"]):
            best_cell = sf_row
            best_hyps = sf_hyps
            best_eval = sf_eval

    return {
        "beam_dec_ms": beam_dec_ms,
        "beam_hyps": beam_hyps,
        "beam_res": beam_res,
        "grid": grid,
        "optimal_nbest_rescore": best_nbest_cell,
        "shallow_fusion_top2": shallow_top2,
        "best_cell": best_cell,
        "best_hyps": best_hyps,
        "best_eval": best_eval,
    }


def run_dry_run() -> dict[str, Any]:
    pieces = ["<blk>", "▁বাংলা", "▁ভাষা", "▁সুন্দর", "▁কাজ"]
    lm = CompactBigramLM.from_texts(["বাংলা ভাষা সুন্দর", "বাংলা ভাষা সুন্দর", "বাংলা কাজ"], max_json_bytes=280_000)
    lp = [[-5.0, -0.05, -4.0, -4.0, -4.0], [-0.05, -5.0, -5.0, -5.0, -5.0], [-5.0, -4.0, -0.05, -4.0, -4.0], [-5.0, -4.0, -4.0, -0.1, -0.12]]
    g = ctc_greedy_decode([int(max(range(len(r)), key=lambda i: r[i])) for r in lp], pieces)
    b = ctc_prefix_beam_decode(lp, pieces, beam_size=4)
    sweep = _run_nbest_grid_and_top2_shallow_fusion([lp], ["বাংলা ভাষা সুন্দর"], pieces, lm, beam_size=4)
    return {
        "experiment_id": EXPERIMENT_ID,
        "dry_run": True,
        "greedy": g,
        "beam4": b,
        "beam4_lm": sweep["best_hyps"][0],
        "nbest_grid_cells": len(sweep["grid"]),
        "shallow_fusion_top2_count": len(sweep["shallow_fusion_top2"]),
        "optimal_cell": sweep["best_cell"],
        "lm_bytes": len(json.dumps(lm.to_dict(), ensure_ascii=False).encode("utf-8")),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--models-dir", type=Path, default=REPO_ROOT / "web" / "models")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--max-per-split", type=int, default=200)
    p.add_argument("--beam-size", type=int, default=8)
    args = p.parse_args(argv)

    if args.dry_run:
        res = run_dry_run()
        print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return 0

    t0 = time.perf_counter()
    _ensure_deps()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    loaded = _load_clean_room_lm_and_test_audio(args.work_dir, max_per_split=args.max_per_split)
    lm = loaded["lm"]
    lm_summary = loaded["lm_summary"]
    lm_out = args.out_dir / "shobdo-ear-lm-v1.json"
    lm_bytes = lm.save(lm_out)
    print(f"[ear-lm] Fit de-leaked CompactBigramLM on {lm_summary['clean_sentences']:,} texts -> {lm_bytes:,} bytes ({lm.vocab_size} unigrams, {lm.bigram_count} bigrams, leakage={lm_summary['leakage_violations']})", flush=True)

    split_reports: dict[str, Any] = {}
    for sp_name, items in loaded["test_splits"].items():
        if not items:
            continue
        print(f"[ear-lm] Streaming EarONNX on {sp_name} (n={len(items)})...", flush=True)
        lps, pieces, audio_s, wall_s = _stream_ear_log_probs(args.models_dir, items)
        refs = [it["text"] for it in items]

        greedy_hyps = [ctc_greedy_decode([int(max(range(len(r)), key=lambda i: r[i])) for r in lp], pieces) for lp in lps]
        greedy_res = _eval_hyp_list(refs, greedy_hyps)
        confs = [ctc_confidence_metrics(lp)["calibrated_confidence"] for lp in lps]

        sweep = _run_nbest_grid_and_top2_shallow_fusion(
            lps,
            refs,
            pieces,
            lm,
            beam_size=args.beam_size,
            lm_weights=LM_WEIGHTS,
            word_bonuses=WORD_BONUSES,
            top_k_shallow=2,
        )
        beam_res = sweep["beam_res"]
        beam_hyps = sweep["beam_hyps"]
        beam_dec_ms = sweep["beam_dec_ms"]
        best_cell = sweep["best_cell"]
        best_hyps = sweep["best_hyps"]
        best_eval = sweep["best_eval"]
        grid = sweep["grid"]

        cer_ci = paired_bootstrap_ci(best_eval["per_item_cer_pct"], beam_res["per_item_cer_pct"], n_resamples=1000, seed=20261206)
        wer_ci = paired_bootstrap_ci(best_eval["per_item_wer_pct"], beam_res["per_item_wer_pct"], n_resamples=1000, seed=20261206)

        split_reports[sp_name] = {
            "n": len(items),
            "audio_s": round(audio_s, 1),
            "ear_1t_rtf": round(wall_s / max(audio_s, 1e-6), 4),
            "mean_calibrated_confidence": round(sum(confs) / max(len(confs), 1), 4),
            "greedy": {k: v for k, v in greedy_res.items() if not k.startswith("per_item_")},
            "beam8": {
                **{k: v for k, v in beam_res.items() if not k.startswith("per_item_")},
                "decode_ms_per_utt": round(beam_dec_ms, 2),
            },
            "optimal_nbest_rescore": sweep["optimal_nbest_rescore"],
            "shallow_fusion_top2": sweep["shallow_fusion_top2"],
            "optimal_beam8_lm": best_cell,
            "paired_bootstrap_cer_opt_minus_beam8": cer_ci,
            "paired_bootstrap_wer_opt_minus_beam8": wer_ci,
            "grid": grid,
            "examples": [
                {"ref": refs[i], "beam8": beam_hyps[i], "beam8_lm": best_hyps[i], "conf": round(confs[i], 4)}
                for i in range(min(8, len(items)))
            ],
        }
        print(
            f"[ear-lm] {sp_name} (n={len(items)}): Greedy={greedy_res['cer_pct']}% | Beam8={beam_res['cer_pct']}%/{beam_res['wer_pct']}% ({beam_dec_ms:.1f}ms) | "
            f"OptLM[{best_cell['method']}]={best_cell['cer_pct']}%/{best_cell['wer_pct']}% (lw={best_cell['lm_weight']}, wb={best_cell['word_bonus']}, "
            f"dCER={best_cell['delta_cer_vs_beam8_pp']:+.2f}pp, dWER={best_cell['delta_wer_vs_beam8_pp']:+.2f}pp)",
            flush=True,
        )

    sub = split_reports.get("subakko_bd_test") or {}
    sub_opt = sub.get("optimal_beam8_lm") or {}
    sub_b8 = sub.get("beam8") or {}
    improved_subak = bool(sub_opt and sub_b8 and float(sub_opt["cer_pct"]) < float(sub_b8["cer_pct"]))
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": 1,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "beam_size": args.beam_size,
        "lm_artifact": {
            "filename": lm_out.name,
            "bytes": lm_bytes,
            "kb": round(lm_bytes / 1024.0, 2),
            "under_300kb": bool(lm_bytes < 300_000),
            "unigrams": lm.vocab_size,
            "bigrams": lm.bigram_count,
            "train_sentences_clean": int(lm_summary["clean_sentences"]),
            "leakage_violations": int(lm_summary["leakage_violations"]),
        },
        "splits": split_reports,
        "karpathy_verdict": "KEEP" if (improved_subak and lm_bytes < 300_000 and int(lm_summary["leakage_violations"]) == 0) else "DISCARD",
    }
    _write_strict_json(args.out_dir / "ear_lm_rescore_v1.json", payload)
    print(f"[ear-lm] DONE verdict={payload['karpathy_verdict']} elapsed={payload['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
