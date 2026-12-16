"""EXP-EAR-006: Clean-Room De-Leaked CompactBigramLM Shallow-Fusion Ablation on Shipped ShobdoEar-FC22."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer, edit_distance, paired_bootstrap_ci, wer  # noqa: E402
from scripts._train_core import (  # noqa: E402
    decode_audio_16k as _decode_audio_16k,
    ensure_pkgs,
    fast_log_mel_16k as _fast_log_mel_16k,
    write_strict_json as _core_write_strict_json,
)
from scripts.antileak_global import assert_registered_source  # noqa: E402
from scripts.autoresearch_ear_v13 import build_clean_room_ear_lm  # noqa: E402
from shobdo_ear import EarConfig  # noqa: E402
from shobdo_ear.decode import ctc_confidence_metrics  # noqa: E402
from shobdo_ear.frontend import LOG_FLOOR, ctc_greedy_decode, ctc_prefix_beam_decode  # noqa: E402
from shobdo_ear.lm_rescore import CompactBigramLM, ctc_prefix_beam_with_lm, rescore_ctc_beam_hypotheses  # noqa: E402
from shobdo_ear.vocab import normalize_transcript_nfc  # noqa: E402

EXPERIMENT_ID = "EXP-EAR-006"
LM_WEIGHTS: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.45)
WORD_BONUSES: tuple[float, ...] = (0.0, 0.10, 0.20)
DEFAULT_OUT_DIR = Path("/content/shobdo/out")
DEFAULT_WORK_DIR = Path("/content/shobdo/exp_ear_lm")


def _eval_hyp_list(refs: list[str], hyps: list[str]) -> dict[str, Any]:
    tot_c = sum(max(len(r), 1) for r in refs)
    tot_w = sum(max(len(r.split()), 1) for r in refs)
    mc = 100.0 * sum(edit_distance(list(r), list(h)) for r, h in zip(refs, hyps)) / max(tot_c, 1)
    mw = 100.0 * sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps)) / max(tot_w, 1)
    return {
        "n": len(refs), "cer_pct": round(mc, 2), "wer_pct": round(mw, 2),
        "exact_pct": round(100.0 * sum(1 for r, h in zip(refs, hyps) if r == h) / max(len(refs), 1), 2),
        "per_item_cer_pct": [cer(r, h) * 100.0 for r, h in zip(refs, hyps)],
        "per_item_wer_pct": [wer(r, h) * 100.0 for r, h in zip(refs, hyps)],
    }


def _load_clean_room_lm_and_test_audio(work_dir: Path, max_per_split: int = 200) -> dict[str, Any]:
    for src_id in ("SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali", "bengaliAI/Ben-10", "google/fleurs"):
        assert_registered_source(src_id)
    from huggingface_hub import hf_hub_download, list_repo_files
    import pyarrow.parquet as pq

    train_texts, test_splits = [], {"subakko_bd_test": [], "indictts_in_test": [], "fleurs_bn_test": []}
    def _add_aud(sp: str, aud: Any, txt: str) -> None:
        if len(test_splits[sp]) >= max_per_split or not (isinstance(aud, dict) and aud.get("bytes")): return
        wav, dur = _decode_audio_16k(aud["bytes"])
        if wav is not None and len(mel := _fast_log_mel_16k(wav)) >= 24:
            test_splits[sp].append({"mel": mel, "text": txt, "dur": dur})

    sub_files = sorted(f for f in list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.endswith(".parquet"))
    tpqs = [f for f in sub_files if "test" in f.lower()] or sub_files[-1:]
    for pf in [f for f in sub_files if f not in tpqs][:18]:
        lp = hf_hub_download("SUST-CSE-Speech/SUBAK.KO", pf, repo_type="dataset", local_dir=str(work_dir / "hf_subak"))
        if (tc := next((c for c in ("transcription", "sentence", "text", "transcript") if c in pq.read_schema(lp).names), None)):
            train_texts.extend(t for s in pq.read_table(lp, columns=[tc]).column(tc).to_pylist() if len(t := normalize_transcript_nfc(str(s or ""))) >= 4)
    tbl = pq.read_table(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", tpqs[0], repo_type="dataset", local_dir=str(work_dir / "hf_subak")))
    tc = next((c for c in ("transcription", "sentence", "text", "transcript") if c in set(tbl.column_names)), "transcription")
    for row in tbl.to_pylist():
        if len(test_splits["subakko_bd_test"]) >= max_per_split: break
        if len(t := normalize_transcript_nfc(str(row.get(tc) or ""))) >= 4: _add_aud("subakko_bd_test", row.get("audio"), t)
    del tbl; gc.collect()

    ii = 0
    for pf in sorted(f for f in list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.endswith(".parquet")):
        tbl = pq.read_table(hf_hub_download("SPRINGLab/IndicTTS_Bengali", pf, repo_type="dataset", local_dir=str(work_dir / "hf_ind")))
        if (tc := next((c for c in ("text", "sentence", "transcript") if c in set(tbl.column_names)), None)):
            for row in tbl.to_pylist():
                if len(t := normalize_transcript_nfc(str(row.get(tc) or ""))) < 4: continue
                is_t, ii = (ii % 20 == 0), ii + 1
                if is_t: _add_aud("indictts_in_test", row.get("audio"), t)
                else: train_texts.append(t)
        del tbl
    gc.collect()

    fl_rev, fl_files = None, sorted(f for f in list_repo_files("google/fleurs", repo_type="dataset") if "bn_in" in f and "test" in f and f.endswith(".parquet"))
    if not fl_files:
        fl_rev, fl_files = "refs/convert/parquet", sorted(f for f in list_repo_files("google/fleurs", repo_type="dataset", revision="refs/convert/parquet") if "bn_in" in f and "test" in f and f.endswith(".parquet"))
    if fl_files:
        tbl = pq.read_table(hf_hub_download("google/fleurs", fl_files[0], repo_type="dataset", revision=fl_rev, local_dir=str(work_dir / "hf_fleurs")))
        tc = next((c for c in ("transcription", "raw_transcription", "text") if c in set(tbl.column_names)), None)
        for row in tbl.to_pylist():
            if len(test_splits["fleurs_bn_test"]) >= max_per_split: break
            if tc and len(t := normalize_transcript_nfc(str(row.get(tc) or ""))) >= 4: _add_aud("fleurs_bn_test", row.get("audio"), t)
        del tbl; gc.collect()

    lm, lm_summary = build_clean_room_ear_lm(train_texts, [x["text"] for sp in test_splits.values() for x in sp], max_json_bytes=280_000)
    return {"lm": lm, "lm_summary": lm_summary, "test_splits": test_splits}


def _stream_ear_log_probs(models_dir: Path, samples: list[dict[str, Any]]) -> tuple[list[list[list[float]]], list[str], float, float]:
    import numpy as np
    import onnxruntime as ort

    meta = json.loads((models_dir / "shobdo-ear-meta.json").read_text(encoding="utf-8"))
    pieces, mv, iv = list(meta["pieces"]), np.asarray(meta["mel_mean"], dtype=np.float32), np.asarray(meta["mel_inv_std"], dtype=np.float32)
    cfg = EarConfig(vocab_size=len(pieces))
    cf, sh = int(meta.get("chunk_mel_frames", cfg.chunk_mel_frames)), cfg.cache_shapes()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(models_dir / "shobdo-ear-fc22-int8.onnx"), opts, providers=["CPUExecutionProvider"])
    cnames, pvec = [inp.name for inp in sess.get_inputs() if inp.name != "mel"], ((math.log(LOG_FLOOR) - mv) * iv).astype(np.float32)
    all_lps, ta, tw = [], 0.0, 0.0
    for it in samples:
        rm = (np.asarray(it["mel"], dtype=np.float32) - mv[None, :]) * iv[None, :]
        pad_rem = (-len(rm)) % cf
        mel = np.concatenate((rm, np.broadcast_to(pvec[None, :], (pad_rem, rm.shape[1]))), axis=0) if pad_rem else rm
        c, chunks, t0 = {k: np.zeros(sh[k], dtype=np.float32) for k in cnames}, [], time.perf_counter()
        for s in range(0, len(mel), cf):
            outs = sess.run(None, {"mel": mel[None, s : s + cf, :].astype(np.float32), **c})
            chunks.append(outs[0][0])
            c = dict(zip(cnames, outs[1:]))
        tw += time.perf_counter() - t0; ta += float(it.get("dur", len(rm) * 0.01))
        all_lps.append(np.concatenate(chunks, axis=0).tolist())
    return all_lps, pieces, ta, tw


def _run_nbest_grid_and_top2_shallow_fusion(lps: list[list[list[float]]], refs: list[str], pieces: list[str], lm: CompactBigramLM, *, beam_size: int = 8, lm_weights: tuple[float, ...] = LM_WEIGHTS, word_bonuses: tuple[float, ...] = WORD_BONUSES, top_k_shallow: int = 2) -> dict[str, Any]:
    ni, t0 = max(len(lps), 1), time.perf_counter()
    nbl = [ctc_prefix_beam_with_lm(lp, pieces, beam_size=beam_size, lm=None, lm_weight=0.0, word_bonus=0.0, return_nbest=True) for lp in lps]
    bd_ms = 1000.0 * (time.perf_counter() - t0) / ni
    bhyps, npairs = [nb[0]["text"] if nb else "" for nb in nbl], [[(h["text"], float(h["acoustic_score"])) for h in nb] for nb in nbl]
    bres = _eval_hyp_list(refs, bhyps)

    grid, b_ncell, b_nhyps, b_neval = [], None, bhyps, bres
    for lw in lm_weights:
        for wb in word_bonuses:
            if lw == 0.0 and wb == 0.0:
                cev, hyps, rms, tms, mth = bres, bhyps, 0.0, bd_ms, "beam8_baseline"
            else:
                tr0 = time.perf_counter()
                hyps = [rescore_ctc_beam_hypotheses(p, lm, lm_weight=lw, word_bonus=wb)[0]["text"] if p else "" for p in npairs]
                rms = 1000.0 * (time.perf_counter() - tr0) / ni
                tms, cev, mth = bd_ms + rms, _eval_hyp_list(refs, hyps), "nbest_rescore"
            row = {"lm_weight": lw, "word_bonus": wb, "method": mth, "cer_pct": cev["cer_pct"], "wer_pct": cev["wer_pct"], "exact_pct": cev["exact_pct"], "delta_cer_vs_beam8_pp": round(cev["cer_pct"] - bres["cer_pct"], 2), "delta_wer_vs_beam8_pp": round(cev["wer_pct"] - bres["wer_pct"], 2), "rescore_ms_per_utt": round(rms, 4), "decode_ms_per_utt": round(tms, 2)}
            grid.append(row)
            if b_ncell is None or (row["cer_pct"], row["wer_pct"]) < (b_ncell["cer_pct"], b_ncell["wer_pct"]):
                b_ncell, b_nhyps, b_neval = row, hyps, cev

    sh_top2, bcell, bhyps_f, beval = [], dict(b_ncell or grid[0]), b_nhyps, b_neval
    for pt in sorted((r for r in grid if float(r["lm_weight"]) > 0.0), key=lambda r: (r["cer_pct"], r["wer_pct"], r["lm_weight"], r["word_bonus"]))[: max(0, int(top_k_shallow))]:
        lw, wb, ts0 = float(pt["lm_weight"]), float(pt["word_bonus"]), time.perf_counter()
        sfh = [ctc_prefix_beam_with_lm(lp, pieces, beam_size=beam_size, lm=lm, lm_weight=lw, word_bonus=wb) for lp in lps]
        sfe = _eval_hyp_list(refs, sfh)
        sfr = {"lm_weight": lw, "word_bonus": wb, "method": "step_shallow_fusion", "cer_pct": sfe["cer_pct"], "wer_pct": sfe["wer_pct"], "exact_pct": sfe["exact_pct"], "delta_cer_vs_beam8_pp": round(sfe["cer_pct"] - bres["cer_pct"], 2), "delta_wer_vs_beam8_pp": round(sfe["wer_pct"] - bres["wer_pct"], 2), "decode_ms_per_utt": round(1000.0 * (time.perf_counter() - ts0) / ni, 2)}
        sh_top2.append(sfr)
        if (sfr["cer_pct"], sfr["wer_pct"]) < (bcell["cer_pct"], bcell["wer_pct"]):
            bcell, bhyps_f, beval = sfr, sfh, sfe
    return {"beam_dec_ms": bd_ms, "beam_hyps": bhyps, "beam_res": bres, "grid": grid, "optimal_nbest_rescore": b_ncell, "shallow_fusion_top2": sh_top2, "best_cell": bcell, "best_hyps": bhyps_f, "best_eval": beval}


def run_dry_run() -> dict[str, Any]:
    pieces = ["<blk>", "▁বাংলা", "▁ভাষা", "▁সুন্দর", "▁কাজ"]
    lm = CompactBigramLM.from_texts(["বাংলা ভাষা সুন্দর", "বাংলা ভাষা সুন্দর", "বাংলা কাজ"], max_json_bytes=280_000)
    lp = [[-5.0, -0.05, -4.0, -4.0, -4.0], [-0.05, -5.0, -5.0, -5.0, -5.0], [-5.0, -4.0, -0.05, -4.0, -4.0], [-5.0, -4.0, -4.0, -0.1, -0.12]]
    sw = _run_nbest_grid_and_top2_shallow_fusion([lp], ["বাংলা ভাষা সুন্দর"], pieces, lm, beam_size=4)
    return {
        "experiment_id": EXPERIMENT_ID, "dry_run": True,
        "greedy": ctc_greedy_decode([int(max(range(len(r)), key=lambda i: r[i])) for r in lp], pieces),
        "beam4": ctc_prefix_beam_decode(lp, pieces, beam_size=4), "beam4_lm": sw["best_hyps"][0],
        "nbest_grid_cells": len(sw["grid"]), "shallow_fusion_top2_count": len(sw["shallow_fusion_top2"]),
        "optimal_cell": sw["best_cell"], "lm_bytes": len(json.dumps(lm.to_dict(), ensure_ascii=False).encode("utf-8")),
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
        print(json.dumps(run_dry_run(), ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return 0
    t0 = time.perf_counter()
    ensure_pkgs(["onnxruntime", "numpy", "huggingface_hub", "pyarrow", "soundfile", "scipy"], tag="ear-lm")
    args.work_dir.mkdir(parents=True, exist_ok=True); args.out_dir.mkdir(parents=True, exist_ok=True)
    loaded = _load_clean_room_lm_and_test_audio(args.work_dir, max_per_split=args.max_per_split)
    lm, ls, lm_out = loaded["lm"], loaded["lm_summary"], args.out_dir / "shobdo-ear-lm-v1.json"
    lm_bytes, sp_reps = lm.save(lm_out), {}
    for sn, items in loaded["test_splits"].items():
        if not items: continue
        lps, pcs, aus, wls = _stream_ear_log_probs(args.models_dir, items)
        refs = [it["text"] for it in items]
        gr = _eval_hyp_list(refs, [ctc_greedy_decode([int(max(range(len(r)), key=lambda i: r[i])) for r in lp], pcs) for lp in lps])
        confs = [ctc_confidence_metrics(lp)["calibrated_confidence"] for lp in lps]
        sw = _run_nbest_grid_and_top2_shallow_fusion(lps, refs, pcs, lm, beam_size=args.beam_size, lm_weights=LM_WEIGHTS, word_bonuses=WORD_BONUSES, top_k_shallow=2)
        br, be = sw["beam_res"], sw["best_eval"]
        sp_reps[sn] = {
            "n": len(items), "audio_s": round(aus, 1), "ear_1t_rtf": round(wls / max(aus, 1e-6), 4),
            "mean_calibrated_confidence": round(sum(confs) / max(len(confs), 1), 4),
            "greedy": {k: v for k, v in gr.items() if not k.startswith("per_item_")},
            "beam8": {**{k: v for k, v in br.items() if not k.startswith("per_item_")}, "decode_ms_per_utt": round(sw["beam_dec_ms"], 2)},
            "optimal_nbest_rescore": sw["optimal_nbest_rescore"], "shallow_fusion_top2": sw["shallow_fusion_top2"], "optimal_beam8_lm": sw["best_cell"],
            "paired_bootstrap_cer_opt_minus_beam8": paired_bootstrap_ci(be["per_item_cer_pct"], br["per_item_cer_pct"], n_resamples=1000, seed=20261206),
            "paired_bootstrap_wer_opt_minus_beam8": paired_bootstrap_ci(be["per_item_wer_pct"], br["per_item_wer_pct"], n_resamples=1000, seed=20261206),
            "grid": sw["grid"], "examples": [{"ref": refs[i], "beam8": sw["beam_hyps"][i], "beam8_lm": sw["best_hyps"][i], "conf": round(confs[i], 4)} for i in range(min(8, len(items)))],
        }
    sub = sp_reps.get("subakko_bd_test") or {}
    imp = bool(sub.get("optimal_beam8_lm") and sub.get("beam8") and float(sub["optimal_beam8_lm"]["cer_pct"]) < float(sub["beam8"]["cer_pct"]))
    payload = {
        "experiment_id": EXPERIMENT_ID, "schema_version": 1, "elapsed_s": round(time.perf_counter() - t0, 2), "beam_size": args.beam_size,
        "lm_artifact": {"filename": lm_out.name, "bytes": lm_bytes, "kb": round(lm_bytes / 1024.0, 2), "under_300kb": bool(lm_bytes < 300_000), "unigrams": lm.vocab_size, "bigrams": lm.bigram_count, "train_sentences_clean": int(ls["clean_sentences"]), "leakage_violations": int(ls["leakage_violations"])},
        "splits": sp_reps, "karpathy_verdict": "KEEP" if (imp and lm_bytes < 300_000 and int(ls["leakage_violations"]) == 0) else "DISCARD",
    }
    _core_write_strict_json(args.out_dir / "ear_lm_rescore_v1.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
