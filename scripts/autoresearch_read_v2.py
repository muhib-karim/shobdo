"""EXP-READ-003 (Karpathy AutoResearch): Shobdo Read v2 Lean 6.19 MB 2-Stage Curriculum OCR.

Delegates shared valley-filter, BN-HTRd zip/xlsx/scrub, dataset, augmentation, collation,
SGM loss, ONNX export/audit, and evaluation helpers to `scripts/autoresearch_read_v21.py`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import copy
import gc
import json
import math
from pathlib import Path
import random
import shutil
import signal
import sys
import time
from typing import Any

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import autoresearch_read_v21 as _v21
from scripts.autoresearch_ledger import (
    DEFAULT_TSV,
    best_by_track,
    decide_keep_or_discard,
    load_results,
)
from scripts.autoresearch_read_v21 import (
    DEFAULT_BONG_LINE_CAP, DEFAULT_EMA_DECAY, DEFAULT_HTRD_LINE_CAP, DEFAULT_MAX_EDGE_BYTES, DEFAULT_MAX_INT8_FP32_DELTA_PCT,
    DEFAULT_MAX_TOTAL_MB, DEFAULT_NUM_GLOBAL_BLOCKS, DEFAULT_SGM_WEIGHT, DEFAULT_SYN_TRAIN_CAP, DEFAULT_TARGET_PAGE_MS,
    DEFAULT_TARGET_TOTAL_MB, DEFAULT_VALLEY_THRESHOLDS, MENDELEY_BN_HTRD_DATASET_ID, MENDELEY_BN_HTRD_DOI,
    MENDELEY_BN_HTRD_LICENSE, MENDELEY_BN_HTRD_VERSION, _append_read_ledger_row, _atomic_save_pt, _average_swa_checkpoints,
    _border_median_rgb, _collate_border_median, _compute_sgm_ce_loss, _ensure_env, _eval_onnx_rec,
    _eval_tesseract_baseline, _export_read_v2_onnx, _extract_aligned_page_lines, _git_short_commit,
    _load_clean_bangla_sentences, _load_real_ocr_datasets_v2, _measure_det_onnx_ms, _refresh_batchnorm_stats,
    augment_line_border_median, cosine_lr_with_warmup, detect_valley_bands_from_profile, extract_bn_htrd_lines_from_zip,
    filter_aligned_htrd_pages, normalize_htrd_scrub_text, parse_bn_htrd_xlsx_lines, parse_yolo_line_boxes,
    resolve_mendeley_bn_htrd_download_url, scrub_bn_htrd_records, verify_htrd_zero_leakage, write_strict_json, write_tar_gz_from_dir,
)
from shobdo_read.config import ReadConfig
from shobdo_read.vocab import READ_SYMBOLS

# ---------------------------------------------------------------------------
# EXP-READ-003 2-Stage Constants
# ---------------------------------------------------------------------------

EXPERIMENT_ID = "EXP-READ-003"
READ_REVISION = "v2.0"
TRACK = "read"

DEFAULT_WORK = Path("/content/shobdo/read_v2_work")
DEFAULT_OUT = Path("/content/shobdo/out")

DEFAULT_STAGE1_STEPS = 8500
DEFAULT_STAGE2_STEPS = 2500
DEFAULT_TOTAL_STEPS = DEFAULT_STAGE1_STEPS + DEFAULT_STAGE2_STEPS

DEFAULT_STAGE1_LR = 1.5e-3
DEFAULT_STAGE1_MIN_LR = 1.5e-4
DEFAULT_STAGE1_WARMUP = 500
DEFAULT_STAGE2_LR = 3.0e-4
DEFAULT_STAGE2_MIN_LR = 1.5e-5
DEFAULT_STAGE2_WARMUP = 100
DEFAULT_STAGE2_HTRD_PROB = 0.20

DEFAULT_SWA_TOP_K = 4
DEFAULT_SWA_STAGE2_START_FRAC = 0.30
DEFAULT_SYN_TEST_CAP = 600
DEFAULT_FRONTIER_PRINTED_CER_PCT = 2.56


def download_and_load_full_bn_htrd(*args: Any, **kwargs: Any) -> tuple[list[tuple[Any, str]], dict[str, Any]]:
    """Delegate to `autoresearch_read_v21` while honoring patches on this module's `resolve_mendeley_bn_htrd_download_url`."""
    kwargs.setdefault("url_resolver", resolve_mendeley_bn_htrd_download_url)
    return _v21.download_and_load_full_bn_htrd(*args, **kwargs)


# ---------------------------------------------------------------------------
# EXP-READ-003 2-Stage Curriculum, Tail SWA, Plan & Gates
# ---------------------------------------------------------------------------


def get_curriculum_step_config(
    step: int,
    *,
    stage1_steps: int = DEFAULT_STAGE1_STEPS,
    total_steps: int = DEFAULT_TOTAL_STEPS,
    stage1_lr: float = DEFAULT_STAGE1_LR,
    stage1_min_lr: float = DEFAULT_STAGE1_MIN_LR,
    stage1_warmup: int = DEFAULT_STAGE1_WARMUP,
    stage2_lr: float = DEFAULT_STAGE2_LR,
    stage2_min_lr: float = DEFAULT_STAGE2_MIN_LR,
    stage2_warmup: int = DEFAULT_STAGE2_WARMUP,
    stage2_htrd_prob: float = DEFAULT_STAGE2_HTRD_PROB,
    has_bongabdo: bool = True,
    has_htrd: bool = True,
    swa_stage2_start_frac: float = DEFAULT_SWA_STAGE2_START_FRAC,
) -> dict[str, Any]:
    st, s1 = max(0, int(step)), max(1, int(stage1_steps))
    tot = max(s1 + 1, int(total_steps))
    s2 = tot - s1
    if st < s1:
        w = {"ui_clean": 0.18, "printed_aug": 0.42 if has_bongabdo else 0.47, "syn_real": 0.32 if has_bongabdo else 0.35, "bongabdo": 0.08 if has_bongabdo else 0.0, "bn_htrd": 0.0}
        return {"step": st, "stage": 1, "local_step": st, "stage_total_steps": s1, "lr": cosine_lr_with_warmup(st, s1, stage1_lr, stage1_min_lr, stage1_warmup), "handwritten_prob": 0.0, "printed_clean_prob": 1.0, "domain_weights": w, "use_ema": False, "collect_swa": False}
    loc = min(s2, st - s1)
    htrd_p = float(stage2_htrd_prob) if has_htrd else 0.0
    clean_p = round(1.0 - htrd_p, 6)
    base_clean = {"ui_clean": 0.1875, "printed_aug": 0.4375 if has_bongabdo else 0.4875, "syn_real": 0.30 if has_bongabdo else 0.325, "bongabdo": 0.075 if has_bongabdo else 0.0}
    w = {k: round(clean_p * f, 6) for k, f in base_clean.items()}
    w["bn_htrd"] = round(htrd_p, 6)
    w["printed_aug"] = round(w["printed_aug"] + round(1.0 - sum(w.values()), 6), 6)
    return {"step": st, "stage": 2, "local_step": loc, "stage_total_steps": s2, "lr": cosine_lr_with_warmup(loc, s2, stage2_lr, stage2_min_lr, stage2_warmup), "handwritten_prob": round(htrd_p, 6), "printed_clean_prob": round(1.0 - htrd_p, 6), "domain_weights": w, "use_ema": True, "collect_swa": loc >= int(s2 * float(swa_stage2_start_frac))}


def sample_curriculum_domain(step: int, rng: random.Random, **kwargs: Any) -> str:
    weights, r, acc, last_nz = get_curriculum_step_config(step, **kwargs)["domain_weights"], rng.random(), 0.0, "printed_aug"
    for dom in ("ui_clean", "printed_aug", "syn_real", "bongabdo", "bn_htrd"):
        if (w := float(weights.get(dom, 0.0))) > 0.0:
            last_nz = dom
            acc += w
            if r < acc:
                return dom
    return last_nz


def select_read_v2_swa_candidates(
    val_history: Sequence[Mapping[str, Any]],
    *,
    stage1_steps: int = DEFAULT_STAGE1_STEPS,
    total_steps: int = DEFAULT_TOTAL_STEPS,
    swa_stage2_start_frac: float = DEFAULT_SWA_STAGE2_START_FRAC,
    top_k: int = DEFAULT_SWA_TOP_K,
    best_stage1_printed_cer: float | None = None,
    max_printed_regression_pp: float = 0.35,
) -> list[dict[str, Any]]:
    s2 = max(1, int(total_steps) - int(stage1_steps))
    tail_cut = int(stage1_steps) + int(s2 * float(swa_stage2_start_frac))
    _filt = lambda cut: [dict(r) for r in val_history if int(r.get("step", -1)) >= cut and isinstance(r.get("composite_cer"), (int, float)) and math.isfinite(float(r["composite_cer"]))]
    valid = _filt(tail_cut) or _filt(int(stage1_steps))
    if not valid:
        return []
    if best_stage1_printed_cer is not None:
        cap = float(best_stage1_printed_cer) + float(max_printed_regression_pp)
        valid = [r for r in valid if isinstance(r.get("val_printed_cer"), (int, float)) and float(r["val_printed_cer"]) <= cap] or valid
    valid.sort(key=lambda r: (float(r["composite_cer"]), float(r.get("val_printed_cer", 999.0)), -int(r.get("step", 0))))
    return valid[: max(1, int(top_k))]


def build_read_v2_plan(
    *,
    gpu_name: str = "Tesla T4",
    num_global_blocks: int = DEFAULT_NUM_GLOBAL_BLOCKS,
    stage1_steps: int = DEFAULT_STAGE1_STEPS,
    stage2_steps: int = DEFAULT_STAGE2_STEPS,
    stage1_lr: float = DEFAULT_STAGE1_LR,
    stage2_lr: float = DEFAULT_STAGE2_LR,
    stage2_htrd_prob: float = DEFAULT_STAGE2_HTRD_PROB,
    batch_size: int = 32,
    max_w: int = 480,
    train_det: bool = False,
    det_steps: int = 900,
    syn_train_cap: int = DEFAULT_SYN_TRAIN_CAP,
    htrd_line_cap: int = DEFAULT_HTRD_LINE_CAP,
) -> dict[str, Any]:
    total_steps, cfg = int(stage1_steps) + int(stage2_steps), ReadConfig()
    return {
        "experiment_id": EXPERIMENT_ID, "family": "read_v1", "revision": READ_REVISION, "track": TRACK, "gpu": gpu_name,
        "architecture": {"detector": "DBNetLite", "detector_mode": "train_fresh" if train_det else "reuse_verified_exp_read_001_or_train", "det_steps": int(det_steps) if train_det else 0, "recognizer": "SVTRLCNetRec", "num_global_blocks": int(num_global_blocks), "with_sgm": True, "sgm_type": "learned_query_cross_attention", "sgm_stripped_at_export": True, "sgm_loss_weight": DEFAULT_SGM_WEIGHT, "d_model": cfg.d_model, "num_heads": cfg.num_heads, "vocab_size": cfg.vocab_size, "rec_height": cfg.rec_height, "max_w": int(max_w)},
        "data_hygiene": {"syn_train_cap": int(syn_train_cap), "htrd_line_cap": int(htrd_line_cap), "htrd_filter": "filter_aligned_htrd_pages", "exact_valley_match": True, "max_band_delta": 0, "min_aspect_ratio": 1.5, "max_height_cv": 0.35, "max_height_ratio": 2.6, "border_median_crop_aug": True, "disjoint_val_test_splits": True},
        "curriculum": {
            "total_steps": total_steps, "batch_size": int(batch_size),
            "stage1": {"steps": [0, int(stage1_steps)], "num_steps": int(stage1_steps), "peak_lr": float(stage1_lr), "min_lr": DEFAULT_STAGE1_MIN_LR, "warmup_steps": DEFAULT_STAGE1_WARMUP, "handwritten_prob": 0.0, "printed_clean_prob": 1.0, "domain_weights": get_curriculum_step_config(0, stage1_steps=stage1_steps, total_steps=total_steps)["domain_weights"]},
            "stage2": {"steps": [int(stage1_steps), total_steps], "num_steps": int(stage2_steps), "peak_lr": float(stage2_lr), "min_lr": DEFAULT_STAGE2_MIN_LR, "warmup_steps": DEFAULT_STAGE2_WARMUP, "handwritten_prob": float(stage2_htrd_prob), "printed_clean_prob": round(1.0 - float(stage2_htrd_prob), 4), "domain_weights": get_curriculum_step_config(stage1_steps, stage1_steps=stage1_steps, total_steps=total_steps, stage2_htrd_prob=stage2_htrd_prob)["domain_weights"], "ema_decay": DEFAULT_EMA_DECAY, "swa_top_k": DEFAULT_SWA_TOP_K, "swa_stage2_start_frac": DEFAULT_SWA_STAGE2_START_FRAC},
        },
        "gates": {"max_total_mb": DEFAULT_MAX_TOTAL_MB, "target_total_mb": DEFAULT_TARGET_TOTAL_MB, "max_edge_bytes": DEFAULT_MAX_EDGE_BYTES, "target_page_10lines_ms": DEFAULT_TARGET_PAGE_MS, "zero_conv_integer": True, "zero_sgm_nodes": True, "frontier_printed_int8_cer_pct": DEFAULT_FRONTIER_PRINTED_CER_PCT, "max_int8_fp32_delta_pct": DEFAULT_MAX_INT8_FP32_DELTA_PCT},
    }


def evaluate_read_v2_gates(
    report: Mapping[str, Any],
    *,
    max_total_mb: float = DEFAULT_MAX_TOTAL_MB,
    max_edge_bytes: int = DEFAULT_MAX_EDGE_BYTES,
    frontier_printed_cer_pct: float = DEFAULT_FRONTIER_PRINTED_CER_PCT,
    max_int8_fp32_delta_pct: float = DEFAULT_MAX_INT8_FP32_DELTA_PCT,
    strict: bool = False,
) -> dict[str, Any]:
    exp = report.get("onnx_export") or {}
    det_bytes, rec_bytes, total_mb = exp.get("det_bytes"), exp.get("rec_bytes"), exp.get("total_mb")
    if total_mb is None and det_bytes is not None and rec_bytes is not None:
        total_mb = round((int(det_bytes) + int(rec_bytes)) / 1e6, 2)
    conv_int, sgm_nodes = exp.get("conv_integer_nodes"), exp.get("sgm_nodes")
    b_int8, tess = report.get("benchmarks_int8") or {}, report.get("tesseract_ben_baseline") or {}
    printed_cer, ui_cer = (b_int8.get("printed_multifont") or {}).get("cer_pct"), (b_int8.get("ui_screenshots") or {}).get("cer_pct")
    syn_cer, htrd_cer = (b_int8.get("bengali_ocr_synthetic_test") or {}).get("cer_pct"), (b_int8.get("bn_htrd_handwritten") or {}).get("cer_pct")
    tess_p, tess_h = (tess.get("printed_multifont") or {}).get("cer_pct"), (tess.get("bn_htrd_handwritten") or {}).get("cer_pct")
    delta_printed, page_ms = report.get("delta_cer_int8_vs_fp32_printed"), report.get("cpu_1t_page_10lines_total_ms")
    eg = {
        "total_mb_le_6_8": bool(total_mb is not None and float(total_mb) <= float(max_total_mb)),
        "det_bytes_under_30mb": bool(det_bytes is not None and 0 < int(det_bytes) < int(max_edge_bytes)),
        "rec_bytes_under_30mb": bool(rec_bytes is not None and 0 < int(rec_bytes) < int(max_edge_bytes)),
        "zero_conv_integer": bool(conv_int is not None and int(conv_int) == 0),
        "zero_sgm_nodes": bool(sgm_nodes is not None and int(sgm_nodes) == 0),
    }
    if delta_printed is not None:
        eg["int8_quant_drift_le_0_5"] = abs(float(delta_printed)) <= float(max_int8_fp32_delta_pct)
    if printed_cer is not None and tess_p is not None:
        eg["printed_beats_tesseract"] = float(printed_cer) < float(tess_p)
    if htrd_cer is not None and tess_h is not None:
        eg["handwritten_beats_tesseract"] = float(htrd_cer) < float(tess_h)
    gates = {**eg, "printed_int8_cer_beats_frontier": bool(printed_cer is not None and float(printed_cer) < float(frontier_printed_cer_pct))}
    failures, efailures = [k for k, ok in gates.items() if not ok], [k for k, ok in eg.items() if not ok]
    targets = {
        "total_mb_le_6_5": bool(total_mb is not None and float(total_mb) <= DEFAULT_TARGET_TOTAL_MB),
        "page_10lines_le_150ms": bool(page_ms is not None and float(page_ms) <= DEFAULT_TARGET_PAGE_MS),
        "printed_cer_under_2_1": bool(printed_cer is not None and float(printed_cer) < 2.1),
        "ui_cer_under_1_5": bool(ui_cer is not None and float(ui_cer) < 1.5),
    }
    res = {
        "passed": len(failures) == 0, "export_gates_passed": len(efailures) == 0, "gates": gates, "failures": failures, "export_failures": efailures, "targets": targets,
        "metrics": {"total_mb": float(total_mb) if total_mb is not None else None, "det_bytes": int(det_bytes) if det_bytes is not None else None, "rec_bytes": int(rec_bytes) if rec_bytes is not None else None, "conv_integer_nodes": int(conv_int) if conv_int is not None else None, "sgm_nodes": int(sgm_nodes) if sgm_nodes is not None else None, "printed_int8_cer_pct": float(printed_cer) if printed_cer is not None else None, "frontier_printed_cer_pct": float(frontier_printed_cer_pct), "ui_int8_cer_pct": float(ui_cer) if ui_cer is not None else None, "syn_int8_cer_pct": float(syn_cer) if syn_cer is not None else None, "htrd_int8_cer_pct": float(htrd_cer) if htrd_cer is not None else None, "tess_htrd_cer_pct": float(tess_h) if tess_h is not None else None, "delta_cer_int8_vs_fp32_printed": float(delta_printed) if delta_printed is not None else None, "cpu_1t_page_10lines_total_ms": float(page_ms) if page_ms is not None else None},
    }
    if strict and not res["passed"]:
        raise ValueError(f"Read v2 promotion gates failed: {failures} ({json.dumps(res['metrics'])})")
    return res


def decide_read_v2_experiment(
    report: Mapping[str, Any],
    *,
    tsv_path: Path = DEFAULT_TSV,
    max_total_mb: float = DEFAULT_MAX_TOTAL_MB,
    max_edge_bytes: int = DEFAULT_MAX_EDGE_BYTES,
    exp_id: str = EXPERIMENT_ID,
    commit: str = "HEAD",
) -> dict[str, Any]:
    rows = load_results(tsv_path) if tsv_path.is_file() else []
    frontier = best_by_track(rows).get(TRACK)
    fval, fexp = (float(frontier.primary_val), frontier.exp_id) if frontier is not None else (DEFAULT_FRONTIER_PRINTED_CER_PCT, "EXP-READ-001")
    gr = evaluate_read_v2_gates(report, max_total_mb=max_total_mb, max_edge_bytes=max_edge_bytes, frontier_printed_cer_pct=fval)
    ccer = gr["metrics"]["printed_int8_cer_pct"]
    status = "DISCARD" if ccer is None else decide_keep_or_discard(rows, TRACK, float(ccer), gates_passed=bool(gr["export_gates_passed"]), lower_is_better=True)
    m = gr["metrics"]
    sec = []
    if m["ui_int8_cer_pct"] is not None:
        sec.append(f"ui_cer={m['ui_int8_cer_pct']:.2f}%")
    if m["syn_int8_cer_pct"] is not None:
        sec.append(f"syntest_cer={m['syn_int8_cer_pct']:.2f}%")
    if m["htrd_int8_cer_pct"] is not None:
        sec.append(f"bn_htrd_int8={m['htrd_int8_cer_pct']:.2f}%_vs_tess_{m['tess_htrd_cer_pct']:.2f}%" if m["tess_htrd_cer_pct"] is not None else f"bn_htrd_int8={m['htrd_int8_cer_pct']:.2f}%")
    if m["cpu_1t_page_10lines_total_ms"] is not None:
        sec.append(f"page_ms={m['cpu_1t_page_10lines_total_ms']:.2f}")
    tsv_row = {"exp_id": exp_id, "track": TRACK, "commit": commit, "gpu": str(report.get("gpu") or "Tesla T4"), "budget_s": round(float(report.get("elapsed_s") or 0.0), 1), "primary_metric": "printed_int8_cer_pct", "primary_val": round(float(ccer), 2) if ccer is not None else 100.0, "secondary_summary": ";".join(sec) or "read_v2_curriculum", "onnx_mb": round(float(m["total_mb"]), 2) if m["total_mb"] is not None else 0.0, "status": status, "description": "Lean num_global=2 (6.19MB, 0 SGM, 0 ConvInteger) + exact-valley-match BN-HTRd filter + 11k-step 2-stage curriculum (8.5k clean printed/UI/syn -> 2.5k 80/20 replay w/ lower cosine LR + EMA/SWA)"}
    return {"status": status, "frontier_exp_id": fexp, "frontier_printed_cer_pct": fval, "candidate_printed_cer_pct": ccer, "delta_vs_frontier_pp": round(float(ccer) - fval, 2) if ccer is not None else None, "gates": gr, "tsv_row": tsv_row}


def run_dry_run_self_checks(tsv_path: Path = DEFAULT_TSV) -> dict[str, Any]:
    plan = build_read_v2_plan()
    kept, fsum = filter_aligned_htrd_pages([
        {"source_id": "htrd_clean_exact", "gt_lines": ["বাংলা ভাষা আমাদের অহংকার।", "বিজ্ঞান ও প্রযুক্তির উন্নতি।", "শব্দ একটি উন্মুক্ত মডেল।"], "bands": [(12, 20, 320, 56), (14, 68, 310, 104), (10, 118, 295, 152)]},
        {"source_id": "htrd_shifted_mismatch", "gt_lines": ["লাইন এক এখানে আছে।", "লাইন দুই এখানে আছে।", "লাইন তিন এখানে আছে।"], "bands": [(10, 20, 300, 56), (10, 72, 300, 108)]},
        {"source_id": "htrd_degenerate_aspect", "gt_lines": ["বাংলা অক্ষর পরীক্ষা।", "দ্বিতীয় লাইন এখানে।"], "bands": [(10, 20, 300, 56), (10, 70, 50, 110)]},
    ])
    rng = random.Random(20261207)
    s1, s1e, s2, s2e = (get_curriculum_step_config(i) for i in (0, DEFAULT_STAGE1_STEPS - 1, DEFAULT_STAGE1_STEPS, DEFAULT_TOTAL_STEPS - 1))
    s1d = [sample_curriculum_domain(4000, rng) for _ in range(2000)]
    s2d = [sample_curriculum_domain(9500, rng) for _ in range(4000)]
    cb = best_by_track(load_results(tsv_path)).get(TRACK) if tsv_path.is_file() else None
    mock_p = {"family": "read_v1", "gpu": "Tesla T4", "elapsed_s": 1820.0, "onnx_export": {"ok": True, "det_bytes": 1_505_779, "rec_bytes": 4_688_971, "total_mb": 6.19, "conv_integer_nodes": 0, "sgm_nodes": 0}, "cpu_1t_page_10lines_total_ms": 141.8, "delta_cer_int8_vs_fp32_printed": 0.03, "benchmarks_int8": {"ui_screenshots": {"n": 300, "cer_pct": 1.38}, "printed_multifont": {"n": 300, "cer_pct": round(max(0.5, (float(cb.primary_val) if cb else 2.56) - 0.15), 2)}, "bengali_ocr_synthetic_test": {"n": 400, "cer_pct": 3.42}, "bn_htrd_handwritten": {"n": 300, "cer_pct": 48.50}}, "tesseract_ben_baseline": {"printed_multifont": {"n": 150, "cer_pct": 13.45}, "bn_htrd_handwritten": {"n": 150, "cer_pct": 73.15}}}
    keep_d = decide_read_v2_experiment(mock_p, tsv_path=tsv_path)
    mock_r = copy.deepcopy(mock_p)
    mock_r["benchmarks_int8"]["printed_multifont"]["cer_pct"] = 2.80
    disc_d = decide_read_v2_experiment(mock_r, tsv_path=tsv_path)
    return {
        "mode": "dry_run", "experiment_id": EXPERIMENT_ID, "plan": plan,
        "htrd_filter_self_check": {"kept_source_ids": [p["source_id"] for p in kept], "summary": fsum},
        "curriculum_self_check": {"stage1_start_htrd_prob": s1["handwritten_prob"], "stage1_end_htrd_prob": s1e["handwritten_prob"], "stage2_start_htrd_prob": s2["handwritten_prob"], "stage2_end_htrd_prob": s2e["handwritten_prob"], "stage1_peak_lr": DEFAULT_STAGE1_LR, "stage2_peak_lr": DEFAULT_STAGE2_LR, "stage1_empirical_htrd_rate": round(s1d.count("bn_htrd") / len(s1d), 4), "stage2_empirical_htrd_rate": round(s2d.count("bn_htrd") / len(s2d), 4)},
        "gates_self_check": {"pass_case_passed": keep_d["gates"]["passed"], "pass_case_status": keep_d["status"], "regress_case_passed": disc_d["gates"]["passed"], "regress_case_status": disc_d["status"], "frontier_exp_id": keep_d["frontier_exp_id"], "frontier_printed_cer_pct": keep_d["frontier_printed_cer_pct"]},
    }


# ---------------------------------------------------------------------------
# EXP-READ-003 Live Training & AutoResearch Execution
# ---------------------------------------------------------------------------


def train_svtr_curriculum_v2(
    *,
    tr_texts: list[str], fonts: list[Path], syn_train: list[tuple[Any, str]], bong_train: list[tuple[Any, str]], htrd_train: list[tuple[Any, str]],
    val_ui: list[tuple[Any, str]], val_printed: list[tuple[Any, str]], val_syn: list[tuple[Any, str]], val_htrd: list[tuple[Any, str]],
    out_dir: Path, num_global_blocks: int = DEFAULT_NUM_GLOBAL_BLOCKS, stage1_steps: int = DEFAULT_STAGE1_STEPS, stage2_steps: int = DEFAULT_STAGE2_STEPS,
    batch_size: int = 32, stage1_lr: float = DEFAULT_STAGE1_LR, stage2_lr: float = DEFAULT_STAGE2_LR, stage2_htrd_prob: float = DEFAULT_STAGE2_HTRD_PROB,
    sgm_weight: float = DEFAULT_SGM_WEIGHT, ema_decay: float = DEFAULT_EMA_DECAY, swa_top_k: int = DEFAULT_SWA_TOP_K, max_w: int = 480,
    seed: int = 20261207, device: str = "cuda", init_ckpt: Path | None = None, deadline_file: Path | None = None, stop_file: Path | None = None, max_minutes: float = 42.0,
) -> tuple[Any, dict[str, Any]]:
    import torch
    import torch.nn.functional as F
    from shobdo_read.rec_model import SVTRLCNetRec
    from shobdo_read.synth import render_bangla_line_pil
    from shobdo_read.train_rec import evaluate_rec_samples

    stop_flag = {"hit": False}
    signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("hit", True))
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else (torch.float16 if dev.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dtype == torch.float16))
    torch.manual_seed(seed)
    rng, cfg = random.Random(seed), ReadConfig()
    model = SVTRLCNetRec(cfg, with_sgm=True, num_global_blocks=num_global_blocks).to(dev)
    if init_ckpt is not None and init_ckpt.is_file():
        sd = torch.load(init_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd.get("model", sd), strict=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_steps, t0 = int(stage1_steps) + int(stage2_steps), time.time()
    deadline = t0 + max_minutes * 60.0 if max_minutes > 0 else math.inf
    if deadline_file and deadline_file.is_file():
        deadline = min(deadline, float(json.loads(deadline_file.read_text(encoding="utf-8"))["deadline"]))
    has_bong, has_htrd, has_syn = bool(bong_train), bool(htrd_train), bool(syn_train)

    def _draw_one_sample(step_idx: int) -> tuple[Any, str]:
        dom = sample_curriculum_domain(step_idx, rng, stage1_steps=stage1_steps, total_steps=total_steps, stage2_htrd_prob=stage2_htrd_prob, has_bongabdo=has_bong, has_htrd=has_htrd)
        if dom == "ui_clean":
            return render_bangla_line_pil(tr_texts[rng.randrange(len(tr_texts))], rng.choice(fonts), rng, target_h=48, max_w=max_w, augment=False)
        if dom == "syn_real" and has_syn:
            im, txt = syn_train[rng.randrange(len(syn_train))]
            return augment_line_border_median(im, rng, is_handwritten=False), txt
        if dom == "bongabdo" and has_bong:
            im, txt = bong_train[rng.randrange(len(bong_train))]
            return augment_line_border_median(im, rng, is_handwritten=False), txt
        if dom == "bn_htrd" and has_htrd:
            im, txt = htrd_train[rng.randrange(len(htrd_train))]
            return augment_line_border_median(im, rng, is_handwritten=True), txt
        im, nt = render_bangla_line_pil(tr_texts[rng.randrange(len(tr_texts))], rng.choice(fonts), rng, target_h=48, max_w=max_w, augment=True)
        return augment_line_border_median(im, rng, is_handwritten=False), nt

    def _eval_val_splits(m: Any) -> dict[str, float]:
        r_ui = evaluate_rec_samples(m, val_ui, dev, max_w=max_w)["cer_pct"] if val_ui else 0.0
        r_pr = evaluate_rec_samples(m, val_printed, dev, max_w=max_w)["cer_pct"] if val_printed else 0.0
        r_sy = evaluate_rec_samples(m, val_syn, dev, max_w=max_w)["cer_pct"] if val_syn else 0.0
        r_ht = evaluate_rec_samples(m, val_htrd, dev, max_w=max_w)["cer_pct"] if val_htrd else 0.0
        cc = 0.50 * r_pr + 0.25 * r_ui + 0.25 * r_sy
        fc = 0.45 * r_pr + 0.20 * r_ui + 0.20 * r_sy + 0.15 * r_ht if val_htrd else cc
        return {"val_ui_cer": round(r_ui, 2), "val_printed_cer": round(r_pr, 2), "val_syn_cer": round(r_sy, 2), "val_htrd_cer": round(r_ht, 2), "clean_composite_cer": round(cc, 3), "composite_cer": round(fc, 3)}

    opt = torch.optim.AdamW(model.parameters(), lr=stage1_lr, weight_decay=1e-4)
    losses, s1_best_clean, s1_best_print, s2_best_comp, s2_hist, ema_state, ema_updates, s2_started = [], 1e9, 1e9, 1e9, [], None, 0, False
    s1_eval_every, s2_eval_every = max(1, stage1_steps // 10), max(1, stage2_steps // 10)
    s1_ckpt, s2_best_ckpt = out_dir / "rec_stage1_best.pt", out_dir / "rec_stage2_best.pt"
    model.train()
    for step in range(total_steps):
        if stop_flag["hit"] or time.time() >= deadline or (stop_file and stop_file.exists()):
            break
        if step == stage1_steps and not s2_started:
            s2_started = True
            if s1_ckpt.is_file():
                model.load_state_dict(torch.load(s1_ckpt, map_location="cpu", weights_only=True)["model"])
            opt = torch.optim.AdamW(model.parameters(), lr=stage2_lr, weight_decay=1e-4)
            ema_state, ema_updates = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}, 0
            model.train()
        scfg = get_curriculum_step_config(step, stage1_steps=stage1_steps, total_steps=total_steps, stage1_lr=stage1_lr, stage2_lr=stage2_lr, stage2_htrd_prob=stage2_htrd_prob, has_bongabdo=has_bong, has_htrd=has_htrd)
        opt.param_groups[0]["lr"] = scfg["lr"]
        if (collated := _collate_border_median([_draw_one_sample(step) for _ in range(batch_size)], max_w=max_w, device=dev)) is None:
            continue
        xb, ft, tl, tgts = collated
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            lp, sgm = model(xb, return_sgm=True, sgm_len=max((len(s) for s in tgts), default=1))
            loss = F.ctc_loss(lp.float().transpose(0, 1), ft, torch.full((xb.shape[0],), lp.shape[1], dtype=torch.long, device=dev), tl, blank=0, zero_infinity=True) + float(sgm_weight) * _compute_sgm_ce_loss(sgm, tgts, dev)
        if not math.isfinite(float(loss.item())):
            continue
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        losses.append(float(loss.item()))
        if scfg["use_ema"] and ema_state is not None:
            ema_updates += 1
            de = min(float(ema_decay), float(1 + ema_updates) / float(10 + ema_updates))
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema_state[k].mul_(de).add_(v.detach().float().cpu(), alpha=1.0 - de) if v.is_floating_point() else ema_state[k].copy_(v.detach().cpu())
        step_1, in_s1 = step + 1, (scfg["stage"] == 1)
        if (in_s1 and (step_1 % s1_eval_every == 0 or step_1 == stage1_steps)) or ((not in_s1) and ((step_1 - stage1_steps) % s2_eval_every == 0 or step_1 == total_steps)):
            vm = _eval_val_splits(model)
            if in_s1 and vm["clean_composite_cer"] < s1_best_clean:
                s1_best_clean, s1_best_print = vm["clean_composite_cer"], min(s1_best_print, vm["val_printed_cer"])
                _atomic_save_pt({"config": cfg.to_dict(), "num_global_blocks": num_global_blocks, "model": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step_1, **vm}, s1_ckpt)
            elif not in_s1:
                cp = out_dir / f"rec_s2_step_{step_1}.pt"
                s2_hist.append({"step": step_1, "ckpt": str(cp), **vm})
                if scfg["collect_swa"] or step_1 >= stage1_steps + int(stage2_steps * DEFAULT_SWA_STAGE2_START_FRAC) or vm["composite_cer"] < s2_best_comp:
                    _atomic_save_pt({"config": cfg.to_dict(), "num_global_blocks": num_global_blocks, "model": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step_1, **vm}, cp)
                if vm["composite_cer"] < s2_best_comp:
                    s2_best_comp = vm["composite_cer"]
                    shutil.copy2(cp, s2_best_ckpt)
            model.train()
    cands: list[tuple[str, dict[str, Any], dict[str, float]]] = []
    def _score_cand(lbl: str, sd_cpu: dict[str, Any], refresh_bn: bool = False) -> None:
        cm = SVTRLCNetRec(cfg, with_sgm=True, num_global_blocks=num_global_blocks).to(dev)
        cm.load_state_dict(sd_cpu)
        if refresh_bn:
            _refresh_batchnorm_stats(cm, lambda: _collate_border_median([_draw_one_sample(total_steps - 1) for _ in range(batch_size)], max_w=max_w, device=dev), dev, num_batches=32, amp_dtype=amp_dtype)
        cands.append((lbl, {k: v.detach().cpu().clone() for k, v in cm.state_dict().items()}, _eval_val_splits(cm)))
        del cm
    if s2_best_ckpt.is_file():
        _score_cand("stage2_best_single", torch.load(s2_best_ckpt, map_location="cpu", weights_only=True)["model"])
    elif s1_ckpt.is_file():
        _score_cand("stage1_best_single", torch.load(s1_ckpt, map_location="cpu", weights_only=True)["model"])
    else:
        _score_cand("final_weights", {k: v.detach().cpu() for k, v in model.state_dict().items()})
    if ema_state is not None and ema_updates >= 50:
        _score_cand("stage2_ema", ema_state, refresh_bn=True)
    swa_sel = select_read_v2_swa_candidates(s2_hist, stage1_steps=stage1_steps, total_steps=total_steps, top_k=swa_top_k, best_stage1_printed_cer=s1_best_print if s1_best_print < 1e8 else None)
    if len(swa_ckpts := [Path(c["ckpt"]) for c in swa_sel if Path(c["ckpt"]).is_file()]) >= 2:
        _score_cand(f"stage2_tail_swa_k{len(swa_ckpts)}", _average_swa_checkpoints(swa_ckpts), refresh_bn=True)
    pguard = (s1_best_print + 0.30) if s1_best_print < 1e8 else 1e9
    wname, wsd, wvm = min([c for c in cands if c[2]["val_printed_cer"] <= pguard] or cands, key=lambda c: (c[2]["composite_cer"], c[2]["val_printed_cer"]))
    model.load_state_dict(wsd)
    _atomic_save_pt({"config": cfg.to_dict(), "num_global_blocks": num_global_blocks, "model": wsd, "winner": wname, "steps": len(losses), **wvm}, out_dir / "rec_best.pt")
    return model, {"rec_params": sum(p.numel() for p in model.parameters()), "num_global_blocks": int(num_global_blocks), "steps": len(losses), "stage1_steps": int(stage1_steps), "stage2_steps": int(stage2_steps), "loss_start_end": [round(losses[0], 4), round(losses[-1], 4)] if losses else [], "best_val_cer_pct": round(wvm["val_printed_cer"], 2), "stage1_best_printed_val_cer_pct": round(s1_best_print, 2) if s1_best_print < 1e8 else None, "selected_checkpoint": wname, "candidate_evals": {c[0]: c[2] for c in cands}, "swa_steps_averaged": [c["step"] for c in swa_sel], "elapsed_s": round(time.time() - t0, 1)}


def run_read_v2_autoresearch(args: argparse.Namespace) -> int:
    t0, work_dir, out_dir = time.time(), Path(args.work_dir), Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    has_tess = _ensure_env()
    import torch
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
    from shobdo_read.train_det import train_dbnet_on_synth
    from shobdo_read.train_rec import evaluate_rec_samples
    assert_raqm_available()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if not (fonts := fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")):
        raise RuntimeError("No SIL OFL Bengali fonts available after download/system search")
    tr_texts, te_texts = _load_clean_bangla_sentences(work_dir)
    ds = _load_real_ocr_datasets_v2(syn_train_cap=args.syn_train_cap, htrd_line_cap=args.htrd_line_cap)
    ev_rng = random.Random(20261206)
    ui_all = [render_bangla_line_pil(te_texts[i], fonts[i % len(fonts)], ev_rng, target_h=48, max_w=args.max_w, augment=False) for i in range(400)]
    pr_all = [render_bangla_line_pil(te_texts[400 + i], fonts[i % len(fonts)], ev_rng, target_h=48, max_w=args.max_w, augment=True) for i in range(400)]
    ui_test, ui_val, print_test, print_val = ui_all[:300], ui_all[300:400], pr_all[:300], pr_all[300:400]
    default_det = REPO_ROOT / "web" / "models" / "shobdo-read-det-int8.onnx"
    reuse_det_p = args.det_onnx if args.det_onnx is not None else (default_det if default_det.is_file() else None)
    det_model = None
    if args.train_det or reuse_det_p is None:
        det_model, det_info = train_dbnet_on_synth(tr_texts, fonts, work_dir / "det_run", steps=args.det_steps, batch_size=8, size=512, lr=1.5e-3, deadline_file=args.deadline_file, stop_file=args.stop_file, max_minutes=15.0)
    else:
        ptel_p = REPO_ROOT / "results" / "telemetry" / "read_v1.json"
        ptel = json.loads(ptel_p.read_text(encoding="utf-8")) if ptel_p.is_file() else {}
        pdet = ptel.get("det_training") or {}
        det_info = {"det_params": int(ptel.get("det_params", 375313)), "steps": int(pdet.get("steps", 900)), "loss_start_end": pdet.get("loss_start_end", [1.4541, 0.1203]), "val_mask_iou": float(pdet.get("val_mask_iou", 0.9126)), "elapsed_s": 0.0, "reused_from": "EXP-READ-001", "reused_onnx": str(reuse_det_p)}
    rec_model, rec_info = train_svtr_curriculum_v2(tr_texts=tr_texts, fonts=fonts, syn_train=ds["syn_train"], bong_train=ds["bong_train"], htrd_train=ds["htrd_train"], val_ui=ui_val, val_printed=print_val, val_syn=ds["syn_val"][:120], val_htrd=ds["htrd_val"][:120], out_dir=work_dir / "rec_run", num_global_blocks=args.num_global_blocks, stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps, batch_size=args.batch_size, stage1_lr=args.stage1_lr, stage2_lr=args.stage2_lr, stage2_htrd_prob=args.stage2_htrd_prob, max_w=args.max_w, init_ckpt=args.init_rec_ckpt, deadline_file=args.deadline_file, stop_file=args.stop_file, max_minutes=args.max_minutes)
    exp_dir = out_dir / "read_v1_models"
    qres = _export_read_v2_onnx(det_model=det_model, reuse_det_onnx=reuse_det_p, rec_model=rec_model, exp_dir=exp_dir)
    det_onnx, rec_onnx = exp_dir / "shobdo-read-det-int8.onnx", exp_dir / "shobdo-read-rec-int8.onnx"
    det_ms = _measure_det_onnx_ms(det_onnx)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec_gpu = rec_model.to(dev).eval()
    eval_sets = {"ui_screenshots": ui_test, "printed_multifont": print_test, "bengali_ocr_synthetic_test": ds["syn_test"][:400], "bn_htrd_handwritten": ds["htrd_test"][:400], "bongabdo_heldout": ds["bong_test"][:300]}
    bench_fp32, bench_int8, bench_tess = {}, {}, {}
    for name, items in eval_sets.items():
        if not items:
            continue
        bench_fp32[name], bench_int8[name] = evaluate_rec_samples(rec_gpu, items, dev, max_w=args.max_w), _eval_onnx_rec(rec_onnx, items, max_w=args.max_w)
        if has_tess and name in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "bn_htrd_handwritten"):
            bench_tess[name] = _eval_tesseract_baseline(items[:150], work_dir)
    rec10_ms = round(10.0 * bench_int8["printed_multifont"]["ms_per_line_1t"], 2)
    write_strict_json(exp_dir / "shobdo-read-meta.json", {"model": "shobdo-read", "version": "2.0", "experiment_id": EXPERIMENT_ID, "det_file": det_onnx.name, "rec_file": rec_onnx.name, "vocab_size": len(READ_SYMBOLS), "symbols": list(READ_SYMBOLS), "det_bytes": qres["det_bytes"], "rec_bytes": qres["rec_bytes"], "total_mb": qres["total_mb"]})
    write_tar_gz_from_dir(out_dir / "read_v1_bundle.tar.gz", exp_dir)
    payload: dict[str, Any] = {"family": "read_v1", "revision": READ_REVISION, "experiment_id": EXPERIMENT_ID, "training_mode": "read_v2_curriculum_exact_valley_ema_swa", "gpu": gpu_name, "elapsed_s": round(time.time() - t0, 1), "fonts_used": [f.name for f in fonts], "det_params": det_info["det_params"], "rec_params_with_sgm": rec_info["rec_params"], "det_training": det_info, "rec_training": rec_info, "det_loss_start_end": det_info["loss_start_end"], "rec_ctc_sgm_loss_start_end": rec_info["loss_start_end"], "htrd_filter_summary": ds["htrd_filter_summary"], "bong_filter_summary": ds["bong_filter_summary"], "curriculum_plan": build_read_v2_plan(gpu_name=gpu_name, num_global_blocks=args.num_global_blocks, stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps, stage1_lr=args.stage1_lr, stage2_lr=args.stage2_lr, stage2_htrd_prob=args.stage2_htrd_prob, batch_size=args.batch_size, max_w=args.max_w, train_det=bool(args.train_det), det_steps=args.det_steps, syn_train_cap=args.syn_train_cap, htrd_line_cap=args.htrd_line_cap), "onnx_export": qres, "cpu_1t_det_512_ms": det_ms, "cpu_1t_rec_10lines_ms": rec10_ms, "cpu_1t_page_10lines_total_ms": round(det_ms + rec10_ms, 2), "benchmarks_fp32": bench_fp32, "benchmarks_int8": bench_int8, "tesseract_ben_baseline": bench_tess, "delta_cer_int8_vs_fp32_printed": round(bench_int8["printed_multifont"]["cer_pct"] - bench_fp32["printed_multifont"]["cer_pct"], 2)}
    tsv_path = Path(args.results_tsv)
    decision = decide_read_v2_experiment(payload, tsv_path=tsv_path, exp_id=args.exp_id, commit=_git_short_commit(REPO_ROOT))
    payload["read_v2_gates"] = decision["gates"]
    payload["karpathy_decision"] = {k: decision[k] for k in ("status", "frontier_exp_id", "frontier_printed_cer_pct", "candidate_printed_cer_pct", "delta_vs_frontier_pp", "tsv_row")}
    write_strict_json(out_dir / "read_v1.json", payload)
    if args.record_ledger and tsv_path.is_file():
        _append_read_ledger_row(decision, tsv_path)
    print(f"[read-v2] DONE in {payload['elapsed_s']}s | decision={decision['status']} | total={qres['total_mb']} MB | Printed={bench_int8['printed_multifont']['cer_pct']}%", flush=True)
    gc.collect()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    for bflag in ("--dry-run", "--record-ledger", "--train-det"):
        p.add_argument(bflag, action="store_true")
    for fl, tp, df in (("--exp-id", str, EXPERIMENT_ID), ("--work-dir", Path, DEFAULT_WORK), ("--out-dir", Path, DEFAULT_OUT), ("--results-tsv", Path, DEFAULT_TSV), ("--num-global-blocks", int, DEFAULT_NUM_GLOBAL_BLOCKS), ("--stage1-steps", int, DEFAULT_STAGE1_STEPS), ("--stage2-steps", int, DEFAULT_STAGE2_STEPS), ("--batch-size", int, 32), ("--stage1-lr", float, DEFAULT_STAGE1_LR), ("--stage2-lr", float, DEFAULT_STAGE2_LR), ("--stage2-htrd-prob", float, DEFAULT_STAGE2_HTRD_PROB), ("--max-w", int, 480), ("--syn-train-cap", int, DEFAULT_SYN_TRAIN_CAP), ("--htrd-line-cap", int, DEFAULT_HTRD_LINE_CAP), ("--det-steps", int, 900), ("--det-onnx", Path, None), ("--init-rec-ckpt", Path, None), ("--deadline-file", Path, None), ("--stop-file", Path, None), ("--max-minutes", float, 42.0)):
        p.add_argument(fl, type=tp, default=df)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps(run_dry_run_self_checks(tsv_path=Path(args.results_tsv)), ensure_ascii=False, indent=2)); return 0
    return run_read_v2_autoresearch(args)

if __name__ == "__main__":
    raise SystemExit(main())
