"""EXP-READ-004..007 (AutoResearch): Shobdo Read v2.1-v3.0 Wild-Document + Handwriting 3-Stage OCR."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import copy, csv, gc, hashlib, io, json, math, os, queue, random, re, shutil, signal, statistics, subprocess, sys, threading, time
from pathlib import Path
from typing import Any
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._train_core import (
    atomic_save_checkpoint,
    cosine_lr_with_warmup,
    ensure_pkgs,
    git_short_commit as _git_short_commit,
    ort_cpu_session,
    sanitize_json_value,
    write_strict_json as _core_write_strict_json,
    write_tar_gz_from_dir,
)
from scripts.antileak_global import assert_registered_source
from scripts.autoresearch_ledger import DEFAULT_TSV, ExperimentRow, append_experiment, best_by_track, decide_keep_or_discard, load_results
from shobdo_read.config import ReadConfig
from shobdo_read.export import validate_read_export_bundle
from shobdo_read.vocab import READ_SYMBOLS, normalize_ocr_nfc

EXPERIMENT_ID, READ_REVISION, TRACK = "EXP-READ-004", "v2.1", "read"
DEFAULT_WORK, DEFAULT_OUT = Path("/content/shobdo/read_v21_work"), Path("/content/shobdo/out")
VERIFIED_READ_CORPORA: tuple[str, ...] = ("aplycaebous/BanglaTLit", "zmsali/bangla-dialect-normalization", "rifathridoy/bengali-ocr-synthetic", "Reza2kn/bangla-ocr-double-benchmark", "google-fonts/bengali-ofl-12")
VERIFIED_READ_V23_EXTRA_CORPORA: tuple[str, ...] = ("mehedihasanbijoy/BanglaPRCorpus", "nahid-hub/BanglaGEC")

DEFAULT_NUM_GLOBAL_BLOCKS, DEFAULT_SGM_WEIGHT, DEFAULT_EMA_DECAY = 2, 0.20, 0.995
DEFAULT_SYN_TRAIN_CAP, DEFAULT_SYN_TEST_CAP, DEFAULT_HTRD_LINE_CAP, DEFAULT_BONG_LINE_CAP = 16000, 600, 3200, 2400
DEFAULT_MAX_TOTAL_MB, DEFAULT_TARGET_TOTAL_MB, DEFAULT_MAX_EDGE_BYTES, DEFAULT_TARGET_PAGE_MS, DEFAULT_MAX_INT8_FP32_DELTA_PCT = 6.8, 6.5, 30_000_000, 150.0, 0.50
DEFAULT_MIN_WILD_RIGHT_PAD_PX, DEFAULT_READ_WORKERS = 8, min(8, os.cpu_count() or 4)
DEFAULT_STAGE1_STEPS, DEFAULT_STAGE2_STEPS, DEFAULT_STAGE3_STEPS = 7500, 3500, 2500
DEFAULT_TOTAL_STEPS = DEFAULT_STAGE1_STEPS + DEFAULT_STAGE2_STEPS + DEFAULT_STAGE3_STEPS
DEFAULT_STAGE1_LR, DEFAULT_STAGE1_MIN_LR, DEFAULT_STAGE1_WARMUP = 1.5e-3, 1.5e-4, 500
DEFAULT_STAGE2_LR, DEFAULT_STAGE2_MIN_LR, DEFAULT_STAGE2_WARMUP, DEFAULT_STAGE2_HTRD_PROB, DEFAULT_STAGE2_WILD_PROB = 4.5e-4, 4.5e-5, 120, 0.30, 0.22
DEFAULT_STAGE3_LR, DEFAULT_STAGE3_MIN_LR, DEFAULT_STAGE3_WARMUP, DEFAULT_STAGE3_HTRD_PROB, DEFAULT_STAGE3_WILD_PROB = 1.8e-4, 1.0e-5, 80, 0.22, 0.18
DEFAULT_SWA_TOP_K, DEFAULT_SWA_STAGE3_START_FRAC, DEFAULT_MAX_PRINTED_REGRESSION_PP = 5, 0.20, 0.25
DEFAULT_FRONTIER_PRINTED_CER_PCT, DEFAULT_TARGET_HTRD_CER_PCT, DEFAULT_TARGET_WILD_CER_PCT, DEFAULT_WILD_SPLIT_N, DEFAULT_WILD_SPLIT_SEED, BANGLA_HASANTA = 2.14, 19.27, 7.33, 200, 20261208, "\u09cd"

MENDELEY_BN_HTRD_DATASET_ID, MENDELEY_BN_HTRD_VERSION, MENDELEY_BN_HTRD_DOI, MENDELEY_BN_HTRD_LICENSE = "743k6dm543", 4, "10.17632/743k6dm543.4", "CC-BY-4.0"
MENDELEY_BN_HTRD_API_URL = "https://data.mendeley.com/public-api/datasets/743k6dm543/files?folder_id=root&version=4"
MENDELEY_BN_HTRD_ZIP_FILENAME = "BN-HTR_Dataset.zip"
MENDELEY_BN_HTRD_FALLBACK_URL = "https://data.mendeley.com/public-files/datasets/743k6dm543/files/2ec8c1e9-7700-49ef-9128-7d05efa80b0e/file_downloaded"
DEFAULT_VALLEY_THRESHOLDS: tuple[float, ...] = (0.006, 0.008, 0.010, 0.012, 0.015, 0.018, 0.022, 0.028, 0.035)

_HTRD_SCRUB_PUNCT_RE = re.compile(r"[\s\u0964,;:\-\u2013\u2014'\"\u2018\u2019\u201c\u201d?!()\[\]{}]+")
_HTRD_WORD_ID_RE = re.compile(r"^(\d+)_(\d+)_(\d+)_(\d+)$")
_HTRD_LINE_IMG_RE = re.compile(r"(?:^|/)Segmentation_Images/Lines/(\d+)/(\d+_\d+)/(\d+_\d+_\d+)\.(?:jpg|jpeg|png)$", re.I)
_HTRD_PAGE_IMG_RE = re.compile(r"(?:^|/)Segmentation_Images/Lines/(\d+)/(\d+_\d+)\.(?:jpg|jpeg|png)$", re.I)
_HTRD_PAGE_YOLO_RE = re.compile(r"(?:^|/)Segmentation_Images/Lines/(\d+)/(\d+_\d+)\.txt$", re.I)
_HTRD_XLSX_RE = re.compile(r"(?:^|/)Recognition_Ground_Truth_Texts/(\d+)/(\d+)\.xlsx$", re.I)

_RP_BASE: dict[str, Any] = {
    "exp_id": EXPERIMENT_ID, "revision": READ_REVISION, "num_global_blocks": DEFAULT_NUM_GLOBAL_BLOCKS, "max_total_mb": DEFAULT_MAX_TOTAL_MB,
    "dropout": 0.0, "sgm_label_smoothing": 0.0, "stage1_steps": DEFAULT_STAGE1_STEPS, "stage2_steps": DEFAULT_STAGE2_STEPS, "stage3_steps": DEFAULT_STAGE3_STEPS,
    "stage1_warmup": DEFAULT_STAGE1_WARMUP, "stage2_warmup": DEFAULT_STAGE2_WARMUP, "stage3_warmup": DEFAULT_STAGE3_WARMUP,
    "stage2_htrd_prob": DEFAULT_STAGE2_HTRD_PROB, "stage2_wild_prob": DEFAULT_STAGE2_WILD_PROB, "stage3_htrd_prob": DEFAULT_STAGE3_HTRD_PROB, "stage3_wild_prob": DEFAULT_STAGE3_WILD_PROB,
    "ema_decay": DEFAULT_EMA_DECAY, "swa_top_k": DEFAULT_SWA_TOP_K, "batch_size": 32, "max_w": 480, "syn_train_cap": DEFAULT_SYN_TRAIN_CAP,
    "htrd_line_cap": DEFAULT_HTRD_LINE_CAP, "extra_prose_cap": 0, "use_full_bn_htrd": False, "conjunct_boost": 1, "wild_enhanced": False,
    "handwriting_aug": False, "view_consistency_weight": 0.0, "num_workers": 1, "max_minutes": 45.0,
    "frontier_printed_cer_pct": DEFAULT_FRONTIER_PRINTED_CER_PCT, "target_htrd_cer_pct": DEFAULT_TARGET_HTRD_CER_PCT, "target_wild_cer_pct": DEFAULT_TARGET_WILD_CER_PCT,
}
READ_PRESETS: dict[str, dict[str, Any]] = {
    "exp_read_004": {**_RP_BASE, "preset": "exp_read_004", "training_mode": "read_v21_wild_camera_3stage_cosine_warm_restart_swa_k5", "description": "Lean num_global=2 (6.19MB, 0 SGM, 0 ConvInteger) + Wild-Document Camera Aug + exact-valley BN-HTRd + 3-Stage Cosine Warm-Restart Curriculum (7.5k clean -> 3.5k 70/30 wild+HTRd -> 2.5k low-LR polish + Tail SWA k=5)"},
    "exp_read_005_a100": {**_RP_BASE, "exp_id": "EXP-READ-005", "revision": "v2.2", "preset": "exp_read_005_a100", "stage1_steps": 9500, "stage2_steps": 7500, "stage3_steps": 5000, "stage1_warmup": 600, "stage2_warmup": 200, "stage3_warmup": 120, "stage2_htrd_prob": 0.38, "stage2_wild_prob": 0.28, "stage3_htrd_prob": 0.28, "stage3_wild_prob": 0.24, "swa_top_k": 6, "syn_train_cap": 20000, "htrd_line_cap": 4500, "conjunct_boost": 2, "wild_enhanced": True, "max_minutes": 145.0, "frontier_printed_cer_pct": 2.02, "target_htrd_cer_pct": 14.0, "target_wild_cer_pct": 4.5, "training_mode": "read_v22_a100_conjunct_oversample_wild_jpeg_trap_22k_3stage_swa_k6", "description": "Read v2.2 A100/L4 Frontier (EXP-READ-005): Lean num_global=2 (6.19MB, <7MB, 0 SGM, 0 ConvInteger) + Bengali conjunct (hasanta) 2x oversampling + enhanced Wild-Document Camera Aug (JPEG block quant + perspective trapezoid jitter) + 22k-step 3-Stage Cosine Warm-Restart Curriculum (9.5k clean -> 7.5k htrd=0.38/wild=0.28 -> 5.0k joint polish + Tail SWA k=6) inside 145m"},
    "exp_read_006_h100": {**_RP_BASE, "exp_id": "EXP-READ-006", "revision": "v2.3", "preset": "exp_read_006_h100", "num_global_blocks": 3, "max_total_mb": 8.5, "dropout": 0.10, "sgm_label_smoothing": 0.05, "stage1_steps": 14000, "stage2_steps": 12000, "stage3_steps": 8000, "stage1_warmup": 800, "stage2_warmup": 300, "stage3_warmup": 180, "stage2_htrd_prob": 0.40, "stage2_wild_prob": 0.25, "stage3_htrd_prob": 0.32, "stage3_wild_prob": 0.22, "ema_decay": 0.997, "swa_top_k": 8, "batch_size": 64, "max_w": 640, "syn_train_cap": 27007, "htrd_line_cap": 16000, "extra_prose_cap": 40000, "use_full_bn_htrd": True, "conjunct_boost": 2, "wild_enhanced": True, "handwriting_aug": True, "view_consistency_weight": 0.05, "num_workers": DEFAULT_READ_WORKERS, "max_minutes": 145.0, "frontier_printed_cer_pct": 1.87, "target_htrd_cer_pct": 10.0, "target_wild_cer_pct": 3.5, "training_mode": "read_v23_h100_3global_640w_full_htrd_hwaug_vkl_34k_3stage_swa_k8", "description": "Read v2.3 H100/A100 Frontier (EXP-READ-006): 3-GlobalBlock SVTR-LCNet (~7.01MB <= 8.5MB, 0 SGM, 0 ConvInteger) + max_w=640 (T=160) + dropout=0.10 + SGM label_smoothing=0.05 + Full CC-BY-4.0 Mendeley BN-HTRd GT-boxed lines (0 leakage vs 75 Reza2kn pages) + uncapped syn_train=27007 + scrubbed BanglaPR/BanglaGEC prose + handwriting elastic/ink/cutout aug + >=8px right margin + parallel PIL prefetch + view-consistency CTC KL (0.05) + 34k 3-stage curriculum (14k/12k/8k, bs=64, bf16, EMA 0.997, Tail SWA k=8)"},
    "exp_read_007_a100": {**_RP_BASE, "exp_id": "EXP-READ-007", "revision": "v3.0", "preset": "exp_read_007_a100", "num_global_blocks": 3, "max_total_mb": 8.5, "dropout": 0.10, "sgm_label_smoothing": 0.05, "stage1_steps": 20000, "stage2_steps": 18000, "stage3_steps": 12000, "stage1_warmup": 900, "stage2_warmup": 350, "stage3_warmup": 200, "stage2_htrd_prob": 0.42, "stage2_wild_prob": 0.25, "stage3_htrd_prob": 0.34, "stage3_wild_prob": 0.22, "ema_decay": 0.997, "swa_top_k": 10, "batch_size": 64, "max_w": 640, "syn_train_cap": 27007, "htrd_line_cap": 16000, "extra_prose_cap": 80000, "use_full_bn_htrd": True, "conjunct_boost": 3, "wild_enhanced": True, "handwriting_aug": True, "view_consistency_weight": 0.06, "train_det": True, "num_workers": DEFAULT_READ_WORKERS, "max_minutes": 115.0, "frontier_printed_cer_pct": 1.81, "target_htrd_cer_pct": 5.5, "target_wild_cer_pct": 2.5, "training_mode": "read_v30_a100_h100_3global_640w_full_htrd_conj3_det1500_50k_swa_k10", "description": "Read v3.0 A100/H100 Extreme Frontier (EXP-READ-007): 3-GlobalBlock SVTR-LCNet (<=8.5MB INT8, 0 SGM, 0 ConvInteger) + upgraded DBNet-Lite 1500-step detector + max_w=640 + 3x Bengali conjunct oversampling + full CC-BY-4.0 BN-HTRd + 80k BanglaPR/BanglaGEC prose + enhanced Wild Camera & Handwriting aug + view-consistency KL (0.06) + 50k 3-stage curriculum (20k/18k/12k, bs=64, bf16, EMA 0.997, Tail SWA k=10)"},
}


def write_strict_json(path: Path, payload: Mapping[str, Any]) -> None:
    _core_write_strict_json(path, payload)


def verify_read_v21_provenance(registry_path: Path | None = None, *, include_v23_extra: bool = False) -> dict[str, Any]:
    corpora = list(VERIFIED_READ_CORPORA) + (list(VERIFIED_READ_V23_EXTRA_CORPORA) if include_v23_extra else [])
    kwargs = {"registry_path": registry_path} if registry_path is not None else {}
    entries = {cid: {"spdx": (e := assert_registered_source(cid, **kwargs))["spdx"], "kind": e["kind"]} for cid in corpora}
    return {"verified_corpora": corpora, "entries": entries, "ok": True}


def has_bangla_conjunct(text: str) -> bool:
    return BANGLA_HASANTA in str(text or "")


def _extract_conjunct_row_text(row: Any) -> str:
    if isinstance(row, str):
        return row
    if isinstance(row, Mapping):
        return str(row.get("text") or row.get("label") or "")
    if isinstance(row, (tuple, list)):
        return str(row[1]) if len(row) >= 2 and isinstance(row[1], str) else (str(row[0]) if row and isinstance(row[0], str) else "")
    return str(row or "")


def oversample_conjunct_lines(rows: Sequence[Any], boost: int = 2) -> list[Any]:
    if (b := int(boost)) <= 1 or not rows:
        return list(rows)
    out: list[Any] = []
    for row in rows:
        out.extend([row] * b if has_bangla_conjunct(_extract_conjunct_row_text(row)) else [row])
    return out


def _box_smooth_1d(values: Sequence[float], window: int = 7) -> list[float]:
    n, w = len(values), max(1, int(window))
    if n == 0 or w == 1:
        return [float(v) for v in values]
    hl, hr, pref, inv = w // 2, w - 1 - (w // 2), [0.0], 1.0 / float(w)
    for v in values:
        pref.append(pref[-1] + float(v))
    return [(pref[min(n, i + hr + 1)] - pref[max(0, i - hl)]) * inv for i in range(n)]


def _height_stats(heights: Sequence[float]) -> tuple[float, float, float, float]:
    if not heights:
        return 0.0, 0.0, float("inf"), float("inf")
    vals = [float(h) for h in heights]
    mean_h, med_h, min_h, max_h = sum(vals) / len(vals), float(statistics.median(vals)), min(vals), max(vals)
    if mean_h <= 0.0 or min_h <= 0.0:
        return mean_h, med_h, float("inf"), float("inf")
    return mean_h, med_h, math.sqrt(sum((v - mean_h) ** 2 for v in vals) / len(vals)) / mean_h, max_h / min_h


def _trim_outer_outlier_band(bands: list[tuple[int, int, int, int]], target_lines: int, outlier_frac: float = 0.45) -> list[tuple[int, int, int, int]] | None:
    if len(bands) != target_lines + 1 or target_lines < 1 or (med_h := float(statistics.median([float(b[3] - b[1]) for b in bands]))) <= 0.0:
        return None
    hs = [float(b[3] - b[1]) for b in bands]
    fs, ls = hs[0] < outlier_frac * med_h, hs[-1] < outlier_frac * med_h
    return (bands[1:] if hs[0] <= hs[-1] else bands[:-1]) if (fs and ls) else (bands[1:] if fs else (bands[:-1] if ls else None))


def detect_valley_bands_from_profile(
    ink_profile: Sequence[float], target_lines: int, *, thresholds: Sequence[float] = DEFAULT_VALLEY_THRESHOLDS, min_band_height: int = 12, pad_px: int = 5, max_band_delta: int = 0, smooth_window: int = 7,
) -> dict[str, Any]:
    h, n_target = len(ink_profile), int(target_lines)
    empty = {"matched": False, "threshold": None, "bands": [], "raw_bands": [], "detected_count": 0, "target_lines": n_target, "band_delta": n_target, "height_cv": None, "height_ratio": None}
    if h < max(20, min_band_height) or n_target <= 0:
        return empty
    smooth, best, best_rank, closest_count, closest_delta = _box_smooth_1d(ink_profile, window=smooth_window), None, None, 0, 10**9
    for thr in thresholds:
        raw_spans, in_span, y0 = [], False, 0
        for y, val in enumerate(smooth):
            if val > thr and not in_span:
                in_span, y0 = True, y
            elif val <= thr and in_span:
                if y - y0 >= min_band_height:
                    raw_spans.append((y0, y))
                in_span = False
        if in_span and h - y0 >= min_band_height:
            raw_spans.append((y0, h))
        det_count, delta = len(raw_spans), abs(len(raw_spans) - n_target)
        if delta < closest_delta:
            closest_delta, closest_count = delta, det_count
        if delta > max_band_delta:
            continue
        aligned_raw = list(raw_spans)
        if det_count == n_target + 1 and max_band_delta >= 1:
            if (trimmed := _trim_outer_outlier_band([(0, a, 1, b) for a, b in aligned_raw], n_target)) is None:
                continue
            aligned_raw = [(b[1], b[3]) for b in trimmed]
        elif det_count != n_target:
            continue
        _, _, cv, ratio = _height_stats([b - a for a, b in aligned_raw])
        rank = (delta, cv, ratio, abs(thr - 0.015))
        if best_rank is None or rank < best_rank:
            padded = []
            for idx, (ry0, ry1) in enumerate(aligned_raw):
                py0 = max(0, ry0 - pad_px, (aligned_raw[idx - 1][1] + ry0) // 2) if idx > 0 else max(0, ry0 - pad_px)
                py1 = min(h, ry1 + pad_px, (ry1 + aligned_raw[idx + 1][0]) // 2) if idx + 1 < len(aligned_raw) else min(h, ry1 + pad_px)
                padded.append((ry0, ry1) if py1 <= py0 else (py0, py1))
            best_rank, best = rank, {"matched": True, "threshold": float(thr), "bands": padded, "raw_bands": aligned_raw, "detected_count": det_count, "target_lines": n_target, "band_delta": delta, "height_cv": round(cv, 4), "height_ratio": round(ratio, 4)}
    return best if best is not None else {**empty, "detected_count": closest_count, "band_delta": closest_delta if closest_delta < 10**9 else n_target}


def _coerce_band_box(band: Any, *, default_width: int, fallback_width: int | None = None) -> tuple[int, int, int, int] | None:
    fw = int(fallback_width if fallback_width is not None else default_width)
    if isinstance(band, Mapping) and "y0" in band and "y1" in band:
        return (int(band["x0"]), int(band["y0"]), int(band["x1"]), int(band["y1"])) if ("x0" in band and "x1" in band) else (0, int(band["y0"]), int(band.get("width", fw)), int(band["y1"]))
    if isinstance(band, Sequence) and not isinstance(band, (str, bytes)):
        return (int(band[0]), int(band[1]), int(band[2]), int(band[3])) if len(band) == 4 else ((0, int(band[0]), fw, int(band[1])) if len(band) == 2 else None)
    return None


def _coerce_band_seq(items: Sequence[Any], b_widths: Any, page_w: int) -> list[tuple[int, int, int, int]]:
    out = []
    for bi, b in enumerate(items):
        fw = int(b_widths[bi]) if (isinstance(b_widths, Sequence) and bi < len(b_widths)) else None
        if (box := _coerce_band_box(b, default_width=page_w, fallback_width=fw)) is None:
            return []
        out.append(box)
    return out


def filter_aligned_htrd_pages(
    pages: Sequence[Mapping[str, Any]], *, min_lines: int = 2, max_lines: int = 32, max_band_delta: int = 0, min_band_height: int = 14, min_band_width: int = 24, min_aspect_ratio: float = 1.5, max_height_cv: float = 0.35, max_height_ratio: float = 2.6, max_overlap_ratio: float = 0.30, min_text_chars: int = 3, max_text_chars: int = 95,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exact-Valley-Match Handwritten Line Filter eliminating line-shift label noise."""
    kept_pages, rejections, total_kept_lines = [], Counter(), 0
    for idx, page in enumerate(pages):
        raw_gt = page.get("gt_lines")
        gt_lines = [t for ln in (raw_gt if raw_gt is not None else str(page.get("label") or "").splitlines()) if (t := normalize_ocr_nfc(str(ln)))]
        if not (min_lines <= (n_gt := len(gt_lines)) <= max_lines):
            rejections["invalid_gt_line_count"] += 1; continue
        page_w = int(page.get("page_width", page.get("width", 0)) or 0)
        b_widths, b_xspans = page.get("band_widths"), page.get("band_x_spans")
        bands_boxes, raw_boxes, band_delta, detected_count, valley_threshold = [], [], 0, 0, None
        if page.get("bands") is not None:
            raw_in = list(page["bands"])
            detected_count = len(raw_in)
            bands_boxes = _coerce_band_seq(raw_in, b_widths, page_w)
            if not bands_boxes and detected_count > 0:
                rejections["malformed_bands"] += 1; continue
            if page.get("raw_bands") is not None:
                raw_boxes = _coerce_band_seq(list(page["raw_bands"]), b_widths, page_w)
            if len(raw_boxes) != len(bands_boxes):
                raw_boxes = list(bands_boxes)
            band_delta = abs(len(bands_boxes) - n_gt)
            if band_delta > max_band_delta:
                rejections["band_count_mismatch"] += 1; continue
            if len(bands_boxes) == n_gt + 1 and max_band_delta >= 1:
                trimmed, trimmed_raw = _trim_outer_outlier_band(bands_boxes, n_gt), _trim_outer_outlier_band(raw_boxes, n_gt)
                if trimmed is None:
                    rejections["band_count_mismatch"] += 1; continue
                bands_boxes, raw_boxes = trimmed, (trimmed_raw if (trimmed_raw is not None and len(trimmed_raw) == n_gt) else list(trimmed))
            elif len(bands_boxes) != n_gt:
                rejections["band_count_mismatch"] += 1; continue
        elif page.get("ink_profile") is not None:
            det = detect_valley_bands_from_profile(page["ink_profile"], target_lines=n_gt, min_band_height=max(10, min_band_height - 2), max_band_delta=max_band_delta)
            detected_count, band_delta, valley_threshold = int(det["detected_count"]), int(det["band_delta"]), det["threshold"]
            if not det["matched"] or len(det["bands"]) != n_gt:
                rejections["band_count_mismatch"] += 1; continue
            for bi, ((py0, py1), (ry0, ry1)) in enumerate(zip(det["bands"], det["raw_bands"])):
                x0, x1 = (int(b_xspans[bi][0]), int(b_xspans[bi][1])) if (isinstance(b_xspans, Sequence) and bi < len(b_xspans)) else ((0, int(b_widths[bi])) if (isinstance(b_widths, Sequence) and bi < len(b_widths)) else (0, page_w))
                bands_boxes.append((x0, py0, x1, py1)); raw_boxes.append((x0, ry0, x1, ry1))
        else:
            rejections["missing_bands"] += 1; continue
        if any(bands_boxes[i + 1][1] < bands_boxes[i][1] or (bands_boxes[i + 1][1] + bands_boxes[i + 1][3]) <= (bands_boxes[i][1] + bands_boxes[i][3]) or max(0, bands_boxes[i][3] - bands_boxes[i + 1][1]) / float(max(1, min(bands_boxes[i][3] - bands_boxes[i][1], bands_boxes[i + 1][3] - bands_boxes[i + 1][1]))) > max_overlap_ratio for i in range(len(bands_boxes) - 1)):
            rejections["overlapping_bands"] += 1; continue
        band_heights, raw_heights = [b[3] - b[1] for b in bands_boxes], [b[3] - b[1] for b in raw_boxes]
        if min(band_heights) < min_band_height or min(raw_heights) <= 0:
            rejections["band_too_short"] += 1; continue
        _, _, height_cv, height_ratio = _height_stats(raw_heights)
        if height_cv > max_height_cv or height_ratio > max_height_ratio:
            rejections["inconsistent_row_heights"] += 1; continue
        aspect_ratios = [float(x1 - x0) / float(y1 - y0) for x0, y0, x1, y1 in bands_boxes if (x1 - x0) >= min_band_width and (y1 - y0) >= min_band_height]
        if len(aspect_ratios) != len(bands_boxes) or any(ar < min_aspect_ratio for ar in aspect_ratios):
            rejections["degenerate_aspect_ratio"] += 1; continue
        crops = page.get("crops")
        aligned_pairs = [{**{"line_index": bi, "box": box, "text": txt, "aspect_ratio": round(aspect_ratios[bi], 3)}, **({"crop": crops[bi]} if isinstance(crops, Sequence) and bi < len(crops) else {})} for bi, (box, txt) in enumerate(zip(bands_boxes, gt_lines)) if min_text_chars <= len(txt) <= max_text_chars]
        if not aligned_pairs:
            rejections["no_valid_text_lines"] += 1; continue
        total_kept_lines += len(aligned_pairs)
        kept_pages.append({**dict(page), "source_id": str(page.get("source_id") or page.get("id") or f"page_{idx}"), "gt_lines": gt_lines, "aligned_bands": bands_boxes, "aligned_pairs": aligned_pairs, "detected_band_count": detected_count, "band_delta": band_delta, "valley_threshold": valley_threshold, "height_cv": round(height_cv, 4), "height_ratio": round(height_ratio, 4), "min_aspect_ratio": round(min(aspect_ratios), 3)})
    tp = len(pages)
    return kept_pages, {
        "total_pages": tp, "kept_pages": len(kept_pages), "rejected_pages": tp - len(kept_pages), "kept_lines": total_kept_lines,
        "keep_rate_pct": round(100.0 * len(kept_pages) / max(tp, 1), 2), "rejection_reasons": dict(sorted(rejections.items())),
        "filter_params": {"min_lines": min_lines, "max_lines": max_lines, "max_band_delta": max_band_delta, "min_band_height": min_band_height, "min_band_width": min_band_width, "min_aspect_ratio": min_aspect_ratio, "max_height_cv": max_height_cv, "max_height_ratio": max_height_ratio, "max_overlap_ratio": max_overlap_ratio},
    }


def _ensure_env() -> bool:
    has_raqm = False
    try:
        from PIL import features
        has_raqm = bool(features.check("raqm"))
    except Exception:
        pass
    if not (has_raqm and subprocess.run(["which", "tesseract"], capture_output=True).returncode == 0):
        print("[read] Installing HarfBuzz/RAQM, Bengali fonts, and Tesseract ben...", flush=True)
        subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["apt-get", "install", "-y", "-qq", "libraqm-dev", "libharfbuzz-dev", "fonts-noto-core", "fonts-lohit-beng-bengali", "tesseract-ocr", "tesseract-ocr-ben"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ensure_pkgs(["onnx", "onnxruntime", "huggingface_hub", "Pillow", "pyarrow"], tag="read")
    return subprocess.run(["which", "tesseract"], capture_output=True).returncode == 0


def _border_median_rgb(img: Any) -> tuple[int, int, int]:
    import numpy as np
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    med = np.median(np.concatenate([arr[: min(2, h), :, :].reshape(-1, 3), arr[max(0, h - 2) :, :, :].reshape(-1, 3), arr[:, : min(2, w), :].reshape(-1, 3), arr[:, max(0, w - 2) :, :].reshape(-1, 3)], axis=0), axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def _pad_pil_right(out: Any, bg: tuple[int, int, int], pad_r: int) -> Any:
    from PIL import Image
    if pad_r <= 0:
        return out
    cv = Image.new("RGB", (out.width + pad_r, out.height), bg)
    cv.paste(out, (0, 0))
    return cv


def augment_line_border_median(img: Any, rng: random.Random, *, is_handwritten: bool = False, min_right_pad: int = -2) -> Any:
    from PIL import Image, ImageEnhance, ImageFilter
    out = img.convert("RGB")
    bg = _border_median_rgb(out)
    if rng.random() < 0.70 or min_right_pad > 0:
        w, h = out.size
        pl, pr = rng.randint(-2, 8), rng.randint(int(min_right_pad), max(8, int(min_right_pad) + 6))
        pt, pb = rng.randint(-2, 5), rng.randint(-2, 5)
        cx0, cy0, cx1, cy1 = max(0, -pl), max(0, -pt), max(max(0, -pl) + 16, w - max(0, -pr)), max(max(0, -pt) + 12, h - max(0, -pb))
        if cx1 <= w and cy1 <= h:
            cr, el, er, et, eb = out.crop((cx0, cy0, cx1, cy1)), max(0, pl), max(0, pr), max(0, pt), max(0, pb)
            if el or er or et or eb:
                cv = Image.new("RGB", (cr.width + el + er, cr.height + et + eb), bg)
                cv.paste(cr, (el, et)); out = cv
            else:
                out = cr
    if rng.random() < (0.50 if is_handwritten else 0.40):
        out = out.rotate(rng.uniform(-(3.2 if is_handwritten else 2.4), 3.2 if is_handwritten else 2.4), resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg)
    if rng.random() < 0.55:
        out = ImageEnhance.Brightness(ImageEnhance.Contrast(out).enhance(rng.uniform(0.78, 1.30))).enhance(rng.uniform(0.82, 1.18))
    return out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.85))) if rng.random() < 0.22 else out


def _normalize_htrd_source_id(source_id: Any) -> str:
    if not (raw := str(source_id or "").strip()):
        return ""
    stem = Path(raw).stem if "." in raw else raw
    parts = stem.split("_")
    return f"{int(parts[0])}_{int(parts[1])}" if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() else stem


def normalize_htrd_scrub_text(text: str) -> str:
    return _HTRD_SCRUB_PUNCT_RE.sub("", normalize_ocr_nfc(str(text or "")))


def parse_bn_htrd_xlsx_lines(xlsx_bytes: bytes) -> dict[str, str]:
    if not xlsx_bytes:
        return {}
    _tag = lambda el, s: el.tag.endswith(f"}}{s}") or el.tag == s
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        names = set(zf.namelist())
        shared = ["".join(t.text or "" for t in si.iter() if _tag(t, "t")) for si in (ET.fromstring(zf.read("xl/sharedStrings.xml")) if "xl/sharedStrings.xml" in names else ()) if _tag(si, "si")]
        grouped: dict[str, list[tuple[int, int, str]]] = {}
        seq_idx = 0
        for sname in sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")):
            for row in ET.fromstring(zf.read(sname)).iter():
                if not _tag(row, "row"):
                    continue
                col_vals: dict[str, str] = {}
                for cell in row:
                    if not _tag(cell, "c"):
                        continue
                    col, ctype, val = "".join(ch for ch in cell.attrib.get("r", "") if ch.isalpha()).upper(), cell.attrib.get("t", ""), None
                    for ch in cell:
                        if _tag(ch, "v") and ch.text is not None:
                            val = (shared[int(ch.text)] if 0 <= int(ch.text) < len(shared) else "") if ctype == "s" else ch.text
                        elif _tag(ch, "is"):
                            val = "".join(t.text or "" for t in ch.iter() if _tag(t, "t"))
                    if col and val is not None:
                        col_vals[col] = val
                raw_id, tok = col_vals.get("A", "").strip(), col_vals.get("B", "").strip()
                if raw_id and raw_id.lower() != "id" and tok and (m := _HTRD_WORD_ID_RE.match(raw_id)):
                    d, p, l, w = m.groups()
                    grouped.setdefault(f"{int(d)}_{int(p)}_{int(l)}", []).append((int(w), seq_idx, tok)); seq_idx += 1
            if grouped:
                break
    return {lid: joined for lid, items in grouped.items() if (joined := normalize_ocr_nfc(" ".join(t[2] for t in sorted(items, key=lambda x: (x[0], x[1])))))}


def parse_yolo_line_boxes(yolo_txt: str, img_w: int, img_h: int, *, pad_x: int = 8, pad_y: int = 4) -> list[tuple[int, int, int, int]]:
    parsed, w, h, px, py = [], max(1, int(img_w)), max(1, int(img_h)), max(0, int(pad_x)), max(0, int(pad_y))
    for raw in str(yolo_txt or "").splitlines():
        if len(parts := raw.strip().split()) < 5:
            continue
        try:
            cx, cy, bw, bh = (float(parts[i]) for i in (1, 2, 3, 4))
        except ValueError:
            continue
        if bw > 0.0 and bh > 0.0:
            box = (max(0, int(round((cx - 0.5 * bw) * w)) - px), max(0, int(round((cy - 0.5 * bh) * h)) - py), min(w, int(round((cx + 0.5 * bw) * w)) + px), min(h, int(round((cy + 0.5 * bh) * h)) + py))
            if box[2] - box[0] >= 16 and box[3] - box[1] >= 10:
                parsed.append((cy, box))
    parsed.sort(key=lambda item: (item[0], item[1][1], item[1][0]))
    return [b for _, b in parsed]


def _build_forb_sets(sids: Sequence[str] | set[str], shas: Sequence[str] | set[str], txts: Sequence[str] | set[str]):
    fsids = {s for r in sids if (s := _normalize_htrd_source_id(r))}
    fshas = {str(h).strip().lower() for h in shas if str(h or "").strip()}
    fnfc = {normalize_ocr_nfc(str(t)) for t in txts if normalize_ocr_nfc(str(t))}
    return fsids, fshas, fnfc, {c for t in fnfc if len(c := normalize_htrd_scrub_text(t)) >= 6}


def verify_htrd_zero_leakage(records: Sequence[Mapping[str, Any]], *, forbidden_source_ids: Sequence[str] | set[str], forbidden_sha256: Sequence[str] | set[str], forbidden_texts: Sequence[str] | set[str]) -> dict[str, Any]:
    fsids, fshas, fnfc, fcan = _build_forb_sets(forbidden_source_ids, forbidden_sha256, forbidden_texts)
    sid_hits = sha_hits = text_hits = 0
    for rec in records:
        if (sid := _normalize_htrd_source_id(rec.get("source_id"))) and sid in fsids:
            sid_hits += 1
        if any((h := str(rec.get(k) or "").strip().lower()) and h in fshas for k in ("image_sha256", "page_sha256", "rgb_sha256")):
            sha_hits += 1
        nfc = normalize_ocr_nfc(str(rec.get("text") or ""))
        if (nfc and nfc in fnfc) or (len(c := normalize_htrd_scrub_text(nfc)) >= 6 and c in fcan):
            text_hits += 1
    tot = sid_hits + sha_hits + text_hits
    return {"ok": tot == 0, "leakage_violations": tot, "source_id_overlaps": sid_hits, "sha256_overlaps": sha_hits, "text_overlaps": text_hits, "checked_records": len(records)}


def scrub_bn_htrd_records(records: Sequence[Mapping[str, Any]], *, forbidden_source_ids: Sequence[str] | set[str], forbidden_sha256: Sequence[str] | set[str], forbidden_texts: Sequence[str] | set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fsids, fshas, fnfc, fcan = _build_forb_sets(forbidden_source_ids, forbidden_sha256, forbidden_texts)
    clean, drop_sid, drop_sha, drop_txt = [], 0, 0, 0
    for rec in records:
        if (sid := _normalize_htrd_source_id(rec.get("source_id"))) and sid in fsids:
            drop_sid += 1; continue
        if any((h := str(rec.get(k) or "").strip().lower()) and h in fshas for k in ("image_sha256", "page_sha256", "rgb_sha256")):
            drop_sha += 1; continue
        nfc = normalize_ocr_nfc(str(rec.get("text") or ""))
        if not nfc or nfc in fnfc or (len(c := normalize_htrd_scrub_text(nfc)) >= 6 and c in fcan):
            drop_txt += 1; continue
        clean.append({**dict(rec), "text": nfc})
    audit = verify_htrd_zero_leakage(clean, forbidden_source_ids=fsids, forbidden_sha256=fshas, forbidden_texts=fnfc)
    return clean, {
        "input_lines": len(records), "kept_lines": len(clean), "dropped_by_source_id": drop_sid, "dropped_by_sha256": drop_sha,
        "dropped_by_text": drop_txt, "forbidden_source_id_count": len(fsids), "forbidden_sha256_count": len(fshas),
        "forbidden_text_count": len(fnfc), "leakage_violations": int(audit["leakage_violations"]), "zero_leakage_verified": bool(audit["ok"]),
    }


def resolve_mendeley_bn_htrd_download_url(timeout_s: int = 15) -> tuple[str, dict[str, Any]]:
    meta: dict[str, Any] = {"dataset_id": MENDELEY_BN_HTRD_DATASET_ID, "version": MENDELEY_BN_HTRD_VERSION, "doi": MENDELEY_BN_HTRD_DOI, "license": MENDELEY_BN_HTRD_LICENSE, "filename": MENDELEY_BN_HTRD_ZIP_FILENAME}
    req = urllib.request.Request(MENDELEY_BN_HTRD_API_URL, headers={"User-Agent": "shobdo-read-v23/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        files = json.loads(resp.read().decode("utf-8"))
    for entry in (files if isinstance(files, list) else ()):
        if str(entry.get("filename") or "") == MENDELEY_BN_HTRD_ZIP_FILENAME:
            cd = entry.get("content_details") or {}
            meta.update({"file_id": entry.get("id"), "size_bytes": int(entry.get("size") or cd.get("size") or 0), "sha256": cd.get("sha256_hash")})
            return str(cd.get("download_url") or MENDELEY_BN_HTRD_FALLBACK_URL), meta
    return MENDELEY_BN_HTRD_FALLBACK_URL, meta


def _cap_pil_size(im: Any, ImageMod: Any) -> Any:
    if im.height <= 64 and im.width <= 768:
        return im
    sc = min(64.0 / float(max(im.height, 1)), 768.0 / float(max(im.width, 1)))
    return im.resize((max(24, int(round(im.width * sc))), max(14, int(round(im.height * sc)))), ImageMod.Resampling.BILINEAR)


def extract_bn_htrd_lines_from_zip(
    zip_path: Path, *, forbidden_source_ids: Sequence[str] | set[str], forbidden_sha256: Sequence[str] | set[str], forbidden_texts: Sequence[str] | set[str], max_lines: int = 16000, decode_images: bool = True,
) -> tuple[list[tuple[Any, str]], list[dict[str, Any]], dict[str, Any]]:
    fsids, fshas, fnfc, _ = _build_forb_sets(forbidden_source_ids, forbidden_sha256, forbidden_texts)
    line_gt, line_members, page_img_members, page_yolo_members, xlsx_count = {}, {}, {}, {}, 0
    _norm_pid = lambda pid_s: f"{int(ps[0])}_{int(ps[1])}" if len(ps := pid_s.split("_")) >= 2 and ps[0].isdigit() and ps[1].isdigit() else pid_s
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            if _HTRD_XLSX_RE.search(name):
                try:
                    line_gt.update(parse_bn_htrd_xlsx_lines(zf.read(name))); xlsx_count += 1
                except Exception:
                    pass
            elif (ml := _HTRD_LINE_IMG_RE.search(name)):
                ps = ml.group(3).split("_")
                lnum = int(ps[2]) if len(ps) >= 3 and ps[2].isdigit() else 0
                npid = _norm_pid(f"{ps[0]}_{ps[1]}" if len(ps) >= 2 else ml.group(2))
                line_members.setdefault(npid, []).append((lnum, f"{npid}_{lnum}" if len(ps) >= 3 else ml.group(3), name))
            elif (mp := _HTRD_PAGE_IMG_RE.search(name)):
                page_img_members[_norm_pid(mp.group(2))] = name
            elif (my := _HTRD_PAGE_YOLO_RE.search(name)):
                page_yolo_members[_norm_pid(my.group(2))] = name
        gt_by_page: dict[str, list[tuple[int, str, str]]] = {}
        for lid, txt in line_gt.items():
            if len(ps := lid.split("_")) == 3 and all(p.isdigit() for p in ps):
                gt_by_page.setdefault(f"{ps[0]}_{ps[1]}", []).append((int(ps[2]), lid, txt))
        for lst in gt_by_page.values():
            lst.sort(key=lambda t: t[0])
        all_pages = sorted(set(line_members) | (set(page_img_members) & set(page_yolo_members)))
        raw_records, skipped_no_gt, yolo_fallback_pages = [], 0, 0
        for pid in all_pages:
            page_sha = hashlib.sha256(zf.read(page_img_members[pid])).hexdigest() if (pid not in fsids and pid in page_img_members) else ""
            if pid in line_members:
                for _ln, lid, member in sorted(line_members[pid], key=lambda t: t[0]):
                    if not (2 <= len(txt := line_gt.get(lid, "")) <= 96):
                        skipped_no_gt += 1; continue
                    raw_b = b"" if pid in fsids else zf.read(member)
                    raw_records.append({"source_id": pid, "line_id": lid, "text": txt, "image_sha256": hashlib.sha256(raw_b).hexdigest() if raw_b else "", "page_sha256": "" if pid in fsids else page_sha, **({"raw_bytes": raw_b} if raw_b else {}), "mode": "precrop"})
            elif pid in page_img_members and pid in page_yolo_members and pid in gt_by_page:
                gt_lines = gt_by_page[pid]
                if pid in fsids:
                    raw_records.extend({"source_id": pid, "line_id": lid, "text": txt, "image_sha256": "", "page_sha256": "", "mode": "yolo_box"} for _ln, lid, txt in gt_lines if 2 <= len(txt) <= 96)
                elif decode_images:
                    from PIL import Image
                    page_im = Image.open(io.BytesIO(zf.read(page_img_members[pid]))).convert("RGB")
                    boxes = parse_yolo_line_boxes(zf.read(page_yolo_members[pid]).decode("utf-8", errors="replace"), page_im.width, page_im.height, pad_x=8, pad_y=4)
                    if len(boxes) == len(gt_lines):
                        yolo_fallback_pages += 1
                        for box, (_ln, lid, txt) in zip(boxes, gt_lines):
                            if 2 <= len(txt) <= 96:
                                crop = _cap_pil_size(page_im.crop(box), Image)
                                rgb_sha = f"rgb:{crop.width}x{crop.height}:{hashlib.sha256(crop.tobytes()).hexdigest()}"
                                raw_records.append({"source_id": pid, "line_id": lid, "text": txt, "image_sha256": rgb_sha, "rgb_sha256": rgb_sha, "page_sha256": page_sha, "pil_image": crop, "mode": "yolo_box"})
                    page_im.close()
    clean_records, scrub_summary = scrub_bn_htrd_records(raw_records, forbidden_source_ids=fsids, forbidden_sha256=fshas, forbidden_texts=fnfc)
    pairs, final_meta, dropped_rgb_sha, dropped_small_img = [], [], 0, 0
    if decode_images:
        from PIL import Image
        for rec in clean_records:
            if len(pairs) >= int(max_lines):
                break
            im, raw_b = rec.pop("pil_image", None), rec.pop("raw_bytes", None)
            if im is None:
                if not raw_b:
                    continue
                try:
                    im = Image.open(io.BytesIO(raw_b)).convert("RGB")
                except Exception:
                    continue
            if im.width < 24 or im.height < 14:
                dropped_small_img += 1; continue
            rgb_sha = rec.get("rgb_sha256") or f"rgb:{im.width}x{im.height}:{hashlib.sha256(im.tobytes()).hexdigest()}"
            if rgb_sha.lower() in fshas:
                dropped_rgb_sha += 1; continue
            im = _cap_pil_size(im, Image)
            pairs.append((im, rec["text"]))
            final_meta.append({**{k: rec[k] for k in ("source_id", "line_id", "text", "image_sha256", "page_sha256", "mode")}, "rgb_sha256": rgb_sha})
    else:
        for rec in clean_records[: int(max_lines)]:
            pairs.append((rec.get("raw_bytes") or rec["line_id"], rec["text"]))
            final_meta.append({k: rec[k] for k in ("source_id", "line_id", "text", "image_sha256", "page_sha256", "mode")})
    audit = verify_htrd_zero_leakage(final_meta, forbidden_source_ids=fsids, forbidden_sha256=fshas, forbidden_texts=fnfc)
    if not audit["ok"]:
        raise RuntimeError(f"Full BN-HTRd leakage check failed after scrub: {audit}")
    return pairs, final_meta, {
        "source": "mendeley_bn_htrd_v4_gt_boxed", "dataset_id": MENDELEY_BN_HTRD_DATASET_ID, "doi": MENDELEY_BN_HTRD_DOI, "license": MENDELEY_BN_HTRD_LICENSE,
        "fallback_triggered": False, "xlsx_docs_parsed": xlsx_count, "gt_lines_indexed": len(line_gt), "pages_scanned": len(all_pages),
        "kept_pages": len({m["source_id"] for m in final_meta}), "yolo_fallback_pages": yolo_fallback_pages, "skipped_no_gt": skipped_no_gt,
        "dropped_small_img": dropped_small_img, "dropped_by_source_id": int(scrub_summary["dropped_by_source_id"]),
        "dropped_by_sha256": int(scrub_summary["dropped_by_sha256"]) + dropped_rgb_sha, "dropped_by_text": int(scrub_summary["dropped_by_text"]),
        "kept_lines": len(pairs), "leakage_violations": int(audit["leakage_violations"]), "zero_leakage_verified": bool(audit["ok"]),
    }


def download_and_load_full_bn_htrd(
    work_dir: Path, *, forbidden_source_ids: Sequence[str] | set[str], forbidden_sha256: Sequence[str] | set[str], forbidden_texts: Sequence[str] | set[str], max_lines: int = 16000, timeout_s: int = 15, zip_path_override: Path | None = None, url_resolver: Callable[[int], tuple[str, dict[str, Any]]] | None = None,
) -> tuple[list[tuple[Any, str]], dict[str, Any]]:
    resolver = url_resolver or resolve_mendeley_bn_htrd_download_url
    try:
        if zip_path_override is not None and Path(zip_path_override).is_file():
            zip_path, api_meta = Path(zip_path_override), {"cached_override": str(zip_path_override)}
        else:
            dl_url, api_meta = resolver(timeout_s)
            (cache_dir := Path(work_dir) / "bn_htrd_mendeley").mkdir(parents=True, exist_ok=True)
            zip_path, expected_sz = cache_dir / MENDELEY_BN_HTRD_ZIP_FILENAME, int(api_meta.get("size_bytes") or 0)
            if not zip_path.is_file() or (expected_sz > 0 and zip_path.stat().st_size != expected_sz):
                tmp_zip = zip_path.with_suffix(".zip.tmp")
                with urllib.request.urlopen(urllib.request.Request(dl_url, headers={"User-Agent": "shobdo-read-v23/1.0"}), timeout=max(30, int(timeout_s))) as resp, tmp_zip.open("wb") as fh:
                    while chunk := resp.read(4 * 1024 * 1024):
                        fh.write(chunk)
                os.replace(tmp_zip, zip_path)
        pairs, _m, summary = extract_bn_htrd_lines_from_zip(zip_path, forbidden_source_ids=forbidden_source_ids, forbidden_sha256=forbidden_sha256, forbidden_texts=forbidden_texts, max_lines=max_lines, decode_images=True)
        summary["api_meta"] = api_meta
        return pairs, summary
    except Exception as exc:
        print(f"[read-v23] Mendeley BN-HTRd unavailable ({exc}); falling back to Reza2kn crops.", flush=True)
        return [], {"source": "mendeley_bn_htrd_v4_fallback", "dataset_id": MENDELEY_BN_HTRD_DATASET_ID, "doi": MENDELEY_BN_HTRD_DOI, "license": MENDELEY_BN_HTRD_LICENSE, "fallback_triggered": True, "error": str(exc), "kept_lines": 0, "leakage_violations": 0, "zero_leakage_verified": True}


def _clamp_u8(v: float) -> int:
    return 0 if v <= 0.0 else (255 if v >= 255.0 else int(round(v)))


def _grid_border_median_rgb(grid: list[list[tuple[int, int, int]]]) -> tuple[int, int, int]:
    h, w = len(grid), len(grid[0]) if grid else 0
    if h == 0 or w == 0:
        return (245, 245, 245)
    rim = grid[0] + grid[h - 1] + [grid[y][0] for y in range(h)] + [grid[y][w - 1] for y in range(h)]
    return tuple(int(statistics.median(p[c] for p in rim)) for c in range(3))  # type: ignore[return-value]


def _grid_init(grid: list[list[tuple[int, int, int]]], rpad: int, meta: dict[str, Any], ops: list[str]):
    bg = _grid_border_median_rgb(grid)
    cur = [[(int(c[0]), int(c[1]), int(c[2])) for c in row] for row in grid]
    if rpad > 0:
        cur = [row + [bg] * rpad for row in cur]
        ops.append("right_margin_pad"); meta["right_margin_pad_px"] = rpad
    return cur, bg, len(grid), len(cur[0])


def _bilinear_warp_grid(cur: list[list[tuple[int, int, int]]], w: int, h: int, bg: tuple[int, int, int], coord_fn: Callable[[int, int], tuple[float, float]]) -> list[list[tuple[int, int, int]]]:
    out = []
    for y in range(h):
        row = []
        for x in range(w):
            sx, sy = coord_fn(x, y)
            ix, iy = int(math.floor(sx)), int(math.floor(sy))
            if 0 <= ix < w - 1 and 0 <= iy < h - 1:
                fx, fy = sx - ix, sy - iy
                p00, p10, p01, p11 = cur[iy][ix], cur[iy][ix + 1], cur[iy + 1][ix], cur[iy + 1][ix + 1]
                row.append(tuple(_clamp_u8((1 - fx) * (1 - fy) * p00[c] + fx * (1 - fy) * p10[c] + (1 - fx) * fy * p01[c] + fx * fy * p11[c]) for c in range(3)))
            else:
                row.append(bg)
        out.append(row)
    return out


def _apply_wild_aug_pure_grid(grid: list[list[tuple[int, int, int]]], rng: random.Random, *, severity: str = "train", enhanced: bool = False, right_pad_px: int | None = None) -> tuple[list[list[tuple[int, int, int]]], dict[str, Any]]:
    if not grid or not grid[0]:
        return grid, {"backend": "pure_python_grid", "ops": []}
    stress = (severity == "eval_stress")
    ops, meta = [], {"backend": "pure_python_grid", "severity": severity, **({"enhanced": True} if enhanced else {})}
    cur, bg, h, w = _grid_init(grid, 0 if right_pad_px is None else max(0, int(right_pad_px)), meta, ops)
    if stress or rng.random() < 0.75:
        sx = rng.uniform(0.05, 0.13) * rng.choice((-1.0, 1.0)) if stress else rng.uniform(-0.14, 0.14)
        sy, cx, cy = rng.uniform(-0.03, 0.03), (w - 1) * 0.5, (h - 1) * 0.5
        cur = _bilinear_warp_grid(cur, w, h, bg, lambda x, y: ((x - cx) + sx * (y - cy) + cx, sy * (x - cx) + (y - cy) + cy))
        ops.append("affine_skew_shear"); meta.update({"shear_x": round(sx, 4), "shear_y": round(sy, 4)})
    if stress or rng.random() < 0.50:
        mode, alpha = rng.choice(("dilate_ink", "erode_ink")), rng.uniform(0.28 if stress else 0.20, 0.55)
        fn = min if mode == "dilate_ink" else max
        cur = [[tuple(_clamp_u8((1.0 - alpha) * cur[y][x][c] + alpha * fn(cur[yy][xx][c] for yy in range(max(0, y - 1), min(h, y + 2)) for xx in range(max(0, x - 1), min(w, x + 2)))) for c in range(3)) for x in range(w)] for y in range(h)]
        ops.append("stroke_width_jitter"); meta.update({"stroke_op": mode, "stroke_alpha": round(alpha, 3)})
    if stress or rng.random() < 0.80:
        ang, smin = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.60 if stress else 0.62, 0.78 if stress else 0.88)
        ca, sa = math.cos(ang), math.sin(ang)
        cur = [[tuple(_clamp_u8(cur[y][x][c] * max(0.45, min(1.08, (smin + (1.0 - smin) * ((max(-0.75, min(0.75, ((x / max(w - 1, 1)) - 0.5) * ca + ((y / max(h - 1, 1)) - 0.5) * sa)) + 0.75) / 1.5)) * (1.0 - 0.08 * (((x / max(w - 1, 1)) - 0.5) ** 2 + ((y / max(h - 1, 1)) - 0.5) ** 2))))) for c in range(3)) for x in range(w)] for y in range(h)]
        ops.append("uneven_illumination_shadow"); meta.update({"shadow_min_gain": round(smin, 3), "shadow_angle_deg": round(math.degrees(ang), 1)})
    if stress or rng.random() < 0.55:
        th = [[tuple(_clamp_u8(0.25 * cur[y][max(0, x - 1)][c] + 0.5 * cur[y][x][c] + 0.25 * cur[y][min(w - 1, x + 1)][c]) for c in range(3)) for x in range(w)] for y in range(h)]
        cur = [[tuple(_clamp_u8(0.25 * th[max(0, y - 1)][x][c] + 0.5 * th[y][x][c] + 0.25 * th[min(h - 1, y + 1)][x][c]) for c in range(3)) for x in range(w)] for y in range(h)]
        ops.append("gaussian_defocus"); meta["blur_passes"] = 1
    if stress or rng.random() < 0.70:
        sig, wb = rng.uniform(4.5 if stress else 2.5, 8.5), rng.uniform(-8.0, 2.0)
        cur = [[(_clamp_u8(cur[y][x][0] + (nv := rng.gauss(0.0, sig))), _clamp_u8(cur[y][x][1] + nv), _clamp_u8(cur[y][x][2] + nv + wb)) for x in range(w)] for y in range(h)]
        ops.append("paper_grain"); meta["grain_sigma"] = round(sig, 2)
    if enhanced:
        if stress or rng.random() < 0.65:
            tx = rng.uniform(0.03, 0.07) * rng.choice((-1.0, 1.0)) if stress else rng.uniform(-0.075, 0.075)
            ty, cx, cy = rng.uniform(-0.04, 0.04), (w - 1) * 0.5, (h - 1) * 0.5
            cur = _bilinear_warp_grid(cur, w, h, bg, lambda x, y: ((x - cx) * max(0.82, min(1.18, 1.0 + tx * ((y - cy) / max(h - 1, 1)))) + cx, (y - cy) * max(0.86, min(1.14, 1.0 + ty * ((x - cx) / max(w - 1, 1)))) + cy))
            ops.append("perspective_trapezoid_jitter"); meta.update({"trapezoid_x": round(tx, 4), "trapezoid_y": round(ty, 4)})
        if stress or rng.random() < 0.65:
            q_step, ba = rng.randint(8 if stress else 6, 14), rng.uniform(0.14 if stress else 0.10, 0.26 if stress else 0.24)
            qgrid = [[(0, 0, 0)] * w for _ in range(h)]
            for by in range(0, h, 8):
                for bx in range(0, w, 8):
                    by1, bx1 = min(h, by + 8), min(w, bx + 8)
                    cnt = max(1, (by1 - by) * (bx1 - bx))
                    means = [sum(cur[yy][xx][c] for yy in range(by, by1) for xx in range(bx, bx1)) / cnt for c in range(3)]
                    for yy in range(by, by1):
                        for xx in range(bx, bx1):
                            qgrid[yy][xx] = tuple(_clamp_u8(round(((1.0 - ba) * cur[yy][xx][c] + ba * means[c]) / q_step) * q_step) for c in range(3))  # type: ignore[assignment]
            cur = qgrid; ops.append("jpeg_block_quantization"); meta.update({"jpeg_quant_step": q_step, "jpeg_block_alpha": round(ba, 3)})
    meta["ops"] = ops
    return cur, meta


def apply_wild_document_aug(img: Any, rng: random.Random, *, severity: str = "train", return_meta: bool = False, enhanced: bool = False, right_pad_px: int | None = None) -> Any:
    if isinstance(img, list):
        og, meta = _apply_wild_aug_pure_grid(img, rng, severity=severity, enhanced=enhanced, right_pad_px=right_pad_px)
        return (og, meta) if return_meta else og
    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter
    stress, out = (severity == "eval_stress"), img.convert("RGB")
    bg, ops, meta = _border_median_rgb(out), [], {"backend": "pil_numpy", "severity": severity, **({"enhanced": True} if enhanced else {})}
    eff_rpad = (DEFAULT_MIN_WILD_RIGHT_PAD_PX if stress else rng.randint(DEFAULT_MIN_WILD_RIGHT_PAD_PX, 16)) if right_pad_px is None else max(0, int(right_pad_px))
    if eff_rpad > 0:
        out = _pad_pil_right(out, bg, eff_rpad)
        ops.append("right_margin_pad"); meta["right_margin_pad_px"] = eff_rpad
    if stress or rng.random() < 0.75:
        w, h = out.size
        sx = rng.uniform(0.05, 0.13) * rng.choice((-1.0, 1.0)) if stress else rng.uniform(-0.14, 0.14)
        sy = rng.uniform(-0.032, 0.032)
        out = out.transform((w, h), Image.Transform.AFFINE, (1.0, sx, -sx * h * 0.5, sy, 1.0, -sy * w * 0.5), resample=Image.Resampling.BILINEAR, fillcolor=bg)
        ops.append("affine_skew_shear"); meta.update({"shear_x": round(sx, 4), "shear_y": round(sy, 4)})
    if stress or rng.random() < 0.50:
        mode, alpha = rng.choice(("dilate_ink", "erode_ink")), rng.uniform(0.28 if stress else 0.20, 0.55)
        out = Image.blend(out, out.filter(ImageFilter.MinFilter(3) if mode == "dilate_ink" else ImageFilter.MaxFilter(3)), alpha)
        ops.append("stroke_width_jitter"); meta.update({"stroke_op": mode, "stroke_alpha": round(alpha, 3)})
    arr = np.asarray(out, dtype=np.float32)
    hh, ww = arr.shape[:2]
    if stress or rng.random() < 0.80:
        ang, smin = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.58 if stress else 0.60, 0.78 if stress else 0.88)
        yy, xx = np.linspace(-0.5, 0.5, max(hh, 1), dtype=np.float32)[:, None], np.linspace(-0.5, 0.5, max(ww, 1), dtype=np.float32)[None, :]
        arr = arr * np.clip((smin + (1.0 - smin) * ((np.clip(xx * math.cos(ang) + yy * math.sin(ang), -0.75, 0.75) + 0.75) / 1.5)) * (1.0 - 0.08 * (xx * xx + yy * yy)), 0.45, 1.08)[:, :, None]
        ops.append("uneven_illumination_shadow"); meta.update({"shadow_min_gain": round(smin, 3), "shadow_angle_deg": round(math.degrees(ang), 1)})
    if stress or rng.random() < 0.70:
        sigma = rng.uniform(4.5 if stress else 2.5, 8.5)
        arr = arr + np.random.default_rng(rng.randrange(0, 2**31 - 1)).normal(0.0, sigma, size=(hh, ww, 1)).astype(np.float32) + np.array([[[0.0, -0.5, rng.uniform(-8.0, 2.0)]]], dtype=np.float32)
        ops.append("paper_grain"); meta["grain_sigma"] = round(sigma, 2)
    out = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
    if stress or rng.random() < 0.55:
        rad = rng.uniform(0.45 if stress else 0.30, 1.05 if stress else 0.95)
        out = out.filter(ImageFilter.GaussianBlur(radius=rad))
        ops.append("gaussian_defocus"); meta["blur_radius"] = round(rad, 3)
    if stress or rng.random() < 0.45:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.80, 1.25))
    if enhanced:
        if stress or rng.random() < 0.65:
            w, h = out.size
            dx_t, dy_l, dy_r = rng.uniform(-0.045, 0.045) * w, rng.uniform(-0.06, 0.06) * h, rng.uniform(-0.06, 0.06) * h
            dx_b = -dx_t
            out = out.transform((w, h), Image.Transform.QUAD, (dx_t, dy_l, dx_b, h - 1.0 + dy_l, w - 1.0 - dx_b, h - 1.0 + dy_r, w - 1.0 - dx_t, dy_r), resample=Image.Resampling.BILINEAR, fillcolor=bg)
            ops.append("perspective_trapezoid_jitter"); meta.update({"trapezoid_dx_top_px": round(dx_t, 2), "trapezoid_dy_lr_px": [round(dy_l, 2), round(dy_r, 2)]})
        if stress or rng.random() < 0.65:
            qv = rng.randint(48 if stress else 50, 72 if stress else 80)
            try:
                buf = io.BytesIO(); out.save(buf, format="JPEG", quality=qv, subsampling=2); buf.seek(0)
                out = Image.open(buf).convert("RGB"); ops.append("jpeg_block_quantization"); meta["jpeg_quality"] = qv
            except OSError:
                out = Image.fromarray(np.clip(np.round(np.asarray(out, dtype=np.float32) / 10.0) * 10.0, 0.0, 255.0).astype(np.uint8), mode="RGB")
                ops.append("jpeg_block_quantization"); meta["jpeg_quant_step"] = 10
    meta["ops"] = ops
    return (out, meta) if return_meta else out


def build_wild_camera_printed_split(base_printed_samples: Sequence[tuple[Any, str]], *, n: int = DEFAULT_WILD_SPLIT_N, seed: int = DEFAULT_WILD_SPLIT_SEED) -> list[tuple[Any, str]]:
    rng = random.Random(int(seed))
    return [(apply_wild_document_aug(img, rng, severity="eval_stress"), txt) for img, txt in list(base_printed_samples)[: max(0, int(n))]]


def _apply_handwriting_aug_pure_grid(grid: list[list[tuple[int, int, int]]], rng: random.Random, *, severity: str = "train", right_pad_px: int | None = None) -> tuple[list[list[tuple[int, int, int]]], dict[str, Any]]:
    if not grid or not grid[0]:
        return grid, {"backend": "pure_python_grid", "ops": []}
    stress, eff_rpad = (severity == "eval_stress"), DEFAULT_MIN_WILD_RIGHT_PAD_PX if right_pad_px is None else max(0, int(right_pad_px))
    ops, meta = [], {"backend": "pure_python_grid", "severity": severity}
    cur, bg, h, w = _grid_init(grid, eff_rpad, meta, ops)
    if stress or rng.random() < 0.70:
        sx = rng.uniform(0.82, 1.18)
        nw, den = max(16, int(round(w * sx))), max(max(16, int(round(w * sx))) - 1, 1)
        stretched = []
        for y in range(h):
            row = []
            for x in range(nw):
                srx = (x * (w - 1)) / den
                ix = min(w - 2, max(0, int(math.floor(srx)))) if w > 1 else 0
                fx, p0, p1 = (srx - ix if w > 1 else 0.0), cur[y][ix], cur[y][min(w - 1, ix + 1)]
                row.append(tuple(_clamp_u8((1.0 - fx) * p0[c] + fx * p1[c]) for c in range(3)))
            stretched.append(row)
        cur, w = stretched, nw; ops.append("horizontal_stretch"); meta["horiz_stretch"] = round(sx, 4)
    if stress or rng.random() < 0.80:
        slant = rng.uniform(0.08, 0.20) * rng.choice((-1.0, 1.0)) if stress else rng.uniform(-0.22, 0.22)
        ay, fx_freq, py, ax, px, cy = rng.uniform(0.035, 0.075) * h, rng.uniform(0.8, 2.0), rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.5, 1.8), rng.uniform(0.0, 2.0 * math.pi), (h - 1) * 0.5
        cur = _bilinear_warp_grid(cur, w, h, bg, lambda x, y: (x + slant * (y - cy) + ax * math.sin(2.0 * math.pi * y / max(h, 1) + px), y + ay * math.sin(2.0 * math.pi * fx_freq * x / max(w, 1) + py)))
        ops.append("elastic_pen_slant_wave"); meta.update({"pen_slant": round(slant, 4), "baseline_wave_amp_px": round(ay, 3)})
    bg_luma = max(80.0, 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2])
    if stress or rng.random() < 0.55:
        lys, ra = sorted({max(1, min(h - 2, int(round(h * rng.uniform(0.18, 0.86))))) for _ in range(rng.choice((1, 2)))}), rng.uniform(0.16, 0.28)
        for ly in lys:
            for x in range(w):
                p = cur[ly][x]
                a = ra * max(0.0, min(1.0, ((0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]) - 60.0) / max(bg_luma - 60.0, 40.0)))
                cur[ly][x] = tuple(_clamp_u8((1.0 - a) * p[c] + a * (180, 198, 226)[c]) for c in range(3))  # type: ignore[assignment]
        ops.append("faint_notebook_lines"); meta["notebook_line_ys"] = lys
    if stress or rng.random() < 0.65:
        ink_rgb, ta, bl2 = (rng.randint(14, 46), rng.randint(24, 66), rng.randint(82, 152)), rng.uniform(0.30, 0.58), max(90.0, bg_luma)
        for y in range(h):
            for x in range(w):
                p = cur[y][x]
                if (iw := max(0.0, min(1.0, (bl2 - (0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2])) / max(bl2 - 35.0, 40.0)))) > 0.12:
                    a = ta * iw
                    cur[y][x] = tuple(_clamp_u8((1.0 - a) * p[c] + a * ink_rgb[c]) for c in range(3))  # type: ignore[assignment]
        ops.append("blue_black_ink_tint"); meta["ink_tint_rgb"] = list(ink_rgb)
    if (stress or rng.random() < 0.50) and w >= 28:
        cws, hi = [], max(8, w - max(10, eff_rpad + 4))
        lo = min(hi - 6, max(4, int(w * 0.08)))
        if hi > lo + 4:
            for _ in range(rng.choice((1, 2))):
                cw = rng.randint(2, 6); cx0 = rng.randint(lo, max(lo, hi - cw))
                for y in range(h):
                    for x in range(cx0, min(w, cx0 + cw)):
                        cur[y][x] = tuple(_clamp_u8(0.10 * cur[y][x][c] + 0.90 * bg[c]) for c in range(3))  # type: ignore[assignment]
                cws.append(cw)
            ops.append("vertical_stroke_cutout"); meta["cutout_widths"] = cws
    meta["ops"] = ops
    return cur, meta


def apply_handwriting_aug(img: Any, rng: random.Random, *, severity: str = "train", return_meta: bool = False, right_pad_px: int | None = None) -> Any:
    if isinstance(img, list):
        og, meta = _apply_handwriting_aug_pure_grid(img, rng, severity=severity, right_pad_px=right_pad_px)
        return (og, meta) if return_meta else og
    import numpy as np
    from PIL import Image, ImageEnhance
    stress, out = (severity == "eval_stress"), img.convert("RGB")
    bg, ops, meta = _border_median_rgb(out), [], {"backend": "pil_numpy", "severity": severity}
    eff_rpad = (DEFAULT_MIN_WILD_RIGHT_PAD_PX if stress else rng.randint(DEFAULT_MIN_WILD_RIGHT_PAD_PX, 14)) if right_pad_px is None else max(0, int(right_pad_px))
    if eff_rpad > 0:
        out = _pad_pil_right(out, bg, eff_rpad)
        ops.append("right_margin_pad"); meta["right_margin_pad_px"] = eff_rpad
    if stress or rng.random() < 0.70:
        sx = rng.uniform(0.82, 1.18)
        out = out.resize((max(16, int(round(out.width * sx))), out.height), Image.Resampling.BILINEAR)
        ops.append("horizontal_stretch"); meta["horiz_stretch"] = round(sx, 4)
    arr = np.asarray(out, dtype=np.float32)
    h, w = arr.shape[:2]
    bg_vec = np.array(bg, dtype=np.float32)
    if (stress or rng.random() < 0.80) and h >= 4 and w >= 8:
        slant = rng.uniform(0.08, 0.20) * rng.choice((-1.0, 1.0)) if stress else rng.uniform(-0.22, 0.22)
        ay, fx_freq, py, ax, px = rng.uniform(0.035, 0.075) * h, rng.uniform(0.8, 2.0), rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.5, 1.8), rng.uniform(0.0, 2.0 * math.pi)
        yy, xx = np.arange(h, dtype=np.float32)[:, None], np.arange(w, dtype=np.float32)[None, :]
        src_x = xx + slant * (yy - (h - 1) * 0.5) + ax * np.sin((2.0 * math.pi / max(h, 1)) * yy + px)
        src_y = yy + ay * np.sin((2.0 * math.pi * fx_freq / max(w, 1)) * xx + py)
        valid = (src_x >= 0.0) & (src_x < w - 1) & (src_y >= 0.0) & (src_y < h - 1)
        x0, y0 = np.clip(np.floor(src_x).astype(np.int32), 0, max(w - 2, 0)), np.clip(np.floor(src_y).astype(np.int32), 0, max(h - 2, 0))
        fx, fy = (src_x - x0)[:, :, None], (src_y - y0)[:, :, None]
        arr = np.where(valid[:, :, None], (1 - fx) * (1 - fy) * arr[y0, x0] + fx * (1 - fy) * arr[y0, x0 + 1] + (1 - fx) * fy * arr[y0 + 1, x0] + fx * fy * arr[y0 + 1, x0 + 1], bg_vec[None, None, :])
        ops.append("elastic_pen_slant_wave"); meta.update({"pen_slant": round(slant, 4), "baseline_wave_amp_px": round(ay, 3)})
    bg_luma, luma = max(90.0, float(0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2])), 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if (stress or rng.random() < 0.55) and h >= 10:
        lys, ra, rule_rgb = sorted({max(1, min(h - 2, int(round(h * rng.uniform(0.18, 0.86))))) for _ in range(rng.choice((1, 2)))}), rng.uniform(0.16, 0.28), np.array([180.0, 198.0, 226.0], dtype=np.float32)
        for ly in lys:
            a = (ra * np.clip((luma[ly] - 60.0) / max(bg_luma - 60.0, 40.0), 0.0, 1.0))[:, None]
            arr[ly] = (1.0 - a) * arr[ly] + a * rule_rgb[None, :]
        ops.append("faint_notebook_lines"); meta["notebook_line_ys"] = lys
    if stress or rng.random() < 0.65:
        ink_rgb, ta = np.array([rng.randint(14, 46), rng.randint(24, 66), rng.randint(82, 152)], dtype=np.float32), rng.uniform(0.30, 0.58)
        iw = np.clip((bg_luma - luma) / max(bg_luma - 35.0, 40.0), 0.0, 1.0)
        a = ta * np.where(iw > 0.12, iw, 0.0)[:, :, None]
        arr = (1.0 - a) * arr + a * ink_rgb[None, None, :]
        ops.append("blue_black_ink_tint"); meta["ink_tint_rgb"] = [int(x) for x in ink_rgb.tolist()]
    if (stress or rng.random() < 0.50) and w >= 28:
        cws, hi = [], max(8, w - max(10, eff_rpad + 4))
        lo = min(hi - 6, max(4, int(w * 0.08)))
        if hi > lo + 4:
            for _ in range(rng.choice((1, 2))):
                cw = rng.randint(2, 6); cx0 = rng.randint(lo, max(lo, hi - cw))
                arr[:, cx0 : min(w, cx0 + cw), :] = 0.10 * arr[:, cx0 : min(w, cx0 + cw), :] + 0.90 * bg_vec[None, None, :]
                cws.append(cw)
            ops.append("vertical_stroke_cutout"); meta["cutout_widths"] = cws
    out = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
    if not stress and rng.random() < 0.45:
        out = ImageEnhance.Brightness(ImageEnhance.Contrast(out).enhance(rng.uniform(0.82, 1.24))).enhance(rng.uniform(0.86, 1.15))
    meta["ops"] = ops
    return (out, meta) if return_meta else out


def compute_view_consistency_kl_loss(logp_clean: Any, logp_wild: Any) -> Any:
    lc, lw = logp_clean.detach().float(), logp_wild.float()
    if (t := min(int(lc.shape[1]), int(lw.shape[1]))) <= 0 or int(lc.shape[0]) == 0:
        return lw.sum() * 0.0
    lc_t = lc[:, :t, :]
    return (lc_t.exp() * (lc_t - lw[:, :t, :])).sum(dim=-1).mean().clamp_min(0.0)


class ParallelReadBatchPrefetcher:
    def __init__(self, *, total_steps: int, batch_size: int, draw_sample_fn: Callable[[int, int, random.Random], Any], collate_batch_fn: Callable[[int, list[Any]], Any], seed: int = 20261208, num_workers: int = DEFAULT_READ_WORKERS, prefetch_batches: int = 4) -> None:
        self.total_steps, self.batch_size, self.draw_sample_fn, self.collate_batch_fn, self.seed, self.num_workers = max(0, int(total_steps)), max(1, int(batch_size)), draw_sample_fn, collate_batch_fn, int(seed), max(1, int(num_workers))
        self._stop, self._q = threading.Event(), queue.Queue(maxsize=max(1, int(prefetch_batches)))
        self._pool = ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="read-pil") if self.num_workers > 1 else None
        self._thread = threading.Thread(target=self._produce, name="read-prefetch", daemon=True)
        self._thread.start()

    def _sample_rng(self, step_idx: int, sample_idx: int) -> random.Random:
        return random.Random((self.seed ^ ((step_idx + 1) * 1315423911 + (sample_idx + 1) * 2654435761)) & 0xFFFFFFFFFFFFFFFF)

    def _render_one_batch(self, step_idx: int) -> Any:
        if self._pool is not None:
            samples = [f.result() for f in [self._pool.submit(self.draw_sample_fn, step_idx, idx, self._sample_rng(step_idx, idx)) for idx in range(self.batch_size)]]
        else:
            samples = [self.draw_sample_fn(step_idx, idx, self._sample_rng(step_idx, idx)) for idx in range(self.batch_size)]
        return self.collate_batch_fn(step_idx, samples)

    def _put_item(self, item: tuple[int, Any] | Exception | None) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.1); return True
            except queue.Full:
                continue
        return False

    def _produce(self) -> None:
        try:
            for step_idx in range(self.total_steps):
                if self._stop.is_set() or not self._put_item((step_idx, self._render_one_batch(step_idx))):
                    break
        except Exception as exc:
            self._put_item(exc)
        finally:
            try:
                self._q.put_nowait(None)
            except queue.Full:
                pass

    def next_batch(self) -> tuple[int, Any] | None:
        if (item := self._q.get()) is None:
            return None
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True); self._pool = None


def get_curriculum_v21_step_config(
    step: int, *, stage1_steps: int = DEFAULT_STAGE1_STEPS, stage2_steps: int = DEFAULT_STAGE2_STEPS, stage3_steps: int = DEFAULT_STAGE3_STEPS,
    stage1_lr: float = DEFAULT_STAGE1_LR, stage1_min_lr: float = DEFAULT_STAGE1_MIN_LR, stage1_warmup: int = DEFAULT_STAGE1_WARMUP,
    stage2_lr: float = DEFAULT_STAGE2_LR, stage2_min_lr: float = DEFAULT_STAGE2_MIN_LR, stage2_warmup: int = DEFAULT_STAGE2_WARMUP,
    stage2_htrd_prob: float = DEFAULT_STAGE2_HTRD_PROB, stage2_wild_prob: float = DEFAULT_STAGE2_WILD_PROB,
    stage3_lr: float = DEFAULT_STAGE3_LR, stage3_min_lr: float = DEFAULT_STAGE3_MIN_LR, stage3_warmup: int = DEFAULT_STAGE3_WARMUP,
    stage3_htrd_prob: float = DEFAULT_STAGE3_HTRD_PROB, stage3_wild_prob: float = DEFAULT_STAGE3_WILD_PROB,
    has_bongabdo: bool = True, has_htrd: bool = True, swa_stage3_start_frac: float = DEFAULT_SWA_STAGE3_START_FRAC,
) -> dict[str, Any]:
    st, s1, s2, s3 = max(0, int(step)), max(1, int(stage1_steps)), max(1, int(stage2_steps)), max(1, int(stage3_steps))
    if st < s1:
        w = {"ui_clean": 0.18, "printed_aug": 0.42 if has_bongabdo else 0.47, "printed_wild": 0.0, "syn_real": 0.32 if has_bongabdo else 0.35, "bongabdo": 0.08 if has_bongabdo else 0.0, "bn_htrd": 0.0}
        return {"step": st, "stage": 1, "local_step": st, "stage_total_steps": s1, "lr": cosine_lr_with_warmup(st, s1, stage1_lr, stage1_min_lr, stage1_warmup), "handwritten_prob": 0.0, "wild_camera_prob": 0.0, "printed_clean_prob": 1.0, "domain_weights": w, "use_ema": False, "collect_swa": False}
    def _replay(ht: float, wt: float) -> dict[str, float]:
        hp, wp = (float(ht) if has_htrd else 0.0), 0.0
        wp = min(float(wt), max(0.0, 1.0 - hp - 0.25))
        cp = max(0.0, 1.0 - hp - wp)
        w = {k: round(cp * f, 6) for k, f in {"ui_clean": 0.22, "printed_aug": 0.38 if has_bongabdo else 0.43, "syn_real": 0.32 if has_bongabdo else 0.35, "bongabdo": 0.08 if has_bongabdo else 0.0}.items()}
        w["printed_wild"], w["bn_htrd"] = round(wp, 6), round(hp, 6)
        w["printed_aug"] = round(w["printed_aug"] + round(1.0 - sum(w.values()), 6), 6)
        return w
    stg, loc, st_tot, pk_lr, mn_lr, wu, hp, wp, col_swa = (
        (2, st - s1, s2, stage2_lr, stage2_min_lr, stage2_warmup, stage2_htrd_prob, stage2_wild_prob, False)
        if st < s1 + s2 else (3, min(s3, st - s1 - s2), s3, stage3_lr, stage3_min_lr, stage3_warmup, stage3_htrd_prob, stage3_wild_prob, min(s3, st - s1 - s2) >= int(s3 * float(swa_stage3_start_frac)))
    )
    w = _replay(hp, wp)
    return {"step": st, "stage": stg, "local_step": loc, "stage_total_steps": st_tot, "lr": cosine_lr_with_warmup(loc, st_tot, pk_lr, mn_lr, wu), "handwritten_prob": w["bn_htrd"], "wild_camera_prob": w["printed_wild"], "printed_clean_prob": round(1.0 - w["bn_htrd"], 6), "domain_weights": w, "use_ema": True, "collect_swa": col_swa}


def sample_curriculum_v21_domain(step: int, rng: random.Random, **kwargs: Any) -> str:
    weights, r, acc, last_nz = get_curriculum_v21_step_config(step, **kwargs)["domain_weights"], rng.random(), 0.0, "printed_aug"
    for dom in ("ui_clean", "printed_aug", "printed_wild", "syn_real", "bongabdo", "bn_htrd"):
        if (w := float(weights.get(dom, 0.0))) > 0.0:
            last_nz = dom; acc += w
            if r < acc:
                return dom
    return last_nz


def select_read_v21_swa_candidates(val_history: Sequence[Mapping[str, Any]], *, stage1_steps: int = DEFAULT_STAGE1_STEPS, stage2_steps: int = DEFAULT_STAGE2_STEPS, stage3_steps: int = DEFAULT_STAGE3_STEPS, swa_stage3_start_frac: float = DEFAULT_SWA_STAGE3_START_FRAC, top_k: int = DEFAULT_SWA_TOP_K, best_stage1_printed_cer: float | None = None, max_printed_regression_pp: float = DEFAULT_MAX_PRINTED_REGRESSION_PP) -> list[dict[str, Any]]:
    s3_start = int(stage1_steps) + int(stage2_steps)
    _filt = lambda cut: [dict(r) for r in val_history if int(r.get("step", -1)) >= cut and isinstance(r.get("composite_cer"), (int, float)) and math.isfinite(float(r["composite_cer"]))]
    if not (valid := _filt(s3_start + int(int(stage3_steps) * float(swa_stage3_start_frac))) or _filt(s3_start)):
        return []
    if best_stage1_printed_cer is not None:
        cap = float(best_stage1_printed_cer) + float(max_printed_regression_pp)
        valid = [r for r in valid if isinstance(r.get("val_printed_cer"), (int, float)) and math.isfinite(float(r["val_printed_cer"])) and float(r["val_printed_cer"]) <= cap] or valid
    valid.sort(key=lambda r: (float(r["composite_cer"]), float(r.get("val_printed_cer", 999.0)), float(r.get("val_htrd_cer", 999.0)), -int(r.get("step", 0))))
    return valid[: max(1, int(top_k))]


def build_read_v21_plan(**kw: Any) -> dict[str, Any]:
    preset, train_det, gpu_name = kw.get("preset"), bool(kw.get("train_det", False)), str(kw.get("gpu_name", "Tesla T4"))
    pc = READ_PRESETS[str(preset).strip()] if preset is not None and str(preset).strip() in READ_PRESETS else ({} if preset is None else (_ for _ in ()).throw(ValueError(f"Unknown Read preset {preset!r}")))
    g = lambda k, d: kw[k] if kw.get(k) is not None else pc.get(k, d)
    s1, s2, s3 = int(g("stage1_steps", DEFAULT_STAGE1_STEPS)), int(g("stage2_steps", DEFAULT_STAGE2_STEPS)), int(g("stage3_steps", DEFAULT_STAGE3_STEPS))
    w1, w2, w3 = int(g("stage1_warmup", DEFAULT_STAGE1_WARMUP)), int(g("stage2_warmup", DEFAULT_STAGE2_WARMUP)), int(g("stage3_warmup", DEFAULT_STAGE3_WARMUP))
    s2h, s2w, s3h, s3w = float(g("stage2_htrd_prob", DEFAULT_STAGE2_HTRD_PROB)), float(g("stage2_wild_prob", DEFAULT_STAGE2_WILD_PROB)), float(g("stage3_htrd_prob", DEFAULT_STAGE3_HTRD_PROB)), float(g("stage3_wild_prob", DEFAULT_STAGE3_WILD_PROB))
    eff_ema, eff_swa, eff_conj = float(g("ema_decay", DEFAULT_EMA_DECAY)), int(g("swa_top_k", DEFAULT_SWA_TOP_K)), int(g("conjunct_boost", 1))
    eff_wild_enh, eff_hw_aug, eff_vc_w, eff_full_htrd, eff_prose, eff_max_w = bool(g("wild_enhanced", False)), bool(g("handwriting_aug", False)), float(g("view_consistency_weight", 0.0)), bool(g("use_full_bn_htrd", False)), int(g("extra_prose_cap", 0)), int(g("max_w", 480))
    cfg = ReadConfig()
    wild_ops = ["right_margin_pad", "affine_skew_shear", "uneven_illumination_shadow", "gaussian_defocus", "paper_grain", "stroke_width_jitter"] + (["perspective_trapezoid_jitter", "jpeg_block_quantization"] if eff_wild_enh else [])
    hw_ops = ["right_margin_pad", "horizontal_stretch", "elastic_pen_slant_wave", "faint_notebook_lines", "blue_black_ink_tint", "vertical_stroke_cutout"]
    skw = dict(stage1_steps=s1, stage2_steps=s2, stage3_steps=s3, stage1_warmup=w1, stage2_warmup=w2, stage3_warmup=w3, stage2_htrd_prob=s2h, stage2_wild_prob=s2w, stage3_htrd_prob=s3h, stage3_wild_prob=s3w)
    return {
        "experiment_id": str(g("exp_id", EXPERIMENT_ID)), "preset": preset, "family": "read_v1", "revision": str(g("revision", READ_REVISION)), "track": TRACK, "gpu": gpu_name,
        "max_minutes": float(g("max_minutes", 45.0)), "corpora": list(VERIFIED_READ_CORPORA) + (list(VERIFIED_READ_V23_EXTRA_CORPORA) if eff_prose > 0 else []),
        "architecture": {"detector": "DBNetLite", "detector_mode": "train_fresh" if train_det else "reuse_verified_exp_read_001_or_train", "recognizer": "SVTRLCNetRec", "num_global_blocks": int(g("num_global_blocks", DEFAULT_NUM_GLOBAL_BLOCKS)), "dropout": float(g("dropout", 0.0)), "with_sgm": True, "sgm_label_smoothing": float(g("sgm_label_smoothing", 0.0)), "sgm_stripped_at_export": True, "d_model": cfg.d_model, "num_heads": cfg.num_heads, "vocab_size": cfg.vocab_size, "rec_height": cfg.rec_height, "max_w": eff_max_w, "ctc_frames_max": eff_max_w // 4},
        "data_scale": {"syn_train_cap": int(g("syn_train_cap", DEFAULT_SYN_TRAIN_CAP)), "htrd_line_cap": int(g("htrd_line_cap", DEFAULT_HTRD_LINE_CAP)), "extra_prose_cap": eff_prose, "use_full_bn_htrd": eff_full_htrd, "mendeley_bn_htrd_dataset_id": MENDELEY_BN_HTRD_DATASET_ID if eff_full_htrd else None, "mendeley_bn_htrd_doi": MENDELEY_BN_HTRD_DOI if eff_full_htrd else None, "mendeley_bn_htrd_license": MENDELEY_BN_HTRD_LICENSE if eff_full_htrd else None, "num_workers": int(g("num_workers", 1))},
        "wild_document_aug": {"function": "apply_wild_document_aug", "enhanced": eff_wild_enh, "min_right_margin_pad_px": DEFAULT_MIN_WILD_RIGHT_PAD_PX, "ops": wild_ops, "stress_split_name": "wild_camera_printed", "stress_split_n": DEFAULT_WILD_SPLIT_N, "stress_split_seed": DEFAULT_WILD_SPLIT_SEED},
        "handwriting_aug": {"function": "apply_handwriting_aug", "enabled": eff_hw_aug, "ops": hw_ops if eff_hw_aug else []},
        "conjunct_oversampling": {"helper": "oversample_conjunct_lines", "enabled": eff_conj > 1, "boost": eff_conj, "target_codepoint": "U+09CD"},
        "view_consistency_kl": {"enabled": eff_vc_w > 0.0, "weight": eff_vc_w, "active_stages": [2, 3] if eff_vc_w > 0.0 else []},
        "curriculum": {
            "total_steps": s1 + s2 + s3, "batch_size": int(g("batch_size", 32)), "schedule_type": "3_stage_cosine_warm_restart",
            "stage1": {"steps": [0, s1], "num_steps": s1, "warmup_steps": w1, "peak_lr": DEFAULT_STAGE1_LR, "min_lr": DEFAULT_STAGE1_MIN_LR, "domain_weights": get_curriculum_v21_step_config(0, **skw)["domain_weights"]},
            "stage2": {"steps": [s1, s1 + s2], "num_steps": s2, "warmup_steps": w2, "peak_lr": DEFAULT_STAGE2_LR, "min_lr": DEFAULT_STAGE2_MIN_LR, "htrd_prob": s2h, "wild_prob": s2w, "domain_weights": get_curriculum_v21_step_config(s1, **skw)["domain_weights"], "ema_decay": eff_ema},
            "stage3": {"steps": [s1 + s2, s1 + s2 + s3], "num_steps": s3, "warmup_steps": w3, "peak_lr": DEFAULT_STAGE3_LR, "min_lr": DEFAULT_STAGE3_MIN_LR, "htrd_prob": s3h, "wild_prob": s3w, "domain_weights": get_curriculum_v21_step_config(s1 + s2, **skw)["domain_weights"], "ema_decay": eff_ema, "swa_top_k": eff_swa, "swa_printed_guard_pp": DEFAULT_MAX_PRINTED_REGRESSION_PP},
        },
        "gates": {"max_total_mb": float(g("max_total_mb", DEFAULT_MAX_TOTAL_MB)), "target_total_mb": DEFAULT_TARGET_TOTAL_MB, "max_edge_bytes": DEFAULT_MAX_EDGE_BYTES, "zero_conv_integer": True, "zero_sgm_nodes": True, "frontier_printed_int8_cer_pct": float(pc.get("frontier_printed_cer_pct", DEFAULT_FRONTIER_PRINTED_CER_PCT)), "target_htrd_int8_cer_pct": float(pc.get("target_htrd_cer_pct", DEFAULT_TARGET_HTRD_CER_PCT)), "target_wild_int8_cer_pct": float(pc.get("target_wild_cer_pct", DEFAULT_TARGET_WILD_CER_PCT)), "max_int8_fp32_delta_pct": DEFAULT_MAX_INT8_FP32_DELTA_PCT},
    }


def evaluate_read_v21_gates(
    report: Mapping[str, Any], *, max_total_mb: float = DEFAULT_MAX_TOTAL_MB, max_edge_bytes: int = DEFAULT_MAX_EDGE_BYTES, frontier_printed_cer_pct: float = DEFAULT_FRONTIER_PRINTED_CER_PCT, target_htrd_cer_pct: float = DEFAULT_TARGET_HTRD_CER_PCT, target_wild_cer_pct: float = DEFAULT_TARGET_WILD_CER_PCT, max_int8_fp32_delta_pct: float = DEFAULT_MAX_INT8_FP32_DELTA_PCT, strict: bool = False,
) -> dict[str, Any]:
    exp, b_int8, tess = report.get("onnx_export") or {}, report.get("benchmarks_int8") or {}, report.get("tesseract_ben_baseline") or {}
    det_bytes, rec_bytes, total_mb = exp.get("det_bytes"), exp.get("rec_bytes"), exp.get("total_mb")
    if total_mb is None and det_bytes is not None and rec_bytes is not None:
        total_mb = round((int(det_bytes) + int(rec_bytes)) / 1e6, 2)
    conv_int, sgm_nodes = exp.get("conv_integer_nodes"), exp.get("sgm_nodes")
    printed_cer, ui_cer, syn_cer, htrd_cer = ((b_int8.get(k) or {}).get("cer_pct") for k in ("printed_multifont", "ui_screenshots", "bengali_ocr_synthetic_test", "bn_htrd_handwritten"))
    wild_entry = b_int8.get("wild_camera_printed") or {}
    wild_cer, wild_n = wild_entry.get("cer_pct"), wild_entry.get("n")
    tess_p, tess_h, tess_w = ((tess.get(k) or {}).get("cer_pct") for k in ("printed_multifont", "bn_htrd_handwritten", "wild_camera_printed"))
    delta_printed, page_ms = report.get("delta_cer_int8_vs_fp32_printed"), report.get("cpu_1t_page_10lines_total_ms")
    skey = "total_mb_le_6_8" if float(max_total_mb) <= DEFAULT_MAX_TOTAL_MB + 1e-9 else f"total_mb_le_{str(round(float(max_total_mb), 2)).replace('.', '_')}"
    eg = {
        skey: bool(total_mb is not None and float(total_mb) <= float(max_total_mb)),
        "det_bytes_under_30mb": bool(det_bytes is not None and 0 < int(det_bytes) < int(max_edge_bytes)),
        "rec_bytes_under_30mb": bool(rec_bytes is not None and 0 < int(rec_bytes) < int(max_edge_bytes)),
        "zero_conv_integer": bool(conv_int is not None and int(conv_int) == 0),
        "zero_sgm_nodes": bool(sgm_nodes is not None and int(sgm_nodes) == 0),
    }
    if delta_printed is not None:
        eg["int8_quant_drift_le_0_5"] = abs(float(delta_printed)) <= float(max_int8_fp32_delta_pct)
    for k, a, b in (("printed_beats_tesseract", printed_cer, tess_p), ("handwritten_beats_tesseract", htrd_cer, tess_h), ("wild_camera_beats_tesseract", wild_cer, tess_w if isinstance(tess_w, (int, float)) else None)):
        if a is not None and b is not None:
            eg[k] = float(a) < float(b)
    gates = {**eg, "printed_int8_cer_beats_frontier": bool(printed_cer is not None and float(printed_cer) < float(frontier_printed_cer_pct))}
    failures, efailures = [k for k, ok in gates.items() if not ok], [k for k, ok in eg.items() if not ok]
    targets = {
        "total_mb_le_6_5": bool(total_mb is not None and float(total_mb) <= DEFAULT_TARGET_TOTAL_MB), "total_mb_under_7_0": bool(total_mb is not None and float(total_mb) < 7.0),
        "total_mb_le_max_budget": bool(total_mb is not None and float(total_mb) <= float(max_total_mb)), "page_10lines_le_150ms": bool(page_ms is not None and float(page_ms) <= DEFAULT_TARGET_PAGE_MS),
        "printed_cer_beats_2_14": bool(printed_cer is not None and float(printed_cer) < DEFAULT_FRONTIER_PRINTED_CER_PCT), "htrd_cer_under_19_27": bool(htrd_cer is not None and float(htrd_cer) < float(target_htrd_cer_pct)),
        "htrd_cer_meets_target": bool(htrd_cer is not None and float(htrd_cer) < float(target_htrd_cer_pct)), "wild_camera_meets_target": bool(wild_cer is not None and float(wild_cer) < float(target_wild_cer_pct)),
        "wild_camera_evaluated_n200": bool(wild_cer is not None and wild_n is not None and int(wild_n) >= DEFAULT_WILD_SPLIT_N),
    }
    res = {
        "passed": len(failures) == 0, "export_gates_passed": len(efailures) == 0, "gates": gates, "failures": failures, "export_failures": efailures, "targets": targets,
        "metrics": {
            "total_mb": float(total_mb) if total_mb is not None else None, "max_total_mb": float(max_total_mb), "det_bytes": int(det_bytes) if det_bytes is not None else None,
            "rec_bytes": int(rec_bytes) if rec_bytes is not None else None, "conv_integer_nodes": int(conv_int) if conv_int is not None else None, "sgm_nodes": int(sgm_nodes) if sgm_nodes is not None else None,
            "printed_int8_cer_pct": float(printed_cer) if printed_cer is not None else None, "frontier_printed_cer_pct": float(frontier_printed_cer_pct),
            "ui_int8_cer_pct": float(ui_cer) if ui_cer is not None else None, "syn_int8_cer_pct": float(syn_cer) if syn_cer is not None else None,
            "htrd_int8_cer_pct": float(htrd_cer) if htrd_cer is not None else None, "target_htrd_cer_pct": float(target_htrd_cer_pct),
            "wild_camera_int8_cer_pct": float(wild_cer) if wild_cer is not None else None, "target_wild_cer_pct": float(target_wild_cer_pct),
            "tess_wild_camera_cer_pct": float(tess_w) if isinstance(tess_w, (int, float)) else None,
            "delta_cer_int8_vs_fp32_printed": float(delta_printed) if delta_printed is not None else None, "cpu_1t_page_10lines_total_ms": float(page_ms) if page_ms is not None else None,
        },
    }
    if strict and not res["passed"]:
        raise ValueError(f"Read v2.1 promotion gates failed: {failures}")
    return res


def decide_read_v21_experiment(
    report: Mapping[str, Any], *, tsv_path: Path = DEFAULT_TSV, exp_id: str = EXPERIMENT_ID, commit: str = "HEAD", max_total_mb: float = DEFAULT_MAX_TOTAL_MB, target_htrd_cer_pct: float = DEFAULT_TARGET_HTRD_CER_PCT, target_wild_cer_pct: float = DEFAULT_TARGET_WILD_CER_PCT, description: str | None = None,
) -> dict[str, Any]:
    rows = load_results(tsv_path) if tsv_path.is_file() else []
    frontier = best_by_track(rows).get(TRACK)
    fval, fexp = (float(frontier.primary_val), frontier.exp_id) if frontier is not None else (DEFAULT_FRONTIER_PRINTED_CER_PCT, "EXP-READ-003")
    gr = evaluate_read_v21_gates(report, max_total_mb=max_total_mb, frontier_printed_cer_pct=fval, target_htrd_cer_pct=target_htrd_cer_pct, target_wild_cer_pct=target_wild_cer_pct)
    m = gr["metrics"]
    ccer = m["printed_int8_cer_pct"]
    status = "DISCARD" if ccer is None else decide_keep_or_discard(rows, TRACK, float(ccer), gates_passed=bool(gr["export_gates_passed"]), lower_is_better=True)
    sec = [f"{lbl}={m[k] or 0:.2f}{suf}" for lbl, k, suf in (("ui_cer", "ui_int8_cer_pct", "%"), ("syntest_cer", "syn_int8_cer_pct", "%"), ("bn_htrd_int8", "htrd_int8_cer_pct", "%"), ("wild_cam", "wild_camera_int8_cer_pct", "%"), ("page_ms", "cpu_1t_page_10lines_total_ms", "")) if m[k] is not None]
    tsv_row = {"exp_id": exp_id, "track": TRACK, "commit": commit, "gpu": str(report.get("gpu") or "Tesla T4"), "budget_s": round(float(report.get("elapsed_s") or 0.0), 1), "primary_metric": "printed_int8_cer_pct", "primary_val": round(float(ccer), 2) if ccer is not None else 100.0, "secondary_summary": ";".join(sec) or "read_v21_wild_3stage", "onnx_mb": round(float(m["total_mb"] or 0.0), 2), "status": status, "description": description or READ_PRESETS["exp_read_004"]["description"]}
    return {"status": status, "frontier_exp_id": fexp, "frontier_printed_cer_pct": fval, "candidate_printed_cer_pct": ccer, "delta_vs_frontier_pp": round(float(ccer) - fval, 2) if ccer is not None else None, "gates": gr, "tsv_row": tsv_row}


def _check_tesseract_ben() -> bool:
    try:
        res = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, check=False, timeout=10)
        return res.returncode == 0 and "ben" in {ln.strip() for ln in (res.stdout + "\n" + res.stderr).splitlines()}
    except Exception:
        return False


def ensure_tesseract_ben() -> bool:
    if not _check_tesseract_ben() and shutil.which("apt-get") is not None:
        subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["apt-get", "install", "-y", "-qq", "tesseract-ocr", "tesseract-ocr-ben"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _check_tesseract_ben()


def load_verified_tesseract_fallback(prior_telemetry_path: Path | None = None) -> tuple[dict[str, Any], str]:
    p = prior_telemetry_path or (REPO_ROOT / "results" / "telemetry" / "read_v1.json")
    if p.is_file() and (base := dict(json.loads(p.read_text(encoding="utf-8")).get("tesseract_ben_baseline") or {})):
        return base, f"Preserved verified Tesseract 5 ben baseline from {p.relative_to(REPO_ROOT)} (container lacked tesseract-ocr-ben traineddata)."
    return {}, "Tesseract 5 ben unavailable and no committed prior baseline found."


_PLAN_ARG_KEYS = (
    "num_global_blocks", "max_total_mb", "dropout", "sgm_label_smoothing", "stage1_steps", "stage2_steps", "stage3_steps", "stage1_warmup", "stage2_warmup", "stage3_warmup",
    "stage2_htrd_prob", "stage2_wild_prob", "stage3_htrd_prob", "stage3_wild_prob", "ema_decay", "swa_top_k", "conjunct_boost", "wild_enhanced", "handwriting_aug",
    "view_consistency_weight", "use_full_bn_htrd", "syn_train_cap", "htrd_line_cap", "extra_prose_cap", "num_workers", "max_minutes", "batch_size", "max_w", "train_det",
)


def _plan_kwargs(ea: argparse.Namespace, *, gpu_name: str, revision: str) -> dict[str, Any]:
    return {"gpu_name": gpu_name, "preset": ea.preset, "exp_id": str(ea.exp_id), "revision": revision, **{k: getattr(ea, k) for k in _PLAN_ARG_KEYS}}


def run_dry_run_self_checks(tsv_path: Path = DEFAULT_TSV, args: argparse.Namespace | None = None) -> dict[str, Any]:
    ea = apply_read_preset_to_args(args) if args is not None else apply_read_preset_to_args(build_arg_parser().parse_args([]))
    pc = READ_PRESETS[ea.preset] if ea.preset else READ_PRESETS["exp_read_004"]
    s1, s2, s3, w2, w3 = int(ea.stage1_steps), int(ea.stage2_steps), int(ea.stage3_steps), int(ea.stage2_warmup), int(ea.stage3_warmup)
    s2h, s2w, s3h, s3w = float(ea.stage2_htrd_prob), float(ea.stage2_wild_prob), float(ea.stage3_htrd_prob), float(ea.stage3_wild_prob)
    dry_gpu = "NVIDIA H100 80GB HBM3" if ea.preset == "exp_read_006_h100" else ("NVIDIA A100-SXM4-40GB" if ea.preset == "exp_read_005_a100" else "Tesla T4")
    prov = verify_read_v21_provenance(include_v23_extra=int(ea.extra_prose_cap) > 0)
    plan = build_read_v21_plan(**_plan_kwargs(ea, gpu_name=dry_gpu, revision=str(pc["revision"])))
    w, h = 80, 24
    grid = [[(20, 20, 22) if (6 <= y <= 17 and (x % 9 < 3 or y == 7)) else (248, 246, 242) for x in range(w)] for y in range(h)]
    aug_grid, aug_meta = apply_wild_document_aug(grid, random.Random(20261208), severity="eval_stress", return_meta=True, enhanced=bool(ea.wild_enhanced), right_pad_px=DEFAULT_MIN_WILD_RIGHT_PAD_PX if ea.handwriting_aug else None)
    hw_grid, hw_meta = apply_handwriting_aug(grid, random.Random(20261209), severity="eval_stress", return_meta=True)
    slines = [(grid, "বাংলা ভাষা সুন্দর"), (grid, "বিজ্ঞান ও প্রযুক্তির উন্নতি"), (grid, "নতুন দিন এসেছে"), (grid, "আন্তর্জাতিক সম্মেলন")]
    kept, htrd_sum = filter_aligned_htrd_pages([{"source_id": "htrd_ok", "gt_lines": ["বাংলা ভাষা সুন্দর।", "নতুন দিন এসেছে।"], "bands": [(8, 12, 260, 48), (10, 62, 255, 98)]}, {"source_id": "htrd_shift", "gt_lines": ["এক।", "দুই।", "তিন।"], "bands": [(8, 12, 260, 48), (10, 62, 255, 98)]}])
    s_kept, s_sum = scrub_bn_htrd_records([{"source_id": "76_1", "line_id": "76_1_1", "text": "নতুন বাংলা লেখা।", "image_sha256": "aaa"}, {"source_id": "12_1", "line_id": "12_1_1", "text": "অন্য লাইন।", "image_sha256": "deadbeef"}, {"source_id": "12_2", "line_id": "12_2_1", "text": "মঙ্গলের পথে ।", "image_sha256": "bbb"}, {"source_id": "12_3", "line_id": "12_3_1", "text": "স্বাধীন বাংলা বিজ্ঞান গবেষণা।", "image_sha256": "ccc"}], forbidden_source_ids={"76_1"}, forbidden_sha256={"deadbeef"}, forbidden_texts={"মঙ্গলের পথে।"})
    pf = ParallelReadBatchPrefetcher(total_steps=3, batch_size=4, draw_sample_fn=lambda st, idx, lr: (st, idx, lr.randint(0, 9999)), collate_batch_fn=lambda _s, items: items, seed=20261208, num_workers=max(1, min(4, int(ea.num_workers))), prefetch_batches=2)
    pf_steps = []
    try:
        while (it := pf.next_batch()) is not None:
            pf_steps.append(it[0])
    finally:
        pf.close()
    skw = dict(stage1_steps=s1, stage2_steps=s2, stage3_steps=s3, stage1_warmup=int(ea.stage1_warmup), stage2_warmup=w2, stage3_warmup=w3, stage2_htrd_prob=s2h, stage2_wild_prob=s2w, stage3_htrd_prob=s3h, stage3_wild_prob=s3w)
    s1c, s1e, s2p, s2e, s3p, s3e = (get_curriculum_v21_step_config(idx, **skw) for idx in (0, s1 - 1, s1 + w2 - 1, s1 + s2 - 1, s1 + s2 + w3 - 1, s1 + s2 + s3 - 1))
    swa_hist = [{"step": s1 + s2 + int(s3 * f), "composite_cer": cc, "val_printed_cer": vp, "val_htrd_cer": vh} for f, cc, vp, vh in ((0.22, 4.92, 2.02, 14.5), (0.30, 4.10, 2.60, 13.8), (0.38, 4.72, 2.04, 14.1), (0.46, 4.65, 2.03, 13.9), (0.54, 4.58, 2.02, 13.75), (0.62, 4.52, 2.01, 13.6), (0.70, 4.48, 1.99, 13.45), (0.80, 4.45, 1.98, 13.3), (0.90, 4.42, 1.97, 13.15), (0.98, 4.38, 1.96, 13.0))]
    swa_chosen = select_read_v21_swa_candidates(swa_hist, stage1_steps=s1, stage2_steps=s2, stage3_steps=s3, best_stage1_printed_cer=2.05, top_k=int(ea.swa_top_k))
    is_v23, rec_b = (ea.preset == "exp_read_006_h100"), (5_504_000 if int(ea.num_global_blocks) >= 3 else 4_688_970)
    tot_mb = round((1_505_779 + rec_b) / 1e6, 2)
    mock_pass = {"family": "read_v1", "gpu": dry_gpu, "elapsed_s": 2450.0, "onnx_export": {"ok": True, "det_bytes": 1_505_779, "rec_bytes": rec_b, "total_mb": tot_mb, "conv_integer_nodes": 0, "sgm_nodes": 0}, "cpu_1t_page_10lines_total_ms": 148.5, "delta_cer_int8_vs_fp32_printed": 0.02, "benchmarks_int8": {"ui_screenshots": {"n": 300, "cer_pct": 1.35 if is_v23 else 1.48}, "printed_multifont": {"n": 300, "cer_pct": 1.55 if is_v23 else (1.72 if ea.preset == "exp_read_005_a100" else 1.78)}, "bengali_ocr_synthetic_test": {"n": 400, "cer_pct": 2.75 if is_v23 else 3.10}, "bn_htrd_handwritten": {"n": 221, "cer_pct": 8.90 if is_v23 else (13.20 if ea.preset == "exp_read_005_a100" else 17.40)}, "wild_camera_printed": {"n": 200, "cer_pct": 2.95 if is_v23 else 4.10}}, "tesseract_ben_baseline": {"printed_multifont": {"n": 150, "cer_pct": 13.45}, "bn_htrd_handwritten": {"n": 150, "cer_pct": 73.15}, "wild_camera_printed": {"n": 200, "cer_pct": 38.20}}}
    dkw = dict(tsv_path=tsv_path, exp_id=str(ea.exp_id), max_total_mb=float(ea.max_total_mb), target_htrd_cer_pct=float(pc["target_htrd_cer_pct"]), target_wild_cer_pct=float(pc["target_wild_cer_pct"]), description=pc["description"])
    keep_dec = decide_read_v21_experiment(mock_pass, **dkw)
    mock_bad = copy.deepcopy(mock_pass); mock_bad["benchmarks_int8"]["printed_multifont"]["cer_pct"] = 2.35
    disc_dec = decide_read_v21_experiment(mock_bad, **dkw)
    res = sanitize_json_value({
        "mode": "dry_run", "experiment_id": str(ea.exp_id), "preset": ea.preset, "revision": str(pc["revision"]), "provenance": prov, "plan": plan,
        "wild_aug_self_check": {"enhanced": bool(ea.wild_enhanced), "grid_shape": [len(aug_grid), len(aug_grid[0])], "right_margin_pad_px": aug_meta.get("right_margin_pad_px", 0), "changed_pixels": sum(1 for y in range(h) for x in range(w) if aug_grid[y][x] != grid[y][x]), "ops": aug_meta["ops"], "wild_split_len": len(build_wild_camera_printed_split([(grid, "বাংলা পরীক্ষা")] * 5, n=5, seed=DEFAULT_WILD_SPLIT_SEED))},
        "handwriting_aug_self_check": {"enabled": bool(ea.handwriting_aug), "grid_shape": [len(hw_grid), len(hw_grid[0])], "ops": hw_meta["ops"], "horiz_stretch": hw_meta.get("horiz_stretch"), "cutout_widths": hw_meta.get("cutout_widths", [])},
        "conjunct_oversampling_self_check": {"boost": int(ea.conjunct_boost), "input_lines": len(slines), "conjunct_lines_in_sample": sum(1 for _, t in slines if has_bangla_conjunct(t)), "boosted_2x_lines": len(oversample_conjunct_lines(slines, boost=max(int(ea.conjunct_boost), 2)))},
        "htrd_filter_self_check": {"kept_source_ids": [p["source_id"] for p in kept], "summary": htrd_sum},
        "full_bn_htrd_scrub_self_check": {"enabled": bool(ea.use_full_bn_htrd), "kept_source_ids": [r["source_id"] for r in s_kept], "summary": s_sum},
        "parallel_prefetch_self_check": {"num_workers": int(ea.num_workers), "ordered_steps": pf_steps},
        "curriculum_self_check": {"total_steps": s1 + s2 + s3, "batch_size": int(ea.batch_size), "max_w": int(ea.max_w), "dropout": float(ea.dropout), "sgm_label_smoothing": float(ea.sgm_label_smoothing), "ema_decay": float(ea.ema_decay), "view_consistency_weight": float(ea.view_consistency_weight), "stage1_htrd_prob": s1c["handwritten_prob"], "stage1_wild_prob": s1c["wild_camera_prob"], "stage1_end_lr": round(s1e["lr"], 6), "stage2_peak_lr": round(s2p["lr"], 6), "stage2_htrd_prob": s2p["handwritten_prob"], "stage2_wild_prob": s2p["wild_camera_prob"], "stage2_end_lr": round(s2e["lr"], 6), "stage3_peak_lr": round(s3p["lr"], 6), "stage3_htrd_prob": s3p["handwritten_prob"], "stage3_wild_prob": s3p["wild_camera_prob"], "stage3_end_lr": round(s3e["lr"], 6), "swa_top_k": int(ea.swa_top_k), "swa_selected_steps": [c["step"] for c in swa_chosen], "swa_k5_selected_steps": [c["step"] for c in swa_chosen]},
        "gates_self_check": {"max_total_mb": float(ea.max_total_mb), "pass_case_total_mb": tot_mb, "pass_case_passed": keep_dec["gates"]["passed"], "pass_case_status": keep_dec["status"], "pass_case_htrd_target_met": keep_dec["gates"]["targets"]["htrd_cer_meets_target"], "pass_case_wild_target_met": keep_dec["gates"]["targets"]["wild_camera_meets_target"], "regress_case_passed": disc_dec["gates"]["passed"], "regress_case_status": disc_dec["status"], "frontier_exp_id": keep_dec["frontier_exp_id"], "frontier_printed_cer_pct": keep_dec["frontier_printed_cer_pct"]},
    })
    if args is not None and ea.out_dir != DEFAULT_OUT:
        write_strict_json(Path(ea.out_dir) / "read_dry_run_report.json", res)
    return res


def _load_clean_bangla_sentences(work_dir: Path, *, extra_prose_cap: int = 0) -> tuple[list[str], list[str]]:
    from huggingface_hub import snapshot_download
    tlit_dir = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "tlit")))
    vash_dir = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vash")))
    tr_s, te_s = [], []
    for fname, dst in (("BanglaTLit_train.csv", tr_s), ("BanglaTLiT_test.csv", te_s)):
        with (tlit_dir / fname).open(encoding="utf-8", errors="replace") as fh:
            dst.extend(t for row in csv.DictReader(fh) if 6 <= len(t := normalize_ocr_nfc(row.get("text_bengali", ""))) <= 68)
    for sp, dst in (("train", tr_s), ("test", te_s)):
        dst.extend(t for ln in (vash_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip() and 6 <= len(t := normalize_ocr_nfc(json.loads(ln).get("standard_bangla", ""))) <= 68)
    te_set = set(te_s)
    te_canon = {c for s in te_set if len(c := normalize_htrd_scrub_text(s)) >= 6}
    extra_prose: list[str] = []
    if int(extra_prose_cap) > 0:
        from huggingface_hub import hf_hub_download
        import pyarrow as pa, pyarrow.parquet as pq
        bl_p, blocked_hashes = REPO_ROOT / "eval" / "frozen_blocklist.json", set()
        if bl_p.is_file():
            try:
                blocked_hashes = {str(h) for h in (json.loads(bl_p.read_text(encoding="utf-8")).get("hashes") or [])}
            except Exception:
                pass
        per_src = max(1, int(extra_prose_cap) // 2)
        for repo_id, col_pref, sub_dir in (("mehedihasanbijoy/BanglaPRCorpus", ("target", "source"), "hf_banglapr"), ("nahid-hub/BanglaGEC", ("Correct", "correct"), "hf_banglagec")):
            try:
                assert_registered_source(repo_id)
                pq_p = Path(hf_hub_download(repo_id, "default/train/0000.parquet", repo_type="dataset", revision="refs/convert/parquet", local_dir=str(work_dir / sub_dir)))
                sc = pq.read_schema(pq_p)
                tcol = next((c for c in col_pref if c in sc.names), sc.names[-1])
                tbl, added = pq.read_table(pq_p, columns=[tcol]), 0
                for raw in tbl.column(tcol).to_pylist():
                    t = normalize_ocr_nfc(str(raw or ""))
                    if not (8 <= len(t) <= 78) or t in te_set or (len(c := normalize_htrd_scrub_text(t)) >= 6 and c in te_canon):
                        continue
                    if blocked_hashes and hashlib.sha256(t.encode("utf-8")).hexdigest() in blocked_hashes:
                        continue
                    extra_prose.append(t); added += 1
                    if added >= per_src:
                        break
                del tbl; pa.default_memory_pool().release_unused()
            except Exception as exc:
                print(f"[read-v23] Extra prose source {repo_id} skipped: {exc}", flush=True)
    tr_clean = list(dict.fromkeys(s for s in tr_s if s not in te_set))
    if extra_prose:
        seen_tr = set(tr_clean)
        tr_clean.extend(s for s in dict.fromkeys(extra_prose) if s not in seen_tr)
    return tr_clean[: 60000 + max(0, int(extra_prose_cap))], list(dict.fromkeys(te_s))[:2000]


def _extract_aligned_page_lines(img: Any, raw_label: str, raw_tf: Any, source_id: str, *, max_band_delta: int = 0, min_aspect_ratio: float = 1.5, max_height_cv: float = 0.35, max_height_ratio: float = 2.6) -> tuple[list[tuple[Any, str]], dict[str, Any]]:
    import numpy as np
    from PIL import Image
    if not (2 <= len(lines_txt := [t for ln in str(raw_label or "").splitlines() if (t := normalize_ocr_nfc(ln))]) <= 32):
        return [], {"kept": False, "reason": "invalid_gt_line_count"}
    work = img.convert("RGB")
    try:
        tf = json.loads(raw_tf) if isinstance(raw_tf, str) and raw_tf.startswith("{") else (raw_tf if isinstance(raw_tf, dict) else {})
        if abs(ang := float(tf.get("angle_degrees", 0.0))) > 0.05:
            work = work.rotate(-ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=_border_median_rgb(work))
        if (bpx := max(0, int(tf.get("border_px", 0)))) > 0 and work.width > 2 * bpx + 40 and work.height > 2 * bpx + 40:
            work = work.crop((bpx, bpx, work.width - bpx, work.height - bpx))
    except Exception:
        pass
    gray = np.asarray(work.convert("L"), dtype=np.float32)
    bg_med = float(np.percentile(gray, 88))
    ink_thr = bg_med - max(18.0, (bg_med - float(np.percentile(gray, 5))) * 0.35)
    det = detect_valley_bands_from_profile((gray < ink_thr).mean(axis=1).tolist(), target_lines=len(lines_txt), min_band_height=12, pad_px=5, max_band_delta=max_band_delta)
    if not det["matched"]:
        return [], {"kept": False, "reason": "band_count_mismatch"}
    pboxes, rboxes = [], []
    for (sy0, sy1), (ry0, ry1) in zip(det["bands"], det["raw_bands"]):
        xnz = np.where((gray[sy0:sy1] < ink_thr).mean(axis=0) > 0.01)[0]
        x0, x1 = (max(0, int(xnz[0]) - 10), min(work.width, int(xnz[-1]) + 10)) if len(xnz) else (0, work.width)
        pboxes.append((x0, sy0, x1, sy1)); rboxes.append((x0, ry0, x1, ry1))
    kept_pages, summary = filter_aligned_htrd_pages([{"source_id": source_id, "gt_lines": lines_txt, "bands": pboxes, "raw_bands": rboxes, "page_width": work.width, "page_height": work.height}], max_band_delta=max_band_delta, min_aspect_ratio=min_aspect_ratio, max_height_cv=max_height_cv, max_height_ratio=max_height_ratio)
    if not kept_pages:
        return [], {"kept": False, "reason": next(iter(summary["rejection_reasons"].keys()), "rejected")}
    pairs = [(c, it["text"]) for it in kept_pages[0]["aligned_pairs"] if (c := work.crop(it["box"])).width >= 24 and c.height >= 14]
    return pairs, {"kept": bool(pairs), "reason": "kept" if pairs else "empty_crops", "height_cv": kept_pages[0]["height_cv"], "min_aspect_ratio": kept_pages[0]["min_aspect_ratio"]}


def _load_real_ocr_datasets_v2(*, syn_train_cap: int = DEFAULT_SYN_TRAIN_CAP, syn_test_cap: int = DEFAULT_SYN_TEST_CAP, htrd_line_cap: int = DEFAULT_HTRD_LINE_CAP, bong_line_cap: int = DEFAULT_BONG_LINE_CAP, use_full_bn_htrd: bool = False, work_dir: Path | None = None) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    import pyarrow as pa, pyarrow.parquet as pq
    _raw_b = lambda c: bytes(c["bytes"]) if isinstance(c, dict) and c.get("bytes") else (bytes(c) if isinstance(c, (bytes, bytearray)) else None)
    _dec = lambda c: Image.open(io.BytesIO(rb)).convert("RGB") if (rb := _raw_b(c)) else None
    def _read_syn(split: str, limit: int) -> list[tuple[Any, str]]:
        out, tbl = [], pq.read_table(Path(hf_hub_download("rifathridoy/bengali-ocr-synthetic", f"data/{split}-00000-of-00001.parquet", repo_type="dataset")), columns=["image", "text"])
        for ic, txt in zip(tbl.column("image").to_pylist(), tbl.column("text").to_pylist()):
            if 2 <= len(t := normalize_ocr_nfc(str(txt or ""))) <= 80 and (im := _dec(ic)) is not None and im.width >= 16 and im.height >= 12:
                out.append((im, t))
                if len(out) >= limit:
                    break
        del tbl; pa.default_memory_pool().release_unused()
        return out
    syn_tr, syn_te_all = _read_syn("train", syn_train_cap), _read_syn("test", syn_test_cap)
    syn_te, syn_va = syn_te_all[:400], (syn_te_all[400:600] if len(syn_te_all) > 400 else syn_te_all[-80:])
    held_syn = {t for _, t in syn_te + syn_va}
    syn_tr = [(im, t) for im, t in syn_tr if t not in held_syn]
    rfiles = sorted(f for f in HfApi().list_repo_files("Reza2kn/bangla-ocr-double-benchmark", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    all_htrd_files = [f for f in rfiles if "bn_htrd-" in f]
    def _read_double(files: list[str], cap: int, tag: str, *, collect_scrub: bool = False, all_scrub_files: list[str] | None = None):
        tr, va, te, tot, ps, pk, reasons, ssids, sshas, stxts, scanned = [], [], [], 0, 0, 0, Counter(), set(), set(), set(), set()
        for rel in files:
            if tot >= cap:
                break
            scanned.add(rel)
            tbl = pq.read_table(Path(hf_hub_download("Reza2kn/bangla-ocr-double-benchmark", rel, repo_type="dataset")), columns=["image", "label", "source_id", "transform"])
            for ic, lbl, sid, tf_r in zip(tbl.column("image").to_pylist(), tbl.column("label").to_pylist(), tbl.column("source_id").to_pylist(), tbl.column("transform").to_pylist()):
                ps += 1; sid_c, raw_b = str(sid or "").strip(), _raw_b(ic)
                if collect_scrub:
                    if sid_c:
                        ssids.add(sid_c)
                    if raw_b:
                        sshas.add(hashlib.sha256(raw_b).hexdigest())
                    stxts.update(nl for rln in str(lbl or "").splitlines() if (nl := normalize_ocr_nfc(rln)))
                if (im := _dec(ic)) is None or im.width < 32 or im.height < 24:
                    reasons["image_too_small"] += 1; continue
                pairs, info = _extract_aligned_page_lines(im, str(lbl or ""), tf_r, sid_c or f"{tag}_{ps}")
                if not info["kept"] or not pairs:
                    reasons[str(info["reason"])] += 1; continue
                pk += 1
                b = int(hashlib.sha256(str(sid or str(lbl or "")[:32]).encode("utf-8")).hexdigest()[:8], 16) % 100
                (te if b < 15 else (va if b < 25 else tr)).extend(pairs)
                if collect_scrub:
                    for ci, ct in pairs:
                        sshas.add(f"rgb:{ci.width}x{ci.height}:{hashlib.sha256(ci.tobytes()).hexdigest()}"); stxts.add(normalize_ocr_nfc(ct))
                if (tot := tot + len(pairs)) >= cap:
                    break
            del tbl; pa.default_memory_pool().release_unused()
        if collect_scrub and all_scrub_files:
            for rel in all_scrub_files:
                if rel in scanned:
                    continue
                try:
                    tbl = pq.read_table(Path(hf_hub_download("Reza2kn/bangla-ocr-double-benchmark", rel, repo_type="dataset")), columns=["label", "source_id"])
                    for lbl, sid in zip(tbl.column("label").to_pylist(), tbl.column("source_id").to_pylist()):
                        if (sc := str(sid or "").strip()):
                            ssids.add(sc)
                        stxts.update(nl for rln in str(lbl or "").splitlines() if (nl := normalize_ocr_nfc(rln)))
                    del tbl; pa.default_memory_pool().release_unused()
                except Exception:
                    continue
        te_t = {t for _, t in te}
        va = [(im, t) for im, t in va if t not in te_t]
        held_t = te_t | {t for _, t in va}
        tr = [(im, t) for im, t in tr if t not in held_t]
        summary: dict[str, Any] = {"total_pages": ps, "kept_pages": pk, "rejected_pages": ps - pk, "keep_rate_pct": round(100.0 * pk / max(ps, 1), 2), "kept_lines": len(tr) + len(va) + len(te), "train_lines": len(tr), "val_lines": len(va), "test_lines": len(te), "rejection_reasons": dict(sorted(reasons.items()))}
        if collect_scrub:
            summary.update({"_scrub_source_ids": ssids, "_scrub_sha256": sshas, "_scrub_texts": stxts | held_t})
        return tr, va, te, summary
    htrd_tr, htrd_va, htrd_te, htrd_sum = _read_double(all_htrd_files[:36], min(htrd_line_cap, 4500) if use_full_bn_htrd else htrd_line_cap, "htrd", collect_scrub=bool(use_full_bn_htrd), all_scrub_files=all_htrd_files if use_full_bn_htrd else None)
    bong_tr, bong_va, bong_te, bong_sum = _read_double([f for f in rfiles if "bongabdo-" in f][:12], bong_line_cap, "bong")
    htrd_full_sum, htrd_src = None, "reza2kn_valley_filtered"
    if use_full_bn_htrd:
        full_pairs, full_sum = download_and_load_full_bn_htrd(work_dir or DEFAULT_WORK, forbidden_source_ids=htrd_sum.pop("_scrub_source_ids", set()), forbidden_sha256=htrd_sum.pop("_scrub_sha256", set()), forbidden_texts=htrd_sum.pop("_scrub_texts", set()), max_lines=htrd_line_cap)
        htrd_full_sum = full_sum
        htrd_tr, htrd_src = (full_pairs, "mendeley_bn_htrd_v4_gt_boxed") if (full_pairs and int(full_sum.get("leakage_violations", 1)) == 0) else (htrd_tr, "reza2kn_valley_fallback")
    return {"syn_train": syn_tr, "syn_val": syn_va, "syn_test": syn_te, "htrd_train": htrd_tr, "htrd_val": htrd_va, "htrd_test": htrd_te, "bong_train": bong_tr, "bong_val": bong_va, "bong_test": bong_te, "htrd_source": htrd_src, "htrd_filter_summary": htrd_sum, "htrd_full_summary": htrd_full_sum, "bong_filter_summary": bong_sum}


def _atomic_save_pt(payload: dict[str, Any], target: Path) -> None:
    atomic_save_checkpoint(target, payload)


def _img_to_chw_and_pad(im: Any, w: int):
    import numpy as np
    chw = np.transpose((np.asarray(im.convert("RGB").resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5, (2, 0, 1))
    return chw, np.median(chw[:, :, -3:], axis=(1, 2))


def _pack_chw_median(arrs: list[Any], pads: list[Any], max_bw: int):
    import numpy as np
    x = np.empty((len(arrs), 3, 48, max_bw), dtype=np.float32)
    for i, (a, pc) in enumerate(zip(arrs, pads)):
        x[i] = pc[:, None, None]; x[i, :, :, : a.shape[2]] = a
    return x


def _collate_border_median(pairs: list[tuple[Any, str]], max_w: int, device: Any):
    import torch
    from shobdo_read.train_rec import encode_ocr_target
    arrs, pads, tgts, tlens, max_bw = [], [], [], [], 32
    for img, txt in pairs:
        if not (ids := encode_ocr_target(txt)):
            continue
        im = img.convert("RGB")
        w = min(max_w, ((max(max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1)))))), (len(ids) + 2) * 4) + 3) // 4) * 4)
        ids = ids[: max(1, w // 4 - 1)] if w // 4 <= len(ids) else ids
        chw, pc = _img_to_chw_and_pad(im, w)
        arrs.append(chw); pads.append(pc); tgts.append(ids); tlens.append(len(ids)); max_bw = max(max_bw, w)
    if not arrs:
        return None
    return torch.from_numpy(_pack_chw_median(arrs, pads, max_bw)).to(device), torch.tensor([t for s in tgts for t in s], dtype=torch.long, device=device), torch.tensor(tlens, dtype=torch.long, device=device), tgts


def _compute_sgm_ce_loss(sgm_logits: Any, tgts: list[list[int]], device: Any, *, label_smoothing: float = 0.0):
    import torch, torch.nn.functional as F
    if (max_k := min(int(sgm_logits.shape[1]), max((len(s) for s in tgts), default=0))) <= 0:
        return sgm_logits.sum() * 0.0
    tgt_mat = torch.full((len(tgts), max_k), -100, dtype=torch.long, device=device)
    for bi, seq in enumerate(tgts):
        if (k := min(len(seq), max_k)) > 0:
            tgt_mat[bi, :k] = torch.tensor(seq[:k], dtype=torch.long, device=device)
    return F.cross_entropy(sgm_logits[:, :max_k, :].float().reshape(-1, int(sgm_logits.shape[-1])), tgt_mat.reshape(-1), ignore_index=-100, label_smoothing=float(label_smoothing))


def _refresh_batchnorm_stats(model: Any, sample_batch_fn: Callable[[], Any], device: Any, *, num_batches: int = 32, amp_dtype: Any = None) -> None:
    import torch
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats(); m.momentum = None
    model.train()
    with torch.inference_mode():
        for _ in range(num_batches):
            if (batch := sample_batch_fn()) is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    model(batch[0], return_sgm=False)
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.momentum = 0.1
    model.eval()


def _audit_onnx_graph(onnx_path: Path) -> dict[str, Any]:
    import onnx
    g = onnx.load(str(onnx_path)); onnx.checker.check_model(g)
    sgm_hits = [n.name or n.op_type for n in g.graph.node if any("sgm" in str(x).lower() for x in (n.name, n.op_type, *n.input, *n.output))] + [i.name for i in g.graph.initializer if "sgm" in str(i.name).lower()]
    return {"bytes": onnx_path.stat().st_size, "nodes": len(g.graph.node), "conv_integer_nodes": sum(1 for n in g.graph.node if n.op_type == "ConvInteger"), "sgm_nodes": len(sgm_hits), "sgm_leaked": sgm_hits[:5], "node_names": [n.name for n in g.graph.node]}


def _export_read_v2_onnx(*, det_model: Any | None, reuse_det_onnx: Path | None, rec_model: Any, exp_dir: Path, opset: int = 17) -> dict[str, Any]:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from shobdo_read.export import export_read_onnx
    exp_dir.mkdir(parents=True, exist_ok=True)
    det_onnx, rec_onnx = exp_dir / "shobdo-read-det-int8.onnx", exp_dir / "shobdo-read-rec-int8.onnx"
    rec_export = copy.deepcopy(rec_model).cpu().eval().strip_sgm_for_export()
    if det_model is not None:
        export_read_onnx(det_model, rec_export, exp_dir, opset=opset)
    else:
        if reuse_det_onnx is None or not reuse_det_onnx.is_file():
            raise FileNotFoundError(f"Expected reusable detector ONNX at {reuse_det_onnx}")
        shutil.copy2(reuse_det_onnx, det_onnx); rec_fp32 = exp_dir / "rec_fp32.onnx"
        with torch.no_grad():
            torch.onnx.export(rec_export, torch.zeros(1, 3, 48, 160), str(rec_fp32), input_names=["line_img"], output_names=["log_probs"], dynamic_axes={"line_img": {3: "w"}, "log_probs": {1: "t"}}, opset_version=opset, dynamo=False)
        quantize_dynamic(str(rec_fp32), str(rec_onnx), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul"])
        rec_fp32.unlink(missing_ok=True)
    da, ra = _audit_onnx_graph(det_onnx), _audit_onnx_graph(rec_onnx)
    base = validate_read_export_bundle(det_bytes=da["bytes"], rec_bytes=ra["bytes"], rec_node_names=ra["node_names"])
    if da["conv_integer_nodes"] > 0 or ra["conv_integer_nodes"] > 0:
        raise ValueError(f"Disallowed ConvInteger ops: det={da['conv_integer_nodes']} rec={ra['conv_integer_nodes']}")
    if ra["sgm_nodes"] > 0:
        raise ValueError(f"Training-only SGM nodes leaked: {ra['sgm_leaked']}")
    return {**base, "det_conv_integer_nodes": da["conv_integer_nodes"], "rec_conv_integer_nodes": ra["conv_integer_nodes"], "conv_integer_nodes": da["conv_integer_nodes"] + ra["conv_integer_nodes"], "sgm_nodes": ra["sgm_nodes"], "det_nodes": da["nodes"], "rec_nodes": ra["nodes"]}


def _eval_onnx_rec(onnx_path: Path, samples: list[tuple[Any, str]], max_w: int = 480) -> dict[str, Any]:
    import numpy as np
    from shobdo_read.train_rec import cer_edit_distance
    from shobdo_read.vocab import ctc_decode_with_conf
    sess, tot_err, tot_chars, exact, wall_s, examples = ort_cpu_session(onnx_path), 0, 0, 0, 0.0, []
    for img, ref in samples:
        im = img.convert("RGB")
        w = ((max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1)))))) + 3) // 4) * 4
        x = np.transpose((np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5, (2, 0, 1))[None].astype(np.float32)
        t0 = time.perf_counter(); lp = sess.run(None, {"line_img": x})[0][0]; wall_s += time.perf_counter() - t0
        hyp, conf = ctc_decode_with_conf(list(zip(lp.argmax(axis=-1).tolist(), np.exp(lp.max(axis=-1)).tolist())))
        e, n = cer_edit_distance(ref, hyp); tot_err += e; tot_chars += max(n, 1); exact += int(normalize_ocr_nfc(ref) == normalize_ocr_nfc(hyp))
        if len(examples) < 6:
            examples.append({"ref": normalize_ocr_nfc(ref), "hyp": hyp, "conf": conf})
    return {"n": len(samples), "cer_pct": round(100.0 * tot_err / max(tot_chars, 1), 2), "exact_pct": round(100.0 * exact / max(len(samples), 1), 2), "ms_per_line_1t": round(1000.0 * wall_s / max(len(samples), 1), 2), "examples": examples}


def _eval_tesseract_baseline(samples: list[tuple[Any, str]], work_dir: Path) -> dict[str, Any]:
    from shobdo_read.train_rec import cer_edit_distance
    tot_err = tot_chars = exact = 0
    wall_s, tmp_p = 0.0, work_dir / "_tess_line.png"
    for img, ref in samples:
        img.convert("RGB").save(tmp_p); t0 = time.perf_counter()
        res = subprocess.run(["tesseract", str(tmp_p), "stdout", "-l", "ben", "--psm", "7"], capture_output=True, text=True)
        wall_s += time.perf_counter() - t0
        hyp = normalize_ocr_nfc(res.stdout.strip().replace("\n", " "))
        e, n = cer_edit_distance(ref, hyp); tot_err += e; tot_chars += max(n, 1); exact += int(normalize_ocr_nfc(ref) == hyp)
    tmp_p.unlink(missing_ok=True)
    return {"n": len(samples), "cer_pct": round(100.0 * tot_err / max(tot_chars, 1), 2), "exact_pct": round(100.0 * exact / max(len(samples), 1), 2), "ms_per_line": round(1000.0 * wall_s / max(len(samples), 1), 2)}


def _average_swa_checkpoints(swa_ckpts: Sequence[Path]) -> dict[str, Any]:
    import torch
    avg_sd: dict[str, Any] = {}
    for idx_c, cp in enumerate(swa_ckpts):
        sd_i = torch.load(cp, map_location="cpu", weights_only=True)["model"]
        if idx_c == 0:
            avg_sd = {k: v.float().clone() if v.is_floating_point() else v.clone() for k, v in sd_i.items()}
        else:
            for k, v in sd_i.items():
                if v.is_floating_point():
                    avg_sd[k].add_(v.float())
    for v in avg_sd.values():
        if v.is_floating_point():
            v.div_(float(len(swa_ckpts)))
    return avg_sd


def _measure_det_onnx_ms(det_onnx: Path) -> float:
    import numpy as np
    s_det, det_in, times = ort_cpu_session(det_onnx), np.zeros((1, 3, 512, 512), dtype=np.float32), []
    for _ in range(3):
        s_det.run(None, {"image": det_in})
    for _ in range(7):
        t0 = time.perf_counter(); s_det.run(None, {"image": det_in}); times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(statistics.median(times)), 2)


def _append_read_ledger_row(decision: Mapping[str, Any], tsv_path: Path) -> None:
    r = decision["tsv_row"]
    append_experiment(ExperimentRow(exp_id=r["exp_id"], track=r["track"], commit=r["commit"], gpu=r["gpu"], budget_s=float(r["budget_s"]), primary_metric=r["primary_metric"], primary_val=float(r["primary_val"]), secondary_summary=r["secondary_summary"], onnx_mb=float(r["onnx_mb"]), status=r["status"], description=r["description"]), tsv_path=tsv_path)


def train_svtr_curriculum_v21(
    *, tr_texts: list[str], fonts: list[Path], syn_train: list[tuple[Any, str]], bong_train: list[tuple[Any, str]], htrd_train: list[tuple[Any, str]],
    val_ui: list[tuple[Any, str]], val_printed: list[tuple[Any, str]], val_wild: list[tuple[Any, str]], val_syn: list[tuple[Any, str]], val_htrd: list[tuple[Any, str]],
    out_dir: Path, num_global_blocks: int = DEFAULT_NUM_GLOBAL_BLOCKS, dropout: float = 0.0, sgm_label_smoothing: float = 0.0,
    stage1_steps: int = DEFAULT_STAGE1_STEPS, stage2_steps: int = DEFAULT_STAGE2_STEPS, stage3_steps: int = DEFAULT_STAGE3_STEPS,
    stage1_warmup: int = DEFAULT_STAGE1_WARMUP, stage2_warmup: int = DEFAULT_STAGE2_WARMUP, stage3_warmup: int = DEFAULT_STAGE3_WARMUP,
    stage2_htrd_prob: float = DEFAULT_STAGE2_HTRD_PROB, stage2_wild_prob: float = DEFAULT_STAGE2_WILD_PROB,
    stage3_htrd_prob: float = DEFAULT_STAGE3_HTRD_PROB, stage3_wild_prob: float = DEFAULT_STAGE3_WILD_PROB,
    batch_size: int = 32, sgm_weight: float = DEFAULT_SGM_WEIGHT, ema_decay: float = DEFAULT_EMA_DECAY, swa_top_k: int = DEFAULT_SWA_TOP_K,
    conjunct_boost: int = 1, wild_enhanced: bool = False, handwriting_aug: bool = False, view_consistency_weight: float = 0.0,
    num_workers: int = 1, max_w: int = 480, seed: int = 20261208, device: str = "cuda", init_ckpt: Path | None = None, max_minutes: float = 45.0,
) -> tuple[Any, dict[str, Any]]:
    import torch, torch.nn.functional as F
    from shobdo_read.rec_model import SVTRLCNetRec
    from shobdo_read.synth import render_bangla_line_pil
    from shobdo_read.train_rec import encode_ocr_target, evaluate_rec_samples

    stop_flag = {"hit": False}
    signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("hit", True))
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else (torch.float16 if dev.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dtype == torch.float16))
    torch.manual_seed(seed)
    rng, cfg = random.Random(seed), ReadConfig()
    model = SVTRLCNetRec(cfg, with_sgm=True, num_global_blocks=num_global_blocks, dropout=dropout, sgm_label_smoothing=sgm_label_smoothing).to(dev)
    if init_ckpt is not None and init_ckpt.is_file():
        sd = torch.load(init_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd.get("model", sd), strict=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_steps, s12_steps, t0 = int(stage1_steps) + int(stage2_steps) + int(stage3_steps), int(stage1_steps) + int(stage2_steps), time.time()
    deadline = t0 + max_minutes * 60.0 if max_minutes > 0 else math.inf
    htrd_before, htrd_conj_cnt = len(htrd_train), sum(1 for row in htrd_train if has_bangla_conjunct(_extract_conjunct_row_text(row)))
    eff_tr_texts = oversample_conjunct_lines(tr_texts, boost=conjunct_boost) if conjunct_boost > 1 else tr_texts
    eff_htrd_train = oversample_conjunct_lines(htrd_train, boost=conjunct_boost) if conjunct_boost > 1 else htrd_train
    has_bong, has_htrd, has_syn = bool(bong_train), bool(eff_htrd_train), bool(syn_train)
    eff_min_rpad = DEFAULT_MIN_WILD_RIGHT_PAD_PX if (handwriting_aug or wild_enhanced) else -2
    vc_weight, vc_cap, eff_workers = float(view_consistency_weight), min(16, max(4, int(batch_size) // 4)), max(1, int(num_workers))
    sched_kw = dict(stage1_steps=stage1_steps, stage2_steps=stage2_steps, stage3_steps=stage3_steps, stage1_warmup=stage1_warmup, stage2_warmup=stage2_warmup, stage3_warmup=stage3_warmup, stage2_htrd_prob=stage2_htrd_prob, stage2_wild_prob=stage2_wild_prob, stage3_htrd_prob=stage3_htrd_prob, stage3_wild_prob=stage3_wild_prob, has_bongabdo=has_bong, has_htrd=has_htrd)

    def _draw_one(step_idx: int, sample_idx: int = 0, local_rng: random.Random | None = None) -> tuple[Any, str, Any | None]:
        rr = local_rng if local_rng is not None else rng
        dom = sample_curriculum_v21_domain(step_idx, rr, **sched_kw)
        if dom == "ui_clean":
            return (*render_bangla_line_pil(eff_tr_texts[rr.randrange(len(eff_tr_texts))], rr.choice(fonts), rr, target_h=48, max_w=max_w, augment=False), None)
        if dom == "printed_wild":
            im_raw, norm_t = render_bangla_line_pil(eff_tr_texts[rr.randrange(len(eff_tr_texts))], rr.choice(fonts), rr, target_h=48, max_w=max_w, augment=True)
            if vc_weight > 0.0 and step_idx >= stage1_steps:
                im_c = _pad_pil_right(im_raw.convert("RGB"), _border_median_rgb(im_raw), DEFAULT_MIN_WILD_RIGHT_PAD_PX)
                return apply_wild_document_aug(im_c, rr, severity="train", enhanced=wild_enhanced, right_pad_px=0), norm_t, im_c
            return apply_wild_document_aug(im_raw, rr, severity="train", enhanced=wild_enhanced), norm_t, None
        if dom == "syn_real" and has_syn:
            im, txt = syn_train[rr.randrange(len(syn_train))]
            return (apply_wild_document_aug(im, rr, severity="train", enhanced=wild_enhanced) if step_idx >= stage1_steps and rr.random() < 0.30 else augment_line_border_median(im, rr, min_right_pad=eff_min_rpad)), txt, None
        if dom == "bongabdo" and has_bong:
            im, txt = bong_train[rr.randrange(len(bong_train))]
            return augment_line_border_median(im, rr, min_right_pad=eff_min_rpad), txt, None
        if dom == "bn_htrd" and has_htrd:
            im, txt = eff_htrd_train[rr.randrange(len(eff_htrd_train))]
            if handwriting_aug:
                rhw = rr.random()
                return (apply_handwriting_aug(im, rr, severity="train") if rhw < 0.65 else (apply_wild_document_aug(im, rr, severity="train", enhanced=wild_enhanced) if rhw < 0.85 else augment_line_border_median(im, rr, is_handwritten=True, min_right_pad=DEFAULT_MIN_WILD_RIGHT_PAD_PX))), txt, None
            return (apply_wild_document_aug(im, rr, severity="train", enhanced=wild_enhanced) if rr.random() < 0.25 else augment_line_border_median(im, rr, is_handwritten=True, min_right_pad=eff_min_rpad)), txt, None
        im, norm_t = render_bangla_line_pil(eff_tr_texts[rr.randrange(len(eff_tr_texts))], rr.choice(fonts), rr, target_h=48, max_w=max_w, augment=True)
        return augment_line_border_median(im, rr, min_right_pad=eff_min_rpad), norm_t, None

    def _collate_cpu_batch(step_idx: int, drawn: list[tuple[Any, str, Any | None]]):
        arrs, pads, tgts, tlens, c_arrs, c_pads, vc_idx, max_bw = [], [], [], [], [], [], [], 32
        want_vc = vc_weight > 0.0 and step_idx >= stage1_steps
        for img, txt, clean_im in drawn:
            if not (ids := encode_ocr_target(txt)):
                continue
            im = img.convert("RGB")
            w = min(max_w, ((max(max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1)))))), (len(ids) + 2) * 4) + 3) // 4) * 4)
            ids = ids[: max(1, w // 4 - 1)] if w // 4 <= len(ids) else ids
            chw, pc = _img_to_chw_and_pad(im, w)
            ib = len(arrs); arrs.append(chw); pads.append(pc); tgts.append(ids); tlens.append(len(ids)); max_bw = max(max_bw, w)
            if want_vc and clean_im is not None and len(vc_idx) < vc_cap:
                cchw, cpc = _img_to_chw_and_pad(clean_im, w)
                c_arrs.append(cchw); c_pads.append(cpc); vc_idx.append(ib)
        if not arrs:
            return None
        xb_clean = torch.from_numpy(_pack_chw_median(c_arrs, c_pads, max_bw)) if len(c_arrs) >= 2 else None
        if xb_clean is None:
            vc_idx = []
        return torch.from_numpy(_pack_chw_median(arrs, pads, max_bw)), torch.tensor([t for s in tgts for t in s], dtype=torch.long), torch.tensor(tlens, dtype=torch.long), tgts, xb_clean, vc_idx

    def _eval_val(m: Any) -> dict[str, float]:
        r_ui = evaluate_rec_samples(m, val_ui, dev, max_w=max_w)["cer_pct"] if val_ui else 0.0
        r_pr = evaluate_rec_samples(m, val_printed, dev, max_w=max_w)["cer_pct"] if val_printed else 0.0
        r_wi = evaluate_rec_samples(m, val_wild, dev, max_w=max_w)["cer_pct"] if val_wild else r_pr
        r_sy = evaluate_rec_samples(m, val_syn, dev, max_w=max_w)["cer_pct"] if val_syn else 0.0
        r_ht = evaluate_rec_samples(m, val_htrd, dev, max_w=max_w)["cer_pct"] if val_htrd else 0.0
        comp = (0.35 * r_pr + 0.15 * r_ui + 0.15 * r_sy + 0.15 * r_wi + 0.20 * r_ht) if val_htrd else (0.45 * r_pr + 0.20 * r_ui + 0.15 * r_sy + 0.20 * r_wi)
        return {"val_ui_cer": round(r_ui, 2), "val_printed_cer": round(r_pr, 2), "val_wild_cer": round(r_wi, 2), "val_syn_cer": round(r_sy, 2), "val_htrd_cer": round(r_ht, 2), "clean_composite_cer": round(0.50 * r_pr + 0.25 * r_ui + 0.25 * r_sy, 3), "composite_cer": round(comp, 3)}

    opt = torch.optim.AdamW(model.parameters(), lr=DEFAULT_STAGE1_LR, weight_decay=1e-4)
    losses, vc_kl_steps, ema_state, ema_updates, stage3_history, inited_stages = [], 0, None, 0, [], set()
    s1_best_clean = s1_best_print = s2_best_comp = s3_best_comp = 1e9
    s1_ckpt, s2_ckpt, s3_ckpt = out_dir / "rec_s1_best.pt", out_dir / "rec_s2_best.pt", out_dir / "rec_s3_best.pt"
    s3_eval_slots, nb = max(10, int(swa_top_k) + 4), (dev.type == "cuda")
    prefetcher = ParallelReadBatchPrefetcher(total_steps=total_steps, batch_size=batch_size, draw_sample_fn=_draw_one, collate_batch_fn=_collate_cpu_batch, seed=seed, num_workers=eff_workers, prefetch_batches=4) if eff_workers > 1 else None
    model.train()
    try:
        for step in range(total_steps):
            if stop_flag["hit"] or time.time() >= deadline:
                break
            for boundary, prev_ckpt, pk_lr in ((stage1_steps, s1_ckpt, DEFAULT_STAGE2_LR), (s12_steps, s2_ckpt, DEFAULT_STAGE3_LR)):
                if step == boundary and boundary not in inited_stages:
                    inited_stages.add(boundary)
                    if prev_ckpt.is_file():
                        model.load_state_dict(torch.load(prev_ckpt, map_location="cpu", weights_only=True)["model"])
                    opt = torch.optim.AdamW(model.parameters(), lr=pk_lr, weight_decay=1e-4)
                    ema_state, ema_updates = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}, 0
                    model.train()
            scfg = get_curriculum_v21_step_config(step, **sched_kw)
            opt.param_groups[0]["lr"] = scfg["lr"]
            if prefetcher is not None:
                if (fetched := prefetcher.next_batch()) is None:
                    break
                collated = fetched[1]
            else:
                collated = _collate_cpu_batch(step, [_draw_one(step, idx) for idx in range(batch_size)])
            if collated is None:
                continue
            xb_c, ft_c, tl_c, tgts, xbc_c, vc_idx = collated
            xb, ft, tl = xb_c.to(dev, non_blocking=nb), ft_c.to(dev, non_blocking=nb), tl_c.to(dev, non_blocking=nb)
            xb_clean = xbc_c.to(dev, non_blocking=nb) if xbc_c is not None else None
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                lp, sgm = model(xb, return_sgm=True, sgm_len=max((len(s) for s in tgts), default=1))
                in_lens = torch.full((xb.shape[0],), lp.shape[1], dtype=torch.long, device=dev)
                loss = F.ctc_loss(lp.float().transpose(0, 1), ft, in_lens, tl, blank=0, zero_infinity=True) + float(sgm_weight) * _compute_sgm_ce_loss(sgm, tgts, dev, label_smoothing=sgm_label_smoothing)
                if vc_weight > 0.0 and scfg["stage"] >= 2 and xb_clean is not None and len(vc_idx) >= 2:
                    with torch.no_grad():
                        lp_clean = model(xb_clean, return_sgm=False)
                    loss = loss + vc_weight * compute_view_consistency_kl_loss(lp_clean, lp.index_select(0, torch.tensor(vc_idx, dtype=torch.long, device=dev)))
                    vc_kl_steps += 1
            if not math.isfinite(float(loss.item())):
                continue
            if scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); scaler.step(opt); scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            losses.append(float(loss.item()))
            if scfg["use_ema"] and ema_state is not None:
                ema_updates += 1; de = min(float(ema_decay), float(1 + ema_updates) / float(10 + ema_updates))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        ema_state[k].mul_(de).add_(v.detach().float().cpu(), alpha=1.0 - de) if v.is_floating_point() else ema_state[k].copy_(v.detach().cpu())
            step_1, stg = step + 1, scfg["stage"]
            if (stg == 1 and (step_1 % max(1, stage1_steps // 10) == 0 or step_1 == stage1_steps)) or (stg == 2 and ((step_1 - stage1_steps) % max(1, stage2_steps // 8) == 0 or step_1 == s12_steps)) or (stg == 3 and ((step_1 - s12_steps) % max(1, stage3_steps // s3_eval_slots) == 0 or step_1 == total_steps)):
                vm = _eval_val(model)
                _snap = lambda: {"config": cfg.to_dict(), "num_global_blocks": num_global_blocks, "model": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step_1, **vm}
                if stg == 1 and vm["clean_composite_cer"] < s1_best_clean:
                    s1_best_clean, s1_best_print = vm["clean_composite_cer"], min(s1_best_print, vm["val_printed_cer"]); _atomic_save_pt(_snap(), s1_ckpt)
                elif stg == 2 and vm["composite_cer"] < s2_best_comp:
                    s2_best_comp = vm["composite_cer"]; _atomic_save_pt(_snap(), s2_ckpt)
                elif stg == 3:
                    cp = out_dir / f"rec_s3_step_{step_1}.pt"
                    stage3_history.append({"step": step_1, "ckpt": str(cp), **vm}); _atomic_save_pt(_snap(), cp)
                    if vm["composite_cer"] < s3_best_comp:
                        s3_best_comp = vm["composite_cer"]; shutil.copy2(cp, s3_ckpt)
                print(f"[read-v21 S{stg}] step={step_1}/{total_steps} lr={scfg['lr']:.2e} print={vm['val_printed_cer']}% wild={vm['val_wild_cer']}% htrd={vm['val_htrd_cer']}%", flush=True)
                model.train()
    finally:
        if prefetcher is not None:
            prefetcher.close()
    cands: list[tuple[str, dict[str, Any], dict[str, float]]] = []
    def _score_cand(lbl: str, sd_cpu: dict[str, Any], refresh_bn: bool = False) -> None:
        cm = SVTRLCNetRec(cfg, with_sgm=True, num_global_blocks=num_global_blocks, dropout=0.0).to(dev); cm.load_state_dict(sd_cpu)
        if refresh_bn:
            _refresh_batchnorm_stats(cm, lambda: _collate_border_median([_draw_one(total_steps - 1, idx)[:2] for idx in range(batch_size)], max_w=max_w, device=dev), dev, num_batches=32, amp_dtype=amp_dtype)
        cands.append((lbl, {k: v.detach().cpu().clone() for k, v in cm.state_dict().items()}, _eval_val(cm)))
        del cm
    for lbl, cp in (("stage3_best_single", s3_ckpt), ("stage2_best_single", s2_ckpt), ("stage1_best_single", s1_ckpt)):
        if cp.is_file():
            _score_cand(lbl, torch.load(cp, map_location="cpu", weights_only=True)["model"]); break
    if not cands:
        _score_cand("final_weights", {k: v.detach().cpu() for k, v in model.state_dict().items()})
    if ema_state is not None and ema_updates >= 50:
        _score_cand("stage3_ema", ema_state, refresh_bn=True)
    swa_sel = select_read_v21_swa_candidates(stage3_history, stage1_steps=stage1_steps, stage2_steps=stage2_steps, stage3_steps=stage3_steps, top_k=swa_top_k, best_stage1_printed_cer=s1_best_print if s1_best_print < 1e8 else None)
    if len(swa_ckpts := [Path(c["ckpt"]) for c in swa_sel if Path(c["ckpt"]).is_file()]) >= 2:
        _score_cand(f"stage3_tail_swa_k{len(swa_ckpts)}", _average_swa_checkpoints(swa_ckpts), refresh_bn=True)
    pguard = (s1_best_print + DEFAULT_MAX_PRINTED_REGRESSION_PP) if s1_best_print < 1e8 else 1e9
    wname, wsd, wvm = min([c for c in cands if c[2]["val_printed_cer"] <= pguard] or cands, key=lambda c: (c[2]["composite_cer"], c[2]["val_printed_cer"]))
    model.load_state_dict(wsd)
    _atomic_save_pt({"config": cfg.to_dict(), "num_global_blocks": num_global_blocks, "model": wsd, "winner": wname, **wvm}, out_dir / "rec_best.pt")
    return model, {"rec_params": sum(p.numel() for p in model.parameters()), "num_global_blocks": int(num_global_blocks), "dropout": float(dropout), "sgm_label_smoothing": float(sgm_label_smoothing), "ema_decay": float(ema_decay), "steps": len(losses), "stage1_steps": int(stage1_steps), "stage2_steps": int(stage2_steps), "stage3_steps": int(stage3_steps), "swa_top_k": int(swa_top_k), "wild_enhanced": bool(wild_enhanced), "handwriting_aug": bool(handwriting_aug), "view_consistency_weight": vc_weight, "view_consistency_steps": vc_kl_steps, "num_workers": eff_workers, "conjunct_oversampling": {"boost": int(conjunct_boost), "htrd_before": htrd_before, "htrd_conjunct_lines": htrd_conj_cnt, "htrd_after": len(eff_htrd_train)}, "loss_start_end": [round(losses[0], 4), round(losses[-1], 4)] if losses else [], "best_val_cer_pct": round(wvm["val_printed_cer"], 2), "stage1_best_printed_val_cer_pct": round(s1_best_print, 2) if s1_best_print < 1e8 else None, "selected_checkpoint": wname, "candidate_evals": {c[0]: c[2] for c in cands}, "swa_steps_averaged": [c["step"] for c in swa_sel], "elapsed_s": round(time.time() - t0, 1)}


def run_read_v21_autoresearch(args: argparse.Namespace) -> int:
    args = apply_read_preset_to_args(args)
    pc = READ_PRESETS[args.preset] if args.preset else READ_PRESETS["exp_read_004"]
    eff_rev, t0 = str(pc["revision"]), time.time()
    verify_read_v21_provenance(include_v23_extra=int(args.extra_prose_cap) > 0)
    work_dir, out_dir = Path(args.work_dir), Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_env(); has_tess_ben = ensure_tesseract_ben()
    import torch
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
    from shobdo_read.train_det import train_dbnet_on_synth
    from shobdo_read.train_rec import evaluate_rec_samples
    assert_raqm_available()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if eff_rev == "v3.0" and not any(t in str(gpu_name or "").upper() for t in ("A100", "H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4")):
        caps = (15000, 14000, 9000, 48, args.num_workers) if "L4" in str(gpu_name or "").upper() else (10000, 9000, 6000, 32, min(int(args.num_workers), 2))
        args.stage1_steps, args.stage2_steps, args.stage3_steps, args.batch_size, args.num_workers = min(int(args.stage1_steps), caps[0]), min(int(args.stage2_steps), caps[1]), min(int(args.stage3_steps), caps[2]), min(int(args.batch_size), caps[3]), caps[4]
        print(f"[read-v30] GPU-adaptive schedule on {gpu_name}: stages=({args.stage1_steps}/{args.stage2_steps}/{args.stage3_steps}) bs={args.batch_size} workers={args.num_workers}", flush=True)
    if not (fonts := fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")):
        raise RuntimeError("No SIL OFL Bengali fonts available")
    tr_texts, te_texts = _load_clean_bangla_sentences(work_dir, extra_prose_cap=args.extra_prose_cap)
    ds = _load_real_ocr_datasets_v2(syn_train_cap=args.syn_train_cap, htrd_line_cap=args.htrd_line_cap, use_full_bn_htrd=bool(args.use_full_bn_htrd), work_dir=work_dir)
    held_t = {t for _, t in (ds["htrd_test"] + ds["htrd_val"] + ds["syn_test"] + ds["syn_val"])}
    held_c = {c for t in held_t if len(c := normalize_htrd_scrub_text(t)) >= 6}
    tr_texts = [t for t in tr_texts if t not in held_t and (len(c := normalize_htrd_scrub_text(t)) < 6 or c not in held_c)]
    ev_rng = random.Random(20261206)
    ui_all = [render_bangla_line_pil(te_texts[i], fonts[i % len(fonts)], ev_rng, target_h=48, max_w=args.max_w, augment=False) for i in range(400)]
    pr_all = [render_bangla_line_pil(te_texts[400 + i], fonts[i % len(fonts)], ev_rng, target_h=48, max_w=args.max_w, augment=True) for i in range(400)]
    ui_test, ui_val, print_test, print_val = ui_all[:300], ui_all[300:400], pr_all[:300], pr_all[300:400]
    wild_test, wild_val = build_wild_camera_printed_split(print_test, n=DEFAULT_WILD_SPLIT_N, seed=DEFAULT_WILD_SPLIT_SEED), build_wild_camera_printed_split(print_val, n=min(100, len(print_val)), seed=DEFAULT_WILD_SPLIT_SEED + 1)
    default_det = REPO_ROOT / "web" / "models" / "shobdo-read-det-int8.onnx"
    reuse_det_p = args.det_onnx if args.det_onnx is not None else (default_det if default_det.is_file() else None)
    det_model = None
    if args.train_det or reuse_det_p is None:
        det_model, det_info = train_dbnet_on_synth(tr_texts, fonts, work_dir / "det_run", steps=1500 if eff_rev == "v3.0" else 900, batch_size=8, size=512, lr=1.5e-3, max_minutes=20.0)
    else:
        det_info = {"det_params": 375313, "steps": 900, "loss_start_end": [1.4541, 0.1203], "val_mask_iou": 0.9126, "elapsed_s": 0.0, "reused_from": "EXP-READ-001", "reused_onnx": str(reuse_det_p)}
    rec_model, rec_info = train_svtr_curriculum_v21(tr_texts=tr_texts, fonts=fonts, syn_train=ds["syn_train"], bong_train=ds["bong_train"], htrd_train=ds["htrd_train"], val_ui=ui_val, val_printed=print_val, val_wild=wild_val, val_syn=ds["syn_val"][:120], val_htrd=ds["htrd_val"][:120], out_dir=work_dir / "rec_run", num_global_blocks=args.num_global_blocks, dropout=args.dropout, sgm_label_smoothing=args.sgm_label_smoothing, stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps, stage3_steps=args.stage3_steps, stage1_warmup=args.stage1_warmup, stage2_warmup=args.stage2_warmup, stage3_warmup=args.stage3_warmup, stage2_htrd_prob=args.stage2_htrd_prob, stage2_wild_prob=args.stage2_wild_prob, stage3_htrd_prob=args.stage3_htrd_prob, stage3_wild_prob=args.stage3_wild_prob, ema_decay=args.ema_decay, swa_top_k=args.swa_top_k, conjunct_boost=args.conjunct_boost, wild_enhanced=bool(args.wild_enhanced), handwriting_aug=bool(args.handwriting_aug), view_consistency_weight=args.view_consistency_weight, num_workers=args.num_workers, batch_size=args.batch_size, max_w=args.max_w, init_ckpt=args.init_rec_ckpt, max_minutes=args.max_minutes)
    exp_dir = out_dir / "read_v1_models"
    qres = _export_read_v2_onnx(det_model=det_model, reuse_det_onnx=reuse_det_p, rec_model=rec_model, exp_dir=exp_dir)
    det_onnx, rec_onnx = exp_dir / "shobdo-read-det-int8.onnx", exp_dir / "shobdo-read-rec-int8.onnx"
    det_ms, dev, rec_gpu = _measure_det_onnx_ms(det_onnx), torch.device("cuda" if torch.cuda.is_available() else "cpu"), rec_model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    eval_sets = {"ui_screenshots": ui_test, "printed_multifont": print_test, "bengali_ocr_synthetic_test": ds["syn_test"][:400], "bn_htrd_handwritten": ds["htrd_test"][:400], "wild_camera_printed": wild_test}
    bench_fp32, bench_int8, bench_tess, tess_note = {}, {}, {}, ""
    if not has_tess_ben:
        bench_tess, tess_note = load_verified_tesseract_fallback()
        bench_tess["wild_camera_printed"] = {"status": "unavailable_no_tesseract_ben", "n": len(wild_test)}
    for name, items in eval_sets.items():
        if not items:
            continue
        bench_fp32[name] = evaluate_rec_samples(rec_gpu, items, dev, max_w=args.max_w)
        bench_int8[name] = _eval_onnx_rec(rec_onnx, items, max_w=args.max_w)
        if has_tess_ben:
            bench_tess[name] = _eval_tesseract_baseline(items[: (len(items) if name == "wild_camera_printed" else 150)], work_dir)
        print(f"[read-v21] EVAL {name} (n={len(items)}): FP32={bench_fp32[name]['cer_pct']}% INT8={bench_int8[name]['cer_pct']}%", flush=True)
    rec10_ms = round(10.0 * bench_int8["printed_multifont"]["ms_per_line_1t"], 2)
    write_strict_json(exp_dir / "shobdo-read-meta.json", {"model": "shobdo-read", "version": eff_rev.lstrip("v"), "experiment_id": args.exp_id, "preset": args.preset, "num_global_blocks": int(args.num_global_blocks), "max_w": int(args.max_w), "det_file": det_onnx.name, "rec_file": rec_onnx.name, "vocab_size": len(READ_SYMBOLS), "symbols": list(READ_SYMBOLS), "det_bytes": qres["det_bytes"], "rec_bytes": qres["rec_bytes"], "total_mb": qres["total_mb"]})
    write_tar_gz_from_dir(out_dir / "read_v1_bundle.tar.gz", exp_dir)
    payload: dict[str, Any] = {"family": "read_v1", "revision": eff_rev, "experiment_id": args.exp_id, "preset": args.preset, "training_mode": str(pc["training_mode"]), "gpu": gpu_name, "elapsed_s": round(time.time() - t0, 1), "fonts_used": [f.name for f in fonts], "det_params": det_info["det_params"], "rec_params_with_sgm": rec_info["rec_params"], "det_training": det_info, "rec_training": rec_info, "det_loss_start_end": det_info["loss_start_end"], "rec_ctc_sgm_loss_start_end": rec_info["loss_start_end"], "htrd_source": ds.get("htrd_source", "reza2kn_valley_filtered"), "htrd_filter_summary": ds["htrd_filter_summary"], "htrd_full_summary": ds.get("htrd_full_summary"), "bong_filter_summary": ds["bong_filter_summary"], "curriculum_plan": build_read_v21_plan(**_plan_kwargs(args, gpu_name=gpu_name, revision=eff_rev)), "onnx_export": qres, "cpu_1t_det_512_ms": det_ms, "cpu_1t_rec_10lines_ms": rec10_ms, "cpu_1t_page_10lines_total_ms": round(det_ms + rec10_ms, 2), "benchmarks_fp32": bench_fp32, "benchmarks_int8": bench_int8, "tesseract_ben_baseline": bench_tess, "tesseract_ben_baseline_provenance": tess_note or "Measured live via tesseract-ocr-ben (--psm 7) on identical splits.", "delta_cer_int8_vs_fp32_printed": round(bench_int8["printed_multifont"]["cer_pct"] - bench_fp32["printed_multifont"]["cer_pct"], 2)}
    decision = decide_read_v21_experiment(payload, tsv_path=args.results_tsv, exp_id=args.exp_id, commit=_git_short_commit(REPO_ROOT), max_total_mb=float(args.max_total_mb), target_htrd_cer_pct=float(pc["target_htrd_cer_pct"]), target_wild_cer_pct=float(pc["target_wild_cer_pct"]), description=str(pc["description"]))
    payload["read_v21_gates"], payload["karpathy_decision"] = decision["gates"], decision
    write_strict_json(out_dir / "read_v1.json", payload)
    if args.record_ledger and args.results_tsv.is_file():
        _append_read_ledger_row(decision, args.results_tsv)
    print(f"[read-v21] DONE decision={decision['status']} Printed={bench_int8['printed_multifont']['cer_pct']}% Wild={bench_int8['wild_camera_printed']['cer_pct']}%", flush=True)
    gc.collect()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU / zero-network pure-Python self-checks")
    p.add_argument("--preset", choices=sorted(READ_PRESETS.keys()), default=None)
    p.add_argument("--exp-id", default=None)
    for fl, df in (("--work-dir", DEFAULT_WORK), ("--out-dir", DEFAULT_OUT), ("--results-tsv", DEFAULT_TSV)):
        p.add_argument(fl, type=Path, default=df)
    p.add_argument("--record-ledger", action="store_true")
    for fl, tp in (("--num-global-blocks", int), ("--stage1-steps", int), ("--stage2-steps", int), ("--stage3-steps", int), ("--stage1-warmup", int), ("--stage2-warmup", int), ("--stage3-warmup", int), ("--swa-top-k", int), ("--conjunct-boost", int), ("--extra-prose-cap", int), ("--num-workers", int), ("--batch-size", int), ("--max-w", int), ("--syn-train-cap", int), ("--htrd-line-cap", int), ("--max-total-mb", float), ("--dropout", float), ("--sgm-label-smoothing", float), ("--stage2-htrd-prob", float), ("--stage2-wild-prob", float), ("--stage3-htrd-prob", float), ("--stage3-wild-prob", float), ("--ema-decay", float), ("--view-consistency-weight", float), ("--max-minutes", float), ("--det-onnx", Path), ("--init-rec-ckpt", Path)):
        p.add_argument(fl, type=tp, default=None)
    for bfl in ("--wild-enhanced", "--handwriting-aug", "--train-det"):
        p.add_argument(bfl, action="store_true", default=None)
    p.add_argument("--full-bn-htrd", dest="use_full_bn_htrd", action="store_true", default=None)
    p.add_argument("--no-full-bn-htrd", dest="use_full_bn_htrd", action="store_false")
    return p


_PRESET_DEFAULTS: tuple[tuple[str, Any, Any], ...] = (
    ("exp_id", str, EXPERIMENT_ID), ("num_global_blocks", int, DEFAULT_NUM_GLOBAL_BLOCKS), ("max_total_mb", float, DEFAULT_MAX_TOTAL_MB),
    ("dropout", float, 0.0), ("sgm_label_smoothing", float, 0.0), ("stage1_steps", int, DEFAULT_STAGE1_STEPS), ("stage2_steps", int, DEFAULT_STAGE2_STEPS), ("stage3_steps", int, DEFAULT_STAGE3_STEPS),
    ("stage1_warmup", int, DEFAULT_STAGE1_WARMUP), ("stage2_warmup", int, DEFAULT_STAGE2_WARMUP), ("stage3_warmup", int, DEFAULT_STAGE3_WARMUP),
    ("stage2_htrd_prob", float, DEFAULT_STAGE2_HTRD_PROB), ("stage2_wild_prob", float, DEFAULT_STAGE2_WILD_PROB), ("stage3_htrd_prob", float, DEFAULT_STAGE3_HTRD_PROB), ("stage3_wild_prob", float, DEFAULT_STAGE3_WILD_PROB),
    ("ema_decay", float, DEFAULT_EMA_DECAY), ("swa_top_k", int, DEFAULT_SWA_TOP_K), ("conjunct_boost", int, 1), ("wild_enhanced", bool, False), ("handwriting_aug", bool, False),
    ("view_consistency_weight", float, 0.0), ("use_full_bn_htrd", bool, False), ("extra_prose_cap", int, 0), ("num_workers", int, 1), ("batch_size", int, 32), ("max_w", int, 480),
    ("syn_train_cap", int, DEFAULT_SYN_TRAIN_CAP), ("htrd_line_cap", int, DEFAULT_HTRD_LINE_CAP), ("train_det", bool, False), ("max_minutes", float, 45.0),
)


def apply_read_preset_to_args(args: argparse.Namespace) -> argparse.Namespace:
    pc: dict[str, Any] = {}
    if getattr(args, "preset", None):
        if (pk := str(args.preset).strip()) not in READ_PRESETS:
            raise ValueError(f"Unknown Read preset {pk!r}; expected one of {sorted(READ_PRESETS)}")
        pc = READ_PRESETS[pk]
    for attr, cast, df in _PRESET_DEFAULTS:
        if getattr(args, attr, None) is None:
            setattr(args, attr, cast(pc.get(attr, df)))
    return args


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return apply_read_preset_to_args(build_arg_parser().parse_args(argv))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        print(json.dumps(run_dry_run_self_checks(tsv_path=Path(args.results_tsv), args=args), ensure_ascii=False, indent=2))
        return 0
    return run_read_v21_autoresearch(args)


if __name__ == "__main__":
    raise SystemExit(main())
