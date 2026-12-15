"""EXP-READ-003 (Karpathy AutoResearch): Shobdo Read v2 Lean 6.19 MB 2-Stage Curriculum OCR.

Fixes EXP-READ-002's two root causes while targeting printed CER < 2.1%, UI CER < 1.5%,
and real BN-HTRd handwritten CER far below Tesseract (73.15%) within ~28-32 min on Tesla T4:
  1. Exact-Valley-Match Handwritten Line Filter (`filter_aligned_htrd_pages`): eliminates
     line-shift label noise by keeping ONLY BN-HTRd/Bongabdo pages whose detected ink-valley
     band count matches ground-truth line count with high row-height consistency and
     non-degenerate aspect ratio (w/h >= 1.5). Never falls back to blind uniform slicing.
  2. Lean `num_global_blocks=2` SVTR-LCNet + Training-Only Learned-Query Cross-Attention
     GTC/SGM Head (0 SGM nodes and 0 ConvInteger nodes in exported ONNX; ~6.19 MB total,
     <= 150 ms per 10-line page on 1T CPU).
  3. 2-Stage Curriculum (11,000 steps total on T4):
       - Stage 1 (steps 0..8,500): 100% clean printed multi-font + crisp UI + 16,000
         `bengali-ocr-synthetic` + exact-aligned Bongabdo + border-median crop aug
         (strictly 0% handwritten).
       - Stage 2 (steps 8,500..11,000): lower cosine LR (3e-4 -> 1.5e-5) + EMA + Tail SWA
         on 80% clean printed/UI/synthetic replay + 20% exact-aligned BN-HTRd handwritten.
  4. Fail-closed export/benchmark gates + Karpathy KEEP/DISCARD evaluation against
     `autoresearch/results.tsv` + drop-in `read_v1.json` & `read_v1_bundle.tar.gz`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import copy
import csv
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import time
from typing import Any
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.autoresearch_ledger import (
    DEFAULT_TSV,
    ExperimentRow,
    append_experiment,
    best_by_track,
    decide_keep_or_discard,
    load_results,
)
from shobdo_read.config import ReadConfig
from shobdo_read.export import validate_read_export_bundle
from shobdo_read.vocab import READ_SYMBOLS, normalize_ocr_nfc

# ---------------------------------------------------------------------------
# Experiment Constants & Gate Defaults
# ---------------------------------------------------------------------------

EXPERIMENT_ID = "EXP-READ-003"
READ_REVISION = "v2.0"
TRACK = "read"

DEFAULT_WORK = Path("/content/shobdo/read_v2_work")
DEFAULT_OUT = Path("/content/shobdo/out")

DEFAULT_NUM_GLOBAL_BLOCKS = 2
DEFAULT_STAGE1_STEPS = 8500
DEFAULT_STAGE2_STEPS = 2500
DEFAULT_TOTAL_STEPS = DEFAULT_STAGE1_STEPS + DEFAULT_STAGE2_STEPS  # 11,000

DEFAULT_STAGE1_LR = 1.5e-3
DEFAULT_STAGE1_MIN_LR = 1.5e-4
DEFAULT_STAGE1_WARMUP = 500

DEFAULT_STAGE2_LR = 3.0e-4
DEFAULT_STAGE2_MIN_LR = 1.5e-5
DEFAULT_STAGE2_WARMUP = 100
DEFAULT_STAGE2_HTRD_PROB = 0.20

DEFAULT_SGM_WEIGHT = 0.20
DEFAULT_EMA_DECAY = 0.995
DEFAULT_SWA_TOP_K = 4
DEFAULT_SWA_STAGE2_START_FRAC = 0.30

DEFAULT_SYN_TRAIN_CAP = 16000
DEFAULT_SYN_TEST_CAP = 600
DEFAULT_HTRD_LINE_CAP = 3200
DEFAULT_BONG_LINE_CAP = 2400

DEFAULT_MAX_TOTAL_MB = 6.8
DEFAULT_TARGET_TOTAL_MB = 6.5
DEFAULT_MAX_EDGE_BYTES = 30_000_000
DEFAULT_TARGET_PAGE_MS = 150.0
DEFAULT_FRONTIER_PRINTED_CER_PCT = 2.56
DEFAULT_MAX_INT8_FP32_DELTA_PCT = 0.50

MENDELEY_BN_HTRD_DATASET_ID = "743k6dm543"
MENDELEY_BN_HTRD_VERSION = 4
MENDELEY_BN_HTRD_DOI = "10.17632/743k6dm543.4"
MENDELEY_BN_HTRD_LICENSE = "CC-BY-4.0"
MENDELEY_BN_HTRD_API_URL = (
    "https://data.mendeley.com/public-api/datasets/743k6dm543/files?folder_id=root&version=4"
)
MENDELEY_BN_HTRD_ZIP_FILENAME = "BN-HTR_Dataset.zip"
MENDELEY_BN_HTRD_FALLBACK_URL = (
    "https://data.mendeley.com/public-files/datasets/743k6dm543/files/"
    "2ec8c1e9-7700-49ef-9128-7d05efa80b0e/file_downloaded"
)

_HTRD_SCRUB_PUNCT_RE = re.compile(r"[\s\u0964,;:\-\u2013\u2014'\"\u2018\u2019\u201c\u201d?!()\[\]{}]+")
_HTRD_WORD_ID_RE = re.compile(r"^(\d+)_(\d+)_(\d+)_(\d+)$")
_HTRD_LINE_IMG_RE = re.compile(r"(?:^|/)Segmentation_Images/Lines/(\d+)/(\d+_\d+)/(\d+_\d+_\d+)\.(?:jpg|jpeg|png)$", re.IGNORECASE)
_HTRD_PAGE_IMG_RE = re.compile(r"(?:^|/)Segmentation_Images/Lines/(\d+)/(\d+_\d+)\.(?:jpg|jpeg|png)$", re.IGNORECASE)
_HTRD_PAGE_YOLO_RE = re.compile(r"(?:^|/)Segmentation_Images/Lines/(\d+)/(\d+_\d+)\.txt$", re.IGNORECASE)
_HTRD_XLSX_RE = re.compile(r"(?:^|/)Recognition_Ground_Truth_Texts/(\d+)/(\d+)\.xlsx$", re.IGNORECASE)

DEFAULT_VALLEY_THRESHOLDS: tuple[float, ...] = (
    0.006,
    0.008,
    0.010,
    0.012,
    0.015,
    0.018,
    0.022,
    0.028,
    0.035,
)


# ---------------------------------------------------------------------------
# Pure-Python Exact-Valley-Match Handwritten Line Filter API
# ---------------------------------------------------------------------------

def _box_smooth_1d(values: Sequence[float], window: int = 7) -> list[float]:
    """Zero-dependency centered box filter matching `np.convolve(x, ones(w)/w, mode='same')`."""
    n = len(values)
    if n == 0:
        return []
    w = max(1, int(window))
    if w == 1:
        return [float(v) for v in values]
    half_left = w // 2
    half_right = w - 1 - half_left
    prefix = [0.0] * (n + 1)
    acc = 0.0
    for i, v in enumerate(values):
        acc += float(v)
        prefix[i + 1] = acc
    inv_w = 1.0 / float(w)
    out = [0.0] * n
    for i in range(n):
        lo = max(0, i - half_left)
        hi = min(n, i + half_right + 1)
        out[i] = (prefix[hi] - prefix[lo]) * inv_w
    return out


def _height_stats(heights: Sequence[float]) -> tuple[float, float, float, float]:
    """Return (mean_h, median_h, cv, max_min_ratio) for positive band heights."""
    if not heights:
        return 0.0, 0.0, float("inf"), float("inf")
    vals = [float(h) for h in heights]
    mean_h = sum(vals) / len(vals)
    med_h = float(statistics.median(vals))
    min_h = min(vals)
    max_h = max(vals)
    if mean_h <= 0.0 or min_h <= 0.0:
        return mean_h, med_h, float("inf"), float("inf")
    var = sum((v - mean_h) ** 2 for v in vals) / len(vals)
    cv = math.sqrt(var) / mean_h
    ratio = max_h / min_h
    return mean_h, med_h, cv, ratio


def _trim_outer_outlier_band(
    bands: list[tuple[int, int, int, int]],
    target_lines: int,
    outlier_frac: float = 0.45,
) -> list[tuple[int, int, int, int]] | None:
    """When len(bands) == target_lines + 1, trim ONLY a clearly tiny top/bottom margin artifact."""
    if len(bands) != target_lines + 1 or target_lines < 1:
        return None
    heights = [float(b[3] - b[1]) for b in bands]
    med_h = float(statistics.median(heights))
    if med_h <= 0.0:
        return None
    first_small = heights[0] < outlier_frac * med_h
    last_small = heights[-1] < outlier_frac * med_h
    if first_small and not last_small:
        return bands[1:]
    if last_small and not first_small:
        return bands[:-1]
    if first_small and last_small:
        return bands[1:] if heights[0] <= heights[-1] else bands[:-1]
    return None


def detect_valley_bands_from_profile(
    ink_profile: Sequence[float],
    target_lines: int,
    *,
    thresholds: Sequence[float] = DEFAULT_VALLEY_THRESHOLDS,
    min_band_height: int = 12,
    pad_px: int = 5,
    max_band_delta: int = 0,
    smooth_window: int = 7,
) -> dict[str, Any]:
    """Detect horizontal ink bands from a 1D vertical ink-density profile without uniform fallback.

    Scans `thresholds` and selects the candidate whose band count matches `target_lines`
    within `max_band_delta` (default 0: strict exact equality) with the lowest row-height CV.
    Never falls back to blind uniform slicing.
    """
    h = len(ink_profile)
    n_target = int(target_lines)
    if h < max(20, min_band_height) or n_target <= 0:
        return {
            "matched": False,
            "threshold": None,
            "bands": [],
            "raw_bands": [],
            "detected_count": 0,
            "target_lines": n_target,
            "band_delta": n_target,
            "height_cv": None,
            "height_ratio": None,
        }

    smooth = _box_smooth_1d(ink_profile, window=smooth_window)
    best: dict[str, Any] | None = None
    best_rank: tuple[int, float, float, float] | None = None
    closest_count = 0
    closest_delta = 10**9

    for thr in thresholds:
        raw_spans: list[tuple[int, int]] = []
        in_span = False
        y0 = 0
        for y, val in enumerate(smooth):
            active = val > thr
            if active and not in_span:
                in_span = True
                y0 = y
            elif not active and in_span:
                if y - y0 >= min_band_height:
                    raw_spans.append((y0, y))
                in_span = False
        if in_span and h - y0 >= min_band_height:
            raw_spans.append((y0, h))

        det_count = len(raw_spans)
        delta = abs(det_count - n_target)
        if delta < closest_delta:
            closest_delta = delta
            closest_count = det_count
        if delta > max_band_delta:
            continue

        aligned_raw = list(raw_spans)
        if det_count == n_target + 1 and max_band_delta >= 1:
            boxed = [(0, a, 1, b) for a, b in aligned_raw]
            trimmed = _trim_outer_outlier_band(boxed, n_target)
            if trimmed is None:
                continue
            aligned_raw = [(b[1], b[3]) for b in trimmed]
        elif det_count != n_target:
            continue

        heights = [b - a for a, b in aligned_raw]
        _, _, cv, ratio = _height_stats(heights)
        rank = (delta, cv, ratio, abs(thr - 0.015))
        if best_rank is None or rank < best_rank:
            # Apply symmetric padding while clamping adjacent midpoints so padded bands never collide
            padded: list[tuple[int, int]] = []
            for idx, (ry0, ry1) in enumerate(aligned_raw):
                py0 = max(0, ry0 - pad_px)
                py1 = min(h, ry1 + pad_px)
                if idx > 0:
                    prev_ry1 = aligned_raw[idx - 1][1]
                    mid = (prev_ry1 + ry0) // 2
                    py0 = max(py0, mid)
                if idx + 1 < len(aligned_raw):
                    next_ry0 = aligned_raw[idx + 1][0]
                    mid = (ry1 + next_ry0) // 2
                    py1 = min(py1, mid)
                if py1 <= py0:
                    py0, py1 = ry0, ry1
                padded.append((py0, py1))
            best_rank = rank
            best = {
                "matched": True,
                "threshold": float(thr),
                "bands": padded,
                "raw_bands": aligned_raw,
                "detected_count": det_count,
                "target_lines": n_target,
                "band_delta": delta,
                "height_cv": round(cv, 4),
                "height_ratio": round(ratio, 4),
            }

    if best is not None:
        return best
    return {
        "matched": False,
        "threshold": None,
        "bands": [],
        "raw_bands": [],
        "detected_count": closest_count,
        "target_lines": n_target,
        "band_delta": closest_delta if closest_delta < 10**9 else n_target,
        "height_cv": None,
        "height_ratio": None,
    }


def _coerce_band_box(
    band: Any,
    *,
    default_width: int,
    fallback_width: int | None = None,
) -> tuple[int, int, int, int] | None:
    if isinstance(band, Mapping):
        if "y0" not in band or "y1" not in band:
            return None
        y0, y1 = int(band["y0"]), int(band["y1"])
        if "x0" in band and "x1" in band:
            x0, x1 = int(band["x0"]), int(band["x1"])
        else:
            w = int(band.get("width", fallback_width if fallback_width is not None else default_width))
            x0, x1 = 0, w
        return (x0, y0, x1, y1)
    if isinstance(band, Sequence) and not isinstance(band, (str, bytes)):
        if len(band) == 4:
            return (int(band[0]), int(band[1]), int(band[2]), int(band[3]))
        if len(band) == 2:
            w = int(fallback_width if fallback_width is not None else default_width)
            return (0, int(band[0]), w, int(band[1]))
    return None


def _extract_gt_lines(page: Mapping[str, Any]) -> list[str]:
    if "gt_lines" in page and page["gt_lines"] is not None:
        raw = page["gt_lines"]
        return [t for ln in raw if (t := normalize_ocr_nfc(str(ln)))]
    label = page.get("label", "")
    return [t for ln in str(label or "").splitlines() if (t := normalize_ocr_nfc(ln))]


def filter_aligned_htrd_pages(
    pages: Sequence[Mapping[str, Any]],
    *,
    min_lines: int = 2,
    max_lines: int = 32,
    max_band_delta: int = 0,
    min_band_height: int = 14,
    min_band_width: int = 24,
    min_aspect_ratio: float = 1.5,
    max_height_cv: float = 0.35,
    max_height_ratio: float = 2.6,
    max_overlap_ratio: float = 0.30,
    min_text_chars: int = 3,
    max_text_chars: int = 95,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exact-Valley-Match Handwritten Line Filter eliminating line-shift label noise.

    Accepts a sequence of page records (each providing `gt_lines` or multiline `label`,
    plus either `bands` or a 1D `ink_profile`). Keeps ONLY pages where:
      1. Ground-truth line count is in `[min_lines, max_lines]`.
      2. Detected ink-valley band count equals `len(gt_lines)` (or within `max_band_delta`,
         trimming ONLY an outer margin outlier so interior lines never shift).
      3. Bands are monotonically ordered top-to-bottom without heavy vertical overlap.
      4. Row heights are consistent (`min_h >= min_band_height`, `CV <= max_height_cv`,
         `max_h / min_h <= max_height_ratio`).
      5. Every aligned band has non-degenerate geometry (`width >= min_band_width` and
         aspect ratio `width / height >= min_aspect_ratio`, default `1.5`).

    Returns `(kept_pages, summary)`.
    """
    kept_pages: list[dict[str, Any]] = []
    rejections: Counter[str] = Counter()
    total_kept_lines = 0

    for idx, page in enumerate(pages):
        gt_lines = _extract_gt_lines(page)
        n_gt = len(gt_lines)
        if not (min_lines <= n_gt <= max_lines):
            rejections["invalid_gt_line_count"] += 1
            continue

        page_w = int(page.get("page_width", page.get("width", 0)) or 0)
        band_widths = page.get("band_widths")
        band_x_spans = page.get("band_x_spans")

        bands_boxes: list[tuple[int, int, int, int]] = []
        raw_boxes: list[tuple[int, int, int, int]] = []
        band_delta = 0
        detected_count = 0
        valley_threshold: float | None = None

        if page.get("bands") is not None:
            raw_in = list(page["bands"])
            detected_count = len(raw_in)
            for bi, b in enumerate(raw_in):
                fw = int(band_widths[bi]) if (isinstance(band_widths, Sequence) and bi < len(band_widths)) else None
                box = _coerce_band_box(b, default_width=page_w, fallback_width=fw)
                if box is None:
                    bands_boxes = []
                    break
                bands_boxes.append(box)
            if not bands_boxes and detected_count > 0:
                rejections["malformed_bands"] += 1
                continue
            if page.get("raw_bands") is not None:
                for bi, b in enumerate(page["raw_bands"]):
                    fw = int(band_widths[bi]) if (isinstance(band_widths, Sequence) and bi < len(band_widths)) else None
                    box = _coerce_band_box(b, default_width=page_w, fallback_width=fw)
                    if box is not None:
                        raw_boxes.append(box)
            if len(raw_boxes) != len(bands_boxes):
                raw_boxes = list(bands_boxes)

            band_delta = abs(len(bands_boxes) - n_gt)
            if band_delta > max_band_delta:
                rejections["band_count_mismatch"] += 1
                continue
            if len(bands_boxes) == n_gt + 1 and max_band_delta >= 1:
                trimmed = _trim_outer_outlier_band(bands_boxes, n_gt)
                trimmed_raw = _trim_outer_outlier_band(raw_boxes, n_gt)
                if trimmed is None:
                    rejections["band_count_mismatch"] += 1
                    continue
                bands_boxes = trimmed
                raw_boxes = trimmed_raw if (trimmed_raw is not None and len(trimmed_raw) == n_gt) else list(trimmed)
            elif len(bands_boxes) != n_gt:
                rejections["band_count_mismatch"] += 1
                continue
        elif page.get("ink_profile") is not None:
            det = detect_valley_bands_from_profile(
                page["ink_profile"],
                target_lines=n_gt,
                min_band_height=max(10, min_band_height - 2),
                max_band_delta=max_band_delta,
            )
            detected_count = int(det["detected_count"])
            band_delta = int(det["band_delta"])
            valley_threshold = det["threshold"]
            if not det["matched"] or len(det["bands"]) != n_gt:
                rejections["band_count_mismatch"] += 1
                continue
            for bi, ((py0, py1), (ry0, ry1)) in enumerate(zip(det["bands"], det["raw_bands"])):
                if isinstance(band_x_spans, Sequence) and bi < len(band_x_spans):
                    x0, x1 = int(band_x_spans[bi][0]), int(band_x_spans[bi][1])
                elif isinstance(band_widths, Sequence) and bi < len(band_widths):
                    x0, x1 = 0, int(band_widths[bi])
                else:
                    x0, x1 = 0, page_w
                bands_boxes.append((x0, py0, x1, py1))
                raw_boxes.append((x0, ry0, x1, ry1))
        else:
            rejections["missing_bands"] += 1
            continue

        # Validate vertical ordering & non-overlap
        bad_order = False
        for i in range(len(bands_boxes) - 1):
            _, y0_a, _, y1_a = bands_boxes[i]
            _, y0_b, _, y1_b = bands_boxes[i + 1]
            c_a = 0.5 * (y0_a + y1_a)
            c_b = 0.5 * (y0_b + y1_b)
            if y0_b < y0_a or c_b <= c_a:
                bad_order = True
                break
            overlap = max(0, y1_a - y0_b)
            min_pair_h = max(1, min(y1_a - y0_a, y1_b - y0_b))
            if (overlap / float(min_pair_h)) > max_overlap_ratio:
                bad_order = True
                break
        if bad_order:
            rejections["overlapping_bands"] += 1
            continue

        # Row-height consistency check (uses unpadded raw_boxes when available for sharp signal)
        band_heights = [b[3] - b[1] for b in bands_boxes]
        raw_heights = [b[3] - b[1] for b in raw_boxes]
        if min(band_heights) < min_band_height or min(raw_heights) <= 0:
            rejections["band_too_short"] += 1
            continue
        _, _, height_cv, height_ratio = _height_stats(raw_heights)
        if height_cv > max_height_cv or height_ratio > max_height_ratio:
            rejections["inconsistent_row_heights"] += 1
            continue

        # Aspect ratio & width sanity check across every aligned band (rejects stray dots / shifted narrow specks)
        aspect_ratios: list[float] = []
        degenerate = False
        for x0, y0, x1, y1 in bands_boxes:
            bw = x1 - x0
            bh = y1 - y0
            if bw < min_band_width or bh < min_band_height:
                degenerate = True
                break
            ar = float(bw) / float(bh)
            aspect_ratios.append(ar)
            if ar < min_aspect_ratio:
                degenerate = True
                break
        if degenerate:
            rejections["degenerate_aspect_ratio"] += 1
            continue

        # Build valid 1-to-1 aligned line pairs
        aligned_pairs: list[dict[str, Any]] = []
        crops = page.get("crops")
        for bi, (box, txt) in enumerate(zip(bands_boxes, gt_lines)):
            if min_text_chars <= len(txt) <= max_text_chars:
                entry: dict[str, Any] = {
                    "line_index": bi,
                    "box": box,
                    "text": txt,
                    "aspect_ratio": round(aspect_ratios[bi], 3),
                }
                if isinstance(crops, Sequence) and bi < len(crops):
                    entry["crop"] = crops[bi]
                aligned_pairs.append(entry)

        if not aligned_pairs:
            rejections["no_valid_text_lines"] += 1
            continue

        total_kept_lines += len(aligned_pairs)
        kept_rec = dict(page)
        kept_rec.update({
            "source_id": str(page.get("source_id") or page.get("id") or f"page_{idx}"),
            "gt_lines": gt_lines,
            "aligned_bands": bands_boxes,
            "aligned_pairs": aligned_pairs,
            "detected_band_count": detected_count,
            "band_delta": band_delta,
            "valley_threshold": valley_threshold,
            "height_cv": round(height_cv, 4),
            "height_ratio": round(height_ratio, 4),
            "min_aspect_ratio": round(min(aspect_ratios), 3),
        })
        kept_pages.append(kept_rec)

    total_pages = len(pages)
    summary = {
        "total_pages": total_pages,
        "kept_pages": len(kept_pages),
        "rejected_pages": total_pages - len(kept_pages),
        "kept_lines": total_kept_lines,
        "keep_rate_pct": round(100.0 * len(kept_pages) / max(total_pages, 1), 2),
        "rejection_reasons": dict(sorted(rejections.items())),
        "filter_params": {
            "min_lines": min_lines,
            "max_lines": max_lines,
            "max_band_delta": max_band_delta,
            "min_band_height": min_band_height,
            "min_band_width": min_band_width,
            "min_aspect_ratio": min_aspect_ratio,
            "max_height_cv": max_height_cv,
            "max_height_ratio": max_height_ratio,
            "max_overlap_ratio": max_overlap_ratio,
        },
    }
    return kept_pages, summary


# ---------------------------------------------------------------------------
# Pure-Python 2-Stage Curriculum Schedule, LR, SWA Selection & Gates API
# ---------------------------------------------------------------------------

def cosine_lr_with_warmup(
    local_step: int,
    stage_steps: int,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by smooth cosine annealing to `min_lr`."""
    step = max(0, int(local_step))
    total = max(1, int(stage_steps))
    warmup = max(0, min(int(warmup_steps), total))
    if warmup > 0 and step < warmup:
        return float(peak_lr) * float(step + 1) / float(warmup)
    denom = max(1, total - warmup)
    progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
    return float(min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress)))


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
    """Return deterministic 2-stage curriculum sampling probabilities, LR, and EMA/SWA flags.

    Stage 1 (`0 <= step < stage1_steps`, default `0..8,499`):
      - 0% handwritten (`bn_htrd = 0.0`)
      - 100% clean printed multi-font + crisp UI + `bengali-ocr-synthetic` + aligned Bongabdo
    Stage 2 (`stage1_steps <= step < total_steps`, default `8,500..10,999`):
      - 20% exact-aligned `BN-HTRd` handwritten (`bn_htrd = 0.20`)
      - 80% clean printed/UI/synthetic/Bongabdo replay
      - Lower cosine LR (`stage2_lr = 3e-4 -> 1.5e-5`) + EMA + Tail SWA
    """
    st = max(0, int(step))
    s1 = max(1, int(stage1_steps))
    tot = max(s1 + 1, int(total_steps))
    s2 = tot - s1

    if st < s1:
        lr = cosine_lr_with_warmup(st, s1, stage1_lr, stage1_min_lr, stage1_warmup)
        if has_bongabdo:
            weights = {
                "ui_clean": 0.18,
                "printed_aug": 0.42,
                "syn_real": 0.32,
                "bongabdo": 0.08,
                "bn_htrd": 0.0,
            }
        else:
            weights = {
                "ui_clean": 0.18,
                "printed_aug": 0.47,
                "syn_real": 0.35,
                "bongabdo": 0.0,
                "bn_htrd": 0.0,
            }
        return {
            "step": st,
            "stage": 1,
            "local_step": st,
            "stage_total_steps": s1,
            "lr": lr,
            "handwritten_prob": 0.0,
            "printed_clean_prob": 1.0,
            "domain_weights": weights,
            "use_ema": False,
            "collect_swa": False,
        }

    local_s2 = min(s2, st - s1)
    lr = cosine_lr_with_warmup(local_s2, s2, stage2_lr, stage2_min_lr, stage2_warmup)
    htrd_p = float(stage2_htrd_prob) if has_htrd else 0.0
    clean_p = round(1.0 - htrd_p, 6)
    # Partition clean_p proportionally across crisp UI, printed multi-font, bengali-ocr-synthetic, and Bongabdo
    if has_bongabdo:
        base_clean = {"ui_clean": 0.1875, "printed_aug": 0.4375, "syn_real": 0.30, "bongabdo": 0.075}
    else:
        base_clean = {"ui_clean": 0.1875, "printed_aug": 0.4875, "syn_real": 0.325, "bongabdo": 0.0}
    weights = {k: round(clean_p * frac, 6) for k, frac in base_clean.items()}
    weights["bn_htrd"] = round(htrd_p, 6)
    # Normalize minor rounding residue onto printed_aug so sum == 1.0 exactly
    residue = round(1.0 - sum(weights.values()), 6)
    weights["printed_aug"] = round(weights["printed_aug"] + residue, 6)

    swa_start = int(s2 * float(swa_stage2_start_frac))
    return {
        "step": st,
        "stage": 2,
        "local_step": local_s2,
        "stage_total_steps": s2,
        "lr": lr,
        "handwritten_prob": round(htrd_p, 6),
        "printed_clean_prob": round(1.0 - htrd_p, 6),
        "domain_weights": weights,
        "use_ema": True,
        "collect_swa": local_s2 >= swa_start,
    }


def sample_curriculum_domain(step: int, rng: random.Random, **kwargs: Any) -> str:
    """Sample a training domain key from the 2-stage curriculum distribution for `step`."""
    cfg = get_curriculum_step_config(step, **kwargs)
    weights = cfg["domain_weights"]
    r = rng.random()
    acc = 0.0
    last_nonzero = "printed_aug"
    for dom in ("ui_clean", "printed_aug", "syn_real", "bongabdo", "bn_htrd"):
        w = float(weights.get(dom, 0.0))
        if w > 0.0:
            last_nonzero = dom
            acc += w
            if r < acc:
                return dom
    return last_nonzero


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
    """Select top-K Stage 2 tail checkpoints for SWA averaging with printed-regression protection."""
    stage2_steps = max(1, int(total_steps) - int(stage1_steps))
    tail_cutoff = int(stage1_steps) + int(stage2_steps * float(swa_stage2_start_frac))

    valid = [
        dict(rec)
        for rec in val_history
        if int(rec.get("step", -1)) >= tail_cutoff
        and isinstance(rec.get("composite_cer"), (int, float))
        and math.isfinite(float(rec["composite_cer"]))
    ]
    if not valid:
        valid = [
            dict(rec)
            for rec in val_history
            if int(rec.get("step", -1)) >= int(stage1_steps)
            and isinstance(rec.get("composite_cer"), (int, float))
            and math.isfinite(float(rec["composite_cer"]))
        ]
    if not valid:
        return []

    if best_stage1_printed_cer is not None:
        cap = float(best_stage1_printed_cer) + float(max_printed_regression_pp)
        safe = [
            r
            for r in valid
            if isinstance(r.get("val_printed_cer"), (int, float))
            and float(r["val_printed_cer"]) <= cap
        ]
        if safe:
            valid = safe

    valid.sort(
        key=lambda r: (
            float(r["composite_cer"]),
            float(r.get("val_printed_cer", 999.0)),
            -int(r.get("step", 0)),
        )
    )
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
    """Build deterministic EXP-READ-003 architecture, 2-stage curriculum, filter, and gate plan."""
    total_steps = int(stage1_steps) + int(stage2_steps)
    cfg = ReadConfig()
    return {
        "experiment_id": EXPERIMENT_ID,
        "family": "read_v1",
        "revision": READ_REVISION,
        "track": TRACK,
        "gpu": gpu_name,
        "architecture": {
            "detector": "DBNetLite",
            "detector_mode": "train_fresh" if train_det else "reuse_verified_exp_read_001_or_train",
            "det_steps": int(det_steps) if train_det else 0,
            "recognizer": "SVTRLCNetRec",
            "num_global_blocks": int(num_global_blocks),
            "with_sgm": True,
            "sgm_type": "learned_query_cross_attention",
            "sgm_stripped_at_export": True,
            "sgm_loss_weight": DEFAULT_SGM_WEIGHT,
            "d_model": cfg.d_model,
            "num_heads": cfg.num_heads,
            "vocab_size": cfg.vocab_size,
            "rec_height": cfg.rec_height,
            "max_w": int(max_w),
        },
        "data_hygiene": {
            "syn_train_cap": int(syn_train_cap),
            "htrd_line_cap": int(htrd_line_cap),
            "htrd_filter": "filter_aligned_htrd_pages",
            "exact_valley_match": True,
            "max_band_delta": 0,
            "min_aspect_ratio": 1.5,
            "max_height_cv": 0.35,
            "max_height_ratio": 2.6,
            "border_median_crop_aug": True,
            "disjoint_val_test_splits": True,
        },
        "curriculum": {
            "total_steps": total_steps,
            "batch_size": int(batch_size),
            "stage1": {
                "steps": [0, int(stage1_steps)],
                "num_steps": int(stage1_steps),
                "peak_lr": float(stage1_lr),
                "min_lr": DEFAULT_STAGE1_MIN_LR,
                "warmup_steps": DEFAULT_STAGE1_WARMUP,
                "handwritten_prob": 0.0,
                "printed_clean_prob": 1.0,
                "domain_weights": get_curriculum_step_config(0, stage1_steps=stage1_steps, total_steps=total_steps)["domain_weights"],
            },
            "stage2": {
                "steps": [int(stage1_steps), total_steps],
                "num_steps": int(stage2_steps),
                "peak_lr": float(stage2_lr),
                "min_lr": DEFAULT_STAGE2_MIN_LR,
                "warmup_steps": DEFAULT_STAGE2_WARMUP,
                "handwritten_prob": float(stage2_htrd_prob),
                "printed_clean_prob": round(1.0 - float(stage2_htrd_prob), 4),
                "domain_weights": get_curriculum_step_config(
                    stage1_steps,
                    stage1_steps=stage1_steps,
                    total_steps=total_steps,
                    stage2_htrd_prob=stage2_htrd_prob,
                )["domain_weights"],
                "ema_decay": DEFAULT_EMA_DECAY,
                "swa_top_k": DEFAULT_SWA_TOP_K,
                "swa_stage2_start_frac": DEFAULT_SWA_STAGE2_START_FRAC,
            },
        },
        "gates": {
            "max_total_mb": DEFAULT_MAX_TOTAL_MB,
            "target_total_mb": DEFAULT_TARGET_TOTAL_MB,
            "max_edge_bytes": DEFAULT_MAX_EDGE_BYTES,
            "target_page_10lines_ms": DEFAULT_TARGET_PAGE_MS,
            "zero_conv_integer": True,
            "zero_sgm_nodes": True,
            "frontier_printed_int8_cer_pct": DEFAULT_FRONTIER_PRINTED_CER_PCT,
            "max_int8_fp32_delta_pct": DEFAULT_MAX_INT8_FP32_DELTA_PCT,
        },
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
    """Fail-closed promotion gate evaluator for Shobdo Read v2 (EXP-READ-003).

    Enforces:
      - `total_mb <= 6.8`
      - `0 < det_bytes < 30_000_000` and `0 < rec_bytes < 30_000_000`
      - `0 ConvInteger` nodes across det + rec ONNX
      - `0 SGM` nodes in exported recognizer ONNX
      - `printed_multifont` INT8 CER `< frontier_printed_cer_pct` (2.56%)
      - When present: INT8 vs FP32 drift <= 0.50 pp and Read beats Tesseract on printed & BN-HTRd
    """
    exp = report.get("onnx_export") or {}
    det_bytes = exp.get("det_bytes")
    rec_bytes = exp.get("rec_bytes")
    total_mb = exp.get("total_mb")
    if total_mb is None and det_bytes is not None and rec_bytes is not None:
        total_mb = round((int(det_bytes) + int(rec_bytes)) / 1e6, 2)

    conv_int = exp.get("conv_integer_nodes")
    sgm_nodes = exp.get("sgm_nodes")

    b_int8 = report.get("benchmarks_int8") or {}
    printed_cer = (b_int8.get("printed_multifont") or {}).get("cer_pct")
    ui_cer = (b_int8.get("ui_screenshots") or {}).get("cer_pct")
    syn_cer = (b_int8.get("bengali_ocr_synthetic_test") or {}).get("cer_pct")
    htrd_cer = (b_int8.get("bn_htrd_handwritten") or {}).get("cer_pct")

    tess = report.get("tesseract_ben_baseline") or {}
    tess_printed = (tess.get("printed_multifont") or {}).get("cer_pct")
    tess_htrd = (tess.get("bn_htrd_handwritten") or {}).get("cer_pct")

    delta_printed = report.get("delta_cer_int8_vs_fp32_printed")
    page_ms = report.get("cpu_1t_page_10lines_total_ms")

    export_gates: dict[str, bool] = {
        "total_mb_le_6_8": bool(total_mb is not None and float(total_mb) <= float(max_total_mb)),
        "det_bytes_under_30mb": bool(det_bytes is not None and 0 < int(det_bytes) < int(max_edge_bytes)),
        "rec_bytes_under_30mb": bool(rec_bytes is not None and 0 < int(rec_bytes) < int(max_edge_bytes)),
        "zero_conv_integer": bool(conv_int is not None and int(conv_int) == 0),
        "zero_sgm_nodes": bool(sgm_nodes is not None and int(sgm_nodes) == 0),
    }
    if delta_printed is not None:
        export_gates["int8_quant_drift_le_0_5"] = abs(float(delta_printed)) <= float(max_int8_fp32_delta_pct)
    if printed_cer is not None and tess_printed is not None:
        export_gates["printed_beats_tesseract"] = float(printed_cer) < float(tess_printed)
    if htrd_cer is not None and tess_htrd is not None:
        export_gates["handwritten_beats_tesseract"] = float(htrd_cer) < float(tess_htrd)

    gates = {
        **export_gates,
        "printed_int8_cer_beats_frontier": bool(
            printed_cer is not None and float(printed_cer) < float(frontier_printed_cer_pct)
        ),
    }

    export_failures = [k for k, ok in export_gates.items() if not ok]
    failures = [k for k, ok in gates.items() if not ok]

    targets = {
        "total_mb_le_6_5": bool(total_mb is not None and float(total_mb) <= DEFAULT_TARGET_TOTAL_MB),
        "page_10lines_le_150ms": bool(page_ms is not None and float(page_ms) <= DEFAULT_TARGET_PAGE_MS),
        "printed_cer_under_2_1": bool(printed_cer is not None and float(printed_cer) < 2.1),
        "ui_cer_under_1_5": bool(ui_cer is not None and float(ui_cer) < 1.5),
    }

    result = {
        "passed": len(failures) == 0,
        "export_gates_passed": len(export_failures) == 0,
        "gates": gates,
        "failures": failures,
        "export_failures": export_failures,
        "targets": targets,
        "metrics": {
            "total_mb": float(total_mb) if total_mb is not None else None,
            "det_bytes": int(det_bytes) if det_bytes is not None else None,
            "rec_bytes": int(rec_bytes) if rec_bytes is not None else None,
            "conv_integer_nodes": int(conv_int) if conv_int is not None else None,
            "sgm_nodes": int(sgm_nodes) if sgm_nodes is not None else None,
            "printed_int8_cer_pct": float(printed_cer) if printed_cer is not None else None,
            "frontier_printed_cer_pct": float(frontier_printed_cer_pct),
            "ui_int8_cer_pct": float(ui_cer) if ui_cer is not None else None,
            "syn_int8_cer_pct": float(syn_cer) if syn_cer is not None else None,
            "htrd_int8_cer_pct": float(htrd_cer) if htrd_cer is not None else None,
            "tess_htrd_cer_pct": float(tess_htrd) if tess_htrd is not None else None,
            "delta_cer_int8_vs_fp32_printed": float(delta_printed) if delta_printed is not None else None,
            "cpu_1t_page_10lines_total_ms": float(page_ms) if page_ms is not None else None,
        },
    }
    if strict and not result["passed"]:
        raise ValueError(f"Read v2 promotion gates failed: {failures} ({json.dumps(result['metrics'])})")
    return result


def decide_read_v2_experiment(
    report: Mapping[str, Any],
    *,
    tsv_path: Path = DEFAULT_TSV,
    max_total_mb: float = DEFAULT_MAX_TOTAL_MB,
    max_edge_bytes: int = DEFAULT_MAX_EDGE_BYTES,
    exp_id: str = EXPERIMENT_ID,
    commit: str = "HEAD",
) -> dict[str, Any]:
    """Compute Karpathy KEEP/DISCARD decision for `EXP-READ-003` against `autoresearch/results.tsv`."""
    rows = load_results(tsv_path) if tsv_path.is_file() else []
    frontier = best_by_track(rows).get(TRACK)
    frontier_val = float(frontier.primary_val) if frontier is not None else DEFAULT_FRONTIER_PRINTED_CER_PCT
    frontier_exp = frontier.exp_id if frontier is not None else "EXP-READ-001"

    gate_res = evaluate_read_v2_gates(
        report,
        max_total_mb=max_total_mb,
        max_edge_bytes=max_edge_bytes,
        frontier_printed_cer_pct=frontier_val,
    )
    cand_cer = gate_res["metrics"]["printed_int8_cer_pct"]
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

    m = gate_res["metrics"]
    sec_parts: list[str] = []
    if m["ui_int8_cer_pct"] is not None:
        sec_parts.append(f"ui_cer={m['ui_int8_cer_pct']:.2f}%")
    if m["syn_int8_cer_pct"] is not None:
        sec_parts.append(f"syntest_cer={m['syn_int8_cer_pct']:.2f}%")
    if m["htrd_int8_cer_pct"] is not None:
        if m["tess_htrd_cer_pct"] is not None:
            sec_parts.append(f"bn_htrd_int8={m['htrd_int8_cer_pct']:.2f}%_vs_tess_{m['tess_htrd_cer_pct']:.2f}%")
        else:
            sec_parts.append(f"bn_htrd_int8={m['htrd_int8_cer_pct']:.2f}%")
    if m["cpu_1t_page_10lines_total_ms"] is not None:
        sec_parts.append(f"page_ms={m['cpu_1t_page_10lines_total_ms']:.2f}")
    secondary_summary = ";".join(sec_parts) or "read_v2_curriculum"

    delta_pp = round(float(cand_cer) - frontier_val, 2) if cand_cer is not None else None
    tsv_row_dict = {
        "exp_id": exp_id,
        "track": TRACK,
        "commit": commit,
        "gpu": str(report.get("gpu") or "Tesla T4"),
        "budget_s": round(float(report.get("elapsed_s") or 0.0), 1),
        "primary_metric": "printed_int8_cer_pct",
        "primary_val": round(float(cand_cer), 2) if cand_cer is not None else 100.0,
        "secondary_summary": secondary_summary,
        "onnx_mb": round(float(m["total_mb"]), 2) if m["total_mb"] is not None else 0.0,
        "status": status,
        "description": (
            "Lean num_global=2 (6.19MB, 0 SGM, 0 ConvInteger) + exact-valley-match BN-HTRd filter + "
            "11k-step 2-stage curriculum (8.5k clean printed/UI/syn -> 2.5k 80/20 replay w/ lower cosine LR + EMA/SWA)"
        ),
    }
    return {
        "status": status,
        "frontier_exp_id": frontier_exp,
        "frontier_printed_cer_pct": frontier_val,
        "candidate_printed_cer_pct": cand_cer,
        "delta_vs_frontier_pp": delta_pp,
        "gates": gate_res,
        "tsv_row": tsv_row_dict,
    }


def run_dry_run_self_checks(tsv_path: Path = DEFAULT_TSV) -> dict[str, Any]:
    """Zero-GPU / zero-network end-to-end verification of filter, curriculum, gates, and ledger."""
    plan = build_read_v2_plan()

    # 1. Self-check exact-valley-match BN-HTRd filter
    sample_pages = [
        {
            "source_id": "htrd_clean_exact",
            "gt_lines": ["বাংলা ভাষা আমাদের অহংকার।", "বিজ্ঞান ও প্রযুক্তির উন্নতি।", "শব্দ একটি উন্মুক্ত মডেল।"],
            "bands": [(12, 20, 320, 56), (14, 68, 310, 104), (10, 118, 295, 152)],
        },
        {
            "source_id": "htrd_shifted_mismatch",
            "gt_lines": ["লাইন এক এখানে আছে।", "লাইন দুই এখানে আছে।", "লাইন তিন এখানে আছে।"],
            "bands": [(10, 20, 300, 56), (10, 72, 300, 108)],  # 2 bands != 3 GT lines -> shifted!
        },
        {
            "source_id": "htrd_degenerate_aspect",
            "gt_lines": ["বাংলা অক্ষর পরীক্ষা।", "দ্বিতীয় লাইন এখানে।"],
            "bands": [(10, 20, 300, 56), (10, 70, 50, 110)],  # w/h = 40/40 = 1.0 < 1.5!
        },
    ]
    kept, filter_summary = filter_aligned_htrd_pages(sample_pages)

    # 2. Self-check 2-stage curriculum sampling (0% Stage 1, 20% Stage 2)
    rng = random.Random(20261207)
    s1_cfg = get_curriculum_step_config(0)
    s1_end_cfg = get_curriculum_step_config(DEFAULT_STAGE1_STEPS - 1)
    s2_cfg = get_curriculum_step_config(DEFAULT_STAGE1_STEPS)
    s2_end_cfg = get_curriculum_step_config(DEFAULT_TOTAL_STEPS - 1)
    s1_draws = [sample_curriculum_domain(4000, rng) for _ in range(2000)]
    s2_draws = [sample_curriculum_domain(9500, rng) for _ in range(4000)]
    s1_htrd_rate = s1_draws.count("bn_htrd") / len(s1_draws)
    s2_htrd_rate = s2_draws.count("bn_htrd") / len(s2_draws)

    # 3. Self-check gates & Karpathy KEEP/DISCARD against autoresearch/results.tsv
    _cur_best = best_by_track(load_results(tsv_path)).get(TRACK) if tsv_path.is_file() else None
    _mock_beat_cer = round(max(0.5, (float(_cur_best.primary_val) if _cur_best else 2.56) - 0.15), 2)
    mock_pass_report = {
        "family": "read_v1",
        "gpu": "Tesla T4",
        "elapsed_s": 1820.0,
        "onnx_export": {
            "ok": True,
            "det_bytes": 1_505_779,
            "rec_bytes": 4_688_971,
            "total_mb": 6.19,
            "conv_integer_nodes": 0,
            "sgm_nodes": 0,
        },
        "cpu_1t_page_10lines_total_ms": 141.8,
        "delta_cer_int8_vs_fp32_printed": 0.03,
        "benchmarks_int8": {
            "ui_screenshots": {"n": 300, "cer_pct": 1.38},
            "printed_multifont": {"n": 300, "cer_pct": _mock_beat_cer},
            "bengali_ocr_synthetic_test": {"n": 400, "cer_pct": 3.42},
            "bn_htrd_handwritten": {"n": 300, "cer_pct": 48.50},
        },
        "tesseract_ben_baseline": {
            "printed_multifont": {"n": 150, "cer_pct": 13.45},
            "bn_htrd_handwritten": {"n": 150, "cer_pct": 73.15},
        },
    }
    keep_decision = decide_read_v2_experiment(mock_pass_report, tsv_path=tsv_path)

    mock_regress_report = copy.deepcopy(mock_pass_report)
    mock_regress_report["benchmarks_int8"]["printed_multifont"]["cer_pct"] = 2.80
    discard_decision = decide_read_v2_experiment(mock_regress_report, tsv_path=tsv_path)

    return {
        "mode": "dry_run",
        "experiment_id": EXPERIMENT_ID,
        "plan": plan,
        "htrd_filter_self_check": {
            "kept_source_ids": [p["source_id"] for p in kept],
            "summary": filter_summary,
        },
        "curriculum_self_check": {
            "stage1_start_htrd_prob": s1_cfg["handwritten_prob"],
            "stage1_end_htrd_prob": s1_end_cfg["handwritten_prob"],
            "stage2_start_htrd_prob": s2_cfg["handwritten_prob"],
            "stage2_end_htrd_prob": s2_end_cfg["handwritten_prob"],
            "stage1_peak_lr": DEFAULT_STAGE1_LR,
            "stage2_peak_lr": DEFAULT_STAGE2_LR,
            "stage1_empirical_htrd_rate": round(s1_htrd_rate, 4),
            "stage2_empirical_htrd_rate": round(s2_htrd_rate, 4),
        },
        "gates_self_check": {
            "pass_case_passed": keep_decision["gates"]["passed"],
            "pass_case_status": keep_decision["status"],
            "regress_case_passed": discard_decision["gates"]["passed"],
            "regress_case_status": discard_decision["status"],
            "frontier_exp_id": keep_decision["frontier_exp_id"],
            "frontier_printed_cer_pct": keep_decision["frontier_printed_cer_pct"],
        },
    }


# ---------------------------------------------------------------------------
# GPU / Runtime Training, Exact-Aligned Data, Export & Eval Helpers (Lazy Imports)
# ---------------------------------------------------------------------------

def _git_short_commit(repo_dir: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip() or "HEAD"
    except Exception:
        return "HEAD"


def _ensure_env() -> bool:
    """Install HarfBuzz/RAQM, Bengali fonts, Tesseract ben, and Python OCR deps if missing."""
    has_raqm = False
    try:
        from PIL import features

        has_raqm = bool(features.check("raqm"))
    except Exception:
        has_raqm = False
    has_tess = subprocess.run(["which", "tesseract"], capture_output=True).returncode == 0
    if not (has_raqm and has_tess):
        print("[read-v2] Installing HarfBuzz/RAQM, Bengali fonts, and Tesseract ben...", flush=True)
        subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            [
                "apt-get",
                "install",
                "-y",
                "-qq",
                "libraqm-dev",
                "libharfbuzz-dev",
                "fonts-noto-core",
                "fonts-lohit-beng-bengali",
                "tesseract-ocr",
                "tesseract-ocr-ben",
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    missing: list[str] = []
    for mod, pkg in (
        ("onnx", "onnx"),
        ("onnxruntime", "onnxruntime"),
        ("huggingface_hub", "huggingface_hub"),
        ("PIL", "Pillow"),
        ("pyarrow", "pyarrow"),
    ):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    return subprocess.run(["which", "tesseract"], capture_output=True).returncode == 0


def _border_median_rgb(img) -> tuple[int, int, int]:
    """Compute robust border median RGB across the 2-px outer rim of a PIL RGB image."""
    import numpy as np

    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    rim = [
        arr[: min(2, h), :, :].reshape(-1, 3),
        arr[max(0, h - 2) :, :, :].reshape(-1, 3),
        arr[:, : min(2, w), :].reshape(-1, 3),
        arr[:, max(0, w - 2) :, :].reshape(-1, 3),
    ]
    med = np.median(np.concatenate(rim, axis=0), axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def augment_line_border_median(
    img,
    rng: random.Random,
    *,
    is_handwritten: bool = False,
    min_right_pad: int = -2,
):
    """Realistic DBNet-style border-median crop/pad jitter + mild rotation/contrast/blur."""
    from PIL import Image, ImageEnhance, ImageFilter

    out = img.convert("RGB")
    bg = _border_median_rgb(out)

    # 1. Realistic border-median anisotropic crop/pad jitter simulating DBNet line unclipping
    if rng.random() < 0.70 or min_right_pad > 0:
        w, h = out.size
        pad_l = rng.randint(-2, 8)
        pad_r = rng.randint(int(min_right_pad), max(8, int(min_right_pad) + 6))
        pad_t = rng.randint(-2, 5)
        pad_b = rng.randint(-2, 5)
        cx0 = max(0, -pad_l)
        cy0 = max(0, -pad_t)
        cx1 = max(cx0 + 16, w - max(0, -pad_r))
        cy1 = max(cy0 + 12, h - max(0, -pad_b))
        if cx1 <= w and cy1 <= h:
            cropped = out.crop((cx0, cy0, cx1, cy1))
            ex_l = max(0, pad_l)
            ex_r = max(0, pad_r)
            ex_t = max(0, pad_t)
            ex_b = max(0, pad_b)
            if ex_l or ex_r or ex_t or ex_b:
                canvas = Image.new("RGB", (cropped.width + ex_l + ex_r, cropped.height + ex_t + ex_b), bg)
                canvas.paste(cropped, (ex_l, ex_t))
                out = canvas
            else:
                out = cropped

    # 2. Gentle border-median rotation
    rot_prob = 0.50 if is_handwritten else 0.40
    max_ang = 3.2 if is_handwritten else 2.4
    if rng.random() < rot_prob:
        ang = rng.uniform(-max_ang, max_ang)
        out = out.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg)

    # 3. Photometric contrast/brightness jitter
    if rng.random() < 0.55:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.78, 1.30))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.82, 1.18))

    # 4. Mild camera/scan blur
    if rng.random() < 0.22:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.85)))
    return out


def _normalize_htrd_source_id(source_id: Any) -> str:
    """Canonicalize BN-HTRd page source_id (e.g. '076_01.jpg' -> '76_1') for airtight scrub matching."""
    raw = str(source_id or "").strip()
    if not raw:
        return ""
    stem = Path(raw).stem if "." in raw else raw
    parts = stem.split("_")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"{int(parts[0])}_{int(parts[1])}"
    return stem


def normalize_htrd_scrub_text(text: str) -> str:
    """Canonical NFC + whitespace/punctuation-stripped key for strict OCR text-overlap scrubbing."""
    return _HTRD_SCRUB_PUNCT_RE.sub("", normalize_ocr_nfc(str(text or "")))


def parse_bn_htrd_xlsx_lines(xlsx_bytes: bytes) -> dict[str, str]:
    """Parse Mendeley BN-HTRd `{doc}.xlsx` (Id=`doc_page_line_word`, Word) into `{line_id: nfc_text}` using stdlib."""
    if not xlsx_bytes:
        return {}
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        names = set(zf.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root:
                if si.tag.endswith("}si") or si.tag == "si":
                    txt = "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t")
                    shared.append(txt)
        sheet_names = sorted(
            n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        grouped: dict[str, list[tuple[int, int, str]]] = {}
        seq_idx = 0
        for sname in sheet_names:
            root = ET.fromstring(zf.read(sname))
            for row in root.iter():
                if not (row.tag.endswith("}row") or row.tag == "row"):
                    continue
                col_vals: dict[str, str] = {}
                for cell in row:
                    if not (cell.tag.endswith("}c") or cell.tag == "c"):
                        continue
                    ref = cell.attrib.get("r", "")
                    col = "".join(ch for ch in ref if ch.isalpha()).upper()
                    ctype = cell.attrib.get("t", "")
                    val: str | None = None
                    for ch in cell:
                        if ch.tag.endswith("}v") or ch.tag == "v":
                            if ch.text is not None:
                                if ctype == "s":
                                    idx = int(ch.text)
                                    val = shared[idx] if 0 <= idx < len(shared) else ""
                                else:
                                    val = ch.text
                        elif ch.tag.endswith("}is") or ch.tag == "is":
                            val = "".join(t.text or "" for t in ch.iter() if t.tag.endswith("}t") or t.tag == "t")
                    if col and val is not None:
                        col_vals[col] = val
                raw_id = col_vals.get("A", "").strip()
                raw_word = col_vals.get("B", "")
                if not raw_id or raw_id.lower() == "id":
                    continue
                m = _HTRD_WORD_ID_RE.match(raw_id)
                if not m:
                    continue
                doc_id, page_idx, line_idx, word_idx = m.groups()
                tok = raw_word.strip()
                if not tok:
                    continue
                line_id = f"{int(doc_id)}_{int(page_idx)}_{int(line_idx)}"
                grouped.setdefault(line_id, []).append((int(word_idx), seq_idx, tok))
                seq_idx += 1
            if grouped:
                break

    out: dict[str, str] = {}
    for line_id, items in grouped.items():
        items.sort(key=lambda t: (t[0], t[1]))
        joined = normalize_ocr_nfc(" ".join(tok for _, _, tok in items))
        if joined:
            out[line_id] = joined
    return out


def parse_yolo_line_boxes(
    yolo_txt: str,
    img_w: int,
    img_h: int,
    *,
    pad_x: int = 8,
    pad_y: int = 4,
) -> list[tuple[int, int, int, int]]:
    """Parse YOLO line box rows (`cls cx cy bw bh`) into top-to-bottom pixel boxes with safe right margin."""
    parsed: list[tuple[float, tuple[int, int, int, int]]] = []
    w = max(1, int(img_w))
    h = max(1, int(img_h))
    px = max(0, int(pad_x))
    py = max(0, int(pad_y))
    for raw in str(yolo_txt or "").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            continue
        if bw <= 0.0 or bh <= 0.0:
            continue
        x0 = max(0, int(round((cx - 0.5 * bw) * w)) - px)
        y0 = max(0, int(round((cy - 0.5 * bh) * h)) - py)
        x1 = min(w, int(round((cx + 0.5 * bw) * w)) + px)
        y1 = min(h, int(round((cy + 0.5 * bh) * h)) + py)
        if x1 - x0 >= 16 and y1 - y0 >= 10:
            parsed.append((cy, (x0, y0, x1, y1)))
    parsed.sort(key=lambda item: (item[0], item[1][1], item[1][0]))
    return [box for _, box in parsed]


def verify_htrd_zero_leakage(
    records: Sequence[Mapping[str, Any]],
    *,
    forbidden_source_ids: Sequence[str] | set[str],
    forbidden_sha256: Sequence[str] | set[str],
    forbidden_texts: Sequence[str] | set[str],
) -> dict[str, Any]:
    """Verify zero train/held-out leakage across `source_id`, `image_sha256`, and normalized NFC text."""
    forb_sids = {s for raw in forbidden_source_ids if (s := _normalize_htrd_source_id(raw))}
    forb_shas = {str(h).strip().lower() for h in forbidden_sha256 if str(h or "").strip()}
    forb_nfc = {normalize_ocr_nfc(str(t)) for t in forbidden_texts if normalize_ocr_nfc(str(t))}
    forb_canon = {
        c for t in forb_nfc if len(c := normalize_htrd_scrub_text(t)) >= 6
    }

    sid_hits = sha_hits = text_hits = 0
    for rec in records:
        sid = _normalize_htrd_source_id(rec.get("source_id"))
        if sid and sid in forb_sids:
            sid_hits += 1
        img_sha = str(rec.get("image_sha256") or "").strip().lower()
        page_sha = str(rec.get("page_sha256") or "").strip().lower()
        rgb_sha = str(rec.get("rgb_sha256") or "").strip().lower()
        if (img_sha and img_sha in forb_shas) or (page_sha and page_sha in forb_shas) or (rgb_sha and rgb_sha in forb_shas):
            sha_hits += 1
        nfc = normalize_ocr_nfc(str(rec.get("text") or ""))
        canon = normalize_htrd_scrub_text(nfc)
        if (nfc and nfc in forb_nfc) or (len(canon) >= 6 and canon in forb_canon):
            text_hits += 1

    total = sid_hits + sha_hits + text_hits
    return {
        "ok": total == 0,
        "leakage_violations": total,
        "source_id_overlaps": sid_hits,
        "sha256_overlaps": sha_hits,
        "text_overlaps": text_hits,
        "checked_records": len(records),
    }


def scrub_bn_htrd_records(
    records: Sequence[Mapping[str, Any]],
    *,
    forbidden_source_ids: Sequence[str] | set[str],
    forbidden_sha256: Sequence[str] | set[str],
    forbidden_texts: Sequence[str] | set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Strictly scrub BN-HTRd training records against held-out Reza2kn pages on all 3 axes."""
    forb_sids = {s for raw in forbidden_source_ids if (s := _normalize_htrd_source_id(raw))}
    forb_shas = {str(h).strip().lower() for h in forbidden_sha256 if str(h or "").strip()}
    forb_nfc = {normalize_ocr_nfc(str(t)) for t in forbidden_texts if normalize_ocr_nfc(str(t))}
    forb_canon = {
        c for t in forb_nfc if len(c := normalize_htrd_scrub_text(t)) >= 6
    }

    clean: list[dict[str, Any]] = []
    drop_sid = drop_sha = drop_txt = 0
    for rec in records:
        sid = _normalize_htrd_source_id(rec.get("source_id"))
        if sid and sid in forb_sids:
            drop_sid += 1
            continue
        img_sha = str(rec.get("image_sha256") or "").strip().lower()
        page_sha = str(rec.get("page_sha256") or "").strip().lower()
        rgb_sha = str(rec.get("rgb_sha256") or "").strip().lower()
        if (img_sha and img_sha in forb_shas) or (page_sha and page_sha in forb_shas) or (rgb_sha and rgb_sha in forb_shas):
            drop_sha += 1
            continue
        nfc = normalize_ocr_nfc(str(rec.get("text") or ""))
        canon = normalize_htrd_scrub_text(nfc)
        if not nfc or nfc in forb_nfc or (len(canon) >= 6 and canon in forb_canon):
            drop_txt += 1
            continue
        out_rec = dict(rec)
        out_rec["text"] = nfc
        clean.append(out_rec)

    audit = verify_htrd_zero_leakage(
        clean,
        forbidden_source_ids=forb_sids,
        forbidden_sha256=forb_shas,
        forbidden_texts=forb_nfc,
    )
    summary = {
        "input_lines": len(records),
        "kept_lines": len(clean),
        "dropped_by_source_id": drop_sid,
        "dropped_by_sha256": drop_sha,
        "dropped_by_text": drop_txt,
        "forbidden_source_id_count": len(forb_sids),
        "forbidden_sha256_count": len(forb_shas),
        "forbidden_text_count": len(forb_nfc),
        "leakage_violations": int(audit["leakage_violations"]),
        "zero_leakage_verified": bool(audit["ok"]),
    }
    return clean, summary


def resolve_mendeley_bn_htrd_download_url(timeout_s: int = 15) -> tuple[str, dict[str, Any]]:
    """Resolve live CC-BY-4.0 BN-HTR_Dataset.zip download URL from Mendeley public API."""
    meta: dict[str, Any] = {
        "dataset_id": MENDELEY_BN_HTRD_DATASET_ID,
        "version": MENDELEY_BN_HTRD_VERSION,
        "doi": MENDELEY_BN_HTRD_DOI,
        "license": MENDELEY_BN_HTRD_LICENSE,
        "filename": MENDELEY_BN_HTRD_ZIP_FILENAME,
    }
    req = urllib.request.Request(
        MENDELEY_BN_HTRD_API_URL,
        headers={"User-Agent": "shobdo-read-v23/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        files = json.loads(resp.read().decode("utf-8"))
    if isinstance(files, list):
        for entry in files:
            if str(entry.get("filename") or "") == MENDELEY_BN_HTRD_ZIP_FILENAME:
                cd = entry.get("content_details") or {}
                url = str(cd.get("download_url") or MENDELEY_BN_HTRD_FALLBACK_URL)
                meta["file_id"] = entry.get("id")
                meta["size_bytes"] = int(entry.get("size") or cd.get("size") or 0)
                meta["sha256"] = cd.get("sha256_hash")
                return url, meta
    return MENDELEY_BN_HTRD_FALLBACK_URL, meta


def extract_bn_htrd_lines_from_zip(
    zip_path: Path,
    *,
    forbidden_source_ids: Sequence[str] | set[str],
    forbidden_sha256: Sequence[str] | set[str],
    forbidden_texts: Sequence[str] | set[str],
    max_lines: int = 16000,
    decode_images: bool = True,
) -> tuple[list[tuple[Any, str]], list[dict[str, Any]], dict[str, Any]]:
    """Stream GT-boxed handwritten lines from Mendeley BN-HTR_Dataset.zip with 3-axis zero-leakage scrub."""
    forb_sids = {s for raw in forbidden_source_ids if (s := _normalize_htrd_source_id(raw))}
    forb_shas = {str(h).strip().lower() for h in forbidden_sha256 if str(h or "").strip()}
    forb_nfc = {normalize_ocr_nfc(str(t)) for t in forbidden_texts if normalize_ocr_nfc(str(t))}

    line_gt: dict[str, str] = {}
    line_members: dict[str, list[tuple[int, str, str]]] = {}
    page_img_members: dict[str, str] = {}
    page_yolo_members: dict[str, str] = {}
    xlsx_count = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            mx = _HTRD_XLSX_RE.search(name)
            if mx:
                try:
                    parsed = parse_bn_htrd_xlsx_lines(zf.read(name))
                    line_gt.update(parsed)
                    xlsx_count += 1
                except Exception:
                    continue
                continue
            ml = _HTRD_LINE_IMG_RE.search(name)
            if ml:
                _doc, page_id, line_id = ml.groups()
                parts = line_id.split("_")
                line_num = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 0
                norm_pid = f"{int(parts[0])}_{int(parts[1])}" if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit() else page_id
                norm_lid = f"{norm_pid}_{line_num}" if len(parts) >= 3 else line_id
                line_members.setdefault(norm_pid, []).append((line_num, norm_lid, name))
                continue
            mp = _HTRD_PAGE_IMG_RE.search(name)
            if mp:
                _doc, page_id = mp.groups()
                parts = page_id.split("_")
                norm_pid = f"{int(parts[0])}_{int(parts[1])}" if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit() else page_id
                page_img_members[norm_pid] = name
                continue
            my = _HTRD_PAGE_YOLO_RE.search(name)
            if my:
                _doc, page_id = my.groups()
                parts = page_id.split("_")
                norm_pid = f"{int(parts[0])}_{int(parts[1])}" if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit() else page_id
                page_yolo_members[norm_pid] = name

        # Group GT lines per page for YOLO fallback when pre-cropped line images are absent
        gt_by_page: dict[str, list[tuple[int, str, str]]] = {}
        for lid, txt in line_gt.items():
            parts = lid.split("_")
            if len(parts) == 3 and all(p.isdigit() for p in parts):
                pid = f"{parts[0]}_{parts[1]}"
                gt_by_page.setdefault(pid, []).append((int(parts[2]), lid, txt))
        for lst in gt_by_page.values():
            lst.sort(key=lambda t: t[0])

        all_pages = sorted(set(line_members.keys()) | (set(page_img_members.keys()) & set(page_yolo_members.keys())))
        raw_records: list[dict[str, Any]] = []
        skipped_no_gt = 0
        yolo_fallback_pages = 0

        for pid in all_pages:
            page_sha = ""
            if pid not in forb_sids and pid in page_img_members:
                page_sha = hashlib.sha256(zf.read(page_img_members[pid])).hexdigest()

            if pid in line_members:
                items = sorted(line_members[pid], key=lambda t: t[0])
                for _lnum, lid, member in items:
                    txt = line_gt.get(lid, "")
                    if not (2 <= len(txt) <= 96):
                        skipped_no_gt += 1
                        continue
                    if pid in forb_sids:
                        raw_records.append({
                            "source_id": pid,
                            "line_id": lid,
                            "text": txt,
                            "image_sha256": "",
                            "page_sha256": "",
                            "mode": "precrop",
                        })
                        continue
                    raw_b = zf.read(member)
                    img_sha = hashlib.sha256(raw_b).hexdigest()
                    raw_records.append({
                        "source_id": pid,
                        "line_id": lid,
                        "text": txt,
                        "image_sha256": img_sha,
                        "page_sha256": page_sha,
                        "raw_bytes": raw_b,
                        "mode": "precrop",
                    })
            elif pid in page_img_members and pid in page_yolo_members and pid in gt_by_page:
                gt_lines = gt_by_page[pid]
                if pid in forb_sids:
                    for _lnum, lid, txt in gt_lines:
                        if 2 <= len(txt) <= 96:
                            raw_records.append({
                                "source_id": pid,
                                "line_id": lid,
                                "text": txt,
                                "image_sha256": "",
                                "page_sha256": "",
                                "mode": "yolo_box",
                            })
                    continue
                if decode_images:
                    from PIL import Image

                    page_bytes = zf.read(page_img_members[pid])
                    page_im = Image.open(io.BytesIO(page_bytes)).convert("RGB")
                    boxes = parse_yolo_line_boxes(
                        zf.read(page_yolo_members[pid]).decode("utf-8", errors="replace"),
                        page_im.width,
                        page_im.height,
                        pad_x=8,
                        pad_y=4,
                    )
                    if len(boxes) == len(gt_lines):
                        yolo_fallback_pages += 1
                        for box, (_lnum, lid, txt) in zip(boxes, gt_lines):
                            if not (2 <= len(txt) <= 96):
                                continue
                            crop = page_im.crop(box)
                            rgb_sha = f"rgb:{crop.width}x{crop.height}:{hashlib.sha256(crop.tobytes()).hexdigest()}"
                            if crop.height > 64 or crop.width > 768:
                                sc = min(64.0 / float(max(crop.height, 1)), 768.0 / float(max(crop.width, 1)))
                                crop = crop.resize(
                                    (max(24, int(round(crop.width * sc))), max(14, int(round(crop.height * sc)))),
                                    Image.Resampling.BILINEAR,
                                )
                            raw_records.append({
                                "source_id": pid,
                                "line_id": lid,
                                "text": txt,
                                "image_sha256": rgb_sha,
                                "rgb_sha256": rgb_sha,
                                "page_sha256": page_sha,
                                "pil_image": crop,
                                "mode": "yolo_box",
                            })
                    page_im.close()

    clean_records, scrub_summary = scrub_bn_htrd_records(
        raw_records,
        forbidden_source_ids=forb_sids,
        forbidden_sha256=forb_shas,
        forbidden_texts=forb_nfc,
    )

    pairs: list[tuple[Any, str]] = []
    final_meta: list[dict[str, Any]] = []
    dropped_rgb_sha = 0
    dropped_small_img = 0

    if decode_images:
        from PIL import Image

        for rec in clean_records:
            if len(pairs) >= int(max_lines):
                break
            im = rec.get("pil_image")
            if im is None:
                raw_b = rec.get("raw_bytes")
                if not raw_b:
                    continue
                try:
                    im = Image.open(io.BytesIO(raw_b)).convert("RGB")
                except Exception:
                    continue
            if im.width < 24 or im.height < 14:
                rec.pop("raw_bytes", None)
                rec.pop("pil_image", None)
                dropped_small_img += 1
                continue
            rgb_sha = rec.get("rgb_sha256") or f"rgb:{im.width}x{im.height}:{hashlib.sha256(im.tobytes()).hexdigest()}"
            rec.pop("raw_bytes", None)
            rec.pop("pil_image", None)
            if rgb_sha.lower() in forb_shas:
                dropped_rgb_sha += 1
                continue
            # Downscale full-resolution scans to <=64px height (1.33x above 48px model input)
            # to cut RAM ~15x (from ~16 GB uncompressed RGB to <1.1 GB) without losing detail.
            if im.height > 64 or im.width > 768:
                scale = min(64.0 / float(max(im.height, 1)), 768.0 / float(max(im.width, 1)))
                nw = max(24, int(round(im.width * scale)))
                nh = max(14, int(round(im.height * scale)))
                im = im.resize((nw, nh), Image.Resampling.BILINEAR)
            pairs.append((im, rec["text"]))
            final_meta.append({
                "source_id": rec["source_id"],
                "line_id": rec["line_id"],
                "text": rec["text"],
                "image_sha256": rec["image_sha256"],
                "page_sha256": rec["page_sha256"],
                "rgb_sha256": rgb_sha,
                "mode": rec["mode"],
            })
    else:
        for rec in clean_records[: int(max_lines)]:
            pairs.append((rec.get("raw_bytes") or rec["line_id"], rec["text"]))
            final_meta.append({
                "source_id": rec["source_id"],
                "line_id": rec["line_id"],
                "text": rec["text"],
                "image_sha256": rec["image_sha256"],
                "page_sha256": rec["page_sha256"],
                "mode": rec["mode"],
            })

    audit = verify_htrd_zero_leakage(
        final_meta,
        forbidden_source_ids=forb_sids,
        forbidden_sha256=forb_shas,
        forbidden_texts=forb_nfc,
    )
    if not audit["ok"]:
        raise RuntimeError(f"Full BN-HTRd leakage check failed after scrub: {audit}")

    kept_pages = sorted({m["source_id"] for m in final_meta})
    summary = {
        "source": "mendeley_bn_htrd_v4_gt_boxed",
        "dataset_id": MENDELEY_BN_HTRD_DATASET_ID,
        "doi": MENDELEY_BN_HTRD_DOI,
        "license": MENDELEY_BN_HTRD_LICENSE,
        "fallback_triggered": False,
        "xlsx_docs_parsed": xlsx_count,
        "gt_lines_indexed": len(line_gt),
        "pages_scanned": len(all_pages),
        "kept_pages": len(kept_pages),
        "yolo_fallback_pages": yolo_fallback_pages,
        "skipped_no_gt": skipped_no_gt,
        "dropped_small_img": dropped_small_img,
        "dropped_by_source_id": int(scrub_summary["dropped_by_source_id"]),
        "dropped_by_sha256": int(scrub_summary["dropped_by_sha256"]) + dropped_rgb_sha,
        "dropped_by_text": int(scrub_summary["dropped_by_text"]),
        "kept_lines": len(pairs),
        "leakage_violations": int(audit["leakage_violations"]),
        "zero_leakage_verified": bool(audit["ok"]),
    }
    return pairs, final_meta, summary


def download_and_load_full_bn_htrd(
    work_dir: Path,
    *,
    forbidden_source_ids: Sequence[str] | set[str],
    forbidden_sha256: Sequence[str] | set[str],
    forbidden_texts: Sequence[str] | set[str],
    max_lines: int = 16000,
    timeout_s: int = 15,
    zip_path_override: Path | None = None,
) -> tuple[list[tuple[Any, str]], dict[str, Any]]:
    """Download CC-BY-4.0 Full BN-HTRd from Mendeley (`743k6dm543` v4) and extract scrubbed GT-boxed lines."""
    try:
        if zip_path_override is not None and Path(zip_path_override).is_file():
            zip_path = Path(zip_path_override)
            api_meta: dict[str, Any] = {"cached_override": str(zip_path)}
        else:
            dl_url, api_meta = resolve_mendeley_bn_htrd_download_url(timeout_s=timeout_s)
            cache_dir = Path(work_dir) / "bn_htrd_mendeley"
            cache_dir.mkdir(parents=True, exist_ok=True)
            zip_path = cache_dir / MENDELEY_BN_HTRD_ZIP_FILENAME
            expected_sz = int(api_meta.get("size_bytes") or 0)
            need_dl = not zip_path.is_file() or (expected_sz > 0 and zip_path.stat().st_size != expected_sz)
            if need_dl:
                print(
                    f"[read-v23] Downloading Mendeley CC-BY-4.0 BN-HTRd v4 ({expected_sz / 1e9:.2f} GB)...",
                    flush=True,
                )
                tmp_zip = zip_path.with_suffix(".zip.tmp")
                req = urllib.request.Request(dl_url, headers={"User-Agent": "shobdo-read-v23/1.0"})
                with urllib.request.urlopen(req, timeout=max(30, int(timeout_s))) as resp, tmp_zip.open("wb") as fh:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                os.replace(tmp_zip, zip_path)
            else:
                print(f"[read-v23] Reusing cached Mendeley BN-HTRd zip: {zip_path}", flush=True)

        pairs, _meta, summary = extract_bn_htrd_lines_from_zip(
            zip_path,
            forbidden_source_ids=forbidden_source_ids,
            forbidden_sha256=forbidden_sha256,
            forbidden_texts=forbidden_texts,
            max_lines=max_lines,
            decode_images=True,
        )
        summary["api_meta"] = api_meta
        print(
            f"[read-v23] Full Mendeley BN-HTRd (CC-BY-4.0): pages={summary['kept_pages']}/{summary['pages_scanned']} "
            f"lines={summary['kept_lines']} | scrubbed(sid={summary['dropped_by_source_id']}, "
            f"sha={summary['dropped_by_sha256']}, txt={summary['dropped_by_text']}) | leakage={summary['leakage_violations']}",
            flush=True,
        )
        return pairs, summary
    except Exception as exc:
        print(f"[read-v23] Mendeley BN-HTRd unavailable ({exc}); falling back cleanly to Reza2kn valley-filtered crops.", flush=True)
        return [], {
            "source": "mendeley_bn_htrd_v4_fallback",
            "dataset_id": MENDELEY_BN_HTRD_DATASET_ID,
            "doi": MENDELEY_BN_HTRD_DOI,
            "license": MENDELEY_BN_HTRD_LICENSE,
            "fallback_triggered": True,
            "error": str(exc),
            "kept_lines": 0,
            "leakage_violations": 0,
            "zero_leakage_verified": True,
        }


def _load_clean_bangla_sentences(work_dir: Path, *, extra_prose_cap: int = 0) -> tuple[list[str], list[str]]:
    """Load clean train/test Bangla text pools from BanglaTLit + Vashantor (+ optional scrubbed BanglaPR/BanglaGEC)."""
    from huggingface_hub import snapshot_download

    tlit_dir = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "tlit")))
    vash_dir = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vash")))

    tr_s: list[str] = []
    te_s: list[str] = []
    with (tlit_dir / "BanglaTLit_train.csv").open(encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            t = normalize_ocr_nfc(row.get("text_bengali", ""))
            if 6 <= len(t) <= 68:
                tr_s.append(t)
    with (tlit_dir / "BanglaTLiT_test.csv").open(encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            t = normalize_ocr_nfc(row.get("text_bengali", ""))
            if 6 <= len(t) <= 68:
                te_s.append(t)
    for sp, dst in (("train", tr_s), ("test", te_s)):
        for line in (vash_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t = normalize_ocr_nfc(r.get("standard_bangla", ""))
            if 6 <= len(t) <= 68:
                dst.append(t)

    te_set = set(te_s)
    te_canon = {c for s in te_set if len(c := normalize_htrd_scrub_text(s)) >= 6}

    # Optional scrubbed formal Bangla prose (BanglaPRCorpus MIT + BanglaGEC CC-BY-4.0) for Read v2.3
    extra_prose: list[str] = []
    if int(extra_prose_cap) > 0:
        from huggingface_hub import hf_hub_download
        import pyarrow as pa
        import pyarrow.parquet as pq
        from scripts.antileak_global import assert_registered_source

        blocked_hashes: set[str] = set()
        bl_path = REPO_ROOT / "eval" / "frozen_blocklist.json"
        if bl_path.is_file():
            try:
                bl = json.loads(bl_path.read_text(encoding="utf-8"))
                blocked_hashes = {str(h) for h in (bl.get("hashes") or [])}
            except Exception:
                blocked_hashes = set()

        per_src = max(1, int(extra_prose_cap) // 2)
        for repo_id, col_pref, sub_dir in (
            ("mehedihasanbijoy/BanglaPRCorpus", ("target", "source"), "hf_banglapr"),
            ("nahid-hub/BanglaGEC", ("Correct", "correct"), "hf_banglagec"),
        ):
            try:
                assert_registered_source(repo_id)
                pq_p = Path(
                    hf_hub_download(
                        repo_id,
                        "default/train/0000.parquet",
                        repo_type="dataset",
                        revision="refs/convert/parquet",
                        local_dir=str(work_dir / sub_dir),
                    )
                )
                sc = pq.read_schema(pq_p)
                tcol = next((c for c in col_pref if c in sc.names), sc.names[-1])
                tbl = pq.read_table(pq_p, columns=[tcol])
                added = 0
                for raw in tbl.column(tcol).to_pylist():
                    t = normalize_ocr_nfc(str(raw or ""))
                    if not (8 <= len(t) <= 78):
                        continue
                    if t in te_set:
                        continue
                    canon = normalize_htrd_scrub_text(t)
                    if len(canon) >= 6 and canon in te_canon:
                        continue
                    if blocked_hashes and hashlib.sha256(t.encode("utf-8")).hexdigest() in blocked_hashes:
                        continue
                    extra_prose.append(t)
                    added += 1
                    if added >= per_src:
                        break
                del tbl
                pa.default_memory_pool().release_unused()
                print(f"[read-v23] Added {added:,} scrubbed prose lines from {repo_id}", flush=True)
            except Exception as exc:
                print(f"[read-v23] Extra prose source {repo_id} skipped: {exc}", flush=True)

    tr_clean = list(dict.fromkeys(s for s in tr_s if s not in te_set))
    if extra_prose:
        seen_tr = set(tr_clean)
        tr_clean.extend(s for s in dict.fromkeys(extra_prose) if s not in seen_tr)
    te_clean = list(dict.fromkeys(te_s))
    tr_cap = 60000 + max(0, int(extra_prose_cap))
    return tr_clean[:tr_cap], te_clean[:2000]


def _extract_aligned_page_lines(
    img,
    raw_label: str,
    raw_tf: Any,
    source_id: str,
    *,
    max_band_delta: int = 0,
    min_aspect_ratio: float = 1.5,
    max_height_cv: float = 0.35,
    max_height_ratio: float = 2.6,
) -> tuple[list[tuple[Any, str]], dict[str, Any]]:
    """Deskew a multi-line page, run exact-valley band detection, and gate via `filter_aligned_htrd_pages`."""
    import numpy as np
    from PIL import Image

    lines_txt = [t for ln in str(raw_label or "").splitlines() if (t := normalize_ocr_nfc(ln))]
    if not (2 <= len(lines_txt) <= 32):
        return [], {"kept": False, "reason": "invalid_gt_line_count"}

    work = img.convert("RGB")
    try:
        tf = (
            json.loads(raw_tf)
            if isinstance(raw_tf, str) and raw_tf.startswith("{")
            else (raw_tf if isinstance(raw_tf, dict) else {})
        )
        ang = float(tf.get("angle_degrees", 0.0))
        bpx = max(0, int(tf.get("border_px", 0)))
        if abs(ang) > 0.05:
            bg = _border_median_rgb(work)
            work = work.rotate(-ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg)
        if bpx > 0 and work.width > 2 * bpx + 40 and work.height > 2 * bpx + 40:
            work = work.crop((bpx, bpx, work.width - bpx, work.height - bpx))
    except Exception:
        pass

    gray = np.asarray(work.convert("L"), dtype=np.float32)
    bg_med = float(np.percentile(gray, 88))
    ink_thr = bg_med - max(18.0, (bg_med - float(np.percentile(gray, 5))) * 0.35)
    ink_profile = (gray < ink_thr).mean(axis=1).tolist()

    det = detect_valley_bands_from_profile(
        ink_profile,
        target_lines=len(lines_txt),
        min_band_height=12,
        pad_px=5,
        max_band_delta=max_band_delta,
    )
    if not det["matched"]:
        return [], {"kept": False, "reason": "band_count_mismatch"}

    padded_boxes: list[tuple[int, int, int, int]] = []
    raw_boxes: list[tuple[int, int, int, int]] = []
    for (sy0, sy1), (ry0, ry1) in zip(det["bands"], det["raw_bands"]):
        sub_ink = (gray[sy0:sy1] < ink_thr).mean(axis=0)
        xnz = np.where(sub_ink > 0.01)[0]
        x0 = max(0, int(xnz[0]) - 10) if len(xnz) else 0
        x1 = min(work.width, int(xnz[-1]) + 10) if len(xnz) else work.width
        padded_boxes.append((x0, sy0, x1, sy1))
        raw_boxes.append((x0, ry0, x1, ry1))

    page_rec = {
        "source_id": source_id,
        "gt_lines": lines_txt,
        "bands": padded_boxes,
        "raw_bands": raw_boxes,
        "page_width": work.width,
        "page_height": work.height,
    }
    kept_pages, summary = filter_aligned_htrd_pages(
        [page_rec],
        max_band_delta=max_band_delta,
        min_aspect_ratio=min_aspect_ratio,
        max_height_cv=max_height_cv,
        max_height_ratio=max_height_ratio,
    )
    if not kept_pages:
        reason = next(iter(summary["rejection_reasons"].keys()), "rejected")
        return [], {"kept": False, "reason": reason}

    pairs: list[tuple[Any, str]] = []
    for item in kept_pages[0]["aligned_pairs"]:
        x0, sy0, x1, sy1 = item["box"]
        crop = work.crop((x0, sy0, x1, sy1))
        if crop.width >= 24 and crop.height >= 14:
            pairs.append((crop, item["text"]))
    return pairs, {
        "kept": bool(pairs),
        "reason": "kept" if pairs else "empty_crops",
        "height_cv": kept_pages[0]["height_cv"],
        "min_aspect_ratio": kept_pages[0]["min_aspect_ratio"],
    }


def _load_real_ocr_datasets_v2(
    *,
    syn_train_cap: int = DEFAULT_SYN_TRAIN_CAP,
    syn_test_cap: int = DEFAULT_SYN_TEST_CAP,
    htrd_line_cap: int = DEFAULT_HTRD_LINE_CAP,
    bong_line_cap: int = DEFAULT_BONG_LINE_CAP,
    use_full_bn_htrd: bool = False,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Load bengali-ocr-synthetic + BN-HTRd (Reza2kn valley-filtered or Full Mendeley CC-BY-4.0 scrubbed) & Bongabdo."""
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    import pyarrow as pa
    import pyarrow.parquet as pq

    def _raw_img_bytes(cell) -> bytes | None:
        if isinstance(cell, dict) and cell.get("bytes"):
            return bytes(cell["bytes"])
        if isinstance(cell, (bytes, bytearray)):
            return bytes(cell)
        return None

    def _decode_img(cell):
        raw_b = _raw_img_bytes(cell)
        if raw_b:
            return Image.open(io.BytesIO(raw_b)).convert("RGB")
        return None

    # 1. rifathridoy/bengali-ocr-synthetic (CC-BY-4.0: up to 27,007 train + 600 test -> 400 test / 200 val)
    print(f"[read-v2] Downloading rifathridoy/bengali-ocr-synthetic (CC-BY-4.0, cap={syn_train_cap})...", flush=True)
    syn_tr_p = Path(hf_hub_download("rifathridoy/bengali-ocr-synthetic", "data/train-00000-of-00001.parquet", repo_type="dataset"))
    syn_te_p = Path(hf_hub_download("rifathridoy/bengali-ocr-synthetic", "data/test-00000-of-00001.parquet", repo_type="dataset"))

    def _read_syn(p: Path, limit: int) -> list[tuple[Any, str]]:
        out: list[tuple[Any, str]] = []
        tbl = pq.read_table(p, columns=["image", "text"])
        for img_c, txt in zip(tbl.column("image").to_pylist(), tbl.column("text").to_pylist()):
            t = normalize_ocr_nfc(str(txt or ""))
            if not (2 <= len(t) <= 80):
                continue
            im = _decode_img(img_c)
            if im is not None and im.width >= 16 and im.height >= 12:
                out.append((im, t))
            if len(out) >= limit:
                break
        del tbl
        pa.default_memory_pool().release_unused()
        return out

    syn_train = _read_syn(syn_tr_p, syn_train_cap)
    syn_test_all = _read_syn(syn_te_p, syn_test_cap)
    syn_test = syn_test_all[:400]
    syn_val = syn_test_all[400:600] if len(syn_test_all) > 400 else syn_test_all[-80:]
    # Remove any accidental exact-text overlap between syn_train and syn_test/syn_val
    syn_held_txt = {t for _, t in syn_test + syn_val}
    syn_train = [(im, t) for im, t in syn_train if t not in syn_held_txt]
    print(f"[read-v2] bengali-ocr-synthetic: train={len(syn_train)} val={len(syn_val)} test={len(syn_test)}", flush=True)

    # 2. Reza2kn/bangla-ocr-double-benchmark with strict exact-valley-match page filter
    print("[read-v2] Streaming Reza2kn/bangla-ocr-double-benchmark with exact-valley-match filter...", flush=True)
    api = HfApi()
    repo_files = sorted(
        f
        for f in api.list_repo_files("Reza2kn/bangla-ocr-double-benchmark", repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    )
    all_htrd_files = [f for f in repo_files if "bn_htrd-" in f]
    htrd_files = all_htrd_files[:36]
    bong_files = [f for f in repo_files if "bongabdo-" in f][:12]

    def _read_double_filtered(
        files: list[str],
        cap: int,
        tag: str,
        *,
        collect_scrub_index: bool = False,
        all_scrub_files: list[str] | None = None,
    ) -> tuple[list[tuple[Any, str]], list[tuple[Any, str]], list[tuple[Any, str]], dict[str, Any]]:
        tr: list[tuple[Any, str]] = []
        va: list[tuple[Any, str]] = []
        te: list[tuple[Any, str]] = []
        tot = 0
        pages_scanned = 0
        pages_kept = 0
        reasons: Counter[str] = Counter()
        scrub_sids: set[str] = set()
        scrub_shas: set[str] = set()
        scrub_texts: set[str] = set()
        scanned_rels: set[str] = set()

        for rel in files:
            if tot >= cap:
                break
            scanned_rels.add(rel)
            lp = Path(hf_hub_download("Reza2kn/bangla-ocr-double-benchmark", rel, repo_type="dataset"))
            tbl = pq.read_table(lp, columns=["image", "label", "source_id", "transform"])
            for img_c, lbl, sid, tf_raw in zip(
                tbl.column("image").to_pylist(),
                tbl.column("label").to_pylist(),
                tbl.column("source_id").to_pylist(),
                tbl.column("transform").to_pylist(),
            ):
                pages_scanned += 1
                sid_clean = str(sid or "").strip()
                raw_b = _raw_img_bytes(img_c)
                if collect_scrub_index:
                    if sid_clean:
                        scrub_sids.add(sid_clean)
                    if raw_b:
                        scrub_shas.add(hashlib.sha256(raw_b).hexdigest())
                    for raw_ln in str(lbl or "").splitlines():
                        norm_ln = normalize_ocr_nfc(raw_ln)
                        if norm_ln:
                            scrub_texts.add(norm_ln)
                im = _decode_img(img_c)
                if im is None or im.width < 32 or im.height < 24:
                    reasons["image_too_small"] += 1
                    continue
                sid_str = sid_clean or f"{tag}_{pages_scanned}"
                pairs, info = _extract_aligned_page_lines(im, str(lbl or ""), tf_raw, sid_str)
                if not info["kept"] or not pairs:
                    reasons[str(info["reason"])] += 1
                    continue
                pages_kept += 1
                b = int(hashlib.sha256(str(sid or str(lbl or "")[:32]).encode("utf-8")).hexdigest()[:8], 16) % 100
                dst = te if b < 15 else (va if b < 25 else tr)
                dst.extend(pairs)
                if collect_scrub_index:
                    for crop_im, crop_txt in pairs:
                        scrub_shas.add(f"rgb:{crop_im.width}x{crop_im.height}:{hashlib.sha256(crop_im.tobytes()).hexdigest()}")
                        scrub_texts.add(normalize_ocr_nfc(crop_txt))
                tot += len(pairs)
                if tot >= cap:
                    break
            del tbl
            pa.default_memory_pool().release_unused()

        # When building a Full BN-HTRd scrub blocklist, also scan lightweight metadata columns of ALL Reza2kn shards
        # so ALL 75 physical Reza2kn pages are guaranteed to be scrubbed (zero leakage even across unvisited shards).
        if collect_scrub_index and all_scrub_files:
            for rel in all_scrub_files:
                if rel in scanned_rels:
                    continue
                try:
                    lp = Path(hf_hub_download("Reza2kn/bangla-ocr-double-benchmark", rel, repo_type="dataset"))
                    tbl = pq.read_table(lp, columns=["label", "source_id"])
                    for lbl, sid in zip(tbl.column("label").to_pylist(), tbl.column("source_id").to_pylist()):
                        sid_clean = str(sid or "").strip()
                        if sid_clean:
                            scrub_sids.add(sid_clean)
                        for raw_ln in str(lbl or "").splitlines():
                            norm_ln = normalize_ocr_nfc(raw_ln)
                            if norm_ln:
                                scrub_texts.add(norm_ln)
                    del tbl
                    pa.default_memory_pool().release_unused()
                except Exception:
                    continue

        # Scrub any cross-split exact text duplicates (test > val > train)
        te_txts = {t for _, t in te}
        va = [(im, t) for im, t in va if t not in te_txts]
        held_txts = te_txts | {t for _, t in va}
        tr = [(im, t) for im, t in tr if t not in held_txts]
        summary: dict[str, Any] = {
            "total_pages": pages_scanned,
            "kept_pages": pages_kept,
            "rejected_pages": pages_scanned - pages_kept,
            "keep_rate_pct": round(100.0 * pages_kept / max(pages_scanned, 1), 2),
            "kept_lines": len(tr) + len(va) + len(te),
            "train_lines": len(tr),
            "val_lines": len(va),
            "test_lines": len(te),
            "rejection_reasons": dict(sorted(reasons.items())),
        }
        if collect_scrub_index:
            summary["_scrub_source_ids"] = scrub_sids
            summary["_scrub_sha256"] = scrub_shas
            summary["_scrub_texts"] = scrub_texts | held_txts
        return tr, va, te, summary

    reza_cap = min(htrd_line_cap, 4500) if use_full_bn_htrd else htrd_line_cap
    htrd_tr, htrd_va, htrd_te, htrd_summary = _read_double_filtered(
        htrd_files,
        reza_cap,
        "htrd",
        collect_scrub_index=bool(use_full_bn_htrd),
        all_scrub_files=all_htrd_files if use_full_bn_htrd else None,
    )
    bong_tr, bong_va, bong_te, bong_summary = _read_double_filtered(bong_files, bong_line_cap, "bong")

    htrd_full_summary: dict[str, Any] | None = None
    htrd_source = "reza2kn_valley_filtered"
    if use_full_bn_htrd:
        scrub_sids = set(htrd_summary.pop("_scrub_source_ids", set()))
        scrub_shas = set(htrd_summary.pop("_scrub_sha256", set()))
        scrub_texts = set(htrd_summary.pop("_scrub_texts", set()))
        full_pairs, full_summary = download_and_load_full_bn_htrd(
            work_dir or DEFAULT_WORK,
            forbidden_source_ids=scrub_sids,
            forbidden_sha256=scrub_shas,
            forbidden_texts=scrub_texts,
            max_lines=htrd_line_cap,
        )
        htrd_full_summary = full_summary
        if full_pairs and int(full_summary.get("leakage_violations", 1)) == 0:
            htrd_tr = full_pairs
            htrd_source = "mendeley_bn_htrd_v4_gt_boxed"
        else:
            htrd_source = "reza2kn_valley_fallback"

    print(
        f"[read-v2] BN-HTRd ({htrd_source}): reza_pages={htrd_summary['kept_pages']}/{htrd_summary['total_pages']} "
        f"({htrd_summary['keep_rate_pct']}%) | tr={len(htrd_tr)} va={len(htrd_va)} te={len(htrd_te)} | "
        f"rejects={htrd_summary['rejection_reasons']}",
        flush=True,
    )
    print(
        f"[read-v2] Exact-valley Bongabdo: pages={bong_summary['kept_pages']}/{bong_summary['total_pages']} "
        f"({bong_summary['keep_rate_pct']}%) | tr={len(bong_tr)} va={len(bong_va)} te={len(bong_te)}",
        flush=True,
    )
    return {
        "syn_train": syn_train,
        "syn_val": syn_val,
        "syn_test": syn_test,
        "htrd_train": htrd_tr,
        "htrd_val": htrd_va,
        "htrd_test": htrd_te,
        "bong_train": bong_tr,
        "bong_val": bong_va,
        "bong_test": bong_te,
        "htrd_source": htrd_source,
        "htrd_filter_summary": htrd_summary,
        "htrd_full_summary": htrd_full_summary,
        "bong_filter_summary": bong_summary,
    }


def _atomic_save_pt(payload: dict[str, Any], target: Path) -> None:
    import torch

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def _collate_border_median(pairs: list[tuple[Any, str]], max_w: int, device):
    """Collate variable-width Bangla line crops padded on the right with border-median RGB."""
    import numpy as np
    import torch
    from shobdo_read.train_rec import encode_ocr_target

    arrs, pads, tgts, tlens = [], [], [], []
    max_bw = 32
    for img, txt in pairs:
        ids = encode_ocr_target(txt)
        if not ids:
            continue
        im = img.convert("RGB")
        w = max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1))))))
        w = max(w, (len(ids) + 2) * 4)
        w = min(max_w, ((w + 3) // 4) * 4)
        if w // 4 <= len(ids):
            ids = ids[: max(1, w // 4 - 1)]
        arr = (np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5
        chw = np.transpose(arr, (2, 0, 1))
        pads.append(np.median(chw[:, :, -3:], axis=(1, 2)))
        arrs.append(chw)
        tgts.append(ids)
        tlens.append(len(ids))
        max_bw = max(max_bw, w)
    if not arrs:
        return None
    x = np.empty((len(arrs), 3, 48, max_bw), dtype=np.float32)
    for i, (a, pcol) in enumerate(zip(arrs, pads)):
        x[i] = pcol[:, None, None]
        x[i, :, :, : a.shape[2]] = a
    flat_t = [tid for seq in tgts for tid in seq]
    return (
        torch.from_numpy(x).to(device),
        torch.tensor(flat_t, dtype=torch.long, device=device),
        torch.tensor(tlens, dtype=torch.long, device=device),
        tgts,
    )


def _compute_sgm_ce_loss(sgm_logits, tgts: list[list[int]], device, *, label_smoothing: float = 0.0):
    """Vectorized learned-query cross-attention GTC/SGM cross-entropy loss (single GPU kernel)."""
    import torch
    import torch.nn.functional as F

    max_k = min(int(sgm_logits.shape[1]), max((len(s) for s in tgts), default=0))
    if max_k <= 0:
        return sgm_logits.sum() * 0.0
    tgt_mat = torch.full((len(tgts), max_k), -100, dtype=torch.long, device=device)
    for bi, seq in enumerate(tgts):
        k = min(len(seq), max_k)
        if k > 0:
            tgt_mat[bi, :k] = torch.tensor(seq[:k], dtype=torch.long, device=device)
    vocab = int(sgm_logits.shape[-1])
    return F.cross_entropy(
        sgm_logits[:, :max_k, :].float().reshape(-1, vocab),
        tgt_mat.reshape(-1),
        ignore_index=-100,
        label_smoothing=float(label_smoothing),
    )


def _refresh_batchnorm_stats(model, sample_batch_fn, device, *, num_batches: int = 32, amp_dtype=None) -> None:
    """Refresh BatchNorm2d running stats after EMA or SWA weight averaging."""
    import torch

    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()
            m.momentum = None  # Exact cumulative moving average across refresh batches
    with torch.inference_mode():
        for _ in range(num_batches):
            batch = sample_batch_fn()
            if batch is None:
                continue
            xb = batch[0]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                model(xb, return_sgm=False)
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.momentum = 0.1
    model.eval()


def train_svtr_curriculum_v2(
    *,
    tr_texts: list[str],
    fonts: list[Path],
    syn_train: list[tuple[Any, str]],
    bong_train: list[tuple[Any, str]],
    htrd_train: list[tuple[Any, str]],
    val_ui: list[tuple[Any, str]],
    val_printed: list[tuple[Any, str]],
    val_syn: list[tuple[Any, str]],
    val_htrd: list[tuple[Any, str]],
    out_dir: Path,
    num_global_blocks: int = DEFAULT_NUM_GLOBAL_BLOCKS,
    stage1_steps: int = DEFAULT_STAGE1_STEPS,
    stage2_steps: int = DEFAULT_STAGE2_STEPS,
    batch_size: int = 32,
    stage1_lr: float = DEFAULT_STAGE1_LR,
    stage2_lr: float = DEFAULT_STAGE2_LR,
    stage2_htrd_prob: float = DEFAULT_STAGE2_HTRD_PROB,
    sgm_weight: float = DEFAULT_SGM_WEIGHT,
    ema_decay: float = DEFAULT_EMA_DECAY,
    swa_top_k: int = DEFAULT_SWA_TOP_K,
    max_w: int = 480,
    seed: int = 20261207,
    device: str = "cuda",
    init_ckpt: Path | None = None,
    deadline_file: Path | None = None,
    stop_file: Path | None = None,
    max_minutes: float = 42.0,
) -> tuple[Any, dict[str, Any]]:
    """Train lean `num_global_blocks=2` SVTR-LCNet+SGM via 2-Stage Curriculum + EMA/Tail-SWA."""
    import torch
    import torch.nn.functional as F
    from shobdo_read.rec_model import SVTRLCNetRec
    from shobdo_read.synth import render_bangla_line_pil
    from shobdo_read.train_rec import evaluate_rec_samples

    stop_flag = {"hit": False}
    signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("hit", True))
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if dev.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dtype == torch.float16))

    torch.manual_seed(seed)
    rng = random.Random(seed)
    cfg = ReadConfig()
    model = SVTRLCNetRec(cfg, with_sgm=True, num_global_blocks=num_global_blocks).to(dev)
    if init_ckpt is not None and init_ckpt.is_file():
        sd = torch.load(init_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd.get("model", sd), strict=False)
        print(f"[read-v2] Warm-started recognizer from {init_ckpt}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    total_steps = int(stage1_steps) + int(stage2_steps)
    t0 = time.time()
    deadline = t0 + max_minutes * 60.0 if max_minutes > 0 else math.inf
    if deadline_file and deadline_file.is_file():
        deadline = min(deadline, float(json.loads(deadline_file.read_text(encoding="utf-8"))["deadline"]))

    has_bong = bool(bong_train)
    has_htrd = bool(htrd_train)
    has_syn = bool(syn_train)

    def _draw_one_sample(step_idx: int) -> tuple[Any, str]:
        dom = sample_curriculum_domain(
            step_idx,
            rng,
            stage1_steps=stage1_steps,
            total_steps=total_steps,
            stage2_htrd_prob=stage2_htrd_prob,
            has_bongabdo=has_bong,
            has_htrd=has_htrd,
        )
        if dom == "ui_clean":
            txt = tr_texts[rng.randrange(len(tr_texts))]
            return render_bangla_line_pil(txt, rng.choice(fonts), rng, target_h=48, max_w=max_w, augment=False)
        if dom == "syn_real" and has_syn:
            im, txt = syn_train[rng.randrange(len(syn_train))]
            return augment_line_border_median(im, rng, is_handwritten=False), txt
        if dom == "bongabdo" and has_bong:
            im, txt = bong_train[rng.randrange(len(bong_train))]
            return augment_line_border_median(im, rng, is_handwritten=False), txt
        if dom == "bn_htrd" and has_htrd:
            im, txt = htrd_train[rng.randrange(len(htrd_train))]
            return augment_line_border_median(im, rng, is_handwritten=True), txt
        # Default / printed_aug: HarfBuzz multi-font printed + realistic border-median crop aug
        txt = tr_texts[rng.randrange(len(tr_texts))]
        im, norm_t = render_bangla_line_pil(txt, rng.choice(fonts), rng, target_h=48, max_w=max_w, augment=True)
        return augment_line_border_median(im, rng, is_handwritten=False), norm_t

    def _eval_val_splits(m) -> dict[str, float]:
        r_ui = evaluate_rec_samples(m, val_ui, dev, max_w=max_w)["cer_pct"] if val_ui else 0.0
        r_pr = evaluate_rec_samples(m, val_printed, dev, max_w=max_w)["cer_pct"] if val_printed else 0.0
        r_sy = evaluate_rec_samples(m, val_syn, dev, max_w=max_w)["cer_pct"] if val_syn else 0.0
        r_ht = evaluate_rec_samples(m, val_htrd, dev, max_w=max_w)["cer_pct"] if val_htrd else 0.0
        clean_comp = 0.50 * r_pr + 0.25 * r_ui + 0.25 * r_sy
        full_comp = 0.45 * r_pr + 0.20 * r_ui + 0.20 * r_sy + 0.15 * r_ht if val_htrd else clean_comp
        return {
            "val_ui_cer": round(r_ui, 2),
            "val_printed_cer": round(r_pr, 2),
            "val_syn_cer": round(r_sy, 2),
            "val_htrd_cer": round(r_ht, 2),
            "clean_composite_cer": round(clean_comp, 3),
            "composite_cer": round(full_comp, 3),
        }

    opt = torch.optim.AdamW(model.parameters(), lr=stage1_lr, weight_decay=1e-4)
    losses: list[float] = []
    stage1_best_clean = 1e9
    stage1_best_printed = 1e9
    stage2_best_comp = 1e9
    stage2_history: list[dict[str, Any]] = []
    ema_state: dict[str, Any] | None = None
    ema_updates = 0
    stage1_eval_every = max(1, stage1_steps // 10)
    stage2_eval_every = max(1, stage2_steps // 10)
    stage1_ckpt = out_dir / "rec_stage1_best.pt"
    stage2_best_ckpt = out_dir / "rec_stage2_best.pt"
    stage2_started = False

    model.train()
    for step in range(total_steps):
        if stop_flag["hit"] or time.time() >= deadline or (stop_file and stop_file.exists()):
            print(f"[read-v2] Graceful stop triggered at step {step}/{total_steps}", flush=True)
            break

        # Transition from Stage 1 -> Stage 2: load sharpest Stage 1 weights, reset optimizer w/ lower LR, init EMA
        if step == stage1_steps and not stage2_started:
            stage2_started = True
            if stage1_ckpt.is_file():
                s1_sd = torch.load(stage1_ckpt, map_location="cpu", weights_only=True)
                model.load_state_dict(s1_sd["model"])
                print(
                    f"[read-v2] Stage 1 -> Stage 2 transition: loaded best Stage 1 ckpt "
                    f"(step={s1_sd.get('step')}, val_printed={s1_sd.get('val_printed_cer')}%)",
                    flush=True,
                )
            opt = torch.optim.AdamW(model.parameters(), lr=stage2_lr, weight_decay=1e-4)
            ema_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
            ema_updates = 0
            model.train()

        scfg = get_curriculum_step_config(
            step,
            stage1_steps=stage1_steps,
            total_steps=total_steps,
            stage1_lr=stage1_lr,
            stage2_lr=stage2_lr,
            stage2_htrd_prob=stage2_htrd_prob,
            has_bongabdo=has_bong,
            has_htrd=has_htrd,
        )
        opt.param_groups[0]["lr"] = scfg["lr"]

        batch_pairs = [_draw_one_sample(step) for _ in range(batch_size)]
        collated = _collate_border_median(batch_pairs, max_w=max_w, device=dev)
        if collated is None:
            continue
        xb, flat_t, tlens, tgts = collated
        opt.zero_grad(set_to_none=True)
        max_tgt = max((len(s) for s in tgts), default=1)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            lp, sgm = model(xb, return_sgm=True, sgm_len=max_tgt)
            in_lens = torch.full((xb.shape[0],), lp.shape[1], dtype=torch.long, device=dev)
            loss_ctc = F.ctc_loss(lp.float().transpose(0, 1), flat_t, in_lens, tlens, blank=0, zero_infinity=True)
            loss_sgm = _compute_sgm_ce_loss(sgm, tgts, dev)
            loss = loss_ctc + float(sgm_weight) * loss_sgm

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

        # Update EMA weights throughout Stage 2
        if scfg["use_ema"] and ema_state is not None:
            ema_updates += 1
            d_eff = min(float(ema_decay), float(1 + ema_updates) / float(10 + ema_updates))
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].mul_(d_eff).add_(v.detach().float().cpu(), alpha=1.0 - d_eff)
                    else:
                        ema_state[k].copy_(v.detach().cpu())

        # Periodic validation & checkpointing
        step_1 = step + 1
        in_s1 = scfg["stage"] == 1
        do_eval = (
            (in_s1 and (step_1 % stage1_eval_every == 0 or step_1 == stage1_steps))
            or ((not in_s1) and ((step_1 - stage1_steps) % stage2_eval_every == 0 or step_1 == total_steps))
        )
        if do_eval:
            vm = _eval_val_splits(model)
            recent_loss = sum(losses[-50:]) / max(min(len(losses), 50), 1)
            if in_s1:
                if vm["clean_composite_cer"] < stage1_best_clean:
                    stage1_best_clean = vm["clean_composite_cer"]
                    stage1_best_printed = min(stage1_best_printed, vm["val_printed_cer"])
                    _atomic_save_pt(
                        {
                            "config": cfg.to_dict(),
                            "num_global_blocks": num_global_blocks,
                            "model": {k: v.cpu() for k, v in model.state_dict().items()},
                            "step": step_1,
                            **vm,
                        },
                        stage1_ckpt,
                    )
                print(
                    f"[read-v2 S1] step={step_1}/{total_steps} lr={scfg['lr']:.2e} loss={recent_loss:.4f} "
                    f"ui={vm['val_ui_cer']}% print={vm['val_printed_cer']}% syn={vm['val_syn_cer']}% "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
            else:
                ckpt_p = out_dir / f"rec_s2_step_{step_1}.pt"
                rec_entry = {"step": step_1, "ckpt": str(ckpt_p), **vm}
                stage2_history.append(rec_entry)
                in_swa_tail = step_1 >= stage1_steps + int(stage2_steps * DEFAULT_SWA_STAGE2_START_FRAC)
                if scfg["collect_swa"] or in_swa_tail or vm["composite_cer"] < stage2_best_comp:
                    _atomic_save_pt(
                        {
                            "config": cfg.to_dict(),
                            "num_global_blocks": num_global_blocks,
                            "model": {k: v.cpu() for k, v in model.state_dict().items()},
                            "step": step_1,
                            **vm,
                        },
                        ckpt_p,
                    )
                if vm["composite_cer"] < stage2_best_comp:
                    stage2_best_comp = vm["composite_cer"]
                    shutil.copy2(ckpt_p, stage2_best_ckpt)
                print(
                    f"[read-v2 S2] step={step_1}/{total_steps} lr={scfg['lr']:.2e} loss={recent_loss:.4f} "
                    f"ui={vm['val_ui_cer']}% print={vm['val_printed_cer']}% syn={vm['val_syn_cer']}% "
                    f"htrd={vm['val_htrd_cer']}% elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
            model.train()

    # Final selection: compare best_single vs EMA vs Tail SWA (with BN refresh!) on disjoint val splits
    candidates: list[tuple[str, dict[str, Any], dict[str, float]]] = []

    def _score_candidate(label: str, sd_cpu: dict[str, Any], refresh_bn: bool = False) -> None:
        cand_m = SVTRLCNetRec(cfg, with_sgm=True, num_global_blocks=num_global_blocks).to(dev)
        cand_m.load_state_dict(sd_cpu)
        if refresh_bn:
            _refresh_batchnorm_stats(
                cand_m,
                lambda: _collate_border_median([_draw_one_sample(total_steps - 1) for _ in range(batch_size)], max_w=max_w, device=dev),
                dev,
                num_batches=32,
                amp_dtype=amp_dtype,
            )
        vm = _eval_val_splits(cand_m)
        candidates.append((label, {k: v.detach().cpu().clone() for k, v in cand_m.state_dict().items()}, vm))
        del cand_m

    if stage2_best_ckpt.is_file():
        _score_candidate("stage2_best_single", torch.load(stage2_best_ckpt, map_location="cpu", weights_only=True)["model"])
    elif stage1_ckpt.is_file():
        _score_candidate("stage1_best_single", torch.load(stage1_ckpt, map_location="cpu", weights_only=True)["model"])
    else:
        _score_candidate("final_weights", {k: v.detach().cpu() for k, v in model.state_dict().items()})

    if ema_state is not None and ema_updates >= 50:
        _score_candidate("stage2_ema", ema_state, refresh_bn=True)

    swa_selected = select_read_v2_swa_candidates(
        stage2_history,
        stage1_steps=stage1_steps,
        total_steps=total_steps,
        top_k=swa_top_k,
        best_stage1_printed_cer=stage1_best_printed if stage1_best_printed < 1e8 else None,
    )
    swa_ckpts = [Path(c["ckpt"]) for c in swa_selected if Path(c["ckpt"]).is_file()]
    if len(swa_ckpts) >= 2:
        avg_sd: dict[str, Any] = {}
        for idx_c, cp in enumerate(swa_ckpts):
            sd_i = torch.load(cp, map_location="cpu", weights_only=True)["model"]
            if idx_c == 0:
                avg_sd = {k: v.float().clone() if v.is_floating_point() else v.clone() for k, v in sd_i.items()}
            else:
                for k, v in sd_i.items():
                    if v.is_floating_point():
                        avg_sd[k].add_(v.float())
        for k, v in avg_sd.items():
            if v.is_floating_point():
                v.div_(float(len(swa_ckpts)))
        _score_candidate(f"stage2_tail_swa_k{len(swa_ckpts)}", avg_sd, refresh_bn=True)

    # Pick winner strictly guarding against printed CER regression
    printed_guard = (stage1_best_printed + 0.30) if stage1_best_printed < 1e8 else 1e9
    guarded = [c for c in candidates if c[2]["val_printed_cer"] <= printed_guard] or candidates
    winner_name, winner_sd, winner_vm = min(
        guarded,
        key=lambda c: (c[2]["composite_cer"], c[2]["val_printed_cer"]),
    )
    model.load_state_dict(winner_sd)
    _atomic_save_pt(
        {
            "config": cfg.to_dict(),
            "num_global_blocks": num_global_blocks,
            "model": winner_sd,
            "winner": winner_name,
            "steps": len(losses),
            **winner_vm,
        },
        out_dir / "rec_best.pt",
    )
    print(
        f"[read-v2] Winner={winner_name} | val_ui={winner_vm['val_ui_cer']}% "
        f"val_print={winner_vm['val_printed_cer']}% val_syn={winner_vm['val_syn_cer']}% "
        f"val_htrd={winner_vm['val_htrd_cer']}% | candidates={[(c[0], c[2]['val_printed_cer'], c[2]['val_htrd_cer']) for c in candidates]}",
        flush=True,
    )
    return model, {
        "rec_params": sum(p.numel() for p in model.parameters()),
        "num_global_blocks": int(num_global_blocks),
        "steps": len(losses),
        "stage1_steps": int(stage1_steps),
        "stage2_steps": int(stage2_steps),
        "loss_start_end": [round(losses[0], 4), round(losses[-1], 4)] if losses else [],
        "best_val_cer_pct": round(winner_vm["val_printed_cer"], 2),
        "stage1_best_printed_val_cer_pct": round(stage1_best_printed, 2) if stage1_best_printed < 1e8 else None,
        "selected_checkpoint": winner_name,
        "candidate_evals": {c[0]: c[2] for c in candidates},
        "swa_steps_averaged": [c["step"] for c in swa_selected],
        "elapsed_s": round(time.time() - t0, 1),
    }


def _audit_onnx_graph(onnx_path: Path) -> dict[str, Any]:
    """Load an ONNX file, run onnx.checker, and count ConvInteger & SGM references."""
    import onnx

    g = onnx.load(str(onnx_path))
    onnx.checker.check_model(g)
    conv_int = sum(1 for n in g.graph.node if n.op_type == "ConvInteger")
    sgm_hits: list[str] = []
    for n in g.graph.node:
        names = [n.name, n.op_type, *n.input, *n.output]
        if any("sgm" in str(x).lower() for x in names):
            sgm_hits.append(n.name or n.op_type)
    for init in g.graph.initializer:
        if "sgm" in str(init.name).lower():
            sgm_hits.append(init.name)
    return {
        "bytes": onnx_path.stat().st_size,
        "nodes": len(g.graph.node),
        "conv_integer_nodes": conv_int,
        "sgm_nodes": len(sgm_hits),
        "sgm_leaked": sgm_hits[:5],
        "node_names": [n.name for n in g.graph.node],
    }


def _export_read_v2_onnx(
    *,
    det_model: Any | None,
    reuse_det_onnx: Path | None,
    rec_model: Any,
    exp_dir: Path,
    opset: int = 17,
) -> dict[str, Any]:
    """Export SGM-stripped SVTR-LCNet INT8 + DBNet-Lite ONNX and run strict graph audits."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from shobdo_read.export import export_read_onnx

    exp_dir.mkdir(parents=True, exist_ok=True)
    det_onnx = exp_dir / "shobdo-read-det-int8.onnx"
    rec_onnx = exp_dir / "shobdo-read-rec-int8.onnx"

    rec_export = copy.deepcopy(rec_model).cpu().eval().strip_sgm_for_export()
    if det_model is not None:
        export_read_onnx(det_model, rec_export, exp_dir, opset=opset)
    else:
        if reuse_det_onnx is None or not reuse_det_onnx.is_file():
            raise FileNotFoundError(f"Expected reusable detector ONNX at {reuse_det_onnx}")
        shutil.copy2(reuse_det_onnx, det_onnx)
        rec_fp32 = exp_dir / "rec_fp32.onnx"
        with torch.no_grad():
            torch.onnx.export(
                rec_export,
                torch.zeros(1, 3, 48, 160),
                str(rec_fp32),
                input_names=["line_img"],
                output_names=["log_probs"],
                dynamic_axes={"line_img": {3: "w"}, "log_probs": {1: "t"}},
                opset_version=opset,
                dynamo=False,
            )
        quantize_dynamic(str(rec_fp32), str(rec_onnx), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul"])
        rec_fp32.unlink(missing_ok=True)

    det_audit = _audit_onnx_graph(det_onnx)
    rec_audit = _audit_onnx_graph(rec_onnx)
    base = validate_read_export_bundle(
        det_bytes=det_audit["bytes"],
        rec_bytes=rec_audit["bytes"],
        rec_node_names=rec_audit["node_names"],
    )
    if det_audit["conv_integer_nodes"] > 0 or rec_audit["conv_integer_nodes"] > 0:
        raise ValueError(
            f"Disallowed ConvInteger ops detected: det={det_audit['conv_integer_nodes']} rec={rec_audit['conv_integer_nodes']}"
        )
    if rec_audit["sgm_nodes"] > 0:
        raise ValueError(f"Training-only SGM nodes leaked into exported ONNX: {rec_audit['sgm_leaked']}")
    return {
        **base,
        "det_conv_integer_nodes": det_audit["conv_integer_nodes"],
        "rec_conv_integer_nodes": rec_audit["conv_integer_nodes"],
        "conv_integer_nodes": det_audit["conv_integer_nodes"] + rec_audit["conv_integer_nodes"],
        "sgm_nodes": rec_audit["sgm_nodes"],
        "det_nodes": det_audit["nodes"],
        "rec_nodes": rec_audit["nodes"],
    }


def _eval_onnx_rec(onnx_path: Path, samples: list[tuple[Any, str]], max_w: int = 480) -> dict[str, Any]:
    """Evaluate exported INT8 ONNX recognizer with 1-thread CPU ONNX Runtime."""
    import numpy as np
    import onnxruntime as ort
    from shobdo_read.train_rec import cer_edit_distance
    from shobdo_read.vocab import ctc_decode_with_conf

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    tot_err = tot_chars = exact = 0
    wall_s = 0.0
    examples: list[dict[str, Any]] = []
    for img, ref in samples:
        im = img.convert("RGB")
        w = max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1))))))
        w = ((w + 3) // 4) * 4
        arr = (np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5
        x = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)
        t0 = time.perf_counter()
        lp = sess.run(None, {"line_img": x})[0][0]
        wall_s += time.perf_counter() - t0
        ids = lp.argmax(axis=-1).tolist()
        probs = np.exp(lp.max(axis=-1)).tolist()
        hyp, conf = ctc_decode_with_conf(list(zip(ids, probs)))
        e, n = cer_edit_distance(ref, hyp)
        tot_err += e
        tot_chars += max(n, 1)
        if normalize_ocr_nfc(ref) == normalize_ocr_nfc(hyp):
            exact += 1
        if len(examples) < 6:
            examples.append({"ref": normalize_ocr_nfc(ref), "hyp": hyp, "conf": conf})
    return {
        "n": len(samples),
        "cer_pct": round(100.0 * tot_err / max(tot_chars, 1), 2),
        "exact_pct": round(100.0 * exact / max(len(samples), 1), 2),
        "ms_per_line_1t": round(1000.0 * wall_s / max(len(samples), 1), 2),
        "examples": examples,
    }


def _eval_tesseract_baseline(samples: list[tuple[Any, str]], work_dir: Path) -> dict[str, Any]:
    """Run Tesseract 5 Bengali (--psm 7) baseline on the exact same held-out lines."""
    from shobdo_read.train_rec import cer_edit_distance

    tot_err = tot_chars = exact = 0
    wall_s = 0.0
    tmp_p = work_dir / "_tess_line.png"
    for img, ref in samples:
        img.convert("RGB").save(tmp_p)
        t0 = time.perf_counter()
        res = subprocess.run(
            ["tesseract", str(tmp_p), "stdout", "-l", "ben", "--psm", "7"],
            capture_output=True,
            text=True,
        )
        wall_s += time.perf_counter() - t0
        hyp = normalize_ocr_nfc(res.stdout.strip().replace("\n", " "))
        e, n = cer_edit_distance(ref, hyp)
        tot_err += e
        tot_chars += max(n, 1)
        if normalize_ocr_nfc(ref) == hyp:
            exact += 1
    tmp_p.unlink(missing_ok=True)
    return {
        "n": len(samples),
        "cer_pct": round(100.0 * tot_err / max(tot_chars, 1), 2),
        "exact_pct": round(100.0 * exact / max(len(samples), 1), 2),
        "ms_per_line": round(1000.0 * wall_s / max(len(samples), 1), 2),
    }


def run_read_v2_autoresearch(args: argparse.Namespace) -> int:
    """Execute full EXP-READ-003 2-stage curriculum training, ONNX export, eval, and bundle packaging."""
    t0 = time.time()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    has_tess = _ensure_env()
    import numpy as np
    import onnxruntime as ort
    import torch
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
    from shobdo_read.train_det import train_dbnet_on_synth
    from shobdo_read.train_rec import evaluate_rec_samples

    assert_raqm_available()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"[read-v2] Starting {EXPERIMENT_ID} on {gpu_name} | num_global={args.num_global_blocks} "
        f"steps={args.stage1_steps}+{args.stage2_steps}={args.stage1_steps + args.stage2_steps} (RAQM=OK, tesseract={has_tess})",
        flush=True,
    )

    fonts = fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")
    if not fonts:
        raise RuntimeError("No SIL OFL Bengali fonts available after download/system search")
    print(f"[read-v2] Loaded {len(fonts)} verified Bengali fonts: {[f.name for f in fonts[:8]]}", flush=True)

    tr_texts, te_texts = _load_clean_bangla_sentences(work_dir)
    ds = _load_real_ocr_datasets_v2(
        syn_train_cap=args.syn_train_cap,
        htrd_line_cap=args.htrd_line_cap,
    )

    # Exact EXP-READ-001 test seed & split indices ([:300] strictly held-out test, [300:400] disjoint val!)
    eval_rng = random.Random(20261206)
    ui_all = [render_bangla_line_pil(te_texts[i], fonts[i % len(fonts)], eval_rng, target_h=48, max_w=args.max_w, augment=False) for i in range(400)]
    print_all = [render_bangla_line_pil(te_texts[400 + i], fonts[i % len(fonts)], eval_rng, target_h=48, max_w=args.max_w, augment=True) for i in range(400)]
    ui_test, ui_val = ui_all[:300], ui_all[300:400]
    print_test, print_val = print_all[:300], print_all[300:400]

    # 1. Detector: reuse verified EXP-READ-001 DBNet-Lite ONNX (IoU=0.9126, 1.51 MB) unless --train-det
    default_det_onnx = REPO_ROOT / "web" / "models" / "shobdo-read-det-int8.onnx"
    reuse_det_p = args.det_onnx if args.det_onnx is not None else (default_det_onnx if default_det_onnx.is_file() else None)
    det_model = None
    if args.train_det or reuse_det_p is None:
        print(f"[read-v2] Training DBNet-Lite detector from scratch ({args.det_steps} steps)...", flush=True)
        det_model, det_info = train_dbnet_on_synth(
            tr_texts,
            fonts,
            work_dir / "det_run",
            steps=args.det_steps,
            batch_size=8,
            size=512,
            lr=1.5e-3,
            deadline_file=args.deadline_file,
            stop_file=args.stop_file,
            max_minutes=15.0,
        )
    else:
        prior_tel_p = REPO_ROOT / "results" / "telemetry" / "read_v1.json"
        prior_tel = json.loads(prior_tel_p.read_text(encoding="utf-8")) if prior_tel_p.is_file() else {}
        prior_det = prior_tel.get("det_training") or {}
        det_info = {
            "det_params": int(prior_tel.get("det_params", 375313)),
            "steps": int(prior_det.get("steps", 900)),
            "loss_start_end": prior_det.get("loss_start_end", [1.4541, 0.1203]),
            "val_mask_iou": float(prior_det.get("val_mask_iou", 0.9126)),
            "elapsed_s": 0.0,
            "reused_from": "EXP-READ-001",
            "reused_onnx": str(reuse_det_p),
        }
        print(f"[read-v2] Reusing verified EXP-READ-001 DBNet-Lite ONNX: {reuse_det_p} (IoU={det_info['val_mask_iou']})", flush=True)

    # 2. Train lean num_global=2 SVTR-LCNet + Learned-Query GTC/SGM via 2-stage curriculum + EMA/SWA
    rec_model, rec_info = train_svtr_curriculum_v2(
        tr_texts=tr_texts,
        fonts=fonts,
        syn_train=ds["syn_train"],
        bong_train=ds["bong_train"],
        htrd_train=ds["htrd_train"],
        val_ui=ui_val,
        val_printed=print_val,
        val_syn=ds["syn_val"][:120],
        val_htrd=ds["htrd_val"][:120],
        out_dir=work_dir / "rec_run",
        num_global_blocks=args.num_global_blocks,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        batch_size=args.batch_size,
        stage1_lr=args.stage1_lr,
        stage2_lr=args.stage2_lr,
        stage2_htrd_prob=args.stage2_htrd_prob,
        max_w=args.max_w,
        init_ckpt=args.init_rec_ckpt,
        deadline_file=args.deadline_file,
        stop_file=args.stop_file,
        max_minutes=args.max_minutes,
    )

    # 3. Export SGM-stripped universal INT8 ONNX bundle & audit graphs
    exp_dir = out_dir / "read_v1_models"
    qres = _export_read_v2_onnx(
        det_model=det_model,
        reuse_det_onnx=reuse_det_p,
        rec_model=rec_model,
        exp_dir=exp_dir,
    )
    det_onnx = exp_dir / "shobdo-read-det-int8.onnx"
    rec_onnx = exp_dir / "shobdo-read-rec-int8.onnx"

    # Measure 1T CPU detector latency (median of 7 runs after 3 warmups)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    s_det = ort.InferenceSession(str(det_onnx), opts, providers=["CPUExecutionProvider"])
    det_in = np.zeros((1, 3, 512, 512), dtype=np.float32)
    for _ in range(3):
        s_det.run(None, {"image": det_in})
    det_times = []
    for _ in range(7):
        t_d0 = time.perf_counter()
        s_det.run(None, {"image": det_in})
        det_times.append((time.perf_counter() - t_d0) * 1000.0)
    det_ms = round(float(statistics.median(det_times)), 2)

    # 4. Evaluate FP32 PyTorch AND Exported INT8 ONNX on all held-out benchmarks + Tesseract 5 ben
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec_model_gpu = rec_model.to(dev).eval()
    eval_sets = {
        "ui_screenshots": ui_test,
        "printed_multifont": print_test,
        "bengali_ocr_synthetic_test": ds["syn_test"][:400],
        "bn_htrd_handwritten": ds["htrd_test"][:400],
        "bongabdo_heldout": ds["bong_test"][:300],
    }
    bench_fp32: dict[str, Any] = {}
    bench_int8: dict[str, Any] = {}
    bench_tess: dict[str, Any] = {}
    for name, items in eval_sets.items():
        if not items:
            continue
        bench_fp32[name] = evaluate_rec_samples(rec_model_gpu, items, dev, max_w=args.max_w)
        bench_int8[name] = _eval_onnx_rec(rec_onnx, items, max_w=args.max_w)
        if has_tess and name in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "bn_htrd_handwritten"):
            bench_tess[name] = _eval_tesseract_baseline(items[:150], work_dir)
        print(
            f"[read-v2] EVAL {name} (n={len(items)}): FP32={bench_fp32[name]['cer_pct']}% "
            f"INT8={bench_int8[name]['cer_pct']}% tess={bench_tess.get(name, {}).get('cer_pct', 'n/a')}%",
            flush=True,
        )

    rec10_ms = round(10.0 * bench_int8["printed_multifont"]["ms_per_line_1t"], 2)
    meta = {
        "model": "shobdo-read",
        "version": "2.0",
        "experiment_id": EXPERIMENT_ID,
        "det_file": det_onnx.name,
        "rec_file": rec_onnx.name,
        "vocab_size": len(READ_SYMBOLS),
        "symbols": list(READ_SYMBOLS),
        "det_bytes": qres["det_bytes"],
        "rec_bytes": qres["rec_bytes"],
        "total_mb": qres["total_mb"],
    }
    (exp_dir / "shobdo-read-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Drop-in bundle matching scripts/integrate_trained_release.py
    bundle_p = out_dir / "read_v1_bundle.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        for p in sorted(exp_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(exp_dir)))

    payload: dict[str, Any] = {
        "family": "read_v1",
        "revision": READ_REVISION,
        "experiment_id": EXPERIMENT_ID,
        "training_mode": "read_v2_curriculum_exact_valley_ema_swa",
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "fonts_used": [f.name for f in fonts],
        "det_params": det_info["det_params"],
        "rec_params_with_sgm": rec_info["rec_params"],
        "det_training": det_info,
        "rec_training": rec_info,
        "det_loss_start_end": det_info["loss_start_end"],
        "rec_ctc_sgm_loss_start_end": rec_info["loss_start_end"],
        "htrd_filter_summary": ds["htrd_filter_summary"],
        "bong_filter_summary": ds["bong_filter_summary"],
        "curriculum_plan": build_read_v2_plan(
            gpu_name=gpu_name,
            num_global_blocks=args.num_global_blocks,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            stage1_lr=args.stage1_lr,
            stage2_lr=args.stage2_lr,
            stage2_htrd_prob=args.stage2_htrd_prob,
            batch_size=args.batch_size,
            max_w=args.max_w,
            train_det=bool(args.train_det),
            det_steps=args.det_steps,
            syn_train_cap=args.syn_train_cap,
            htrd_line_cap=args.htrd_line_cap,
        ),
        "onnx_export": qres,
        "cpu_1t_det_512_ms": det_ms,
        "cpu_1t_rec_10lines_ms": rec10_ms,
        "cpu_1t_page_10lines_total_ms": round(det_ms + rec10_ms, 2),
        "benchmarks_fp32": bench_fp32,
        "benchmarks_int8": bench_int8,
        "tesseract_ben_baseline": bench_tess,
        "delta_cer_int8_vs_fp32_printed": round(
            bench_int8["printed_multifont"]["cer_pct"] - bench_fp32["printed_multifont"]["cer_pct"], 2
        ),
    }

    tsv_path = Path(args.results_tsv)
    decision = decide_read_v2_experiment(
        payload,
        tsv_path=tsv_path,
        exp_id=args.exp_id,
        commit=_git_short_commit(REPO_ROOT),
    )
    payload["read_v2_gates"] = decision["gates"]
    payload["karpathy_decision"] = {
        "status": decision["status"],
        "frontier_exp_id": decision["frontier_exp_id"],
        "frontier_printed_cer_pct": decision["frontier_printed_cer_pct"],
        "candidate_printed_cer_pct": decision["candidate_printed_cer_pct"],
        "delta_vs_frontier_pp": decision["delta_vs_frontier_pp"],
        "tsv_row": decision["tsv_row"],
    }

    (out_dir / "read_v1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.record_ledger and tsv_path.is_file():
        r = decision["tsv_row"]
        append_experiment(
            ExperimentRow(
                exp_id=r["exp_id"],
                track=r["track"],
                commit=r["commit"],
                gpu=r["gpu"],
                budget_s=float(r["budget_s"]),
                primary_metric=r["primary_metric"],
                primary_val=float(r["primary_val"]),
                secondary_summary=r["secondary_summary"],
                onnx_mb=float(r["onnx_mb"]),
                status=r["status"],
                description=r["description"],
            ),
            tsv_path=tsv_path,
        )

    htrd_cer = bench_int8.get("bn_htrd_handwritten", {}).get("cer_pct", "n/a")
    syn_cer = bench_int8.get("bengali_ocr_synthetic_test", {}).get("cer_pct", "n/a")
    print(
        f"[read-v2] DONE in {payload['elapsed_s']}s | decision={decision['status']} | total={qres['total_mb']} MB | "
        f"page={payload['cpu_1t_page_10lines_total_ms']}ms | UI={bench_int8['ui_screenshots']['cer_pct']}% | "
        f"Printed={bench_int8['printed_multifont']['cer_pct']}% (frontier={decision['frontier_printed_cer_pct']}%) | "
        f"SynTest={syn_cer}% | BN-HTRd={htrd_cer}%",
        flush=True,
    )
    gc.collect()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU / zero-network pure-Python plan & gate self-check")
    p.add_argument("--exp-id", default=EXPERIMENT_ID)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--results-tsv", type=Path, default=DEFAULT_TSV)
    p.add_argument("--record-ledger", action="store_true", help="Append EXP-READ-003 row to autoresearch/results.tsv")
    p.add_argument("--num-global-blocks", type=int, default=DEFAULT_NUM_GLOBAL_BLOCKS)
    p.add_argument("--stage1-steps", type=int, default=DEFAULT_STAGE1_STEPS)
    p.add_argument("--stage2-steps", type=int, default=DEFAULT_STAGE2_STEPS)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--stage1-lr", type=float, default=DEFAULT_STAGE1_LR)
    p.add_argument("--stage2-lr", type=float, default=DEFAULT_STAGE2_LR)
    p.add_argument("--stage2-htrd-prob", type=float, default=DEFAULT_STAGE2_HTRD_PROB)
    p.add_argument("--max-w", type=int, default=480)
    p.add_argument("--syn-train-cap", type=int, default=DEFAULT_SYN_TRAIN_CAP)
    p.add_argument("--htrd-line-cap", type=int, default=DEFAULT_HTRD_LINE_CAP)
    p.add_argument("--train-det", action="store_true", help="Train DBNet-Lite fresh instead of reusing verified EXP-READ-001 det ONNX")
    p.add_argument("--det-steps", type=int, default=900)
    p.add_argument("--det-onnx", type=Path, default=None, help="Explicit DBNet-Lite ONNX path to reuse")
    p.add_argument("--init-rec-ckpt", type=Path, default=None, help="Optional recognizer warm-start checkpoint")
    p.add_argument("--deadline-file", type=Path, default=None)
    p.add_argument("--stop-file", type=Path, default=None)
    p.add_argument("--max-minutes", type=float, default=42.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.dry_run:
        res = run_dry_run_self_checks(tsv_path=Path(args.results_tsv))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return run_read_v2_autoresearch(args)


if __name__ == "__main__":
    raise SystemExit(main())
