"""EXP-READ-004 (Karpathy AutoResearch): Shobdo Read v2.1 Lean 6.19 MB Wild-Document + 3-Stage Curriculum OCR.

Extends `scripts/autoresearch_read_v2.py` while preserving the lean `num_global_blocks=2`
(`6.19 MB`, `0` SGM nodes, `0` ConvInteger) edge architecture:
  1. Wild-Document Camera Augmentation (`apply_wild_document_aug`): affine skew/shear, uneven
     directional illumination/shadow gradient, subtle Gaussian defocus, paper grain, and
     stroke-width erosion/dilation jitter (works on PIL/NumPy in GPU runs AND pure-Python RGB grids).
  2. Exact-Valley-Match `BN-HTRd` filtering (`filter_aligned_htrd_pages`, never uniform slicing).
  3. 3-Stage Cosine Warm-Restart Curriculum (`13,500` steps):
       - Stage 1 (0..7,500): 100% clean printed multi-font + crisp UI + synthetic (`0%` htrd/wild).
       - Stage 2 (7,500..11,000): Cosine warm restart (`4.5e-4 -> 4.5e-5`) on 70% printed+UI+syn+wild
         replay + 30% exact-aligned `BN-HTRd` handwritten + EMA (`0.995`).
       - Stage 3 (11,000..13,500): Low-LR cosine warm restart (`1.8e-4 -> 1.0e-5`) printed+wild+htrd
         joint polish with printed-guarded Tail SWA (`k=5`).
  4. Evaluates UI, Printed Multi-Font, SynTest, Real Handwritten `BN-HTRd`, AND deterministic
     Wild Camera Printed Stress Split (`wild_camera_printed`, `N=200`) vs Tesseract 5 `ben`
     (gracefully installs `tesseract-ocr` + `tesseract-ocr-ben` when apt is available, or preserves
     verified baseline with explicit provenance).
  5. Emits drop-in `read_v1.json` (strict `allow_nan=False`) + `read_v1_bundle.tar.gz`, supports
     `--dry-run` (zero GPU/network), and enforces Karpathy KEEP/DISCARD gate against
     `autoresearch/results.tsv` (`2.14%` printed frontier + `<19.27%` handwritten target).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import io
import json
import math
import os
from pathlib import Path
import queue
import random
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.antileak_global import assert_registered_source
from scripts.autoresearch_ledger import (
    DEFAULT_TSV,
    ExperimentRow,
    append_experiment,
    best_by_track,
    decide_keep_or_discard,
    load_results,
)
from scripts.autoresearch_read_v2 import (
    DEFAULT_BONG_LINE_CAP,
    DEFAULT_EMA_DECAY,
    DEFAULT_HTRD_LINE_CAP,
    DEFAULT_MAX_EDGE_BYTES,
    DEFAULT_MAX_INT8_FP32_DELTA_PCT,
    DEFAULT_MAX_TOTAL_MB,
    DEFAULT_NUM_GLOBAL_BLOCKS,
    DEFAULT_SGM_WEIGHT,
    DEFAULT_SYN_TRAIN_CAP,
    DEFAULT_TARGET_PAGE_MS,
    DEFAULT_TARGET_TOTAL_MB,
    MENDELEY_BN_HTRD_DATASET_ID,
    MENDELEY_BN_HTRD_DOI,
    MENDELEY_BN_HTRD_LICENSE,
    _atomic_save_pt,
    _border_median_rgb,
    _collate_border_median,
    _compute_sgm_ce_loss,
    _eval_onnx_rec,
    _eval_tesseract_baseline,
    _export_read_v2_onnx,
    _git_short_commit,
    _load_clean_bangla_sentences,
    _load_real_ocr_datasets_v2,
    _refresh_batchnorm_stats,
    augment_line_border_median,
    cosine_lr_with_warmup,
    extract_bn_htrd_lines_from_zip,
    filter_aligned_htrd_pages,
    normalize_htrd_scrub_text,
    parse_bn_htrd_xlsx_lines,
    parse_yolo_line_boxes,
    scrub_bn_htrd_records,
    verify_htrd_zero_leakage,
)
from shobdo_read.config import ReadConfig
from shobdo_read.vocab import READ_SYMBOLS

# ---------------------------------------------------------------------------
# Experiment Constants & 3-Stage Curriculum Defaults
# ---------------------------------------------------------------------------

EXPERIMENT_ID = "EXP-READ-004"
READ_REVISION = "v2.1"
TRACK = "read"

DEFAULT_WORK = Path("/content/shobdo/read_v21_work")
DEFAULT_OUT = Path("/content/shobdo/out")

VERIFIED_READ_CORPORA: tuple[str, ...] = (
    "aplycaebous/BanglaTLit",
    "zmsali/bangla-dialect-normalization",
    "rifathridoy/bengali-ocr-synthetic",
    "Reza2kn/bangla-ocr-double-benchmark",
    "google-fonts/bengali-ofl-12",
)
VERIFIED_READ_V23_EXTRA_CORPORA: tuple[str, ...] = (
    "mehedihasanbijoy/BanglaPRCorpus",
    "nahid-hub/BanglaGEC",
)
DEFAULT_MIN_WILD_RIGHT_PAD_PX = 8
DEFAULT_READ_WORKERS = min(8, os.cpu_count() or 4)

DEFAULT_STAGE1_STEPS = 7500
DEFAULT_STAGE2_STEPS = 3500
DEFAULT_STAGE3_STEPS = 2500
DEFAULT_TOTAL_STEPS = DEFAULT_STAGE1_STEPS + DEFAULT_STAGE2_STEPS + DEFAULT_STAGE3_STEPS  # 13,500

DEFAULT_STAGE1_LR = 1.5e-3
DEFAULT_STAGE1_MIN_LR = 1.5e-4
DEFAULT_STAGE1_WARMUP = 500

DEFAULT_STAGE2_LR = 4.5e-4
DEFAULT_STAGE2_MIN_LR = 4.5e-5
DEFAULT_STAGE2_WARMUP = 120
DEFAULT_STAGE2_HTRD_PROB = 0.30
DEFAULT_STAGE2_WILD_PROB = 0.22

DEFAULT_STAGE3_LR = 1.8e-4
DEFAULT_STAGE3_MIN_LR = 1.0e-5
DEFAULT_STAGE3_WARMUP = 80
DEFAULT_STAGE3_HTRD_PROB = 0.22
DEFAULT_STAGE3_WILD_PROB = 0.18

DEFAULT_SWA_TOP_K = 5
DEFAULT_SWA_STAGE3_START_FRAC = 0.20
DEFAULT_MAX_PRINTED_REGRESSION_PP = 0.25

DEFAULT_FRONTIER_PRINTED_CER_PCT = 2.14
DEFAULT_TARGET_HTRD_CER_PCT = 19.27
DEFAULT_TARGET_WILD_CER_PCT = 7.33
DEFAULT_WILD_SPLIT_N = 200
DEFAULT_WILD_SPLIT_SEED = 20261208

BANGLA_HASANTA = "\u09cd"

READ_PRESETS: dict[str, dict[str, Any]] = {
    "exp_read_004": {
        "exp_id": EXPERIMENT_ID,
        "revision": READ_REVISION,
        "preset": "exp_read_004",
        "num_global_blocks": DEFAULT_NUM_GLOBAL_BLOCKS,
        "max_total_mb": DEFAULT_MAX_TOTAL_MB,
        "dropout": 0.0,
        "sgm_label_smoothing": 0.0,
        "stage1_steps": DEFAULT_STAGE1_STEPS,
        "stage2_steps": DEFAULT_STAGE2_STEPS,
        "stage3_steps": DEFAULT_STAGE3_STEPS,
        "stage1_warmup": DEFAULT_STAGE1_WARMUP,
        "stage2_warmup": DEFAULT_STAGE2_WARMUP,
        "stage3_warmup": DEFAULT_STAGE3_WARMUP,
        "stage2_htrd_prob": DEFAULT_STAGE2_HTRD_PROB,
        "stage2_wild_prob": DEFAULT_STAGE2_WILD_PROB,
        "stage3_htrd_prob": DEFAULT_STAGE3_HTRD_PROB,
        "stage3_wild_prob": DEFAULT_STAGE3_WILD_PROB,
        "ema_decay": DEFAULT_EMA_DECAY,
        "swa_top_k": DEFAULT_SWA_TOP_K,
        "batch_size": 32,
        "max_w": 480,
        "syn_train_cap": DEFAULT_SYN_TRAIN_CAP,
        "htrd_line_cap": DEFAULT_HTRD_LINE_CAP,
        "extra_prose_cap": 0,
        "use_full_bn_htrd": False,
        "conjunct_boost": 1,
        "wild_enhanced": False,
        "handwriting_aug": False,
        "view_consistency_weight": 0.0,
        "num_workers": 1,
        "max_minutes": 45.0,
        "frontier_printed_cer_pct": DEFAULT_FRONTIER_PRINTED_CER_PCT,
        "target_htrd_cer_pct": DEFAULT_TARGET_HTRD_CER_PCT,
        "target_wild_cer_pct": DEFAULT_TARGET_WILD_CER_PCT,
        "training_mode": "read_v21_wild_camera_3stage_cosine_warm_restart_swa_k5",
        "description": (
            "Lean num_global=2 (6.19MB, 0 SGM, 0 ConvInteger) + Wild-Document Camera Aug + exact-valley BN-HTRd + "
            "3-Stage Cosine Warm-Restart Curriculum (7.5k clean -> 3.5k 70/30 wild+HTRd -> 2.5k low-LR polish + Tail SWA k=5)"
        ),
    },
    "exp_read_005_a100": {
        "exp_id": "EXP-READ-005",
        "revision": "v2.2",
        "preset": "exp_read_005_a100",
        "num_global_blocks": DEFAULT_NUM_GLOBAL_BLOCKS,
        "max_total_mb": DEFAULT_MAX_TOTAL_MB,
        "dropout": 0.0,
        "sgm_label_smoothing": 0.0,
        "stage1_steps": 9500,
        "stage2_steps": 7500,
        "stage3_steps": 5000,
        "stage1_warmup": 600,
        "stage2_warmup": 200,
        "stage3_warmup": 120,
        "stage2_htrd_prob": 0.38,
        "stage2_wild_prob": 0.28,
        "stage3_htrd_prob": 0.28,
        "stage3_wild_prob": 0.24,
        "ema_decay": DEFAULT_EMA_DECAY,
        "swa_top_k": 6,
        "batch_size": 32,
        "max_w": 480,
        "syn_train_cap": 20000,
        "htrd_line_cap": 4500,
        "extra_prose_cap": 0,
        "use_full_bn_htrd": False,
        "conjunct_boost": 2,
        "wild_enhanced": True,
        "handwriting_aug": False,
        "view_consistency_weight": 0.0,
        "num_workers": 1,
        "max_minutes": 145.0,
        "frontier_printed_cer_pct": 2.02,
        "target_htrd_cer_pct": 14.0,
        "target_wild_cer_pct": 4.5,
        "training_mode": "read_v22_a100_conjunct_oversample_wild_jpeg_trap_22k_3stage_swa_k6",
        "description": (
            "Read v2.2 A100/L4 Frontier (EXP-READ-005): Lean num_global=2 (6.19MB, <7MB, 0 SGM, 0 ConvInteger) + "
            "Bengali conjunct (hasanta) 2x oversampling + enhanced Wild-Document Camera Aug (JPEG block quant + perspective trapezoid jitter) + "
            "22k-step 3-Stage Cosine Warm-Restart Curriculum (9.5k clean -> 7.5k htrd=0.38/wild=0.28 -> 5.0k joint polish + Tail SWA k=6) inside 145m"
        ),
    },
    "exp_read_006_h100": {
        "exp_id": "EXP-READ-006",
        "revision": "v2.3",
        "preset": "exp_read_006_h100",
        "num_global_blocks": 3,
        "max_total_mb": 8.5,
        "dropout": 0.10,
        "sgm_label_smoothing": 0.05,
        "stage1_steps": 14000,
        "stage2_steps": 12000,
        "stage3_steps": 8000,
        "stage1_warmup": 800,
        "stage2_warmup": 300,
        "stage3_warmup": 180,
        "stage2_htrd_prob": 0.40,
        "stage2_wild_prob": 0.25,
        "stage3_htrd_prob": 0.32,
        "stage3_wild_prob": 0.22,
        "ema_decay": 0.997,
        "swa_top_k": 8,
        "batch_size": 64,
        "max_w": 640,
        "syn_train_cap": 27007,
        "htrd_line_cap": 16000,
        "extra_prose_cap": 40000,
        "use_full_bn_htrd": True,
        "conjunct_boost": 2,
        "wild_enhanced": True,
        "handwriting_aug": True,
        "view_consistency_weight": 0.05,
        "num_workers": DEFAULT_READ_WORKERS,
        "max_minutes": 145.0,
        "frontier_printed_cer_pct": 1.87,
        "target_htrd_cer_pct": 10.0,
        "target_wild_cer_pct": 3.5,
        "training_mode": "read_v23_h100_3global_640w_full_htrd_hwaug_vkl_34k_3stage_swa_k8",
        "description": (
            "Read v2.3 H100/A100 Frontier (EXP-READ-006): 3-GlobalBlock SVTR-LCNet (~7.01MB <= 8.5MB, 0 SGM, 0 ConvInteger) + "
            "max_w=640 (T=160) + dropout=0.10 + SGM label_smoothing=0.05 + Full CC-BY-4.0 Mendeley BN-HTRd GT-boxed lines (0 leakage vs 75 Reza2kn pages) + "
            "uncapped syn_train=27007 + scrubbed BanglaPR/BanglaGEC prose + handwriting elastic/ink/cutout aug + >=8px right margin + "
            "parallel PIL prefetch + view-consistency CTC KL (0.05) + 34k 3-stage curriculum (14k/12k/8k, bs=64, bf16, EMA 0.997, Tail SWA k=8)"
        ),
    },
    "exp_read_007_a100": {
        "exp_id": "EXP-READ-007",
        "revision": "v3.0",
        "preset": "exp_read_007_a100",
        "num_global_blocks": 3,
        "max_total_mb": 8.5,
        "dropout": 0.10,
        "sgm_label_smoothing": 0.05,
        "stage1_steps": 20000,
        "stage2_steps": 18000,
        "stage3_steps": 12000,
        "stage1_warmup": 900,
        "stage2_warmup": 350,
        "stage3_warmup": 200,
        "stage2_htrd_prob": 0.42,
        "stage2_wild_prob": 0.25,
        "stage3_htrd_prob": 0.34,
        "stage3_wild_prob": 0.22,
        "ema_decay": 0.997,
        "swa_top_k": 10,
        "batch_size": 64,
        "max_w": 640,
        "syn_train_cap": 27007,
        "htrd_line_cap": 16000,
        "extra_prose_cap": 80000,
        "use_full_bn_htrd": True,
        "conjunct_boost": 3,
        "wild_enhanced": True,
        "handwriting_aug": True,
        "view_consistency_weight": 0.06,
        "train_det": True,
        "num_workers": DEFAULT_READ_WORKERS,
        "max_minutes": 115.0,
        "frontier_printed_cer_pct": 1.81,
        "target_htrd_cer_pct": 5.5,
        "target_wild_cer_pct": 2.5,
        "training_mode": "read_v30_a100_h100_3global_640w_full_htrd_conj3_det1500_50k_swa_k10",
        "description": (
            "Read v3.0 A100/H100 Extreme Frontier (EXP-READ-007): 3-GlobalBlock SVTR-LCNet (<=8.5MB INT8, 0 SGM, 0 ConvInteger) + "
            "upgraded DBNet-Lite 1500-step detector + max_w=640 + 3x Bengali conjunct oversampling + full CC-BY-4.0 BN-HTRd + "
            "80k BanglaPR/BanglaGEC prose + enhanced Wild Camera & Handwriting aug + view-consistency KL (0.06) + "
            "50k 3-stage curriculum (20k/18k/12k, bs=64, bf16, EMA 0.997, Tail SWA k=10)"
        ),
    },
}


def has_bangla_conjunct(text: str) -> bool:
    """Return True iff `text` contains a Bengali conjunct formed with hasanta (`\\u09cd`)."""
    return BANGLA_HASANTA in str(text or "")


def _extract_conjunct_row_text(row: Any) -> str:
    if isinstance(row, str):
        return row
    if isinstance(row, Mapping):
        for key in ("text", "label", "tgt", "transcript", "src"):
            val = row.get(key)
            if isinstance(val, str):
                return val
        return ""
    if isinstance(row, (tuple, list)) and len(row) >= 2 and isinstance(row[1], str):
        return row[1]
    return ""


def oversample_conjunct_lines(rows: Sequence[Any], boost: int = 2) -> list[Any]:
    """Deterministically oversample Bengali conjunct (`\\u09cd` hasanta) lines by factor `boost`.

    Supports `(image, text)` tuples, dict/Mapping records (`text`/`label`/`tgt`), and raw `str` lines.
    Targets the -6.63 pp handwritten conjunct gap without mutating input sequences.
    """
    b = int(boost)
    if b <= 1 or not rows:
        return list(rows)
    out: list[Any] = []
    for row in rows:
        out.append(row)
        if has_bangla_conjunct(_extract_conjunct_row_text(row)):
            for _ in range(b - 1):
                out.append(row)
    return out


# ---------------------------------------------------------------------------
# Strict JSON Sanitization (allow_nan=False) & Provenance Verification
# ---------------------------------------------------------------------------

def sanitize_json_value(value: Any) -> Any:
    """Recursively sanitize non-finite floats and coerce scalars for strict `allow_nan=False` JSON."""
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
    """Atomically write strict JSON (`allow_nan=False`) after recursive sanitization."""
    text = json.dumps(sanitize_json_value(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def verify_read_v21_provenance(
    registry_path: Path | None = None,
    *,
    include_v23_extra: bool = False,
) -> dict[str, Any]:
    """Assert every Read v2.1/v2.2/v2.3 training/eval corpus and font pack is clean-room registered."""
    corpora = list(VERIFIED_READ_CORPORA)
    if include_v23_extra:
        corpora.extend(VERIFIED_READ_V23_EXTRA_CORPORA)
    entries: dict[str, dict[str, Any]] = {}
    kwargs = {"registry_path": registry_path} if registry_path is not None else {}
    for cid in corpora:
        ent = assert_registered_source(cid, **kwargs)
        entries[cid] = {"spdx": ent["spdx"], "kind": ent["kind"]}
    return {"verified_corpora": corpora, "entries": entries, "ok": True}


# ---------------------------------------------------------------------------
# Wild-Document Camera Augmentation (PIL/NumPy + Pure-Python Grid Support)
# ---------------------------------------------------------------------------

def _clamp_u8(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 255.0:
        return 255
    return int(round(v))


def _grid_border_median_rgb(grid: list[list[tuple[int, int, int]]]) -> tuple[int, int, int]:
    h = len(grid)
    w = len(grid[0]) if h else 0
    if h == 0 or w == 0:
        return (245, 245, 245)
    rim: list[tuple[int, int, int]] = []
    for x in range(w):
        rim.append(grid[0][x])
        rim.append(grid[h - 1][x])
    for y in range(h):
        rim.append(grid[y][0])
        rim.append(grid[y][w - 1])
    return (
        int(statistics.median(p[0] for p in rim)),
        int(statistics.median(p[1] for p in rim)),
        int(statistics.median(p[2] for p in rim)),
    )


def _apply_wild_aug_pure_grid(
    grid: list[list[tuple[int, int, int]]],
    rng: random.Random,
    *,
    severity: str = "train",
    enhanced: bool = False,
    right_pad_px: int | None = None,
) -> tuple[list[list[tuple[int, int, int]]], dict[str, Any]]:
    """Pure-Python reference implementation of Wild-Document Camera Augmentation on RGB pixel grids."""
    h = len(grid)
    w = len(grid[0]) if h else 0
    if h == 0 or w == 0:
        return grid, {"backend": "pure_python_grid", "ops": []}

    stress = severity == "eval_stress"
    bg = _grid_border_median_rgb(grid)
    cur = [[(int(c[0]), int(c[1]), int(c[2])) for c in row] for row in grid]
    ops: list[str] = []
    meta: dict[str, Any] = {"backend": "pure_python_grid", "severity": severity}
    if enhanced:
        meta["enhanced"] = True

    eff_rpad = 0 if right_pad_px is None else max(0, int(right_pad_px))
    if eff_rpad > 0:
        cur = [row + [bg] * eff_rpad for row in cur]
        w = len(cur[0])
        ops.append("right_margin_pad")
        meta["right_margin_pad_px"] = eff_rpad

    # 1. Affine skew / shear with bilinear interpolation
    if stress or rng.random() < 0.75:
        sx = rng.uniform(0.05, 0.13) * rng.choice((-1.0, 1.0)) if stress else rng.uniform(-0.14, 0.14)
        sy = rng.uniform(-0.03, 0.03)
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
        warped: list[list[tuple[int, int, int]]] = []
        for y in range(h):
            row_out: list[tuple[int, int, int]] = []
            dy = y - cy
            for x in range(w):
                dx = x - cx
                src_x = dx + sx * dy + cx
                src_y = sy * dx + dy + cy
                ix, iy = int(math.floor(src_x)), int(math.floor(src_y))
                if 0 <= ix < w - 1 and 0 <= iy < h - 1:
                    fx, fy = src_x - ix, src_y - iy
                    p00, p10 = cur[iy][ix], cur[iy][ix + 1]
                    p01, p11 = cur[iy + 1][ix], cur[iy + 1][ix + 1]
                    rgb = tuple(
                        _clamp_u8(
                            (1 - fx) * (1 - fy) * p00[ch]
                            + fx * (1 - fy) * p10[ch]
                            + (1 - fx) * fy * p01[ch]
                            + fx * fy * p11[ch]
                        )
                        for ch in range(3)
                    )
                    row_out.append((rgb[0], rgb[1], rgb[2]))
                else:
                    row_out.append(bg)
            warped.append(row_out)
        cur = warped
        ops.append("affine_skew_shear")
        meta["shear_x"] = round(sx, 4)
        meta["shear_y"] = round(sy, 4)

    # 2. Stroke-width erosion / dilation jitter (3x3 morphological min/max blended smoothly)
    if stress or rng.random() < 0.50:
        mode = rng.choice(("dilate_ink", "erode_ink"))
        alpha = rng.uniform(0.28, 0.55) if stress else rng.uniform(0.20, 0.55)
        morph: list[list[tuple[int, int, int]]] = []
        for y in range(h):
            y0, y1 = max(0, y - 1), min(h - 1, y + 1)
            row_m: list[tuple[int, int, int]] = []
            for x in range(w):
                x0, x1 = max(0, x - 1), min(w - 1, x + 1)
                nb = [cur[yy][xx] for yy in range(y0, y1 + 1) for xx in range(x0, x1 + 1)]
                base = cur[y][x]
                if mode == "dilate_ink":
                    ext = (min(p[0] for p in nb), min(p[1] for p in nb), min(p[2] for p in nb))
                else:
                    ext = (max(p[0] for p in nb), max(p[1] for p in nb), max(p[2] for p in nb))
                row_m.append((
                    _clamp_u8((1.0 - alpha) * base[0] + alpha * ext[0]),
                    _clamp_u8((1.0 - alpha) * base[1] + alpha * ext[1]),
                    _clamp_u8((1.0 - alpha) * base[2] + alpha * ext[2]),
                ))
            morph.append(row_m)
        cur = morph
        ops.append("stroke_width_jitter")
        meta["stroke_op"] = mode
        meta["stroke_alpha"] = round(alpha, 3)

    # 3. Uneven directional illumination / shadow gradient + subtle vignette
    if stress or rng.random() < 0.80:
        ang = rng.uniform(0.0, 2.0 * math.pi)
        ca, sa = math.cos(ang), math.sin(ang)
        shadow_min = rng.uniform(0.60, 0.78) if stress else rng.uniform(0.62, 0.88)
        illum: list[list[tuple[int, int, int]]] = []
        for y in range(h):
            ny = (y / max(h - 1, 1)) - 0.5
            row_i: list[tuple[int, int, int]] = []
            for x in range(w):
                nx = (x / max(w - 1, 1)) - 0.5
                proj = max(-0.75, min(0.75, nx * ca + ny * sa))
                grad = shadow_min + (1.0 - shadow_min) * ((proj + 0.75) / 1.5)
                vig = 1.0 - 0.08 * (nx * nx + ny * ny)
                gain = max(0.45, min(1.08, grad * vig))
                p = cur[y][x]
                row_i.append((_clamp_u8(p[0] * gain), _clamp_u8(p[1] * gain), _clamp_u8(p[2] * gain)))
            illum.append(row_i)
        cur = illum
        ops.append("uneven_illumination_shadow")
        meta["shadow_min_gain"] = round(shadow_min, 3)
        meta["shadow_angle_deg"] = round(math.degrees(ang), 1)

    # 4. Subtle Gaussian defocus (separable 3-tap [0.25, 0.5, 0.25])
    if stress or rng.random() < 0.55:
        passes = 1
        tmp_h: list[list[tuple[int, int, int]]] = []
        for y in range(h):
            r_h: list[tuple[int, int, int]] = []
            for x in range(w):
                pl, pc, pr = cur[y][max(0, x - 1)], cur[y][x], cur[y][min(w - 1, x + 1)]
                r_h.append((
                    _clamp_u8(0.25 * pl[0] + 0.5 * pc[0] + 0.25 * pr[0]),
                    _clamp_u8(0.25 * pl[1] + 0.5 * pc[1] + 0.25 * pr[1]),
                    _clamp_u8(0.25 * pl[2] + 0.5 * pc[2] + 0.25 * pr[2]),
                ))
            tmp_h.append(r_h)
        blurred: list[list[tuple[int, int, int]]] = []
        for y in range(h):
            yu, yd = max(0, y - 1), min(h - 1, y + 1)
            r_v: list[tuple[int, int, int]] = []
            for x in range(w):
                pu, pc, pd = tmp_h[yu][x], tmp_h[y][x], tmp_h[yd][x]
                r_v.append((
                    _clamp_u8(0.25 * pu[0] + 0.5 * pc[0] + 0.25 * pd[0]),
                    _clamp_u8(0.25 * pu[1] + 0.5 * pc[1] + 0.25 * pd[1]),
                    _clamp_u8(0.25 * pu[2] + 0.5 * pc[2] + 0.25 * pd[2]),
                ))
            blurred.append(r_v)
        cur = blurred
        ops.append("gaussian_defocus")
        meta["blur_passes"] = passes

    # 5. Paper grain & warm camera tint noise
    if stress or rng.random() < 0.70:
        sigma = rng.uniform(4.5, 8.5) if stress else rng.uniform(2.5, 8.5)
        warm_b = rng.uniform(-8.0, 2.0)
        grainy: list[list[tuple[int, int, int]]] = []
        for y in range(h):
            r_g: list[tuple[int, int, int]] = []
            for x in range(w):
                n_val = rng.gauss(0.0, sigma)
                p = cur[y][x]
                r_g.append((_clamp_u8(p[0] + n_val), _clamp_u8(p[1] + n_val), _clamp_u8(p[2] + n_val + warm_b)))
            grainy.append(r_g)
        cur = grainy
        ops.append("paper_grain")
        meta["grain_sigma"] = round(sigma, 2)

    # 6. Enhanced v2.2 ops (active only when enhanced=True): perspective trapezoid jitter + JPEG-like 8x8 block quantization
    if enhanced:
        if stress or rng.random() < 0.65:
            trap_x = rng.uniform(0.03, 0.07) * rng.choice((-1.0, 1.0)) if stress else rng.uniform(-0.075, 0.075)
            trap_y = rng.uniform(-0.04, 0.04)
            cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
            warped_t: list[list[tuple[int, int, int]]] = []
            for y in range(h):
                ny = (y - cy) / max(h - 1, 1)
                sx_row = max(0.82, min(1.18, 1.0 + trap_x * ny))
                row_t: list[tuple[int, int, int]] = []
                for x in range(w):
                    nx = (x - cx) / max(w - 1, 1)
                    sy_col = max(0.86, min(1.14, 1.0 + trap_y * nx))
                    src_x = (x - cx) * sx_row + cx
                    src_y = (y - cy) * sy_col + cy
                    ix, iy = int(math.floor(src_x)), int(math.floor(src_y))
                    if 0 <= ix < w - 1 and 0 <= iy < h - 1:
                        fx, fy = src_x - ix, src_y - iy
                        p00, p10 = cur[iy][ix], cur[iy][ix + 1]
                        p01, p11 = cur[iy + 1][ix], cur[iy + 1][ix + 1]
                        row_t.append((
                            _clamp_u8((1 - fx) * (1 - fy) * p00[0] + fx * (1 - fy) * p10[0] + (1 - fx) * fy * p01[0] + fx * fy * p11[0]),
                            _clamp_u8((1 - fx) * (1 - fy) * p00[1] + fx * (1 - fy) * p10[1] + (1 - fx) * fy * p01[1] + fx * fy * p11[1]),
                            _clamp_u8((1 - fx) * (1 - fy) * p00[2] + fx * (1 - fy) * p10[2] + (1 - fx) * fy * p01[2] + fx * fy * p11[2]),
                        ))
                    else:
                        row_t.append(bg)
                warped_t.append(row_t)
            cur = warped_t
            ops.append("perspective_trapezoid_jitter")
            meta["trapezoid_x"] = round(trap_x, 4)
            meta["trapezoid_y"] = round(trap_y, 4)

        if stress or rng.random() < 0.65:
            q_step = rng.randint(8, 14) if stress else rng.randint(6, 14)
            blk_alpha = rng.uniform(0.14, 0.26) if stress else rng.uniform(0.10, 0.24)
            quant_grid: list[list[tuple[int, int, int]]] = [[(0, 0, 0)] * w for _ in range(h)]
            for by in range(0, h, 8):
                by1 = min(h, by + 8)
                for bx in range(0, w, 8):
                    bx1 = min(w, bx + 8)
                    cnt = max(1, (by1 - by) * (bx1 - bx))
                    mr = sum(cur[yy][xx][0] for yy in range(by, by1) for xx in range(bx, bx1)) / cnt
                    mg = sum(cur[yy][xx][1] for yy in range(by, by1) for xx in range(bx, bx1)) / cnt
                    mb = sum(cur[yy][xx][2] for yy in range(by, by1) for xx in range(bx, bx1)) / cnt
                    for yy in range(by, by1):
                        for xx in range(bx, bx1):
                            p = cur[yy][xx]
                            qr = round(((1.0 - blk_alpha) * p[0] + blk_alpha * mr) / q_step) * q_step
                            qg = round(((1.0 - blk_alpha) * p[1] + blk_alpha * mg) / q_step) * q_step
                            qb = round(((1.0 - blk_alpha) * p[2] + blk_alpha * mb) / q_step) * q_step
                            quant_grid[yy][xx] = (_clamp_u8(qr), _clamp_u8(qg), _clamp_u8(qb))
            cur = quant_grid
            ops.append("jpeg_block_quantization")
            meta["jpeg_quant_step"] = q_step
            meta["jpeg_block_alpha"] = round(blk_alpha, 3)

    meta["ops"] = ops
    return cur, meta


def apply_wild_document_aug(
    img: Any,
    rng: random.Random,
    *,
    severity: str = "train",
    return_meta: bool = False,
    enhanced: bool = False,
    right_pad_px: int | None = None,
) -> Any:
    """Wild-Document Camera Augmentation (affine skew/shear, shadow gradient, defocus, grain, stroke jitter).

    Ensures >=8px right-margin border-median padding on PIL images by default (or explicit `right_pad_px`
    on pure-Python RGB grids) before affine/perspective warps to prevent trailing-period clipping.
    When `enhanced=True`, also applies mild perspective trapezoid jitter and JPEG-like 8x8 block quantization.
    """
    if isinstance(img, list):
        out_grid, meta = _apply_wild_aug_pure_grid(
            img, rng, severity=severity, enhanced=enhanced, right_pad_px=right_pad_px
        )
        return (out_grid, meta) if return_meta else out_grid

    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter

    stress = severity == "eval_stress"
    out = img.convert("RGB")
    bg = _border_median_rgb(out)
    ops: list[str] = []
    meta: dict[str, Any] = {"backend": "pil_numpy", "severity": severity}
    if enhanced:
        meta["enhanced"] = True

    # 0. Safe >=8px right-margin border-median padding before geometric warps (stops trailing-period clipping)
    eff_rpad = (
        (DEFAULT_MIN_WILD_RIGHT_PAD_PX if stress else rng.randint(DEFAULT_MIN_WILD_RIGHT_PAD_PX, 16))
        if right_pad_px is None
        else max(0, int(right_pad_px))
    )
    if eff_rpad > 0:
        w0, h0 = out.size
        padded = Image.new("RGB", (w0 + eff_rpad, h0), bg)
        padded.paste(out, (0, 0))
        out = padded
        ops.append("right_margin_pad")
        meta["right_margin_pad_px"] = eff_rpad

    # 1. Affine skew / shear + mild perspective tilt
    if stress or rng.random() < 0.75:
        w, h = out.size
        sx = rng.uniform(0.05, 0.13) * rng.choice((-1.0, 1.0)) if stress else rng.uniform(-0.14, 0.14)
        sy = rng.uniform(-0.032, 0.032)
        tx = -sx * (h * 0.5)
        ty = -sy * (w * 0.5)
        out = out.transform(
            (w, h),
            Image.Transform.AFFINE,
            (1.0, sx, tx, sy, 1.0, ty),
            resample=Image.Resampling.BILINEAR,
            fillcolor=bg,
        )
        ops.append("affine_skew_shear")
        meta["shear_x"] = round(sx, 4)
        meta["shear_y"] = round(sy, 4)

    # 2. Stroke-width erosion / dilation jitter (blended so Bengali matra & kars remain legible)
    if stress or rng.random() < 0.50:
        mode = rng.choice(("dilate_ink", "erode_ink"))
        alpha = rng.uniform(0.28, 0.55) if stress else rng.uniform(0.20, 0.55)
        filt = ImageFilter.MinFilter(3) if mode == "dilate_ink" else ImageFilter.MaxFilter(3)
        out = Image.blend(out, out.filter(filt), alpha)
        ops.append("stroke_width_jitter")
        meta["stroke_op"] = mode
        meta["stroke_alpha"] = round(alpha, 3)

    # 3. Uneven directional illumination / shadow gradient + subtle vignette + paper grain (vectorized NumPy)
    arr = np.asarray(out, dtype=np.float32)
    hh, ww = arr.shape[:2]
    if stress or rng.random() < 0.80:
        ang = rng.uniform(0.0, 2.0 * math.pi)
        shadow_min = rng.uniform(0.58, 0.78) if stress else rng.uniform(0.60, 0.88)
        yy = np.linspace(-0.5, 0.5, max(hh, 1), dtype=np.float32)[:, None]
        xx = np.linspace(-0.5, 0.5, max(ww, 1), dtype=np.float32)[None, :]
        proj = np.clip(xx * math.cos(ang) + yy * math.sin(ang), -0.75, 0.75)
        grad = shadow_min + (1.0 - shadow_min) * ((proj + 0.75) / 1.5)
        vig = 1.0 - 0.08 * (xx * xx + yy * yy)
        gain = np.clip(grad * vig, 0.45, 1.08)[:, :, None]
        arr = arr * gain
        ops.append("uneven_illumination_shadow")
        meta["shadow_min_gain"] = round(shadow_min, 3)
        meta["shadow_angle_deg"] = round(math.degrees(ang), 1)

    if stress or rng.random() < 0.70:
        sigma = rng.uniform(4.5, 8.5) if stress else rng.uniform(2.5, 8.5)
        np_rng = np.random.default_rng(rng.randrange(0, 2**31 - 1))
        noise = np_rng.normal(0.0, sigma, size=(hh, ww, 1)).astype(np.float32)
        warm = np.array([[[0.0, -0.5, rng.uniform(-8.0, 2.0)]]], dtype=np.float32)
        arr = arr + noise + warm
        ops.append("paper_grain")
        meta["grain_sigma"] = round(sigma, 2)

    out = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # 4. Subtle Gaussian defocus + mild camera contrast jitter
    if stress or rng.random() < 0.55:
        rad = rng.uniform(0.45, 1.05) if stress else rng.uniform(0.30, 0.95)
        out = out.filter(ImageFilter.GaussianBlur(radius=rad))
        ops.append("gaussian_defocus")
        meta["blur_radius"] = round(rad, 3)

    if stress or rng.random() < 0.45:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.80, 1.25))

    # 5. Enhanced v2.2 ops (active only when enhanced=True): perspective trapezoid jitter + JPEG block quantization
    if enhanced:
        if stress or rng.random() < 0.65:
            w, h = out.size
            dx_top = rng.uniform(-0.045, 0.045) * w
            dx_bot = -dx_top
            dy_l = rng.uniform(-0.06, 0.06) * h
            dy_r = rng.uniform(-0.06, 0.06) * h
            quad = (
                dx_top,
                dy_l,
                dx_bot,
                h - 1.0 + dy_l,
                w - 1.0 - dx_bot,
                h - 1.0 + dy_r,
                w - 1.0 - dx_top,
                dy_r,
            )
            out = out.transform(
                (w, h),
                Image.Transform.QUAD,
                quad,
                resample=Image.Resampling.BILINEAR,
                fillcolor=bg,
            )
            ops.append("perspective_trapezoid_jitter")
            meta["trapezoid_dx_top_px"] = round(dx_top, 2)
            meta["trapezoid_dy_lr_px"] = [round(dy_l, 2), round(dy_r, 2)]

        if stress or rng.random() < 0.65:
            q_val = rng.randint(48, 72) if stress else rng.randint(50, 80)
            try:
                buf = io.BytesIO()
                out.save(buf, format="JPEG", quality=q_val, subsampling=2)
                buf.seek(0)
                out = Image.open(buf).convert("RGB")
                ops.append("jpeg_block_quantization")
                meta["jpeg_quality"] = q_val
            except OSError:
                q_step = 10.0
                q_arr = np.asarray(out, dtype=np.float32)
                q_arr = np.clip(np.round(q_arr / q_step) * q_step, 0.0, 255.0).astype(np.uint8)
                out = Image.fromarray(q_arr, mode="RGB")
                ops.append("jpeg_block_quantization")
                meta["jpeg_quant_step"] = int(q_step)

    meta["ops"] = ops
    return (out, meta) if return_meta else out


def build_wild_camera_printed_split(
    base_printed_samples: Sequence[tuple[Any, str]],
    *,
    n: int = DEFAULT_WILD_SPLIT_N,
    seed: int = DEFAULT_WILD_SPLIT_SEED,
) -> list[tuple[Any, str]]:
    """Build deterministic `N=200` Wild Camera Printed stress split from clean/printed Bangla lines."""
    rng = random.Random(int(seed))
    chosen = list(base_printed_samples)[: max(0, int(n))]
    return [(apply_wild_document_aug(img, rng, severity="eval_stress"), txt) for img, txt in chosen]


# ---------------------------------------------------------------------------
# Handwriting Augmentation (Read v2.3: Elastic Slant/Wave, Stretch, Ink, Cutout)
# ---------------------------------------------------------------------------

def _apply_handwriting_aug_pure_grid(
    grid: list[list[tuple[int, int, int]]],
    rng: random.Random,
    *,
    severity: str = "train",
    right_pad_px: int | None = None,
) -> tuple[list[list[tuple[int, int, int]]], dict[str, Any]]:
    """Pure-Python reference implementation of `apply_handwriting_aug` on RGB pixel grids."""
    h = len(grid)
    w = len(grid[0]) if h else 0
    if h == 0 or w == 0:
        return grid, {"backend": "pure_python_grid", "ops": []}

    stress = severity == "eval_stress"
    bg = _grid_border_median_rgb(grid)
    cur = [[(int(c[0]), int(c[1]), int(c[2])) for c in row] for row in grid]
    ops: list[str] = []
    meta: dict[str, Any] = {"backend": "pure_python_grid", "severity": severity}

    eff_rpad = (
        DEFAULT_MIN_WILD_RIGHT_PAD_PX
        if right_pad_px is None
        else max(0, int(right_pad_px))
    )
    if eff_rpad > 0:
        cur = [row + [bg] * eff_rpad for row in cur]
        w = len(cur[0])
        ops.append("right_margin_pad")
        meta["right_margin_pad_px"] = eff_rpad

    # 1. Horizontal stretch 0.82-1.18x (bilinear)
    if stress or rng.random() < 0.70:
        scale_x = rng.uniform(0.82, 1.18)
        new_w = max(16, int(round(w * scale_x)))
        stretched: list[list[tuple[int, int, int]]] = []
        denom = max(new_w - 1, 1)
        for y in range(h):
            row_s: list[tuple[int, int, int]] = []
            for x in range(new_w):
                src_x = (x * (w - 1)) / denom
                ix = min(w - 2, max(0, int(math.floor(src_x)))) if w > 1 else 0
                fx = src_x - ix if w > 1 else 0.0
                p0, p1 = cur[y][ix], cur[y][min(w - 1, ix + 1)]
                row_s.append((
                    _clamp_u8((1.0 - fx) * p0[0] + fx * p1[0]),
                    _clamp_u8((1.0 - fx) * p0[1] + fx * p1[1]),
                    _clamp_u8((1.0 - fx) * p0[2] + fx * p1[2]),
                ))
            stretched.append(row_s)
        cur = stretched
        w = new_w
        ops.append("horizontal_stretch")
        meta["horiz_stretch"] = round(scale_x, 4)

    # 2. Smooth elastic pen-slant & baseline wave
    if stress or rng.random() < 0.80:
        slant = rng.uniform(0.08, 0.20) * rng.choice((-1.0, 1.0)) if stress else rng.uniform(-0.22, 0.22)
        amp_y = rng.uniform(0.035, 0.075) * h
        freq_x = rng.uniform(0.8, 2.0)
        phase_y = rng.uniform(0.0, 2.0 * math.pi)
        amp_x = rng.uniform(0.5, 1.8)
        phase_x = rng.uniform(0.0, 2.0 * math.pi)
        cy = (h - 1) * 0.5
        warped: list[list[tuple[int, int, int]]] = []
        for y in range(h):
            dy_c = y - cy
            dx_row = slant * dy_c + amp_x * math.sin(2.0 * math.pi * y / max(h, 1) + phase_x)
            row_w: list[tuple[int, int, int]] = []
            for x in range(w):
                src_x = x + dx_row
                src_y = y + amp_y * math.sin(2.0 * math.pi * freq_x * x / max(w, 1) + phase_y)
                ix, iy = int(math.floor(src_x)), int(math.floor(src_y))
                if 0 <= ix < w - 1 and 0 <= iy < h - 1:
                    fx, fy = src_x - ix, src_y - iy
                    p00, p10 = cur[iy][ix], cur[iy][ix + 1]
                    p01, p11 = cur[iy + 1][ix], cur[iy + 1][ix + 1]
                    row_w.append((
                        _clamp_u8((1 - fx) * (1 - fy) * p00[0] + fx * (1 - fy) * p10[0] + (1 - fx) * fy * p01[0] + fx * fy * p11[0]),
                        _clamp_u8((1 - fx) * (1 - fy) * p00[1] + fx * (1 - fy) * p10[1] + (1 - fx) * fy * p01[1] + fx * fy * p11[1]),
                        _clamp_u8((1 - fx) * (1 - fy) * p00[2] + fx * (1 - fy) * p10[2] + (1 - fx) * fy * p01[2] + fx * fy * p11[2]),
                    ))
                else:
                    row_w.append(bg)
            warped.append(row_w)
        cur = warped
        ops.append("elastic_pen_slant_wave")
        meta["pen_slant"] = round(slant, 4)
        meta["baseline_wave_amp_px"] = round(amp_y, 3)

    # 3. Faint notebook ruled lines (soft light-blue rule blended primarily over paper pixels)
    if stress or rng.random() < 0.55:
        n_lines = rng.choice((1, 2))
        line_ys = sorted({max(1, min(h - 2, int(round(h * rng.uniform(0.18, 0.86))))) for _ in range(n_lines)})
        rule_rgb = (180, 198, 226)
        rule_alpha = rng.uniform(0.16, 0.28)
        bg_luma = max(80.0, 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2])
        for ly in line_ys:
            for x in range(w):
                p = cur[ly][x]
                pluma = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
                paper_w = max(0.0, min(1.0, (pluma - 60.0) / max(bg_luma - 60.0, 40.0)))
                a = rule_alpha * paper_w
                cur[ly][x] = (
                    _clamp_u8((1.0 - a) * p[0] + a * rule_rgb[0]),
                    _clamp_u8((1.0 - a) * p[1] + a * rule_rgb[1]),
                    _clamp_u8((1.0 - a) * p[2] + a * rule_rgb[2]),
                )
        ops.append("faint_notebook_lines")
        meta["notebook_line_ys"] = line_ys

    # 4. Blue-black / ballpoint ink tint on dark stroke pixels
    if stress or rng.random() < 0.65:
        ink_rgb = (rng.randint(14, 46), rng.randint(24, 66), rng.randint(82, 152))
        tint_alpha = rng.uniform(0.30, 0.58)
        bg_luma = max(90.0, 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2])
        for y in range(h):
            for x in range(w):
                p = cur[y][x]
                pluma = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
                ink_w = max(0.0, min(1.0, (bg_luma - pluma) / max(bg_luma - 35.0, 40.0)))
                if ink_w > 0.12:
                    a = tint_alpha * ink_w
                    cur[y][x] = (
                        _clamp_u8((1.0 - a) * p[0] + a * ink_rgb[0]),
                        _clamp_u8((1.0 - a) * p[1] + a * ink_rgb[1]),
                        _clamp_u8((1.0 - a) * p[2] + a * ink_rgb[2]),
                    )
        ops.append("blue_black_ink_tint")
        meta["ink_tint_rgb"] = list(ink_rgb)

    # 5. Thin 2-6px vertical stroke cutout (mimics ballpoint pen skips; preserves right margin)
    if (stress or rng.random() < 0.50) and w >= 28:
        n_cuts = rng.choice((1, 2))
        cut_widths: list[int] = []
        safe_x_hi = max(8, w - max(10, eff_rpad + 4))
        safe_x_lo = min(safe_x_hi - 6, max(4, int(w * 0.08)))
        if safe_x_hi > safe_x_lo + 4:
            for _ in range(n_cuts):
                cw = rng.randint(2, 6)
                cx0 = rng.randint(safe_x_lo, max(safe_x_lo, safe_x_hi - cw))
                for y in range(h):
                    for x in range(cx0, min(w, cx0 + cw)):
                        p = cur[y][x]
                        cur[y][x] = (
                            _clamp_u8(0.10 * p[0] + 0.90 * bg[0]),
                            _clamp_u8(0.10 * p[1] + 0.90 * bg[1]),
                            _clamp_u8(0.10 * p[2] + 0.90 * bg[2]),
                        )
                cut_widths.append(cw)
            ops.append("vertical_stroke_cutout")
            meta["cutout_widths"] = cut_widths

    meta["ops"] = ops
    return cur, meta


def apply_handwriting_aug(
    img: Any,
    rng: random.Random,
    *,
    severity: str = "train",
    return_meta: bool = False,
    right_pad_px: int | None = None,
) -> Any:
    """Handwriting-specific augmentation for BN-HTRd: elastic pen-slant/baseline-wave,
    horizontal stretch (0.82-1.18x), faint notebook lines, blue-black ink tint, and thin 2-6px vertical stroke cutout.

    Supports both PIL `Image.Image` (vectorized NumPy fast path) and pure-Python RGB grids.
    """
    if isinstance(img, list):
        out_grid, meta = _apply_handwriting_aug_pure_grid(
            img, rng, severity=severity, right_pad_px=right_pad_px
        )
        return (out_grid, meta) if return_meta else out_grid

    import numpy as np
    from PIL import Image, ImageEnhance

    stress = severity == "eval_stress"
    out = img.convert("RGB")
    bg = _border_median_rgb(out)
    ops: list[str] = []
    meta: dict[str, Any] = {"backend": "pil_numpy", "severity": severity}

    eff_rpad = (
        (DEFAULT_MIN_WILD_RIGHT_PAD_PX if stress else rng.randint(DEFAULT_MIN_WILD_RIGHT_PAD_PX, 14))
        if right_pad_px is None
        else max(0, int(right_pad_px))
    )
    if eff_rpad > 0:
        w0, h0 = out.size
        padded = Image.new("RGB", (w0 + eff_rpad, h0), bg)
        padded.paste(out, (0, 0))
        out = padded
        ops.append("right_margin_pad")
        meta["right_margin_pad_px"] = eff_rpad

    # 1. Horizontal stretch 0.82-1.18x
    if stress or rng.random() < 0.70:
        scale_x = rng.uniform(0.82, 1.18)
        w0, h0 = out.size
        new_w = max(16, int(round(w0 * scale_x)))
        out = out.resize((new_w, h0), Image.Resampling.BILINEAR)
        ops.append("horizontal_stretch")
        meta["horiz_stretch"] = round(scale_x, 4)

    arr = np.asarray(out, dtype=np.float32)
    h, w = arr.shape[:2]
    bg_vec = np.array(bg, dtype=np.float32)

    # 2. Smooth elastic pen-slant & baseline wave (vectorized bilinear remap)
    if (stress or rng.random() < 0.80) and h >= 4 and w >= 8:
        slant = rng.uniform(0.08, 0.20) * rng.choice((-1.0, 1.0)) if stress else rng.uniform(-0.22, 0.22)
        amp_y = rng.uniform(0.035, 0.075) * h
        freq_x = rng.uniform(0.8, 2.0)
        phase_y = rng.uniform(0.0, 2.0 * math.pi)
        amp_x = rng.uniform(0.5, 1.8)
        phase_x = rng.uniform(0.0, 2.0 * math.pi)
        yy = np.arange(h, dtype=np.float32)[:, None]
        xx = np.arange(w, dtype=np.float32)[None, :]
        cy = (h - 1) * 0.5
        dx_row = slant * (yy - cy) + amp_x * np.sin((2.0 * math.pi / max(h, 1)) * yy + phase_x)
        dy_col = amp_y * np.sin((2.0 * math.pi * freq_x / max(w, 1)) * xx + phase_y)
        src_x = xx + dx_row
        src_y = yy + dy_col
        valid = (src_x >= 0.0) & (src_x < w - 1) & (src_y >= 0.0) & (src_y < h - 1)
        x0 = np.clip(np.floor(src_x).astype(np.int32), 0, max(w - 2, 0))
        y0 = np.clip(np.floor(src_y).astype(np.int32), 0, max(h - 2, 0))
        fx = (src_x - x0)[:, :, None]
        fy = (src_y - y0)[:, :, None]
        p00 = arr[y0, x0]
        p10 = arr[y0, x0 + 1]
        p01 = arr[y0 + 1, x0]
        p11 = arr[y0 + 1, x0 + 1]
        interp = (
            (1.0 - fx) * (1.0 - fy) * p00
            + fx * (1.0 - fy) * p10
            + (1.0 - fx) * fy * p01
            + fx * fy * p11
        )
        arr = np.where(valid[:, :, None], interp, bg_vec[None, None, :])
        ops.append("elastic_pen_slant_wave")
        meta["pen_slant"] = round(slant, 4)
        meta["baseline_wave_amp_px"] = round(amp_y, 3)

    bg_luma = max(90.0, float(0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]))
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # 3. Faint notebook ruled lines
    if (stress or rng.random() < 0.55) and h >= 10:
        n_lines = rng.choice((1, 2))
        line_ys = sorted({max(1, min(h - 2, int(round(h * rng.uniform(0.18, 0.86))))) for _ in range(n_lines)})
        rule_rgb = np.array([180.0, 198.0, 226.0], dtype=np.float32)
        rule_alpha = rng.uniform(0.16, 0.28)
        for ly in line_ys:
            paper_w = np.clip((luma[ly] - 60.0) / max(bg_luma - 60.0, 40.0), 0.0, 1.0)[:, None]
            a = rule_alpha * paper_w
            arr[ly] = (1.0 - a) * arr[ly] + a * rule_rgb[None, :]
        ops.append("faint_notebook_lines")
        meta["notebook_line_ys"] = line_ys

    # 4. Blue-black / ballpoint ink tint
    if stress or rng.random() < 0.65:
        ink_rgb = np.array([rng.randint(14, 46), rng.randint(24, 66), rng.randint(82, 152)], dtype=np.float32)
        tint_alpha = rng.uniform(0.30, 0.58)
        ink_w = np.clip((bg_luma - luma) / max(bg_luma - 35.0, 40.0), 0.0, 1.0)
        ink_w = np.where(ink_w > 0.12, ink_w, 0.0)[:, :, None]
        a = tint_alpha * ink_w
        arr = (1.0 - a) * arr + a * ink_rgb[None, None, :]
        ops.append("blue_black_ink_tint")
        meta["ink_tint_rgb"] = [int(x) for x in ink_rgb.tolist()]

    # 5. Thin 2-6px vertical stroke cutout (preserves right margin)
    if (stress or rng.random() < 0.50) and w >= 28:
        n_cuts = rng.choice((1, 2))
        cut_widths: list[int] = []
        safe_x_hi = max(8, w - max(10, eff_rpad + 4))
        safe_x_lo = min(safe_x_hi - 6, max(4, int(w * 0.08)))
        if safe_x_hi > safe_x_lo + 4:
            for _ in range(n_cuts):
                cw = rng.randint(2, 6)
                cx0 = rng.randint(safe_x_lo, max(safe_x_lo, safe_x_hi - cw))
                arr[:, cx0 : min(w, cx0 + cw), :] = (
                    0.10 * arr[:, cx0 : min(w, cx0 + cw), :] + 0.90 * bg_vec[None, None, :]
                )
                cut_widths.append(cw)
            ops.append("vertical_stroke_cutout")
            meta["cutout_widths"] = cut_widths

    out = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
    if not stress and rng.random() < 0.45:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.82, 1.24))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.86, 1.15))

    meta["ops"] = ops
    return (out, meta) if return_meta else out


# ---------------------------------------------------------------------------
# View-Consistency CTC KL Loss & Parallel PIL Batch Prefetcher (Read v2.3)
# ---------------------------------------------------------------------------

def compute_view_consistency_kl_loss(logp_clean: Any, logp_wild: Any) -> Any:
    """Frame-mean stop-gradient CTC KL consistency loss: KL(stopgrad(p_clean) || p_wild).

    Protects clean printed accuracy by detaching the clean teacher distribution while pulling
    the wild-camera view distribution toward clean alignment frames.
    """
    lc = logp_clean.detach().float()
    lw = logp_wild.float()
    t = min(int(lc.shape[1]), int(lw.shape[1]))
    if t <= 0 or int(lc.shape[0]) == 0:
        return lw.sum() * 0.0
    lc_t = lc[:, :t, :]
    lw_t = lw[:, :t, :]
    p_clean = lc_t.exp()
    kl = (p_clean * (lc_t - lw_t)).sum(dim=-1).mean()
    return kl.clamp_min(0.0)


class ParallelReadBatchPrefetcher:
    """ThreadPoolExecutor + bounded Queue batch prefetcher so H100/A100 is never CPU-starved on PIL rendering."""

    def __init__(
        self,
        *,
        total_steps: int,
        batch_size: int,
        draw_sample_fn: Callable[[int, int, random.Random], Any],
        collate_batch_fn: Callable[[int, list[Any]], Any],
        seed: int = 20261208,
        num_workers: int = DEFAULT_READ_WORKERS,
        prefetch_batches: int = 4,
    ) -> None:
        self.total_steps = max(0, int(total_steps))
        self.batch_size = max(1, int(batch_size))
        self.draw_sample_fn = draw_sample_fn
        self.collate_batch_fn = collate_batch_fn
        self.seed = int(seed)
        self.num_workers = max(1, int(num_workers))
        self.prefetch_batches = max(1, int(prefetch_batches))
        self._stop = threading.Event()
        self._q: queue.Queue[tuple[int, Any] | Exception | None] = queue.Queue(maxsize=self.prefetch_batches)
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="read-pil")
            if self.num_workers > 1
            else None
        )
        self._thread = threading.Thread(target=self._produce, name="read-prefetch", daemon=True)
        self._thread.start()

    def _sample_rng(self, step_idx: int, sample_idx: int) -> random.Random:
        mixed = (self.seed ^ ((step_idx + 1) * 1315423911 + (sample_idx + 1) * 2654435761)) & 0xFFFFFFFFFFFFFFFF
        return random.Random(mixed)

    def _render_one_batch(self, step_idx: int) -> Any:
        if self._pool is not None:
            futs = [
                self._pool.submit(self.draw_sample_fn, step_idx, idx, self._sample_rng(step_idx, idx))
                for idx in range(self.batch_size)
            ]
            samples = [f.result() for f in futs]
        else:
            samples = [
                self.draw_sample_fn(step_idx, idx, self._sample_rng(step_idx, idx))
                for idx in range(self.batch_size)
            ]
        return self.collate_batch_fn(step_idx, samples)

    def _put_item(self, item: tuple[int, Any] | Exception | None) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _produce(self) -> None:
        try:
            for step_idx in range(self.total_steps):
                if self._stop.is_set():
                    break
                batch = self._render_one_batch(step_idx)
                if not self._put_item((step_idx, batch)):
                    break
        except Exception as exc:
            self._put_item(exc)
        finally:
            try:
                self._q.put_nowait(None)
            except queue.Full:
                pass

    def next_batch(self) -> tuple[int, Any] | None:
        item = self._q.get()
        if item is None:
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
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None


# ---------------------------------------------------------------------------
# Pure-Python 3-Stage Cosine Warm-Restart Curriculum, Tail SWA (k=5) & Gates
# ---------------------------------------------------------------------------

def get_curriculum_v21_step_config(
    step: int,
    *,
    stage1_steps: int = DEFAULT_STAGE1_STEPS,
    stage2_steps: int = DEFAULT_STAGE2_STEPS,
    stage3_steps: int = DEFAULT_STAGE3_STEPS,
    stage1_lr: float = DEFAULT_STAGE1_LR,
    stage1_min_lr: float = DEFAULT_STAGE1_MIN_LR,
    stage1_warmup: int = DEFAULT_STAGE1_WARMUP,
    stage2_lr: float = DEFAULT_STAGE2_LR,
    stage2_min_lr: float = DEFAULT_STAGE2_MIN_LR,
    stage2_warmup: int = DEFAULT_STAGE2_WARMUP,
    stage2_htrd_prob: float = DEFAULT_STAGE2_HTRD_PROB,
    stage2_wild_prob: float = DEFAULT_STAGE2_WILD_PROB,
    stage3_lr: float = DEFAULT_STAGE3_LR,
    stage3_min_lr: float = DEFAULT_STAGE3_MIN_LR,
    stage3_warmup: int = DEFAULT_STAGE3_WARMUP,
    stage3_htrd_prob: float = DEFAULT_STAGE3_HTRD_PROB,
    stage3_wild_prob: float = DEFAULT_STAGE3_WILD_PROB,
    has_bongabdo: bool = True,
    has_htrd: bool = True,
    swa_stage3_start_frac: float = DEFAULT_SWA_STAGE3_START_FRAC,
) -> dict[str, Any]:
    """Deterministic 3-stage cosine warm-restart curriculum schedule for Shobdo Read v2.1.

    Stage 1 (`0 .. stage1_steps - 1`):
      - 100% clean printed/UI/syn (+ Bongabdo if present), 0% wild-camera, 0% handwritten.
    Stage 2 (`stage1_steps .. stage1_steps + stage2_steps - 1`):
      - Cosine warm restart (`stage2_lr -> stage2_min_lr`), 70% printed+UI+syn+wild / 30% exact-aligned BN-HTRd + EMA.
    Stage 3 (`stage1_steps + stage2_steps .. total_steps - 1`):
      - Low-LR cosine warm restart (`stage3_lr -> stage3_min_lr`), balanced printed+wild+htrd joint polish + EMA + Tail SWA (`k=5`).
    """
    st = max(0, int(step))
    s1 = max(1, int(stage1_steps))
    s2 = max(1, int(stage2_steps))
    s3 = max(1, int(stage3_steps))
    s12 = s1 + s2

    if st < s1:
        lr = cosine_lr_with_warmup(st, s1, stage1_lr, stage1_min_lr, stage1_warmup)
        weights = (
            {"ui_clean": 0.18, "printed_aug": 0.42, "printed_wild": 0.0, "syn_real": 0.32, "bongabdo": 0.08, "bn_htrd": 0.0}
            if has_bongabdo
            else {"ui_clean": 0.18, "printed_aug": 0.47, "printed_wild": 0.0, "syn_real": 0.35, "bongabdo": 0.0, "bn_htrd": 0.0}
        )
        return {
            "step": st,
            "stage": 1,
            "local_step": st,
            "stage_total_steps": s1,
            "lr": lr,
            "handwritten_prob": 0.0,
            "wild_camera_prob": 0.0,
            "printed_clean_prob": 1.0,
            "domain_weights": weights,
            "use_ema": False,
            "collect_swa": False,
        }

    def _build_replay_weights(htrd_target: float, wild_target: float) -> dict[str, float]:
        htrd_p = float(htrd_target) if has_htrd else 0.0
        wild_p = min(float(wild_target), max(0.0, 1.0 - htrd_p - 0.25))
        clean_p = max(0.0, 1.0 - htrd_p - wild_p)
        base = (
            {"ui_clean": 0.22, "printed_aug": 0.38, "syn_real": 0.32, "bongabdo": 0.08}
            if has_bongabdo
            else {"ui_clean": 0.22, "printed_aug": 0.43, "syn_real": 0.35, "bongabdo": 0.0}
        )
        w = {k: round(clean_p * frac, 6) for k, frac in base.items()}
        w["printed_wild"] = round(wild_p, 6)
        w["bn_htrd"] = round(htrd_p, 6)
        residue = round(1.0 - sum(w.values()), 6)
        w["printed_aug"] = round(w["printed_aug"] + residue, 6)
        return w

    if st < s12:
        loc = st - s1
        lr = cosine_lr_with_warmup(loc, s2, stage2_lr, stage2_min_lr, stage2_warmup)
        w = _build_replay_weights(stage2_htrd_prob, stage2_wild_prob)
        return {
            "step": st,
            "stage": 2,
            "local_step": loc,
            "stage_total_steps": s2,
            "lr": lr,
            "handwritten_prob": w["bn_htrd"],
            "wild_camera_prob": w["printed_wild"],
            "printed_clean_prob": round(1.0 - w["bn_htrd"], 6),
            "domain_weights": w,
            "use_ema": True,
            "collect_swa": False,
        }

    loc = min(s3, st - s12)
    lr = cosine_lr_with_warmup(loc, s3, stage3_lr, stage3_min_lr, stage3_warmup)
    w = _build_replay_weights(stage3_htrd_prob, stage3_wild_prob)
    swa_start = int(s3 * float(swa_stage3_start_frac))
    return {
        "step": st,
        "stage": 3,
        "local_step": loc,
        "stage_total_steps": s3,
        "lr": lr,
        "handwritten_prob": w["bn_htrd"],
        "wild_camera_prob": w["printed_wild"],
        "printed_clean_prob": round(1.0 - w["bn_htrd"], 6),
        "domain_weights": w,
        "use_ema": True,
        "collect_swa": loc >= swa_start,
    }


def sample_curriculum_v21_domain(step: int, rng: random.Random, **kwargs: Any) -> str:
    """Sample a training domain key from the 3-stage Read v2.1 curriculum."""
    weights = get_curriculum_v21_step_config(step, **kwargs)["domain_weights"]
    r = rng.random()
    acc = 0.0
    last_nz = "printed_aug"
    for dom in ("ui_clean", "printed_aug", "printed_wild", "syn_real", "bongabdo", "bn_htrd"):
        w = float(weights.get(dom, 0.0))
        if w > 0.0:
            last_nz = dom
            acc += w
            if r < acc:
                return dom
    return last_nz


def select_read_v21_swa_candidates(
    val_history: Sequence[Mapping[str, Any]],
    *,
    stage1_steps: int = DEFAULT_STAGE1_STEPS,
    stage2_steps: int = DEFAULT_STAGE2_STEPS,
    stage3_steps: int = DEFAULT_STAGE3_STEPS,
    swa_stage3_start_frac: float = DEFAULT_SWA_STAGE3_START_FRAC,
    top_k: int = DEFAULT_SWA_TOP_K,
    best_stage1_printed_cer: float | None = None,
    max_printed_regression_pp: float = DEFAULT_MAX_PRINTED_REGRESSION_PP,
) -> list[dict[str, Any]]:
    """Select top-K (default k=5) Stage 3 tail checkpoints with strict printed-regression guard."""
    s3_start = int(stage1_steps) + int(stage2_steps)
    tail_cutoff = s3_start + int(int(stage3_steps) * float(swa_stage3_start_frac))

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
            if int(rec.get("step", -1)) >= s3_start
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
            and math.isfinite(float(r["val_printed_cer"]))
            and float(r["val_printed_cer"]) <= cap
        ]
        if safe:
            valid = safe

    valid.sort(
        key=lambda r: (
            float(r["composite_cer"]),
            float(r.get("val_printed_cer", 999.0)),
            float(r.get("val_htrd_cer", 999.0)),
            -int(r.get("step", 0)),
        )
    )
    return valid[: max(1, int(top_k))]


def build_read_v21_plan(
    *,
    gpu_name: str = "Tesla T4",
    preset: str | None = None,
    exp_id: str | None = None,
    revision: str | None = None,
    num_global_blocks: int | None = None,
    max_total_mb: float | None = None,
    dropout: float | None = None,
    sgm_label_smoothing: float | None = None,
    stage1_steps: int | None = None,
    stage2_steps: int | None = None,
    stage3_steps: int | None = None,
    stage1_warmup: int | None = None,
    stage2_warmup: int | None = None,
    stage3_warmup: int | None = None,
    stage2_htrd_prob: float | None = None,
    stage2_wild_prob: float | None = None,
    stage3_htrd_prob: float | None = None,
    stage3_wild_prob: float | None = None,
    ema_decay: float | None = None,
    swa_top_k: int | None = None,
    conjunct_boost: int | None = None,
    wild_enhanced: bool | None = None,
    handwriting_aug: bool | None = None,
    view_consistency_weight: float | None = None,
    use_full_bn_htrd: bool | None = None,
    syn_train_cap: int | None = None,
    htrd_line_cap: int | None = None,
    extra_prose_cap: int | None = None,
    num_workers: int | None = None,
    max_minutes: float | None = None,
    batch_size: int | None = None,
    max_w: int | None = None,
    train_det: bool = False,
) -> dict[str, Any]:
    """Build deterministic Read v2.1/v2.2/v2.3 architecture, wild+handwriting aug, 3-stage curriculum, and gate plan."""
    preset_cfg: dict[str, Any] = {}
    if preset is not None:
        pkey = str(preset).strip()
        if pkey not in READ_PRESETS:
            raise ValueError(f"Unknown Read preset {pkey!r}; expected one of {sorted(READ_PRESETS)}")
        preset_cfg = READ_PRESETS[pkey]

    eff_exp_id = str(exp_id if exp_id is not None else preset_cfg.get("exp_id", EXPERIMENT_ID))
    eff_rev = str(revision if revision is not None else preset_cfg.get("revision", READ_REVISION))
    eff_ngb = int(num_global_blocks if num_global_blocks is not None else preset_cfg.get("num_global_blocks", DEFAULT_NUM_GLOBAL_BLOCKS))
    eff_max_total_mb = float(max_total_mb if max_total_mb is not None else preset_cfg.get("max_total_mb", DEFAULT_MAX_TOTAL_MB))
    eff_dropout = float(dropout if dropout is not None else preset_cfg.get("dropout", 0.0))
    eff_sgm_ls = float(sgm_label_smoothing if sgm_label_smoothing is not None else preset_cfg.get("sgm_label_smoothing", 0.0))
    s1 = int(stage1_steps if stage1_steps is not None else preset_cfg.get("stage1_steps", DEFAULT_STAGE1_STEPS))
    s2 = int(stage2_steps if stage2_steps is not None else preset_cfg.get("stage2_steps", DEFAULT_STAGE2_STEPS))
    s3 = int(stage3_steps if stage3_steps is not None else preset_cfg.get("stage3_steps", DEFAULT_STAGE3_STEPS))
    w1 = int(stage1_warmup if stage1_warmup is not None else preset_cfg.get("stage1_warmup", DEFAULT_STAGE1_WARMUP))
    w2 = int(stage2_warmup if stage2_warmup is not None else preset_cfg.get("stage2_warmup", DEFAULT_STAGE2_WARMUP))
    w3 = int(stage3_warmup if stage3_warmup is not None else preset_cfg.get("stage3_warmup", DEFAULT_STAGE3_WARMUP))
    s2_htrd = float(stage2_htrd_prob if stage2_htrd_prob is not None else preset_cfg.get("stage2_htrd_prob", DEFAULT_STAGE2_HTRD_PROB))
    s2_wild = float(stage2_wild_prob if stage2_wild_prob is not None else preset_cfg.get("stage2_wild_prob", DEFAULT_STAGE2_WILD_PROB))
    s3_htrd = float(stage3_htrd_prob if stage3_htrd_prob is not None else preset_cfg.get("stage3_htrd_prob", DEFAULT_STAGE3_HTRD_PROB))
    s3_wild = float(stage3_wild_prob if stage3_wild_prob is not None else preset_cfg.get("stage3_wild_prob", DEFAULT_STAGE3_WILD_PROB))
    eff_ema = float(ema_decay if ema_decay is not None else preset_cfg.get("ema_decay", DEFAULT_EMA_DECAY))
    eff_swa = int(swa_top_k if swa_top_k is not None else preset_cfg.get("swa_top_k", DEFAULT_SWA_TOP_K))
    eff_conj = int(conjunct_boost if conjunct_boost is not None else preset_cfg.get("conjunct_boost", 1))
    eff_wild_enh = bool(wild_enhanced if wild_enhanced is not None else preset_cfg.get("wild_enhanced", False))
    eff_hw_aug = bool(handwriting_aug if handwriting_aug is not None else preset_cfg.get("handwriting_aug", False))
    eff_vc_w = float(view_consistency_weight if view_consistency_weight is not None else preset_cfg.get("view_consistency_weight", 0.0))
    eff_full_htrd = bool(use_full_bn_htrd if use_full_bn_htrd is not None else preset_cfg.get("use_full_bn_htrd", False))
    eff_syn_cap = int(syn_train_cap if syn_train_cap is not None else preset_cfg.get("syn_train_cap", DEFAULT_SYN_TRAIN_CAP))
    eff_htrd_cap = int(htrd_line_cap if htrd_line_cap is not None else preset_cfg.get("htrd_line_cap", DEFAULT_HTRD_LINE_CAP))
    eff_prose_cap = int(extra_prose_cap if extra_prose_cap is not None else preset_cfg.get("extra_prose_cap", 0))
    eff_workers = int(num_workers if num_workers is not None else preset_cfg.get("num_workers", 1))
    eff_max_min = float(max_minutes if max_minutes is not None else preset_cfg.get("max_minutes", 45.0))
    eff_bsz = int(batch_size if batch_size is not None else preset_cfg.get("batch_size", 32))
    eff_max_w = int(max_w if max_w is not None else preset_cfg.get("max_w", 480))
    eff_frontier_printed = float(preset_cfg.get("frontier_printed_cer_pct", DEFAULT_FRONTIER_PRINTED_CER_PCT))
    eff_target_htrd = float(preset_cfg.get("target_htrd_cer_pct", DEFAULT_TARGET_HTRD_CER_PCT))
    eff_target_wild = float(preset_cfg.get("target_wild_cer_pct", DEFAULT_TARGET_WILD_CER_PCT))

    total_steps = s1 + s2 + s3
    cfg = ReadConfig()
    corpora = list(VERIFIED_READ_CORPORA)
    if eff_prose_cap > 0:
        corpora.extend(VERIFIED_READ_V23_EXTRA_CORPORA)
    wild_ops = [
        "right_margin_pad",
        "affine_skew_shear",
        "uneven_illumination_shadow",
        "gaussian_defocus",
        "paper_grain",
        "stroke_width_jitter",
    ]
    if eff_wild_enh:
        wild_ops = wild_ops + ["perspective_trapezoid_jitter", "jpeg_block_quantization"]
    hw_ops = [
        "right_margin_pad",
        "horizontal_stretch",
        "elastic_pen_slant_wave",
        "faint_notebook_lines",
        "blue_black_ink_tint",
        "vertical_stroke_cutout",
    ]

    return {
        "experiment_id": eff_exp_id,
        "preset": preset,
        "family": "read_v1",
        "revision": eff_rev,
        "track": TRACK,
        "gpu": gpu_name,
        "max_minutes": eff_max_min,
        "corpora": corpora,
        "architecture": {
            "detector": "DBNetLite",
            "detector_mode": "train_fresh" if train_det else "reuse_verified_exp_read_001_or_train",
            "recognizer": "SVTRLCNetRec",
            "num_global_blocks": eff_ngb,
            "dropout": eff_dropout,
            "with_sgm": True,
            "sgm_label_smoothing": eff_sgm_ls,
            "sgm_stripped_at_export": True,
            "d_model": cfg.d_model,
            "num_heads": cfg.num_heads,
            "vocab_size": cfg.vocab_size,
            "rec_height": cfg.rec_height,
            "max_w": eff_max_w,
            "ctc_frames_max": eff_max_w // 4,
        },
        "data_scale": {
            "syn_train_cap": eff_syn_cap,
            "htrd_line_cap": eff_htrd_cap,
            "extra_prose_cap": eff_prose_cap,
            "use_full_bn_htrd": eff_full_htrd,
            "mendeley_bn_htrd_dataset_id": MENDELEY_BN_HTRD_DATASET_ID if eff_full_htrd else None,
            "mendeley_bn_htrd_doi": MENDELEY_BN_HTRD_DOI if eff_full_htrd else None,
            "mendeley_bn_htrd_license": MENDELEY_BN_HTRD_LICENSE if eff_full_htrd else None,
            "num_workers": eff_workers,
        },
        "wild_document_aug": {
            "function": "apply_wild_document_aug",
            "enhanced": eff_wild_enh,
            "min_right_margin_pad_px": DEFAULT_MIN_WILD_RIGHT_PAD_PX,
            "ops": wild_ops,
            "stress_split_name": "wild_camera_printed",
            "stress_split_n": DEFAULT_WILD_SPLIT_N,
            "stress_split_seed": DEFAULT_WILD_SPLIT_SEED,
        },
        "handwriting_aug": {
            "function": "apply_handwriting_aug",
            "enabled": eff_hw_aug,
            "ops": hw_ops if eff_hw_aug else [],
        },
        "conjunct_oversampling": {
            "helper": "oversample_conjunct_lines",
            "enabled": eff_conj > 1,
            "boost": eff_conj,
            "target_codepoint": "U+09CD",
        },
        "view_consistency_kl": {
            "enabled": eff_vc_w > 0.0,
            "weight": eff_vc_w,
            "active_stages": [2, 3] if eff_vc_w > 0.0 else [],
        },
        "curriculum": {
            "total_steps": total_steps,
            "batch_size": eff_bsz,
            "schedule_type": "3_stage_cosine_warm_restart",
            "stage1": {
                "steps": [0, s1],
                "num_steps": s1,
                "warmup_steps": w1,
                "peak_lr": DEFAULT_STAGE1_LR,
                "min_lr": DEFAULT_STAGE1_MIN_LR,
                "domain_weights": get_curriculum_v21_step_config(
                    0,
                    stage1_steps=s1,
                    stage2_steps=s2,
                    stage3_steps=s3,
                    stage1_warmup=w1,
                    stage2_warmup=w2,
                    stage3_warmup=w3,
                    stage2_htrd_prob=s2_htrd,
                    stage2_wild_prob=s2_wild,
                    stage3_htrd_prob=s3_htrd,
                    stage3_wild_prob=s3_wild,
                )["domain_weights"],
            },
            "stage2": {
                "steps": [s1, s1 + s2],
                "num_steps": s2,
                "warmup_steps": w2,
                "peak_lr": DEFAULT_STAGE2_LR,
                "min_lr": DEFAULT_STAGE2_MIN_LR,
                "htrd_prob": s2_htrd,
                "wild_prob": s2_wild,
                "domain_weights": get_curriculum_v21_step_config(
                    s1,
                    stage1_steps=s1,
                    stage2_steps=s2,
                    stage3_steps=s3,
                    stage1_warmup=w1,
                    stage2_warmup=w2,
                    stage3_warmup=w3,
                    stage2_htrd_prob=s2_htrd,
                    stage2_wild_prob=s2_wild,
                    stage3_htrd_prob=s3_htrd,
                    stage3_wild_prob=s3_wild,
                )["domain_weights"],
                "ema_decay": eff_ema,
            },
            "stage3": {
                "steps": [s1 + s2, total_steps],
                "num_steps": s3,
                "warmup_steps": w3,
                "peak_lr": DEFAULT_STAGE3_LR,
                "min_lr": DEFAULT_STAGE3_MIN_LR,
                "htrd_prob": s3_htrd,
                "wild_prob": s3_wild,
                "domain_weights": get_curriculum_v21_step_config(
                    s1 + s2,
                    stage1_steps=s1,
                    stage2_steps=s2,
                    stage3_steps=s3,
                    stage1_warmup=w1,
                    stage2_warmup=w2,
                    stage3_warmup=w3,
                    stage2_htrd_prob=s2_htrd,
                    stage2_wild_prob=s2_wild,
                    stage3_htrd_prob=s3_htrd,
                    stage3_wild_prob=s3_wild,
                )["domain_weights"],
                "ema_decay": eff_ema,
                "swa_top_k": eff_swa,
                "swa_printed_guard_pp": DEFAULT_MAX_PRINTED_REGRESSION_PP,
            },
        },
        "gates": {
            "max_total_mb": eff_max_total_mb,
            "target_total_mb": DEFAULT_TARGET_TOTAL_MB,
            "max_edge_bytes": DEFAULT_MAX_EDGE_BYTES,
            "zero_conv_integer": True,
            "zero_sgm_nodes": True,
            "frontier_printed_int8_cer_pct": eff_frontier_printed,
            "target_htrd_int8_cer_pct": eff_target_htrd,
            "target_wild_int8_cer_pct": eff_target_wild,
            "max_int8_fp32_delta_pct": DEFAULT_MAX_INT8_FP32_DELTA_PCT,
        },
    }


def evaluate_read_v21_gates(
    report: Mapping[str, Any],
    *,
    max_total_mb: float = DEFAULT_MAX_TOTAL_MB,
    max_edge_bytes: int = DEFAULT_MAX_EDGE_BYTES,
    frontier_printed_cer_pct: float = DEFAULT_FRONTIER_PRINTED_CER_PCT,
    target_htrd_cer_pct: float = DEFAULT_TARGET_HTRD_CER_PCT,
    target_wild_cer_pct: float = DEFAULT_TARGET_WILD_CER_PCT,
    max_int8_fp32_delta_pct: float = DEFAULT_MAX_INT8_FP32_DELTA_PCT,
    strict: bool = False,
) -> dict[str, Any]:
    """Fail-closed promotion gate evaluator for Shobdo Read v2.1 (`EXP-READ-004`)."""
    exp = report.get("onnx_export") or {}
    det_bytes, rec_bytes = exp.get("det_bytes"), exp.get("rec_bytes")
    total_mb = exp.get("total_mb")
    if total_mb is None and det_bytes is not None and rec_bytes is not None:
        total_mb = round((int(det_bytes) + int(rec_bytes)) / 1e6, 2)
    conv_int, sgm_nodes = exp.get("conv_integer_nodes"), exp.get("sgm_nodes")

    b_int8 = report.get("benchmarks_int8") or {}
    printed_cer = (b_int8.get("printed_multifont") or {}).get("cer_pct")
    ui_cer = (b_int8.get("ui_screenshots") or {}).get("cer_pct")
    syn_cer = (b_int8.get("bengali_ocr_synthetic_test") or {}).get("cer_pct")
    htrd_cer = (b_int8.get("bn_htrd_handwritten") or {}).get("cer_pct")
    wild_entry = b_int8.get("wild_camera_printed") or {}
    wild_cer = wild_entry.get("cer_pct")
    wild_n = wild_entry.get("n")

    tess = report.get("tesseract_ben_baseline") or {}
    tess_printed = (tess.get("printed_multifont") or {}).get("cer_pct")
    tess_htrd = (tess.get("bn_htrd_handwritten") or {}).get("cer_pct")
    tess_wild = (tess.get("wild_camera_printed") or {}).get("cer_pct")

    delta_printed = report.get("delta_cer_int8_vs_fp32_printed")
    page_ms = report.get("cpu_1t_page_10lines_total_ms")

    size_gate_key = (
        "total_mb_le_6_8"
        if float(max_total_mb) <= DEFAULT_MAX_TOTAL_MB + 1e-9
        else f"total_mb_le_{str(round(float(max_total_mb), 2)).replace('.', '_')}"
    )
    export_gates: dict[str, bool] = {
        size_gate_key: bool(total_mb is not None and float(total_mb) <= float(max_total_mb)),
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
    if wild_cer is not None and isinstance(tess_wild, (int, float)):
        export_gates["wild_camera_beats_tesseract"] = float(wild_cer) < float(tess_wild)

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
        "total_mb_under_7_0": bool(total_mb is not None and float(total_mb) < 7.0),
        "total_mb_le_max_budget": bool(total_mb is not None and float(total_mb) <= float(max_total_mb)),
        "page_10lines_le_150ms": bool(page_ms is not None and float(page_ms) <= DEFAULT_TARGET_PAGE_MS),
        "printed_cer_beats_2_14": bool(printed_cer is not None and float(printed_cer) < DEFAULT_FRONTIER_PRINTED_CER_PCT),
        "htrd_cer_under_19_27": bool(htrd_cer is not None and float(htrd_cer) < float(target_htrd_cer_pct)),
        "htrd_cer_meets_target": bool(htrd_cer is not None and float(htrd_cer) < float(target_htrd_cer_pct)),
        "wild_camera_meets_target": bool(wild_cer is not None and float(wild_cer) < float(target_wild_cer_pct)),
        "wild_camera_evaluated_n200": bool(wild_cer is not None and wild_n is not None and int(wild_n) >= DEFAULT_WILD_SPLIT_N),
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
            "max_total_mb": float(max_total_mb),
            "det_bytes": int(det_bytes) if det_bytes is not None else None,
            "rec_bytes": int(rec_bytes) if rec_bytes is not None else None,
            "conv_integer_nodes": int(conv_int) if conv_int is not None else None,
            "sgm_nodes": int(sgm_nodes) if sgm_nodes is not None else None,
            "printed_int8_cer_pct": float(printed_cer) if printed_cer is not None else None,
            "frontier_printed_cer_pct": float(frontier_printed_cer_pct),
            "ui_int8_cer_pct": float(ui_cer) if ui_cer is not None else None,
            "syn_int8_cer_pct": float(syn_cer) if syn_cer is not None else None,
            "htrd_int8_cer_pct": float(htrd_cer) if htrd_cer is not None else None,
            "target_htrd_cer_pct": float(target_htrd_cer_pct),
            "wild_camera_int8_cer_pct": float(wild_cer) if wild_cer is not None else None,
            "target_wild_cer_pct": float(target_wild_cer_pct),
            "tess_wild_camera_cer_pct": float(tess_wild) if isinstance(tess_wild, (int, float)) else None,
            "delta_cer_int8_vs_fp32_printed": float(delta_printed) if delta_printed is not None else None,
            "cpu_1t_page_10lines_total_ms": float(page_ms) if page_ms is not None else None,
        },
    }
    if strict and not result["passed"]:
        raise ValueError(f"Read v2.1 promotion gates failed: {failures}")
    return result


def decide_read_v21_experiment(
    report: Mapping[str, Any],
    *,
    tsv_path: Path = DEFAULT_TSV,
    exp_id: str = EXPERIMENT_ID,
    commit: str = "HEAD",
    max_total_mb: float = DEFAULT_MAX_TOTAL_MB,
    target_htrd_cer_pct: float = DEFAULT_TARGET_HTRD_CER_PCT,
    target_wild_cer_pct: float = DEFAULT_TARGET_WILD_CER_PCT,
    description: str | None = None,
) -> dict[str, Any]:
    """Compute Karpathy KEEP/DISCARD decision for `EXP-READ-004` / `EXP-READ-005` / `EXP-READ-006`."""
    rows = load_results(tsv_path) if tsv_path.is_file() else []
    frontier = best_by_track(rows).get(TRACK)
    frontier_val = float(frontier.primary_val) if frontier is not None else DEFAULT_FRONTIER_PRINTED_CER_PCT
    frontier_exp = frontier.exp_id if frontier is not None else "EXP-READ-003"

    gate_res = evaluate_read_v21_gates(
        report,
        max_total_mb=max_total_mb,
        frontier_printed_cer_pct=frontier_val,
        target_htrd_cer_pct=target_htrd_cer_pct,
        target_wild_cer_pct=target_wild_cer_pct,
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
        sec_parts.append(f"bn_htrd_int8={m['htrd_int8_cer_pct']:.2f}%")
    if m["wild_camera_int8_cer_pct"] is not None:
        sec_parts.append(f"wild_cam={m['wild_camera_int8_cer_pct']:.2f}%")
    if m["cpu_1t_page_10lines_total_ms"] is not None:
        sec_parts.append(f"page_ms={m['cpu_1t_page_10lines_total_ms']:.2f}")

    delta_pp = round(float(cand_cer) - frontier_val, 2) if cand_cer is not None else None
    tsv_row = {
        "exp_id": exp_id,
        "track": TRACK,
        "commit": commit,
        "gpu": str(report.get("gpu") or "Tesla T4"),
        "budget_s": round(float(report.get("elapsed_s") or 0.0), 1),
        "primary_metric": "printed_int8_cer_pct",
        "primary_val": round(float(cand_cer), 2) if cand_cer is not None else 100.0,
        "secondary_summary": ";".join(sec_parts) or "read_v21_wild_3stage",
        "onnx_mb": round(float(m["total_mb"] or 0.0), 2),
        "status": status,
        "description": description or READ_PRESETS["exp_read_004"]["description"],
    }
    return {
        "status": status,
        "frontier_exp_id": frontier_exp,
        "frontier_printed_cer_pct": frontier_val,
        "candidate_printed_cer_pct": cand_cer,
        "delta_vs_frontier_pp": delta_pp,
        "gates": gate_res,
        "tsv_row": tsv_row,
    }


def _check_tesseract_ben() -> bool:
    """Return True iff `tesseract` binary is installed AND `ben` traineddata is listed."""
    try:
        res = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, check=False, timeout=10)
        if res.returncode != 0:
            return False
        langs = {ln.strip() for ln in (res.stdout + "\n" + res.stderr).splitlines()}
        return "ben" in langs
    except Exception:
        return False


def ensure_tesseract_ben() -> bool:
    """Gracefully install `tesseract-ocr` + `tesseract-ocr-ben` when apt is available; return True iff ready."""
    if _check_tesseract_ben():
        return True
    if shutil.which("apt-get") is not None:
        subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            ["apt-get", "install", "-y", "-qq", "tesseract-ocr", "tesseract-ocr-ben"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return _check_tesseract_ben()


def load_verified_tesseract_fallback(prior_telemetry_path: Path | None = None) -> tuple[dict[str, Any], str]:
    """Load verified Tesseract 5 `ben` baseline measurements from committed `read_v1.json` with provenance."""
    p = prior_telemetry_path or (REPO_ROOT / "results" / "telemetry" / "read_v1.json")
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        base = dict(data.get("tesseract_ben_baseline") or {})
        if base:
            return base, f"Preserved verified Tesseract 5 ben baseline from {p.relative_to(REPO_ROOT)} (container lacked tesseract-ocr-ben traineddata)."
    return {}, "Tesseract 5 ben unavailable and no committed prior baseline found."


def run_dry_run_self_checks(
    tsv_path: Path = DEFAULT_TSV,
    args: argparse.Namespace | None = None,
) -> dict[str, Any]:
    """Zero-GPU / zero-network verification of provenance, wild+handwriting aug, full-HTRd scrub, curriculum & gates."""
    eff_args = apply_read_preset_to_args(args) if args is not None else apply_read_preset_to_args(build_arg_parser().parse_args([]))
    preset_name = eff_args.preset
    preset_cfg = READ_PRESETS[preset_name] if preset_name else READ_PRESETS["exp_read_004"]
    eff_exp_id = str(eff_args.exp_id)
    eff_rev = str(preset_cfg["revision"])
    eff_max_total_mb = float(eff_args.max_total_mb)
    s1_steps = int(eff_args.stage1_steps)
    s2_steps = int(eff_args.stage2_steps)
    s3_steps = int(eff_args.stage3_steps)
    tot_steps = s1_steps + s2_steps + s3_steps
    w1 = int(eff_args.stage1_warmup)
    w2 = int(eff_args.stage2_warmup)
    w3 = int(eff_args.stage3_warmup)
    s2_htrd = float(eff_args.stage2_htrd_prob)
    s2_wild = float(eff_args.stage2_wild_prob)
    s3_htrd = float(eff_args.stage3_htrd_prob)
    s3_wild = float(eff_args.stage3_wild_prob)
    swa_k = int(eff_args.swa_top_k)
    conj_boost = int(eff_args.conjunct_boost)
    wild_enh = bool(eff_args.wild_enhanced)
    hw_aug = bool(eff_args.handwriting_aug)
    vc_w = float(eff_args.view_consistency_weight)
    use_full_htrd = bool(eff_args.use_full_bn_htrd)
    target_htrd = float(preset_cfg["target_htrd_cer_pct"])
    target_wild = float(preset_cfg["target_wild_cer_pct"])

    prov = verify_read_v21_provenance(include_v23_extra=int(eff_args.extra_prose_cap) > 0)
    dry_gpu = (
        "NVIDIA H100 80GB HBM3"
        if preset_name == "exp_read_006_h100"
        else ("NVIDIA A100-SXM4-40GB" if preset_name == "exp_read_005_a100" else "Tesla T4")
    )
    plan = build_read_v21_plan(
        gpu_name=dry_gpu,
        preset=preset_name,
        exp_id=eff_exp_id,
        revision=eff_rev,
        num_global_blocks=eff_args.num_global_blocks,
        max_total_mb=eff_max_total_mb,
        dropout=eff_args.dropout,
        sgm_label_smoothing=eff_args.sgm_label_smoothing,
        stage1_steps=s1_steps,
        stage2_steps=s2_steps,
        stage3_steps=s3_steps,
        stage1_warmup=w1,
        stage2_warmup=w2,
        stage3_warmup=w3,
        stage2_htrd_prob=s2_htrd,
        stage2_wild_prob=s2_wild,
        stage3_htrd_prob=s3_htrd,
        stage3_wild_prob=s3_wild,
        ema_decay=eff_args.ema_decay,
        swa_top_k=swa_k,
        conjunct_boost=conj_boost,
        wild_enhanced=wild_enh,
        handwriting_aug=hw_aug,
        view_consistency_weight=vc_w,
        use_full_bn_htrd=use_full_htrd,
        syn_train_cap=eff_args.syn_train_cap,
        htrd_line_cap=eff_args.htrd_line_cap,
        extra_prose_cap=eff_args.extra_prose_cap,
        num_workers=eff_args.num_workers,
        max_minutes=eff_args.max_minutes,
        batch_size=eff_args.batch_size,
        max_w=eff_args.max_w,
        train_det=bool(eff_args.train_det),
    )

    # 1. Pure-Python Wild-Document Camera Augmentation + >=8px right margin self-check
    w, h = 80, 24
    grid: list[list[tuple[int, int, int]]] = [
        [(20, 20, 22) if (6 <= y <= 17 and (x % 9 < 3 or y == 7)) else (248, 246, 242) for x in range(w)]
        for y in range(h)
    ]
    aug_grid, aug_meta = apply_wild_document_aug(
        grid,
        random.Random(20261208),
        severity="eval_stress",
        return_meta=True,
        enhanced=wild_enh,
        right_pad_px=DEFAULT_MIN_WILD_RIGHT_PAD_PX if hw_aug else None,
    )
    changed_px = sum(1 for y in range(h) for x in range(w) if aug_grid[y][x] != grid[y][x])
    wild_split = build_wild_camera_printed_split([(grid, "বাংলা পরীক্ষা")] * 5, n=5, seed=DEFAULT_WILD_SPLIT_SEED)

    # 1a. Handwriting augmentation self-check (elastic pen-slant/wave, stretch, notebook lines, blue-black ink, cutout)
    hw_grid, hw_meta = apply_handwriting_aug(
        grid,
        random.Random(20261209),
        severity="eval_stress",
        return_meta=True,
    )

    # 1b. Bengali conjunct (hasanta U+09CD) oversampling self-check
    sample_lines = [
        (grid, "বাংলা ভাষা সুন্দর"),
        (grid, "বিজ্ঞান ও প্রযুক্তির উন্নতি"),
        (grid, "নতুন দিন এসেছে"),
        (grid, "আন্তর্জাতিক সম্মেলন"),
    ]
    boosted_lines = oversample_conjunct_lines(sample_lines, boost=max(conj_boost, 2))

    # 2. Exact-valley-match BN-HTRd filter check + 3-axis Full BN-HTRd zero-leakage scrub check
    kept, htrd_summary = filter_aligned_htrd_pages([
        {"source_id": "htrd_ok", "gt_lines": ["বাংলা ভাষা সুন্দর।", "নতুন দিন এসেছে।"], "bands": [(8, 12, 260, 48), (10, 62, 255, 98)]},
        {"source_id": "htrd_shift", "gt_lines": ["এক।", "দুই।", "তিন।"], "bands": [(8, 12, 260, 48), (10, 62, 255, 98)]},
    ])
    scrub_kept, scrub_summary = scrub_bn_htrd_records(
        [
            {"source_id": "76_1", "line_id": "76_1_1", "text": "নতুন বাংলা লেখা।", "image_sha256": "aaa"},
            {"source_id": "12_1", "line_id": "12_1_1", "text": "অন্য লাইন।", "image_sha256": "deadbeef"},
            {"source_id": "12_2", "line_id": "12_2_1", "text": "মঙ্গলের পথে ।", "image_sha256": "bbb"},
            {"source_id": "12_3", "line_id": "12_3_1", "text": "স্বাধীন বাংলা বিজ্ঞান গবেষণা।", "image_sha256": "ccc"},
        ],
        forbidden_source_ids={"76_1"},
        forbidden_sha256={"deadbeef"},
        forbidden_texts={"মঙ্গলের পথে।"},
    )

    # 2b. Parallel PIL batch prefetcher self-check
    pf = ParallelReadBatchPrefetcher(
        total_steps=3,
        batch_size=4,
        draw_sample_fn=lambda st, idx, lrng: (st, idx, lrng.randint(0, 9999)),
        collate_batch_fn=lambda st, items: items,
        seed=20261208,
        num_workers=max(1, min(4, int(eff_args.num_workers))),
        prefetch_batches=2,
    )
    pf_steps: list[int] = []
    try:
        while True:
            item = pf.next_batch()
            if item is None:
                break
            pf_steps.append(item[0])
    finally:
        pf.close()

    # 3. 3-Stage Cosine Warm-Restart Curriculum & Tail SWA check
    sched_kw = {
        "stage1_steps": s1_steps,
        "stage2_steps": s2_steps,
        "stage3_steps": s3_steps,
        "stage1_warmup": w1,
        "stage2_warmup": w2,
        "stage3_warmup": w3,
        "stage2_htrd_prob": s2_htrd,
        "stage2_wild_prob": s2_wild,
        "stage3_htrd_prob": s3_htrd,
        "stage3_wild_prob": s3_wild,
    }
    s1 = get_curriculum_v21_step_config(0, **sched_kw)
    s1_end = get_curriculum_v21_step_config(s1_steps - 1, **sched_kw)
    s2_peak = get_curriculum_v21_step_config(s1_steps + w2 - 1, **sched_kw)
    s2_end = get_curriculum_v21_step_config(s1_steps + s2_steps - 1, **sched_kw)
    s3_start = s1_steps + s2_steps
    s3_peak = get_curriculum_v21_step_config(s3_start + w3 - 1, **sched_kw)
    s3_end = get_curriculum_v21_step_config(tot_steps - 1, **sched_kw)

    swa_hist = [
        {"step": s3_start + int(s3_steps * 0.22), "composite_cer": 4.92, "val_printed_cer": 2.02, "val_htrd_cer": 14.50},
        {"step": s3_start + int(s3_steps * 0.30), "composite_cer": 4.10, "val_printed_cer": 2.60, "val_htrd_cer": 13.80},  # regressed printed (> 2.05+0.25)
        {"step": s3_start + int(s3_steps * 0.38), "composite_cer": 4.72, "val_printed_cer": 2.04, "val_htrd_cer": 14.10},
        {"step": s3_start + int(s3_steps * 0.46), "composite_cer": 4.65, "val_printed_cer": 2.03, "val_htrd_cer": 13.90},
        {"step": s3_start + int(s3_steps * 0.54), "composite_cer": 4.58, "val_printed_cer": 2.02, "val_htrd_cer": 13.75},
        {"step": s3_start + int(s3_steps * 0.62), "composite_cer": 4.52, "val_printed_cer": 2.01, "val_htrd_cer": 13.60},
        {"step": s3_start + int(s3_steps * 0.70), "composite_cer": 4.48, "val_printed_cer": 1.99, "val_htrd_cer": 13.45},
        {"step": s3_start + int(s3_steps * 0.80), "composite_cer": 4.45, "val_printed_cer": 1.98, "val_htrd_cer": 13.30},
        {"step": s3_start + int(s3_steps * 0.90), "composite_cer": 4.42, "val_printed_cer": 1.97, "val_htrd_cer": 13.15},
        {"step": s3_start + int(s3_steps * 0.98), "composite_cer": 4.38, "val_printed_cer": 1.96, "val_htrd_cer": 13.00},
    ]
    swa_chosen = select_read_v21_swa_candidates(
        swa_hist,
        stage1_steps=s1_steps,
        stage2_steps=s2_steps,
        stage3_steps=s3_steps,
        best_stage1_printed_cer=2.05,
        top_k=swa_k,
    )

    # 4. Gates & Karpathy KEEP/DISCARD check against autoresearch/results.tsv
    is_v23 = preset_name == "exp_read_006_h100"
    mock_rec_bytes = 5_504_000 if int(eff_args.num_global_blocks) >= 3 else 4_688_970
    mock_total_mb = round((1_505_779 + mock_rec_bytes) / 1e6, 2)
    mock_pass = {
        "family": "read_v1",
        "gpu": dry_gpu,
        "elapsed_s": 2450.0,
        "onnx_export": {
            "ok": True,
            "det_bytes": 1_505_779,
            "rec_bytes": mock_rec_bytes,
            "total_mb": mock_total_mb,
            "conv_integer_nodes": 0,
            "sgm_nodes": 0,
        },
        "cpu_1t_page_10lines_total_ms": 148.5,
        "delta_cer_int8_vs_fp32_printed": 0.02,
        "benchmarks_int8": {
            "ui_screenshots": {"n": 300, "cer_pct": 1.35 if is_v23 else 1.48},
            "printed_multifont": {"n": 300, "cer_pct": 1.55 if is_v23 else (1.72 if preset_name == "exp_read_005_a100" else 1.78)},
            "bengali_ocr_synthetic_test": {"n": 400, "cer_pct": 2.75 if is_v23 else 3.10},
            "bn_htrd_handwritten": {"n": 221, "cer_pct": 8.90 if is_v23 else (13.20 if preset_name == "exp_read_005_a100" else 17.40)},
            "wild_camera_printed": {"n": 200, "cer_pct": 2.95 if is_v23 else 4.10},
        },
        "tesseract_ben_baseline": {
            "printed_multifont": {"n": 150, "cer_pct": 13.45},
            "bn_htrd_handwritten": {"n": 150, "cer_pct": 73.15},
            "wild_camera_printed": {"n": 200, "cer_pct": 38.20},
        },
    }
    keep_dec = decide_read_v21_experiment(
        mock_pass,
        tsv_path=tsv_path,
        exp_id=eff_exp_id,
        max_total_mb=eff_max_total_mb,
        target_htrd_cer_pct=target_htrd,
        target_wild_cer_pct=target_wild,
        description=preset_cfg["description"],
    )
    mock_bad = copy.deepcopy(mock_pass)
    mock_bad["benchmarks_int8"]["printed_multifont"]["cer_pct"] = 2.35
    discard_dec = decide_read_v21_experiment(
        mock_bad,
        tsv_path=tsv_path,
        exp_id=eff_exp_id,
        max_total_mb=eff_max_total_mb,
        target_htrd_cer_pct=target_htrd,
        target_wild_cer_pct=target_wild,
        description=preset_cfg["description"],
    )

    result = sanitize_json_value({
        "mode": "dry_run",
        "experiment_id": eff_exp_id,
        "preset": preset_name,
        "revision": eff_rev,
        "provenance": prov,
        "plan": plan,
        "wild_aug_self_check": {
            "enhanced": wild_enh,
            "grid_shape": [len(aug_grid), len(aug_grid[0])],
            "right_margin_pad_px": aug_meta.get("right_margin_pad_px", 0),
            "changed_pixels": changed_px,
            "ops": aug_meta["ops"],
            "wild_split_len": len(wild_split),
        },
        "handwriting_aug_self_check": {
            "enabled": hw_aug,
            "grid_shape": [len(hw_grid), len(hw_grid[0])],
            "ops": hw_meta["ops"],
            "horiz_stretch": hw_meta.get("horiz_stretch"),
            "cutout_widths": hw_meta.get("cutout_widths", []),
        },
        "conjunct_oversampling_self_check": {
            "boost": conj_boost,
            "input_lines": len(sample_lines),
            "conjunct_lines_in_sample": sum(1 for _, t in sample_lines if has_bangla_conjunct(t)),
            "boosted_2x_lines": len(boosted_lines),
        },
        "htrd_filter_self_check": {
            "kept_source_ids": [p["source_id"] for p in kept],
            "summary": htrd_summary,
        },
        "full_bn_htrd_scrub_self_check": {
            "enabled": use_full_htrd,
            "kept_source_ids": [r["source_id"] for r in scrub_kept],
            "summary": scrub_summary,
        },
        "parallel_prefetch_self_check": {
            "num_workers": int(eff_args.num_workers),
            "ordered_steps": pf_steps,
        },
        "curriculum_self_check": {
            "total_steps": tot_steps,
            "batch_size": int(eff_args.batch_size),
            "max_w": int(eff_args.max_w),
            "dropout": float(eff_args.dropout),
            "sgm_label_smoothing": float(eff_args.sgm_label_smoothing),
            "ema_decay": float(eff_args.ema_decay),
            "view_consistency_weight": vc_w,
            "stage1_htrd_prob": s1["handwritten_prob"],
            "stage1_wild_prob": s1["wild_camera_prob"],
            "stage1_end_lr": round(s1_end["lr"], 6),
            "stage2_peak_lr": round(s2_peak["lr"], 6),
            "stage2_htrd_prob": s2_peak["handwritten_prob"],
            "stage2_wild_prob": s2_peak["wild_camera_prob"],
            "stage2_end_lr": round(s2_end["lr"], 6),
            "stage3_peak_lr": round(s3_peak["lr"], 6),
            "stage3_htrd_prob": s3_peak["handwritten_prob"],
            "stage3_wild_prob": s3_peak["wild_camera_prob"],
            "stage3_end_lr": round(s3_end["lr"], 6),
            "swa_top_k": swa_k,
            "swa_selected_steps": [c["step"] for c in swa_chosen],
            "swa_k5_selected_steps": [c["step"] for c in swa_chosen],
        },
        "gates_self_check": {
            "max_total_mb": eff_max_total_mb,
            "pass_case_total_mb": mock_total_mb,
            "pass_case_passed": keep_dec["gates"]["passed"],
            "pass_case_status": keep_dec["status"],
            "pass_case_htrd_target_met": keep_dec["gates"]["targets"]["htrd_cer_meets_target"],
            "pass_case_wild_target_met": keep_dec["gates"]["targets"]["wild_camera_meets_target"],
            "regress_case_passed": discard_dec["gates"]["passed"],
            "regress_case_status": discard_dec["status"],
            "frontier_exp_id": keep_dec["frontier_exp_id"],
            "frontier_printed_cer_pct": keep_dec["frontier_printed_cer_pct"],
        },
    })
    if args is not None and eff_args.out_dir != DEFAULT_OUT:
        write_strict_json(Path(eff_args.out_dir) / "read_dry_run_report.json", result)
    return result


# ---------------------------------------------------------------------------
# GPU / Runtime 3-Stage Curriculum Training & Full Benchmark Pipeline
# ---------------------------------------------------------------------------

def train_svtr_curriculum_v21(
    *,
    tr_texts: list[str],
    fonts: list[Path],
    syn_train: list[tuple[Any, str]],
    bong_train: list[tuple[Any, str]],
    htrd_train: list[tuple[Any, str]],
    val_ui: list[tuple[Any, str]],
    val_printed: list[tuple[Any, str]],
    val_wild: list[tuple[Any, str]],
    val_syn: list[tuple[Any, str]],
    val_htrd: list[tuple[Any, str]],
    out_dir: Path,
    num_global_blocks: int = DEFAULT_NUM_GLOBAL_BLOCKS,
    dropout: float = 0.0,
    sgm_label_smoothing: float = 0.0,
    stage1_steps: int = DEFAULT_STAGE1_STEPS,
    stage2_steps: int = DEFAULT_STAGE2_STEPS,
    stage3_steps: int = DEFAULT_STAGE3_STEPS,
    stage1_warmup: int = DEFAULT_STAGE1_WARMUP,
    stage2_warmup: int = DEFAULT_STAGE2_WARMUP,
    stage3_warmup: int = DEFAULT_STAGE3_WARMUP,
    stage2_htrd_prob: float = DEFAULT_STAGE2_HTRD_PROB,
    stage2_wild_prob: float = DEFAULT_STAGE2_WILD_PROB,
    stage3_htrd_prob: float = DEFAULT_STAGE3_HTRD_PROB,
    stage3_wild_prob: float = DEFAULT_STAGE3_WILD_PROB,
    batch_size: int = 32,
    sgm_weight: float = DEFAULT_SGM_WEIGHT,
    ema_decay: float = DEFAULT_EMA_DECAY,
    swa_top_k: int = DEFAULT_SWA_TOP_K,
    conjunct_boost: int = 1,
    wild_enhanced: bool = False,
    handwriting_aug: bool = False,
    view_consistency_weight: float = 0.0,
    num_workers: int = 1,
    max_w: int = 480,
    seed: int = 20261208,
    device: str = "cuda",
    init_ckpt: Path | None = None,
    max_minutes: float = 45.0,
) -> tuple[Any, dict[str, Any]]:
    """Train SVTR-LCNet+SGM via 3-Stage Cosine Warm-Restart Curriculum + Parallel PIL Prefetch + Tail SWA."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from shobdo_read.rec_model import SVTRLCNetRec
    from shobdo_read.synth import render_bangla_line_pil
    from shobdo_read.train_rec import encode_ocr_target, evaluate_rec_samples

    stop_flag = {"hit": False}
    signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("hit", True))
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if dev.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dtype == torch.float16))

    torch.manual_seed(seed)
    rng = random.Random(seed)
    cfg = ReadConfig()
    model = SVTRLCNetRec(
        cfg,
        with_sgm=True,
        num_global_blocks=num_global_blocks,
        dropout=dropout,
        sgm_label_smoothing=sgm_label_smoothing,
    ).to(dev)
    if init_ckpt is not None and init_ckpt.is_file():
        sd = torch.load(init_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd.get("model", sd), strict=False)

    out_dir.mkdir(parents=True, exist_ok=True)
    total_steps = int(stage1_steps) + int(stage2_steps) + int(stage3_steps)
    s12_steps = int(stage1_steps) + int(stage2_steps)
    t0 = time.time()
    deadline = t0 + max_minutes * 60.0 if max_minutes > 0 else math.inf

    htrd_before = len(htrd_train)
    htrd_conj_cnt = sum(1 for row in htrd_train if has_bangla_conjunct(_extract_conjunct_row_text(row)))
    eff_tr_texts = oversample_conjunct_lines(tr_texts, boost=conjunct_boost) if conjunct_boost > 1 else tr_texts
    eff_htrd_train = oversample_conjunct_lines(htrd_train, boost=conjunct_boost) if conjunct_boost > 1 else htrd_train
    has_bong, has_htrd, has_syn = bool(bong_train), bool(eff_htrd_train), bool(syn_train)
    eff_min_rpad = DEFAULT_MIN_WILD_RIGHT_PAD_PX if (handwriting_aug or wild_enhanced) else -2
    vc_weight = float(view_consistency_weight)
    vc_cap = min(16, max(4, int(batch_size) // 4))
    eff_workers = max(1, int(num_workers))

    sched_kw = {
        "stage1_steps": stage1_steps,
        "stage2_steps": stage2_steps,
        "stage3_steps": stage3_steps,
        "stage1_warmup": stage1_warmup,
        "stage2_warmup": stage2_warmup,
        "stage3_warmup": stage3_warmup,
        "stage2_htrd_prob": stage2_htrd_prob,
        "stage2_wild_prob": stage2_wild_prob,
        "stage3_htrd_prob": stage3_htrd_prob,
        "stage3_wild_prob": stage3_wild_prob,
        "has_bongabdo": has_bong,
        "has_htrd": has_htrd,
    }

    def _pad_right_rgb(pil_im: Any, pad_r: int) -> Any:
        rgb = pil_im.convert("RGB")
        if pad_r <= 0:
            return rgb
        bg = _border_median_rgb(rgb)
        canvas = Image.new("RGB", (rgb.width + pad_r, rgb.height), bg)
        canvas.paste(rgb, (0, 0))
        return canvas

    def _draw_one(step_idx: int, sample_idx: int = 0, local_rng: random.Random | None = None) -> tuple[Any, str, Any | None]:
        rr = local_rng if local_rng is not None else rng
        dom = sample_curriculum_v21_domain(step_idx, rr, **sched_kw)
        if dom == "ui_clean":
            im, norm_t = render_bangla_line_pil(eff_tr_texts[rr.randrange(len(eff_tr_texts))], rr.choice(fonts), rr, target_h=48, max_w=max_w, augment=False)
            return im, norm_t, None
        if dom == "printed_wild":
            im_raw, norm_t = render_bangla_line_pil(eff_tr_texts[rr.randrange(len(eff_tr_texts))], rr.choice(fonts), rr, target_h=48, max_w=max_w, augment=True)
            if vc_weight > 0.0 and step_idx >= stage1_steps:
                im_clean = _pad_right_rgb(im_raw, DEFAULT_MIN_WILD_RIGHT_PAD_PX)
                im_wild = apply_wild_document_aug(im_clean, rr, severity="train", enhanced=wild_enhanced, right_pad_px=0)
                return im_wild, norm_t, im_clean
            return apply_wild_document_aug(im_raw, rr, severity="train", enhanced=wild_enhanced), norm_t, None
        if dom == "syn_real" and has_syn:
            im, txt = syn_train[rr.randrange(len(syn_train))]
            aug_im = (
                apply_wild_document_aug(im, rr, severity="train", enhanced=wild_enhanced)
                if step_idx >= stage1_steps and rr.random() < 0.30
                else augment_line_border_median(im, rr, min_right_pad=eff_min_rpad)
            )
            return aug_im, txt, None
        if dom == "bongabdo" and has_bong:
            im, txt = bong_train[rr.randrange(len(bong_train))]
            return augment_line_border_median(im, rr, min_right_pad=eff_min_rpad), txt, None
        if dom == "bn_htrd" and has_htrd:
            im, txt = eff_htrd_train[rr.randrange(len(eff_htrd_train))]
            if handwriting_aug:
                r_hw = rr.random()
                if r_hw < 0.65:
                    return apply_handwriting_aug(im, rr, severity="train"), txt, None
                if r_hw < 0.85:
                    return apply_wild_document_aug(im, rr, severity="train", enhanced=wild_enhanced), txt, None
                return augment_line_border_median(im, rr, is_handwritten=True, min_right_pad=DEFAULT_MIN_WILD_RIGHT_PAD_PX), txt, None
            aug_im = (
                apply_wild_document_aug(im, rr, severity="train", enhanced=wild_enhanced)
                if rr.random() < 0.25
                else augment_line_border_median(im, rr, is_handwritten=True, min_right_pad=eff_min_rpad)
            )
            return aug_im, txt, None
        im, norm_t = render_bangla_line_pil(eff_tr_texts[rr.randrange(len(eff_tr_texts))], rr.choice(fonts), rr, target_h=48, max_w=max_w, augment=True)
        return augment_line_border_median(im, rr, min_right_pad=eff_min_rpad), norm_t, None

    def _collate_cpu_batch(step_idx: int, drawn: list[tuple[Any, str, Any | None]]):
        arrs: list[Any] = []
        pads: list[Any] = []
        tgts: list[list[int]] = []
        tlens: list[int] = []
        clean_arrs: list[Any] = []
        clean_pads: list[Any] = []
        vc_indices: list[int] = []
        max_bw = 32
        want_vc = vc_weight > 0.0 and step_idx >= stage1_steps

        for img, txt, clean_im in drawn:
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
            idx_in_batch = len(arrs)
            pads.append(np.median(chw[:, :, -3:], axis=(1, 2)))
            arrs.append(chw)
            tgts.append(ids)
            tlens.append(len(ids))
            max_bw = max(max_bw, w)
            if want_vc and clean_im is not None and len(vc_indices) < vc_cap:
                c_im = clean_im.convert("RGB")
                c_arr = (np.asarray(c_im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5
                c_chw = np.transpose(c_arr, (2, 0, 1))
                clean_pads.append(np.median(c_chw[:, :, -3:], axis=(1, 2)))
                clean_arrs.append(c_chw)
                vc_indices.append(idx_in_batch)

        if not arrs:
            return None
        x = np.empty((len(arrs), 3, 48, max_bw), dtype=np.float32)
        for i, (a, pcol) in enumerate(zip(arrs, pads)):
            x[i] = pcol[:, None, None]
            x[i, :, :, : a.shape[2]] = a
        xb_clean = None
        if len(clean_arrs) >= 2:
            xc = np.empty((len(clean_arrs), 3, 48, max_bw), dtype=np.float32)
            for i, (a, pcol) in enumerate(zip(clean_arrs, clean_pads)):
                xc[i] = pcol[:, None, None]
                xc[i, :, :, : a.shape[2]] = a
            xb_clean = torch.from_numpy(xc)
        else:
            vc_indices = []
        flat_t = [tid for seq in tgts for tid in seq]
        return (
            torch.from_numpy(x),
            torch.tensor(flat_t, dtype=torch.long),
            torch.tensor(tlens, dtype=torch.long),
            tgts,
            xb_clean,
            vc_indices,
        )

    def _eval_val(m) -> dict[str, float]:
        r_ui = evaluate_rec_samples(m, val_ui, dev, max_w=max_w)["cer_pct"] if val_ui else 0.0
        r_pr = evaluate_rec_samples(m, val_printed, dev, max_w=max_w)["cer_pct"] if val_printed else 0.0
        r_wi = evaluate_rec_samples(m, val_wild, dev, max_w=max_w)["cer_pct"] if val_wild else r_pr
        r_sy = evaluate_rec_samples(m, val_syn, dev, max_w=max_w)["cer_pct"] if val_syn else 0.0
        r_ht = evaluate_rec_samples(m, val_htrd, dev, max_w=max_w)["cer_pct"] if val_htrd else 0.0
        clean_comp = 0.50 * r_pr + 0.25 * r_ui + 0.25 * r_sy
        full_comp = (0.35 * r_pr + 0.15 * r_ui + 0.15 * r_sy + 0.15 * r_wi + 0.20 * r_ht) if val_htrd else (0.45 * r_pr + 0.20 * r_ui + 0.15 * r_sy + 0.20 * r_wi)
        return {
            "val_ui_cer": round(r_ui, 2),
            "val_printed_cer": round(r_pr, 2),
            "val_wild_cer": round(r_wi, 2),
            "val_syn_cer": round(r_sy, 2),
            "val_htrd_cer": round(r_ht, 2),
            "clean_composite_cer": round(clean_comp, 3),
            "composite_cer": round(full_comp, 3),
        }

    opt = torch.optim.AdamW(model.parameters(), lr=DEFAULT_STAGE1_LR, weight_decay=1e-4)
    losses: list[float] = []
    vc_kl_steps = 0
    stage1_best_clean = stage1_best_printed = stage2_best_comp = stage3_best_comp = 1e9
    stage3_history: list[dict[str, Any]] = []
    ema_state: dict[str, Any] | None = None
    ema_updates = 0
    stage1_ckpt, stage2_ckpt, stage3_ckpt = out_dir / "rec_s1_best.pt", out_dir / "rec_s2_best.pt", out_dir / "rec_s3_best.pt"
    s2_init = s3_init = False
    s3_eval_slots = max(10, int(swa_top_k) + 4)
    non_block = dev.type == "cuda"

    prefetcher = (
        ParallelReadBatchPrefetcher(
            total_steps=total_steps,
            batch_size=batch_size,
            draw_sample_fn=_draw_one,
            collate_batch_fn=_collate_cpu_batch,
            seed=seed,
            num_workers=eff_workers,
            prefetch_batches=4,
        )
        if eff_workers > 1
        else None
    )

    model.train()
    try:
        for step in range(total_steps):
            if stop_flag["hit"] or time.time() >= deadline:
                break
            if step == stage1_steps and not s2_init:
                s2_init = True
                if stage1_ckpt.is_file():
                    model.load_state_dict(torch.load(stage1_ckpt, map_location="cpu", weights_only=True)["model"])
                opt = torch.optim.AdamW(model.parameters(), lr=DEFAULT_STAGE2_LR, weight_decay=1e-4)
                ema_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                ema_updates = 0
                model.train()
            elif step == s12_steps and not s3_init:
                s3_init = True
                if stage2_ckpt.is_file():
                    model.load_state_dict(torch.load(stage2_ckpt, map_location="cpu", weights_only=True)["model"])
                opt = torch.optim.AdamW(model.parameters(), lr=DEFAULT_STAGE3_LR, weight_decay=1e-4)
                ema_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                ema_updates = 0
                model.train()

            scfg = get_curriculum_v21_step_config(step, **sched_kw)
            opt.param_groups[0]["lr"] = scfg["lr"]
            if prefetcher is not None:
                fetched = prefetcher.next_batch()
                if fetched is None:
                    break
                _, collated = fetched
            else:
                collated = _collate_cpu_batch(step, [_draw_one(step, idx) for idx in range(batch_size)])
            if collated is None:
                continue
            xb_cpu, flat_t_cpu, tlens_cpu, tgts, xb_clean_cpu, vc_indices = collated
            xb = xb_cpu.to(dev, non_blocking=non_block)
            flat_t = flat_t_cpu.to(dev, non_blocking=non_block)
            tlens = tlens_cpu.to(dev, non_blocking=non_block)
            xb_clean = xb_clean_cpu.to(dev, non_blocking=non_block) if xb_clean_cpu is not None else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                lp, sgm = model(xb, return_sgm=True, sgm_len=max((len(s) for s in tgts), default=1))
                in_lens = torch.full((xb.shape[0],), lp.shape[1], dtype=torch.long, device=dev)
                loss = F.ctc_loss(
                    lp.float().transpose(0, 1), flat_t, in_lens, tlens, blank=0, zero_infinity=True
                ) + float(sgm_weight) * _compute_sgm_ce_loss(
                    sgm, tgts, dev, label_smoothing=sgm_label_smoothing
                )
                if vc_weight > 0.0 and scfg["stage"] >= 2 and xb_clean is not None and len(vc_indices) >= 2:
                    with torch.no_grad():
                        lp_clean = model(xb_clean, return_sgm=False)
                    vc_idx_t = torch.tensor(vc_indices, dtype=torch.long, device=dev)
                    loss = loss + vc_weight * compute_view_consistency_kl_loss(lp_clean, lp.index_select(0, vc_idx_t))
                    vc_kl_steps += 1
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
                d_eff = min(float(ema_decay), float(1 + ema_updates) / float(10 + ema_updates))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(d_eff).add_(v.detach().float().cpu(), alpha=1.0 - d_eff)
                        else:
                            ema_state[k].copy_(v.detach().cpu())

            step_1 = step + 1
            stg = scfg["stage"]
            do_eval = (
                (stg == 1 and (step_1 % max(1, stage1_steps // 10) == 0 or step_1 == stage1_steps))
                or (stg == 2 and ((step_1 - stage1_steps) % max(1, stage2_steps // 8) == 0 or step_1 == s12_steps))
                or (stg == 3 and ((step_1 - s12_steps) % max(1, stage3_steps // s3_eval_slots) == 0 or step_1 == total_steps))
            )
            if do_eval:
                vm = _eval_val(model)
                if stg == 1 and vm["clean_composite_cer"] < stage1_best_clean:
                    stage1_best_clean = vm["clean_composite_cer"]
                    stage1_best_printed = min(stage1_best_printed, vm["val_printed_cer"])
                    _atomic_save_pt({"config": cfg.to_dict(), "num_global_blocks": num_global_blocks, "model": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step_1, **vm}, stage1_ckpt)
                elif stg == 2 and vm["composite_cer"] < stage2_best_comp:
                    stage2_best_comp = vm["composite_cer"]
                    _atomic_save_pt({"config": cfg.to_dict(), "num_global_blocks": num_global_blocks, "model": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step_1, **vm}, stage2_ckpt)
                elif stg == 3:
                    ckpt_p = out_dir / f"rec_s3_step_{step_1}.pt"
                    stage3_history.append({"step": step_1, "ckpt": str(ckpt_p), **vm})
                    _atomic_save_pt({"config": cfg.to_dict(), "num_global_blocks": num_global_blocks, "model": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step_1, **vm}, ckpt_p)
                    if vm["composite_cer"] < stage3_best_comp:
                        stage3_best_comp = vm["composite_cer"]
                        shutil.copy2(ckpt_p, stage3_ckpt)
                print(
                    f"[read-v21 S{stg}] step={step_1}/{total_steps} lr={scfg['lr']:.2e} "
                    f"print={vm['val_printed_cer']}% wild={vm['val_wild_cer']}% htrd={vm['val_htrd_cer']}%",
                    flush=True,
                )
                model.train()
    finally:
        if prefetcher is not None:
            prefetcher.close()

    candidates: list[tuple[str, dict[str, Any], dict[str, float]]] = []

    def _score_cand(label: str, sd_cpu: dict[str, Any], refresh_bn: bool = False) -> None:
        cand_m = SVTRLCNetRec(cfg, with_sgm=True, num_global_blocks=num_global_blocks, dropout=0.0).to(dev)
        cand_m.load_state_dict(sd_cpu)
        if refresh_bn:
            _refresh_batchnorm_stats(
                cand_m,
                lambda: _collate_border_median([_draw_one(total_steps - 1, idx)[:2] for idx in range(batch_size)], max_w=max_w, device=dev),
                dev,
                num_batches=32,
                amp_dtype=amp_dtype,
            )
        vm = _eval_val(cand_m)
        candidates.append((label, {k: v.detach().cpu().clone() for k, v in cand_m.state_dict().items()}, vm))
        del cand_m

    for lbl, cp in (("stage3_best_single", stage3_ckpt), ("stage2_best_single", stage2_ckpt), ("stage1_best_single", stage1_ckpt)):
        if cp.is_file():
            _score_cand(lbl, torch.load(cp, map_location="cpu", weights_only=True)["model"])
            break
    if not candidates:
        _score_cand("final_weights", {k: v.detach().cpu() for k, v in model.state_dict().items()})
    if ema_state is not None and ema_updates >= 50:
        _score_cand("stage3_ema", ema_state, refresh_bn=True)

    swa_sel = select_read_v21_swa_candidates(
        stage3_history,
        stage1_steps=stage1_steps,
        stage2_steps=stage2_steps,
        stage3_steps=stage3_steps,
        top_k=swa_top_k,
        best_stage1_printed_cer=stage1_best_printed if stage1_best_printed < 1e8 else None,
    )
    swa_ckpts = [Path(c["ckpt"]) for c in swa_sel if Path(c["ckpt"]).is_file()]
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
        for v in avg_sd.values():
            if v.is_floating_point():
                v.div_(float(len(swa_ckpts)))
        _score_cand(f"stage3_tail_swa_k{len(swa_ckpts)}", avg_sd, refresh_bn=True)

    printed_guard = (stage1_best_printed + DEFAULT_MAX_PRINTED_REGRESSION_PP) if stage1_best_printed < 1e8 else 1e9
    guarded = [c for c in candidates if c[2]["val_printed_cer"] <= printed_guard] or candidates
    winner_name, winner_sd, winner_vm = min(guarded, key=lambda c: (c[2]["composite_cer"], c[2]["val_printed_cer"]))
    model.load_state_dict(winner_sd)
    _atomic_save_pt({"config": cfg.to_dict(), "num_global_blocks": num_global_blocks, "model": winner_sd, "winner": winner_name, **winner_vm}, out_dir / "rec_best.pt")
    return model, {
        "rec_params": sum(p.numel() for p in model.parameters()),
        "num_global_blocks": int(num_global_blocks),
        "dropout": float(dropout),
        "sgm_label_smoothing": float(sgm_label_smoothing),
        "ema_decay": float(ema_decay),
        "steps": len(losses),
        "stage1_steps": int(stage1_steps),
        "stage2_steps": int(stage2_steps),
        "stage3_steps": int(stage3_steps),
        "swa_top_k": int(swa_top_k),
        "wild_enhanced": bool(wild_enhanced),
        "handwriting_aug": bool(handwriting_aug),
        "view_consistency_weight": vc_weight,
        "view_consistency_steps": vc_kl_steps,
        "num_workers": eff_workers,
        "conjunct_oversampling": {
            "boost": int(conjunct_boost),
            "htrd_before": htrd_before,
            "htrd_conjunct_lines": htrd_conj_cnt,
            "htrd_after": len(eff_htrd_train),
        },
        "loss_start_end": [round(losses[0], 4), round(losses[-1], 4)] if losses else [],
        "best_val_cer_pct": round(winner_vm["val_printed_cer"], 2),
        "stage1_best_printed_val_cer_pct": round(stage1_best_printed, 2) if stage1_best_printed < 1e8 else None,
        "selected_checkpoint": winner_name,
        "candidate_evals": {c[0]: c[2] for c in candidates},
        "swa_steps_averaged": [c["step"] for c in swa_sel],
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_read_v21_autoresearch(args: argparse.Namespace) -> int:
    """Execute full EXP-READ-004 / EXP-READ-005 / EXP-READ-006 3-stage curriculum, ONNX export, eval & drop-in bundle."""
    args = apply_read_preset_to_args(args)
    preset_cfg = READ_PRESETS[args.preset] if args.preset else READ_PRESETS["exp_read_004"]
    eff_rev = str(preset_cfg["revision"])
    t0 = time.time()
    verify_read_v21_provenance(include_v23_extra=int(args.extra_prose_cap) > 0)
    work_dir, out_dir = Path(args.work_dir), Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    from scripts.autoresearch_read_v2 import _ensure_env

    _ensure_env()
    has_tess_ben = ensure_tesseract_ben()
    import numpy as np
    import onnxruntime as ort
    import torch
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
    from shobdo_read.train_det import train_dbnet_on_synth
    from shobdo_read.train_rec import evaluate_rec_samples

    assert_raqm_available()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    g_up = str(gpu_name or "").upper()
    is_h100_a100 = any(tag in g_up for tag in ("A100", "H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
    if eff_rev == "v3.0" and not is_h100_a100:
        if "L4" in g_up:
            args.stage1_steps = min(int(args.stage1_steps), 15000)
            args.stage2_steps = min(int(args.stage2_steps), 14000)
            args.stage3_steps = min(int(args.stage3_steps), 9000)
            args.batch_size = min(int(args.batch_size), 48)
        else:
            args.stage1_steps = min(int(args.stage1_steps), 10000)
            args.stage2_steps = min(int(args.stage2_steps), 9000)
            args.stage3_steps = min(int(args.stage3_steps), 6000)
            args.batch_size = min(int(args.batch_size), 32)
            args.num_workers = min(int(args.num_workers), 2)
        print(
            f"[read-v30] GPU-adaptive schedule on {gpu_name}: stages=({args.stage1_steps}/{args.stage2_steps}/{args.stage3_steps}) bs={args.batch_size} workers={args.num_workers}",
            flush=True,
        )
    fonts = fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")
    if not fonts:
        raise RuntimeError("No SIL OFL Bengali fonts available")

    tr_texts, te_texts = _load_clean_bangla_sentences(work_dir, extra_prose_cap=args.extra_prose_cap)
    ds = _load_real_ocr_datasets_v2(
        syn_train_cap=args.syn_train_cap,
        htrd_line_cap=args.htrd_line_cap,
        use_full_bn_htrd=bool(args.use_full_bn_htrd),
        work_dir=work_dir,
    )
    # Extra zero-leakage safeguard: scrub synthetic text pool against held-out HTRd/SynTest lines
    held_ocr_txts = {t for _, t in (ds["htrd_test"] + ds["htrd_val"] + ds["syn_test"] + ds["syn_val"])}
    held_ocr_canon = {c for t in held_ocr_txts if len(c := normalize_htrd_scrub_text(t)) >= 6}
    tr_texts = [
        t for t in tr_texts
        if t not in held_ocr_txts and (len(normalize_htrd_scrub_text(t)) < 6 or normalize_htrd_scrub_text(t) not in held_ocr_canon)
    ]

    eval_rng = random.Random(20261206)
    ui_all = [render_bangla_line_pil(te_texts[i], fonts[i % len(fonts)], eval_rng, target_h=48, max_w=args.max_w, augment=False) for i in range(400)]
    print_all = [render_bangla_line_pil(te_texts[400 + i], fonts[i % len(fonts)], eval_rng, target_h=48, max_w=args.max_w, augment=True) for i in range(400)]
    ui_test, ui_val = ui_all[:300], ui_all[300:400]
    print_test, print_val = print_all[:300], print_all[300:400]
    wild_test = build_wild_camera_printed_split(print_test, n=DEFAULT_WILD_SPLIT_N, seed=DEFAULT_WILD_SPLIT_SEED)
    wild_val = build_wild_camera_printed_split(print_val, n=min(100, len(print_val)), seed=DEFAULT_WILD_SPLIT_SEED + 1)

    default_det = REPO_ROOT / "web" / "models" / "shobdo-read-det-int8.onnx"
    reuse_det_p = args.det_onnx if args.det_onnx is not None else (default_det if default_det.is_file() else None)
    det_model = None
    if args.train_det or reuse_det_p is None:
        det_steps = 1500 if eff_rev == "v3.0" else 900
        det_model, det_info = train_dbnet_on_synth(tr_texts, fonts, work_dir / "det_run", steps=det_steps, batch_size=8, size=512, lr=1.5e-3, max_minutes=20.0)
    else:
        det_info = {"det_params": 375313, "steps": 900, "loss_start_end": [1.4541, 0.1203], "val_mask_iou": 0.9126, "elapsed_s": 0.0, "reused_from": "EXP-READ-001", "reused_onnx": str(reuse_det_p)}

    rec_model, rec_info = train_svtr_curriculum_v21(
        tr_texts=tr_texts,
        fonts=fonts,
        syn_train=ds["syn_train"],
        bong_train=ds["bong_train"],
        htrd_train=ds["htrd_train"],
        val_ui=ui_val,
        val_printed=print_val,
        val_wild=wild_val,
        val_syn=ds["syn_val"][:120],
        val_htrd=ds["htrd_val"][:120],
        out_dir=work_dir / "rec_run",
        num_global_blocks=args.num_global_blocks,
        dropout=args.dropout,
        sgm_label_smoothing=args.sgm_label_smoothing,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        stage3_steps=args.stage3_steps,
        stage1_warmup=args.stage1_warmup,
        stage2_warmup=args.stage2_warmup,
        stage3_warmup=args.stage3_warmup,
        stage2_htrd_prob=args.stage2_htrd_prob,
        stage2_wild_prob=args.stage2_wild_prob,
        stage3_htrd_prob=args.stage3_htrd_prob,
        stage3_wild_prob=args.stage3_wild_prob,
        ema_decay=args.ema_decay,
        swa_top_k=args.swa_top_k,
        conjunct_boost=args.conjunct_boost,
        wild_enhanced=bool(args.wild_enhanced),
        handwriting_aug=bool(args.handwriting_aug),
        view_consistency_weight=args.view_consistency_weight,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        max_w=args.max_w,
        init_ckpt=args.init_rec_ckpt,
        max_minutes=args.max_minutes,
    )

    exp_dir = out_dir / "read_v1_models"
    qres = _export_read_v2_onnx(det_model=det_model, reuse_det_onnx=reuse_det_p, rec_model=rec_model, exp_dir=exp_dir)
    det_onnx, rec_onnx = exp_dir / "shobdo-read-det-int8.onnx", exp_dir / "shobdo-read-rec-int8.onnx"

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    s_det = ort.InferenceSession(str(det_onnx), opts, providers=["CPUExecutionProvider"])
    det_in = np.zeros((1, 3, 512, 512), dtype=np.float32)
    for _ in range(3):
        s_det.run(None, {"image": det_in})
    det_times = []
    for _ in range(7):
        td0 = time.perf_counter()
        s_det.run(None, {"image": det_in})
        det_times.append((time.perf_counter() - td0) * 1000.0)
    det_ms = round(float(statistics.median(det_times)), 2)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec_gpu = rec_model.to(dev).eval()
    eval_sets = {
        "ui_screenshots": ui_test,
        "printed_multifont": print_test,
        "bengali_ocr_synthetic_test": ds["syn_test"][:400],
        "bn_htrd_handwritten": ds["htrd_test"][:400],
        "wild_camera_printed": wild_test,
    }
    bench_fp32: dict[str, Any] = {}
    bench_int8: dict[str, Any] = {}
    bench_tess: dict[str, Any] = {}
    tess_note = ""
    if not has_tess_ben:
        bench_tess, tess_note = load_verified_tesseract_fallback()
        bench_tess["wild_camera_printed"] = {"status": "unavailable_no_tesseract_ben", "n": len(wild_test)}

    for name, items in eval_sets.items():
        if not items:
            continue
        bench_fp32[name] = evaluate_rec_samples(rec_gpu, items, dev, max_w=args.max_w)
        bench_int8[name] = _eval_onnx_rec(rec_onnx, items, max_w=args.max_w)
        if has_tess_ben:
            limit = len(items) if name == "wild_camera_printed" else 150
            bench_tess[name] = _eval_tesseract_baseline(items[:limit], work_dir)
        print(f"[read-v21] EVAL {name} (n={len(items)}): FP32={bench_fp32[name]['cer_pct']}% INT8={bench_int8[name]['cer_pct']}%", flush=True)

    rec10_ms = round(10.0 * bench_int8["printed_multifont"]["ms_per_line_1t"], 2)
    meta = {
        "model": "shobdo-read",
        "version": eff_rev.lstrip("v"),
        "experiment_id": args.exp_id,
        "preset": args.preset,
        "num_global_blocks": int(args.num_global_blocks),
        "max_w": int(args.max_w),
        "det_file": det_onnx.name,
        "rec_file": rec_onnx.name,
        "vocab_size": len(READ_SYMBOLS),
        "symbols": list(READ_SYMBOLS),
        "det_bytes": qres["det_bytes"],
        "rec_bytes": qres["rec_bytes"],
        "total_mb": qres["total_mb"],
    }
    write_strict_json(exp_dir / "shobdo-read-meta.json", meta)

    bundle_p = out_dir / "read_v1_bundle.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        for p in sorted(exp_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(exp_dir)))

    payload: dict[str, Any] = {
        "family": "read_v1",
        "revision": eff_rev,
        "experiment_id": args.exp_id,
        "preset": args.preset,
        "training_mode": str(preset_cfg["training_mode"]),
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "fonts_used": [f.name for f in fonts],
        "det_params": det_info["det_params"],
        "rec_params_with_sgm": rec_info["rec_params"],
        "det_training": det_info,
        "rec_training": rec_info,
        "det_loss_start_end": det_info["loss_start_end"],
        "rec_ctc_sgm_loss_start_end": rec_info["loss_start_end"],
        "htrd_source": ds.get("htrd_source", "reza2kn_valley_filtered"),
        "htrd_filter_summary": ds["htrd_filter_summary"],
        "htrd_full_summary": ds.get("htrd_full_summary"),
        "bong_filter_summary": ds["bong_filter_summary"],
        "curriculum_plan": build_read_v21_plan(
            gpu_name=gpu_name,
            preset=args.preset,
            exp_id=args.exp_id,
            revision=eff_rev,
            num_global_blocks=args.num_global_blocks,
            max_total_mb=args.max_total_mb,
            dropout=args.dropout,
            sgm_label_smoothing=args.sgm_label_smoothing,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            stage3_steps=args.stage3_steps,
            stage1_warmup=args.stage1_warmup,
            stage2_warmup=args.stage2_warmup,
            stage3_warmup=args.stage3_warmup,
            stage2_htrd_prob=args.stage2_htrd_prob,
            stage2_wild_prob=args.stage2_wild_prob,
            stage3_htrd_prob=args.stage3_htrd_prob,
            stage3_wild_prob=args.stage3_wild_prob,
            ema_decay=args.ema_decay,
            swa_top_k=args.swa_top_k,
            conjunct_boost=args.conjunct_boost,
            wild_enhanced=bool(args.wild_enhanced),
            handwriting_aug=bool(args.handwriting_aug),
            view_consistency_weight=args.view_consistency_weight,
            use_full_bn_htrd=bool(args.use_full_bn_htrd),
            syn_train_cap=args.syn_train_cap,
            htrd_line_cap=args.htrd_line_cap,
            extra_prose_cap=args.extra_prose_cap,
            num_workers=args.num_workers,
            max_minutes=args.max_minutes,
            batch_size=args.batch_size,
            max_w=args.max_w,
            train_det=bool(args.train_det),
        ),
        "onnx_export": qres,
        "cpu_1t_det_512_ms": det_ms,
        "cpu_1t_rec_10lines_ms": rec10_ms,
        "cpu_1t_page_10lines_total_ms": round(det_ms + rec10_ms, 2),
        "benchmarks_fp32": bench_fp32,
        "benchmarks_int8": bench_int8,
        "tesseract_ben_baseline": bench_tess,
        "tesseract_ben_baseline_provenance": tess_note or "Measured live via tesseract-ocr-ben (--psm 7) on identical splits.",
        "delta_cer_int8_vs_fp32_printed": round(bench_int8["printed_multifont"]["cer_pct"] - bench_fp32["printed_multifont"]["cer_pct"], 2),
    }

    decision = decide_read_v21_experiment(
        payload,
        tsv_path=args.results_tsv,
        exp_id=args.exp_id,
        commit=_git_short_commit(REPO_ROOT),
        max_total_mb=float(args.max_total_mb),
        target_htrd_cer_pct=float(preset_cfg["target_htrd_cer_pct"]),
        target_wild_cer_pct=float(preset_cfg["target_wild_cer_pct"]),
        description=str(preset_cfg["description"]),
    )
    payload["read_v21_gates"] = decision["gates"]
    payload["karpathy_decision"] = decision
    write_strict_json(out_dir / "read_v1.json", payload)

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
    print(f"[read-v21] DONE decision={decision['status']} Printed={bench_int8['printed_multifont']['cer_pct']}% Wild={bench_int8['wild_camera_printed']['cer_pct']}%", flush=True)
    gc.collect()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU / zero-network pure-Python self-checks")
    p.add_argument(
        "--preset",
        choices=sorted(READ_PRESETS.keys()),
        default=None,
        help=f"Named Read frontier preset ({', '.join(sorted(READ_PRESETS.keys()))})",
    )
    p.add_argument("--exp-id", default=None)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--results-tsv", type=Path, default=DEFAULT_TSV)
    p.add_argument("--record-ledger", action="store_true")
    p.add_argument("--num-global-blocks", type=int, default=None)
    p.add_argument("--max-total-mb", type=float, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--sgm-label-smoothing", type=float, default=None)
    p.add_argument("--stage1-steps", type=int, default=None)
    p.add_argument("--stage2-steps", type=int, default=None)
    p.add_argument("--stage3-steps", type=int, default=None)
    p.add_argument("--stage1-warmup", type=int, default=None)
    p.add_argument("--stage2-warmup", type=int, default=None)
    p.add_argument("--stage3-warmup", type=int, default=None)
    p.add_argument("--stage2-htrd-prob", type=float, default=None)
    p.add_argument("--stage2-wild-prob", type=float, default=None)
    p.add_argument("--stage3-htrd-prob", type=float, default=None)
    p.add_argument("--stage3-wild-prob", type=float, default=None)
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--swa-top-k", type=int, default=None)
    p.add_argument("--conjunct-boost", type=int, default=None)
    p.add_argument("--wild-enhanced", action="store_true", default=None)
    p.add_argument("--handwriting-aug", action="store_true", default=None)
    p.add_argument("--view-consistency-weight", type=float, default=None)
    p.add_argument("--full-bn-htrd", dest="use_full_bn_htrd", action="store_true", default=None)
    p.add_argument("--no-full-bn-htrd", dest="use_full_bn_htrd", action="store_false")
    p.add_argument("--extra-prose-cap", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--max-w", type=int, default=None)
    p.add_argument("--syn-train-cap", type=int, default=None)
    p.add_argument("--htrd-line-cap", type=int, default=None)
    p.add_argument("--det-onnx", type=Path, default=None)
    p.add_argument("--init-rec-ckpt", type=Path, default=None)
    p.add_argument("--train-det", action="store_true", default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    return p


def apply_read_preset_to_args(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve optional `--preset` defaults onto parsed CLI args while honoring explicit CLI overrides."""
    preset_cfg: dict[str, Any] = {}
    if getattr(args, "preset", None):
        pkey = str(args.preset).strip()
        if pkey not in READ_PRESETS:
            raise ValueError(f"Unknown Read preset {pkey!r}; expected one of {sorted(READ_PRESETS)}")
        preset_cfg = READ_PRESETS[pkey]
    if args.exp_id is None:
        args.exp_id = str(preset_cfg.get("exp_id", EXPERIMENT_ID))
    if args.num_global_blocks is None:
        args.num_global_blocks = int(preset_cfg.get("num_global_blocks", DEFAULT_NUM_GLOBAL_BLOCKS))
    if args.max_total_mb is None:
        args.max_total_mb = float(preset_cfg.get("max_total_mb", DEFAULT_MAX_TOTAL_MB))
    if args.dropout is None:
        args.dropout = float(preset_cfg.get("dropout", 0.0))
    if args.sgm_label_smoothing is None:
        args.sgm_label_smoothing = float(preset_cfg.get("sgm_label_smoothing", 0.0))
    if args.stage1_steps is None:
        args.stage1_steps = int(preset_cfg.get("stage1_steps", DEFAULT_STAGE1_STEPS))
    if args.stage2_steps is None:
        args.stage2_steps = int(preset_cfg.get("stage2_steps", DEFAULT_STAGE2_STEPS))
    if args.stage3_steps is None:
        args.stage3_steps = int(preset_cfg.get("stage3_steps", DEFAULT_STAGE3_STEPS))
    if args.stage1_warmup is None:
        args.stage1_warmup = int(preset_cfg.get("stage1_warmup", DEFAULT_STAGE1_WARMUP))
    if args.stage2_warmup is None:
        args.stage2_warmup = int(preset_cfg.get("stage2_warmup", DEFAULT_STAGE2_WARMUP))
    if args.stage3_warmup is None:
        args.stage3_warmup = int(preset_cfg.get("stage3_warmup", DEFAULT_STAGE3_WARMUP))
    if args.stage2_htrd_prob is None:
        args.stage2_htrd_prob = float(preset_cfg.get("stage2_htrd_prob", DEFAULT_STAGE2_HTRD_PROB))
    if args.stage2_wild_prob is None:
        args.stage2_wild_prob = float(preset_cfg.get("stage2_wild_prob", DEFAULT_STAGE2_WILD_PROB))
    if args.stage3_htrd_prob is None:
        args.stage3_htrd_prob = float(preset_cfg.get("stage3_htrd_prob", DEFAULT_STAGE3_HTRD_PROB))
    if args.stage3_wild_prob is None:
        args.stage3_wild_prob = float(preset_cfg.get("stage3_wild_prob", DEFAULT_STAGE3_WILD_PROB))
    if args.ema_decay is None:
        args.ema_decay = float(preset_cfg.get("ema_decay", DEFAULT_EMA_DECAY))
    if args.swa_top_k is None:
        args.swa_top_k = int(preset_cfg.get("swa_top_k", DEFAULT_SWA_TOP_K))
    if args.conjunct_boost is None:
        args.conjunct_boost = int(preset_cfg.get("conjunct_boost", 1))
    if args.wild_enhanced is None:
        args.wild_enhanced = bool(preset_cfg.get("wild_enhanced", False))
    if args.handwriting_aug is None:
        args.handwriting_aug = bool(preset_cfg.get("handwriting_aug", False))
    if args.view_consistency_weight is None:
        args.view_consistency_weight = float(preset_cfg.get("view_consistency_weight", 0.0))
    if args.use_full_bn_htrd is None:
        args.use_full_bn_htrd = bool(preset_cfg.get("use_full_bn_htrd", False))
    if args.extra_prose_cap is None:
        args.extra_prose_cap = int(preset_cfg.get("extra_prose_cap", 0))
    if args.num_workers is None:
        args.num_workers = int(preset_cfg.get("num_workers", 1))
    if args.batch_size is None:
        args.batch_size = int(preset_cfg.get("batch_size", 32))
    if args.max_w is None:
        args.max_w = int(preset_cfg.get("max_w", 480))
    if args.train_det is None:
        args.train_det = bool(preset_cfg.get("train_det", False))
    if args.syn_train_cap is None:
        args.syn_train_cap = int(preset_cfg.get("syn_train_cap", DEFAULT_SYN_TRAIN_CAP))
    if args.htrd_line_cap is None:
        args.htrd_line_cap = int(preset_cfg.get("htrd_line_cap", DEFAULT_HTRD_LINE_CAP))
    if args.max_minutes is None:
        args.max_minutes = float(preset_cfg.get("max_minutes", 45.0))
    return args


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return apply_read_preset_to_args(build_arg_parser().parse_args(argv))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        res = run_dry_run_self_checks(tsv_path=args.results_tsv, args=args)
        print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return 0
    return run_read_v21_autoresearch(args)


if __name__ == "__main__":
    raise SystemExit(main())
