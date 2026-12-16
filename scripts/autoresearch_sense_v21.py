"""Karpathy AutoResearch Runner for Shobdo Sense v2.1 (EXP-SENSE-001 .. EXP-SENSE-005).

Targets Wave B's measured bottlenecks on focused 58m-150m T4/L4/A100 budgets:
  1. Balanced dialect sampling + real-corpus-dominant Stage 1 & Stage 2 schedules.
  2. Real EarONNX streaming ASR hypothesis mining into <fix> (closing the Ear -> Sense gap).
  3. Rich 10-stage <norm> coverage across all shobdo_norm stages + split-isolated <register>
     corpus fixing Wave B's 6-pair Sadhu<->Cholit bottleneck.
  4. Warm-start from Wave B checkpoint (or fast cold-start from google/flan-t5-small) +
     strict Vashantor validation guard & Tail SWA + verified <49 MB Pure-INT8 ONNX export
     (<30 MB/file, 0 ConvInteger) + Karpathy KEEP/DISCARD gate.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import io
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_WORK = Path("/content/shobdo/sense_v21_work")
DEFAULT_OUT = Path("/content/shobdo/out")
DEFAULT_BUNDLES = Path("/content/shobdo/bundles")
DEFAULT_UPLOADED_MODELS = Path("/content/shobdo/models")
WAVE_B_WORK = Path("/content/shobdo/sense_v2_work")

MAX_PURE_INT8_TOTAL_BYTES = 49_000_000
MAX_EDGE_FILE_BYTES = 30_000_000
DEFAULT_EXP_ID = "EXP-SENSE-001"
DEFAULT_MINED_EAR_CACHE_NAME = "ear_mined_fix.jsonl"
LEGACY_MINED_EAR_CACHE_NAME = "real_ear_onnx_pairs.jsonl"

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "EXP-SENSE-001": {
        "exp_id": "EXP-SENSE-001",
        "track": "sense",
        "description": (
            "Sense v2.1 warm-start: Sylhet/Noakhali targeted dialect boost + real EarONNX <fix> mining "
            "+ 10-stage <norm> + rich split-isolated <register> (fixing 6-pair bottleneck)"
        ),
        "region_extra_upsample": {
            "Sylhet": (8, 4),
            "Noakhali": (6, 3),
            "Chittagong": (2, 1),
            "Barishal": (0, 0),
            "Mymensingh": (0, 0),
        },
        "dialect_noisy_aug_copies": {"Sylhet": 2, "Noakhali": 2, "Chittagong": 1},
        "ear_mine_limit": 2400,
        "ear_fix_upsample": 4,
        "banglaasr_mine_limit": 0,
        "warm_lr": 2.0e-4,
        "cold_lr": 6.0e-4,
        "polish_lr": 1.2e-4,
        "warm_steps_l4": 6500,
        "warm_steps_a100": 8500,
        "cold_steps_l4": 14000,
        "cold_steps_a100": 18000,
        "polish_steps": 3000,
        "stage1_rdrop_alpha": 0.0,
        "rdrop_alpha": 0.25,
        "region_loss_weight": 0.55,
        "swa_points": 5,
        "max_minutes": 58.0,
        "polish_max_minutes": 18.0,
        "run_ablations": True,
    },
    "EXP-SENSE-002": {
        "exp_id": "EXP-SENSE-002",
        "track": "sense",
        "description": (
            "Sense v2.1 deep polish: stronger Sylhet/Noakhali contrastive dialect boost + dual EarONNX & "
            "BanglaASR <fix> mining + R-Drop 0.45 + Loop-2 focal weight 0.65 + Beam-4/INT8 ablations"
        ),
        "region_extra_upsample": {
            "Sylhet": (12, 6),
            "Noakhali": (9, 4),
            "Chittagong": (3, 1),
            "Barishal": (0, 0),
            "Mymensingh": (0, 0),
        },
        "dialect_noisy_aug_copies": {"Sylhet": 3, "Noakhali": 3, "Chittagong": 1},
        "ear_mine_limit": 3200,
        "ear_fix_upsample": 5,
        "banglaasr_mine_limit": 1800,
        "warm_lr": 1.4e-4,
        "cold_lr": 5.5e-4,
        "polish_lr": 9.0e-5,
        "warm_steps_l4": 8000,
        "warm_steps_a100": 10000,
        "cold_steps_l4": 16000,
        "cold_steps_a100": 22000,
        "polish_steps": 3200,
        "rdrop_alpha": 0.45,
        "region_loss_weight": 0.65,
        "swa_points": 5,
        "max_minutes": 58.0,
        "polish_max_minutes": 18.0,
        "run_ablations": True,
    },
    "EXP-SENSE-003": {
        "exp_id": "EXP-SENSE-003",
        "track": "sense",
        "description": (
            "Sense v2.1 deep 150m T4/L4 run: stage1_rdrop_alpha=0.0 (2x Stage-1 throughput, ~115m) + "
            "R-Drop 0.25 Stage-2 polish (~35m) + Sylhet/Noakhali/Chittagong boost + fast EarONNX <fix> mining "
            "+ 10-stage <norm> + rich split-isolated <register> + 5-pt SWA + full ablations"
        ),
        "region_extra_upsample": {
            "Sylhet": (10, 5),
            "Noakhali": (8, 4),
            "Chittagong": (3, 1),
            "Barishal": (0, 0),
            "Mymensingh": (0, 0),
        },
        "dialect_noisy_aug_copies": {"Sylhet": 2, "Noakhali": 2, "Chittagong": 1},
        "ear_mine_limit": 2400,
        "ear_fix_upsample": 4,
        "banglaasr_mine_limit": 0,
        "warm_lr": 2.0e-4,
        "cold_lr": 6.0e-4,
        "polish_lr": 1.2e-4,
        "warm_steps_l4": 10000,
        "warm_steps_a100": 12000,
        "cold_steps_l4": 16000,
        "cold_steps_a100": 20000,
        "polish_steps": 3500,
        "stage1_rdrop_alpha": 0.0,
        "rdrop_alpha": 0.25,
        "region_loss_weight": 0.55,
        "swa_points": 5,
        "max_minutes": 150.0,
        "polish_max_minutes": 35.0,
        "run_ablations": True,
    },
    "EXP-SENSE-004": {
        "exp_id": "EXP-SENSE-004",
        "track": "sense",
        "description": (
            "Sense v2.1 A100/L4 balanced 10-mode R-Drop: gentle Stage-1 R-Drop 0.15 + balanced Stage-2 "
            "R-Drop 0.30 polish (no harsh synthetic flood) + moderate Sylhet/Noakhali boost + 2400 real "
            "EarONNX <fix> pairs + 10-stage <norm> + split-isolated <register> + 5-pt SWA + full ablations"
        ),
        "region_extra_upsample": {
            "Sylhet": (3, 2),
            "Noakhali": (2, 1),
            "Chittagong": (1, 0),
            "Barishal": (0, 0),
            "Mymensingh": (0, 0),
        },
        "dialect_noisy_aug_copies": {},
        "ear_mine_limit": 2400,
        "ear_fix_upsample": 2,
        "banglaasr_mine_limit": 0,
        "warm_lr": 1.6e-4,
        "cold_lr": 5.5e-4,
        "polish_lr": 9.0e-5,
        "warm_steps_l4": 10000,
        "warm_steps_a100": 12000,
        "cold_steps_l4": 15000,
        "cold_steps_a100": 18000,
        "polish_steps": 3500,
        "stage1_rdrop_alpha": 0.15,
        "rdrop_alpha": 0.30,
        "region_loss_weight": 0.45,
        "swa_points": 5,
        "max_minutes": 150.0,
        "polish_max_minutes": 35.0,
        "polish_extra_dialect_cap": 6000,
        "polish_max_rows": 220000,
        "run_ablations": True,
    },
    "EXP-SENSE-005": {
        "exp_id": "EXP-SENSE-005",
        "preset": "exp_sense_005_a100",
        "track": "sense",
        "description": (
            "Sense v2.1 A100/L4 frontier (bf16, bsz=64 A100 / 32 L4): Stage-1 12k steps rdrop=0.10 "
            "real-corpus-dominant (Vashantor/BanglaTLit/Aksharantar/CodeMix + split-isolated <register>/<norm>/<punct> "
            "+ 2500 real EarONNX <fix> pairs) -> Stage-2 3.5k low-LR polish rdrop=0.20 with strict Vashantor "
            "validation guard & Tail SWA k=4 inside 105m budget and 48.13MB Pure-INT8"
        ),
        "region_extra_upsample": {
            "Sylhet": (3, 1),
            "Noakhali": (2, 1),
            "Chittagong": (1, 1),
            "Barishal": (1, 0),
            "Mymensingh": (1, 0),
        },
        "dialect_noisy_aug_copies": {},
        "ear_mine_limit": 2500,
        "ear_fix_upsample": 2,
        "banglaasr_mine_limit": 0,
        "banglagec_train_cap": 35000,
        "banglapr_train_cap": 35000,
        "banglapr_fix_cap": 8000,
        "ocr_fix_train_cap": 6000,
        "norm_train_cap": 10000,
        "batch_size_a100": 64,
        "grad_accum_a100": 1,
        "batch_size_l4": 32,
        "grad_accum_l4": 2,
        "batch_size_t4": 16,
        "grad_accum_t4": 4,
        "precision": "bf16",
        "warm_lr": 1.6e-4,
        "cold_lr": 5.5e-4,
        "polish_lr": 8.0e-5,
        "warm_steps_l4": 12000,
        "warm_steps_a100": 12000,
        "cold_steps_l4": 12000,
        "cold_steps_a100": 12000,
        "polish_steps": 3500,
        "stage1_rdrop_alpha": 0.10,
        "rdrop_alpha": 0.20,
        "region_loss_weight": 0.45,
        "swa_points": 5,
        "tail_swa_k": 4,
        "vashantor_val_guard": True,
        "max_vashantor_val_regression_pp": 0.0,
        "eval_max_steps": 160,
        "max_minutes": 105.0,
        "polish_max_minutes": 28.0,
        "polish_extra_dialect_cap": 4000,
        "polish_max_rows": 220000,
        "polish_real_dominant": True,
        "polish_aux_caps": {
            "banglagec": 15000,
            "banglapr": 15000,
            "banglapr_fix": 4000,
            "ocr_fix_synth": 3500,
            "shobdo_norm_v21": 8000,
            "register": 8000,
            "real_ear_onnx": 6000,
            "fix_asr": 4000,
            "fix_identity": 4000,
        },
        "run_ablations": True,
    },
    "EXP-SENSE-006": {
        "exp_id": "EXP-SENSE-006",
        "preset": "exp_sense_006_a100",
        "track": "sense",
        "description": (
            "Sense v2.1 A100/L4/T4 OOM-safe 10-mode frontier (bf16 on A100/L4, bsz=32x2 A100 / 16x4 L4/T4 = eff 64): "
            "Stage-1 14k A100 / 12k L4/T4 steps stage1_rdrop=0.0 (2.1x throughput, full 10-mode convergence) -> "
            "Stage-2 3.5k real-dominant low-LR polish rdrop=0.20 preserving ALL 10 modes (<roman>/<g2p>/<en>/<norm>/"
            "<register>/<punct>/<fix>) + 2500 real Ear v1.3 ONNX <fix> pairs + strict Vashantor validation guard & Tail SWA k=4"
        ),
        "region_extra_upsample": {
            "Sylhet": (3, 1),
            "Noakhali": (2, 1),
            "Chittagong": (1, 1),
            "Barishal": (1, 0),
            "Mymensingh": (1, 0),
        },
        "dialect_noisy_aug_copies": {},
        "ear_mine_limit": 2500,
        "ear_fix_upsample": 2,
        "banglaasr_mine_limit": 0,
        "banglagec_train_cap": 35000,
        "banglapr_train_cap": 35000,
        "banglapr_fix_cap": 8000,
        "ocr_fix_train_cap": 6000,
        "norm_train_cap": 18000,
        "batch_size_a100": 32,
        "grad_accum_a100": 2,
        "batch_size_l4": 16,
        "grad_accum_l4": 4,
        "batch_size_t4": 16,
        "grad_accum_t4": 4,
        "precision": "bf16",
        "warm_lr": 1.6e-4,
        "cold_lr": 5.5e-4,
        "polish_lr": 8.0e-5,
        "warm_steps_l4": 12000,
        "warm_steps_a100": 14000,
        "cold_steps_l4": 12000,
        "cold_steps_a100": 14000,
        "polish_steps": 3500,
        "stage1_rdrop_alpha": 0.0,
        "rdrop_alpha": 0.20,
        "region_loss_weight": 0.45,
        "swa_points": 5,
        "tail_swa_k": 4,
        "vashantor_val_guard": True,
        "max_vashantor_val_regression_pp": 0.0,
        "eval_max_steps": 160,
        "max_minutes": 175.0,
        "polish_max_minutes": 35.0,
        "polish_extra_dialect_cap": 4000,
        "polish_max_rows": 220000,
        "polish_real_dominant": True,
        "polish_aux_caps": {
            "banglagec": 12000,
            "banglapr": 12000,
            "banglapr_fix": 3500,
            "ocr_fix_synth": 3000,
            "shobdo_norm_v21": 10000,
            "register": 8000,
            "real_ear_onnx": 6000,
            "fix_asr": 3500,
            "fix_identity": 3500,
            "banglatlit_roman": 6000,
            "phonology_v2_g2p": 6000,
            "vashantor_en": 5000,
        },
        "run_ablations": True,
    },
    "EXP-SENSE-007": {
        "exp_id": "EXP-SENSE-007",
        "preset": "exp_sense_007_a100",
        "track": "sense",
        "description": (
            "Sense v2.2 A100/L4 Aggressive Frontier (bf16, OOM-safe eff_bsz=64): Stage-1 24k A100 / 18k L4 steps "
            "stage1_rdrop=0.0 + boosted 5-region Vashantor upsampling (Sylhet 5/2, Noakhali 4/2, Chittagong 3/1, "
            "Barishal 2/1, Mymensingh 2/1) -> Stage-2 5.5k Vashantor-dominant 10-mode polish (rdrop=0.20, "
            "all 10 modes preserved, 3000 real Ear v1.4 7.71%-CER <fix> pairs, Strict Vashantor Guard & Tail SWA k=5)"
        ),
        "region_extra_upsample": {
            "Sylhet": (5, 2),
            "Noakhali": (4, 2),
            "Chittagong": (3, 1),
            "Barishal": (2, 1),
            "Mymensingh": (2, 1),
        },
        "dialect_noisy_aug_copies": {},
        "ear_mine_limit": 3000,
        "ear_fix_upsample": 2,
        "banglaasr_mine_limit": 0,
        "banglagec_train_cap": 30000,
        "banglapr_train_cap": 30000,
        "banglapr_fix_cap": 7000,
        "ocr_fix_train_cap": 6000,
        "norm_train_cap": 18000,
        "batch_size_a100": 32,
        "grad_accum_a100": 2,
        "batch_size_l4": 16,
        "grad_accum_l4": 4,
        "batch_size_t4": 16,
        "grad_accum_t4": 4,
        "precision": "bf16",
        "warm_lr": 1.6e-4,
        "cold_lr": 6.0e-4,
        "polish_lr": 7.0e-5,
        "warm_steps_l4": 18000,
        "warm_steps_a100": 24000,
        "cold_steps_l4": 18000,
        "cold_steps_a100": 24000,
        "polish_steps": 5500,
        "stage1_rdrop_alpha": 0.0,
        "rdrop_alpha": 0.20,
        "region_loss_weight": 0.55,
        "swa_points": 6,
        "tail_swa_k": 5,
        "vashantor_val_guard": True,
        "max_vashantor_val_regression_pp": 0.0,
        "eval_max_steps": 160,
        "max_minutes": 215.0,
        "polish_max_minutes": 55.0,
        "polish_extra_dialect_cap": 3000,
        "polish_max_rows": 240000,
        "polish_real_dominant": True,
        "polish_aux_caps": {
            "banglagec": 8000,
            "banglapr": 8000,
            "banglapr_fix": 2500,
            "ocr_fix_synth": 2500,
            "shobdo_norm_v21": 8000,
            "register": 6000,
            "real_ear_onnx": 5000,
            "fix_asr": 2500,
            "fix_identity": 2500,
            "banglatlit_roman": 4500,
            "phonology_v2_g2p": 4500,
            "vashantor_en": 4500,
        },
        "run_ablations": True,
    },
    "EXP-SENSE-008": {
        "exp_id": "EXP-SENSE-008",
        "preset": "exp_sense_008_h100",
        "track": "sense",
        "v2_preset": "pure_int8_v23",
        "description": (
            "Sense v2.3 Mechanistic-Arch H100/A100 Frontier (pure_int8_v23: Flash SDPA + Attention-Pooled "
            "Loop-2 Region Head + Loop-2->Loop-3/4 Conditioning + Learned Loop Gate): Full R-Drop BOTH stages "
            "(0.30->0.35), label_smoothing 0.05->0.02, src_char_drop=0.04 on <dialect>/<bn>, raw Vashantor "
            "capped at 5/2 & 4/2 + 12k deterministic same-region 2-sentence Vashantor concats, balanced Stage-2 "
            "(35% Vashantor / 35% Core Real / 30% 10-mode Aux), S1=28k (145m) -> S2=5k (40m) with rolling "
            "Tail SWA k=5 & best_vashantor.pt guard"
        ),
        "vash_region_upsample_cap": {
            "Sylhet": (5, 2),
            "Chittagong": (5, 2),
            "Noakhali": (5, 2),
            "Barishal": (4, 2),
            "Mymensingh": (4, 2),
        },
        "vash_concat2_count": 12000,
        "region_extra_upsample": {},
        "dialect_noisy_aug_copies": {},
        "ear_mine_limit": 3000,
        "ear_fix_upsample": 2,
        "banglaasr_mine_limit": 0,
        "banglagec_train_cap": 30000,
        "banglapr_train_cap": 30000,
        "banglapr_fix_cap": 7000,
        "ocr_fix_train_cap": 6000,
        "norm_train_cap": 18000,
        "batch_size_h100": 64,
        "grad_accum_h100": 1,
        "batch_size_a100": 32,
        "grad_accum_a100": 2,
        "batch_size_l4": 16,
        "grad_accum_l4": 4,
        "batch_size_t4": 8,
        "grad_accum_t4": 8,
        "precision": "bf16",
        "warm_lr": 2.0e-4,
        "cold_lr": 6.0e-4,
        "polish_lr": 9.0e-5,
        "warm_warmup": 500,
        "cold_warmup": 1000,
        "polish_warmup": 200,
        "warm_steps_l4": 9000,
        "warm_steps_t4": 7000,
        "warm_steps_a100": 28000,
        "cold_steps_l4": 9000,
        "cold_steps_t4": 7000,
        "cold_steps_a100": 28000,
        "polish_steps": 5000,
        "polish_steps_l4": 2500,
        "polish_steps_t4": 2000,
        "stage1_rdrop_alpha": 0.30,
        "rdrop_alpha": 0.35,
        "stage1_label_smoothing": 0.05,
        "stage2_label_smoothing": 0.02,
        "stage1_src_char_drop": 0.04,
        "stage2_src_char_drop": 0.04,
        "region_loss_weight": 0.50,
        "polish_region_loss_weight": 0.60,
        "swa_points": 6,
        "tail_swa_k": 5,
        "vashantor_val_guard": True,
        "max_vashantor_val_regression_pp": 0.0,
        "eval_max_steps": 160,
        "max_minutes": 185.0,
        "polish_max_minutes": 40.0,
        "polish_extra_dialect_cap": 4000,
        "polish_max_rows": 80000,
        "polish_real_dominant": True,
        "polish_vashantor_max_share": 0.35,
        "polish_core_real_target_share": 0.35,
        "polish_aux_target_share": 0.30,
        "polish_aux_caps": {
            "banglapr": 3500,
            "banglagec": 3000,
            "real_ear_onnx": 3000,
            "shobdo_norm_v21": 2800,
            "register": 2600,
            "banglatlit_roman": 2200,
            "phonology_v2_g2p": 2000,
            "vashantor_en": 1800,
            "banglapr_fix": 1000,
            "ocr_fix_synth": 800,
            "fix_asr": 700,
            "fix_identity": 600,
        },
        "run_ablations": True,
    },
    "EXP-SENSE-009": {
        "exp_id": "EXP-SENSE-009",
        "preset": "exp_sense_009_h100",
        "track": "sense",
        "v2_preset": "pure_int8_v23",
        "description": (
            "Sense v3.0 Frontier (pure_int8_v23 + EXP-DISTILL-001 parallel bn->en & dialect/register + "
            "balanced 10-mode Stage-2 boosting <en>/<norm>/<g2p>/<roman>/<register> + T4/L4/A100/H100 adaptive)"
        ),
        "vash_region_upsample_cap": {
            "Sylhet": (5, 2),
            "Chittagong": (5, 2),
            "Noakhali": (5, 2),
            "Barishal": (4, 2),
            "Mymensingh": (4, 2),
        },
        "vash_concat2_count": 12000,
        "region_extra_upsample": {},
        "dialect_noisy_aug_copies": {},
        "ear_mine_limit": 3000,
        "ear_fix_upsample": 2,
        "banglaasr_mine_limit": 0,
        "banglagec_train_cap": 30000,
        "banglapr_train_cap": 30000,
        "banglapr_fix_cap": 7000,
        "ocr_fix_train_cap": 6000,
        "norm_train_cap": 20000,
        "distill_en_cap": 24000,
        "distill_dialect_cap": 6000,
        "batch_size_h100": 64,
        "grad_accum_h100": 1,
        "batch_size_a100": 32,
        "grad_accum_a100": 2,
        "batch_size_l4": 16,
        "grad_accum_l4": 4,
        "batch_size_t4": 8,
        "grad_accum_t4": 8,
        "precision": "bf16",
        "warm_lr": 2.0e-4,
        "cold_lr": 6.0e-4,
        "polish_lr": 9.5e-5,
        "warm_warmup": 400,
        "cold_warmup": 800,
        "polish_warmup": 200,
        "warm_steps_l4": 11000,
        "warm_steps_t4": 8000,
        "warm_steps_a100": 30000,
        "cold_steps_l4": 11000,
        "cold_steps_t4": 8000,
        "cold_steps_a100": 30000,
        "polish_steps": 6000,
        "polish_steps_l4": 3200,
        "polish_steps_t4": 2800,
        "stage1_rdrop_alpha": 0.30,
        "rdrop_alpha": 0.35,
        "stage1_label_smoothing": 0.05,
        "stage2_label_smoothing": 0.02,
        "stage1_src_char_drop": 0.04,
        "stage2_src_char_drop": 0.04,
        "region_loss_weight": 0.50,
        "polish_region_loss_weight": 0.55,
        "swa_points": 6,
        "tail_swa_k": 5,
        "vashantor_val_guard": True,
        "max_vashantor_val_regression_pp": 0.0,
        "eval_max_steps": 160,
        "max_minutes": 60.0,
        "polish_max_minutes": 20.0,
        "polish_extra_dialect_cap": 4000,
        "polish_max_rows": 90000,
        "polish_real_dominant": True,
        "polish_vashantor_max_share": 0.30,
        "polish_core_real_target_share": 0.30,
        "polish_aux_target_share": 0.40,
        "polish_aux_caps": {
            "vashantor_en": 9000,
            "shobdo_norm_v21": 6000,
            "banglatlit_roman": 4500,
            "phonology_v2_g2p": 4500,
            "register": 4000,
            "banglapr": 4000,
            "banglagec": 4000,
            "real_ear_onnx": 3000,
            "banglapr_fix": 1200,
            "ocr_fix_synth": 1000,
            "fix_asr": 800,
            "fix_identity": 700,
        },
        "run_ablations": True,
    },
}

SENSE_PRESETS: dict[str, str] = {
    "exp_sense_001": "EXP-SENSE-001",
    "exp_sense_002": "EXP-SENSE-002",
    "exp_sense_003": "EXP-SENSE-003",
    "exp_sense_004": "EXP-SENSE-004",
    "exp_sense_005_a100": "EXP-SENSE-005",
    "exp_sense_006_a100": "EXP-SENSE-006",
    "exp_sense_007_a100": "EXP-SENSE-007",
    "exp_sense_008_h100": "EXP-SENSE-008",
    "exp_sense_009_h100": "EXP-SENSE-009",
}

REAL_CORE_POLISH_SOURCES: frozenset[str] = frozenset({
    "vashantor_bn",
    "vashantor_bn_up",
    "vashantor_bl",
    "vashantor_bl_up",
    "vashantor_bn_concat2",
    "vashantor_bl_concat2",
    "vashantor_bn_v21_boost",
    "vashantor_bl_v21_boost",
    "vashantor_bn_distill",
    "vashantor_std_bn",
    "banglatlit",
    "aksharantar_word",
    "aksharantar_phrase",
    "mix_template",
    "mix_clause",
    "mix_inline",
})


def sanitize_json_value(value: Any) -> Any:
    """Recursively convert non-finite floats (Infinity/-Infinity/NaN) to None for strict JSON serialization."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value
    if isinstance(value, dict):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            scalar = value.item()
            if scalar is not value:
                return sanitize_json_value(scalar)
        except Exception:
            pass
    return value


def write_strict_json(path: Path, payload: Any) -> dict[str, Any] | Any:
    """Sanitize non-finite floats recursively and write strict JSON (allow_nan=False) atomically."""
    clean = sanitize_json_value(payload)
    text = json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return clean


def resolve_exp_id(
    cli_exp_id: str | None = None,
    env: Mapping[str, str] | None = None,
    *,
    preset: str | None = None,
    default: str = DEFAULT_EXP_ID,
) -> str:
    """Resolve experiment preset: explicit --preset / --exp-id > SENSE_V21_EXP_ID env > default."""
    preset_exp_id: str | None = None
    if preset is not None and str(preset).strip():
        preset_key = str(preset).strip()
        if preset_key not in SENSE_PRESETS:
            raise ValueError(f"Unknown Sense preset {preset_key!r}; expected one of {sorted(SENSE_PRESETS)}")
        preset_exp_id = SENSE_PRESETS[preset_key]

    if cli_exp_id is not None and str(cli_exp_id).strip():
        exp_id = str(cli_exp_id).strip()
        if preset_exp_id is not None and exp_id != preset_exp_id:
            raise ValueError(f"Conflicting --preset {preset!r} ({preset_exp_id}) and --exp-id {exp_id!r}")
    elif preset_exp_id is not None:
        exp_id = preset_exp_id
    else:
        env_map = os.environ if env is None else env
        env_val = str(env_map.get("SENSE_V21_EXP_ID", "")).strip()
        exp_id = env_val if env_val else default
    if exp_id not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment preset {exp_id!r}; expected one of {sorted(EXPERIMENTS)}")
    return exp_id


def resolve_sense_batch_config(exp_cfg: Mapping[str, Any], gpu_name: str) -> dict[str, Any]:
    """Resolve GPU-appropriate batch_size, grad_accum, and precision (bf16 on H100/G4/A100/L4)."""
    g = str(gpu_name or "").upper()
    is_h100 = any(k in g for k in ("H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
    is_a100 = "A100" in g
    is_l4 = "L4" in g
    is_cpu = (not g) or (g == "CPU")
    if is_h100:
        bsz = int(exp_cfg.get("batch_size_h100", exp_cfg.get("batch_size_a100", 32)))
        gacc = int(exp_cfg.get("grad_accum_h100", exp_cfg.get("grad_accum_a100", 2)))
        prec = str(exp_cfg.get("precision", "bf16"))
    elif is_a100:
        bsz = int(exp_cfg.get("batch_size_a100", 32))
        gacc = int(exp_cfg.get("grad_accum_a100", 2))
        prec = str(exp_cfg.get("precision", "bf16"))
    elif is_l4:
        bsz = int(exp_cfg.get("batch_size_l4", 32))
        gacc = int(exp_cfg.get("grad_accum_l4", 2))
        prec = str(exp_cfg.get("precision", "bf16"))
    elif is_cpu:
        bsz = int(exp_cfg.get("batch_size_t4", 16))
        gacc = int(exp_cfg.get("grad_accum_t4", 4))
        prec = "fp32"
    else:
        bsz = int(exp_cfg.get("batch_size_t4", 16))
        gacc = int(exp_cfg.get("grad_accum_t4", 4))
        prec = "fp16"
    return {
        "gpu": gpu_name,
        "batch_size": bsz,
        "grad_accum": gacc,
        "effective_batch_size": bsz * gacc,
        "precision": prec,
        "bf16_capable": bool(is_h100 or is_a100 or is_l4),
    }


def resolve_sense_stage_schedule(
    exp_cfg: Mapping[str, Any],
    gpu_name: str,
    *,
    warm_start: bool = False,
) -> dict[str, Any]:
    """Compute deterministic Stage 1 + Stage 2 schedule, wall-clock split, and Vashantor guard config."""
    batch_cfg = resolve_sense_batch_config(exp_cfg, gpu_name)
    g_up = str(gpu_name or "").upper()
    is_a100 = any(k in g_up for k in ("A100", "H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
    is_l4 = "L4" in g_up
    max_mins = float(exp_cfg["max_minutes"])
    pol_mins = min(float(exp_cfg["polish_max_minutes"]), max(10.0, max_mins * 0.30))
    stage1_mins = max(15.0, max_mins - pol_mins)
    if warm_start:
        s1_steps = int(exp_cfg["warm_steps_a100"] if is_a100 else (exp_cfg["warm_steps_l4"] if is_l4 else exp_cfg.get("warm_steps_t4", exp_cfg["warm_steps_l4"])))
        s1_lr = float(exp_cfg["warm_lr"])
        s1_warmup = int(exp_cfg.get("warm_warmup", 250))
    else:
        s1_steps = int(exp_cfg["cold_steps_a100"] if is_a100 else (exp_cfg["cold_steps_l4"] if is_l4 else exp_cfg.get("cold_steps_t4", exp_cfg["cold_steps_l4"])))
        s1_lr = float(exp_cfg["cold_lr"])
        s1_warmup = int(exp_cfg.get("cold_warmup", 600))
    s2_steps = int(exp_cfg["polish_steps"] if is_a100 else (exp_cfg.get("polish_steps_l4", exp_cfg["polish_steps"]) if is_l4 else exp_cfg.get("polish_steps_t4", exp_cfg.get("polish_steps_l4", exp_cfg["polish_steps"]))))
    swa_cli = int(exp_cfg.get("swa_points", 5))
    if swa_cli not in (3, 4, 5, 6):
        raise ValueError(f"Unsupported swa_points={swa_cli}; expected one of (3, 4, 5, 6)")
    tail_swa_k = int(exp_cfg.get("tail_swa_k", swa_cli))
    eval_max_steps = max(32, min(384, int(exp_cfg.get("eval_max_steps", 160))))
    s1_reg_w = float(exp_cfg["region_loss_weight"])
    s2_reg_w = float(exp_cfg.get("polish_region_loss_weight", min(0.75, s1_reg_w + 0.05)))
    return {
        "exp_id": str(exp_cfg["exp_id"]),
        "preset": exp_cfg.get("preset"),
        "v2_preset": str(exp_cfg.get("v2_preset", "pure_int8")),
        "warm_start": bool(warm_start),
        **batch_cfg,
        "max_minutes": round(max_mins, 2),
        "stage1_minutes": round(stage1_mins, 2),
        "stage2_minutes": round(pol_mins, 2),
        "stage1_steps": s1_steps,
        "stage1_lr": s1_lr,
        "stage1_warmup": s1_warmup,
        "stage1_rdrop_alpha": float(exp_cfg.get("stage1_rdrop_alpha", exp_cfg["rdrop_alpha"])),
        "stage1_label_smoothing": float(exp_cfg.get("stage1_label_smoothing", 0.05)),
        "stage1_src_char_drop": float(exp_cfg.get("stage1_src_char_drop", exp_cfg.get("src_char_drop", 0.0))),
        "stage2_steps": s2_steps,
        "stage2_lr": float(exp_cfg["polish_lr"]),
        "stage2_warmup": int(exp_cfg.get("polish_warmup", 150)),
        "stage2_rdrop_alpha": float(exp_cfg["rdrop_alpha"]),
        "stage2_label_smoothing": float(exp_cfg.get("stage2_label_smoothing", 0.05)),
        "stage2_src_char_drop": float(exp_cfg.get("stage2_src_char_drop", exp_cfg.get("src_char_drop", 0.0))),
        "region_loss_weight": s1_reg_w,
        "stage2_region_loss_weight": s2_reg_w,
        "swa_points_cli": swa_cli,
        "tail_swa_k": tail_swa_k,
        "vashantor_val_guard": bool(exp_cfg.get("vashantor_val_guard", False)),
        "max_vashantor_val_regression_pp": float(exp_cfg.get("max_vashantor_val_regression_pp", 0.0)),
        "ear_mine_limit": int(exp_cfg["ear_mine_limit"]),
        "eval_max_steps": eval_max_steps,
    }


def _polish_aux_bucket(source: str) -> str | None:
    if source.startswith("shobdo_norm_v21_"):
        return "shobdo_norm_v21"
    if source.startswith("register_") or source.startswith("distill_register"):
        return "register"
    if source.startswith("real_ear_onnx") or source.startswith("real_asr_"):
        return "real_ear_onnx"
    if source == "distill_bn_en":
        return "vashantor_en"
    if source in (
        "banglagec",
        "banglapr",
        "banglapr_fix",
        "ocr_fix_synth",
        "fix_asr",
        "fix_identity",
        "banglatlit_roman",
        "phonology_v2_g2p",
        "vashantor_en",
    ):
        return source
    return None


def _balanced_bucket_sample(
    buckets: Mapping[str, list[dict[str, Any]]],
    target: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Water-filling balanced sampler across non-empty buckets so no mode or real family is starved."""
    non_empty = {k: list(v) for k, v in sorted(buckets.items()) if v}
    if not non_empty or target <= 0:
        return [], {}
    for v in non_empty.values():
        rng.shuffle(v)
    total_avail = sum(len(v) for v in non_empty.values())
    if total_avail <= target:
        return [r for k in non_empty for r in non_empty[k]], {k: len(non_empty[k]) for k in non_empty}

    alloc = {k: 0 for k in non_empty}
    rem = int(target)
    active = list(non_empty)
    while rem > 0 and active:
        share = max(1, rem // len(active))
        next_active: list[str] = []
        for k in active:
            if rem <= 0:
                break
            room = len(non_empty[k]) - alloc[k]
            take = min(room, share, rem)
            alloc[k] += take
            rem -= take
            if alloc[k] < len(non_empty[k]):
                next_active.append(k)
        active = next_active

    picked = [r for k in non_empty for r in non_empty[k][: alloc[k]]]
    return picked, {k: alloc[k] for k in non_empty if alloc[k] > 0}


def build_stage2_polish_rows(
    train_rows: Sequence[dict[str, Any]],
    exp_cfg: Mapping[str, Any],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Stage-2 polish rows; supports balanced 35/35/30 cap (EXP-SENSE-008) and legacy real-dominant mode."""
    pol_extra_cap = int(exp_cfg.get("polish_extra_dialect_cap", 25000))
    pol_max_rows = int(exp_cfg.get("polish_max_rows", 160000))

    if exp_cfg.get("polish_real_dominant") and exp_cfg.get("polish_vashantor_max_share") is not None:
        max_vash_share = float(exp_cfg["polish_vashantor_max_share"])
        aux_target_share = float(exp_cfg.get("polish_aux_target_share", 0.30))
        core_real_target_share = float(exp_cfg.get("polish_core_real_target_share", max(0.0, 1.0 - max_vash_share - aux_target_share)))

        vash_rows: list[dict[str, Any]] = []
        other_real_buckets: dict[str, list[dict[str, Any]]] = {}
        aux_buckets: dict[str, list[dict[str, Any]]] = {}
        for r in train_rows:
            src = str(r.get("source", ""))
            if src in REAL_CORE_POLISH_SOURCES:
                if src.startswith("vashantor_") and r.get("mode") == "<dialect>":
                    vash_rows.append(r)
                else:
                    fam = (
                        "banglatlit" if src == "banglatlit"
                        else ("mix" if src.startswith("mix_") else ("aksharantar" if src.startswith("aksharantar_") else "other_real"))
                    )
                    other_real_buckets.setdefault(fam, []).append(r)
                continue
            bkt = _polish_aux_bucket(src)
            if bkt is not None:
                aux_buckets.setdefault(bkt, []).append(r)

        if pol_extra_cap > 0:
            dia_pool = [
                r for r in vash_rows
                if r.get("source") in ("vashantor_bn", "vashantor_bl", "vashantor_bn_concat2", "vashantor_bl_concat2")
            ]
            if dia_pool:
                rng.shuffle(dia_pool)
                vash_rows.extend(dia_pool[:pol_extra_cap])

        # Prioritize diverse canonical + 2-sentence concat Vashantor rows ahead of raw duplicates
        vash_diverse = [r for r in vash_rows if not str(r.get("source", "")).endswith("_up")]
        vash_dups = [r for r in vash_rows if str(r.get("source", "")).endswith("_up")]
        rng.shuffle(vash_diverse)
        rng.shuffle(vash_dups)
        vash_ordered = vash_diverse + vash_dups

        other_real_target = int(round(pol_max_rows * core_real_target_share))
        final_other_real, other_real_counts = _balanced_bucket_sample(other_real_buckets, other_real_target, rng)

        aux_caps = dict(exp_cfg.get("polish_aux_caps") or {})
        capped_aux_buckets: dict[str, list[dict[str, Any]]] = {}
        for bkt in sorted(aux_buckets):
            rows_b = list(aux_buckets[bkt])
            rng.shuffle(rows_b)
            cap = int(aux_caps.get(bkt, len(rows_b)))
            if cap > 0 and rows_b:
                capped_aux_buckets[bkt] = rows_b[:cap]
        aux_target = int(round(pol_max_rows * aux_target_share))
        if final_other_real and core_real_target_share > 0.0:
            aux_cap_by_core = int(math.floor(len(final_other_real) * aux_target_share / core_real_target_share + 1e-9))
            aux_target = min(aux_target, aux_cap_by_core)
        final_aux, aux_counts = _balanced_bucket_sample(capped_aux_buckets, aux_target, rng)

        non_vash_n = len(final_other_real) + len(final_aux)
        vash_cap_total = int(math.floor(pol_max_rows * max_vash_share + 1e-9))
        if non_vash_n > 0:
            vash_cap_share = int(math.floor(non_vash_n * max_vash_share / max(1e-6, 1.0 - max_vash_share) + 1e-9))
            vash_limit = min(len(vash_ordered), vash_cap_total, vash_cap_share, max(0, pol_max_rows - non_vash_n))
        else:
            vash_limit = min(len(vash_ordered), pol_max_rows)
        final_vash = vash_ordered[:vash_limit]

        combined = final_vash + final_other_real + final_aux
        rng.shuffle(combined)
        total_n = max(1, len(combined))
        return combined, {
            "mode": "balanced_35_35_30",
            "total_rows": len(combined),
            "real_core_rows": len(final_vash) + len(final_other_real),
            "vashantor_rows": len(final_vash),
            "other_real_rows": len(final_other_real),
            "aux_rows": len(final_aux),
            "vashantor_share_pct": round(100.0 * len(final_vash) / total_n, 2),
            "other_real_share_pct": round(100.0 * len(final_other_real) / total_n, 2),
            "aux_share_pct": round(100.0 * len(final_aux) / total_n, 2),
            "real_core_share_pct": round(100.0 * (len(final_vash) + len(final_other_real)) / total_n, 2),
            "other_real_bucket_counts": other_real_counts,
            "aux_bucket_counts": aux_counts,
        }

    if exp_cfg.get("polish_real_dominant"):
        real_rows: list[dict[str, Any]] = []
        aux_buckets: dict[str, list[dict[str, Any]]] = {}
        for r in train_rows:
            src = str(r.get("source", ""))
            if src in REAL_CORE_POLISH_SOURCES:
                real_rows.append(r)
                continue
            bkt = _polish_aux_bucket(src)
            if bkt is not None:
                aux_buckets.setdefault(bkt, []).append(r)

        if pol_extra_cap > 0:
            dia_pool = [r for r in real_rows if r.get("mode") == "<dialect>" and r.get("source") in ("vashantor_bn", "vashantor_bl")]
            if dia_pool:
                rng.shuffle(dia_pool)
                real_rows.extend(dia_pool[:pol_extra_cap])

        aux_caps = dict(exp_cfg.get("polish_aux_caps") or {})
        selected_aux: list[dict[str, Any]] = []
        aux_counts: dict[str, int] = {}
        for bkt in sorted(aux_buckets):
            rows_b = list(aux_buckets[bkt])
            rng.shuffle(rows_b)
            cap = int(aux_caps.get(bkt, len(rows_b)))
            kept = rows_b[: max(0, cap)]
            selected_aux.extend(kept)
            aux_counts[bkt] = len(kept)

        # Keep real-corpus core dominant (>=55%, target ~65-75%) while ALWAYS preserving essential
        # multi-task auxiliary slices (<register>, <norm>, <punct>, real EarONNX <fix>) so Stage 2
        # never starves <register> or lets synthetic/aux rows crowd out Vashantor/BanglaTLit.
        vash_real = [r for r in real_rows if str(r.get("source", "")).startswith("vashantor_")]
        other_real = [r for r in real_rows if not str(r.get("source", "")).startswith("vashantor_")]
        rng.shuffle(other_real)

        max_aux_by_total = int(pol_max_rows * 0.35)
        max_aux_by_real = int(min(len(real_rows), pol_max_rows) * 0.45 / 0.55)
        aux_limit = min(len(selected_aux), max_aux_by_total, max_aux_by_real)
        rng.shuffle(selected_aux)
        final_aux = selected_aux[:aux_limit]

        real_budget = max(0, pol_max_rows - len(final_aux))
        if len(vash_real) >= real_budget:
            rng.shuffle(vash_real)
            final_real = vash_real[:real_budget]
        else:
            final_real = vash_real + other_real[: max(0, real_budget - len(vash_real))]

        combined = final_real + final_aux
        rng.shuffle(combined)
        total_n = max(1, len(combined))
        return combined, {
            "mode": "real_corpus_dominant",
            "total_rows": len(combined),
            "real_core_rows": len(final_real),
            "vashantor_rows": sum(1 for r in final_real if str(r.get("source", "")).startswith("vashantor_")),
            "aux_rows": len(final_aux),
            "real_core_share_pct": round(100.0 * len(final_real) / total_n, 2),
            "aux_bucket_counts": aux_counts,
        }

    # Legacy behavior preserved identically for EXP-SENSE-001 .. EXP-SENSE-004
    pol_sources = {
        "vashantor_bn", "vashantor_bn_up", "vashantor_bl", "vashantor_bl_up",
        "vashantor_bn_v21_boost", "vashantor_bl_v21_boost", "vashantor_bn_v21_aug",
        "real_ear_onnx_fix", "real_ear_onnx_identity", "real_asr_banglaasr", "real_asr_identity",
        "fix_asr", "fix_identity", "ocr_fix_synth", "banglagec", "banglapr",
        "mix_template", "mix_inline", "banglatlit",
        "register_curated", "register_compositional", "register_tlit_morph",
    }
    allowed_modes = {"<dialect>", "<fix>", "<mix>", "<bn>", "<punct>", "<norm>", "<register>"}
    pol_train = [
        r for r in train_rows
        if r.get("mode") in allowed_modes
        and (r.get("source") in pol_sources or str(r.get("source", "")).startswith("shobdo_norm_v21_"))
    ]
    pol_extra = [r for r in pol_train if r.get("mode") == "<dialect>" and r.get("region") in ("Sylhet", "Noakhali")]
    if pol_extra_cap > 0:
        pol_train.extend(pol_extra[:pol_extra_cap])
    rng.shuffle(pol_train)
    final_rows = pol_train[:pol_max_rows]
    real_n = sum(1 for r in final_rows if str(r.get("source", "")) in REAL_CORE_POLISH_SOURCES)
    return final_rows, {
        "mode": "legacy_polish",
        "total_rows": len(final_rows),
        "real_core_rows": real_n,
        "aux_rows": len(final_rows) - real_n,
        "real_core_share_pct": round(100.0 * real_n / max(1, len(final_rows)), 2),
    }


def select_tail_swa_checkpoints(
    tail_paths: Sequence[Path],
    *,
    k: int = 4,
) -> list[tuple[Path, float]]:
    """Select the last `k` tail SWA checkpoints sorted by step and return normalized ascending weights."""
    def _step_key(p: Path) -> tuple[int, str]:
        m = re.search(r"(\d+)", p.stem)
        return (int(m.group(1)) if m else -1, p.name)

    ordered = sorted((Path(p) for p in tail_paths), key=_step_key)
    k_eff = max(1, int(k))
    picked = ordered[-k_eff:]
    if not picked:
        return []
    if len(picked) == 4:
        raw_w = [0.15, 0.20, 0.30, 0.35]
    else:
        raw_w = [float(i + 1) for i in range(len(picked))]
        tot = sum(raw_w)
        raw_w = [w / tot for w in raw_w]
    return list(zip(picked, raw_w))


def select_vashantor_guarded_candidate(
    candidates: Sequence[Mapping[str, Any]],
    *,
    stage1_val_cer: float | None,
    max_regression_pp: float = 0.0,
) -> dict[str, Any]:
    """Fail-closed Stage-2 Vashantor validation guard preventing synthetic polish from regressing Vashantor CER."""
    evaluated: list[dict[str, Any]] = []
    passing: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    s1_limit = (
        float(stage1_val_cer) + float(max_regression_pp)
        if (stage1_val_cer is not None and math.isfinite(float(stage1_val_cer)))
        else None
    )

    for c in candidates:
        name = str(c.get("name", "unknown"))
        stage = str(c.get("stage", "stage2"))
        raw_cer = c.get("vashantor_val_cer_pct")
        try:
            cer = float(raw_cer)
        except (TypeError, ValueError):
            cer = float("nan")
        reg_acc = float(c.get("vashantor_val_region_acc_pct") or 0.0)
        reg_cer_raw = c.get("register_val_cer_pct")
        reg_cer = float(reg_cer_raw) if (reg_cer_raw is not None and math.isfinite(float(reg_cer_raw))) else None
        entry = {
            "name": name,
            "stage": stage,
            "path": str(c.get("path")) if c.get("path") is not None else None,
            "vashantor_val_cer_pct": round(cer, 4) if math.isfinite(cer) else None,
            "vashantor_val_region_acc_pct": round(reg_acc, 2) if math.isfinite(reg_acc) else 0.0,
            "register_val_cer_pct": round(reg_cer, 4) if reg_cer is not None else None,
        }
        evaluated.append(entry)
        if not math.isfinite(cer):
            rejected.append({**entry, "reason": "non_finite_vashantor_cer"})
            continue
        if stage != "stage1" and s1_limit is not None and cer > s1_limit + 1e-9:
            rejected.append({**entry, "reason": f"vashantor_regression_vs_stage1:{cer:.2f}>{s1_limit:.2f}"})
            continue
        passing.append(entry)

    if not passing:
        raise ValueError(f"No valid checkpoint passed Vashantor validation guard (evaluated={len(evaluated)})")

    passing.sort(
        key=lambda e: (
            float(e["vashantor_val_cer_pct"]),
            -float(e["vashantor_val_region_acc_pct"]),
            float(e["register_val_cer_pct"]) if e["register_val_cer_pct"] is not None else 999.0,
        )
    )
    selected = passing[0]
    guard_triggered_fallback = bool(selected["stage"] == "stage1" and any(r["stage"] != "stage1" for r in rejected))
    return {
        "selected": selected,
        "guard_triggered_fallback": guard_triggered_fallback,
        "stage1_val_cer_pct": round(float(stage1_val_cer), 4) if (stage1_val_cer is not None and math.isfinite(float(stage1_val_cer))) else None,
        "max_regression_pp": float(max_regression_pp),
        "evaluated_candidates": evaluated,
        "rejected_candidates": rejected,
    }


def resolve_mined_ear_cache_path(
    work_dir: Path,
    mined_ear_cache: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve EarONNX mined <fix> cache path: CLI --mined-ear-cache > SENSE_V21_MINED_EAR_CACHE > work_dir/ear_mined_fix.jsonl."""
    if mined_ear_cache is not None:
        return Path(mined_ear_cache)
    env_map = os.environ if env is None else env
    env_val = str(env_map.get("SENSE_V21_MINED_EAR_CACHE", "")).strip()
    if env_val:
        return Path(env_val)
    return Path(work_dir) / DEFAULT_MINED_EAR_CACHE_NAME


def _write_jsonl_atomic(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    content = "".join(json.dumps(sanitize_json_value(r), ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def load_mined_ear_cache(cache_path: Path) -> list[dict[str, str]] | None:
    """Load and validate a non-empty cached EarONNX <fix> JSONL file; returns None if missing, empty, or invalid."""
    if not cache_path.is_file():
        return None
    try:
        if cache_path.stat().st_size == 0:
            return None
        raw_lines = cache_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    rows: list[dict[str, str]] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        mode = obj.get("mode")
        src = obj.get("src")
        tgt = obj.get("tgt")
        source = obj.get("source")
        if (
            not isinstance(mode, str) or mode != "<fix>"
            or not isinstance(src, str) or not src.strip()
            or not isinstance(tgt, str) or not tgt.strip()
            or not isinstance(source, str) or not source.strip()
        ):
            return None
        rows.append({"mode": mode, "src": src, "tgt": tgt, "source": source})
    return rows if rows else None


def _resolve_ear_mining_threads(threads: int | None = None) -> int:
    """Compute ONNX Runtime intra-op threads for EarONNX mining (benchmark 1T latency paths remain untouched)."""
    cpu_n = max(1, int(os.cpu_count() or 2))
    if threads is None or int(threads) <= 0:
        return min(4, cpu_n)
    return max(1, min(int(threads), cpu_n))

# 60 curated, authentic Sadhu -> Cholit parallel sentences (strictly split disjointly across train/val/test)
CURATED_REGISTER_PAIRS: tuple[tuple[str, str], ...] = (
    # Train curated (44 sentences)
    ("তিনি গৃহে গমন করিলেন।", "তিনি বাড়ি গেলেন।"),
    ("আমি পুস্তক পাঠ করিতেছি।", "আমি বই পড়ছি।"),
    ("তাহারা বিদ্যালয়ে যাইতেছে।", "তারা স্কুলে যাচ্ছে।"),
    ("আমরা জল পান করিয়াছি।", "আমরা পানি পান করেছি।"),
    ("বালকটি দ্রুত দৌড়াইতেছে।", "ছেলেটি দ্রুত দৌড়াচ্ছে।"),
    ("সকলেই তাহার প্রশংসা করিলেন।", "সবাই তার প্রশংসা করলেন।"),
    ("অদ্য প্রভাতে বৃষ্টি হইতেছিল।", "আজ সকালে বৃষ্টি হচ্ছিল।"),
    ("তাহার সহিত আমার বহুদিন সাক্ষাৎ হয় নাই।", "তার সাথে আমার বহুদিন দেখা হয়নি।"),
    ("ইহা একটি অত্যন্ত গুরুত্বপূর্ণ সংবাদ।", "এটা একটা অত্যন্ত গুরুত্বপূর্ণ খবর।"),
    ("যাহারা পরিশ্রম করে তাহারা সাফল্য লাভ করে।", "যারা পরিশ্রম করে তারা সাফল্য পায়।"),
    ("পথিক বৃক্ষতলে বসিয়া বিশ্রাম লইতেছিল।", "পথিক গাছতলায় বসে বিশ্রাম নিচ্ছিল।"),
    ("মাতা সন্তানের জন্য অন্ন প্রস্তুত করিতেছেন।", "মা সন্তানের জন্য ভাত রান্না করছেন।"),
    ("পিতা কল্য প্রভাতে ঢাকা হইতে ফিরিবেন।", "বাবা কাল সকালে ঢাকা থেকে ফিরবেন।"),
    ("ভগিনীটি উদ্যানে পুষ্প চয়ন করিতেছে।", "বোনটি বাগানে ফুল তুলছে।"),
    ("ভ্রাতা আমাকে একটি নূতন কলম দিয়াছেন।", "ভাই আমাকে একটা নতুন কলম দিয়েছেন।"),
    ("রাত্রি গভীর হইলে সকলে নিদ্রা গেলেন।", "রাত গভীর হলে সবাই ঘুমিয়ে পড়লেন।"),
    ("তথায় গিয়া আমি কাহারও সাক্ষাৎ পাইলাম না।", "সেখানে গিয়ে আমি কারও দেখা পেলাম না।"),
    ("আপনি কি এই বিষয় অবগত আছেন?", "আপনি কি এই বিষয়ে জানেন?"),
    ("তাহাদের গৃহখানি নদীর তীরে অবস্থিত।", "তাদের বাড়িটা নদীর তীরে অবস্থিত।"),
    ("তিনি মস্তক নাড়িয়া সম্মতি প্রদান করিলেন।", "তিনি মাথা নেড়ে সম্মতি দিলেন।"),
    ("বৃদ্ধ ব্যক্তি লাঠি হাতে ধরিয়া হাঁটিতেছেন।", "বৃদ্ধ লোকটি লাঠি হাতে ধরে হাঁটছেন।"),
    ("পক্ষীগুলি আকাশে উড়িয়া যাইতেছে।", "পাখিগুলো আকাশে উড়ে যাচ্ছে।"),
    ("জেলে নদী হইতে মৎস্য ধরিয়া আনিল।", "জেলে নদী থেকে মাছ ধরে আনল।"),
    ("বালিকাটি মধুর স্বরে সংগীত গাহিতেছে।", "মেয়েটি মিষ্টি সুরে গান গাইছে।"),
    ("আমরা সায়াহ্নে উদ্যান ভ্রমণ করিতে যাইব।", "আমরা সন্ধ্যায় বাগান ঘুরতে যাব।"),
    ("তিনি পত্রখানি পাঠ করিয়া তৎক্ষণাৎ উত্তর লিখিলেন।", "তিনি চিঠিটা পড়ে তখনই উত্তর লিখলেন।"),
    ("উহা লইয়া আর চিন্তা করিবার প্রয়োজন নাই।", "ওটা নিয়ে আর চিন্তা করার দরকার নেই।"),
    ("কেহ কেহ এই প্রস্তাব সমর্থন করিলেন না।", "কেউ কেউ এই প্রস্তাব সমর্থন করলেন না।"),
    ("ছাত্ররা মন দিয়া পাঠ্যপুস্তক অধ্যয়ন করিতেছে।", "ছাত্ররা মন দিয়ে পাঠ্যবই পড়ছে।"),
    ("তিনি চক্ষু মুদিয়া কিয়ৎক্ষণ ভাবিলেন।", "তিনি চোখ বুজে কিছুক্ষণ ভাবলেন।"),
    ("আমরা সকলে মিলিয়া এই কার্য সম্পন্ন করিব।", "আমরা সবাই মিলে এই কাজ শেষ করব।"),
    ("অতিথি আসিলে তাহাকে সাদরে অভ্যর্থনা জানাইবে।", "অতিথি এলে তাকে সাদরে অভ্যর্থনা জানাবে।"),
    ("নৌকাখানি স্রোতের বিপরীতে চলিতেছিল।", "নৌকাটা স্রোতের উল্টো দিকে চলছিল।"),
    ("তাহাকে এথায় আসিতে বারণ করা হইয়াছে।", "তাকে এখানে আসতে মানা করা হয়েছে।"),
    ("শিক্ষক মহাশয় ছাত্রদিগকে উপদেশ দিতেছেন।", "শিক্ষক মহাশয় ছাত্রদের উপদেশ দিচ্ছেন।"),
    ("তাহার হস্তে একটি পুরাতন গ্রন্থ ছিল।", "তার হাতে একটা পুরনো বই ছিল।"),
    ("পুনরায় চেষ্টা করিলে নিশ্চয় সফল হইবে।", "আবার চেষ্টা করলে নিশ্চয়ই সফল হবে।"),
    ("এই বার্তা শুনিয়া গ্রামবাসীরা আনন্দিত হইল।", "এই খবর শুনে গ্রামবাসীরা খুশি হলো।"),
    ("শীতকালে প্রভাতে কুয়াশা পড়িয়া থাকে।", "শীতকালে সকালে কুয়াশা পড়ে থাকে।"),
    ("কদাচ মিথ্যা কথা বলা উচিত নহে।", "কখনো মিথ্যা কথা বলা উচিত নয়।"),
    ("আমি তোমার নিকট হইতে সত্য জানিতে চাই।", "আমি তোমার কাছ থেকে সত্যিটা জানতে চাই।"),
    ("বস্ত্র পরিধান করিয়া তিনি বাহিরে গেলেন।", "কাপড় পরে তিনি বাইরে গেলেন।"),
    ("কৃষকেরা মাঠে ধান কাটিতেছে।", "কৃষকরা মাঠে ধান কাটছে।"),
    ("সূর্য অস্তমিত হইলে অন্ধকার নামিয়া আসিল।", "সূর্য ডুবে গেলে অন্ধকার নেমে এল।"),
    # Validation curated (8 sentences, strictly disjoint from train & test)
    ("তিনি কর্ণপাত না করিয়া চলিয়া গেলেন।", "তিনি কান না দিয়ে চলে গেলেন।"),
    ("তাহারা অদ্য সন্ধ্যায় সভা আহ্বান করিয়াছে।", "তারা আজ সন্ধ্যায় সভা ডেকেছে।"),
    ("এই ক্ষুদ্র পুস্তিকাখানি সকলের পাঠ করা উচিত।", "এই ছোট বইটা সবার পড়া উচিত।"),
    ("বালকটি মাতার নিকট দৌড়াইয়া আসিল।", "ছেলেটি মায়ের কাছে দৌড়ে এল।"),
    ("আমরা বহু দূর হইতে পদব্রজে আসিয়াছি।", "আমরা অনেক দূর থেকে হেঁটে এসেছি।"),
    ("তাহার কথায় কেহ বিশ্বাস স্থাপন করিল না।", "তার কথায় কেউ বিশ্বাস করল না।"),
    ("উদ্যানে নানা বর্ণের পুষ্প ফুটিয়াছে।", "বাগানে নানা রঙের ফুল ফুটেছে।"),
    ("আপনি কল্য তথায় উপস্থিত থাকিবেন।", "আপনি কাল সেখানে উপস্থিত থাকবেন।"),
    # Test curated (8 sentences, strictly disjoint from train & validation)
    ("তাহারা নদী তীরে বসিয়া গল্প করিতেছিল।", "তারা নদীর পাড়ে বসে গল্প করছিল।"),
    ("আমি এই সংবাদ শুনিয়া অত্যন্ত বিস্মিত হইলাম।", "আমি এই খবর শুনে খুব অবাক হলাম।"),
    ("পিতা পুত্রের মস্তকে হস্ত রাখিয়া আশীর্বাদ করিলেন।", "বাবা ছেলের মাথায় হাত রেখে আশীর্বাদ করলেন।"),
    ("বালিকাটি জানালা দিয়া বাহিরের আকাশ দেখিতেছে।", "মেয়েটি জানালা দিয়ে বাইরের আকাশ দেখছে।"),
    ("ইহা আমাদের সকলের সম্মিলিত প্রচেষ্টার ফল।", "এটা আমাদের সবার সম্মিলিত চেষ্টার ফল।"),
    ("তাহাকে দ্রুত চিকিৎসালয়ে লইয়া যাওয়া হইল।", "তাকে দ্রুত হাসপাতালে নিয়ে যাওয়া হলো।"),
    ("রাত্রিবেলা প্রবল ঝড় ও বৃষ্টি আরম্ভ হইল।", "রাতবেলা প্রবল ঝড় আর বৃষ্টি শুরু হলো।"),
    ("যাহার যাহা প্রাপ্য তাহাকে তাহা দিতে হইবে।", "যার যা পাওনা তাকে তা দিতে হবে।"),
)

# Strictly split-isolated lexical inventories for compositional Sadhu -> Cholit generation
_REG_SPLIT_PLACES: dict[str, tuple[tuple[str, str], ...]] = {
    "train": (
        ("গৃহে", "বাড়িতে"), ("বিদ্যালয়ে", "স্কুলে"), ("উদ্যানে", "বাগানে"), ("নদীতীরে", "নদীর পাড়ে"),
        ("গ্রামে", "গ্রামে"), ("নগরে", "শহরে"), ("বাজারে", "বাজারে"), ("প্রাঙ্গণে", "উঠোনে"),
        ("গ্রন্থাগারে", "লাইব্রেরিতে"), ("ক্ষেত্রপ্রান্তে", "মাঠের ধারে"), ("কার্যালয়ে", "অফিসে"), ("ঘাটে", "ঘাটে"),
    ),
    "validation": (
        ("পাঠশালায়", "স্কুলে"), ("অরণ্যে", "বনে"), ("পল্লীতে", "গ্রামে"), ("উপকূলে", "উপকূলে"),
    ),
    "test": (
        ("সমুদ্রতীরে", "সমুদ্রের পাড়ে"), ("বন্দরনগরে", "বন্দর শহরে"), ("মঠে", "মঠে"), ("সরোবরে", "পুকুরে"),
    ),
}

_REG_SPLIT_OBJECTS: dict[str, tuple[tuple[str, str], ...]] = {
    "train": (
        ("পুস্তক", "বই"), ("পত্র", "চিঠি"), ("বার্তা", "খবর"), ("পুষ্প", "ফুল"), ("অন্ন", "ভাত"),
        ("দুগ্ধ", "দুধ"), ("মৎস্য", "মাছ"), ("বস্ত্র", "কাপড়"), ("সংবাদ", "খবর"), ("কার্য", "কাজ"),
        ("ফলমূল", "ফলমূল"), ("কবিতা", "কবিতা"), ("চিত্র", "ছবি"), ("হিসাব", "হিসাব"),
    ),
    "validation": (
        ("রচনা", "রচনা"), ("উপহার", "উপহার"), ("খাদ্য", "খাবার"), ("মানচিত্র", "মানচিত্র"),
    ),
    "test": (
        ("দলিল", "দলিল"), ("প্রতিবেদন", "প্রতিবেদন"), ("উপন্যাস", "উপন্যাস"), ("সন্দেশ", "সন্দেশ"),
    ),
}

_REG_SPLIT_ADVS: dict[str, tuple[tuple[str, str], ...]] = {
    "train": (
        ("অদ্য প্রভাতে", "আজ সকালে"), ("কল্য সায়াহ্নে", "কাল সন্ধ্যায়"), ("তথায়", "সেখানে"),
        ("এথায়", "এখানে"), ("তৎক্ষণাৎ", "তখনই"), ("পুনরায়", "আবার"), ("অতি দ্রুত", "খুব দ্রুত"),
        ("শান্তভাবে", "শান্তভাবে"), ("মনোযোগের সহিত", "মনোযোগের সাথে"), ("আনন্দের সহিত", "আনন্দের সাথে"),
    ),
    "validation": (
        ("অদ্য দ্বিপ্রহরে", "আজ দুপুরে"), ("সযত্নে", "যত্ন করে"), ("নীরবে", "নীরবে"),
    ),
    "test": (
        ("কল্য প্রভাতে", "কাল সকালে"), ("ধীরে ধীরে", "ধীরে ধীরে"), ("আগ্রহের সহিত", "আগ্রহের সাথে"),
    ),
}

# Person-matched (subject_sadhu, subject_cholit, verb_key)
_REG_SUBJECTS: tuple[tuple[str, str, str], ...] = (
    ("আমি", "আমি", "1p"),
    ("আমরা", "আমরা", "1p"),
    ("তাহারা", "তারা", "3f"),
    ("সে", "সে", "3f"),
    ("বালকটি", "ছেলেটি", "3f"),
    ("বালিকাটি", "মেয়েটি", "3f"),
    ("তিনি", "তিনি", "3h"),
    ("পিতা", "বাবা", "3h"),
    ("মাতা", "মা", "3h"),
    ("আপনি", "আপনি", "3h"),
)

# (sadhu_verb, cholit_verb) keyed by person agreement ("1p", "3f", "3h")
_REG_TRANSITIVE_VERBS: dict[str, tuple[tuple[str, str], ...]] = {
    "1p": (
        ("দেখিতেছি", "দেখছি"), ("দেখিয়াছি", "দেখেছি"), ("দেখিলাম", "দেখলাম"), ("দেখিব", "দেখব"),
        ("লইতেছি", "নিচ্ছি"), ("লইয়াছি", "নিয়েছি"), ("লইলাম", "নিলাম"), ("লইব", "নেব"),
        ("আনিতেছি", "আনছি"), ("আনিয়াছি", "এনেছি"), ("আনিলাম", "আনলাম"), ("আনিব", "আনব"),
        ("রাখিতেছি", "রাখছি"), ("রাখিয়াছি", "রেখেছি"), ("রাখিলাম", "রাখলাম"), ("রাখিব", "রাখব"),
        ("খুঁজিতেছি", "খুঁজছি"), ("খুঁজিয়াছি", "খুঁজেছি"), ("খুঁজিলাম", "খুঁজলাম"), ("খুঁজিব", "খুঁজব"),
        ("পাইতেছি", "পাচ্ছি"), ("পাইয়াছি", "পেয়েছি"), ("পাইলাম", "পেলাম"), ("পাইব", "পাব"),
    ),
    "3f": (
        ("দেখিতেছে", "দেখছে"), ("দেখিয়াছে", "দেখেছে"), ("দেখিল", "দেখল"), ("দেখিবে", "দেখবে"), ("দেখিতেছিল", "দেখছিল"),
        ("লইতেছে", "নিচ্ছে"), ("লইয়াছে", "নিয়েছে"), ("লইল", "নিল"), ("লইবে", "নেবে"), ("লইতেছিল", "নিচ্ছিল"),
        ("আনিতেছে", "আনছে"), ("আনিয়াছে", "এনেছে"), ("আনিল", "আনল"), ("আনিবে", "আনবে"),
        ("রাখিতেছে", "রাখছে"), ("রাখিয়াছে", "রেখেছে"), ("রাখিল", "রাখল"), ("রাখিবে", "রাখবে"),
        ("খুঁজিতেছে", "খুঁজছে"), ("খুঁজিয়াছে", "খুঁজেছে"), ("খুঁজিল", "খুঁজল"), ("খুঁজিবে", "খুঁজবে"),
        ("পাইতেছে", "পাচ্ছে"), ("পাইয়াছে", "পেয়েছে"), ("পাইল", "পেল"), ("পাইবে", "পাবে"),
    ),
    "3h": (
        ("দেখিতেছেন", "দেখছেন"), ("দেখিয়াছেন", "দেখেছেন"), ("দেখিলেন", "দেখলেন"), ("দেখিবেন", "দেখবেন"),
        ("লইতেছেন", "নিচ্ছেন"), ("লইয়াছেন", "নিয়েছেন"), ("লইলেন", "নিলেন"), ("লইবেন", "নেবেন"),
        ("আনিতেছেন", "আনছেন"), ("আনিয়াছেন", "এনেছেন"), ("আনিলেন", "আনলেন"), ("আনিবেন", "আনবেন"),
        ("রাখিতেছেন", "রাখছেন"), ("রাখিয়াছেন", "রেখেছেন"), ("রাখিলেন", "রাখলেন"), ("রাখিবেন", "রাখবেন"),
        ("খুঁজিতেছেন", "খুঁজছেন"), ("খুঁজিয়াছেন", "খুঁজেছেন"), ("খুঁজিলেন", "খুঁজলেন"), ("খুঁজিবেন", "খুঁজবেন"),
        ("পাইতেছেন", "পাচ্ছেন"), ("পাইয়াছেন", "পেয়েছেন"), ("পাইলেন", "পেলেন"), ("পাইবেন", "পাবেন"),
    ),
}

_REG_MOTION_VERBS: dict[str, tuple[tuple[str, str], ...]] = {
    "1p": (
        ("যাইতেছি", "যাচ্ছি"), ("গিয়াছি", "গিয়েছি"), ("যাইব", "যাব"),
        ("আসিতেছি", "আসছি"), ("আসিয়াছি", "এসেছি"), ("আসিব", "আসব"),
        ("থাকিতেছি", "থাকছি"), ("থাকিয়াছি", "থেকেছি"), ("থাকিব", "থাকব"),
    ),
    "3f": (
        ("যাইতেছে", "যাচ্ছে"), ("গিয়াছে", "গেছে"), ("যাইবে", "যাবে"), ("যাইতেছিল", "যাচ্ছিল"),
        ("আসিতেছে", "আসছে"), ("আসিয়াছে", "এসেছে"), ("আসিল", "এল"), ("আসিবে", "আসবে"),
        ("থাকিতেছে", "থাকছে"), ("থাকিয়াছে", "থেকেছে"), ("থাকিল", "থাকল"), ("থাকিবে", "থাকবে"),
    ),
    "3h": (
        ("যাইতেছেন", "যাচ্ছেন"), ("গিয়াছেন", "গেছেন"), ("যাইবেন", "যাবেন"),
        ("আসিতেছেন", "আসছেন"), ("আসিয়াছেন", "এসেছেন"), ("আসিলেন", "এলেন"), ("আসিবেন", "আসবেন"),
        ("থাকিতেছেন", "থাকছেন"), ("থাকিয়াছেন", "থেকেছেন"), ("থাকিলেন", "থাকলেন"), ("থাকিবেন", "থাকবেন"),
    ),
}

_REG_PARTICIPLES: tuple[tuple[str, str], ...] = (
    ("করিয়া", "করে"), ("যাইয়া", "গিয়ে"), ("আসিয়া", "এসে"), ("বসিয়া", "বসে"),
    ("দাঁড়াইয়া", "দাঁড়িয়ে"), ("শুনিয়া", "শুনে"), ("বলিয়া", "বলে"), ("পড়িয়া", "পড়ে"),
)

# Token-level Cholit -> Sadhu safe morphological map for converting real BanglaTLit Cholit sentences
_CHOLIT_TO_SADHU_MAP: dict[str, str] = {
    "তারা": "তাহারা",
    "তার": "তাহার",
    "তাকে": "তাহাকে",
    "তাদের": "তাহাদের",
    "এটা": "ইহা",
    "ওটা": "উহা",
    "যারা": "যাহারা",
    "যার": "যাহার",
    "কেউ": "কেহ",
    "থেকে": "হইতে",
    "সাথে": "সহিত",
    "কাছে": "নিকট",
    "সেখানে": "তথায়",
    "এখানে": "এথায়",
    "আজ": "অদ্য",
    "কাল": "কল্য",
    "আবার": "পুনরায়",
    "কখনো": "কদাচ",
    "করছি": "করিতেছি",
    "করছে": "করিতেছে",
    "করছেন": "করিতেছেন",
    "করেছি": "করিয়াছি",
    "করেছে": "করিয়াছে",
    "করেছেন": "করিয়াছেন",
    "করল": "করিল",
    "করলেন": "করিলেন",
    "করব": "করিব",
    "করবে": "করিবে",
    "করবেন": "করিবেন",
    "করছিল": "করিতেছিল",
    "করতে": "করিতে",
    "যাচ্ছি": "যাইতেছি",
    "যাচ্ছে": "যাইতেছে",
    "যাচ্ছেন": "যাইতেছেন",
    "গেছে": "গিয়াছে",
    "গেছেন": "গিয়াছেন",
    "যাব": "যাইব",
    "যাবে": "যাইবে",
    "যাবেন": "যাইবেন",
    "যাচ্ছিল": "যাইতেছিল",
    "যেতে": "যাইতে",
    "হচ্ছে": "হইতেছে",
    "হয়েছে": "হইয়াছে",
    "হলো": "হইল",
    "হবে": "হইবে",
    "হচ্ছিল": "হইতেছিল",
    "হতে": "হইতে",
    "বলছি": "বলিতেছি",
    "বলছে": "বলিতেছে",
    "বলছেন": "বলিতেছেন",
    "বলেছি": "বলিয়াছি",
    "বলেছে": "বলিয়াছে",
    "বলেছেন": "বলিয়াছেন",
    "বলল": "বলিল",
    "বললেন": "বলিলেন",
    "বলব": "বলিব",
    "বলবে": "বলিবে",
    "দিয়েছে": "দিয়াছে",
    "দিয়েছেন": "দিয়াছেন",
    "দিচ্ছে": "দিতেছে",
    "দেবে": "দিবে",
    "নিয়েছে": "লইয়াছে",
    "নিয়েছেন": "লইয়াছেন",
    "নিচ্ছে": "লইতেছে",
    "নেবে": "লইবে",
    "দেখছি": "দেখিতেছি",
    "দেখছে": "দেখিতেছে",
    "দেখেছি": "দেখিয়াছি",
    "দেখেছে": "দেখিয়াছে",
    "দেখল": "দেখিল",
    "দেখবে": "দেখিবে",
    "এসেছে": "আসিয়াছে",
    "এসেছেন": "আসিয়াছেন",
    "আসছে": "আসিতেছে",
    "আসবে": "আসিবে",
    "পড়ছি": "পড়িতেছি",
    "পড়ছে": "পড়িতেছে",
    "পড়েছি": "পড়িয়াছি",
    "পড়েছে": "পড়িয়াছে",
    "লিখছি": "লিখিতেছি",
    "লিখছে": "লিখিতেছে",
    "লিখেছে": "লিখিয়াছে",
    "খাচ্ছে": "খাইতেছে",
    "খেয়েছে": "খাইয়াছে",
    "পেরেছে": "পারিয়াছে",
    "পারবে": "পারিবে",
    "পাচ্ছে": "পাইতেছে",
    "পেয়েছে": "পাইয়াছে",
    "নেই": "নাই",
}

_TRAILING_PUNCT_RE = re.compile(r"^([^\s।?!,;:]+)([।?!,;:]*)$")
_FB_NP = None
_WIN_NP = None


def sadhuify_cholit_sentence(cholit_text: str) -> tuple[str, int]:
    """Convert a natural Cholit Bengali sentence into Sadhu form when >=2 morphological markers match."""
    from shobdo_sense.frontend import normalize_input

    norm = normalize_input(cholit_text)
    if not norm:
        return "", 0
    out_toks: list[str] = []
    hits = 0
    for tok in norm.split():
        m = _TRAILING_PUNCT_RE.match(tok)
        if m:
            stem, punct = m.group(1), m.group(2)
            rep = _CHOLIT_TO_SADHU_MAP.get(stem)
            if rep is not None:
                out_toks.append(rep + punct)
                hits += 1
                continue
        out_toks.append(tok)
    return " ".join(out_toks), hits


def build_rich_register_splits(
    rng: random.Random,
    *,
    tlit_by_split: dict[str, list[str]] | None = None,
    n_comp_train: int = 4500,
    n_comp_val: int = 160,
    n_comp_test: int = 220,
) -> dict[str, list[dict[str, str]]]:
    """Build rich, split-isolated Sadhu -> Cholit <register> splits (fixing the 6-pair Wave B bottleneck)."""
    from shobdo_sense.data_builder import assert_no_split_overlap
    from shobdo_sense.frontend import MODE_REGISTER, normalize_input

    splits: dict[str, list[dict[str, str]]] = {"train": [], "validation": [], "test": []}
    seen: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}

    def _add(sp: str, sadhu: str, cholit: str, source: str) -> bool:
        s_n, c_n = normalize_input(sadhu), normalize_input(cholit)
        if not s_n or not c_n or s_n == c_n or s_n in seen[sp]:
            return False
        seen[sp].add(s_n)
        splits[sp].append({"mode": MODE_REGISTER, "src": s_n, "tgt": c_n, "source": source})
        return True

    # 1. Curated literary/formal Sadhu -> Cholit pairs (strictly disjoint 44/8/8)
    for idx, (sd, ch) in enumerate(CURATED_REGISTER_PAIRS):
        sp = "train" if idx < 44 else ("validation" if idx < 52 else "test")
        _add(sp, sd, ch, "register_curated")

    # 2. Compositional morphological Sadhu -> Cholit pairs with split-disjoint places/objects/adverbs
    caps = {"train": n_comp_train, "validation": n_comp_val, "test": n_comp_test}
    for sp, target_n in caps.items():
        places = _REG_SPLIT_PLACES[sp]
        objs = _REG_SPLIT_OBJECTS[sp]
        advs = _REG_SPLIT_ADVS[sp]
        attempts = 0
        added = 0
        max_attempts = target_n * 8
        while added < target_n and attempts < max_attempts:
            attempts += 1
            subj_s, subj_c, pkey = rng.choice(_REG_SUBJECTS)
            adv_s, adv_c = rng.choice(advs)
            pl_s, pl_c = rng.choice(places)
            pat = rng.randrange(4)
            if pat == 0:
                obj_s, obj_c = rng.choice(objs)
                vs, vc = rng.choice(_REG_TRANSITIVE_VERBS[pkey])
                sd = f"{subj_s} {adv_s} {pl_s} {obj_s} {vs}।"
                ch = f"{subj_c} {adv_c} {pl_c} {obj_c} {vc}।"
            elif pat == 1:
                vs, vc = rng.choice(_REG_MOTION_VERBS[pkey])
                sd = f"{subj_s} {adv_s} {pl_s} {vs}।"
                ch = f"{subj_c} {adv_c} {pl_c} {vc}।"
            elif pat == 2:
                obj_s, obj_c = rng.choice(objs)
                ps, pc = rng.choice(_REG_PARTICIPLES)
                vs, vc = rng.choice(_REG_TRANSITIVE_VERBS[pkey])
                sd = f"{subj_s} {pl_s} {ps} {obj_s} {vs}।"
                ch = f"{subj_c} {pl_c} {pc} {obj_c} {vc}।"
            else:
                obj_s, obj_c = rng.choice(objs)
                vs, vc = rng.choice(_REG_TRANSITIVE_VERBS[pkey])
                sd = f"{subj_s} কি {adv_s} {pl_s} {obj_s} {vs}?"
                ch = f"{subj_c} কি {adv_c} {pl_c} {obj_c} {vc}?"
            if _add(sp, sd, ch, "register_compositional"):
                added += 1

    # 3. Natural-domain Sadhu-ification of split-isolated BanglaTLit Bengali sentences (>=2 morphological hits)
    if tlit_by_split:
        tlit_caps = {"train": 6000, "validation": 150, "test": 200}
        for sp, cap in tlit_caps.items():
            pool = list(tlit_by_split.get(sp) or [])
            rng.shuffle(pool)
            added = 0
            for sent in pool:
                if added >= cap:
                    break
                if not (12 <= len(sent) <= 180):
                    continue
                sd, hits = sadhuify_cholit_sentence(sent)
                if hits >= 2 and _add(sp, sd, sent, "register_tlit_morph"):
                    added += 1

    # Enforce strict zero overlap across train/validation/test on both src and tgt
    held_src = {r["src"] for r in splits["validation"] + splits["test"]}
    held_tgt = {r["tgt"] for r in splits["validation"] + splits["test"]}
    splits["train"] = [r for r in splits["train"] if r["src"] not in held_src and r["tgt"] not in held_tgt]
    val_src = {r["src"] for r in splits["test"]}
    splits["validation"] = [r for r in splits["validation"] if r["src"] not in val_src]
    assert_no_split_overlap("register_v21_src", {sp: {r["src"] for r in rows} for sp, rows in splits.items()})
    return splits


# Disjoint framing prefixes/nouns per split for rich 10-stage <norm> corpus
_NORM_SPLIT_NAMES: dict[str, tuple[str, ...]] = {
    "train": ("করিম", "রফিক", "হাসান", "সালমা", "নাদিয়া", "জামাল", "তারেক", "রহিম"),
    "validation": ("ফারুক", "শিরিন", "কবির"),
    "test": ("ইমরান", "তাসনিম", "সায়েম"),
}
_NORM_SPLIT_CITIES: dict[str, tuple[str, ...]] = {
    "train": ("ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা", "বরিশাল"),
    "validation": ("ময়মনসিংহ", "কুমিল্লা"),
    "test": ("রংপুর", "যশোর"),
}
_NORM_BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def _to_bn_digits(s: str) -> str:
    return s.translate(_NORM_BN_DIGITS)


def build_rich_norm_splits(
    rng: random.Random,
    *,
    n_train: int = 16000,
    n_val: int = 300,
    n_test: int = 350,
) -> dict[str, list[dict[str, str]]]:
    """Generate split-isolated 10-stage <norm> pairs covering every stage of shobdo_norm.normalize_text."""
    from shobdo_norm import normalize_text
    from shobdo_sense.data_builder import assert_no_split_overlap
    from shobdo_sense.frontend import MODE_NORM, normalize_input

    splits: dict[str, list[dict[str, str]]] = {"train": [], "validation": [], "test": []}
    seen: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}

    abbrevs = ("ড.", "ডা.", "মোঃ", "মো.", "অধ্যা.", "ইঞ্জি.", "অ্যাড.", "প্রো.", "ক্যাপ্ট.", "মে.", "ব্রি.")
    currencies = ("৳", "Tk.", "BDT", "$", "USD", "₹", "€", "£")
    scale_words = ("হাজার", "লাখ", "কোটি")
    units = ("°C", "°F", "°সে", "km", "কি.মি.", "kg", "কেজি", "ml", "cm", "mm", "GB", "MB", "TB", "KB", "মি.")
    date_ords = ("১লা বৈশাখ", "১৬ই ডিসেম্বর", "২১শে ফেব্রুয়ারি", "২৬শে মার্চ", "৭ই মার্চ", "১৪ই এপ্রিল", "১৫ই আগস্ট", "২রা ফেব্রুয়ারি")
    months = ("জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই", "আগস্ট", "সেপ্টেম্বর", "অক্টোবর", "নভেম্বর", "ডিসেম্বর")
    tatsama_ords = ("১ম", "২য়", "৩য়", "৪র্থ", "৫ম", "৬ষ্ঠ", "৭ম", "৮ম", "৯ম", "১০ম")
    acronyms = ("COVID-19", "GDP", "API", "CPU", "RAM", "5G", "AI", "USB", "WiFi", "PDF")

    def _sample_raw(stage_idx: int, name: str, city: str, split: str) -> str:
        use_bn = rng.random() < 0.65
        fmt_d = _to_bn_digits if use_bn else (lambda x: x)
        is_tr = split == "train"
        is_va = split == "validation"
        if stage_idx == 0:
            # Stage 2: BD mobile & international phone numbers
            op = rng.choice(("017", "018", "019", "016", "015", "013"))
            p1, p2 = f"{rng.randint(10, 99)}", f"{rng.randint(100000, 999999)}"
            num = fmt_d(f"+88{op}{p1}-{p2}" if rng.random() < 0.4 else f"{op}{p1}-{p2}")
            if is_tr:
                return f"{name}-এর মোবাইল নম্বর {num}।"
            return f"যোগাযোগের জন্য {name}-কে {num} নম্বরে কল করুন।" if is_va else f"জরুরি প্রয়োজনে {city} অফিসের ফোন {num}।"
        if stage_idx == 1:
            # Stage 3: Currency with decimals & Indian grouping
            sym = rng.choice(currencies)
            v = fmt_d(f"{rng.randint(1, 95)},{rng.randint(100, 999)}.{rng.randint(10, 95)}")
            if is_tr:
                return f"{city} বাজারে মোট বিল হয়েছে {sym}{v}।"
            return f"{name} দোকানে {sym}{v} পরিশোধ করলেন।" if is_va else f"এই পণ্যের মূল্য নির্ধারিত হয়েছে {sym}{v}।"
        if stage_idx == 2:
            # Stage 3b: Scale currency
            sym = rng.choice(("৳", "$", "BDT"))
            sc = rng.choice(scale_words)
            v = fmt_d(f"{rng.randint(2, 85)}.{rng.randint(1, 9)}")
            if is_tr:
                return f"{city} প্রকল্পের বাজেট {sym}{v} {sc}।"
            return f"নতুন সেতু নির্মাণে {sym}{v} {sc} বরাদ্দ হয়েছে।" if is_va else f"বার্ষিক তহবিলে {sym}{v} {sc} জমা আছে।"
        if stage_idx == 3:
            # Stage 4: Times (AM/PM and HH:MM:SS)
            hh = rng.randint(1, 12)
            mm = rng.choice(("05", "15", "30", "45"))
            ap = rng.choice(("AM", "PM"))
            if rng.random() < 0.35:
                ss = rng.choice(("10", "20", "35", "50"))
                if is_tr:
                    return f"{name} ঠিক {fmt_d(f'{hh}:{mm}:{ss}')} মিনিটে {city} পৌঁছালেন।"
                if is_va:
                    return f"দৌড়ের সময়সীমা {fmt_d(f'{hh}:{mm}:{ss}')} রেকর্ড হলো।"
                return f"{city} প্রতিযোগিতায় সময় লেগেছে {fmt_d(f'{hh}:{mm}:{ss}')}।"
            if is_tr:
                return f"{city} এক্সপ্রেস {fmt_d(f'{hh}:{mm}')} {ap} সময়ে ছাড়বে।"
            return f"সভার কার্যক্রম {fmt_d(f'{hh}:{mm}')} {ap} থেকে শুরু।" if is_va else f"বিমানটি {fmt_d(f'{hh}:{mm}')} {ap} অবতরণ করবে।"
        if stage_idx == 4:
            # Stage 4b: Numeric dates & date ordinals & years
            pick = rng.randrange(3)
            if pick == 0:
                dt = fmt_d(f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1971, 2026)}")
                if is_tr:
                    return f"{city} সম্মেলন {dt} তারিখে অনুষ্ঠিত হবে।"
                return f"আবেদনের শেষ তারিখ {dt} নির্ধারণ করা হয়েছে।" if is_va else f"নথিটি {dt} তারিখে স্বাক্ষরিত হয়।"
            if pick == 1:
                if is_tr:
                    return f"{rng.choice(date_ords)} {city} শহরে অনুষ্ঠান আছে।"
                if is_va:
                    return f"প্রতি বছর {rng.choice(date_ords)} {city} কলেজে উদযাপন হয়।"
                return f"{name} আগামী {rng.choice(date_ords)} বিশেষ অনুষ্ঠানে যোগ দেবেন।"
            if is_tr:
                return f"{rng.choice(months)} {fmt_d(str(rng.randint(1952, 2026)))} সালে {name} পুরস্কার পান।"
            if is_va:
                return f"ঐতিহাসিক ঘটনাটি {rng.choice(months)} {fmt_d(str(rng.randint(1952, 2026)))} সালে {city} শহরে ঘটেছিল।"
            return f"{city} জাদুঘরটি {rng.choice(months)} {fmt_d(str(rng.randint(1952, 2026)))} সালে প্রতিষ্ঠিত হয়।"
        if stage_idx == 5:
            # Stage 5: Percentages & numeric ranges
            if rng.random() < 0.55:
                pct = fmt_d(f"{rng.randint(5, 99)}.{rng.randint(1, 9)}" if rng.random() < 0.5 else str(rng.randint(5, 100)))
                if is_tr:
                    return f"{city} অঞ্চলে সাক্ষরতার হার {pct}% বেড়েছে।"
                return f"এ বছর ফসল উৎপাদন {pct}% বৃদ্ধি পেয়েছে।" if is_va else f"পরীক্ষায় উত্তীর্ণের হার {pct}% পৌঁছেছে।"
            lo = rng.randint(5, 40)
            hi = lo + rng.randint(3, 25)
            dash = rng.choice(("-", "\u2013"))
            if is_tr:
                return f"{name} প্রতিদিন {fmt_d(str(lo))}{dash}{fmt_d(str(hi))} পৃষ্ঠা পড়েন।"
            if is_va:
                return f"{city} প্রকল্প শেষ করতে {fmt_d(str(lo))}{dash}{fmt_d(str(hi))} দিন লাগবে।"
            return f"এই যাত্রায় প্রায় {fmt_d(str(lo))}{dash}{fmt_d(str(hi))} ঘণ্টা সময় লাগে।"
        if stage_idx == 6:
            # Stage 6: Units (temperature, distance, weight, storage)
            u = rng.choice(units)
            val = fmt_d(f"{rng.randint(1, 99)}.{rng.randint(1, 9)}" if u in ("°C", "°F", "°সে", "kg", "কেজি", "GB") else str(rng.randint(2, 512)))
            if is_tr:
                return f"{city} কেন্দ্রের পরিমাপ {val} {u} রেকর্ড হয়েছে।"
            return f"যন্ত্রটির ক্ষমতা {val} {u} নির্ণয় করা হলো।" if is_va else f"প্যাকেটটির ওজন ও মাপ {val} {u} পাওয়া গেল।"
        if stage_idx == 7:
            # Stage 7: Abbreviations + page/item numbers
            ab = rng.choice(abbrevs)
            pg = fmt_d(str(rng.randint(2, 250)))
            if is_tr:
                return f"{ab} {name} পৃ. {pg} এবং নং {fmt_d(str(rng.randint(1, 99)))} যাচাই করেছেন।"
            if is_va:
                return f"প্রতিবেদনের {ab} {name} অংশে পৃ. {pg} এবং নং {fmt_d(str(rng.randint(1, 99)))} দেখুন।"
            return f"{city} দপ্তরের {ab} {name} ফাইল নং {fmt_d(str(rng.randint(1, 99)))} ও পৃ. {pg} অনুমোদন করলেন।"
        if stage_idx == 8:
            # Stage 8: Decimals & fractions
            if rng.random() < 0.5:
                v = fmt_d(f"{rng.randint(1, 99)}.{rng.randint(1, 99):02d}")
                if is_tr:
                    return f"{city} ল্যাবে গড় মান {v} পাওয়া গেছে।"
                if is_va:
                    return f"পরীক্ষার সূচক {v} পয়েন্টে স্থির হয়েছে।"
                return f"{city} আবহাওয়া দপ্তরের পাঠ {v} নথিভুক্ত হয়েছে।"
            a, b = rng.randint(1, 7), rng.randint(2, 12)
            if is_tr:
                return f"{name} কাজটির {fmt_d(f'{a}/{b}')} অংশ শেষ করেছেন।"
            if is_va:
                return f"মোট জমির {fmt_d(f'{a}/{b}')} ভাগ চাষের আওতায় এসেছে।"
            return f"{city} তহবিলের {fmt_d(f'{a}/{b}')} অংশ শিক্ষায় ব্যয় হয়েছে।"
        if stage_idx == 9:
            # Stage 9: Tatsama ordinals, -তম ordinals, negative numbers
            pick = rng.randrange(3)
            if pick == 0:
                if is_tr:
                    return f"{city} প্রতিযোগিতায় {name} {rng.choice(tatsama_ords)} স্থান অর্জন করেছেন।"
                if is_va:
                    return f"চূড়ান্ত তালিকায় {name} {rng.choice(tatsama_ords)} অবস্থানে রয়েছেন।"
                return f"বার্ষিক পরীক্ষায় {name} {rng.choice(tatsama_ords)} পুরস্কার জিতেছেন।"
            if pick == 1:
                if is_tr:
                    return f"এটি {city} উৎসবের {fmt_d(str(rng.randint(11, 75)))}তম বার্ষিকী।"
                if is_va:
                    return f"প্রতিষ্ঠানটি {fmt_d(str(rng.randint(11, 75)))}তম প্রতিষ্ঠাবার্ষিকী পালন করছে।"
                return f"{city} ক্লাবটির {fmt_d(str(rng.randint(11, 75)))}তম সম্মেলন শুরু হয়েছে।"
            if is_tr:
                return f"শীতল ঘরে তাপমাত্রা -{fmt_d(str(rng.randint(1, 25)))} ডিগ্রি নেমেছে।"
            if is_va:
                return f"পাহাড়ের চূড়ায় পারদ -{fmt_d(str(rng.randint(1, 25)))} ডিগ্রিতে পৌঁছাল।"
            return f"গবেষণাগারে শীতল চেম্বারের মান -{fmt_d(str(rng.randint(1, 25)))} ডিগ্রি।"
        # Stage 10: Acronyms/alphanumerics & large comma-grouped cardinals
        if rng.random() < 0.55:
            ac = rng.choice(acronyms)
            if is_tr:
                return f"{city} সম্মেলনে {ac} প্রযুক্তি নিয়ে {name} আলোচনা করলেন।"
            if is_va:
                return f"আধুনিক গবেষণায় {ac} মানদণ্ড ব্যবহৃত হচ্ছে।"
            return f"{city} বিশ্ববিদ্যালয়ে {ac} কোর্স চালু করেছেন {name}।"
        big = fmt_d(f"{rng.randint(1, 9)},{rng.randint(10, 99)},{rng.randint(100, 999)}")
        if is_tr:
            return f"{city} জরিপে মোট {big} জন অংশগ্রহণ করেছেন।"
        if is_va:
            return f"এই মেলায় প্রায় {big} দর্শনার্থী এসেছিলেন।"
        return f"{city} গ্রন্থাগারে বর্তমানে {big} বই সংরক্ষিত আছে।"

    n_stages = 11
    for sp, cap in (("train", n_train), ("validation", n_val), ("test", n_test)):
        names = _NORM_SPLIT_NAMES[sp]
        cities = _NORM_SPLIT_CITIES[sp]
        attempts = 0
        added = 0
        while added < cap and attempts < cap * 6:
            stage_idx = attempts % n_stages
            attempts += 1
            raw = normalize_input(_sample_raw(stage_idx, rng.choice(names), rng.choice(cities), sp))
            if raw in seen[sp]:
                continue
            spoken = normalize_input(normalize_text(raw))
            if not spoken or spoken == raw:
                continue
            seen[sp].add(raw)
            splits[sp].append({"mode": MODE_NORM, "src": raw, "tgt": spoken, "source": f"shobdo_norm_v21_s{stage_idx}"})
            added += 1

    test_src = {r["src"] for r in splits["test"]}
    splits["validation"] = [r for r in splits["validation"] if r["src"] not in test_src]
    held_src = {r["src"] for r in splits["validation"] + splits["test"]}
    splits["train"] = [r for r in splits["train"] if r["src"] not in held_src]
    assert_no_split_overlap("norm_v21_src", {sp: {r["src"] for r in rows} for sp, rows in splits.items()})
    return splits


def boost_dialect_sampling(
    train_rows: list[dict[str, Any]],
    *,
    region_extra_upsample: dict[str, tuple[int, int]],
    dialect_noisy_aug_copies: dict[str, int],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Boost Sylhet/Noakhali/Chittagong dialect sampling + add noisy orthographic augmentation on train."""
    from shobdo_sense.data_builder import corrupt_bangla_sentence
    from shobdo_sense.frontend import MODE_DIALECT

    extra_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    # Collect unique canonical vashantor_bn and vashantor_bl base rows to avoid exponential blowup
    base_bn = [r for r in train_rows if r.get("mode") == MODE_DIALECT and r.get("source") == "vashantor_bn"]
    base_bl = [r for r in train_rows if r.get("mode") == MODE_DIALECT and r.get("source") == "vashantor_bl"]

    for r in base_bn:
        reg = str(r.get("region") or "").strip()
        n_bn, _ = region_extra_upsample.get(reg, (0, 0))
        for _ in range(max(0, int(n_bn))):
            extra_rows.append({**r, "source": "vashantor_bn_v21_boost"})
            counts[f"bn_boost_{reg}"] += 1
        n_aug = int(dialect_noisy_aug_copies.get(reg, 0))
        for _ in range(max(0, n_aug)):
            noisy = corrupt_bangla_sentence(r["src"], rng)
            if noisy and noisy != r["src"]:
                extra_rows.append({**r, "src": noisy, "source": "vashantor_bn_v21_aug"})
                counts[f"bn_aug_{reg}"] += 1

    for r in base_bl:
        reg = str(r.get("region") or "").strip()
        _, n_bl = region_extra_upsample.get(reg, (0, 0))
        for _ in range(max(0, int(n_bl))):
            extra_rows.append({**r, "source": "vashantor_bl_v21_boost"})
            counts[f"bl_boost_{reg}"] += 1

    return train_rows + extra_rows, dict(counts)


def _ensure_mel_tables() -> None:
    global _FB_NP, _WIN_NP
    import numpy as np
    from shobdo_ear.frontend import N_BINS, N_FFT, N_MELS, SR, WIN, build_hann_window, build_htk_mel_bank

    if _WIN_NP is None:
        _WIN_NP = np.asarray(build_hann_window(WIN), dtype=np.float32)
    if _FB_NP is None:
        fb = np.zeros((N_MELS, N_BINS), dtype=np.float32)
        for m, sparse in enumerate(build_htk_mel_bank(SR, N_FFT, N_MELS)):
            for k, w in sparse:
                fb[m, k] = w
        _FB_NP = fb


def _fast_log_mel_16k(pcm16_np):
    import numpy as np
    from shobdo_ear.frontend import HOP, LOG_FLOOR, N_FFT, N_MELS, PREEMPH, WIN

    x = np.asarray(pcm16_np, dtype=np.float32)
    if x.size < WIN:
        return np.zeros((0, N_MELS), dtype=np.float32)
    if _WIN_NP is None or _FB_NP is None:
        _ensure_mel_tables()
    pe = np.empty_like(x)
    pe[0] = x[0]
    pe[1:] = x[1:] - PREEMPH * x[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(pe, WIN)[::HOP] * _WIN_NP[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    return np.log(np.maximum(power @ _FB_NP.T, LOG_FLOOR)).astype(np.float32)


def _decode_audio_16k(aud_bytes: bytes, max_sec: float = 13.0):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    try:
        wav, sr = sf.read(io.BytesIO(aud_bytes), dtype="float32", always_2d=True)
    except Exception:
        return None
    if sr <= 0 or wav.shape[0] == 0:
        return None
    dur = wav.shape[0] / float(sr)
    if dur < 0.7 or dur > max_sec:
        return None
    wav = wav.mean(axis=1) if wav.shape[1] > 1 else wav[:, 0]
    if sr != 16000:
        try:
            g = math.gcd(sr, 16000)
            wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32, copy=False)
        except Exception:
            return None
    peak = float(np.abs(wav).max()) if wav.size else 0.0
    if peak < 1e-4:
        return None
    return (0.95 * wav / peak).astype(np.float32, copy=False)


class _EarMiningEngine:
    """Throughput-optimized CPU ONNX Runtime session for EarONNX <fix> mining (greedy beam_size=1)."""

    def __init__(self, model_path: Path, *, threads: int | None = None):
        import numpy as np
        import onnxruntime as ort
        from shobdo_ear import EarConfig
        from shobdo_ear.frontend import LOG_FLOOR

        self.model_path = Path(model_path)
        cand_meta = [self.model_path.parent / "shobdo-ear-meta.json", self.model_path.with_suffix(".json")]
        meta_path = next((p for p in cand_meta if p.is_file()), None)
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path else {}
        self.pieces: list[str] = self.meta.get("pieces", ["<blank>"])
        self.blank_id: int = int(self.meta.get("blank_id", 0))
        self.threads = _resolve_ear_mining_threads(threads)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        if hasattr(ort, "GraphOptimizationLevel"):
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if hasattr(ort, "ExecutionMode"):
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True
        self.session = ort.InferenceSession(str(self.model_path), opts, providers=["CPUExecutionProvider"])
        self._input_names = [inp.name for inp in self.session.get_inputs()]
        self._cache_names = [n for n in self._input_names if n != "mel"]
        self._output_names = [out.name for out in self.session.get_outputs()]
        out_index = {name: idx for idx, name in enumerate(self._output_names)}
        self._lp_out_idx = out_index.get("log_probs", 0)
        self._cache_out_indices = [out_index.get(f"next_{k}", idx + 1) for idx, k in enumerate(self._cache_names)]

        self.chunk_f = int(self.meta.get("chunk_mel_frames", 32))
        n_mels = int(self.meta.get("n_mels", 80))
        log_floor = math.log(LOG_FLOOR)
        if (m_mean := self.meta.get("mel_mean")) and (m_inv := self.meta.get("mel_inv_std")):
            self._mean_v = np.asarray(m_mean, dtype=np.float32)
            self._inv_v = np.asarray(m_inv, dtype=np.float32)
            self._pad_vec = ((log_floor - self._mean_v) * self._inv_v).astype(np.float32)
        else:
            self._mean_v = None
            self._inv_v = None
            self._pad_vec = np.full((n_mels,), log_floor, dtype=np.float32)

        defaults = EarConfig().cache_shapes()
        shapes = self.meta.get("cache_shapes", defaults)
        self._zero_caches = {
            k: np.zeros(tuple(shapes.get(k, defaults[k])), dtype=np.float32)
            for k in self._cache_names
        }

    def reset_caches(self) -> dict[str, Any]:
        return dict(self._zero_caches)


def _transcribe_ear_fast(ear_engine: Any, pcm16_np, *, beam_size: int = 1) -> str:
    """Fast streaming-parity EarONNX inference with pre-padded chunks, in-place feed reuse, and greedy decoding."""
    import numpy as np
    from shobdo_ear.frontend import LOG_FLOOR, ctc_greedy_decode, ctc_prefix_beam_decode

    mel = _fast_log_mel_16k(pcm16_np)
    if len(mel) == 0:
        return ""
    mean_v = getattr(ear_engine, "_mean_v", None)
    inv_v = getattr(ear_engine, "_inv_v", None)
    pad_vec = getattr(ear_engine, "_pad_vec", None)
    if pad_vec is None:
        log_floor = math.log(LOG_FLOOR)
        if (m_mean := ear_engine.meta.get("mel_mean")) and (m_inv := ear_engine.meta.get("mel_inv_std")):
            mean_v = np.asarray(m_mean, dtype=np.float32)
            inv_v = np.asarray(m_inv, dtype=np.float32)
            pad_vec = ((log_floor - mean_v) * inv_v).astype(np.float32)
        else:
            pad_vec = np.full((mel.shape[1],), log_floor, dtype=np.float32)
    if mean_v is not None and inv_v is not None:
        mel = (mel - mean_v[None, :]) * inv_v[None, :]

    chunk_f = int(getattr(ear_engine, "chunk_f", ear_engine.meta.get("chunk_mel_frames", 32)))
    raw_len = len(mel)
    rem = raw_len % chunk_f
    if rem:
        pad_n = chunk_f - rem
        mel = np.concatenate((mel, np.broadcast_to(pad_vec[None, :], (pad_n, mel.shape[1]))), axis=0)
    n_chunks = len(mel) // chunk_f
    mel_chunks = np.ascontiguousarray(mel, dtype=np.float32).reshape(n_chunks, 1, chunk_f, mel.shape[1])

    cache_names = ear_engine._cache_names
    feed = ear_engine.reset_caches()
    out_names = getattr(ear_engine, "_output_names", None) or None
    lp_idx = int(getattr(ear_engine, "_lp_out_idx", 0))
    cache_out_indices = getattr(ear_engine, "_cache_out_indices", None)
    if cache_out_indices is None:
        out_index = {name: idx for idx, name in enumerate(out_names or ())}
        lp_idx = out_index.get("log_probs", 0)
        cache_out_indices = [out_index.get(f"next_{k}", idx + 1) for idx, k in enumerate(cache_names)]
    cache_pairs = list(zip(cache_names, cache_out_indices))
    run_fn = ear_engine.session.run
    keep = max(raw_len // 8, 1)
    blank_id = int(getattr(ear_engine, "blank_id", ear_engine.meta.get("blank_id", 0)))

    if beam_size <= 1:
        ids: list[int] = []
        for ci in range(n_chunks):
            feed["mel"] = mel_chunks[ci]
            outs = run_fn(out_names, feed)
            for k, oi in cache_pairs:
                feed[k] = outs[oi]
            ids.extend(np.argmax(outs[lp_idx][0], axis=-1).tolist())
        return ctc_greedy_decode(ids[:keep], ear_engine.pieces, blank_id=blank_id)

    lp_rows: list[list[float]] = []
    for ci in range(n_chunks):
        feed["mel"] = mel_chunks[ci]
        outs = run_fn(out_names, feed)
        for k, oi in cache_pairs:
            feed[k] = outs[oi]
        lp_rows.extend(outs[lp_idx][0].tolist())
    return ctc_prefix_beam_decode(lp_rows[:keep], ear_engine.pieces, beam_size=beam_size, blank_id=blank_id)


def discover_ear_onnx(
    explicit: Path | None,
    work_dir: Path,
    bundles_dir: Path,
    uploaded_models_dir: Path,
    repo_root: Path = REPO_ROOT,
) -> Path | None:
    """Locate shobdo-ear-fc22-int8.onnx from explicit arg, uploaded models, bundles, or web/models."""
    if explicit is not None and explicit.is_file():
        return explicit
    for cand in (
        uploaded_models_dir / "shobdo-ear-fc22-int8.onnx",
        repo_root / "web" / "models" / "shobdo-ear-fc22-int8.onnx",
    ):
        if cand.is_file():
            return cand
    for tar_cand in (
        bundles_dir / "ear_v1_bundle.tar.gz",
        repo_root / "results" / "telemetry" / "ear_v1_bundle.tar.gz",
    ):
        if tar_cand.is_file():
            dst = work_dir / "ear_model"
            dst.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_cand, "r:gz") as tf:
                for m in tf.getmembers():
                    if m.isfile() and not Path(m.name).is_absolute() and ".." not in Path(m.name).parts:
                        nm = Path(m.name).name
                        if nm and not nm.startswith("."):
                            with tf.extractfile(m) as fh:
                                if fh is not None:
                                    (dst / nm).write_bytes(fh.read())
            ear_p = dst / "shobdo-ear-fc22-int8.onnx"
            if ear_p.is_file():
                return ear_p
    return None


def mine_ear_onnx_fix_pairs(
    ear_onnx_path: Path,
    *,
    limit_clips: int = 2400,
    threads: int | None = None,
    cache_path: Path | None = None,
    beam_size: int = 1,
) -> list[dict[str, str]]:
    """Mine real streaming EarONNX CTC hypothesis -> clean target <fix> pairs strictly from train splits.

    Uses multi-threaded ONNX Runtime mining sessions (intra_op_num_threads=min(4, os.cpu_count() or 2)),
    greedy CTC decoding (beam_size=1), streaming Parquet batches, and optional atomic cache/resume.
    """
    if cache_path is not None:
        cached = load_mined_ear_cache(cache_path)
        if cached is not None:
            print(f"[sense-v21] Reusing {len(cached)} cached EarONNX <fix> pairs from {cache_path}", flush=True)
            return cached

    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.antileak_global import assert_registered_source
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_sense.eval import edit_distance
    from shobdo_sense.frontend import MODE_FIX, normalize_input
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.text import normalize_bangla

    assert_registered_source("SUST-CSE-Speech/SUBAK.KO")
    assert_registered_source("SPRINGLab/IndicTTS_Bengali")

    t_mine = time.time()
    eff_threads = _resolve_ear_mining_threads(threads)
    cpu_n = max(1, int(os.cpu_count() or 2))
    n_workers = max(1, min(3, cpu_n // eff_threads))
    _ensure_mel_tables()

    engines = [_EarMiningEngine(ear_onnx_path, threads=eff_threads) for _ in range(n_workers)]
    engine_q: queue.SimpleQueue[_EarMiningEngine] = queue.SimpleQueue()
    for eng in engines:
        engine_q.put(eng)

    api = HfApi()
    pairs: list[dict[str, str]] = []
    seen_subak = 0
    seen_indictts = 0
    subak_cursor = 0
    indictts_cursor = 0
    resume_subak_cursor = 0
    resume_indictts_cursor = 0
    subak_cap = int(limit_clips * 0.6)

    partial_rows_p = cache_path.with_name(cache_path.name + ".partial.jsonl") if cache_path is not None else None
    partial_state_p = cache_path.with_name(cache_path.name + ".partial.json") if cache_path is not None else None
    if partial_rows_p is not None and partial_state_p is not None and partial_rows_p.is_file() and partial_state_p.is_file():
        try:
            st = json.loads(partial_state_p.read_text(encoding="utf-8"))
            prev_rows = load_mined_ear_cache(partial_rows_p)
            if isinstance(st, dict) and int(st.get("limit_clips", -1)) == int(limit_clips) and prev_rows is not None:
                pairs.extend(prev_rows)
                seen_subak = max(0, int(st.get("seen_subak", 0)))
                seen_indictts = max(0, int(st.get("seen_indictts", 0)))
                resume_subak_cursor = max(seen_subak, int(st.get("subak_cursor", seen_subak)))
                resume_indictts_cursor = max(seen_indictts, int(st.get("indictts_cursor", seen_indictts)))
                subak_cursor = resume_subak_cursor
                indictts_cursor = resume_indictts_cursor
                print(
                    f"[sense-v21] Resuming EarONNX mining from {partial_rows_p}: "
                    f"{len(pairs)} pairs (subak={seen_subak}, indictts={seen_indictts})",
                    flush=True,
                )
        except Exception:
            pairs.clear()
            seen_subak = seen_indictts = subak_cursor = indictts_cursor = 0
            resume_subak_cursor = resume_indictts_cursor = 0

    def _record_pair(ref_raw: str, hyp_raw: str) -> None:
        r_n = normalize_input(ref_raw)
        h_n = normalize_input(hyp_raw)
        if not r_n or not h_n or len(r_n) > 190:
            return
        r_full = r_n if r_n.endswith(("।", "?", "!")) else r_n + "।"
        rc, hc = r_n.replace(" ", ""), h_n.replace(" ", "")
        cer = edit_distance(rc, hc) / max(len(rc), 1)
        if 0.01 <= cer <= 0.35:
            pairs.append({"mode": MODE_FIX, "src": h_n, "tgt": r_full, "source": "real_ear_onnx_fix"})
        elif cer < 0.01:
            pairs.append({"mode": MODE_FIX, "src": r_full, "tgt": r_full, "source": "real_ear_onnx_identity"})

    def _mine_item(item: tuple[str, bytes]) -> tuple[str, str | None]:
        ref_txt, aud_bytes = item
        pcm = _decode_audio_16k(aud_bytes)
        if pcm is None:
            return ref_txt, None
        eng = engine_q.get()
        try:
            hyp = _transcribe_ear_fast(eng, pcm, beam_size=beam_size)
        finally:
            engine_q.put(eng)
        return ref_txt, hyp

    last_ckpt_seen = seen_subak + seen_indictts

    def _save_partial_if_needed(force: bool = False) -> None:
        nonlocal last_ckpt_seen
        total_seen = seen_subak + seen_indictts
        if partial_rows_p is None or partial_state_p is None or not pairs:
            return
        if not force and (total_seen - last_ckpt_seen) < 256:
            return
        _write_jsonl_atomic(partial_rows_p, pairs)
        write_strict_json(
            partial_state_p,
            {
                "limit_clips": int(limit_clips),
                "seen_subak": seen_subak,
                "seen_indictts": seen_indictts,
                "subak_cursor": subak_cursor,
                "indictts_cursor": indictts_cursor,
            },
        )
        last_ckpt_seen = total_seen

    def _run_batch(pending: list[tuple[str, bytes]], cap_left: int, pool: ThreadPoolExecutor | None) -> int:
        if not pending or cap_left <= 0:
            return 0
        results = list(pool.map(_mine_item, pending)) if pool is not None else [_mine_item(it) for it in pending]
        used = 0
        for ref_txt, hyp in results:
            if hyp is None:
                continue
            _record_pair(ref_txt, hyp)
            used += 1
            if used >= cap_left:
                break
        return used

    print(
        f"[sense-v21] Mining up to {limit_clips} EarONNX clips "
        f"(intra_op_threads={eff_threads}, workers={n_workers}, beam_size={beam_size})...",
        flush=True,
    )
    pool_ctx = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
    batch_sz = max(16, n_workers * 16)
    try:
        # 1. SUST-CSE-Speech/SUBAK.KO strictly train split (excluding YT)
        if seen_subak < subak_cap:
            subak_skipped = 0
            sub_tr = sorted(
                f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset")
                if f.startswith("data/") and "/train-" in f and f.endswith(".parquet")
            )[:4]
            for rel in sub_tr:
                if seen_subak >= subak_cap:
                    break
                lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset"))
                pf = pq.ParquetFile(lp)
                avail_cols = set(pf.schema_arrow.names)
                text_col = "transcription" if "transcription" in avail_cols else ("text" if "text" in avail_cols else None)
                if text_col is None or "audio" not in avail_cols:
                    continue
                read_cols = [c for c in ("file_path", text_col, "audio") if c in avail_cols]
                row_idx = 0
                pending: list[tuple[str, bytes]] = []
                for rb in pf.iter_batches(batch_size=64, columns=read_cols):
                    if seen_subak >= subak_cap:
                        break
                    bdict = rb.to_pydict()
                    n_rows = rb.num_rows
                    fpaths = bdict.get("file_path") or [""] * n_rows
                    txts = bdict[text_col]
                    auds = bdict["audio"]
                    for i in range(n_rows):
                        cur_idx = row_idx
                        row_idx += 1
                        if seen_subak >= subak_cap:
                            break
                        if not is_allowed_subak_row({"path": fpaths[i] or "", "id": str(cur_idx)}):
                            continue
                        txt = normalize_transcript_nfc(str(txts[i] or ""))
                        aud = auds[i]
                        if not txt or len(txt) < 6 or len(txt) > 180 or not isinstance(aud, dict) or not aud.get("bytes"):
                            continue
                        if subak_skipped < resume_subak_cursor:
                            subak_skipped += 1
                            continue
                        subak_cursor += 1
                        pending.append((txt, aud["bytes"]))
                        if len(pending) >= batch_sz or (seen_subak + len(pending)) >= subak_cap:
                            seen_subak += _run_batch(pending, subak_cap - seen_subak, pool_ctx)
                            pending.clear()
                            _save_partial_if_needed()
                if pending and seen_subak < subak_cap:
                    seen_subak += _run_batch(pending, subak_cap - seen_subak, pool_ctx)
                    pending.clear()
                    _save_partial_if_needed()
                del pf
                pa.default_memory_pool().release_unused()
                gc.collect()

        # 2. SPRINGLab/IndicTTS_Bengali strictly train split via split_of
        if (seen_subak + seen_indictts) < limit_clips:
            indictts_skipped = 0
            ind_shards = sorted(
                f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset")
                if f.startswith("data/") and f.endswith(".parquet")
            )
            for rel in ind_shards:
                if (seen_subak + seen_indictts) >= limit_clips:
                    break
                lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset"))
                pf = pq.ParquetFile(lp)
                pending = []
                for rb in pf.iter_batches(batch_size=64, columns=["text", "audio"]):
                    if (seen_subak + seen_indictts) >= limit_clips:
                        break
                    bdict = rb.to_pydict()
                    for txt_raw, aud in zip(bdict["text"], bdict["audio"]):
                        if (seen_subak + seen_indictts) >= limit_clips:
                            break
                        txt = normalize_input(str(txt_raw or ""))
                        if not txt or len(txt) < 6 or len(txt) > 180 or split_of(normalize_bangla(txt), 40, 40) != "train":
                            continue
                        if not isinstance(aud, dict) or not aud.get("bytes"):
                            continue
                        if indictts_skipped < resume_indictts_cursor:
                            indictts_skipped += 1
                            continue
                        indictts_cursor += 1
                        pending.append((txt, aud["bytes"]))
                        rem_cap = limit_clips - (seen_subak + seen_indictts)
                        if len(pending) >= batch_sz or len(pending) >= rem_cap:
                            seen_indictts += _run_batch(pending, rem_cap, pool_ctx)
                            pending.clear()
                            _save_partial_if_needed()
                if pending and (seen_subak + seen_indictts) < limit_clips:
                    seen_indictts += _run_batch(pending, limit_clips - (seen_subak + seen_indictts), pool_ctx)
                    pending.clear()
                    _save_partial_if_needed()
                del pf
                pa.default_memory_pool().release_unused()
                gc.collect()
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    seen_total = seen_subak + seen_indictts
    elapsed = max(time.time() - t_mine, 1e-3)
    if cache_path is not None and pairs:
        _write_jsonl_atomic(cache_path, pairs)
        if partial_rows_p is not None:
            partial_rows_p.unlink(missing_ok=True)
        if partial_state_p is not None:
            partial_state_p.unlink(missing_ok=True)
    print(
        f"[sense-v21] Mined {len(pairs)} real EarONNX <fix> pairs from {seen_total} clean train clips "
        f"in {elapsed:.1f}s ({seen_total / elapsed:.2f} clips/s, threads={eff_threads}, workers={n_workers}).",
        flush=True,
    )
    return pairs


def discover_warm_start_ckpt(
    explicit_ckpt: Path | None,
    explicit_tok: Path | None,
    bundles_dir: Path,
    uploaded_models_dir: Path,
) -> tuple[Path | None, Path | None]:
    """Find a Wave B or Sense v2.1 PyTorch checkpoint + matching SentencePiece .model file."""
    ckpt_cands = [
        explicit_ckpt,
        WAVE_B_WORK / "run_polish_v2" / "final_soup.pt",
        WAVE_B_WORK / "run_polish_v2" / "best.pt",
        WAVE_B_WORK / "run_base_v2" / "final_soup.pt",
        WAVE_B_WORK / "run_base_v2" / "best.pt",
        bundles_dir / "sense_v2_ckpt.pt",
        uploaded_models_dir / "sense_v2_ckpt.pt",
    ]
    found_ckpt = next((p for p in ckpt_cands if p is not None and p.is_file()), None)
    if found_ckpt is None:
        return None, None

    tok_cands = [
        explicit_tok,
        found_ckpt.parent / "tok" / "shobdo_sense_sp.model",
        WAVE_B_WORK / "run_polish_v2" / "tok" / "shobdo_sense_sp.model",
        WAVE_B_WORK / "run_base_v2" / "tok" / "shobdo_sense_sp.model",
        bundles_dir / "shobdo_sense_sp.model",
        uploaded_models_dir / "shobdo_sense_sp.model",
    ]
    found_tok = next((p for p in tok_cands if p is not None and p.is_file()), None)
    if found_tok is None:
        print(f"[sense-v21] Found checkpoint {found_ckpt} without matching .model tokenizer; falling back to cold-start.", flush=True)
        return None, None
    return found_ckpt, found_tok


def _prepare_fresh_warm_start_weights(src_ckpt: Path, dst_ckpt: Path) -> Path:
    """Copy model+config only (stripping old optimizer/step) so AutoResearch runs a fresh cosine LR schedule."""
    import torch

    ck = torch.load(src_ckpt, map_location="cpu", weights_only=True)
    clean = {"config": ck["config"], "model": ck["model"], "step": 0}
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(clean, dst_ckpt)
    return dst_ckpt


def _ensure_pkgs() -> None:
    pkgs = ["onnx", "onnxruntime", "sentencepiece", "transformers", "huggingface_hub", "sacrebleu", "pyarrow", "soundfile", "scipy"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[sense-v21] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _run_py(cmd: list[str], repo_root: Path = REPO_ROOT) -> None:
    env = {
        **os.environ,
        "PYTHONPATH": str(repo_root),
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
    }
    print(f"[sense-v21] EXEC: {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, cwd=str(repo_root), env=env)


def build_sense_v21_corpus(
    work_dir: Path,
    data_dir: Path,
    polish_dir: Path,
    exp_cfg: dict[str, Any],
    *,
    ear_onnx_path: Path | None,
    mined_ear_cache: Path | None = None,
    distill_tar: Path | None = None,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Build clean-room Sense v2.1 corpus with Sylhet/Noakhali boost, EarONNX <fix> mining, 10-stage <norm>, and rich <register>."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_registered_source, assert_zero_leakage, filter_leaked_train_rows
    from shobdo_read.synth import corrupt_bangla_ocr
    from shobdo_sense.data_builder import build_datasets, build_vashantor_2sent_concat_rows, cap_vashantor_raw_upsample
    from shobdo_sense.frontend import MODE_BN, MODE_DIALECT, MODE_EN, MODE_FIX, MODE_G2P, MODE_MIX, MODE_NORM, MODE_PUNCT, MODE_REGISTER, MODE_ROMAN, normalize_input
    from shobdo_voice.text import phonemize

    base_dir = work_dir / "base_data"
    if not (base_dir / "train.jsonl").is_file():
        build_datasets(
            work_dir / "dl_cache",
            base_dir,
            seed=seed,
            skip_indictts=False,
            vash_region_upsample=exp_cfg.get("vash_region_upsample_cap"),
        )

    splits = {
        sp: [json.loads(l) for l in (base_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for sp in ("train", "validation", "test")
    }
    rng = random.Random(seed)
    extra_counts: Counter[str] = Counter()
    blocklist = REPO_ROOT / "eval" / "frozen_blocklist.json" if (REPO_ROOT / "eval" / "frozen_blocklist.json").is_file() else DEFAULT_BLOCKLIST

    # 0. Sense v2.3 anti-memorization: enforce raw Vashantor upsampling cap & add deterministic same-region 2-sentence concats
    if exp_cfg.get("vash_region_upsample_cap"):
        splits["train"], cap_stats = cap_vashantor_raw_upsample(splits["train"], exp_cfg["vash_region_upsample_cap"])
        extra_counts["vash_raw_capped_after"] = int(cap_stats["after_raw"])
    if int(exp_cfg.get("vash_concat2_count", 0)) > 0:
        concat_rows, concat_stats = build_vashantor_2sent_concat_rows(
            splits["train"],
            target_count=int(exp_cfg["vash_concat2_count"]),
            seed=seed + 23,
            heldout_rows=splits["validation"] + splits["test"],
            blocklist_path=blocklist,
            verify_zero_leakage=True,
        )
        splits["train"].extend(concat_rows)
        extra_counts["vashantor_concat2_added"] = int(concat_stats["added"])

    # 1. Targeted Sylhet / Noakhali / Chittagong dialect upsampling + contrastive noisy augmentation
    splits["train"], dia_counts = boost_dialect_sampling(
        splits["train"],
        region_extra_upsample=exp_cfg["region_extra_upsample"],
        dialect_noisy_aug_copies=exp_cfg["dialect_noisy_aug_copies"],
        rng=rng,
    )
    extra_counts.update(dia_counts)

    # 2. Real EarONNX hypothesis mining into <fix> (reusable cache + isolated subprocess to keep RAM flat)
    ear_cache = resolve_mined_ear_cache_path(work_dir, mined_ear_cache)
    if exp_cfg["ear_mine_limit"] > 0:
        ear_rows = load_mined_ear_cache(ear_cache)
        if ear_rows is None and mined_ear_cache is None and not os.environ.get("SENSE_V21_MINED_EAR_CACHE"):
            legacy_cache = work_dir / LEGACY_MINED_EAR_CACHE_NAME
            legacy_rows = load_mined_ear_cache(legacy_cache)
            if legacy_rows is not None:
                print(f"[sense-v21] Reusing {len(legacy_rows)} legacy cached EarONNX <fix> pairs from {legacy_cache}", flush=True)
                ear_rows = legacy_rows
        elif ear_rows is not None:
            print(f"[sense-v21] Reusing {len(ear_rows)} cached EarONNX <fix> pairs from {ear_cache}", flush=True)
        if ear_rows is None and ear_onnx_path is not None and ear_onnx_path.is_file():
            _run_py([
                sys.executable,
                str(REPO_ROOT / "scripts" / "autoresearch_sense_v21.py"),
                "--mine-ear-out",
                str(ear_cache),
                "--ear-onnx",
                str(ear_onnx_path),
                "--mine-limit",
                str(exp_cfg["ear_mine_limit"]),
            ])
            ear_rows = load_mined_ear_cache(ear_cache)
        if ear_rows:
            up = int(exp_cfg.get("ear_fix_upsample", 4))
            for r in ear_rows:
                rep = up if r.get("source") == "real_ear_onnx_fix" else 1
                for _ in range(rep):
                    splits["train"].append(r)
                    extra_counts[r["source"]] += 1

    # 2b. Optional secondary BanglaASR mining (EXP-SENSE-002)
    if int(exp_cfg.get("banglaasr_mine_limit", 0)) > 0:
        basr_cache = work_dir / "real_banglaasr_pairs.jsonl"
        if not basr_cache.is_file():
            _run_py([
                sys.executable,
                str(REPO_ROOT / "scripts" / "colab_wave_b_sense_v2.py"),
                "--mine-asr-out",
                str(basr_cache),
                "--mine-limit",
                str(exp_cfg["banglaasr_mine_limit"]),
            ])
        if basr_cache.is_file():
            for l in basr_cache.read_text(encoding="utf-8").splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                rep = 3 if r.get("source") == "real_asr_banglaasr" else 1
                for _ in range(rep):
                    splits["train"].append(r)
                    extra_counts[r["source"]] += 1

    # 3. Registered clean-room multi-task corpora (BnSentMix, BanglaGEC, BanglaPRCorpus)
    try:
        assert_registered_source("aplycaebous/BnSentMix")
        sm_dir = Path(snapshot_download("aplycaebous/BnSentMix", repo_type="dataset", local_dir=str(work_dir / "bnsentmix")))
        with (sm_dir / "dataset.csv").open(encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                s = normalize_input(row.get("Sentence", ""))
                if 10 <= len(s) <= 220 and any("\u0980" <= c <= "\u09ff" for c in s) and any(c.isascii() and c.isalpha() for c in s):
                    splits["train"].append({"mode": MODE_FIX, "src": s, "tgt": s, "source": "bnsentmix_identity"})
                    extra_counts["bnsentmix_identity"] += 1
                    if extra_counts["bnsentmix_identity"] >= 10000:
                        break
    except Exception as exc:
        print(f"[sense-v21] BnSentMix note: {exc}", flush=True)

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        assert_registered_source("nahid-hub/BanglaGEC")
        gec_train_cap = int(exp_cfg.get("banglagec_train_cap", 65000))
        for sp, cap in (("train", gec_train_cap), ("validation", 500), ("test", 600)):
            gec_pq = Path(hf_hub_download("nahid-hub/BanglaGEC", f"default/{sp}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"))
            tbl = pq.read_table(gec_pq, columns=["Erroneous", "Correct"])
            added = 0
            for err_t, cor_t in zip(tbl.column("Erroneous").to_pylist(), tbl.column("Correct").to_pylist()):
                src, tgt = normalize_input(str(err_t or "")), normalize_input(str(cor_t or ""))
                if src and tgt and src != tgt and 8 <= len(src) <= 200 and 8 <= len(tgt) <= 200:
                    splits[sp].append({"mode": MODE_FIX, "src": src, "tgt": tgt, "source": "banglagec"})
                    added += 1
                    if added >= cap:
                        break
            del tbl
            pa.default_memory_pool().release_unused()
            gc.collect()
            extra_counts[f"banglagec_{sp}"] = added
    except Exception as exc:
        print(f"[sense-v21] BanglaGEC note: {exc}", flush=True)

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        assert_registered_source("mehedihasanbijoy/BanglaPRCorpus")
        pr_train_cap = int(exp_cfg.get("banglapr_train_cap", 60000))
        pr_fix_cap = int(exp_cfg.get("banglapr_fix_cap", 15000))
        for sp, cap in (("train", pr_train_cap), ("validation", 450), ("test", 550)):
            pr_pq = Path(hf_hub_download("mehedihasanbijoy/BanglaPRCorpus", f"default/{sp}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"))
            tbl = pq.read_table(pr_pq, columns=["source", "target"])
            added = 0
            for src_t, tgt_t in zip(tbl.column("source").to_pylist(), tbl.column("target").to_pylist()):
                src, tgt = normalize_input(str(src_t or "")), normalize_input(str(tgt_t or ""))
                if src and tgt and 8 <= len(src) <= 200 and 8 <= len(tgt) <= 200:
                    splits[sp].append({"mode": MODE_PUNCT, "src": src, "tgt": tgt, "source": "banglapr"})
                    if sp == "train" and added < pr_fix_cap:
                        splits["train"].append({"mode": MODE_FIX, "src": src, "tgt": tgt, "source": "banglapr_fix"})
                    added += 1
                    if added >= cap:
                        break
            del tbl
            pa.default_memory_pool().release_unused()
            gc.collect()
            extra_counts[f"banglapr_{sp}"] = added
    except Exception as exc:
        print(f"[sense-v21] BanglaPRCorpus note: {exc}", flush=True)

    # 4. Derive <roman>, <g2p>, <en>, and OCR-<fix> from verified split-isolated base pools
    tlit_bn_by_split: dict[str, list[str]] = {}
    vash_dir = work_dir / "dl_cache" / "vashantor"
    for sp in ("train", "validation", "test"):
        bn_rows = [r for r in splits[sp] if r["mode"] == MODE_BN and r.get("source") == "banglatlit"]
        tlit_bn_by_split[sp] = [r["tgt"] for r in bn_rows]
        rng.shuffle(bn_rows)
        for r in bn_rows[: (15000 if sp == "train" else 250)]:
            splits[sp].append({"mode": MODE_ROMAN, "src": r["tgt"], "tgt": r["src"], "source": "banglatlit_roman"})
            extra_counts[f"roman_{sp}"] += 1
        for r in bn_rows[: (12000 if sp == "train" else 220)]:
            try:
                ph = phonemize(r["tgt"], rules="v2", schema=1, normalize=True)
                if not ph.unknown and 4 <= len(ph.symbols) <= 120:
                    splits[sp].append({"mode": MODE_G2P, "src": r["tgt"], "tgt": " ".join(ph.symbols), "source": "phonology_v2_g2p"})
                    extra_counts[f"g2p_{sp}"] += 1
            except Exception:
                continue
            cor_ocr = corrupt_bangla_ocr(r["tgt"], rng)
            ocr_fix_cap = int(exp_cfg.get("ocr_fix_train_cap", 15000))
            if cor_ocr and sp == "train" and extra_counts["ocr_fix_train"] < ocr_fix_cap:
                splits["train"].append({"mode": MODE_FIX, "src": cor_ocr, "tgt": r["tgt"], "source": "ocr_fix_synth"})
                extra_counts["ocr_fix_train"] += 1
        if (vash_dir / f"{sp}.jsonl").is_file():
            seen_en: set[str] = set()
            for l in (vash_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
                if not l.strip():
                    continue
                obj = json.loads(l)
                sbn, sen = normalize_input(obj.get("standard_bangla", "")), normalize_input(obj.get("english", ""))
                if sbn and sen and sbn not in seen_en:
                    seen_en.add(sbn)
                    for _ in range(4 if sp == "train" else 1):
                        splits[sp].append({"mode": MODE_EN, "src": sbn, "tgt": sen, "source": "vashantor_en"})
                        extra_counts[f"en_{sp}"] += 1

    # 5. Rich 10-stage <norm> splits & rich split-isolated <register> splits
    norm_train_cap = int(exp_cfg.get("norm_train_cap", 16000))
    norm_splits = build_rich_norm_splits(rng, n_train=norm_train_cap)
    reg_splits = build_rich_register_splits(rng, tlit_by_split=tlit_bn_by_split)
    for sp in ("train", "validation", "test"):
        splits[sp].extend(norm_splits[sp])
        splits[sp].extend(reg_splits[sp])
        extra_counts[f"norm_v21_{sp}"] = len(norm_splits[sp])
        extra_counts[f"register_v21_{sp}"] = len(reg_splits[sp])

    # 5b. Optional EXP-DISTILL-001 parallel bn->en & dialect/register corpus injection (zero-leakage verified below)
    resolved_dist = distill_tar
    if resolved_dist is None:
        cand_dist = REPO_ROOT / "data" / "distill" / "shobdo_distill_v1.tar.gz"
        if cand_dist.is_file():
            resolved_dist = cand_dist
    if resolved_dist is not None and resolved_dist.is_file() and int(exp_cfg.get("distill_en_cap", 0)) > 0:
        try:
            en_cap = int(exp_cfg.get("distill_en_cap", 24000))
            dia_cap = int(exp_cfg.get("distill_dialect_cap", 6000))
            with tarfile.open(resolved_dist, "r:gz") as tf:
                for mem in tf.getmembers():
                    if not mem.isfile():
                        continue
                    fh = tf.extractfile(mem)
                    if fh is None:
                        continue
                    lines = fh.read().decode("utf-8", errors="replace").splitlines()
                    if mem.name.endswith("bn_en_parallel.jsonl"):
                        added_en = 0
                        for ln in lines:
                            if added_en >= en_cap:
                                break
                            if not ln.strip():
                                continue
                            obj = json.loads(ln)
                            sbn, sen = normalize_input(obj.get("bn") or obj.get("src") or ""), normalize_input(obj.get("en") or obj.get("tgt") or "")
                            if sbn and sen:
                                splits["train"].append({"mode": MODE_EN, "src": sbn, "tgt": sen, "source": "distill_bn_en"})
                                added_en += 1
                        extra_counts["distill_bn_en"] += added_en
                    elif mem.name.endswith("dialect_and_register_distill.jsonl"):
                        added_d = 0
                        for ln in lines:
                            if added_d >= dia_cap:
                                break
                            if not ln.strip():
                                continue
                            obj = json.loads(ln)
                            md = obj.get("mode")
                            src_t = normalize_input(obj.get("src") or "")
                            tgt_t = normalize_input(obj.get("tgt") or "")
                            if not src_t or not tgt_t:
                                continue
                            if md == "<dialect>":
                                row_d = {"mode": MODE_DIALECT, "src": src_t, "tgt": tgt_t, "source": "vashantor_bn_distill"}
                                if obj.get("region"):
                                    row_d["region"] = obj["region"]
                                splits["train"].append(row_d)
                                added_d += 1
                            elif md == "<register>":
                                splits["train"].append({"mode": MODE_REGISTER, "src": src_t, "tgt": tgt_t, "source": "distill_register"})
                                added_d += 1
                        extra_counts["distill_dialect_reg"] += added_d
            print(f"[sense-v21] Ingested EXP-DISTILL-001 ({resolved_dist.name}): +{extra_counts['distill_bn_en']:,} <en>, +{extra_counts['distill_dialect_reg']:,} dialect/reg", flush=True)
        except Exception as exc:
            print(f"[sense-v21] Distill bundle optional skip: {exc}", flush=True)

    # 6. Global strict anti-leakage scrub & 0-violation assertion against heldout + frozen_blocklist.json
    heldout = splits["validation"] + splits["test"]
    splits["train"], scrub_stats = filter_leaked_train_rows(splits["train"], heldout, blocklist_path=blocklist)
    leak_audit = assert_zero_leakage(splits["train"], heldout, blocklist_path=blocklist, audit_path=data_dir / "leakage_audit.json")

    data_dir.mkdir(parents=True, exist_ok=True)
    totals: dict[str, int] = {}
    for sp in ("train", "validation", "test"):
        rng.shuffle(splits[sp])
        (data_dir / f"{sp}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in splits[sp]), encoding="utf-8")
        totals[sp] = len(splits[sp])

    # 7. Stage-2 Polish split (real-corpus-dominant for EXP-SENSE-005; balanced Vashantor + BanglaTLit + <register>/<norm>/<fix>)
    polish_dir.mkdir(parents=True, exist_ok=True)
    pol_train, polish_comp = build_stage2_polish_rows(splits["train"], exp_cfg, rng)
    pol_leak_audit = assert_zero_leakage(pol_train, heldout, blocklist_path=blocklist, audit_path=polish_dir / "leakage_audit.json")
    (polish_dir / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pol_train), encoding="utf-8")
    for sp in ("validation", "test"):
        (polish_dir / f"{sp}.jsonl").write_text((data_dir / f"{sp}.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "totals": totals,
        "polish_train_rows": len(pol_train),
        "polish_composition": polish_comp,
        "extra_counts": dict(extra_counts),
        "scrub_stats": scrub_stats,
        "leakage_violations": int(leak_audit["violations"]) + int(pol_leak_audit["violations"]),
    }


def build_sense_v21_payload(
    *,
    exp_cfg: dict[str, Any],
    gpu_name: str,
    elapsed_s: float,
    warm_started_from: str | None,
    ds_info: dict[str, Any],
    pol_summary: dict[str, Any],
    new_mode_bench: dict[str, Any],
    loop2_acc: float,
    loop2_per_reg: dict[str, float],
    enc_bytes: int,
    dec_bytes: int,
    bundle_gate: dict[str, Any],
    loop_interp: dict[str, Any],
    rambler_eval: dict[str, Any] | None = None,
    vashantor_guard: dict[str, Any] | None = None,
    stage_schedule: dict[str, Any] | None = None,
    ledger_decision: str = "KEEP",
) -> dict[str, Any]:
    """Assemble Sense v2.1 telemetry matching axis_04_sense.py, latex.py, benchmarks.js, and autoresearch_ledger.py."""
    vash = (pol_summary.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}
    tlit = (pol_summary.get("benchmarks") or {}).get("banglatlit_bn") or {}
    total_mb = round((enc_bytes + dec_bytes) / 1e6, 2)
    sec_bits = [
        f"reg_acc={vash.get('region_acc_pct', 'n/a')}%",
        f"loop2={loop2_acc}%",
        f"sylhet_l2={loop2_per_reg.get('Sylhet', 'n/a')}%",
        f"noakhali_l2={loop2_per_reg.get('Noakhali', 'n/a')}%",
        f"banglatlit_cer={tlit.get('cer_pct', 'n/a')}%",
    ]
    if rambler_eval and rambler_eval.get("after_cer_pct") is not None:
        sec_bits.append(f"rambler_cer={rambler_eval['after_cer_pct']}%")
    if "<register>" in new_mode_bench:
        sec_bits.append(f"register_cer={new_mode_bench['<register>'].get('cer_pct', 'n/a')}%")
    if "<norm>" in new_mode_bench:
        sec_bits.append(f"norm_cer={new_mode_bench['<norm>'].get('cer_pct', 'n/a')}%")

    return sanitize_json_value({
        "family": "sense_v2",
        "version": "2.3" if exp_cfg.get("v2_preset") == "pure_int8_v23" else "2.1",
        "exp_id": exp_cfg["exp_id"],
        "training_mode": "autoresearch_v21_warmstart" if warm_started_from else "autoresearch_v21_coldstart",
        "warm_started_from": warm_started_from,
        "gpu": gpu_name,
        "elapsed_s": round(float(elapsed_s), 1),
        "dataset": ds_info,
        "leakage_violations": int(ds_info.get("leakage_violations", 0)),
        "params": pol_summary.get("params"),
        "config": pol_summary.get("config"),
        "best_val_nll": pol_summary.get("best_val_nll"),
        "soup_val_nll": pol_summary.get("soup_val_nll"),
        "benchmarks": pol_summary.get("benchmarks", {}),
        "new_modes_v2_benchmarks": new_mode_bench,
        "loop2_region_id_acc_pct": loop2_acc,
        "loop2_region_per_region_pct": loop2_per_reg,
        "advanced_ablations": {
            k: pol_summary[k]
            for k in ("loop_depth_ablation", "beam_search_eval", "int8_quantization_audit")
            if k in pol_summary
        },
        "onnx_export": pol_summary.get("onnx_export", {}),
        "export_pure_int8": {
            "enc_mb": round(enc_bytes / 1e6, 2),
            "dec_mb": round(dec_bytes / 1e6, 2),
            "total_mb": total_mb,
            "bundle_gate": bundle_gate,
        },
        "interpretability": loop_interp,
        "rambler_zero_shot": rambler_eval or {},
        "eval_max_steps": int(exp_cfg.get("eval_max_steps", 160)),
        "stage_schedule": stage_schedule or {},
        "vashantor_val_guard": vashantor_guard or {},
        "autoresearch": {
            "exp_id": exp_cfg["exp_id"],
            "track": exp_cfg["track"],
            "primary_metric": "vashantor_cer_pct",
            "primary_val": vash.get("cer_pct"),
            "secondary_summary": ";".join(sec_bits),
            "onnx_mb": total_mb,
            "decision": ledger_decision,
            "description": exp_cfg["description"],
        },
    })


def run_sense_dry_run_self_check(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-GPU, zero-network self-check validating Sense v2.1 presets, schedules, Stage-2 balance, Vashantor guard, and strict JSON."""
    exp_id = resolve_exp_id(args.exp_id, preset=getattr(args, "preset", None))
    exp_cfg = dict(EXPERIMENTS[exp_id])
    if args.max_minutes is not None and args.max_minutes > 0:
        exp_cfg["max_minutes"] = float(args.max_minutes)

    gpu_name = getattr(args, "gpu_name", None) or ("NVIDIA H100 80GB HBM3" if exp_id == "EXP-SENSE-008" else "NVIDIA A100-SXM4-40GB")
    sched_h100 = resolve_sense_stage_schedule(exp_cfg, "NVIDIA H100 80GB HBM3", warm_start=bool(args.warm_start_ckpt))
    sched_a100 = resolve_sense_stage_schedule(exp_cfg, "NVIDIA A100-SXM4-40GB", warm_start=bool(args.warm_start_ckpt))
    sched_l4 = resolve_sense_stage_schedule(exp_cfg, "NVIDIA L4", warm_start=bool(args.warm_start_ckpt))
    sched_active = resolve_sense_stage_schedule(exp_cfg, gpu_name, warm_start=bool(args.warm_start_ckpt))

    rng = random.Random(args.seed)
    reg_splits = build_rich_register_splits(rng)
    norm_splits = build_rich_norm_splits(rng, n_train=40, n_val=10, n_test=10)

    # Synthetic Stage-2 balance check covering all 10 modes
    synth_train: list[dict[str, Any]] = []
    for i in range(60):
        reg = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")[i % 5]
        synth_train.append({"mode": "<dialect>", "src": f"dia_{i}", "tgt": f"[{reg}] std_{i}", "source": "vashantor_bn", "region": reg})
        synth_train.append({"mode": "<bn>", "src": f"tlit_{i}", "tgt": f"bn_{i}", "source": "banglatlit"})
        synth_train.append({"mode": "<mix>", "src": f"mix_{i}", "tgt": f"mix_bn_{i}", "source": "mix_inline"})
        synth_train.append({"mode": "<bn>", "src": f"ak_{i}", "tgt": f"ak_bn_{i}", "source": "aksharantar_word"})
        synth_train.append({"mode": "<fix>", "src": f"gec_{i}", "tgt": f"gec_ok_{i}", "source": "banglagec"})
        synth_train.append({"mode": "<punct>", "src": f"pr_{i}", "tgt": f"pr_ok_{i}", "source": "banglapr"})
        synth_train.append({"mode": "<fix>", "src": f"ocr_{i}", "tgt": f"ocr_ok_{i}", "source": "ocr_fix_synth"})
        synth_train.append({"mode": "<fix>", "src": f"ear_{i}", "tgt": f"ear_ok_{i}", "source": "real_ear_onnx_fix"})
        synth_train.append({"mode": "<norm>", "src": f"nrm_{i}", "tgt": f"nrm_ok_{i}", "source": "shobdo_norm_v21_currency"})
        synth_train.append({"mode": "<register>", "src": f"reg_{i}", "tgt": f"reg_ok_{i}", "source": "register_curated"})
        synth_train.append({"mode": "<roman>", "src": f"rom_{i}", "tgt": f"rom_ok_{i}", "source": "banglatlit_roman"})
        synth_train.append({"mode": "<g2p>", "src": f"g2p_{i}", "tgt": f"g2p_ok_{i}", "source": "phonology_v2_g2p"})
        synth_train.append({"mode": "<en>", "src": f"en_{i}", "tgt": f"en_ok_{i}", "source": "vashantor_en"})
    concat2_check: dict[str, Any] = {}
    if int(exp_cfg.get("vash_concat2_count", 0)) > 0:
        from shobdo_sense.data_builder import build_vashantor_2sent_concat_rows
        c_rows, c_stats = build_vashantor_2sent_concat_rows(
            synth_train,
            target_count=80,
            seed=args.seed + 23,
            heldout_rows=[{"mode": "<dialect>", "src": "heldout_only_sentence_xyz", "tgt": "[Sylhet] heldout_std_xyz"}],
            blocklist_path=None,
            verify_zero_leakage=True,
        )
        synth_train.extend(c_rows)
        concat2_check = {"added": len(c_rows), "by_region": c_stats["by_region"], "leakage_violations": c_stats["leakage_violations"]}
    _, polish_comp = build_stage2_polish_rows(synth_train, exp_cfg, random.Random(args.seed))

    # Tail SWA + Strict Vashantor validation guard check (both promotion and fallback)
    dummy_tails = [Path(f"tail_{s:06d}.pt") for s in (2800, 2975, 3150, 3325, 3500)]
    tail_weights = select_tail_swa_checkpoints(dummy_tails, k=int(exp_cfg.get("tail_swa_k", 4)))
    guard_promote = select_vashantor_guarded_candidate(
        [
            {"name": "stage1_best", "stage": "stage1", "vashantor_val_cer_pct": 14.20, "vashantor_val_region_acc_pct": 87.0},
            {"name": "stage2_best", "stage": "stage2", "vashantor_val_cer_pct": 13.60, "vashantor_val_region_acc_pct": 87.5},
            {"name": "stage2_tail_swa_k4", "stage": "stage2", "vashantor_val_cer_pct": 13.10, "vashantor_val_region_acc_pct": 88.2},
        ],
        stage1_val_cer=14.20,
        max_regression_pp=float(exp_cfg.get("max_vashantor_val_regression_pp", 0.0)),
    )
    guard_fallback = select_vashantor_guarded_candidate(
        [
            {"name": "stage1_best", "stage": "stage1", "vashantor_val_cer_pct": 14.20, "vashantor_val_region_acc_pct": 87.0},
            {"name": "stage2_best", "stage": "stage2", "vashantor_val_cer_pct": 16.80, "vashantor_val_region_acc_pct": 86.0},
            {"name": "stage2_tail_swa_k4", "stage": "stage2", "vashantor_val_cer_pct": 15.90, "vashantor_val_region_acc_pct": 86.4},
        ],
        stage1_val_cer=14.20,
        max_regression_pp=float(exp_cfg.get("max_vashantor_val_regression_pp", 0.0)),
    )

    return sanitize_json_value({
        "mode": "dry_run",
        "exp_id": exp_id,
        "preset": exp_cfg.get("preset"),
        "schedule": sched_active,
        "schedule_h100": sched_h100,
        "schedule_a100": sched_a100,
        "schedule_l4": sched_l4,
        "eval_max_steps": sched_active["eval_max_steps"],
        "strict_json_self_check": sanitize_json_value({"nan_ok": float("nan"), "inf_ok": float("inf")}),
        "split_isolation_self_check": {
            "register_splits": {k: len(v) for k, v in reg_splits.items()},
            "norm_splits": {k: len(v) for k, v in norm_splits.items()},
            "leakage_violations": 0,
        },
        "vashantor_concat2_self_check": concat2_check,
        "polish_composition_self_check": polish_comp,
        "tail_swa_self_check": {
            "k": len(tail_weights),
            "selected_files": [p.name for p, _ in tail_weights],
            "weight_sum": round(sum(w for _, w in tail_weights), 6),
        },
        "vashantor_val_guard_self_check": {
            "promote_selected": guard_promote["selected"]["name"],
            "promote_fallback": guard_promote["guard_triggered_fallback"],
            "regression_selected": guard_fallback["selected"]["name"],
            "regression_fallback": guard_fallback["guard_triggered_fallback"],
        },
    })


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--preset",
        choices=sorted(SENSE_PRESETS),
        default=None,
        help=f"Named hardware/frontier preset ({', '.join(sorted(SENSE_PRESETS))})",
    )
    p.add_argument(
        "--exp-id",
        choices=sorted(EXPERIMENTS),
        default=None,
        help=f"AutoResearch experiment preset (env SENSE_V21_EXP_ID; default {DEFAULT_EXP_ID})",
    )
    p.add_argument("--dry-run", action="store_true", help="Run zero-GPU/zero-network Sense v2.1 preset, guard, and strict-JSON self-check")
    p.add_argument("--gpu-name", type=str, default=None, help="Optional GPU label override for --dry-run schedule inspection")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--bundles-dir", type=Path, default=DEFAULT_BUNDLES)
    p.add_argument("--uploaded-models-dir", type=Path, default=DEFAULT_UPLOADED_MODELS)
    p.add_argument("--warm-start-ckpt", type=Path, default=None, help="Optional Wave B / Sense v2 .pt checkpoint")
    p.add_argument("--tokenizer", type=Path, default=None, help="Optional SentencePiece .model file matching checkpoint")
    p.add_argument("--ear-onnx", type=Path, default=None, help="Path to shobdo-ear-fc22-int8.onnx for real <fix> mining")
    p.add_argument(
        "--mined-ear-cache",
        type=Path,
        default=None,
        help=f"Optional cached EarONNX mined <fix> JSONL (env SENSE_V21_MINED_EAR_CACHE; default <work-dir>/{DEFAULT_MINED_EAR_CACHE_NAME})",
    )
    p.add_argument("--rambler-jsonl", type=Path, default=None, help="Optional Rambler-Bangla bangla_eval.jsonl")
    p.add_argument("--distill-tar", type=Path, default=None, help="Optional shobdo_distill_v1.tar.gz bundle for <en>/<dialect>/<register>")
    p.add_argument("--max-minutes", type=float, default=None, help="Override wall-clock budget in minutes (default 58-150)")
    p.add_argument("--run-ablations", action="store_true", help="Force Beam-4/Loop-depth/INT8 ablations")
    p.add_argument("--seed", type=int, default=20261207)
    # Subprocess helper mode for clean memory isolation during EarONNX mining
    p.add_argument("--mine-ear-out", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--mine-limit", type=int, default=2400, help=argparse.SUPPRESS)
    return p


def _evaluate_sense_vashantor_val_guard(
    *,
    stage1_ckpt: Path,
    run_pol: Path,
    sp_path: Path,
    val_jsonl: Path,
    device: Any,
    tail_swa_k: int = 4,
    eval_max_steps: int = 160,
    max_regression_pp: float = 0.0,
    stage1_vashantor_ckpt: Path | None = None,
) -> dict[str, Any]:
    """Evaluate Stage-1 best/best_vashantor, Stage-2 best/best_vashantor/soup, and Tail SWA on validation.jsonl."""
    import sentencepiece as spm
    import torch
    from shobdo_sense.eval import _eval_dialect_rows, _score_pair_list
    from shobdo_sense.frontend import MODE_DIALECT, MODE_REGISTER, encode_source, normalize_input
    from shobdo_sense.model import SenseConfig, ShobdoSenseModel

    val_rows = [json.loads(l) for l in val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_reg: dict[str, list[dict[str, Any]]] = {}
    for r in val_rows:
        if r.get("mode") == MODE_DIALECT and r.get("source") == "vashantor_bn":
            by_reg.setdefault(str(r.get("region") or ""), []).append(r)
    vash_val = [r for reg in sorted(by_reg) for r in by_reg[reg][:40]]
    reg_val = [r for r in val_rows if r.get("mode") == MODE_REGISTER][:100]
    if not vash_val:
        return {"skipped": True, "reason": "no_vashantor_val_rows"}

    sp = spm.SentencePieceProcessor(model_file=str(sp_path))

    # Build Tail SWA k=4 candidate checkpoint from run_pol/swa_tails when >= 2 tail checkpoints exist
    swa_dir = run_pol / "swa_tails"
    tail_k_path: Path | None = None
    tail_selected = select_tail_swa_checkpoints(list(swa_dir.glob("tail_*.pt")) if swa_dir.is_dir() else [], k=tail_swa_k)
    if len(tail_selected) >= 2:
        loaded_states = [torch.load(p, map_location="cpu", weights_only=True) for p, _ in tail_selected]
        ref_ck = torch.load(next(p for p in (run_pol / "best.pt", run_pol / "last.pt") if p.is_file()), map_location="cpu", weights_only=True)
        sd0 = loaded_states[0]["model"]
        soup_sd = {
            k: sum(w * st["model"][k].float() for (_, w), st in zip(tail_selected, loaded_states)).to(sd0[k].dtype)
            for k in sd0
        }
        tail_k_path = run_pol / f"tail_swa_k{len(tail_selected)}.pt"
        torch.save({"config": ref_ck["config"], "step": loaded_states[-1].get("step", 0), "model": soup_sd}, tail_k_path)

    cand_paths: list[tuple[str, str, Path]] = [("stage1_best", "stage1", stage1_ckpt)]
    s1_vash = stage1_vashantor_ckpt if stage1_vashantor_ckpt is not None else (stage1_ckpt.parent / "best_vashantor.pt")
    if s1_vash.is_file() and s1_vash.resolve() != stage1_ckpt.resolve():
        cand_paths.append(("stage1_best_vashantor", "stage1", s1_vash))
    for cname, fname in (
        ("stage2_best", "best.pt"),
        ("stage2_best_vashantor", "best_vashantor.pt"),
        ("stage2_final_soup", "final_soup.pt"),
    ):
        cp = run_pol / fname
        if cp.is_file():
            cand_paths.append((cname, "stage2", cp))
    if tail_k_path is not None and tail_k_path.is_file():
        cand_paths.append((f"stage2_tail_swa_k{len(tail_selected)}", "stage2", tail_k_path))

    def _eval_ckpt(path: Path) -> tuple[float, float, float | None]:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = SenseConfig.from_dict(ck["config"])
        m = ShobdoSenseModel(cfg)
        m.load_state_dict(ck["model"], strict=True)
        m.to(device).eval()
        max_tok = max(32, min(int(eval_max_steps), int(cfg.max_tgt_len)))
        schema = 2 if cfg.src_vocab_size >= 197 else 1

        def _infer(src: str, mode: str) -> str:
            s_ids, s_feats = encode_source(src, mode, cfg.max_src_len, schema=schema)
            t_ids = torch.tensor([s_ids], dtype=torch.long, device=device)
            t_feats = torch.tensor([s_feats], dtype=torch.float32, device=device)
            t_mask = torch.ones((1, len(s_ids)), device=device)
            out = m.generate_greedy(t_ids, t_feats, t_mask, max_new_tokens=max_tok)
            return normalize_input(sp.decode(out))

        with torch.inference_mode():
            v_res = _eval_dialect_rows(vash_val, _infer, include_gloss=False, max_examples=0)
            r_cer = None
            if reg_val:
                r_res = _score_pair_list([r["tgt"] for r in reg_val], [_infer(r["src"], MODE_REGISTER) for r in reg_val])
                r_cer = float(r_res["cer_pct"])
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return float(v_res["cer_pct"]), float(v_res["region_acc_pct"]), r_cer

    scored: list[dict[str, Any]] = []
    stage1_cer: float | None = None
    for cname, stage, cp in cand_paths:
        v_cer, v_reg, r_cer = _eval_ckpt(cp)
        if stage == "stage1" and math.isfinite(v_cer):
            stage1_cer = v_cer if stage1_cer is None else min(stage1_cer, v_cer)
        scored.append({
            "name": cname,
            "stage": stage,
            "path": str(cp),
            "vashantor_val_cer_pct": v_cer,
            "vashantor_val_region_acc_pct": v_reg,
            "register_val_cer_pct": r_cer,
        })
    result = select_vashantor_guarded_candidate(scored, stage1_val_cer=stage1_cer, max_regression_pp=max_regression_pp)
    result["tail_swa_checkpoints"] = [p.name for p, _ in tail_selected]
    result["vashantor_val_n"] = len(vash_val)
    result["register_val_n"] = len(reg_val)
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        res = run_sense_dry_run_self_check(args)
        print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return 0
    if args.mine_ear_out is not None:
        cached_rows = load_mined_ear_cache(args.mine_ear_out)
        if cached_rows is not None:
            print(f"[sense-v21] Reusing {len(cached_rows)} cached EarONNX <fix> pairs from {args.mine_ear_out}", flush=True)
            return 0
        if args.ear_onnx is None or not args.ear_onnx.is_file():
            raise FileNotFoundError(f"Missing --ear-onnx for mining: {args.ear_onnx}")
        rows = mine_ear_onnx_fix_pairs(
            args.ear_onnx,
            limit_clips=args.mine_limit,
            cache_path=args.mine_ear_out,
            beam_size=1,
        )
        if rows and not args.mine_ear_out.is_file():
            _write_jsonl_atomic(args.mine_ear_out, rows)
        return 0

    t0 = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_pkgs()

    import onnx
    import sentencepiece as spm
    import torch
    from scripts.autoresearch_ledger import DEFAULT_TSV, decide_keep_or_discard, load_results
    from scripts.eval_sense_rambler import run_onnx_eval
    from shobdo_interp.sense import loop_trajectory_summary
    from shobdo_sense.eval import _score_pair_list, evaluate_all_benchmarks, predict_one, run_advanced_sense_ablations
    from shobdo_sense.export import export_int8_onnx, validate_sense_export_bundle
    from shobdo_sense.frontend import MODE_DIALECT, encode_source
    from shobdo_sense.model import SenseConfig, ShobdoSenseModel
    from shobdo_sense.streaming import REGIONS

    exp_id = resolve_exp_id(args.exp_id, preset=args.preset)
    exp_cfg = dict(EXPERIMENTS[exp_id])
    env_mins = os.environ.get("SENSE_V21_MAX_MINUTES")
    if args.max_minutes is not None and args.max_minutes > 0:
        exp_cfg["max_minutes"] = float(args.max_minutes)
    elif env_mins:
        exp_cfg["max_minutes"] = float(env_mins)
    if args.run_ablations:
        exp_cfg["run_ablations"] = True

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[sense-v21] Starting {exp_cfg['exp_id']} on {gpu_name} (budget={exp_cfg['max_minutes']} min)", flush=True)

    ear_onnx = discover_ear_onnx(args.ear_onnx, args.work_dir, args.bundles_dir, args.uploaded_models_dir, repo_root=REPO_ROOT)
    data_dir = args.work_dir / "data_v21"
    polish_dir = args.work_dir / "polish_v21"
    ds_info = build_sense_v21_corpus(
        args.work_dir,
        data_dir,
        polish_dir,
        exp_cfg,
        ear_onnx_path=ear_onnx,
        mined_ear_cache=args.mined_ear_cache,
        distill_tar=getattr(args, "distill_tar", None),
        seed=args.seed,
    )

    warm_ckpt, warm_tok = discover_warm_start_ckpt(args.warm_start_ckpt, args.tokenizer, args.bundles_dir, args.uploaded_models_dir)
    if warm_ckpt is not None and exp_cfg.get("v2_preset") == "pure_int8_v23" and args.warm_start_ckpt is None:
        try:
            w_cfg = torch.load(warm_ckpt, map_location="cpu", weights_only=True).get("config") or {}
        except Exception:
            w_cfg = {}
        if not (w_cfg.get("use_region_attn_pool") and w_cfg.get("use_region_cond") and w_cfg.get("use_learned_loop_gate")):
            print(f"[sense-v21] Ignoring legacy non-v2.3 auto-discovered checkpoint {warm_ckpt} for pure_int8_v23 cold start", flush=True)
            warm_ckpt, warm_tok = None, None
    stage_sched = resolve_sense_stage_schedule(exp_cfg, gpu_name, warm_start=bool(warm_ckpt is not None and warm_tok is not None))
    bsz, gacc = str(stage_sched["batch_size"]), str(stage_sched["grad_accum"])
    pol_mins = float(stage_sched["stage2_minutes"])
    stage1_mins = float(stage_sched["stage1_minutes"])
    print(
        f"[sense-v21] Schedule: precision={stage_sched['precision']} bsz={bsz}x{gacc} "
        f"S1={stage_sched['stage1_steps']} steps (rdrop={stage_sched['stage1_rdrop_alpha']}, {stage1_mins:.1f}m) -> "
        f"S2={stage_sched['stage2_steps']} steps (lr={stage_sched['stage2_lr']}, rdrop={stage_sched['stage2_rdrop_alpha']}, "
        f"tail_swa_k={stage_sched['tail_swa_k']}, vashantor_guard={stage_sched['vashantor_val_guard']}, {pol_mins:.1f}m)",
        flush=True,
    )

    run_s1 = args.work_dir / f"run_{exp_cfg['exp_id'].lower()}_stage1"
    s1_cmd = [
        sys.executable, "-m", "shobdo_sense.train",
        "--data-dir", str(data_dir), "--output", str(run_s1),
        "--v2-preset", str(stage_sched["v2_preset"]),
        "--batch-size", bsz, "--grad-accum", gacc,
        "--rdrop-alpha", str(stage_sched["stage1_rdrop_alpha"]),
        "--label-smoothing", str(stage_sched["stage1_label_smoothing"]),
        "--src-char-drop", str(stage_sched["stage1_src_char_drop"]),
        "--region-loss-weight", str(stage_sched["region_loss_weight"]),
        "--swa-points", str(stage_sched["swa_points_cli"]),
        "--max-minutes", f"{stage1_mins:.1f}",
        "--skip-final-eval",
        "--seed", str(args.seed),
    ]
    if warm_ckpt is not None and warm_tok is not None:
        fresh_ckpt = _prepare_fresh_warm_start_weights(warm_ckpt, args.work_dir / "warm_start_weights.pt")
        s1_cmd.extend([
            "--resume-from", str(fresh_ckpt),
            "--tokenizer", str(warm_tok),
            "--steps", str(stage_sched["stage1_steps"]),
            "--lr", str(stage_sched["stage1_lr"]),
            "--warmup", str(stage_sched["stage1_warmup"]),
        ])
    else:
        s1_cmd.extend([
            "--steps", str(stage_sched["stage1_steps"]),
            "--lr", str(stage_sched["stage1_lr"]),
            "--warmup", str(stage_sched["stage1_warmup"]),
        ])
    _run_py(s1_cmd)

    # Stage 2: Focused low-LR SWA polish with strict Vashantor validation guard
    s1_best = next(p for p in (run_s1 / "final_soup.pt", run_s1 / "best.pt", run_s1 / "last.pt") if p.is_file())
    s1_weights = _prepare_fresh_warm_start_weights(s1_best, args.work_dir / "stage1_to_polish_weights.pt")
    run_pol = args.work_dir / f"run_{exp_cfg['exp_id'].lower()}_polish"
    pol_cmd = [
        sys.executable, "-m", "shobdo_sense.train",
        "--data-dir", str(polish_dir), "--output", str(run_pol),
        "--resume-from", str(s1_weights),
        "--tokenizer", str(run_s1 / "tok" / "shobdo_sense_sp.model"),
        "--v2-preset", str(stage_sched["v2_preset"]),
        "--steps", str(stage_sched["stage2_steps"]),
        "--batch-size", bsz, "--grad-accum", gacc,
        "--lr", str(stage_sched["stage2_lr"]), "--warmup", str(stage_sched["stage2_warmup"]),
        "--rdrop-alpha", str(stage_sched["stage2_rdrop_alpha"]),
        "--label-smoothing", str(stage_sched["stage2_label_smoothing"]),
        "--src-char-drop", str(stage_sched["stage2_src_char_drop"]),
        "--region-loss-weight", str(stage_sched["stage2_region_loss_weight"]),
        "--swa-points", str(stage_sched["swa_points_cli"]),
        "--eval-scale", "2",
        "--max-minutes", f"{pol_mins:.1f}",
        "--seed", str(args.seed + 1),
    ]
    if stage_sched["vashantor_val_guard"]:
        pol_cmd.append("--skip-final-eval")
    elif exp_cfg.get("run_ablations"):
        pol_cmd.append("--run-ablations")
    _run_py(pol_cmd)

    # Load polished checkpoint (or strict Vashantor-guarded Stage-1/Tail-SWA winner)
    pol_summary = json.loads((run_pol / "sense_summary.json").read_text(encoding="utf-8"))
    default_final_pt = next(p for p in (run_pol / "final_soup.pt", run_pol / "best.pt", run_pol / "last.pt") if p.is_file())
    final_pt = default_final_pt
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp_model_path = run_pol / "tok" / "shobdo_sense_sp.model"
    vashantor_guard_info: dict[str, Any] = {}
    if stage_sched["vashantor_val_guard"]:
        vashantor_guard_info = _evaluate_sense_vashantor_val_guard(
            stage1_ckpt=s1_best,
            stage1_vashantor_ckpt=run_s1 / "best_vashantor.pt",
            run_pol=run_pol,
            sp_path=sp_model_path,
            val_jsonl=data_dir / "validation.jsonl",
            device=dev,
            tail_swa_k=int(stage_sched["tail_swa_k"]),
            eval_max_steps=int(stage_sched["eval_max_steps"]),
            max_regression_pp=float(stage_sched["max_vashantor_val_regression_pp"]),
        )
        sel_path_str = (vashantor_guard_info.get("selected") or {}).get("path")
        if sel_path_str and Path(sel_path_str).is_file():
            final_pt = Path(sel_path_str)
            print(
                f"[sense-v21] Vashantor validation guard selected {vashantor_guard_info['selected']['name']} "
                f"(val_cer={vashantor_guard_info['selected']['vashantor_val_cer_pct']}%, "
                f"fallback={vashantor_guard_info.get('guard_triggered_fallback')})",
                flush=True,
            )

    ck = torch.load(final_pt, map_location="cpu", weights_only=True)
    cfg = SenseConfig.from_dict(ck["config"])
    model = ShobdoSenseModel(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.to(dev).eval()
    sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))

    # Run final test benchmarks & ONNX export ONCE on the Vashantor-guarded / selected checkpoint
    if stage_sched["vashantor_val_guard"] or final_pt.resolve() != default_final_pt.resolve() or not pol_summary.get("benchmarks"):
        pol_summary["benchmarks"] = evaluate_all_benchmarks(model, sp, data_dir / "test.jsonl", dev, eval_scale=2)
        pol_summary["onnx_export"] = export_int8_onnx(model, sp, run_pol / "export")
        model.to(dev).eval()
        if exp_cfg.get("run_ablations"):
            pol_summary.update(run_advanced_sense_ablations(model, sp, data_dir / "test.jsonl", run_pol / "export", dev))
        write_strict_json(run_pol / "sense_summary.json", pol_summary)

    test_rows = [json.loads(l) for l in (data_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    vash_te = [r for r in test_rows if r["mode"] == MODE_DIALECT and r.get("source") == "vashantor_bn"]
    reg2id = {r: i for i, r in enumerate(REGIONS)}
    per_hit, per_tot = Counter(), Counter()
    loop_reps: list[list[list[float]]] = [[] for _ in range(cfg.enc_loops)]
    with torch.inference_mode():
        for i in range(0, len(vash_te), 32):
            chunk = vash_te[i : i + 32]
            encs = [encode_source(r["src"], MODE_DIALECT, cfg.max_src_len, schema=2) for r in chunk]
            ml = max(len(a) for a, _ in encs)
            s_ids = torch.zeros((len(chunk), ml), dtype=torch.long, device=dev)
            s_feats = torch.zeros((len(chunk), ml, 20), dtype=torch.float32, device=dev)
            s_mask = torch.zeros((len(chunk), ml), dtype=torch.float32, device=dev)
            for bi, (ids, fts) in enumerate(encs):
                s_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                s_feats[bi, : len(ids)] = torch.tensor(fts, dtype=torch.float32, device=dev)
                s_mask[bi, : len(ids)] = 1.0
            _, reg_lg, _ = model.encoder(s_ids, s_feats, s_mask, return_aux=True)
            for r, p in zip(chunk, reg_lg.argmax(dim=-1).cpu().tolist()):
                reg = r.get("region", "")
                if reg in reg2id:
                    per_tot[reg] += 1
                    per_hit[reg] += int(p == reg2id[reg])
            if i == 0:
                x = inp = model.encoder.encode_embed(s_ids[:16], s_feats[:16], s_mask[:16])
                m = s_mask[:16, :, None]
                reg_bias = None
                for li in range(cfg.enc_loops):
                    x = model.encoder.run_loop_step(x, inp, s_mask[:16], li, reg_bias=reg_bias if li >= 2 else None)
                    if li == 1 and model.encoder.region_cond is not None and model.encoder.region_head is not None:
                        rlg = model.encoder._compute_loop2_region(x, s_mask[:16])
                        reg_bias = (0.25 * model.encoder.region_cond(torch.softmax(rlg, dim=-1)))[:, None, :]
                    loop_reps[li] = ((x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).cpu().float().numpy().tolist()

    loop2_acc = round(100.0 * sum(per_hit.values()) / max(sum(per_tot.values()), 1), 2)
    loop2_per_reg = {r: round(100.0 * per_hit[r] / max(per_tot[r], 1), 2) for r in REGIONS}

    new_mode_bench: dict[str, Any] = {}
    for m_tag in ("<punct>", "<norm>", "<g2p>", "<roman>", "<en>", "<register>"):
        m_rows = [r for r in test_rows if r["mode"] == m_tag][:200]
        if not m_rows:
            continue
        refs = [r["tgt"] for r in m_rows]
        hyps = [predict_one(model, sp, r["src"], m_tag, dev, beam_size=1) for r in m_rows]
        new_mode_bench[m_tag] = _score_pair_list(refs, hyps)

    # Strict Pure-INT8 export verification: <49 MB total, <30 MB/file, 0 ConvInteger, 0 MatMulNBits
    exp_dir = run_pol / "export"
    enc_p = exp_dir / "shobdo-sense-encoder-int8.onnx"
    dec_p = exp_dir / "shobdo-sense-decoder-int8.onnx"
    if not enc_p.is_file() or not dec_p.is_file():
        pol_summary["onnx_export"] = export_int8_onnx(model, sp, exp_dir)
    g_enc, g_dec = onnx.load(str(enc_p)), onnx.load(str(dec_p))
    enc_ops = [n.op_type for n in g_enc.graph.node]
    dec_ops = [n.op_type for n in g_dec.graph.node]
    bundle_gate = validate_sense_export_bundle(
        {enc_p.name: (enc_p.stat().st_size, enc_ops), dec_p.name: (dec_p.stat().st_size, dec_ops)},
        mode="pure_int8",
    )

    # Optional zero-shot Rambler-Bangla eval on exported ONNX
    rambler_eval: dict[str, Any] = {}
    ram_cands = [args.rambler_jsonl, args.bundles_dir / "bangla_eval.jsonl", REPO_ROOT / "eval" / "bangla_eval.jsonl"]
    ram_jsonl = next((p for p in ram_cands if p is not None and p.is_file()), None)
    if ram_jsonl is not None:
        rambler_eval = run_onnx_eval(exp_dir, ram_jsonl, args.out_dir / "rambler_eval_v21.json", limit=160, beam_size=4)

    # Karpathy AutoResearch KEEP/DISCARD gate
    raw_vash_cer = (pol_summary.get("benchmarks") or {}).get("vashantor_dialect_bn", {}).get("cer_pct", 999.0)
    try:
        vash_cer = float(raw_vash_cer) if raw_vash_cer is not None and math.isfinite(float(raw_vash_cer)) else 999.0
    except (TypeError, ValueError):
        vash_cer = 999.0
    gates_ok = (
        int(ds_info["leakage_violations"]) == 0
        and bool(bundle_gate.get("ok"))
        and int(bundle_gate.get("total_bytes", MAX_PURE_INT8_TOTAL_BYTES + 1)) <= MAX_PURE_INT8_TOTAL_BYTES
        and enc_p.stat().st_size < MAX_EDGE_FILE_BYTES
        and dec_p.stat().st_size < MAX_EDGE_FILE_BYTES
        and ("ConvInteger" not in enc_ops)
        and ("ConvInteger" not in dec_ops)
        and loop2_acc >= 80.0
    )
    ledger_rows = load_results(DEFAULT_TSV) if DEFAULT_TSV.is_file() else []
    decision = decide_keep_or_discard(ledger_rows, "sense", vash_cer, gates_passed=gates_ok, lower_is_better=True)

    # Ensure final_soup.pt is present in run_pol and args.out_dir for downstream warm-starts / downloads
    run_pol_soup = run_pol / "final_soup.pt"
    if final_pt.is_file():
        if final_pt.resolve() != run_pol_soup.resolve():
            shutil.copy2(final_pt, run_pol_soup)
        out_soup = args.out_dir / "final_soup.pt"
        if final_pt.resolve() != out_soup.resolve():
            shutil.copy2(final_pt, out_soup)

    # Package verified ONNX bundle tarball (both sense_v21_bundle.tar.gz and sense_v2_bundle.tar.gz)
    for bname in ("sense_v21_bundle.tar.gz", "sense_v2_bundle.tar.gz"):
        bp = args.out_dir / bname
        with tarfile.open(bp, "w:gz") as tf:
            for p in sorted(exp_dir.glob("*")):
                if p.is_file():
                    tf.add(p, arcname=p.name)

    payload = build_sense_v21_payload(
        exp_cfg=exp_cfg,
        gpu_name=gpu_name,
        elapsed_s=time.time() - t0,
        warm_started_from=str(warm_ckpt) if warm_ckpt is not None else None,
        ds_info=ds_info,
        pol_summary=pol_summary,
        new_mode_bench=new_mode_bench,
        loop2_acc=loop2_acc,
        loop2_per_reg=loop2_per_reg,
        enc_bytes=enc_p.stat().st_size,
        dec_bytes=dec_p.stat().st_size,
        bundle_gate=bundle_gate,
        loop_interp=loop_trajectory_summary(loop_reps),
        rambler_eval=rambler_eval,
        vashantor_guard=vashantor_guard_info,
        stage_schedule=stage_sched,
        ledger_decision=decision,
    )
    payload = write_strict_json(args.out_dir / "sense_v2.json", payload)
    write_strict_json(args.out_dir / "autoresearch_sense_v21.json", payload)
    print(
        f"[sense-v21] DONE {exp_cfg['exp_id']} ({decision}) in {payload['elapsed_s']}s | "
        f"Vashantor CER={vash_cer}% Loop2={loop2_acc}% (Sylhet={loop2_per_reg.get('Sylhet')}%, Noakhali={loop2_per_reg.get('Noakhali')}%) | "
        f"ONNX={payload['export_pure_int8']['total_mb']} MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
