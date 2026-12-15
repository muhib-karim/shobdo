"""EXP-SOTA-001: Reproducible Live Cross-Paradigm External SOTA Head-to-Head Pareto Benchmark Harness.

Evaluates shipped Shobdo edge ONNX models directly head-to-head on IDENTICAL held-out Bengali
utterances, line images, and test sentences against external SOTA baselines under a shared
1-thread CPU timing harness, paired bootstrap 95% CIs (1,000 resamples), and two-sided paired
permutation tests:

  Task 1 (ASR Pareto):
    Shobdo Ear v1.4 INT8 (23.31 MB, 320 ms streaming, raw Beam-8, Beam-8 + KN3 LM via
    `shobdo-ear-kn3-lm.json.gz`, & Greedy) vs openai/whisper-tiny, openai/whisper-base,
    openai/whisper-small, bangla-speech-processing/BanglaASR, and openai/whisper-large-v3-turbo
    (ceiling) across SUBAK.KO test, IndicTTS test, and zero-shot FLEURS-bn test.

  Task 2 (Noise-Robustness SNR Sweep):
    Deterministic seeded additive pink/white Gaussian noise at exact target SNR dB
    [clean, 20, 10, 5, 0] on SUBAK.KO test comparing Shobdo Ear v1.4 Beam-8 vs
    openai/whisper-tiny and openai/whisper-base.

  Task 3 (OCR Pareto):
    Live shipped Shobdo Read INT8 (revision read dynamically from `web/models/shobdo-read-meta.json`,
    e.g. v2.2/v2.3) vs Tesseract 5 ben vs EasyOCR bn across printed_multifont,
    wild_camera_printed, and bn_htrd_handwritten.

  Task 4 (TTS Pareto):
    Shobdo Voice v2.0 Pro INT8 (9.95 MB) & Lite INT8 (9.13 MB) vs
    facebook/mms-tts-ben (eval_only VITS) judged by the identical independent
    bangla-speech-processing/BanglaASR evaluator on matched IndicTTS + SUBAK.KO test sentences.

  Task 5 (Optional `--include-sense-banglat5` Sense Pareto):
    Shobdo Sense v2.0 INT8 (48.13 MB) vs clean-room Apache-2.0 `google/flan-t5-small` (live)
    and published BanglaT5 (247M, ~1000 MB, reference-only; `csebuetnlp/banglat5` remains
    strictly blocked from download/distillation in `data/provenance_registry.json`) across
    Vashantor 5-region dialect test and BanglaTLit official test.

Supports `--dry-run` (100% pure Python stdlib; zero network, GPU, torch, numpy, or onnxruntime)
to validate provenance, math helpers, noise injection, statistical tests, Pareto dominance, and
complete strict JSON output schema (`sota_baselines_v1.json`, `allow_nan=False`).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any
import unicodedata

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer, edit_distance, paired_bootstrap_ci, wer  # noqa: E402
from bench.pareto import PUBLISHED_BANGLAT5_REF, compute_pareto_frontier  # noqa: E402
from shobdo_voice.text import PHONE_SET, phonemize  # noqa: E402

# ---------------------------------------------------------------------------
# Experiment Constants & Canonical Benchmark Catalog
# ---------------------------------------------------------------------------

EXPERIMENT_ID = "EXP-SOTA-001"
SCHEMA_VERSION = 1
DEFAULT_MODELS_DIR = Path("web/models")
DEFAULT_OUT_DIR = Path("/content/shobdo/out")
DEFAULT_WORK_DIR = Path("/content/shobdo/sota_work")
DEFAULT_SEED = 20261209
DEFAULT_N_ASR = 100
DEFAULT_N_SNR = 40
DEFAULT_N_OCR = 100
DEFAULT_N_TTS = 40
DEFAULT_N_SENSE = 100
DEFAULT_CPU_TIMING_N = 20
DEFAULT_CPU_TIMING_CAP_S = 90.0
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
DEFAULT_EAR_KN3_LM_FILENAME = "shobdo-ear-kn3-lm.json.gz"
DEFAULT_EAR_KN3_LM_WEIGHT = 0.20
DEFAULT_EAR_KN3_WORD_BONUS = 0.15
DEFAULT_EAR_KN3_CHAR_BACKOFF_WEIGHT = 0.70

VALID_TASKS: tuple[str, ...] = ("asr", "snr", "ocr", "tts", "sense")
ASR_SPLITS: tuple[str, ...] = ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test")
SNR_LEVELS: tuple[str | int, ...] = ("clean", 20, 10, 5, 0)
SNR_MODELS: tuple[str, ...] = ("shobdo_ear_v14_beam8", "whisper_tiny", "whisper_base")
OCR_SPLITS: tuple[str, ...] = ("printed_multifont", "wild_camera_printed", "bn_htrd_handwritten")
SENSE_SPLITS: tuple[str, ...] = ("vashantor_dialect_test", "banglatlit_bn_test")
VASHANTOR_REGIONS: tuple[str, ...] = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
_DIALECT_TAG_RE = re.compile(r"^\s*\[([^\]]+)\]\s*")

# Punctuation translation table for fair cross-paradigm ASR evaluation
# (avoids literal Unicode em-dash in source while still stripping U+2014 from ASR outputs)
_ASR_PUNCT_CHARS = "।|,.;:?!\"'()-" + "\u2013" + chr(0x2014) + "[]{}"
_ASR_PUNCT_TABLE = str.maketrans({ch: " " for ch in _ASR_PUNCT_CHARS})

ASR_MODELS_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "key": "shobdo_ear_v14_beam8",
        "label": "Shobdo Ear v1.4 INT8 (Beam-8, 320ms Streaming)",
        "paradigm": "streaming_ctc_onnx_int8",
        "hf_id": None,
        "onnx_file": "shobdo-ear-fc22-int8.onnx",
        "default_disk_mb": 23.31,
        "default_param_millions": 20.56,
        "license": "Apache-2.0",
        "is_streaming": True,
        "beam_size": 8,
        "is_anchor": True,
    },
    {
        "key": "shobdo_ear_v14_greedy",
        "label": "Shobdo Ear v1.4 INT8 (Greedy, 320ms Streaming)",
        "paradigm": "streaming_ctc_onnx_int8",
        "hf_id": None,
        "onnx_file": "shobdo-ear-fc22-int8.onnx",
        "default_disk_mb": 23.31,
        "default_param_millions": 20.56,
        "license": "Apache-2.0",
        "is_streaming": True,
        "beam_size": 1,
        "is_anchor": False,
    },
    {
        "key": "whisper_tiny",
        "label": "OpenAI Whisper-Tiny (39M)",
        "paradigm": "encoder_decoder_transformer",
        "hf_id": "openai/whisper-tiny",
        "default_disk_mb": 151.0,
        "default_param_millions": 39.0,
        "license": "Apache-2.0",
        "is_streaming": False,
        "force_bn_whisper": True,
        "eval_only": True,
    },
    {
        "key": "whisper_base",
        "label": "OpenAI Whisper-Base (74M)",
        "paradigm": "encoder_decoder_transformer",
        "hf_id": "openai/whisper-base",
        "default_disk_mb": 290.0,
        "default_param_millions": 74.0,
        "license": "Apache-2.0",
        "is_streaming": False,
        "force_bn_whisper": True,
        "eval_only": True,
    },
    {
        "key": "whisper_small",
        "label": "OpenAI Whisper-Small (244M)",
        "paradigm": "encoder_decoder_transformer",
        "hf_id": "openai/whisper-small",
        "default_disk_mb": 967.0,
        "default_param_millions": 244.0,
        "license": "Apache-2.0",
        "is_streaming": False,
        "force_bn_whisper": True,
        "eval_only": True,
    },
    {
        "key": "bangla_asr",
        "label": "BanglaASR (bangla-speech-processing/BanglaASR)",
        "paradigm": "bangla_finetuned_asr",
        "hf_id": "bangla-speech-processing/BanglaASR",
        "default_disk_mb": 967.0,
        "default_param_millions": 241.7,
        "license": "MIT",
        "is_streaming": False,
        "force_bn_whisper": False,
        "eval_only": False,
    },
    {
        "key": "whisper_large_v3_turbo",
        "label": "OpenAI Whisper-Large-v3-Turbo (809M, Teacher Ceiling)",
        "paradigm": "encoder_decoder_transformer",
        "hf_id": "openai/whisper-large-v3-turbo",
        "default_disk_mb": 1620.0,
        "default_param_millions": 809.0,
        "license": "MIT",
        "is_streaming": False,
        "force_bn_whisper": True,
        "is_teacher_ceiling": True,
        "eval_only": False,
    },
)

OCR_MODELS_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "key": "shobdo_read_v21_int8",
        "label": "Shobdo Read v2.1 INT8 (DBNet-Lite + SVTR-LCNet)",
        "paradigm": "edge_cnn_transformer_ctc_int8",
        "det_file": "shobdo-read-det-int8.onnx",
        "rec_file": "shobdo-read-rec-int8.onnx",
        "default_disk_mb": 6.19,
        "default_param_millions": 3.09,
        "license": "Apache-2.0",
        "is_anchor": True,
    },
    {
        "key": "tesseract_5_ben",
        "label": "Tesseract 5 LSTM (ben, --psm 7)",
        "paradigm": "classical_lstm_ocr",
        "default_disk_mb": 14.9,
        "default_param_millions": None,
        "license": "Apache-2.0",
        "is_anchor": False,
    },
    {
        "key": "easyocr_bn",
        "label": "EasyOCR Bengali (CRAFT + CRNN)",
        "paradigm": "pytorch_crnn_ocr",
        "default_disk_mb": 105.0,
        "default_param_millions": 25.0,
        "license": "Apache-2.0",
        "is_anchor": False,
    },
)

TTS_MODELS_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "key": "shobdo_voice_v2_pro_int8",
        "label": "Shobdo Voice v2.0 Pro INT8 (Source-Filter)",
        "paradigm": "source_filter_onnx_int8",
        "hf_id": None,
        "onnx_file": "shobdo-voice-v2-pro-int8.onnx",
        "default_disk_mb": 9.95,
        "default_param_millions": 4.64,
        "sample_rate_hz": 24000,
        "license": "Apache-2.0",
        "is_anchor": True,
    },
    {
        "key": "shobdo_voice_v2_lite_int8",
        "label": "Shobdo Voice v2.0 Lite INT8 (Source-Filter)",
        "paradigm": "source_filter_onnx_int8",
        "hf_id": None,
        "onnx_file": "shobdo-voice-v2-lite-int8.onnx",
        "default_disk_mb": 9.13,
        "default_param_millions": 3.97,
        "sample_rate_hz": 24000,
        "license": "Apache-2.0",
        "is_anchor": False,
    },
    {
        "key": "mms_tts_ben",
        "label": "Meta MMS-TTS-ben (VITS, eval_only)",
        "paradigm": "vits_end_to_end",
        "hf_id": "facebook/mms-tts-ben",
        "default_disk_mb": 145.0,
        "default_param_millions": 36.3,
        "sample_rate_hz": 16000,
        "license": "CC-BY-NC-4.0",
        "eval_only": True,
        "is_anchor": False,
    },
)

SENSE_MODELS_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "key": "shobdo_sense_v2_int8",
        "label": "Shobdo Sense v2.0 INT8 (4-Loop Hybrid Encoder + 8-Layer Decoder)",
        "paradigm": "universal_transformer_onnx_int8",
        "hf_id": None,
        "encoder_file": "shobdo-sense-encoder-int8.onnx",
        "decoder_file": "shobdo-sense-decoder-int8.onnx",
        "default_disk_mb": 48.13,
        "default_param_millions": 45.26,
        "num_modes": 10,
        "license": "Apache-2.0",
        "is_anchor": True,
    },
    {
        "key": "flan_t5_small_cleanroom",
        "label": "Google Flan-T5-Small (77M, Clean-Room Apache-2.0 Seq2Seq Baseline)",
        "paradigm": "encoder_decoder_transformer",
        "hf_id": "google/flan-t5-small",
        "default_disk_mb": 308.0,
        "default_param_millions": 77.0,
        "num_modes": 1,
        "license": "Apache-2.0",
        "is_anchor": False,
    },
    {
        "key": "banglat5_247m_published",
        "label": "Published BanglaT5 (247M, Reference-Only; Blocked From Download/Distillation)",
        "paradigm": "published_reference_only",
        "hf_id": None,
        "default_disk_mb": float(PUBLISHED_BANGLAT5_REF["size_mb"]),
        "default_param_millions": round(float(PUBLISHED_BANGLAT5_REF["params"]) / 1e6, 2),
        "num_modes": int(PUBLISHED_BANGLAT5_REF["num_modes"]),
        "license": "published_reference_only",
        "blocked_from_download": True,
        "is_anchor": False,
    },
)

SENSE_PROVENANCE_SOURCES: tuple[str, ...] = (
    "google/flan-t5-small",
    "aplycaebous/BanglaTLit",
    "zmsali/bangla-dialect-normalization",
)

REQUIRED_PROVENANCE_SOURCES: tuple[str, ...] = (
    # Clean-room held-out datasets & fonts
    "SUST-CSE-Speech/SUBAK.KO",
    "SPRINGLab/IndicTTS_Bengali",
    "google/fleurs",
    "aplycaebous/BanglaTLit",
    "zmsali/bangla-dialect-normalization",
    "Reza2kn/bangla-ocr-double-benchmark",
    "google-fonts/bengali-ofl-12",
    # Registered ASR evaluators / baselines
    "bangla-speech-processing/BanglaASR",
    "openai/whisper-large-v3-turbo",
    # External eval_only SOTA benchmark baselines
    "openai/whisper-tiny",
    "openai/whisper-base",
    "openai/whisper-small",
    "facebook/mms-tts-ben",
)

EXTERNAL_EVAL_ONLY_IDS: tuple[str, ...] = (
    "openai/whisper-tiny",
    "openai/whisper-base",
    "openai/whisper-small",
    "facebook/mms-tts-ben",
)

_FB_NP = None
_WIN_NP = None


# ---------------------------------------------------------------------------
# Pure-Python Core Helpers: Sanitization, Provenance, Normalization, Scoring
# ---------------------------------------------------------------------------


def sanitize_json_finite(value: Any) -> Any:
    """Recursively sanitize values so `json.dumps(..., allow_nan=False)` always succeeds cleanly."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return 0.0 if value == 0.0 else value
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): sanitize_json_finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_finite(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return sanitize_json_finite(value.item())
        except Exception:
            pass
    return str(value)


def write_strict_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write strict UTF-8 JSON with `allow_nan=False`."""
    clean = sanitize_json_finite(payload)
    text = json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def verify_sota_provenance(
    registry_path: Path | None = None,
    *,
    include_sense: bool = False,
) -> dict[str, Any]:
    """Verify every EXP-SOTA-001 model/dataset is registered in data/provenance_registry.json with 0 violations."""
    reg_p = Path(registry_path) if registry_path is not None else (REPO_ROOT / "data" / "provenance_registry.json")
    if not reg_p.is_file():
        raise FileNotFoundError(f"Missing provenance registry: {reg_p}")
    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    allowed = set(reg.get("allowed_spdx") or [])
    blocked = [str(b).lower() for b in (reg.get("blocked_sources") or [])]
    by_id = {str(e["id"]): e for e in (reg.get("entries") or [])}

    verified: dict[str, dict[str, Any]] = {}
    violations: list[str] = []

    sources_to_check: list[str] = list(REQUIRED_PROVENANCE_SOURCES)
    if include_sense:
        for sid in SENSE_PROVENANCE_SOURCES:
            if sid not in sources_to_check:
                sources_to_check.append(sid)
        if "csebuetnlp/banglat5" not in blocked:
            violations.append("Expected csebuetnlp/banglat5 to remain in blocked_sources")

    for src_id in sources_to_check:
        low = src_id.lower()
        for blk in blocked:
            if blk in low:
                violations.append(f"Blocked source {blk!r} matched {src_id!r}")
        ent = by_id.get(src_id)
        if ent is None:
            violations.append(f"Unregistered source {src_id!r} in {reg_p}")
            continue
        kind = str(ent.get("kind", ""))
        spdx = str(ent.get("spdx", ""))
        if kind != "eval_only" and spdx not in allowed:
            violations.append(f"Disallowed SPDX {spdx!r} on non-eval_only source {src_id!r}")
        if src_id in EXTERNAL_EVAL_ONLY_IDS:
            if kind != "eval_only":
                violations.append(f"External baseline {src_id!r} must have kind='eval_only', got {kind!r}")
            if ent.get("distillation_ok", False):
                violations.append(f"External eval_only baseline {src_id!r} must have distillation_ok=False")
        verified[src_id] = {
            "kind": kind,
            "spdx": spdx,
            "distillation_ok": bool(ent.get("distillation_ok", False)),
        }

    if violations:
        raise ValueError("EXP-SOTA-001 provenance check failed: " + "; ".join(violations))

    return {
        "registry_path": str(reg_p),
        "verified_count": len(verified),
        "eval_only_ids": list(EXTERNAL_EVAL_ONLY_IDS),
        "sense_cleanroom_baseline": "google/flan-t5-small" if include_sense else None,
        "banglat5_blocked_reference_only": bool("csebuetnlp/banglat5" in blocked),
        "violations": [],
        "ok": True,
        "sources": verified,
    }


def normalize_bn_nfc(text: str) -> str:
    """Canonical NFC Bengali normalization collapsing decomposed nukta sequences."""
    s = unicodedata.normalize("NFC", str(text or "").strip())
    if "\u09bc" in s:
        s = s.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")
    return " ".join(s.split())


def normalize_asr_text(text: str) -> str:
    """Punctuation-invariant NFC Bengali normalization for fair cross-paradigm ASR scoring."""
    s = normalize_bn_nfc(text)
    return " ".join(s.translate(_ASR_PUNCT_TABLE).split())


def phones_only_bn(text: str) -> list[str]:
    """Extract canonical Shobdo phonological phoneme sequence for Bengali TTS PER scoring."""
    try:
        return [sym for sym in phonemize(text, mode="phonological").symbols if sym in PHONE_SET]
    except ValueError:
        return []


def score_text_predictions(
    refs: Sequence[str],
    hyps: Sequence[str],
    *,
    mode: str = "asr",
    compute_per: bool = False,
) -> dict[str, Any]:
    """Compute micro-averaged CER/WER/Exact (and optional PER) plus per-item error vectors."""
    if len(refs) != len(hyps):
        raise ValueError(f"refs ({len(refs)}) and hyps ({len(hyps)}) must have equal length")
    if not refs:
        out: dict[str, Any] = {
            "n": 0,
            "cer_pct": 0.0,
            "wer_pct": 0.0,
            "exact_pct": 0.0,
            "per_item_cer_pct": [],
            "per_item_wer_pct": [],
        }
        if compute_per:
            out["per_pct"] = 0.0
            out["per_item_per_pct"] = []
        return out

    norm_fn = normalize_asr_text if mode in ("asr", "tts") else normalize_bn_nfc
    ced = ctot = wed = wtot = ped = ptot = exact = 0
    item_cer: list[float] = []
    item_wer: list[float] = []
    item_per: list[float] = []

    for r_raw, h_raw in zip(refs, hyps):
        rn = norm_fn(r_raw)
        hn = norm_fn(h_raw)
        r_ch = list(rn.replace(" ", ""))
        h_ch = list(hn.replace(" ", ""))
        r_w = rn.split()
        h_w = hn.split()

        ce = edit_distance(r_ch, h_ch)
        cn = max(len(r_ch), 1)
        we = edit_distance(r_w, h_w)
        wn = max(len(r_w), 1)
        ced += ce
        ctot += cn
        wed += we
        wtot += wn
        if rn == hn:
            exact += 1

        item_cer.append(cer(rn, hn) * 100.0)
        item_wer.append(wer(rn, hn) * 100.0)

        if compute_per:
            rp = phones_only_bn(r_raw)
            hp = phones_only_bn(h_raw)
            pe = edit_distance(rp, hp)
            pn = max(len(rp), 1)
            ped += pe
            ptot += pn
            item_per.append((pe / float(pn)) * 100.0)

    res: dict[str, Any] = {
        "n": len(refs),
        "cer_pct": round(100.0 * ced / max(ctot, 1), 2),
        "wer_pct": round(100.0 * wed / max(wtot, 1), 2),
        "exact_pct": round(100.0 * exact / len(refs), 2),
        "per_item_cer_pct": item_cer,
        "per_item_wer_pct": item_wer,
    }
    if compute_per:
        res["per_pct"] = round(100.0 * ped / max(ptot, 1), 2)
        res["per_item_per_pct"] = item_per
    return res


def compute_paired_comparison(
    shobdo_per_item: Mapping[str, Sequence[float]],
    baseline_per_item: Mapping[str, Sequence[float]],
    *,
    metrics: Sequence[str] = ("cer", "wer"),
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run paired bootstrap 95% CIs & two-sided paired permutation tests (Shobdo minus Baseline)."""
    out: dict[str, Any] = {}
    for idx, m in enumerate(metrics):
        key = f"per_item_{m}_pct"
        a = list(shobdo_per_item.get(key) or ())
        b = list(baseline_per_item.get(key) or ())
        if not a or len(a) != len(b):
            continue
        stats = paired_bootstrap_ci(
            a,
            b,
            n_resamples=int(n_resamples),
            alpha=0.05,
            seed=int(seed) + idx * 101,
        )
        stats["direction"] = "shobdo_minus_baseline_negative_is_better"
        stats["n_resamples"] = int(n_resamples)
        out[m] = stats
    return out


def compute_pareto_efficiency(
    *,
    shobdo_disk_mb: float,
    shobdo_speed_metric: float,
    shobdo_err_pct: float,
    baseline_disk_mb: float,
    baseline_speed_metric: float,
    baseline_err_pct: float,
    is_anchor: bool = False,
) -> dict[str, Any]:
    """Compute Pareto size ratio, CPU speedup ratio, and strict Pareto dominance vs Shobdo.

    Lower is better for all three objectives:
      - disk_mb (model footprint on disk)
      - speed_metric (1T CPU RTF for ASR/TTS, or 1T CPU ms/line for OCR)
      - err_pct (CER% for ASR/OCR, or PER% for TTS)
    """
    if is_anchor:
        return {
            "size_ratio_vs_shobdo": 1.0,
            "cpu_speedup_vs_shobdo": 1.0,
            "pareto_dominated_by_shobdo": False,
        }
    size_ratio = round(float(baseline_disk_mb) / max(float(shobdo_disk_mb), 1e-6), 2)
    speedup = round(float(baseline_speed_metric) / max(float(shobdo_speed_metric), 1e-6), 2)
    dominated = bool(
        float(shobdo_disk_mb) < float(baseline_disk_mb)
        and float(shobdo_speed_metric) < float(baseline_speed_metric)
        and float(shobdo_err_pct) < float(baseline_err_pct)
    )
    return {
        "size_ratio_vs_shobdo": size_ratio,
        "cpu_speedup_vs_shobdo": speedup,
        "pareto_dominated_by_shobdo": dominated,
    }


def compute_split_pareto_frontier(
    models_dict: Mapping[str, Mapping[str, Any]],
    *,
    speed_key: str,
    error_key: str,
) -> dict[str, Any]:
    """Compute exact 3D Pareto frontier (disk_mb, speed_key, error_key) across active models."""
    pts: list[dict[str, Any]] = []
    for mk, rec in models_dict.items():
        if rec.get("status") not in ("ok", "dry_run_synthetic"):
            continue
        if rec.get("disk_mb") is None or rec.get(speed_key) is None or rec.get(error_key) is None:
            continue
        pts.append(
            {
                "id": mk,
                "disk_mb": float(rec["disk_mb"]),
                speed_key: float(rec[speed_key]),
                error_key: float(rec[error_key]),
            }
        )
    if not pts:
        return {"point_count": 0, "frontier_ids": [], "dominated_ids": [], "hypervolume_normalized": 0.0}
    pf = compute_pareto_frontier(pts, minimize_keys=("disk_mb", speed_key, error_key), id_key="id")
    return {
        "minimize_keys": pf["minimize_keys"],
        "point_count": pf["point_count"],
        "frontier_count": pf["frontier_count"],
        "frontier_ids": pf["frontier_ids"],
        "dominated_ids": pf["dominated_ids"],
        "hypervolume_normalized": pf["hypervolume_normalized"],
    }


# ---------------------------------------------------------------------------
# Pure-Python + NumPy Deterministic Exact-SNR Noise Injection
# ---------------------------------------------------------------------------


def _generate_pink_noise_pure(n: int, rng: random.Random) -> list[float]:
    """Paul Kellet 7-pole pink-noise filter driven by deterministic seeded unit-variance Gaussian white noise."""
    b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
    out: list[float] = [0.0] * n
    for i in range(n):
        w = rng.gauss(0.0, 1.0)
        b0 = 0.99886 * b0 + w * 0.0555179
        b1 = 0.99332 * b1 + w * 0.0750759
        b2 = 0.96900 * b2 + w * 0.1538520
        b3 = 0.86650 * b3 + w * 0.3104856
        b4 = 0.55000 * b4 + w * 0.5329522
        b5 = -0.7616 * b5 - w * 0.0168980
        out[i] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362
        b6 = w * 0.115926
    return out


def add_noise_at_snr_db(
    wav: Any,
    snr_db: float | int | str | None,
    seed: int = DEFAULT_SEED,
    *,
    noise_type: str = "pink",
) -> Any:
    """Inject deterministic seeded white or pink Gaussian noise at exact target SNR (dB).

    Works seamlessly on both pure-Python float sequences (`list`/`tuple`, zero NumPy required)
    and `numpy.ndarray` waveforms (vectorized fast path). When `snr_db` is `None` or `"clean"`,
    returns an unmodified copy of `wav`.
    """
    if noise_type not in ("pink", "white"):
        raise ValueError(f"Unsupported noise_type {noise_type!r}; expected 'pink' or 'white'")

    is_clean = snr_db is None or (isinstance(snr_db, str) and snr_db.strip().lower() == "clean")
    if not is_clean:
        target_snr = float(snr_db)  # type: ignore[arg-type]
        if not math.isfinite(target_snr):
            raise ValueError(f"snr_db must be finite or 'clean', got {snr_db!r}")
    else:
        target_snr = math.inf

    # Fast NumPy path when caller passes an ndarray
    if hasattr(wav, "__array__") and not isinstance(wav, (list, tuple)):
        import numpy as np

        x = np.asarray(wav, dtype=np.float64).reshape(-1)
        if is_clean or x.size == 0:
            return np.asarray(x, dtype=np.float32).copy()
        sig_power = float(np.mean(x * x))
        if sig_power <= 1e-12:
            return np.asarray(x, dtype=np.float32).copy()

        np_rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
        white = np_rng.standard_normal(x.size)
        if noise_type == "pink":
            spec = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(x.size)
            scale = np.ones_like(freqs)
            if freqs.size > 1:
                scale[1:] = 1.0 / np.sqrt(freqs[1:])
            noise = np.fft.irfft(spec * scale, n=x.size)
        else:
            noise = white
        noise = noise - float(np.mean(noise))
        noise_power = float(np.mean(noise * noise))
        if noise_power <= 1e-18:
            return np.asarray(x, dtype=np.float32).copy()
        target_noise_power = sig_power / (10.0 ** (target_snr / 10.0))
        gain = math.sqrt(target_noise_power / noise_power)
        return (x + gain * noise).astype(np.float32)

    # Pure-Python path (zero NumPy dependency)
    xs = [float(v) for v in wav]
    n = len(xs)
    if is_clean or n == 0:
        return list(xs)
    sig_power = sum(v * v for v in xs) / float(n)
    if sig_power <= 1e-12:
        return list(xs)

    rng = random.Random(int(seed))
    if noise_type == "pink":
        noise = _generate_pink_noise_pure(n, rng)
    else:
        noise = [rng.gauss(0.0, 1.0) for _ in range(n)]
    mean_n = sum(noise) / float(n)
    noise = [v - mean_n for v in noise]
    noise_power = sum(v * v for v in noise) / float(n)
    if noise_power <= 1e-18:
        return list(xs)
    target_noise_power = sig_power / (10.0 ** (target_snr / 10.0))
    gain = math.sqrt(target_noise_power / noise_power)
    return [x_i + gain * n_i for x_i, n_i in zip(xs, noise)]


def measure_snr_db(clean_wav: Any, noisy_wav: Any) -> float:
    """Measure exact empirical SNR (dB) between clean reference and noisy waveform."""
    if hasattr(clean_wav, "__array__") and not isinstance(clean_wav, (list, tuple)):
        import numpy as np

        c = np.asarray(clean_wav, dtype=np.float64).reshape(-1)
        y = np.asarray(noisy_wav, dtype=np.float64).reshape(-1)
        if c.size != y.size or c.size == 0:
            raise ValueError("clean_wav and noisy_wav must be non-empty and equal length")
        diff = y - c
        p_sig = float(np.mean(c * c))
        p_noise = float(np.mean(diff * diff))
        if p_noise <= 1e-18:
            return 120.0
        return 10.0 * math.log10(max(p_sig, 1e-18) / p_noise)

    c_list = [float(v) for v in clean_wav]
    y_list = [float(v) for v in noisy_wav]
    if len(c_list) != len(y_list) or not c_list:
        raise ValueError("clean_wav and noisy_wav must be non-empty and equal length")
    n = float(len(c_list))
    p_sig = sum(v * v for v in c_list) / n
    p_noise = sum((yi - ci) * (yi - ci) for ci, yi in zip(c_list, y_list)) / n
    if p_noise <= 1e-18:
        return 120.0
    return 10.0 * math.log10(max(p_sig, 1e-18) / p_noise)


# ---------------------------------------------------------------------------
# Process RSS & Artifact Size Inspection Helpers
# ---------------------------------------------------------------------------


def get_current_rss_mb() -> float:
    """Return current process resident set size (MB) from /proc/self/status, falling back to ru_maxrss."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / 1024.0, 2)
        except Exception:
            pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(float(ru) / divisor, 2)


def measure_local_onnx_mb(path: Path, fallback_mb: float) -> float:
    if path.is_file():
        return round(path.stat().st_size / 1e6, 2)
    return round(float(fallback_mb), 2)


def measure_hf_cache_disk_mb(hf_id: str, fallback_mb: float) -> float:
    """Measure on-disk weight size (MB) of a cached HuggingFace model snapshot."""
    try:
        from huggingface_hub import snapshot_download

        snap_dir = Path(snapshot_download(hf_id, local_files_only=True))
        safetensors = list(snap_dir.glob("*.safetensors"))
        if safetensors:
            total = sum(p.stat().st_size for p in safetensors if p.is_file())
            if total > 0:
                return round(total / 1e6, 2)
        bins = list(snap_dir.glob("*.bin"))
        if bins:
            total = sum(p.stat().st_size for p in bins if p.is_file())
            if total > 0:
                return round(total / 1e6, 2)
    except Exception:
        pass
    return round(float(fallback_mb), 2)


def measure_torch_param_millions(model: Any, fallback_m: float | None) -> float | None:
    try:
        total = sum(int(p.numel()) for p in model.parameters())
        if total > 0:
            return round(total / 1e6, 2)
    except Exception:
        pass
    return round(float(fallback_m), 2) if fallback_m is not None else None


def resolve_models_dir(raw_models_dir: Path) -> Path:
    if raw_models_dir.is_dir():
        return raw_models_dir.resolve()
    cand = REPO_ROOT / raw_models_dir
    if cand.is_dir():
        return cand.resolve()
    return raw_models_dir


def load_shipped_read_meta(models_dir: Path) -> dict[str, Any]:
    """Read live shipped Shobdo Read metadata (`shobdo-read-meta.json`) instead of hardcoding v2.1."""
    meta_path = models_dir / "shobdo-read-meta.json"
    raw: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            parsed = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                raw = parsed
        except Exception:
            raw = {}

    raw_ver = str(raw.get("version") or "2.2").strip()
    revision = raw_ver if raw_ver.lower().startswith("v") else f"v{raw_ver}"
    det_file = str(raw.get("det_file") or "shobdo-read-det-int8.onnx")
    rec_file = str(raw.get("rec_file") or "shobdo-read-rec-int8.onnx")
    det_p = models_dir / det_file
    rec_p = models_dir / rec_file
    if det_p.is_file() and rec_p.is_file():
        disk_mb = round((det_p.stat().st_size + rec_p.stat().st_size) / 1e6, 2)
    elif raw.get("total_mb") is not None:
        disk_mb = round(float(raw["total_mb"]), 2)
    else:
        disk_mb = 6.19

    param_m = float(raw["param_millions"]) if raw.get("param_millions") is not None else 3.09
    max_w = int(raw.get("max_w") or (640 if revision >= "v2.3" else 512))
    return {
        "meta_path": str(meta_path) if meta_path.is_file() else None,
        "version": raw_ver.lstrip("vV"),
        "revision": revision,
        "experiment_id": raw.get("experiment_id"),
        "preset": raw.get("preset"),
        "det_file": det_file,
        "rec_file": rec_file,
        "disk_mb": disk_mb,
        "param_millions": param_m,
        "max_w": max_w,
        "vocab_size": int(raw.get("vocab_size") or 188),
        "display_label": f"Shobdo Read {revision} INT8 (DBNet-Lite + SVTR-LCNet)",
    }


def load_shipped_sense_meta(models_dir: Path) -> dict[str, Any]:
    """Read live shipped Shobdo Sense metadata (`shobdo-sense-meta.json`) and ONNX footprint."""
    meta_path = models_dir / "shobdo-sense-meta.json"
    raw: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            parsed = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                raw = parsed
        except Exception:
            raw = {}

    raw_ver = str(raw.get("version") or "2.0").strip()
    revision = raw_ver if raw_ver.lower().startswith("v") else f"v{raw_ver}"
    enc_file = str(raw.get("encoder_file") or "shobdo-sense-encoder-int8.onnx")
    dec_file = str(raw.get("decoder_file") or "shobdo-sense-decoder-int8.onnx")
    enc_p = models_dir / enc_file
    dec_p = models_dir / dec_file
    if enc_p.is_file() and dec_p.is_file():
        disk_mb = round((enc_p.stat().st_size + dec_p.stat().st_size) / 1e6, 2)
    elif raw.get("total_mb") is not None:
        disk_mb = round(float(raw["total_mb"]), 2)
    else:
        disk_mb = 48.13
    return {
        "meta_path": str(meta_path) if meta_path.is_file() else None,
        "version": raw_ver.lstrip("vV"),
        "revision": revision,
        "encoder_file": enc_file,
        "decoder_file": dec_file,
        "disk_mb": disk_mb,
        "param_millions": 45.26,
        "cpu_1t_tokens_per_sec_meta": raw.get("cpu_1t_tokens_per_sec"),
        "display_label": f"Shobdo Sense {revision} INT8 (4-Loop Hybrid Encoder + 8-Layer Decoder)",
    }


def resolve_ear_kn3_lm_path(models_dir: Path, explicit_path: Path | None = None) -> Path | None:
    """Resolve `shobdo-ear-kn3-lm.json.gz` path; explicit path fails closed if absent."""
    if explicit_path is not None:
        cand = Path(explicit_path).expanduser()
        if cand.is_dir():
            cand = cand / DEFAULT_EAR_KN3_LM_FILENAME
        if cand.is_file():
            return cand.resolve()
        raise FileNotFoundError(f"Explicit Ear KN3 LM artifact not found: {cand}")
    default_cand = models_dir / DEFAULT_EAR_KN3_LM_FILENAME
    if default_cand.is_file():
        return default_cand.resolve()
    return None


def rescore_ear_nbest_hypotheses(
    nbest_pairs_list: Sequence[Sequence[tuple[str, float] | Mapping[str, Any]]],
    kn3_lm: Any,
    *,
    lm_weight: float = DEFAULT_EAR_KN3_LM_WEIGHT,
    word_bonus: float = DEFAULT_EAR_KN3_WORD_BONUS,
    char_backoff_weight: float = DEFAULT_EAR_KN3_CHAR_BACKOFF_WEIGHT,
) -> tuple[list[str], float]:
    """Rescore cached CTC Beam-K N-best hypotheses using `rescore_ctc_nbest_with_kn_lm`."""
    from shobdo.kn_lm import rescore_ctc_nbest_with_kn_lm

    t0 = time.perf_counter()
    hyps: list[str] = []
    for pairs in nbest_pairs_list:
        if pairs:
            ranked = rescore_ctc_nbest_with_kn_lm(
                pairs,
                kn3_lm,
                lm_weight=float(lm_weight),
                word_bonus=float(word_bonus),
                char_backoff_weight=float(char_backoff_weight),
            )
            hyps.append(ranked[0]["text"] if ranked else "")
        else:
            hyps.append("")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return hyps, elapsed_ms


def _strip_sense_dialect_output(text: str) -> tuple[str | None, str]:
    """Parse `[Region] <standard_bangla> [| <en>]` output emitted by Sense `<dialect>` mode."""
    s = str(text or "").strip()
    pred_region: str | None = None
    m = _DIALECT_TAG_RE.match(s)
    if m:
        pred_region = m.group(1).strip()
        s = s[m.end() :].strip()
    if " | " in s:
        s = s.split(" | ", 1)[0].strip()
    return pred_region, normalize_bn_nfc(s)


def parse_tasks_arg(raw_tasks: str) -> list[str]:
    parts = [p.strip().lower() for p in str(raw_tasks or "").split(",") if p.strip()]
    if not parts:
        raise ValueError(f"--tasks must specify at least one of {VALID_TASKS}")
    bad = [p for p in parts if p not in VALID_TASKS]
    if bad:
        raise ValueError(f"Unknown --tasks entries {bad!r}; valid choices: {VALID_TASKS}")
    # Preserve canonical ordering while deduplicating
    seen: set[str] = set()
    ordered: list[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            ordered.append(p)
    return ordered


# ---------------------------------------------------------------------------
# Live Colab / CPU Dependency Provisioning & Data Loaders (Lazy Heavy Imports)
# ---------------------------------------------------------------------------


def _ensure_live_packages(tasks: Sequence[str]) -> None:
    """Install required runtime libraries cleanly on Colab if missing."""
    pkgs = ["numpy", "onnxruntime", "huggingface_hub", "pyarrow"]
    if any(t in tasks for t in ("asr", "snr", "tts")):
        pkgs.extend(["soundfile", "scipy", "transformers"])
    elif "sense" in tasks:
        pkgs.append("transformers")
    if "ocr" in tasks:
        pkgs.append("Pillow")
    missing = []
    for pkg in pkgs:
        mod = "PIL" if pkg == "Pillow" else pkg
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[sota-bench] Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

    if "ocr" in tasks and os.name == "posix" and Path("/usr/bin/apt-get").is_file() and os.geteuid() == 0:
        try:
            from PIL import features

            raqm_ok = bool(features.check("raqm"))
        except Exception:
            raqm_ok = False
        if not raqm_ok:
            subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(
                ["apt-get", "install", "-y", "-qq", "libraqm-dev", "libharfbuzz-dev", "fonts-noto-core", "fonts-lohit-beng-bengali"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def _decode_audio_16k(aud_bytes: bytes, max_sec: float = 16.0):
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    wav, sr = sf.read(io.BytesIO(aud_bytes), dtype="float64", always_2d=True)
    wav = wav.mean(axis=1) if wav.shape[1] > 1 else wav[:, 0]
    if sr != 16000:
        g = math.gcd(int(sr), 16000)
        wav = resample_poly(wav, 16000 // g, int(sr) // g)
    dur = len(wav) / 16000.0
    if dur < 0.7 or dur > max_sec:
        return None, 0.0
    peak = float(np.abs(wav).max()) if wav.size else 0.0
    if peak < 1e-4:
        return None, 0.0
    return (0.95 * wav / peak).astype(np.float32), dur


def _fast_log_mel_16k(pcm16_np):
    """Vectorized NumPy HTK log-mel matching shobdo_ear.frontend.extract_log_mel."""
    global _FB_NP, _WIN_NP
    import numpy as np
    from shobdo_ear.frontend import HOP, LOG_FLOOR, N_BINS, N_FFT, N_MELS, PREEMPH, SR, WIN, build_hann_window, build_htk_mel_bank

    x = np.asarray(pcm16_np, dtype=np.float32)
    if x.size < WIN:
        return np.zeros((0, N_MELS), dtype=np.float32)
    if _WIN_NP is None:
        _WIN_NP = np.asarray(build_hann_window(WIN), dtype=np.float32)
    if _FB_NP is None:
        fb = np.zeros((N_MELS, N_BINS), dtype=np.float32)
        for m, sparse in enumerate(build_htk_mel_bank(SR, N_FFT, N_MELS)):
            for k, w in sparse:
                fb[m, k] = w
        _FB_NP = fb
    pe = np.empty_like(x)
    pe[0] = x[0]
    pe[1:] = x[1:] - PREEMPH * x[:-1]
    n_frames = 1 + (len(pe) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + (np.arange(n_frames) * HOP)[:, None]
    frames = pe[idx] * _WIN_NP[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    return np.log(np.maximum(power @ _FB_NP.T, LOG_FLOOR)).astype(np.float32)


def _stream_ear_log_probs_1t(ear_engine: Any, pcm16_np) -> tuple[list[list[float]], float, float, int]:
    """Run EarONNX in 320 ms causal chunks on 1T CPU; returns (active_lp, total_fe_enc_ms, enc_only_ms, n_chunks)."""
    import numpy as np
    from shobdo_ear.frontend import LOG_FLOOR

    t_all0 = time.perf_counter()
    mel = _fast_log_mel_16k(pcm16_np)
    if len(mel) == 0:
        return [], 0.0, 0.0, 0
    log_floor = math.log(LOG_FLOOR)
    if (m_mean := ear_engine.meta.get("mel_mean")) and (m_inv := ear_engine.meta.get("mel_inv_std")):
        mean_v = np.asarray(m_mean, dtype=np.float32)
        inv_v = np.asarray(m_inv, dtype=np.float32)
        mel = (mel - mean_v[None, :]) * inv_v[None, :]
        pad_vec = ((log_floor - mean_v) * inv_v).astype(np.float32)
    else:
        pad_vec = np.full((mel.shape[1],), log_floor, dtype=np.float32)

    chunk_frames = int(ear_engine.meta.get("chunk_mel_frames", 32))
    caches = ear_engine.reset_caches()
    lp_rows: list[list[float]] = []
    raw_len = len(mel)
    out_index = {name: idx for idx, name in enumerate(getattr(ear_engine, "_output_names", ()))}
    lp_idx = out_index.get("log_probs", 0)
    n_chunks = 0
    t_enc0 = time.perf_counter()
    for st in range(0, raw_len, chunk_frames):
        chunk = mel[st : st + chunk_frames]
        if len(chunk) < chunk_frames:
            pad_n = chunk_frames - len(chunk)
            chunk = np.concatenate((chunk, np.broadcast_to(pad_vec[None, :], (pad_n, mel.shape[1]))), axis=0)
        outs = ear_engine.session.run(None, {"mel": chunk[None, :, :], **caches})
        caches = {k: outs[out_index.get(f"next_{k}", i + 1)] for i, k in enumerate(ear_engine._cache_names)}
        lp_rows.extend(outs[lp_idx][0].tolist())
        n_chunks += 1
    enc_ms = (time.perf_counter() - t_enc0) * 1000.0
    total_ms = (time.perf_counter() - t_all0) * 1000.0
    return lp_rows[: max(raw_len // 8, 1)], total_ms, enc_ms, n_chunks


def _load_asr_splits(work_dir: Path, n_per_split: int) -> dict[str, list[dict[str, Any]]]:
    """Load held-out SUBAK.KO test, IndicTTS test, and zero-shot FLEURS-bn test audio splits."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from shobdo_voice.ingest import is_allowed_subak_row

    splits: dict[str, list[dict[str, Any]]] = {k: [] for k in ASR_SPLITS}
    api = HfApi()

    # 1. SUST-CSE-Speech/SUBAK.KO held-out test split (exclude YT rows)
    print(f"[sota-bench][ASR] Loading SUBAK.KO test (N={n_per_split})...", flush=True)
    sub_files = sorted(
        f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset")
        if f.startswith("data/") and "/test-" in f and f.endswith(".parquet")
    )
    if not sub_files:
        sub_files = sorted(
            f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset")
            if "test" in f.lower() and f.endswith(".parquet")
        )
    for rel in sub_files[:2]:
        if len(splits["subakko_bd_test"]) >= n_per_split:
            break
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(work_dir / "hf_subak")))
        tbl = pq.read_table(lp)
        cols = set(tbl.column_names)
        tcol = next((c for c in ("transcription", "sentence", "text", "transcript") if c in cols), "transcription")
        for idx, row in enumerate(tbl.to_pylist()):
            if len(splits["subakko_bd_test"]) >= n_per_split:
                break
            if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}):
                continue
            txt = normalize_bn_nfc(str(row.get(tcol) or ""))
            aud = row.get("audio")
            if not txt or len(txt) < 4 or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=14.0)
            if pcm is not None:
                splits["subakko_bd_test"].append({"pcm": pcm, "dur": dur, "ref": txt})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    # 2. SPRINGLab/IndicTTS_Bengali deterministic held-out test split (idx % 20 == 0)
    print(f"[sota-bench][ASR] Loading IndicTTS test (N={n_per_split})...", flush=True)
    ind_files = sorted(
        f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset")
        if f.endswith(".parquet")
    )
    idx_ind = 0
    for rel in ind_files:
        if len(splits["indictts_in_test"]) >= n_per_split:
            break
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(work_dir / "hf_ind")))
        tbl = pq.read_table(lp)
        cols = set(tbl.column_names)
        tcol = next((c for c in ("text", "sentence", "transcript") if c in cols), None)
        if tcol:
            for row in tbl.to_pylist():
                txt = normalize_bn_nfc(str(row.get(tcol) or ""))
                if len(txt) < 4:
                    continue
                is_test = (idx_ind % 20 == 0)
                idx_ind += 1
                if not is_test:
                    continue
                if len(splits["indictts_in_test"]) >= n_per_split:
                    break
                aud = row.get("audio")
                if not isinstance(aud, dict) or not aud.get("bytes"):
                    continue
                pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=14.0)
                if pcm is not None:
                    splits["indictts_in_test"].append({"pcm": pcm, "dur": dur, "ref": txt})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    # 3. google/fleurs bn_in zero-shot held-out test split
    print(f"[sota-bench][ASR] Loading zero-shot FLEURS-bn test (N={n_per_split})...", flush=True)
    fl_files = sorted(
        f for f in api.list_repo_files("google/fleurs", repo_type="dataset", revision="refs/convert/parquet")
        if "bn_in" in f and "test" in f and f.endswith(".parquet")
    )
    fl_rev: str | None = "refs/convert/parquet"
    if not fl_files:
        fl_files = sorted(
            f for f in api.list_repo_files("google/fleurs", repo_type="dataset")
            if "bn_in" in f and "test" in f and f.endswith(".parquet")
        )
        fl_rev = None
    if fl_files:
        lp = Path(
            hf_hub_download(
                "google/fleurs",
                fl_files[0],
                repo_type="dataset",
                revision=fl_rev,
                local_dir=str(work_dir / "hf_fleurs"),
            )
        )
        tbl = pq.read_table(lp)
        cols = set(tbl.column_names)
        tcol = next((c for c in ("transcription", "raw_transcription", "text") if c in cols), "transcription")
        for row in tbl.to_pylist():
            if len(splits["fleurs_bn_test"]) >= n_per_split:
                break
            txt = normalize_bn_nfc(str(row.get(tcol) or ""))
            aud = row.get("audio")
            if not txt or len(txt) < 4 or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=16.0)
            if pcm is not None:
                splits["fleurs_bn_test"].append({"pcm": pcm, "dur": dur, "ref": txt})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    print(
        "[sota-bench][ASR] Loaded splits: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()),
        flush=True,
    )
    return splits


class _HFASRRunner:
    """Unified HuggingFace ASR runner supporting Whisper & CTC models with GPU accuracy + 1T CPU timing."""

    def __init__(self, hf_id: str, *, force_bn_whisper: bool = True, default_disk_mb: float = 0.0, default_param_m: float = 0.0):
        import torch
        from transformers import AutoConfig, AutoModelForCTC, AutoProcessor, WhisperForConditionalGeneration, WhisperProcessor

        self.hf_id = hf_id
        self.force_bn_whisper = bool(force_bn_whisper)
        self.cfg = AutoConfig.from_pretrained(hf_id)
        self.model_type = str(getattr(self.cfg, "model_type", "")).lower()

        if self.model_type == "whisper":
            self.processor = WhisperProcessor.from_pretrained(hf_id)
            self.model = WhisperForConditionalGeneration.from_pretrained(hf_id).eval()
            if self.force_bn_whisper and getattr(self.model, "generation_config", None) is not None:
                self.model.generation_config.forced_decoder_ids = None
        else:
            self.processor = AutoProcessor.from_pretrained(hf_id)
            self.model = AutoModelForCTC.from_pretrained(hf_id).eval()

        self.disk_mb = measure_hf_cache_disk_mb(hf_id, default_disk_mb)
        self.param_millions = measure_torch_param_millions(self.model, default_param_m)
        self.has_cuda = bool(torch.cuda.is_available())
        self.peak_rss_mb = get_current_rss_mb()

    def _infer_whisper_batch(self, wavs_16k: Sequence[Any], device: Any, dtype: Any) -> list[str]:
        import torch

        feats = self.processor(list(wavs_16k), sampling_rate=16000, return_tensors="pt").input_features.to(
            device=device, dtype=dtype
        )
        gen_kwargs: dict[str, Any] = {"max_new_tokens": 440}
        if self.force_bn_whisper:
            gen_kwargs["language"] = "bn"
            gen_kwargs["task"] = "transcribe"
        with torch.inference_mode():
            try:
                ids = self.model.generate(feats, **gen_kwargs)
            except (TypeError, ValueError):
                fallback_kw: dict[str, Any] = {"max_new_tokens": 440}
                if self.force_bn_whisper and hasattr(self.processor, "get_decoder_prompt_ids"):
                    fallback_kw["forced_decoder_ids"] = self.processor.get_decoder_prompt_ids(
                        language="bn", task="transcribe"
                    )
                ids = self.model.generate(feats, **fallback_kw)
        return [str(s).strip() for s in self.processor.batch_decode(ids, skip_special_tokens=True)]

    def _infer_ctc_batch(self, wavs_16k: Sequence[Any], device: Any, dtype: Any) -> list[str]:
        import torch

        inputs = self.processor(list(wavs_16k), sampling_rate=16000, return_tensors="pt", padding=True)
        iv = inputs.input_values.to(device=device, dtype=dtype)
        with torch.inference_mode():
            logits = self.model(iv).logits
            pred_ids = torch.argmax(logits, dim=-1)
        return [str(s).strip() for s in self.processor.batch_decode(pred_ids)]

    def transcribe_all(self, wavs_16k: Sequence[Any], *, batch_size: int = 8) -> tuple[list[str], str]:
        """Run full-split decoding (GPU FP16 when CUDA is available, else CPU FP32)."""
        import torch

        if self.has_cuda:
            dev = torch.device("cuda")
            dtype = torch.float16
            self.model.to(device=dev, dtype=dtype)
        else:
            dev = torch.device("cpu")
            dtype = torch.float32
            self.model.to(device=dev, dtype=dtype)

        hyps: list[str] = []
        for i in range(0, len(wavs_16k), max(1, batch_size)):
            batch = wavs_16k[i : i + max(1, batch_size)]
            if self.model_type == "whisper":
                hyps.extend(self._infer_whisper_batch(batch, dev, dtype))
            else:
                hyps.extend(self._infer_ctc_batch(batch, dev, dtype))
        return hyps, ("cuda" if self.has_cuda else "cpu")

    def benchmark_cpu_1t(
        self,
        wavs_16k: Sequence[Any],
        durs_s: Sequence[float],
        *,
        max_n: int = DEFAULT_CPU_TIMING_N,
        cap_s: float = DEFAULT_CPU_TIMING_CAP_S,
    ) -> dict[str, Any]:
        """Measure genuine 1-thread CPU FP32 RTF and ms/utt on matched clips."""
        import torch

        if not wavs_16k:
            return {"cpu_1t_rtf": 0.0, "cpu_1t_ms_per_utt": 0.0, "cpu_1t_timing_n": 0, "peak_rss_mb": self.peak_rss_mb}

        prev_threads = torch.get_num_threads()
        dev = torch.device("cpu")
        dtype = torch.float32
        try:
            torch.set_num_threads(1)
            self.model.to(device=dev, dtype=dtype)
            self.peak_rss_mb = max(self.peak_rss_mb, get_current_rss_mb())
            # Warmup on clip 0
            if self.model_type == "whisper":
                self._infer_whisper_batch([wavs_16k[0]], dev, dtype)
            else:
                self._infer_ctc_batch([wavs_16k[0]], dev, dtype)

            limit = min(len(wavs_16k), max(1, int(max_n)))
            wall_s = 0.0
            audio_s = 0.0
            timed_n = 0
            for idx in range(limit):
                t0 = time.perf_counter()
                if self.model_type == "whisper":
                    self._infer_whisper_batch([wavs_16k[idx]], dev, dtype)
                else:
                    self._infer_ctc_batch([wavs_16k[idx]], dev, dtype)
                dt = time.perf_counter() - t0
                wall_s += dt
                audio_s += float(durs_s[idx])
                timed_n += 1
                self.peak_rss_mb = max(self.peak_rss_mb, get_current_rss_mb())
                if timed_n >= 3 and wall_s >= float(cap_s):
                    break
        finally:
            torch.set_num_threads(prev_threads)

        return {
            "cpu_1t_rtf": round(wall_s / max(audio_s, 1e-6), 4),
            "cpu_1t_ms_per_utt": round((wall_s * 1000.0) / max(timed_n, 1), 2),
            "cpu_1t_timing_n": timed_n,
            "cpu_1t_timing_audio_s": round(audio_s, 2),
            "peak_rss_mb": round(self.peak_rss_mb, 2),
        }

    def close(self) -> None:
        import torch

        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Task 1: Live ASR Head-to-Head Pareto
# ---------------------------------------------------------------------------


def run_task_1_asr_pareto(
    models_dir: Path,
    splits: Mapping[str, list[dict[str, Any]]],
    *,
    cpu_timing_n: int = DEFAULT_CPU_TIMING_N,
    cpu_timing_cap_s: float = DEFAULT_CPU_TIMING_CAP_S,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
    ear_lm_path: Path | None = None,
    ear_lm_weight: float = DEFAULT_EAR_KN3_LM_WEIGHT,
    ear_word_bonus: float = DEFAULT_EAR_KN3_WORD_BONUS,
    ear_char_backoff_weight: float = DEFAULT_EAR_KN3_CHAR_BACKOFF_WEIGHT,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run Task 1 ASR head-to-head across SUBAK.KO, IndicTTS, and FLEURS-bn.

    Evaluates BOTH raw Shobdo Ear v1.4 Beam-8 AND Beam-8 + KN3 LM (`shobdo-ear-kn3-lm.json.gz`,
    using `shobdo.ear.load_ear_lm` + `rescore_ctc_nbest_with_kn_lm`) alongside Greedy and all
    registered external SOTA ASR baselines.
    """
    from shobdo import EarONNX
    from shobdo.ear import load_ear_lm
    from shobdo_ear.frontend import ctc_greedy_decode
    from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm

    ear_path = models_dir / "shobdo-ear-fc22-int8.onnx"
    if not ear_path.is_file():
        raise FileNotFoundError(f"Missing Shobdo Ear ONNX artifact: {ear_path}")
    ear_disk_mb = measure_local_onnx_mb(ear_path, 23.31)

    kn3_path = resolve_ear_kn3_lm_path(models_dir, ear_lm_path)
    kn3_lm: Any = None
    kn3_disk_mb = 0.0
    kn3_gzip_bytes = 0
    kn3_schema_version = 2
    kn3_skip_reason: str | None = None
    if kn3_path is not None:
        try:
            kn3_lm = load_ear_lm(kn3_path)
            kn3_gzip_bytes = int(kn3_path.stat().st_size)
            kn3_disk_mb = round(kn3_gzip_bytes / 1e6, 2)
            kn3_schema_version = int((getattr(kn3_lm, "meta", None) or {}).get("schema_version", 2))
            print(
                f"[sota-bench][Task 1] Loaded Ear KN3 LM {kn3_path.name} ({kn3_disk_mb} MB, "
                f"schema_v={kn3_schema_version}, lw={ear_lm_weight}, wb={ear_word_bonus}, cw={ear_char_backoff_weight})",
                flush=True,
            )
        except Exception as exc:
            kn3_skip_reason = f"Failed to load {kn3_path.name}: {exc}"
            print(f"[sota-bench][Task 1] Ear KN3 LM warning: {kn3_skip_reason}", flush=True)
    else:
        kn3_skip_reason = f"{DEFAULT_EAR_KN3_LM_FILENAME} not found in {models_dir}"

    split_reports: dict[str, dict[str, Any]] = {}
    anchor_cache: dict[str, dict[str, Any]] = {}
    kn3_split_summary: dict[str, dict[str, Any]] = {}

    # 1. Evaluate Shobdo Ear v1.4 INT8 (raw Beam-8, Beam-8 + KN3 LM, & Greedy) on strict 1T CPU
    print(f"[sota-bench][Task 1] Evaluating Shobdo Ear v1.4 INT8 ({ear_disk_mb} MB) on 1T CPU...", flush=True)
    ear = EarONNX(ear_path, threads=1)
    blank_id = int(getattr(ear, "blank_id", 0))
    ear_rss_mb = get_current_rss_mb()

    for sp_idx, (sp_name, items) in enumerate(splits.items()):
        if not items:
            continue
        refs = [it["ref"] for it in items]
        durs = [float(it["dur"]) for it in items]
        tot_audio_s = sum(durs)
        beam_hyps: list[str] = []
        nbest_pairs_all: list[list[tuple[str, float]]] = []
        greedy_hyps: list[str] = []
        fe_enc_ms_tot = enc_ms_tot = beam_dec_ms_tot = greedy_dec_ms_tot = 0.0
        n_chunks_tot = 0

        for it in items:
            active_lp, fe_enc_ms, enc_ms, n_ch = _stream_ear_log_probs_1t(ear, it["pcm"])
            fe_enc_ms_tot += fe_enc_ms
            enc_ms_tot += enc_ms
            n_chunks_tot += n_ch

            t_b0 = time.perf_counter()
            if active_lp:
                nb = ctc_prefix_beam_with_lm(
                    active_lp,
                    ear.pieces,
                    blank_id=blank_id,
                    beam_size=8,
                    lm=None,
                    lm_weight=0.0,
                    word_bonus=0.0,
                    return_nbest=True,
                )
                b_hyp = str(nb[0]["text"]) if nb else ""
                nb_pairs = [(str(h["text"]), float(h["acoustic_score"])) for h in nb]
            else:
                b_hyp = ""
                nb_pairs = []
            beam_dec_ms_tot += (time.perf_counter() - t_b0) * 1000.0
            beam_hyps.append(b_hyp)
            nbest_pairs_all.append(nb_pairs)

            t_g0 = time.perf_counter()
            if active_lp:
                g_ids = [max(range(len(r)), key=lambda i: r[i]) for r in active_lp]
                g_hyp = ctc_greedy_decode(g_ids, ear.pieces, blank_id=blank_id)
            else:
                g_hyp = ""
            greedy_dec_ms_tot += (time.perf_counter() - t_g0) * 1000.0
            greedy_hyps.append(g_hyp)
            ear_rss_mb = max(ear_rss_mb, get_current_rss_mb())

        n = len(items)
        chunk_ms = round(enc_ms_tot / max(n_chunks_tot, 1), 2)
        beam_wall_s = (fe_enc_ms_tot + beam_dec_ms_tot) / 1000.0
        greedy_wall_s = (fe_enc_ms_tot + greedy_dec_ms_tot) / 1000.0

        beam_sc = score_text_predictions(refs, beam_hyps, mode="asr")
        greedy_sc = score_text_predictions(refs, greedy_hyps, mode="asr")

        beam_rtf = round(beam_wall_s / max(tot_audio_s, 1e-6), 4)
        beam_rec = {
            "model_id": "shobdo_ear_v14_beam8",
            "source_id": ear_path.name,
            "status": "ok",
            "n": n,
            "cer_pct": beam_sc["cer_pct"],
            "wer_pct": beam_sc["wer_pct"],
            "exact_pct": beam_sc["exact_pct"],
            "cpu_1t_rtf": beam_rtf,
            "encoder_only_cpu_1t_rtf": round((enc_ms_tot / 1000.0) / max(tot_audio_s, 1e-6), 4),
            "cpu_1t_ms_per_utt": round((beam_wall_s * 1000.0) / max(n, 1), 2),
            "cpu_1t_timing_n": n,
            "streaming_chunk_ms": chunk_ms,
            "disk_mb": ear_disk_mb,
            "peak_rss_mb": round(ear_rss_mb, 2),
            "param_millions": 20.56,
            "license": "Apache-2.0",
            "is_streaming": True,
            "accuracy_device": "cpu",
            **compute_pareto_efficiency(
                shobdo_disk_mb=ear_disk_mb,
                shobdo_speed_metric=beam_rtf,
                shobdo_err_pct=beam_sc["cer_pct"],
                baseline_disk_mb=ear_disk_mb,
                baseline_speed_metric=beam_rtf,
                baseline_err_pct=beam_sc["cer_pct"],
                is_anchor=True,
            ),
            "paired_vs_shobdo_beam8": None,
            "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], beam_hyps[:3])],
        }

        greedy_rtf = round(greedy_wall_s / max(tot_audio_s, 1e-6), 4)
        greedy_rec = {
            "model_id": "shobdo_ear_v14_greedy",
            "source_id": ear_path.name,
            "status": "ok",
            "n": n,
            "cer_pct": greedy_sc["cer_pct"],
            "wer_pct": greedy_sc["wer_pct"],
            "exact_pct": greedy_sc["exact_pct"],
            "cpu_1t_rtf": greedy_rtf,
            "encoder_only_cpu_1t_rtf": round((enc_ms_tot / 1000.0) / max(tot_audio_s, 1e-6), 4),
            "cpu_1t_ms_per_utt": round((greedy_wall_s * 1000.0) / max(n, 1), 2),
            "cpu_1t_timing_n": n,
            "streaming_chunk_ms": chunk_ms,
            "disk_mb": ear_disk_mb,
            "peak_rss_mb": round(ear_rss_mb, 2),
            "param_millions": 20.56,
            "license": "Apache-2.0",
            "is_streaming": True,
            "accuracy_device": "cpu",
            **compute_pareto_efficiency(
                shobdo_disk_mb=ear_disk_mb,
                shobdo_speed_metric=beam_rtf,
                shobdo_err_pct=beam_sc["cer_pct"],
                baseline_disk_mb=ear_disk_mb,
                baseline_speed_metric=greedy_rtf,
                baseline_err_pct=greedy_sc["cer_pct"],
            ),
            "paired_vs_shobdo_beam8": compute_paired_comparison(
                beam_sc, greedy_sc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed
            ),
            "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], greedy_hyps[:3])],
        }

        if kn3_lm is not None and kn3_path is not None:
            kn3_hyps, kn3_rescore_ms_tot = rescore_ear_nbest_hypotheses(
                nbest_pairs_all,
                kn3_lm,
                lm_weight=ear_lm_weight,
                word_bonus=ear_word_bonus,
                char_backoff_weight=ear_char_backoff_weight,
            )
            kn3_sc = score_text_predictions(refs, kn3_hyps, mode="asr")
            kn3_wall_s = (fe_enc_ms_tot + beam_dec_ms_tot + kn3_rescore_ms_tot) / 1000.0
            kn3_rtf = round(kn3_wall_s / max(tot_audio_s, 1e-6), 4)
            kn3_total_disk_mb = round(ear_disk_mb + kn3_disk_mb, 2)
            kn3_dcer = round(kn3_sc["cer_pct"] - beam_sc["cer_pct"], 2)
            kn3_dwer = round(kn3_sc["wer_pct"] - beam_sc["wer_pct"], 2)
            kn3_paired = compute_paired_comparison(
                kn3_sc,
                beam_sc,
                metrics=("cer", "wer"),
                n_resamples=bootstrap_resamples,
                seed=seed + 503 + sp_idx * 47,
            )
            kn3_rec: dict[str, Any] = {
                "model_id": "shobdo_ear_v14_beam8_kn3_lm",
                "display_name": "Shobdo Ear v1.4 INT8 (Beam-8 + KN3 LM, 320ms Streaming)",
                "source_id": f"{ear_path.name} + {kn3_path.name}",
                "lm_artifact": kn3_path.name,
                "lm_schema_version": kn3_schema_version,
                "lm_gzip_bytes": kn3_gzip_bytes,
                "lm_disk_mb": kn3_disk_mb,
                "lm_weight": float(ear_lm_weight),
                "word_bonus": float(ear_word_bonus),
                "char_backoff_weight": float(ear_char_backoff_weight),
                "status": "ok",
                "n": n,
                "cer_pct": kn3_sc["cer_pct"],
                "wer_pct": kn3_sc["wer_pct"],
                "exact_pct": kn3_sc["exact_pct"],
                "delta_cer_vs_beam8_pp": kn3_dcer,
                "delta_wer_vs_beam8_pp": kn3_dwer,
                "cpu_1t_rtf": kn3_rtf,
                "rescore_ms_per_utt": round(kn3_rescore_ms_tot / max(n, 1), 4),
                "cpu_1t_ms_per_utt": round((kn3_wall_s * 1000.0) / max(n, 1), 2),
                "cpu_1t_timing_n": n,
                "streaming_chunk_ms": chunk_ms,
                "disk_mb": kn3_total_disk_mb,
                "peak_rss_mb": round(max(ear_rss_mb, get_current_rss_mb()), 2),
                "param_millions": 20.56,
                "license": "Apache-2.0",
                "is_streaming": True,
                "accuracy_device": "cpu",
                **compute_pareto_efficiency(
                    shobdo_disk_mb=ear_disk_mb,
                    shobdo_speed_metric=beam_rtf,
                    shobdo_err_pct=beam_sc["cer_pct"],
                    baseline_disk_mb=kn3_total_disk_mb,
                    baseline_speed_metric=kn3_rtf,
                    baseline_err_pct=kn3_sc["cer_pct"],
                ),
                "paired_vs_shobdo_beam8": kn3_paired,
                "examples": [{"ref": r, "beam8": b, "kn3_lm": h} for r, b, h in zip(refs[:3], beam_hyps[:3], kn3_hyps[:3])],
            }
            kn3_split_summary[sp_name] = {
                "beam8_cer_pct": beam_sc["cer_pct"],
                "beam8_wer_pct": beam_sc["wer_pct"],
                "kn3_cer_pct": kn3_sc["cer_pct"],
                "kn3_wer_pct": kn3_sc["wer_pct"],
                "delta_cer_pp": kn3_dcer,
                "delta_wer_pp": kn3_dwer,
                "rescore_ms_per_utt": kn3_rec["rescore_ms_per_utt"],
                "p_value_cer": kn3_paired["cer"]["p_value"],
                "p_value_wer": kn3_paired["wer"]["p_value"],
            }
        else:
            kn3_rec = {
                "model_id": "shobdo_ear_v14_beam8_kn3_lm",
                "lm_artifact": DEFAULT_EAR_KN3_LM_FILENAME,
                "status": "skipped",
                "skip_reason": kn3_skip_reason or "KN3 LM artifact unavailable",
                "license": "Apache-2.0",
                "is_streaming": True,
            }

        anchor_cache[sp_name] = {
            "score": beam_sc,
            "disk_mb": ear_disk_mb,
            "cpu_1t_rtf": beam_rtf,
            "cer_pct": beam_sc["cer_pct"],
            "refs": refs,
        }
        split_reports[sp_name] = {
            "n": n,
            "total_audio_s": round(tot_audio_s, 2),
            "anchor_model": "shobdo_ear_v14_beam8",
            "models": {
                "shobdo_ear_v14_beam8": beam_rec,
                "shobdo_ear_v14_greedy": greedy_rec,
            },
            "ear_kn3_lm": kn3_rec,
        }
        print(
            f"[sota-bench][Task 1] {sp_name} Shobdo Ear v1.4 Beam-8: CER={beam_rec['cer_pct']}% "
            f"WER={beam_rec['wer_pct']}% 1T_RTF={beam_rec['cpu_1t_rtf']} chunk={chunk_ms}ms",
            flush=True,
        )
        if kn3_rec.get("status") == "ok":
            print(
                f"[sota-bench][Task 1] {sp_name} Shobdo Ear v1.4 + KN3 LM: CER={kn3_rec['cer_pct']}% "
                f"({kn3_rec['delta_cer_vs_beam8_pp']:+.2f}pp) WER={kn3_rec['wer_pct']}% "
                f"({kn3_rec['delta_wer_vs_beam8_pp']:+.2f}pp) rescore={kn3_rec['rescore_ms_per_utt']}ms/utt",
                flush=True,
            )

    del ear
    gc.collect()

    # 2. Evaluate external HF SOTA ASR baselines sequentially (clean RAM/VRAM release between models)
    for spec in ASR_MODELS_CATALOG:
        hf_id = spec.get("hf_id")
        if not hf_id:
            continue
        mkey = str(spec["key"])
        print(f"[sota-bench][Task 1] Loading external baseline {mkey} ({hf_id})...", flush=True)
        try:
            runner = _HFASRRunner(
                hf_id,
                force_bn_whisper=bool(spec.get("force_bn_whisper", True)),
                default_disk_mb=float(spec["default_disk_mb"]),
                default_param_m=float(spec["default_param_millions"]),
            )
        except Exception as exc:
            print(f"[sota-bench][Task 1] Failed to load {mkey} ({hf_id}): {exc}", flush=True)
            for sp_name in split_reports:
                split_reports[sp_name]["models"][mkey] = {
                    "model_id": mkey,
                    "source_id": hf_id,
                    "status": "error",
                    "error": str(exc),
                    "license": spec["license"],
                    "is_streaming": False,
                }
            continue

        try:
            for sp_idx, (sp_name, items) in enumerate(splits.items()):
                if not items or sp_name not in split_reports:
                    continue
                wavs = [it["pcm"] for it in items]
                durs = [float(it["dur"]) for it in items]
                refs = anchor_cache[sp_name]["refs"]

                hyps, acc_dev = runner.transcribe_all(wavs, batch_size=8 if runner.has_cuda else 1)
                sc = score_text_predictions(refs, hyps, mode="asr")
                timing = runner.benchmark_cpu_1t(
                    wavs,
                    durs,
                    max_n=min(cpu_timing_n, 5) if spec.get("is_teacher_ceiling") else cpu_timing_n,
                    cap_s=cpu_timing_cap_s,
                )
                anc = anchor_cache[sp_name]
                pareto_eff = compute_pareto_efficiency(
                    shobdo_disk_mb=anc["disk_mb"],
                    shobdo_speed_metric=anc["cpu_1t_rtf"],
                    shobdo_err_pct=anc["cer_pct"],
                    baseline_disk_mb=runner.disk_mb,
                    baseline_speed_metric=timing["cpu_1t_rtf"],
                    baseline_err_pct=sc["cer_pct"],
                )
                paired = compute_paired_comparison(
                    anc["score"],
                    sc,
                    metrics=("cer", "wer"),
                    n_resamples=bootstrap_resamples,
                    seed=seed + sp_idx * 1009,
                )
                rec = {
                    "model_id": mkey,
                    "source_id": hf_id,
                    "status": "ok",
                    "n": len(items),
                    "cer_pct": sc["cer_pct"],
                    "wer_pct": sc["wer_pct"],
                    "exact_pct": sc["exact_pct"],
                    "cpu_1t_rtf": timing["cpu_1t_rtf"],
                    "cpu_1t_ms_per_utt": timing["cpu_1t_ms_per_utt"],
                    "cpu_1t_timing_n": timing["cpu_1t_timing_n"],
                    "streaming_chunk_ms": None,
                    "disk_mb": runner.disk_mb,
                    "peak_rss_mb": timing["peak_rss_mb"],
                    "param_millions": runner.param_millions,
                    "license": spec["license"],
                    "is_streaming": False,
                    "accuracy_device": acc_dev,
                    **pareto_eff,
                    "paired_vs_shobdo_beam8": paired,
                    "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], hyps[:3])],
                }
                split_reports[sp_name]["models"][mkey] = rec
                print(
                    f"[sota-bench][Task 1] {sp_name} {mkey}: CER={rec['cer_pct']}% WER={rec['wer_pct']}% "
                    f"1T_RTF={rec['cpu_1t_rtf']} disk={rec['disk_mb']}MB "
                    f"dominated_by_shobdo={rec['pareto_dominated_by_shobdo']}",
                    flush=True,
                )
        finally:
            runner.close()

    # 3. Compute exact 3D Pareto frontier per split (with & without Ear + KN3 LM)
    for sp_name, rep in split_reports.items():
        rep["pareto_frontier"] = compute_split_pareto_frontier(
            rep["models"], speed_key="cpu_1t_rtf", error_key="cer_pct"
        )
        kn3_r = rep.get("ear_kn3_lm")
        combined_models = (
            {**rep["models"], "shobdo_ear_v14_beam8_kn3_lm": kn3_r}
            if isinstance(kn3_r, Mapping) and kn3_r.get("status") in ("ok", "dry_run_synthetic")
            else rep["models"]
        )
        rep["pareto_frontier_with_kn3_lm"] = compute_split_pareto_frontier(
            combined_models, speed_key="cpu_1t_rtf", error_key="cer_pct"
        )

    task1_out = {
        "task_name": "asr_head_to_head_pareto",
        "anchor_model": "shobdo_ear_v14_beam8",
        "ear_kn3_lm": {
            "lm_artifact": kn3_path.name if kn3_path is not None else DEFAULT_EAR_KN3_LM_FILENAME,
            "loaded": bool(kn3_lm is not None),
            "lm_schema_version": kn3_schema_version if kn3_lm is not None else None,
            "lm_disk_mb": kn3_disk_mb if kn3_lm is not None else None,
            "lm_gzip_bytes": kn3_gzip_bytes if kn3_lm is not None else None,
            "lm_weight": float(ear_lm_weight),
            "word_bonus": float(ear_word_bonus),
            "char_backoff_weight": float(ear_char_backoff_weight),
            "skip_reason": kn3_skip_reason,
            "per_split": kn3_split_summary,
        },
        "splits": split_reports,
    }
    return task1_out, anchor_cache


# ---------------------------------------------------------------------------
# Task 2: Live Noise-Robustness SNR Sweep (SUBAK.KO test)
# ---------------------------------------------------------------------------


def run_task_2_snr_sweep(
    models_dir: Path,
    subak_items: Sequence[dict[str, Any]],
    *,
    n_snr: int = DEFAULT_N_SNR,
    noise_type: str = "pink",
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate Shobdo Ear v1.4 Beam-8 vs Whisper-Tiny & Whisper-Base across [clean, 20, 10, 5, 0] dB SNR."""
    import numpy as np
    from shobdo import EarONNX
    from shobdo_ear.frontend import ctc_prefix_beam_decode

    chosen = list(subak_items)[: max(1, int(n_snr))]
    if not chosen:
        return {
            "task_name": "noise_robustness_snr_sweep",
            "split": "subakko_bd_test",
            "n": 0,
            "noise_type": noise_type,
            "snr_levels": [str(x) if x == "clean" else int(x) for x in SNR_LEVELS],
            "achieved_mean_snr_db": {},
            "models": {},
        }
    refs = [it["ref"] for it in chosen]
    n = len(chosen)

    # Pre-build exact matched noisy audio sets once so EVERY model sees bit-identical inputs
    noisy_by_snr: dict[str, list[Any]] = {}
    achieved_snr_by_level: dict[str, float | None] = {}
    for lvl_idx, lvl in enumerate(SNR_LEVELS):
        lvl_key = "clean" if lvl == "clean" else f"{int(lvl)}db"
        wavs_lvl: list[Any] = []
        measured_snrs: list[float] = []
        for utt_idx, it in enumerate(chosen):
            clean = it["pcm"]
            if lvl == "clean":
                wavs_lvl.append(clean)
            else:
                noisy = add_noise_at_snr_db(
                    clean,
                    float(lvl),
                    seed=int(seed) + utt_idx * 31 + lvl_idx * 997,
                    noise_type=noise_type,
                )
                measured_snrs.append(measure_snr_db(clean, noisy))
                # Uniform peak normalization preserves exact SNR dB
                peak = float(np.abs(noisy).max()) if noisy.size else 0.0
                if peak > 0.99:
                    noisy = (0.99 * noisy / peak).astype(np.float32)
                wavs_lvl.append(noisy)
        noisy_by_snr[lvl_key] = wavs_lvl
        achieved_snr_by_level[lvl_key] = round(statistics.mean(measured_snrs), 3) if measured_snrs else None

    per_model_scores: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in SNR_MODELS}

    # 1. Shobdo Ear v1.4 Beam-8 on 1T CPU
    ear_path = models_dir / "shobdo-ear-fc22-int8.onnx"
    ear = EarONNX(ear_path, threads=1)
    blank_id = int(getattr(ear, "blank_id", 0))
    for lvl_key, wavs in noisy_by_snr.items():
        hyps = []
        for w in wavs:
            active_lp, _, _, _ = _stream_ear_log_probs_1t(ear, w)
            hyps.append(ctc_prefix_beam_decode(active_lp, ear.pieces, beam_size=8, blank_id=blank_id) if active_lp else "")
        per_model_scores["shobdo_ear_v14_beam8"][lvl_key] = score_text_predictions(refs, hyps, mode="asr")
    del ear
    gc.collect()

    # 2. Whisper-Tiny & Whisper-Base across all 5 SNR levels (load each model once)
    snr_hf_specs = {s["key"]: s for s in ASR_MODELS_CATALOG if s["key"] in ("whisper_tiny", "whisper_base")}
    for mkey in ("whisper_tiny", "whisper_base"):
        spec = snr_hf_specs[mkey]
        hf_id = str(spec["hf_id"])
        print(f"[sota-bench][Task 2] Running SNR sweep for {mkey} ({hf_id})...", flush=True)
        try:
            runner = _HFASRRunner(
                hf_id,
                force_bn_whisper=True,
                default_disk_mb=float(spec["default_disk_mb"]),
                default_param_m=float(spec["default_param_millions"]),
            )
            try:
                for lvl_key, wavs in noisy_by_snr.items():
                    hyps, _ = runner.transcribe_all(wavs, batch_size=8 if runner.has_cuda else 1)
                    per_model_scores[mkey][lvl_key] = score_text_predictions(refs, hyps, mode="asr")
            finally:
                runner.close()
        except Exception as exc:
            print(f"[sota-bench][Task 2] {mkey} failed: {exc}", flush=True)
            for lvl_key in noisy_by_snr:
                per_model_scores[mkey][lvl_key] = {"error": str(exc)}

    # Assemble clean degradation curves & paired statistical tests at every SNR level
    curves: dict[str, dict[str, Any]] = {}
    for mkey in SNR_MODELS:
        m_clean = per_model_scores[mkey].get("clean") or {}
        clean_cer = m_clean.get("cer_pct")
        clean_wer = m_clean.get("wer_pct")
        levels_out: dict[str, Any] = {}
        for lvl_idx, lvl in enumerate(SNR_LEVELS):
            lvl_key = "clean" if lvl == "clean" else f"{int(lvl)}db"
            sc = per_model_scores[mkey].get(lvl_key) or {}
            if "error" in sc:
                levels_out[lvl_key] = {"status": "error", "error": sc["error"]}
                continue
            shobdo_sc = per_model_scores["shobdo_ear_v14_beam8"][lvl_key]
            paired = (
                None
                if mkey == "shobdo_ear_v14_beam8"
                else compute_paired_comparison(
                    shobdo_sc,
                    sc,
                    metrics=("cer", "wer"),
                    n_resamples=bootstrap_resamples,
                    seed=seed + lvl_idx * 73,
                )
            )
            levels_out[lvl_key] = {
                "status": "ok",
                "snr_db": None if lvl == "clean" else int(lvl),
                "achieved_mean_snr_db": achieved_snr_by_level[lvl_key],
                "n": int(sc["n"]),
                "cer_pct": sc["cer_pct"],
                "wer_pct": sc["wer_pct"],
                "exact_pct": sc["exact_pct"],
                "cer_degradation_pp": round(sc["cer_pct"] - float(clean_cer), 2) if clean_cer is not None else 0.0,
                "wer_degradation_pp": round(sc["wer_pct"] - float(clean_wer), 2) if clean_wer is not None else 0.0,
                "paired_vs_shobdo_beam8": paired,
            }
        l0 = levels_out.get("0db") or {}
        curves[mkey] = {
            "levels": levels_out,
            "cer_degradation_clean_to_0db_pp": l0.get("cer_degradation_pp"),
            "wer_degradation_clean_to_0db_pp": l0.get("wer_degradation_pp"),
        }

    return {
        "task_name": "noise_robustness_snr_sweep",
        "split": "subakko_bd_test",
        "n": n,
        "noise_type": noise_type,
        "snr_levels": [str(x) if x == "clean" else int(x) for x in SNR_LEVELS],
        "achieved_mean_snr_db": achieved_snr_by_level,
        "models": curves,
    }


# ---------------------------------------------------------------------------
# Task 3: Live OCR Head-to-Head Pareto
# ---------------------------------------------------------------------------


def _load_ocr_splits(work_dir: Path, n_per_split: int, seed: int) -> dict[str, list[tuple[Any, str]]]:
    """Load identical held-out printed_multifont, wild_camera_printed, and bn_htrd_handwritten OCR line splits."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from PIL import Image
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.autoresearch_read_v2 import _extract_aligned_page_lines
    from scripts.autoresearch_read_v21 import build_wild_camera_printed_split
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
    from shobdo_read.vocab import normalize_ocr_nfc

    splits: dict[str, list[tuple[Any, str]]] = {k: [] for k in OCR_SPLITS}

    # 1. printed_multifont (HarfBuzz/RAQM + SIL OFL Bengali fonts on held-out test sentences)
    print(f"[sota-bench][OCR] Rendering printed_multifont & wild_camera_printed (N={n_per_split})...", flush=True)
    try:
        assert_raqm_available()
        fonts = fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")
        if fonts:
            tlit_dir = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "tlit")))
            vash_dir = Path(
                snapshot_download(
                    "zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vash")
                )
            )
            te_texts: list[str] = []
            with (tlit_dir / "BanglaTLiT_test.csv").open(encoding="utf-8", errors="replace") as fh:
                for row in csv.DictReader(fh):
                    t = normalize_ocr_nfc(row.get("text_bengali", ""))
                    if 6 <= len(t) <= 68:
                        te_texts.append(t)
            for line in (vash_dir / "test.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                t = normalize_ocr_nfc(json.loads(line).get("standard_bangla", ""))
                if 6 <= len(t) <= 68:
                    te_texts.append(t)
            te_texts = list(dict.fromkeys(te_texts))
            start_off = 400 if len(te_texts) >= 400 + n_per_split else 0
            eval_rng = random.Random(int(seed))
            for i in range(min(n_per_split, max(0, len(te_texts) - start_off))):
                im, lbl = render_bangla_line_pil(
                    te_texts[start_off + i],
                    fonts[i % len(fonts)],
                    eval_rng,
                    target_h=48,
                    max_w=480,
                    augment=True,
                )
                splits["printed_multifont"].append((im, lbl))
            # 2. wild_camera_printed derived deterministically from printed_multifont
            splits["wild_camera_printed"] = build_wild_camera_printed_split(
                splits["printed_multifont"], n=n_per_split, seed=int(seed) + 17
            )
    except Exception as exc:
        print(f"[sota-bench][OCR] Printed/wild rendering warning: {exc}", flush=True)

    # 3. bn_htrd_handwritten (exact-valley-filtered Reza2kn/bangla-ocr-double-benchmark test split)
    print(f"[sota-bench][OCR] Loading exact-valley bn_htrd_handwritten test (N={n_per_split})...", flush=True)
    try:
        api = HfApi()
        repo_files = sorted(
            f for f in api.list_repo_files("Reza2kn/bangla-ocr-double-benchmark", repo_type="dataset")
            if f.startswith("data/") and "bn_htrd-" in f and f.endswith(".parquet")
        )
        seen_txt: set[str] = set()
        pages_scanned = 0
        for rel in repo_files[:24]:
            if len(splits["bn_htrd_handwritten"]) >= n_per_split:
                break
            lp = Path(
                hf_hub_download(
                    "Reza2kn/bangla-ocr-double-benchmark",
                    rel,
                    repo_type="dataset",
                    local_dir=str(work_dir / "hf_double_ocr"),
                )
            )
            tbl = pq.read_table(lp, columns=["image", "label", "source_id", "transform"])
            for img_c, lbl, sid, tf_raw in zip(
                tbl.column("image").to_pylist(),
                tbl.column("label").to_pylist(),
                tbl.column("source_id").to_pylist(),
                tbl.column("transform").to_pylist(),
            ):
                if len(splits["bn_htrd_handwritten"]) >= n_per_split:
                    break
                pages_scanned += 1
                raw_b = img_c.get("bytes") if isinstance(img_c, dict) else (img_c if isinstance(img_c, (bytes, bytearray)) else None)
                if not raw_b:
                    continue
                im = Image.open(io.BytesIO(raw_b)).convert("RGB")
                if im.width < 32 or im.height < 24:
                    continue
                sid_str = str(sid or f"htrd_{pages_scanned}")
                b_hash = int(hashlib.sha256(str(sid or str(lbl or "")[:32]).encode("utf-8")).hexdigest()[:8], 16) % 100
                if b_hash >= 15:
                    continue
                pairs, info = _extract_aligned_page_lines(im, str(lbl or ""), tf_raw, sid_str)
                if not info.get("kept") or not pairs:
                    continue
                for line_im, line_txt in pairs:
                    if len(splits["bn_htrd_handwritten"]) >= n_per_split:
                        break
                    if line_txt not in seen_txt:
                        seen_txt.add(line_txt)
                        splits["bn_htrd_handwritten"].append((line_im, line_txt))
            del tbl
            pa.default_memory_pool().release_unused()
            gc.collect()
    except Exception as exc:
        print(f"[sota-bench][OCR] BN-HTRd loading warning: {exc}", flush=True)

    print(
        "[sota-bench][OCR] Loaded splits: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()),
        flush=True,
    )
    return splits


def _find_tesseract_ben_disk_mb(fallback_mb: float = 14.9) -> float:
    candidates = [
        Path("/usr/share/tesseract-ocr/5/tessdata/ben.traineddata"),
        Path("/usr/share/tesseract-ocr/4.00/tessdata/ben.traineddata"),
        Path("/usr/share/tessdata/ben.traineddata"),
        Path("/usr/local/share/tessdata/ben.traineddata"),
    ]
    for p in candidates:
        if p.is_file():
            return round(p.stat().st_size / 1e6, 2)
    return round(float(fallback_mb), 2)


def _measure_easyocr_disk_mb(fallback_mb: float = 105.0) -> float:
    model_dir = Path.home() / ".EasyOCR" / "model"
    if model_dir.is_dir():
        total = sum(p.stat().st_size for p in model_dir.glob("*.pth") if p.is_file())
        if total > 0:
            return round(total / 1e6, 2)
    return round(float(fallback_mb), 2)


def run_task_3_ocr_pareto(
    models_dir: Path,
    work_dir: Path,
    *,
    n_ocr: int = DEFAULT_N_OCR,
    cpu_timing_n: int = DEFAULT_CPU_TIMING_N,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run Task 3 OCR head-to-head: live shipped Shobdo Read INT8 vs Tesseract 5 ben vs EasyOCR bn."""
    import numpy as np
    from scripts.autoresearch_read_v21 import ensure_tesseract_ben
    from shobdo import ReadONNX
    from shobdo_read.vocab import ctc_decode_with_conf, normalize_ocr_nfc

    splits = _load_ocr_splits(work_dir, n_per_split=n_ocr, seed=seed)
    read_meta = load_shipped_read_meta(models_dir)
    read_rev = str(read_meta["revision"])

    det_p = models_dir / str(read_meta["det_file"])
    rec_p = models_dir / str(read_meta["rec_file"])
    if not rec_p.is_file():
        raise FileNotFoundError(f"Missing Shobdo Read recognizer ONNX: {rec_p}")
    read_disk_mb = (
        round((det_p.stat().st_size + rec_p.stat().st_size) / 1e6, 2)
        if det_p.is_file()
        else measure_local_onnx_mb(rec_p, float(read_meta["disk_mb"]))
    )

    # 1. Live shipped Shobdo Read INT8 (revision from shobdo-read-meta.json) on strict 1T CPU
    print(f"[sota-bench][Task 3] Evaluating Shobdo Read {read_rev} INT8 ({read_disk_mb} MB) on 1T CPU...", flush=True)
    read_eng = ReadONNX(models_dir, threads=1)
    max_w = int(read_meta.get("max_w") or 512)
    # Measure 512x512 detector 1T CPU latency for honest 10-line page latency
    det_in = np.zeros((1, 3, 512, 512), dtype=np.float32)
    read_eng.det.run(None, {"image": det_in})
    det_lats = []
    for _ in range(3):
        t0 = time.perf_counter()
        read_eng.det.run(None, {"image": det_in})
        det_lats.append((time.perf_counter() - t0) * 1000.0)
    det_512_ms = round(statistics.mean(det_lats), 2)
    read_rss_mb = get_current_rss_mb()

    split_reports: dict[str, dict[str, Any]] = {}
    anchor_cache: dict[str, dict[str, Any]] = {}

    for sp_name, items in splits.items():
        if not items:
            continue
        refs = [normalize_ocr_nfc(t) for _, t in items]
        hyps: list[str] = []
        wall_ms_tot = 0.0
        for img, _ in items:
            im = img.convert("RGB")
            w = max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1))))))
            w = ((w + 3) // 4) * 4
            arr = (np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5
            x = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)
            t0 = time.perf_counter()
            lp = read_eng.rec.run(None, {"line_img": x})[0][0]
            wall_ms_tot += (time.perf_counter() - t0) * 1000.0
            ids = lp.argmax(axis=-1).tolist()
            probs = np.exp(lp.max(axis=-1)).tolist()
            hyp, _ = ctc_decode_with_conf(list(zip(ids, probs)))
            hyps.append(hyp)
            read_rss_mb = max(read_rss_mb, get_current_rss_mb())

        n = len(items)
        ms_per_line = round(wall_ms_tot / max(n, 1), 2)
        page_10_ms = round(det_512_ms + 10.0 * ms_per_line, 2)
        sc = score_text_predictions(refs, hyps, mode="ocr")

        shobdo_rec = {
            "model_id": "shobdo_read_v21_int8",
            "model_revision": read_rev,
            "experiment_id": read_meta.get("experiment_id"),
            "preset": read_meta.get("preset"),
            "display_name": read_meta["display_label"],
            "source_id": f"{read_meta['det_file']} + {read_meta['rec_file']}",
            "det_file": read_meta["det_file"],
            "rec_file": read_meta["rec_file"],
            "status": "ok",
            "n": n,
            "cer_pct": sc["cer_pct"],
            "wer_pct": sc["wer_pct"],
            "exact_pct": sc["exact_pct"],
            "cpu_1t_ms_per_line": ms_per_line,
            "det_512_ms": det_512_ms,
            "page_10lines_ms": page_10_ms,
            "cpu_1t_timing_n": n,
            "disk_mb": read_disk_mb,
            "peak_rss_mb": round(read_rss_mb, 2),
            "param_millions": float(read_meta["param_millions"]),
            "license": "Apache-2.0",
            **compute_pareto_efficiency(
                shobdo_disk_mb=read_disk_mb,
                shobdo_speed_metric=ms_per_line,
                shobdo_err_pct=sc["cer_pct"],
                baseline_disk_mb=read_disk_mb,
                baseline_speed_metric=ms_per_line,
                baseline_err_pct=sc["cer_pct"],
                is_anchor=True,
            ),
            "paired_vs_shobdo_read": None,
            "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], hyps[:3])],
        }
        anchor_cache[sp_name] = {
            "score": sc,
            "refs": refs,
            "disk_mb": read_disk_mb,
            "cpu_1t_ms_per_line": ms_per_line,
            "cer_pct": sc["cer_pct"],
        }
        split_reports[sp_name] = {
            "n": n,
            "anchor_model": "shobdo_read_v21_int8",
            "read_revision": read_rev,
            "models": {"shobdo_read_v21_int8": shobdo_rec},
        }
        print(
            f"[sota-bench][Task 3] {sp_name} Shobdo Read {read_rev}: CER={sc['cer_pct']}% WER={sc['wer_pct']}% "
            f"ms/line={ms_per_line} page10={page_10_ms}ms",
            flush=True,
        )

    del read_eng
    gc.collect()

    # 2. Tesseract 5 ben (--psm 7, OMP_THREAD_LIMIT=1)
    tess_ok = ensure_tesseract_ben()
    tess_disk_mb = _find_tesseract_ben_disk_mb()
    if tess_ok:
        print(f"[sota-bench][Task 3] Evaluating Tesseract 5 ben ({tess_disk_mb} MB traineddata, OMP_THREAD_LIMIT=1)...", flush=True)
        tess_env = dict(os.environ)
        tess_env["OMP_THREAD_LIMIT"] = "1"
        tmp_png = work_dir / "_sota_tess_line.png"
        for sp_idx, (sp_name, items) in enumerate(splits.items()):
            if not items or sp_name not in split_reports:
                continue
            refs = anchor_cache[sp_name]["refs"]
            hyps = []
            wall_ms_tot = 0.0
            rss_peak = get_current_rss_mb()
            for img, _ in items:
                img.convert("RGB").save(tmp_png)
                t0 = time.perf_counter()
                res = subprocess.run(
                    ["tesseract", str(tmp_png), "stdout", "-l", "ben", "--psm", "7"],
                    capture_output=True,
                    text=True,
                    env=tess_env,
                    check=False,
                )
                wall_ms_tot += (time.perf_counter() - t0) * 1000.0
                hyps.append(normalize_ocr_nfc(res.stdout.strip().replace("\n", " ")))
            tmp_png.unlink(missing_ok=True)
            n = len(items)
            ms_per_line = round(wall_ms_tot / max(n, 1), 2)
            page_10_ms = round(10.0 * ms_per_line, 2)
            sc = score_text_predictions(refs, hyps, mode="ocr")
            anc = anchor_cache[sp_name]
            split_reports[sp_name]["models"]["tesseract_5_ben"] = {
                "model_id": "tesseract_5_ben",
                "status": "ok",
                "n": n,
                "cer_pct": sc["cer_pct"],
                "wer_pct": sc["wer_pct"],
                "exact_pct": sc["exact_pct"],
                "cpu_1t_ms_per_line": ms_per_line,
                "page_10lines_ms": page_10_ms,
                "cpu_1t_timing_n": n,
                "disk_mb": tess_disk_mb,
                "peak_rss_mb": round(rss_peak, 2),
                "param_millions": None,
                "license": "Apache-2.0",
                **compute_pareto_efficiency(
                    shobdo_disk_mb=anc["disk_mb"],
                    shobdo_speed_metric=anc["cpu_1t_ms_per_line"],
                    shobdo_err_pct=anc["cer_pct"],
                    baseline_disk_mb=tess_disk_mb,
                    baseline_speed_metric=ms_per_line,
                    baseline_err_pct=sc["cer_pct"],
                ),
                "paired_vs_shobdo_read": compute_paired_comparison(
                    anc["score"],
                    sc,
                    metrics=("cer", "wer"),
                    n_resamples=bootstrap_resamples,
                    seed=seed + 300 + sp_idx * 41,
                ),
                "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], hyps[:3])],
            }
            print(
                f"[sota-bench][Task 3] {sp_name} Tesseract 5 ben: CER={sc['cer_pct']}% WER={sc['wer_pct']}% ms/line={ms_per_line}",
                flush=True,
            )
    else:
        for sp_name in split_reports:
            split_reports[sp_name]["models"]["tesseract_5_ben"] = {
                "model_id": "tesseract_5_ben",
                "status": "skipped",
                "skip_reason": "tesseract-ocr / tesseract-ocr-ben unavailable in runtime environment",
                "license": "Apache-2.0",
            }

    # 3. EasyOCR bn (auto-install gracefully if missing; skip cleanly if unavailable)
    easyocr_mod = None
    easyocr_skip_reason: str | None = None
    try:
        import easyocr as _easyocr  # type: ignore

        easyocr_mod = _easyocr
    except ImportError:
        try:
            print("[sota-bench][Task 3] Installing easyocr...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "easyocr"])
            import easyocr as _easyocr  # type: ignore

            easyocr_mod = _easyocr
        except Exception as exc:
            easyocr_skip_reason = f"easyocr install/import unavailable: {exc}"

    if easyocr_mod is not None:
        try:
            import torch

            use_gpu = bool(torch.cuda.is_available())
            reader_acc = easyocr_mod.Reader(["bn"], gpu=use_gpu, verbose=False)
            reader_cpu = reader_acc if not use_gpu else easyocr_mod.Reader(["bn"], gpu=False, verbose=False)
            easy_disk_mb = _measure_easyocr_disk_mb()
            easy_params_m = None
            try:
                p_tot = 0
                for attr in ("detector", "recognizer"):
                    sub = getattr(reader_cpu, attr, None)
                    if sub is not None and hasattr(sub, "parameters"):
                        p_tot += sum(int(p.numel()) for p in sub.parameters())
                if p_tot > 0:
                    easy_params_m = round(p_tot / 1e6, 2)
            except Exception:
                easy_params_m = 25.0
            easy_rss_mb = get_current_rss_mb()

            for sp_idx, (sp_name, items) in enumerate(splits.items()):
                if not items or sp_name not in split_reports:
                    continue
                refs = anchor_cache[sp_name]["refs"]
                hyps = []
                for img, _ in items:
                    arr = np.asarray(img.convert("RGB"))
                    try:
                        out_txt = reader_acc.recognize(arr, detail=0)
                    except Exception:
                        out_txt = reader_acc.readtext(arr, detail=0)
                    hyps.append(normalize_ocr_nfc(" ".join(str(x) for x in (out_txt or []))))

                # 1-thread CPU timing on matched lines
                prev_t = torch.get_num_threads()
                t_n = min(len(items), max(1, int(cpu_timing_n)))
                wall_ms_tot = 0.0
                try:
                    torch.set_num_threads(1)
                    # Warmup
                    w_arr = np.asarray(items[0][0].convert("RGB"))
                    try:
                        reader_cpu.recognize(w_arr, detail=0)
                    except Exception:
                        reader_cpu.readtext(w_arr, detail=0)
                    for img, _ in items[:t_n]:
                        arr = np.asarray(img.convert("RGB"))
                        t0 = time.perf_counter()
                        try:
                            reader_cpu.recognize(arr, detail=0)
                        except Exception:
                            reader_cpu.readtext(arr, detail=0)
                        wall_ms_tot += (time.perf_counter() - t0) * 1000.0
                        easy_rss_mb = max(easy_rss_mb, get_current_rss_mb())
                finally:
                    torch.set_num_threads(prev_t)

                ms_per_line = round(wall_ms_tot / max(t_n, 1), 2)
                page_10_ms = round(10.0 * ms_per_line, 2)
                sc = score_text_predictions(refs, hyps, mode="ocr")
                anc = anchor_cache[sp_name]
                split_reports[sp_name]["models"]["easyocr_bn"] = {
                    "model_id": "easyocr_bn",
                    "status": "ok",
                    "n": len(items),
                    "cer_pct": sc["cer_pct"],
                    "wer_pct": sc["wer_pct"],
                    "exact_pct": sc["exact_pct"],
                    "cpu_1t_ms_per_line": ms_per_line,
                    "page_10lines_ms": page_10_ms,
                    "cpu_1t_timing_n": t_n,
                    "disk_mb": easy_disk_mb,
                    "peak_rss_mb": round(easy_rss_mb, 2),
                    "param_millions": easy_params_m,
                    "license": "Apache-2.0",
                    **compute_pareto_efficiency(
                        shobdo_disk_mb=anc["disk_mb"],
                        shobdo_speed_metric=anc["cpu_1t_ms_per_line"],
                        shobdo_err_pct=anc["cer_pct"],
                        baseline_disk_mb=easy_disk_mb,
                        baseline_speed_metric=ms_per_line,
                        baseline_err_pct=sc["cer_pct"],
                    ),
                    "paired_vs_shobdo_read": compute_paired_comparison(
                        anc["score"],
                        sc,
                        metrics=("cer", "wer"),
                        n_resamples=bootstrap_resamples,
                        seed=seed + 500 + sp_idx * 43,
                    ),
                    "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], hyps[:3])],
                }
                print(
                    f"[sota-bench][Task 3] {sp_name} EasyOCR bn: CER={sc['cer_pct']}% WER={sc['wer_pct']}% ms/line={ms_per_line}",
                    flush=True,
                )
            del reader_acc
            if use_gpu:
                del reader_cpu
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            easyocr_skip_reason = f"easyocr runtime initialization failed: {exc}"

    if easyocr_skip_reason is not None:
        for sp_name in split_reports:
            if "easyocr_bn" not in split_reports[sp_name]["models"]:
                split_reports[sp_name]["models"]["easyocr_bn"] = {
                    "model_id": "easyocr_bn",
                    "status": "skipped",
                    "skip_reason": easyocr_skip_reason,
                    "license": "Apache-2.0",
                }

    for sp_name, rep in split_reports.items():
        rep["pareto_frontier"] = compute_split_pareto_frontier(
            rep["models"], speed_key="cpu_1t_ms_per_line", error_key="cer_pct"
        )

    return {
        "task_name": "ocr_head_to_head_pareto",
        "anchor_model": "shobdo_read_v21_int8",
        "read_revision": read_rev,
        "read_experiment_id": read_meta.get("experiment_id"),
        "read_preset": read_meta.get("preset"),
        "read_meta_path": read_meta.get("meta_path"),
        "splits": split_reports,
    }


# ---------------------------------------------------------------------------
# Task 4: Live TTS Head-to-Head Pareto (IndicTTS + SUBAK.KO, BanglaASR Judge)
# ---------------------------------------------------------------------------


def _load_tts_test_sentences(work_dir: Path, n_tts: int) -> list[dict[str, str]]:
    """Collect N matched held-out Bengali test sentences balanced across IndicTTS (bn-IN) & SUBAK.KO (bn-BD)."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.text import normalize_bangla

    per_voice = max(1, int(n_tts) // 4)
    extra = max(0, int(n_tts) - per_voice * 4)
    targets = {
        "in_female": per_voice + (1 if extra > 0 else 0),
        "in_male": per_voice + (1 if extra > 1 else 0),
        "bd_female": per_voice + (1 if extra > 2 else 0),
        "bd_male": per_voice,
    }
    by_voice: dict[str, list[dict[str, str]]] = {v: [] for v in targets}
    seen_texts: set[str] = set()
    api = HfApi()

    # 1. SPRINGLab/IndicTTS_Bengali held-out test split
    ind_files = sorted(
        f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset")
        if f.endswith(".parquet")
    )
    for rel in ind_files:
        if len(by_voice["in_female"]) >= targets["in_female"] and len(by_voice["in_male"]) >= targets["in_male"]:
            break
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(work_dir / "hf_ind")))
        sc_names = pq.read_schema(lp).names
        keep_cols = [c for c in sc_names if c in ("utterance_id", "filename", "id", "text", "sentence", "transcription")]
        if not keep_cols:
            continue
        tbl = pq.read_table(lp, columns=keep_cols)
        for row in tbl.to_pylist():
            if len(by_voice["in_female"]) >= targets["in_female"] and len(by_voice["in_male"]) >= targets["in_male"]:
                break
            ident = str(row.get("utterance_id") or row.get("filename") or row.get("id") or "").strip()
            text = normalize_bn_nfc(str(row.get("text") or row.get("sentence") or row.get("transcription") or ""))
            if not text or len(text) < 8 or len(text) > 150 or text in seen_texts:
                continue
            spk = "in_female" if "female" in ident.lower() else "in_male"
            if len(by_voice[spk]) >= targets[spk]:
                continue
            norm = normalize_bangla(text)
            if split_of(norm, 40, 40) != "test":
                continue
            try:
                ph = phonemize(norm, rules="v2", schema=2, normalize=True)
            except ValueError:
                continue
            if ph.unknown or len(ph) < 6 or len(ph) > 400:
                continue
            seen_texts.add(text)
            by_voice[spk].append({"voice": spk, "locale": "bn-IN", "origin": "IndicTTS_Bengali", "text": text})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    # 2. SUST-CSE-Speech/SUBAK.KO held-out test split (exclude YT rows)
    sub_files = sorted(
        f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset")
        if f.startswith("data/") and "/test-" in f and f.endswith(".parquet")
    )
    bd_toggle = 0
    for rel in sub_files[:2]:
        if len(by_voice["bd_female"]) >= targets["bd_female"] and len(by_voice["bd_male"]) >= targets["bd_male"]:
            break
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(work_dir / "hf_subak")))
        sc = pq.read_schema(lp)
        tcol = next((c for c in ("transcription", "sentence", "text") if c in sc.names), None)
        keep_cols = [c for c in (tcol, "file_path") if c and c in sc.names]
        if not tcol:
            continue
        tbl = pq.read_table(lp, columns=keep_cols)
        for idx, row in enumerate(tbl.to_pylist()):
            if len(by_voice["bd_female"]) >= targets["bd_female"] and len(by_voice["bd_male"]) >= targets["bd_male"]:
                break
            if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}):
                continue
            text = normalize_bn_nfc(str(row.get(tcol) or ""))
            if not text or len(text) < 8 or len(text) > 150 or text in seen_texts:
                continue
            norm = normalize_bangla(text)
            try:
                ph = phonemize(norm, rules="v2", schema=2, normalize=True)
            except ValueError:
                continue
            if ph.unknown or len(ph) < 6 or len(ph) > 400:
                continue
            spk = "bd_female" if (bd_toggle % 2 == 0) else "bd_male"
            if len(by_voice[spk]) >= targets[spk]:
                spk = "bd_male" if spk == "bd_female" else "bd_female"
            if len(by_voice[spk]) >= targets[spk]:
                continue
            bd_toggle += 1
            seen_texts.add(text)
            by_voice[spk].append({"voice": spk, "locale": "bn-BD", "origin": "SUBAK.KO", "text": text})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    rows = [r for sp in ("in_female", "in_male", "bd_female", "bd_male") for r in by_voice[sp]]
    print(f"[sota-bench][TTS] Loaded {len(rows)} matched Bengali test sentences.", flush=True)
    return rows


def _resample_to_16k_norm(wav: Any, sr: int):
    import numpy as np
    from scipy.signal import resample_poly

    arr = np.asarray(wav, dtype=np.float64).reshape(-1)
    if int(sr) != 16000 and arr.size > 0:
        g = math.gcd(int(sr), 16000)
        arr = resample_poly(arr, 16000 // g, int(sr) // g)
    peak = float(np.abs(arr).max()) if arr.size else 0.0
    if peak > 1e-4:
        arr = 0.95 * arr / peak
    return arr.astype(np.float32)


def run_task_4_tts_pareto(
    models_dir: Path,
    work_dir: Path,
    *,
    n_tts: int = DEFAULT_N_TTS,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run Task 4 TTS head-to-head: Voice v2 Pro & Lite INT8 vs facebook/mms-tts-ben via BanglaASR."""
    import numpy as np
    import torch
    from shobdo import VoiceONNX

    rows = _load_tts_test_sentences(work_dir, n_tts=n_tts)
    if not rows:
        return {
            "task_name": "tts_head_to_head_pareto",
            "evaluator_asr": "bangla-speech-processing/BanglaASR",
            "anchor_model": "shobdo_voice_v2_pro_int8",
            "n": 0,
            "datasets": ["SPRINGLab/IndicTTS_Bengali", "SUST-CSE-Speech/SUBAK.KO"],
            "models": {},
            "pareto_frontier": {"point_count": 0, "frontier_ids": [], "dominated_ids": [], "hypervolume_normalized": 0.0},
        }
    refs = [r["text"] for r in rows]
    n = len(rows)

    synth_16k: dict[str, list[Any]] = {}
    meta_by_model: dict[str, dict[str, Any]] = {}

    # 1. Shobdo Voice v2.0 Pro & Lite Safe-INT8 ONNX on 1-thread CPU
    for spec in TTS_MODELS_CATALOG:
        onnx_name = spec.get("onnx_file")
        if not onnx_name:
            continue
        mkey = str(spec["key"])
        vp = models_dir / str(onnx_name)
        if not vp.is_file():
            meta_by_model[mkey] = {"model_id": mkey, "status": "skipped", "skip_reason": f"Missing {vp}", "license": spec["license"]}
            continue
        disk_mb = measure_local_onnx_mb(vp, float(spec["default_disk_mb"]))
        eng = VoiceONNX(vp, threads=1)
        rss_mb = get_current_rss_mb()
        wavs_16k: list[Any] = []
        wall_s = 0.0
        audio_s = 0.0
        for r in rows:
            t0 = time.perf_counter()
            pcm, sr = eng.speak(r["text"], voice=r["voice"], speed=1.0, normalize=True)
            wall_s += time.perf_counter() - t0
            arr = np.asarray(pcm, dtype=np.float32)
            audio_s += len(arr) / float(sr)
            wavs_16k.append(_resample_to_16k_norm(arr, int(sr)))
            rss_mb = max(rss_mb, get_current_rss_mb())
        synth_16k[mkey] = wavs_16k
        rtf = round(wall_s / max(audio_s, 1e-6), 4)
        meta_by_model[mkey] = {
            "model_id": mkey,
            "source_id": str(onnx_name),
            "status": "ok",
            "n": n,
            "cpu_1t_rtf": rtf,
            "cpu_1t_speed_x_rt": round(audio_s / max(wall_s, 1e-6), 2),
            "cpu_1t_ms_per_utt": round((wall_s * 1000.0) / max(n, 1), 2),
            "sample_rate_hz": int(spec["sample_rate_hz"]),
            "disk_mb": disk_mb,
            "peak_rss_mb": round(rss_mb, 2),
            "param_millions": float(spec["default_param_millions"]),
            "license": spec["license"],
        }
        print(
            f"[sota-bench][Task 4] Synthesized {n} clips with {mkey} ({disk_mb} MB): 1T_RTF={rtf} ({meta_by_model[mkey]['cpu_1t_speed_x_rt']}x RT)",
            flush=True,
        )
        del eng
        gc.collect()

    # 2. facebook/mms-tts-ben (VITS, eval_only) on strict 1-thread CPU
    mms_spec = next(s for s in TTS_MODELS_CATALOG if s["key"] == "mms_tts_ben")
    mms_id = str(mms_spec["hf_id"])
    print(f"[sota-bench][Task 4] Synthesizing {n} clips with {mms_id} (1T CPU)...", flush=True)
    prev_threads = torch.get_num_threads()
    try:
        from transformers import AutoTokenizer, VitsModel

        torch.set_num_threads(1)
        tok = AutoTokenizer.from_pretrained(mms_id)
        mms_model = VitsModel.from_pretrained(mms_id).to("cpu").eval()
        mms_sr = int(getattr(mms_model.config, "sampling_rate", 16000))
        mms_disk_mb = measure_hf_cache_disk_mb(mms_id, float(mms_spec["default_disk_mb"]))
        mms_params_m = measure_torch_param_millions(mms_model, float(mms_spec["default_param_millions"]))
        rss_mb = get_current_rss_mb()

        # Warmup on first sentence
        w_inp = tok(rows[0]["text"], return_tensors="pt")
        if w_inp["input_ids"].numel() > 0:
            with torch.inference_mode():
                _ = mms_model(**w_inp).waveform

        wavs_16k = []
        wall_s = 0.0
        audio_s = 0.0
        for r_idx, r in enumerate(rows):
            txt = r["text"]
            inp = tok(txt, return_tensors="pt")
            if inp["input_ids"].numel() == 0:
                inp = tok("বাংলা", return_tensors="pt")
            torch.manual_seed(int(seed) + r_idx)
            t0 = time.perf_counter()
            with torch.inference_mode():
                wave = mms_model(**inp).waveform[0].cpu().numpy().astype(np.float32)
            wall_s += time.perf_counter() - t0
            audio_s += len(wave) / float(mms_sr)
            wavs_16k.append(_resample_to_16k_norm(wave, mms_sr))
            rss_mb = max(rss_mb, get_current_rss_mb())

        synth_16k["mms_tts_ben"] = wavs_16k
        rtf = round(wall_s / max(audio_s, 1e-6), 4)
        meta_by_model["mms_tts_ben"] = {
            "model_id": "mms_tts_ben",
            "source_id": mms_id,
            "status": "ok",
            "n": n,
            "cpu_1t_rtf": rtf,
            "cpu_1t_speed_x_rt": round(audio_s / max(wall_s, 1e-6), 2),
            "cpu_1t_ms_per_utt": round((wall_s * 1000.0) / max(n, 1), 2),
            "sample_rate_hz": mms_sr,
            "disk_mb": mms_disk_mb,
            "peak_rss_mb": round(rss_mb, 2),
            "param_millions": mms_params_m,
            "license": mms_spec["license"],
            "eval_only": True,
        }
        print(
            f"[sota-bench][Task 4] Synthesized {n} clips with mms_tts_ben ({mms_disk_mb} MB): 1T_RTF={rtf} ({meta_by_model['mms_tts_ben']['cpu_1t_speed_x_rt']}x RT)",
            flush=True,
        )
        del mms_model, tok
        gc.collect()
    except Exception as exc:
        print(f"[sota-bench][Task 4] mms_tts_ben failed: {exc}", flush=True)
        meta_by_model["mms_tts_ben"] = {
            "model_id": "mms_tts_ben",
            "source_id": mms_id,
            "status": "error",
            "error": str(exc),
            "license": mms_spec["license"],
            "eval_only": True,
        }
    finally:
        torch.set_num_threads(prev_threads)

    # 3. Evaluate ALL synthesized TTS audio through the exact same independent BanglaASR evaluator
    print("[sota-bench][Task 4] Scoring all TTS systems via independent bangla-speech-processing/BanglaASR...", flush=True)
    judge = _HFASRRunner(
        "bangla-speech-processing/BanglaASR",
        force_bn_whisper=False,
        default_disk_mb=967.0,
        default_param_m=241.7,
    )
    scores_by_model: dict[str, dict[str, Any]] = {}
    hyps_by_model: dict[str, list[str]] = {}
    try:
        for mkey, wavs in synth_16k.items():
            hyps, _ = judge.transcribe_all(wavs, batch_size=8 if judge.has_cuda else 1)
            hyps_by_model[mkey] = hyps
            scores_by_model[mkey] = score_text_predictions(refs, hyps, mode="tts", compute_per=True)
    finally:
        judge.close()

    # 4. Assemble Pareto comparison & paired bootstrap 95% CIs vs Shobdo Voice v2 Pro anchor
    anchor_key = "shobdo_voice_v2_pro_int8"
    anchor_meta = meta_by_model.get(anchor_key) or {}
    anchor_sc = scores_by_model.get(anchor_key) or {}

    models_out: dict[str, Any] = {}
    for idx, spec in enumerate(TTS_MODELS_CATALOG):
        mkey = str(spec["key"])
        m_meta = dict(meta_by_model.get(mkey) or {"model_id": mkey, "status": "skipped"})
        if m_meta.get("status") != "ok" or mkey not in scores_by_model:
            models_out[mkey] = m_meta
            continue
        sc = scores_by_model[mkey]
        hyps = hyps_by_model[mkey]
        is_anc = (mkey == anchor_key)
        pareto_eff = (
            compute_pareto_efficiency(
                shobdo_disk_mb=float(anchor_meta["disk_mb"]),
                shobdo_speed_metric=float(anchor_meta["cpu_1t_rtf"]),
                shobdo_err_pct=float(anchor_sc["per_pct"]),
                baseline_disk_mb=float(m_meta["disk_mb"]),
                baseline_speed_metric=float(m_meta["cpu_1t_rtf"]),
                baseline_err_pct=float(sc["per_pct"]),
                is_anchor=is_anc,
            )
            if anchor_meta.get("status") == "ok" and anchor_sc
            else {"size_ratio_vs_shobdo": None, "cpu_speedup_vs_shobdo": None, "pareto_dominated_by_shobdo": False}
        )
        paired = (
            None
            if (is_anc or not anchor_sc)
            else compute_paired_comparison(
                anchor_sc,
                sc,
                metrics=("per", "cer", "wer"),
                n_resamples=bootstrap_resamples,
                seed=seed + 700 + idx * 53,
            )
        )
        models_out[mkey] = {
            **m_meta,
            "per_pct": sc["per_pct"],
            "cer_pct": sc["cer_pct"],
            "wer_pct": sc["wer_pct"],
            "exact_pct": sc["exact_pct"],
            **pareto_eff,
            "paired_vs_shobdo_pro": paired,
            "examples": [{"ref": r, "asr_hyp": h} for r, h in zip(refs[:3], hyps[:3])],
        }
        print(
            f"[sota-bench][Task 4] {mkey}: PER={sc['per_pct']}% CER={sc['cer_pct']}% "
            f"1T_RTF={m_meta['cpu_1t_rtf']} disk={m_meta['disk_mb']}MB "
            f"dominated_by_shobdo={pareto_eff['pareto_dominated_by_shobdo']}",
            flush=True,
        )

    return {
        "task_name": "tts_head_to_head_pareto",
        "evaluator_asr": "bangla-speech-processing/BanglaASR",
        "anchor_model": anchor_key,
        "n": n,
        "datasets": ["SPRINGLab/IndicTTS_Bengali", "SUST-CSE-Speech/SUBAK.KO"],
        "models": models_out,
        "pareto_frontier": compute_split_pareto_frontier(
            models_out, speed_key="cpu_1t_rtf", error_key="per_pct"
        ),
    }


# ---------------------------------------------------------------------------
# Task 5 (Optional --include-sense-banglat5): Live Sense v2 INT8 Head-to-Head
# ---------------------------------------------------------------------------


def _load_sense_splits(work_dir: Path, n_sense: int) -> dict[str, list[dict[str, str]]]:
    """Load matched held-out Vashantor 5-region dialect test & BanglaTLit official test splits."""
    from huggingface_hub import snapshot_download

    splits: dict[str, list[dict[str, str]]] = {k: [] for k in SENSE_SPLITS}
    per_region = max(1, int(n_sense) // len(VASHANTOR_REGIONS))

    # 1. zmsali/bangla-dialect-normalization (Vashantor 5-region test.jsonl)
    try:
        vash_dir = Path(
            snapshot_download(
                "zmsali/bangla-dialect-normalization",
                repo_type="dataset",
                local_dir=str(work_dir / "vash"),
            )
        )
        by_reg: dict[str, list[dict[str, str]]] = {r: [] for r in VASHANTOR_REGIONS}
        test_jsonl = vash_dir / "test.jsonl"
        if test_jsonl.is_file():
            for line in test_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                reg = str(row.get("region") or row.get("dialect_region") or "").strip()
                if reg not in by_reg or len(by_reg[reg]) >= per_region:
                    continue
                src = normalize_bn_nfc(
                    str(row.get("dialect_bangla") or row.get("regional_bangla") or row.get("src") or "")
                )
                ref = normalize_bn_nfc(
                    str(row.get("standard_bangla") or row.get("standard_bn") or row.get("tgt") or "")
                )
                if len(src) >= 3 and len(ref) >= 3:
                    by_reg[reg].append({"src": src, "ref": ref, "region": reg, "mode": "<dialect>"})
        for reg in VASHANTOR_REGIONS:
            splits["vashantor_dialect_test"].extend(by_reg[reg])
    except Exception as exc:
        print(f"[sota-bench][Sense] Vashantor loading warning: {exc}", flush=True)

    # 2. aplycaebous/BanglaTLit (official BanglaTLiT_test.csv)
    try:
        tlit_dir = Path(
            snapshot_download(
                "aplycaebous/BanglaTLit",
                repo_type="dataset",
                local_dir=str(work_dir / "tlit"),
            )
        )
        test_csv = tlit_dir / "BanglaTLiT_test.csv"
        if not test_csv.is_file():
            test_csv = tlit_dir / "BanglaTLit_test.csv"
        if test_csv.is_file():
            with test_csv.open(encoding="utf-8", errors="replace") as fh:
                for row in csv.DictReader(fh):
                    if len(splits["banglatlit_bn_test"]) >= int(n_sense):
                        break
                    src = " ".join(str(row.get("text_english") or row.get("text_banglish") or "").split())
                    ref = normalize_bn_nfc(str(row.get("text_bengali") or row.get("bengali") or ""))
                    if len(src) >= 3 and len(ref) >= 3:
                        splits["banglatlit_bn_test"].append({"src": src, "ref": ref, "region": "", "mode": "<bn>"})
    except Exception as exc:
        print(f"[sota-bench][Sense] BanglaTLit loading warning: {exc}", flush=True)

    print(
        "[sota-bench][Sense] Loaded splits: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()),
        flush=True,
    )
    return splits


def _build_published_banglat5_vashantor_record(
    sense_disk_mb: float,
    sense_per_region: Mapping[str, Mapping[str, Any]],
    *,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Compare live Shobdo Sense against published BanglaT5 (247M) 5-region Vashantor reference (zero download)."""
    pub_regions = PUBLISHED_BANGLAT5_REF["per_region"]
    pub_disk_mb = float(PUBLISHED_BANGLAT5_REF["size_mb"])
    sense_cer_vec: list[float] = []
    pub_cer_vec: list[float] = []
    sense_wer_vec: list[float] = []
    pub_wer_vec: list[float] = []
    per_region_cmp: dict[str, Any] = {}
    for reg in VASHANTOR_REGIONS:
        pr = pub_regions[reg]
        sr = sense_per_region.get(reg)
        if sr and sr.get("cer_pct") is not None and sr.get("wer_pct") is not None:
            s_c = float(sr["cer_pct"])
            s_w = float(sr["wer_pct"])
            p_c = float(pr["cer_pct"])
            p_w = float(pr["wer_pct"])
            sense_cer_vec.append(s_c)
            pub_cer_vec.append(p_c)
            sense_wer_vec.append(s_w)
            pub_wer_vec.append(p_w)
            per_region_cmp[reg] = {
                "shobdo_sense_cer_pct": round(s_c, 2),
                "published_banglat5_cer_pct": round(p_c, 2),
                "delta_cer_sense_minus_banglat5_pp": round(s_c - p_c, 2),
                "shobdo_sense_wer_pct": round(s_w, 2),
                "published_banglat5_wer_pct": round(p_w, 2),
                "delta_wer_sense_minus_banglat5_pp": round(s_w - p_w, 2),
            }
    paired_5reg: dict[str, Any] = {}
    if len(sense_cer_vec) >= 2:
        paired_5reg["cer"] = {
            **paired_bootstrap_ci(sense_cer_vec, pub_cer_vec, n_resamples=bootstrap_resamples, seed=seed),
            "direction": "shobdo_minus_baseline_negative_is_better",
            "n_resamples": int(bootstrap_resamples),
            "unit": "vashantor_region",
        }
        paired_5reg["wer"] = {
            **paired_bootstrap_ci(sense_wer_vec, pub_wer_vec, n_resamples=bootstrap_resamples, seed=seed + 101),
            "direction": "shobdo_minus_baseline_negative_is_better",
            "n_resamples": int(bootstrap_resamples),
            "unit": "vashantor_region",
        }
    return {
        "model_id": "banglat5_247m_published",
        "source_id": PUBLISHED_BANGLAT5_REF["source"],
        "status": "published_reference",
        "blocked_from_download": True,
        "provenance_policy": (
            "csebuetnlp/banglat5 is blocked in data/provenance_registry.json and never downloaded "
            "or distilled; numbers cite verified published Vashantor 5-region benchmarks only."
        ),
        "n_regions": len(per_region_cmp),
        "cer_pct": round(float(PUBLISHED_BANGLAT5_REF["mean_cer_pct"]), 2),
        "wer_pct": round(float(PUBLISHED_BANGLAT5_REF["mean_wer_pct"]), 2),
        "bleu": round(float(PUBLISHED_BANGLAT5_REF["mean_bleu"]), 2),
        "disk_mb": pub_disk_mb,
        "param_millions": round(float(PUBLISHED_BANGLAT5_REF["params"]) / 1e6, 2),
        "num_modes": int(PUBLISHED_BANGLAT5_REF["num_modes"]),
        "size_ratio_vs_shobdo": round(pub_disk_mb / max(float(sense_disk_mb), 1e-6), 2),
        "license": "published_reference_only",
        "per_region": per_region_cmp,
        "paired_5region_vs_shobdo_sense": paired_5reg if paired_5reg else None,
    }


def run_task_5_sense_pareto(
    models_dir: Path,
    work_dir: Path,
    *,
    n_sense: int = DEFAULT_N_SENSE,
    cpu_timing_n: int = DEFAULT_CPU_TIMING_N,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run Task 5 Sense head-to-head: live Shobdo Sense v2 INT8 (48.13 MB) vs clean-room
    Apache-2.0 `google/flan-t5-small` (live) & published BanglaT5 (247M, reference-only)."""
    from shobdo import SenseONNX

    sense_meta = load_shipped_sense_meta(models_dir)
    sense_disk_mb = float(sense_meta["disk_mb"])
    enc_p = models_dir / str(sense_meta["encoder_file"])
    dec_p = models_dir / str(sense_meta["decoder_file"])
    if not enc_p.is_file() or not dec_p.is_file():
        raise FileNotFoundError(f"Missing Shobdo Sense ONNX artifacts in {models_dir}")

    splits = _load_sense_splits(work_dir, n_sense=n_sense)

    print(
        f"[sota-bench][Task 5] Evaluating Shobdo Sense {sense_meta['revision']} INT8 ({sense_disk_mb} MB) on 1T CPU...",
        flush=True,
    )
    sense_eng = SenseONNX(models_dir, threads=1)
    sense_rss_mb = get_current_rss_mb()

    split_reports: dict[str, dict[str, Any]] = {}
    anchor_cache: dict[str, dict[str, Any]] = {}

    for sp_name, items in splits.items():
        if not items:
            continue
        refs = [it["ref"] for it in items]
        hyps: list[str] = []
        pred_regions: list[str | None] = []
        wall_ms_tot = 0.0
        for it in items:
            t0 = time.perf_counter()
            raw_out = sense_eng.run(it["src"], mode=it["mode"], max_new_tokens=96, beam_size=1)
            wall_ms_tot += (time.perf_counter() - t0) * 1000.0
            if it["mode"] == "<dialect>":
                preg, clean_h = _strip_sense_dialect_output(raw_out)
                pred_regions.append(preg)
                hyps.append(clean_h)
            else:
                pred_regions.append(None)
                hyps.append(normalize_bn_nfc(raw_out))
            sense_rss_mb = max(sense_rss_mb, get_current_rss_mb())

        n = len(items)
        ms_per_sent = round(wall_ms_tot / max(n, 1), 2)
        sc = score_text_predictions(refs, hyps, mode="ocr")

        per_region: dict[str, Any] = {}
        region_id_acc_pct: float | None = None
        if sp_name == "vashantor_dialect_test":
            reg_hits = 0
            for reg in VASHANTOR_REGIONS:
                idxs = [i for i, it in enumerate(items) if it["region"] == reg]
                if not idxs:
                    continue
                r_sc = score_text_predictions([refs[i] for i in idxs], [hyps[i] for i in idxs], mode="ocr")
                hits_r = sum(1 for i in idxs if (pred_regions[i] or "").lower() == reg.lower())
                reg_hits += hits_r
                per_region[reg] = {
                    "n": len(idxs),
                    "cer_pct": r_sc["cer_pct"],
                    "wer_pct": r_sc["wer_pct"],
                    "exact_pct": r_sc["exact_pct"],
                    "region_id_acc_pct": round(100.0 * hits_r / max(len(idxs), 1), 2),
                }
            region_id_acc_pct = round(100.0 * reg_hits / max(n, 1), 2)

        sense_rec = {
            "model_id": "shobdo_sense_v2_int8",
            "model_revision": sense_meta["revision"],
            "display_name": sense_meta["display_label"],
            "source_id": f"{sense_meta['encoder_file']} + {sense_meta['decoder_file']}",
            "status": "ok",
            "n": n,
            "cer_pct": sc["cer_pct"],
            "wer_pct": sc["wer_pct"],
            "exact_pct": sc["exact_pct"],
            "cpu_1t_ms_per_sent": ms_per_sent,
            "cpu_1t_timing_n": n,
            "disk_mb": sense_disk_mb,
            "peak_rss_mb": round(sense_rss_mb, 2),
            "param_millions": float(sense_meta["param_millions"]),
            "num_modes": 10,
            "license": "Apache-2.0",
            **({"region_id_acc_pct": region_id_acc_pct, "per_region": per_region} if per_region else {}),
            **compute_pareto_efficiency(
                shobdo_disk_mb=sense_disk_mb,
                shobdo_speed_metric=ms_per_sent,
                shobdo_err_pct=sc["cer_pct"],
                baseline_disk_mb=sense_disk_mb,
                baseline_speed_metric=ms_per_sent,
                baseline_err_pct=sc["cer_pct"],
                is_anchor=True,
            ),
            "paired_vs_shobdo_sense": None,
            "examples": [{"src": it["src"], "ref": r, "hyp": h} for it, r, h in zip(items[:3], refs[:3], hyps[:3])],
        }
        anchor_cache[sp_name] = {
            "score": sc,
            "refs": refs,
            "disk_mb": sense_disk_mb,
            "cpu_1t_ms_per_sent": ms_per_sent,
            "cer_pct": sc["cer_pct"],
            "per_region": per_region,
        }
        split_reports[sp_name] = {
            "n": n,
            "anchor_model": "shobdo_sense_v2_int8",
            "models": {"shobdo_sense_v2_int8": sense_rec},
        }
        print(
            f"[sota-bench][Task 5] {sp_name} Shobdo Sense {sense_meta['revision']}: "
            f"CER={sc['cer_pct']}% WER={sc['wer_pct']}% ms/sent={ms_per_sent}",
            flush=True,
        )

    del sense_eng
    gc.collect()

    # 2. Live clean-room Apache-2.0 Seq2Seq baseline: google/flan-t5-small (registered clean-room!)
    flan_id = "google/flan-t5-small"
    print(f"[sota-bench][Task 5] Evaluating clean-room Apache-2.0 baseline {flan_id}...", flush=True)
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(flan_id)
        flan_model = AutoModelForSeq2SeqLM.from_pretrained(flan_id).eval()
        flan_disk_mb = measure_hf_cache_disk_mb(flan_id, 308.0)
        flan_params_m = measure_torch_param_millions(flan_model, 77.0)
        use_cuda = bool(torch.cuda.is_available())
        acc_dev = torch.device("cuda" if use_cuda else "cpu")
        flan_model.to(acc_dev)

        for sp_idx, (sp_name, items) in enumerate(splits.items()):
            if not items or sp_name not in split_reports:
                continue
            prompts = [
                (
                    f"Normalize this Bengali dialect sentence to standard Bengali: {it['src']}"
                    if it["mode"] == "<dialect>"
                    else f"Transliterate this Banglish text into Bengali script: {it['src']}"
                )
                for it in items
            ]
            hyps: list[str] = []
            with torch.inference_mode():
                for i in range(0, len(prompts), 8 if use_cuda else 1):
                    batch = prompts[i : i + (8 if use_cuda else 1)]
                    enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(acc_dev)
                    gen_ids = flan_model.generate(**enc, max_new_tokens=96)
                    hyps.extend(normalize_bn_nfc(s) for s in tok.batch_decode(gen_ids, skip_special_tokens=True))

            # Genuine 1-thread CPU timing
            prev_t = torch.get_num_threads()
            t_n = min(len(prompts), max(1, int(cpu_timing_n)))
            wall_ms_tot = 0.0
            flan_rss = get_current_rss_mb()
            try:
                torch.set_num_threads(1)
                flan_model.to("cpu")
                with torch.inference_mode():
                    w_enc = tok([prompts[0]], return_tensors="pt", truncation=True, max_length=256)
                    _ = flan_model.generate(**w_enc, max_new_tokens=64)
                    for p_txt in prompts[:t_n]:
                        enc = tok([p_txt], return_tensors="pt", truncation=True, max_length=256)
                        t0 = time.perf_counter()
                        _ = flan_model.generate(**enc, max_new_tokens=64)
                        wall_ms_tot += (time.perf_counter() - t0) * 1000.0
                        flan_rss = max(flan_rss, get_current_rss_mb())
            finally:
                torch.set_num_threads(prev_t)
                if use_cuda:
                    flan_model.to(acc_dev)

            ms_per_sent = round(wall_ms_tot / max(t_n, 1), 2)
            refs = anchor_cache[sp_name]["refs"]
            sc = score_text_predictions(refs, hyps, mode="ocr")
            anc = anchor_cache[sp_name]
            split_reports[sp_name]["models"]["flan_t5_small_cleanroom"] = {
                "model_id": "flan_t5_small_cleanroom",
                "source_id": flan_id,
                "status": "ok",
                "n": len(items),
                "cer_pct": sc["cer_pct"],
                "wer_pct": sc["wer_pct"],
                "exact_pct": sc["exact_pct"],
                "cpu_1t_ms_per_sent": ms_per_sent,
                "cpu_1t_timing_n": t_n,
                "disk_mb": flan_disk_mb,
                "peak_rss_mb": round(flan_rss, 2),
                "param_millions": flan_params_m,
                "num_modes": 1,
                "license": "Apache-2.0",
                "accuracy_device": "cuda" if use_cuda else "cpu",
                **compute_pareto_efficiency(
                    shobdo_disk_mb=anc["disk_mb"],
                    shobdo_speed_metric=anc["cpu_1t_ms_per_sent"],
                    shobdo_err_pct=anc["cer_pct"],
                    baseline_disk_mb=flan_disk_mb,
                    baseline_speed_metric=ms_per_sent,
                    baseline_err_pct=sc["cer_pct"],
                ),
                "paired_vs_shobdo_sense": compute_paired_comparison(
                    anc["score"],
                    sc,
                    metrics=("cer", "wer"),
                    n_resamples=bootstrap_resamples,
                    seed=seed + 911 + sp_idx * 37,
                ),
                "examples": [{"src": it["src"], "ref": r, "hyp": h} for it, r, h in zip(items[:3], refs[:3], hyps[:3])],
            }
        del flan_model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        print(f"[sota-bench][Task 5] flan_t5_small_cleanroom warning: {exc}", flush=True)
        for sp_name in split_reports:
            split_reports[sp_name]["models"]["flan_t5_small_cleanroom"] = {
                "model_id": "flan_t5_small_cleanroom",
                "source_id": flan_id,
                "status": "error",
                "error": str(exc),
                "license": "Apache-2.0",
            }

    # 3. Published BanglaT5 (247M, ~1000 MB) reference-only comparison on Vashantor 5-region split
    published_bt5_cmp: dict[str, Any] | None = None
    if "vashantor_dialect_test" in anchor_cache:
        published_bt5_cmp = _build_published_banglat5_vashantor_record(
            sense_disk_mb,
            anchor_cache["vashantor_dialect_test"]["per_region"],
            bootstrap_resamples=bootstrap_resamples,
            seed=seed + 977,
        )
        split_reports["vashantor_dialect_test"]["published_banglat5_reference"] = published_bt5_cmp

    for sp_name, rep in split_reports.items():
        rep["pareto_frontier"] = compute_split_pareto_frontier(
            rep["models"], speed_key="cpu_1t_ms_per_sent", error_key="cer_pct"
        )

    return {
        "task_name": "sense_head_to_head_pareto",
        "anchor_model": "shobdo_sense_v2_int8",
        "sense_revision": sense_meta["revision"],
        "sense_disk_mb": sense_disk_mb,
        "cleanroom_live_baseline": flan_id,
        "provenance_note": (
            "csebuetnlp/banglat5 is strictly blocked in data/provenance_registry.json and never "
            "downloaded or distilled; head-to-head combines live clean-room Apache-2.0 "
            "google/flan-t5-small with verified published BanglaT5 (247M, 1000 MB) Vashantor figures."
        ),
        "published_banglat5_reference": published_bt5_cmp,
        "splits": split_reports,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Dry-Run Mode (Zero Network / GPU / Torch / ONNXRuntime / NumPy)
# ---------------------------------------------------------------------------


_DRY_RUN_SENTENCES: tuple[str, ...] = (
    "আমি বাংলায় গান গাই",
    "আজ সকালে ঢাকা থেকে ট্রেন ছেড়েছে",
    "বিজ্ঞান ও প্রযুক্তির উন্নতিতে জীবন সহজ হয়েছে",
    "বাড়ি থেকে বারি আনতে গিয়ে কাঁটা ফুটে গেল",
    "শব্দ একটি হালকা বাংলা এআই সিস্টেম",
    "বইয়ের পাতা খুলে মনোযোগ দিয়ে পড়ো",
    "নদীর তীরে বাতাস খুব ঠান্ডা লাগছে",
    "আগামীকাল অফিসে গুরুত্বপূর্ণ মিটিং আছে",
)


def _dry_perturb_bn(text: str, rng: random.Random, err_rate: float) -> str:
    """Deterministically perturb Bengali words for dry-run pipeline exercise (never live results)."""
    words = text.split()
    out: list[str] = []
    for w in words:
        if rng.random() < err_rate and len(w) > 2:
            out.append(w[:-1])
        else:
            out.append(w)
    return " ".join(out)


def run_dry_run_benchmark(
    models_dir: Path,
    tasks: Sequence[str],
    *,
    seed: int = DEFAULT_SEED,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    provenance_report: dict[str, Any],
    ear_lm_path: Path | None = None,
    ear_lm_weight: float = DEFAULT_EAR_KN3_LM_WEIGHT,
    ear_word_bonus: float = DEFAULT_EAR_KN3_WORD_BONUS,
    ear_char_backoff_weight: float = DEFAULT_EAR_KN3_CHAR_BACKOFF_WEIGHT,
) -> dict[str, Any]:
    """Exercise all math, SNR noise injection, scoring, bootstrap CIs, and Pareto paths in pure Python stdlib."""
    rng = random.Random(int(seed))
    refs = list(_DRY_RUN_SENTENCES)
    n_dry = len(refs)
    rss_now = get_current_rss_mb()

    ear_disk_mb = measure_local_onnx_mb(models_dir / "shobdo-ear-fc22-int8.onnx", 23.31)
    read_meta = load_shipped_read_meta(models_dir)
    read_rev = str(read_meta["revision"])
    read_disk_mb = float(read_meta["disk_mb"])
    sense_meta = load_shipped_sense_meta(models_dir)
    sense_disk_mb = float(sense_meta["disk_mb"])
    voice_pro_mb = measure_local_onnx_mb(models_dir / "shobdo-voice-v2-pro-int8.onnx", 9.95)
    voice_lite_mb = measure_local_onnx_mb(models_dir / "shobdo-voice-v2-lite-int8.onnx", 9.13)

    tasks_out: dict[str, Any] = {}

    # Task 1 dry-run (exercises real load_ear_lm + rescore_ctc_nbest_with_kn_lm in pure Python!)
    if "asr" in tasks:
        from shobdo.ear import load_ear_lm
        from shobdo.kn_lm import ModifiedKneserNeyLM

        kn3_path = resolve_ear_kn3_lm_path(models_dir, ear_lm_path)
        if kn3_path is not None:
            dry_kn3_lm = load_ear_lm(kn3_path)
            kn3_gzip_bytes = int(kn3_path.stat().st_size)
            kn3_disk_mb = round(kn3_gzip_bytes / 1e6, 2)
            kn3_artifact_name = kn3_path.name
            kn3_loaded_from_disk = True
        else:
            dry_kn3_lm = ModifiedKneserNeyLM.from_texts(list(_DRY_RUN_SENTENCES) * 4)
            kn3_gzip_bytes = len(dry_kn3_lm.to_gzip_bytes())
            kn3_disk_mb = round(kn3_gzip_bytes / 1e6, 2)
            kn3_artifact_name = DEFAULT_EAR_KN3_LM_FILENAME
            kn3_loaded_from_disk = False
        kn3_schema_v = int((getattr(dry_kn3_lm, "meta", None) or {}).get("schema_version", 2))

        asr_splits_out: dict[str, Any] = {}
        kn3_split_summary: dict[str, dict[str, Any]] = {}
        err_rates = {
            "shobdo_ear_v14_beam8": 0.14,
            "shobdo_ear_v14_greedy": 0.18,
            "whisper_tiny": 0.48,
            "whisper_base": 0.36,
            "whisper_small": 0.24,
            "bangla_asr": 0.16,
            "whisper_large_v3_turbo": 0.08,
        }
        rtfs = {
            "shobdo_ear_v14_beam8": 0.031,
            "shobdo_ear_v14_greedy": 0.027,
            "whisper_tiny": 0.185,
            "whisper_base": 0.340,
            "whisper_small": 0.920,
            "bangla_asr": 0.910,
            "whisper_large_v3_turbo": 2.450,
        }
        for sp_idx, sp_name in enumerate(ASR_SPLITS):
            scores_map: dict[str, dict[str, Any]] = {}
            hyps_map: dict[str, list[str]] = {}
            for spec in ASR_MODELS_CATALOG:
                mk = str(spec["key"])
                hyps = [_dry_perturb_bn(r, rng, err_rates[mk]) for r in refs]
                hyps_map[mk] = hyps
                scores_map[mk] = score_text_predictions(refs, hyps, mode="asr")
            anc_sc = scores_map["shobdo_ear_v14_beam8"]
            anc_rtf = rtfs["shobdo_ear_v14_beam8"]
            models_dict: dict[str, Any] = {}
            for m_idx, spec in enumerate(ASR_MODELS_CATALOG):
                mk = str(spec["key"])
                sc = scores_map[mk]
                is_anc = (mk == "shobdo_ear_v14_beam8")
                disk = ear_disk_mb if spec.get("onnx_file") else float(spec["default_disk_mb"])
                rtf = rtfs[mk]
                models_dict[mk] = {
                    "model_id": mk,
                    "source_id": spec.get("hf_id") or spec.get("onnx_file"),
                    "status": "dry_run_synthetic",
                    "n": n_dry,
                    "cer_pct": sc["cer_pct"],
                    "wer_pct": sc["wer_pct"],
                    "exact_pct": sc["exact_pct"],
                    "cpu_1t_rtf": rtf,
                    "cpu_1t_ms_per_utt": round(rtf * 3200.0, 2),
                    "cpu_1t_timing_n": n_dry,
                    "streaming_chunk_ms": 8.66 if spec["is_streaming"] else None,
                    "disk_mb": disk,
                    "peak_rss_mb": rss_now,
                    "param_millions": float(spec["default_param_millions"]),
                    "license": spec["license"],
                    "is_streaming": bool(spec["is_streaming"]),
                    "accuracy_device": "dry_run_stdlib",
                    **compute_pareto_efficiency(
                        shobdo_disk_mb=ear_disk_mb,
                        shobdo_speed_metric=anc_rtf,
                        shobdo_err_pct=anc_sc["cer_pct"],
                        baseline_disk_mb=disk,
                        baseline_speed_metric=rtf,
                        baseline_err_pct=sc["cer_pct"],
                        is_anchor=is_anc,
                    ),
                    "paired_vs_shobdo_beam8": None
                    if is_anc
                    else compute_paired_comparison(
                        anc_sc,
                        sc,
                        metrics=("cer", "wer"),
                        n_resamples=bootstrap_resamples,
                        seed=seed + sp_idx * 97 + m_idx * 13,
                    ),
                    "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:2], hyps_map[mk][:2])],
                }

            # Exercise real KN3 LM rescoring on deterministic N-best pairs (isolated RNG preserves legacy determinism)
            nbest_synth = [
                [(b_hyp, -1.20), (ref_txt, -1.26)]
                for b_hyp, ref_txt in zip(hyps_map["shobdo_ear_v14_beam8"], refs)
            ]
            kn3_hyps, _ = rescore_ear_nbest_hypotheses(
                nbest_synth,
                dry_kn3_lm,
                lm_weight=ear_lm_weight,
                word_bonus=ear_word_bonus,
                char_backoff_weight=ear_char_backoff_weight,
            )
            kn3_sc = score_text_predictions(refs, kn3_hyps, mode="asr")
            kn3_rtf = 0.0315
            kn3_total_disk_mb = round(ear_disk_mb + kn3_disk_mb, 2)
            kn3_dcer = round(kn3_sc["cer_pct"] - anc_sc["cer_pct"], 2)
            kn3_dwer = round(kn3_sc["wer_pct"] - anc_sc["wer_pct"], 2)
            kn3_paired = compute_paired_comparison(
                kn3_sc,
                anc_sc,
                metrics=("cer", "wer"),
                n_resamples=bootstrap_resamples,
                seed=seed + 503 + sp_idx * 47,
            )
            kn3_rec = {
                "model_id": "shobdo_ear_v14_beam8_kn3_lm",
                "display_name": "Shobdo Ear v1.4 INT8 (Beam-8 + KN3 LM, 320ms Streaming)",
                "source_id": f"shobdo-ear-fc22-int8.onnx + {kn3_artifact_name}",
                "lm_artifact": kn3_artifact_name,
                "lm_schema_version": kn3_schema_v,
                "lm_gzip_bytes": kn3_gzip_bytes,
                "lm_disk_mb": kn3_disk_mb,
                "lm_weight": float(ear_lm_weight),
                "word_bonus": float(ear_word_bonus),
                "char_backoff_weight": float(ear_char_backoff_weight),
                "status": "dry_run_synthetic",
                "n": n_dry,
                "cer_pct": kn3_sc["cer_pct"],
                "wer_pct": kn3_sc["wer_pct"],
                "exact_pct": kn3_sc["exact_pct"],
                "delta_cer_vs_beam8_pp": kn3_dcer,
                "delta_wer_vs_beam8_pp": kn3_dwer,
                "cpu_1t_rtf": kn3_rtf,
                "rescore_ms_per_utt": 0.85,
                "cpu_1t_ms_per_utt": round(kn3_rtf * 3200.0, 2),
                "cpu_1t_timing_n": n_dry,
                "streaming_chunk_ms": 8.66,
                "disk_mb": kn3_total_disk_mb,
                "peak_rss_mb": rss_now,
                "param_millions": 20.56,
                "license": "Apache-2.0",
                "is_streaming": True,
                "accuracy_device": "dry_run_stdlib",
                **compute_pareto_efficiency(
                    shobdo_disk_mb=ear_disk_mb,
                    shobdo_speed_metric=anc_rtf,
                    shobdo_err_pct=anc_sc["cer_pct"],
                    baseline_disk_mb=kn3_total_disk_mb,
                    baseline_speed_metric=kn3_rtf,
                    baseline_err_pct=kn3_sc["cer_pct"],
                ),
                "paired_vs_shobdo_beam8": kn3_paired,
                "examples": [
                    {"ref": r, "beam8": b, "kn3_lm": h}
                    for r, b, h in zip(refs[:2], hyps_map["shobdo_ear_v14_beam8"][:2], kn3_hyps[:2])
                ],
            }
            kn3_split_summary[sp_name] = {
                "beam8_cer_pct": anc_sc["cer_pct"],
                "beam8_wer_pct": anc_sc["wer_pct"],
                "kn3_cer_pct": kn3_sc["cer_pct"],
                "kn3_wer_pct": kn3_sc["wer_pct"],
                "delta_cer_pp": kn3_dcer,
                "delta_wer_pp": kn3_dwer,
                "rescore_ms_per_utt": 0.85,
                "p_value_cer": kn3_paired["cer"]["p_value"],
                "p_value_wer": kn3_paired["wer"]["p_value"],
            }
            asr_splits_out[sp_name] = {
                "n": n_dry,
                "total_audio_s": round(n_dry * 3.2, 2),
                "anchor_model": "shobdo_ear_v14_beam8",
                "models": models_dict,
                "ear_kn3_lm": kn3_rec,
                "pareto_frontier": compute_split_pareto_frontier(
                    models_dict, speed_key="cpu_1t_rtf", error_key="cer_pct"
                ),
                "pareto_frontier_with_kn3_lm": compute_split_pareto_frontier(
                    {**models_dict, "shobdo_ear_v14_beam8_kn3_lm": kn3_rec},
                    speed_key="cpu_1t_rtf",
                    error_key="cer_pct",
                ),
            }
        tasks_out["asr"] = {
            "task_name": "asr_head_to_head_pareto",
            "anchor_model": "shobdo_ear_v14_beam8",
            "ear_kn3_lm": {
                "lm_artifact": kn3_artifact_name,
                "loaded": kn3_loaded_from_disk,
                "lm_schema_version": kn3_schema_v,
                "lm_disk_mb": kn3_disk_mb,
                "lm_gzip_bytes": kn3_gzip_bytes,
                "lm_weight": float(ear_lm_weight),
                "word_bonus": float(ear_word_bonus),
                "char_backoff_weight": float(ear_char_backoff_weight),
                "skip_reason": None,
                "per_split": kn3_split_summary,
            },
            "splits": asr_splits_out,
        }

    # Task 2 dry-run (runs genuine pure-Python add_noise_at_snr_db & measure_snr_db verification!)
    if "snr" in tasks:
        # Synthesize pure-Python 0.1s 16 kHz test sine tone to validate exact SNR injection
        clean_probe = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(1600)]
        achieved_map: dict[str, float | None] = {}
        for lvl_idx, lvl in enumerate(SNR_LEVELS):
            lvl_key = "clean" if lvl == "clean" else f"{int(lvl)}db"
            noisy_probe = add_noise_at_snr_db(clean_probe, lvl, seed=seed + lvl_idx * 997, noise_type="pink")
            achieved_map[lvl_key] = None if lvl == "clean" else round(measure_snr_db(clean_probe, noisy_probe), 4)

        snr_base_rates = {"shobdo_ear_v14_beam8": 0.12, "whisper_tiny": 0.45, "whisper_base": 0.34}
        snr_penalties = {"clean": 0.0, "20db": 0.03, "10db": 0.09, "5db": 0.16, "0db": 0.25}
        raw_sc: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in SNR_MODELS}
        for mk in SNR_MODELS:
            for lvl in SNR_LEVELS:
                lvl_key = "clean" if lvl == "clean" else f"{int(lvl)}db"
                hyps = [_dry_perturb_bn(r, rng, min(0.95, snr_base_rates[mk] + snr_penalties[lvl_key])) for r in refs]
                raw_sc[mk][lvl_key] = score_text_predictions(refs, hyps, mode="asr")
        curves_out: dict[str, Any] = {}
        for mk in SNR_MODELS:
            clean_cer = raw_sc[mk]["clean"]["cer_pct"]
            clean_wer = raw_sc[mk]["clean"]["wer_pct"]
            lvls_dict: dict[str, Any] = {}
            for lvl_idx, lvl in enumerate(SNR_LEVELS):
                lvl_key = "clean" if lvl == "clean" else f"{int(lvl)}db"
                sc = raw_sc[mk][lvl_key]
                lvls_dict[lvl_key] = {
                    "status": "dry_run_synthetic",
                    "snr_db": None if lvl == "clean" else int(lvl),
                    "achieved_mean_snr_db": achieved_map[lvl_key],
                    "n": n_dry,
                    "cer_pct": sc["cer_pct"],
                    "wer_pct": sc["wer_pct"],
                    "exact_pct": sc["exact_pct"],
                    "cer_degradation_pp": round(sc["cer_pct"] - clean_cer, 2),
                    "wer_degradation_pp": round(sc["wer_pct"] - clean_wer, 2),
                    "paired_vs_shobdo_beam8": None
                    if mk == "shobdo_ear_v14_beam8"
                    else compute_paired_comparison(
                        raw_sc["shobdo_ear_v14_beam8"][lvl_key],
                        sc,
                        metrics=("cer", "wer"),
                        n_resamples=bootstrap_resamples,
                        seed=seed + 200 + lvl_idx * 37,
                    ),
                }
            curves_out[mk] = {
                "levels": lvls_dict,
                "cer_degradation_clean_to_0db_pp": lvls_dict["0db"]["cer_degradation_pp"],
                "wer_degradation_clean_to_0db_pp": lvls_dict["0db"]["wer_degradation_pp"],
            }
        tasks_out["snr"] = {
            "task_name": "noise_robustness_snr_sweep",
            "split": "subakko_bd_test",
            "n": n_dry,
            "noise_type": "pink",
            "snr_levels": [str(x) if x == "clean" else int(x) for x in SNR_LEVELS],
            "achieved_mean_snr_db": achieved_map,
            "models": curves_out,
        }

    # Task 3 dry-run
    if "ocr" in tasks:
        ocr_splits_out: dict[str, Any] = {}
        ocr_err = {"shobdo_read_v21_int8": 0.08, "tesseract_5_ben": 0.32, "easyocr_bn": 0.28}
        ocr_ms = {"shobdo_read_v21_int8": 18.5, "tesseract_5_ben": 145.0, "easyocr_bn": 210.0}
        for sp_idx, sp_name in enumerate(OCR_SPLITS):
            sc_map: dict[str, dict[str, Any]] = {}
            for spec in OCR_MODELS_CATALOG:
                mk = str(spec["key"])
                hyps = [_dry_perturb_bn(r, rng, ocr_err[mk]) for r in refs]
                sc_map[mk] = score_text_predictions(refs, hyps, mode="ocr")
            anc_sc = sc_map["shobdo_read_v21_int8"]
            models_dict = {}
            for m_idx, spec in enumerate(OCR_MODELS_CATALOG):
                mk = str(spec["key"])
                sc = sc_map[mk]
                is_anc = (mk == "shobdo_read_v21_int8")
                disk = read_disk_mb if is_anc else float(spec["default_disk_mb"])
                ms_line = ocr_ms[mk]
                models_dict[mk] = {
                    "model_id": mk,
                    **(
                        {
                            "model_revision": read_rev,
                            "experiment_id": read_meta.get("experiment_id"),
                            "preset": read_meta.get("preset"),
                            "display_name": read_meta["display_label"],
                            "source_id": f"{read_meta['det_file']} + {read_meta['rec_file']}",
                            "det_file": read_meta["det_file"],
                            "rec_file": read_meta["rec_file"],
                        }
                        if is_anc
                        else {}
                    ),
                    "status": "dry_run_synthetic",
                    "n": n_dry,
                    "cer_pct": sc["cer_pct"],
                    "wer_pct": sc["wer_pct"],
                    "exact_pct": sc["exact_pct"],
                    "cpu_1t_ms_per_line": ms_line,
                    "page_10lines_ms": round((48.0 if is_anc else 0.0) + 10.0 * ms_line, 2),
                    "cpu_1t_timing_n": n_dry,
                    "disk_mb": disk,
                    "peak_rss_mb": rss_now,
                    "param_millions": float(read_meta["param_millions"]) if is_anc else spec["default_param_millions"],
                    "license": spec["license"],
                    **compute_pareto_efficiency(
                        shobdo_disk_mb=read_disk_mb,
                        shobdo_speed_metric=ocr_ms["shobdo_read_v21_int8"],
                        shobdo_err_pct=anc_sc["cer_pct"],
                        baseline_disk_mb=disk,
                        baseline_speed_metric=ms_line,
                        baseline_err_pct=sc["cer_pct"],
                        is_anchor=is_anc,
                    ),
                    "paired_vs_shobdo_read": None
                    if is_anc
                    else compute_paired_comparison(
                        anc_sc,
                        sc,
                        metrics=("cer", "wer"),
                        n_resamples=bootstrap_resamples,
                        seed=seed + 400 + sp_idx * 59 + m_idx * 17,
                    ),
                }
            ocr_splits_out[sp_name] = {
                "n": n_dry,
                "anchor_model": "shobdo_read_v21_int8",
                "read_revision": read_rev,
                "models": models_dict,
                "pareto_frontier": compute_split_pareto_frontier(
                    models_dict, speed_key="cpu_1t_ms_per_line", error_key="cer_pct"
                ),
            }
        tasks_out["ocr"] = {
            "task_name": "ocr_head_to_head_pareto",
            "anchor_model": "shobdo_read_v21_int8",
            "read_revision": read_rev,
            "read_experiment_id": read_meta.get("experiment_id"),
            "read_preset": read_meta.get("preset"),
            "read_meta_path": read_meta.get("meta_path"),
            "splits": ocr_splits_out,
        }

    # Task 4 dry-run (exercises real shobdo_voice.text.phonemize PER scoring!)
    if "tts" in tasks:
        tts_err = {"shobdo_voice_v2_pro_int8": 0.10, "shobdo_voice_v2_lite_int8": 0.14, "mms_tts_ben": 0.24}
        tts_rtf = {"shobdo_voice_v2_pro_int8": 0.048, "shobdo_voice_v2_lite_int8": 0.041, "mms_tts_ben": 0.420}
        tts_disk = {
            "shobdo_voice_v2_pro_int8": voice_pro_mb,
            "shobdo_voice_v2_lite_int8": voice_lite_mb,
            "mms_tts_ben": 145.0,
        }
        sc_map = {}
        for spec in TTS_MODELS_CATALOG:
            mk = str(spec["key"])
            hyps = [_dry_perturb_bn(r, rng, tts_err[mk]) for r in refs]
            sc_map[mk] = score_text_predictions(refs, hyps, mode="tts", compute_per=True)
        anc_sc = sc_map["shobdo_voice_v2_pro_int8"]
        models_dict = {}
        for m_idx, spec in enumerate(TTS_MODELS_CATALOG):
            mk = str(spec["key"])
            sc = sc_map[mk]
            is_anc = (mk == "shobdo_voice_v2_pro_int8")
            rtf = tts_rtf[mk]
            disk = tts_disk[mk]
            models_dict[mk] = {
                "model_id": mk,
                "source_id": spec.get("hf_id") or spec.get("onnx_file"),
                "status": "dry_run_synthetic",
                "n": n_dry,
                "per_pct": sc["per_pct"],
                "cer_pct": sc["cer_pct"],
                "wer_pct": sc["wer_pct"],
                "exact_pct": sc["exact_pct"],
                "cpu_1t_rtf": rtf,
                "cpu_1t_speed_x_rt": round(1.0 / max(rtf, 1e-6), 2),
                "cpu_1t_ms_per_utt": round(rtf * 3000.0, 2),
                "sample_rate_hz": int(spec["sample_rate_hz"]),
                "disk_mb": disk,
                "peak_rss_mb": rss_now,
                "param_millions": float(spec["default_param_millions"]),
                "license": spec["license"],
                **compute_pareto_efficiency(
                    shobdo_disk_mb=voice_pro_mb,
                    shobdo_speed_metric=tts_rtf["shobdo_voice_v2_pro_int8"],
                    shobdo_err_pct=anc_sc["per_pct"],
                    baseline_disk_mb=disk,
                    baseline_speed_metric=rtf,
                    baseline_err_pct=sc["per_pct"],
                    is_anchor=is_anc,
                ),
                "paired_vs_shobdo_pro": None
                if is_anc
                else compute_paired_comparison(
                    anc_sc,
                    sc,
                    metrics=("per", "cer", "wer"),
                    n_resamples=bootstrap_resamples,
                    seed=seed + 600 + m_idx * 29,
                ),
            }
        tasks_out["tts"] = {
            "task_name": "tts_head_to_head_pareto",
            "evaluator_asr": "bangla-speech-processing/BanglaASR",
            "anchor_model": "shobdo_voice_v2_pro_int8",
            "n": n_dry,
            "datasets": ["SPRINGLab/IndicTTS_Bengali", "SUST-CSE-Speech/SUBAK.KO"],
            "models": models_dict,
            "pareto_frontier": compute_split_pareto_frontier(
                models_dict, speed_key="cpu_1t_rtf", error_key="per_pct"
            ),
        }

    # Task 5 dry-run (optional --include-sense-banglat5; isolated RNG preserves legacy determinism)
    if "sense" in tasks:
        sense_rng = random.Random(int(seed) + 9991)
        sense_splits_out: dict[str, Any] = {}
        sense_err = {"shobdo_sense_v2_int8": 0.11, "flan_t5_small_cleanroom": 0.52}
        sense_ms = {"shobdo_sense_v2_int8": 92.4, "flan_t5_small_cleanroom": 310.0}
        sense_disk = {"shobdo_sense_v2_int8": sense_disk_mb, "flan_t5_small_cleanroom": 308.0}
        published_bt5_dry: dict[str, Any] | None = None

        for sp_idx, sp_name in enumerate(SENSE_SPLITS):
            sc_map = {}
            hyps_map = {}
            for mk in ("shobdo_sense_v2_int8", "flan_t5_small_cleanroom"):
                hyps = [_dry_perturb_bn(r, sense_rng, sense_err[mk]) for r in refs]
                hyps_map[mk] = hyps
                sc_map[mk] = score_text_predictions(refs, hyps, mode="ocr")
            anc_sc = sc_map["shobdo_sense_v2_int8"]
            per_region_dry: dict[str, Any] = {}
            if sp_name == "vashantor_dialect_test":
                for r_idx, reg in enumerate(VASHANTOR_REGIONS):
                    r_hyps = [_dry_perturb_bn(r, sense_rng, 0.08 + 0.03 * r_idx) for r in refs]
                    r_sc = score_text_predictions(refs, r_hyps, mode="ocr")
                    per_region_dry[reg] = {
                        "n": n_dry,
                        "cer_pct": r_sc["cer_pct"],
                        "wer_pct": r_sc["wer_pct"],
                        "exact_pct": r_sc["exact_pct"],
                        "region_id_acc_pct": 92.5,
                    }
                published_bt5_dry = _build_published_banglat5_vashantor_record(
                    sense_disk_mb,
                    per_region_dry,
                    bootstrap_resamples=bootstrap_resamples,
                    seed=seed + 977,
                )

            models_dict = {}
            for m_idx, mk in enumerate(("shobdo_sense_v2_int8", "flan_t5_small_cleanroom")):
                is_anc = (mk == "shobdo_sense_v2_int8")
                sc = sc_map[mk]
                disk = sense_disk[mk]
                ms_sent = sense_ms[mk]
                models_dict[mk] = {
                    "model_id": mk,
                    "source_id": (
                        f"{sense_meta['encoder_file']} + {sense_meta['decoder_file']}"
                        if is_anc
                        else "google/flan-t5-small"
                    ),
                    **({"model_revision": sense_meta["revision"], "display_name": sense_meta["display_label"]} if is_anc else {}),
                    "status": "dry_run_synthetic",
                    "n": n_dry,
                    "cer_pct": sc["cer_pct"],
                    "wer_pct": sc["wer_pct"],
                    "exact_pct": sc["exact_pct"],
                    "cpu_1t_ms_per_sent": ms_sent,
                    "cpu_1t_timing_n": n_dry,
                    "disk_mb": disk,
                    "peak_rss_mb": rss_now,
                    "param_millions": float(sense_meta["param_millions"]) if is_anc else 77.0,
                    "num_modes": 10 if is_anc else 1,
                    "license": "Apache-2.0",
                    "accuracy_device": "dry_run_stdlib",
                    **({"region_id_acc_pct": 92.5, "per_region": per_region_dry} if (is_anc and per_region_dry) else {}),
                    **compute_pareto_efficiency(
                        shobdo_disk_mb=sense_disk_mb,
                        shobdo_speed_metric=sense_ms["shobdo_sense_v2_int8"],
                        shobdo_err_pct=anc_sc["cer_pct"],
                        baseline_disk_mb=disk,
                        baseline_speed_metric=ms_sent,
                        baseline_err_pct=sc["cer_pct"],
                        is_anchor=is_anc,
                    ),
                    "paired_vs_shobdo_sense": None
                    if is_anc
                    else compute_paired_comparison(
                        anc_sc,
                        sc,
                        metrics=("cer", "wer"),
                        n_resamples=bootstrap_resamples,
                        seed=seed + 911 + sp_idx * 37 + m_idx * 11,
                    ),
                    "examples": [{"src": r, "ref": r, "hyp": h} for r, h in zip(refs[:2], hyps_map[mk][:2])],
                }
            sp_entry: dict[str, Any] = {
                "n": n_dry,
                "anchor_model": "shobdo_sense_v2_int8",
                "models": models_dict,
                "pareto_frontier": compute_split_pareto_frontier(
                    models_dict, speed_key="cpu_1t_ms_per_sent", error_key="cer_pct"
                ),
            }
            if sp_name == "vashantor_dialect_test" and published_bt5_dry is not None:
                sp_entry["published_banglat5_reference"] = published_bt5_dry
            sense_splits_out[sp_name] = sp_entry

        tasks_out["sense"] = {
            "task_name": "sense_head_to_head_pareto",
            "anchor_model": "shobdo_sense_v2_int8",
            "sense_revision": sense_meta["revision"],
            "sense_disk_mb": sense_disk_mb,
            "cleanroom_live_baseline": "google/flan-t5-small",
            "provenance_note": (
                "csebuetnlp/banglat5 is strictly blocked in data/provenance_registry.json and never "
                "downloaded or distilled; head-to-head combines live clean-room Apache-2.0 "
                "google/flan-t5-small with verified published BanglaT5 (247M, 1000 MB) Vashantor figures."
            ),
            "published_banglat5_reference": published_bt5_dry,
            "splits": sense_splits_out,
        }

    return build_sota_payload(
        dry_run=True,
        seed=seed,
        bootstrap_resamples=bootstrap_resamples,
        tasks_requested=list(tasks),
        models_dir=models_dir,
        provenance_report=provenance_report,
        tasks_payload=tasks_out,
        elapsed_s=0.0,
    )


# ---------------------------------------------------------------------------
# Payload Assembly & Fail-Closed Schema Validation
# ---------------------------------------------------------------------------


def _collect_environment_info(dry_run: bool) -> dict[str, Any]:
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
        "gpu": None if dry_run else "CPU",
    }
    if not dry_run:
        try:
            import torch

            if torch.cuda.is_available():
                env["gpu"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
    return env


def _summarize_payload(tasks_payload: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    if "asr" in tasks_payload:
        asr_dom: dict[str, list[str]] = {}
        kn3_deltas: dict[str, dict[str, Any]] = {}
        for sp, rep in (tasks_payload["asr"].get("splits") or {}).items():
            asr_dom[sp] = [
                mk
                for mk, rec in (rep.get("models") or {}).items()
                if rec.get("pareto_dominated_by_shobdo") is True
            ]
            kn3_r = rep.get("ear_kn3_lm")
            if isinstance(kn3_r, Mapping) and kn3_r.get("status") in ("ok", "dry_run_synthetic"):
                kn3_deltas[sp] = {
                    "delta_cer_vs_beam8_pp": kn3_r.get("delta_cer_vs_beam8_pp"),
                    "delta_wer_vs_beam8_pp": kn3_r.get("delta_wer_vs_beam8_pp"),
                }
        summary["asr_models_pareto_dominated_by_shobdo"] = asr_dom
        if kn3_deltas:
            summary["asr_ear_kn3_lm_delta_vs_beam8"] = kn3_deltas
    if "ocr" in tasks_payload:
        ocr_dom: dict[str, list[str]] = {}
        for sp, rep in (tasks_payload["ocr"].get("splits") or {}).items():
            ocr_dom[sp] = [
                mk
                for mk, rec in (rep.get("models") or {}).items()
                if rec.get("pareto_dominated_by_shobdo") is True
            ]
        summary["ocr_models_pareto_dominated_by_shobdo"] = ocr_dom
        if tasks_payload["ocr"].get("read_revision"):
            summary["ocr_read_revision"] = tasks_payload["ocr"]["read_revision"]
    if "tts" in tasks_payload:
        summary["tts_models_pareto_dominated_by_shobdo"] = [
            mk
            for mk, rec in (tasks_payload["tts"].get("models") or {}).items()
            if rec.get("pareto_dominated_by_shobdo") is True
        ]
    if "snr" in tasks_payload:
        summary["snr_clean_to_0db_cer_degradation_pp"] = {
            mk: rec.get("cer_degradation_clean_to_0db_pp")
            for mk, rec in (tasks_payload["snr"].get("models") or {}).items()
        }
    if "sense" in tasks_payload:
        sense_dom: dict[str, list[str]] = {}
        for sp, rep in (tasks_payload["sense"].get("splits") or {}).items():
            sense_dom[sp] = [
                mk
                for mk, rec in (rep.get("models") or {}).items()
                if rec.get("pareto_dominated_by_shobdo") is True
            ]
        summary["sense_models_pareto_dominated_by_shobdo"] = sense_dom
        pub_bt5 = tasks_payload["sense"].get("published_banglat5_reference")
        if isinstance(pub_bt5, Mapping):
            summary["sense_size_ratio_vs_banglat5_247m"] = pub_bt5.get("size_ratio_vs_shobdo")
    return summary


def build_sota_payload(
    *,
    dry_run: bool,
    seed: int,
    bootstrap_resamples: int,
    tasks_requested: Sequence[str],
    models_dir: Path,
    provenance_report: Mapping[str, Any],
    tasks_payload: Mapping[str, Any],
    elapsed_s: float,
) -> dict[str, Any]:
    """Assemble strict `sota_baselines_v1.json` payload."""
    return {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": SCHEMA_VERSION,
        "dry_run": bool(dry_run),
        "data_provenance": "synthetic_dry_run_not_live_results" if dry_run else "live_measured_head_to_head",
        "seed": int(seed),
        "bootstrap_resamples": int(bootstrap_resamples),
        "tasks_requested": list(tasks_requested),
        "models_dir": str(models_dir),
        "elapsed_s": round(float(elapsed_s), 2),
        "environment": _collect_environment_info(dry_run=dry_run),
        "provenance": dict(provenance_report),
        "tasks": dict(tasks_payload),
        "summary": _summarize_payload(tasks_payload),
    }


def _validate_paired_block(block: Any, path: str, errors: list[str]) -> None:
    if not isinstance(block, Mapping):
        errors.append(f"{path} must be a mapping")
        return
    for metric_k, st in block.items():
        if not isinstance(st, Mapping):
            errors.append(f"{path}.{metric_k} must be a mapping")
            continue
        for req in ("n", "mean_a", "mean_b", "diff_mean", "ci_low", "ci_high", "p_value"):
            if req not in st:
                errors.append(f"{path}.{metric_k} missing {req!r}")
        if all(k in st for k in ("ci_low", "ci_high")):
            if not (float(st["ci_low"]) <= float(st["ci_high"]) + 1e-9):
                errors.append(f"{path}.{metric_k} has ci_low > ci_high")
        if "p_value" in st:
            pv = float(st["p_value"])
            if not (0.0 < pv <= 1.0):
                errors.append(f"{path}.{metric_k} invalid p_value={pv}")


def validate_sota_baselines_payload(payload: Mapping[str, Any]) -> list[str]:
    """Fail-closed schema and finite-JSON validator for `sota_baselines_v1.json`."""
    errors: list[str] = []
    for key in (
        "experiment_id",
        "schema_version",
        "dry_run",
        "data_provenance",
        "seed",
        "bootstrap_resamples",
        "tasks_requested",
        "elapsed_s",
        "environment",
        "provenance",
        "tasks",
        "summary",
    ):
        if key not in payload:
            errors.append(f"Missing top-level key {key!r}")

    if payload.get("experiment_id") != EXPERIMENT_ID:
        errors.append(f"Unexpected experiment_id {payload.get('experiment_id')!r}")
    if not isinstance(payload.get("dry_run"), bool):
        errors.append("dry_run must be a boolean")
    if payload.get("dry_run") and payload.get("data_provenance") == "live_measured_head_to_head":
        errors.append("dry_run=True payload must never claim live_measured_head_to_head provenance")

    # Strict finite JSON check (zero NaN/Inf)
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        errors.append(f"Strict JSON allow_nan=False check failed: {exc}")

    tasks = payload.get("tasks") or {}
    req_tasks = payload.get("tasks_requested") or []

    if "asr" in req_tasks:
        asr = tasks.get("asr")
        if not isinstance(asr, Mapping) or not isinstance(asr.get("splits"), Mapping):
            errors.append("tasks.asr missing splits mapping")
        else:
            for sp, rep in asr["splits"].items():
                models = rep.get("models") or {}
                for mk, rec in models.items():
                    if rec.get("status") in ("skipped", "error"):
                        continue
                    for fk in (
                        "n",
                        "cer_pct",
                        "wer_pct",
                        "exact_pct",
                        "cpu_1t_rtf",
                        "cpu_1t_ms_per_utt",
                        "streaming_chunk_ms",
                        "disk_mb",
                        "peak_rss_mb",
                        "param_millions",
                        "license",
                        "is_streaming",
                        "size_ratio_vs_shobdo",
                        "cpu_speedup_vs_shobdo",
                        "pareto_dominated_by_shobdo",
                    ):
                        if fk not in rec:
                            errors.append(f"asr.{sp}.{mk} missing field {fk!r}")
                    if mk != "shobdo_ear_v14_beam8":
                        _validate_paired_block(rec.get("paired_vs_shobdo_beam8"), f"asr.{sp}.{mk}.paired", errors)
                kn3_rec = rep.get("ear_kn3_lm")
                if isinstance(kn3_rec, Mapping) and kn3_rec.get("status") not in ("skipped", "error"):
                    for fk in (
                        "n",
                        "cer_pct",
                        "wer_pct",
                        "exact_pct",
                        "delta_cer_vs_beam8_pp",
                        "delta_wer_vs_beam8_pp",
                        "cpu_1t_rtf",
                        "cpu_1t_ms_per_utt",
                        "disk_mb",
                        "lm_artifact",
                    ):
                        if fk not in kn3_rec:
                            errors.append(f"asr.{sp}.ear_kn3_lm missing field {fk!r}")
                    _validate_paired_block(kn3_rec.get("paired_vs_shobdo_beam8"), f"asr.{sp}.ear_kn3_lm.paired", errors)

    if "snr" in req_tasks:
        snr = tasks.get("snr")
        if not isinstance(snr, Mapping) or not isinstance(snr.get("models"), Mapping):
            errors.append("tasks.snr missing models mapping")
        else:
            for mk, mrec in snr["models"].items():
                lvls = mrec.get("levels") or {}
                for expected_lvl in ("clean", "20db", "10db", "5db", "0db"):
                    if expected_lvl not in lvls:
                        errors.append(f"snr.{mk} missing level {expected_lvl!r}")
                        continue
                    lrec = lvls[expected_lvl]
                    if lrec.get("status") in ("skipped", "error"):
                        continue
                    for fk in ("n", "cer_pct", "wer_pct", "cer_degradation_pp", "wer_degradation_pp"):
                        if fk not in lrec:
                            errors.append(f"snr.{mk}.{expected_lvl} missing {fk!r}")

    if "ocr" in req_tasks:
        ocr = tasks.get("ocr")
        if not isinstance(ocr, Mapping) or not isinstance(ocr.get("splits"), Mapping):
            errors.append("tasks.ocr missing splits mapping")
        else:
            for sp, rep in ocr["splits"].items():
                models = rep.get("models") or {}
                for mk, rec in models.items():
                    if rec.get("status") in ("skipped", "error"):
                        continue
                    for fk in (
                        "n",
                        "cer_pct",
                        "wer_pct",
                        "cpu_1t_ms_per_line",
                        "page_10lines_ms",
                        "disk_mb",
                        "peak_rss_mb",
                        "size_ratio_vs_shobdo",
                        "cpu_speedup_vs_shobdo",
                        "pareto_dominated_by_shobdo",
                    ):
                        if fk not in rec:
                            errors.append(f"ocr.{sp}.{mk} missing field {fk!r}")
                    if mk != "shobdo_read_v21_int8":
                        _validate_paired_block(rec.get("paired_vs_shobdo_read"), f"ocr.{sp}.{mk}.paired", errors)

    if "tts" in req_tasks:
        tts = tasks.get("tts")
        if not isinstance(tts, Mapping) or not isinstance(tts.get("models"), Mapping):
            errors.append("tasks.tts missing models mapping")
        else:
            for mk, rec in tts["models"].items():
                if rec.get("status") in ("skipped", "error"):
                    continue
                for fk in (
                    "n",
                    "per_pct",
                    "cer_pct",
                    "wer_pct",
                    "cpu_1t_rtf",
                    "disk_mb",
                    "peak_rss_mb",
                    "size_ratio_vs_shobdo",
                    "cpu_speedup_vs_shobdo",
                    "pareto_dominated_by_shobdo",
                ):
                    if fk not in rec:
                        errors.append(f"tts.{mk} missing field {fk!r}")
                if mk != "shobdo_voice_v2_pro_int8":
                    _validate_paired_block(rec.get("paired_vs_shobdo_pro"), f"tts.{mk}.paired", errors)

    if "sense" in req_tasks:
        sense = tasks.get("sense")
        if not isinstance(sense, Mapping) or not isinstance(sense.get("splits"), Mapping):
            errors.append("tasks.sense missing splits mapping")
        else:
            for sp, rep in sense["splits"].items():
                models = rep.get("models") or {}
                for mk, rec in models.items():
                    if rec.get("status") in ("skipped", "error", "published_reference"):
                        continue
                    for fk in (
                        "n",
                        "cer_pct",
                        "wer_pct",
                        "cpu_1t_ms_per_sent",
                        "disk_mb",
                        "peak_rss_mb",
                        "size_ratio_vs_shobdo",
                        "cpu_speedup_vs_shobdo",
                        "pareto_dominated_by_shobdo",
                    ):
                        if fk not in rec:
                            errors.append(f"sense.{sp}.{mk} missing field {fk!r}")
                    if mk != "shobdo_sense_v2_int8":
                        _validate_paired_block(rec.get("paired_vs_shobdo_sense"), f"sense.{sp}.{mk}.paired", errors)

    return errors


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def _resolve_dry_run_out_dir(out_dir: Path) -> Path:
    """Create out_dir, falling back cleanly to a temp dir only when default Colab path is unwritable."""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir
    except PermissionError:
        if out_dir == DEFAULT_OUT_DIR:
            fallback = Path(tempfile.gettempdir()) / "shobdo_sota_baselines_dry_run"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Directory holding shipped Shobdo ONNX models (default: web/models)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for sota_baselines_v1.json (default: /content/shobdo/out)")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="Working directory for cached datasets and temp files")
    parser.add_argument("--tasks", type=str, default="asr,snr,ocr,tts", help="Comma-separated tasks to execute: asr,snr,ocr,tts[,sense]")
    parser.add_argument("--n-asr", type=int, default=DEFAULT_N_ASR, help="Utterances per ASR split (SUBAK.KO, IndicTTS, FLEURS-bn)")
    parser.add_argument("--n-snr", type=int, default=DEFAULT_N_SNR, help="SUBAK.KO test utterances for SNR noise sweep")
    parser.add_argument("--n-ocr", type=int, default=DEFAULT_N_OCR, help="Line images per OCR split (printed, wild, BN-HTRd)")
    parser.add_argument("--n-tts", type=int, default=DEFAULT_N_TTS, help="Matched Bengali test sentences for TTS Pareto eval")
    parser.add_argument("--n-sense", type=int, default=DEFAULT_N_SENSE, help="Matched sentences per Sense split when --include-sense-banglat5 is set")
    parser.add_argument("--ear-lm-path", type=Path, default=None, help="Optional explicit path to shobdo-ear-kn3-lm.json.gz (default: <models-dir>/shobdo-ear-kn3-lm.json.gz)")
    parser.add_argument("--ear-lm-weight", type=float, default=DEFAULT_EAR_KN3_LM_WEIGHT, help="KN3 LM weight for Ear Beam-8 N-best rescoring (default: 0.20)")
    parser.add_argument("--ear-word-bonus", type=float, default=DEFAULT_EAR_KN3_WORD_BONUS, help="KN3 LM word bonus for Ear Beam-8 N-best rescoring (default: 0.15)")
    parser.add_argument("--ear-char-backoff-weight", type=float, default=DEFAULT_EAR_KN3_CHAR_BACKOFF_WEIGHT, help="KN3 Char-4gram OOV backoff weight (default: 0.70)")
    parser.add_argument("--include-sense-banglat5", action="store_true", help="Include Task 5 live Shobdo Sense v2 INT8 (48.13 MB) vs clean-room Apache-2.0 google/flan-t5-small + published BanglaT5 (247M) reference")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed")
    parser.add_argument("--cpu-timing-n", type=int, default=DEFAULT_CPU_TIMING_N, help="Matched clips for 1T CPU RTF timing on heavy Transformer models")
    parser.add_argument("--cpu-timing-cap-s", type=float, default=DEFAULT_CPU_TIMING_CAP_S, help="Max 1T CPU timing seconds per heavy model/split (>=3 clips always timed)")
    parser.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES, help="Paired bootstrap & permutation resamples (default: 1000)")
    parser.add_argument("--dry-run", action="store_true", help="Zero network/GPU/torch/ort pure-stdlib schema & math validation run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    tasks = parse_tasks_arg(args.tasks)
    if args.include_sense_banglat5 and "sense" not in tasks:
        tasks.append("sense")
    include_sense = "sense" in tasks
    models_dir = resolve_models_dir(args.models_dir)
    out_dir = _resolve_dry_run_out_dir(args.out_dir) if args.dry_run else args.out_dir
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Always verify clean-room & eval_only provenance first (fail-closed)
    provenance_report = verify_sota_provenance(include_sense=include_sense)

    if args.dry_run:
        payload = run_dry_run_benchmark(
            models_dir,
            tasks,
            seed=args.seed,
            bootstrap_resamples=args.bootstrap_resamples,
            provenance_report=provenance_report,
            ear_lm_path=args.ear_lm_path,
            ear_lm_weight=args.ear_lm_weight,
            ear_word_bonus=args.ear_word_bonus,
            ear_char_backoff_weight=args.ear_char_backoff_weight,
        )
        payload["elapsed_s"] = round(time.time() - t0, 3)
        errs = validate_sota_baselines_payload(payload)
        if errs:
            raise RuntimeError(f"Dry-run schema validation failed: {errs}")
        out_path = write_strict_json(out_dir / "sota_baselines_v1.json", payload)
        print(
            f"[sota-bench] DRY-RUN OK in {payload['elapsed_s']}s | tasks={tasks} | "
            f"provenance_verified={provenance_report['verified_count']} | wrote {out_path}",
            flush=True,
        )
        return 0

    args.work_dir.mkdir(parents=True, exist_ok=True)
    _ensure_live_packages(tasks)

    tasks_payload: dict[str, Any] = {}
    asr_splits: dict[str, list[dict[str, Any]]] | None = None

    if "asr" in tasks or "snr" in tasks:
        need_n = max(int(args.n_asr) if "asr" in tasks else 0, int(args.n_snr) if "snr" in tasks else 0)
        asr_splits = _load_asr_splits(args.work_dir, n_per_split=need_n)

    if "asr" in tasks and asr_splits is not None:
        capped_asr = {k: v[: int(args.n_asr)] for k, v in asr_splits.items()}
        t1_out, _ = run_task_1_asr_pareto(
            models_dir,
            capped_asr,
            cpu_timing_n=args.cpu_timing_n,
            cpu_timing_cap_s=args.cpu_timing_cap_s,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
            ear_lm_path=args.ear_lm_path,
            ear_lm_weight=args.ear_lm_weight,
            ear_word_bonus=args.ear_word_bonus,
            ear_char_backoff_weight=args.ear_char_backoff_weight,
        )
        tasks_payload["asr"] = t1_out

    if "snr" in tasks and asr_splits is not None:
        tasks_payload["snr"] = run_task_2_snr_sweep(
            models_dir,
            asr_splits.get("subakko_bd_test") or [],
            n_snr=args.n_snr,
            noise_type="pink",
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )

    if asr_splits is not None:
        del asr_splits
        gc.collect()

    if "ocr" in tasks:
        tasks_payload["ocr"] = run_task_3_ocr_pareto(
            models_dir,
            args.work_dir,
            n_ocr=args.n_ocr,
            cpu_timing_n=args.cpu_timing_n,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )

    if "tts" in tasks:
        tasks_payload["tts"] = run_task_4_tts_pareto(
            models_dir,
            args.work_dir,
            n_tts=args.n_tts,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )

    if "sense" in tasks:
        tasks_payload["sense"] = run_task_5_sense_pareto(
            models_dir,
            args.work_dir,
            n_sense=args.n_sense,
            cpu_timing_n=args.cpu_timing_n,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )

    payload = build_sota_payload(
        dry_run=False,
        seed=args.seed,
        bootstrap_resamples=args.bootstrap_resamples,
        tasks_requested=tasks,
        models_dir=models_dir,
        provenance_report=provenance_report,
        tasks_payload=tasks_payload,
        elapsed_s=time.time() - t0,
    )
    errs = validate_sota_baselines_payload(payload)
    if errs:
        raise RuntimeError(f"sota_baselines_v1.json schema validation failed: {errs}")

    out_path = write_strict_json(out_dir / "sota_baselines_v1.json", payload)
    print(f"[sota-bench] LIVE BENCHMARK DONE in {payload['elapsed_s']}s | wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
