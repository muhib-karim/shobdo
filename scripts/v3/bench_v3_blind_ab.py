#!/usr/bin/env python3
"""Blind A/B comparison & telemetry report generator for Shobdo v3 (ASR, Mobile, Doc, TTS)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "v3"
DEFAULT_V3_TSV_PATH = REPO_ROOT / "autoresearch" / "v3_results.tsv"

HF_REPOS: dict[str, str] = {
    "asr": "muhib-karim/shobdo-v3-asr",
    "asr_mobile": "muhib-karim/shobdo-v3-asr-mobile",
    "doc": "muhib-karim/shobdo-v3-doc",
    "tts": "muhib-karim/shobdo-v3-tts",
}

ASR_SPLITS: tuple[tuple[str, str], ...] = (
    ("fleurs_bn_test", "FLEURS bn_in Test"),
    ("subakko_bd_test", "SUBAK.KO bn-BD Test"),
    ("subakko_noisy_5db", "SUBAK.KO Telephony 5 dB"),
    ("ben10_dialect_test", "Ben-10 Dialect Held-Out"),
    ("commonvoice_bn_test", "Common Voice 17 bn"),
)

EXPORT_MATRIX_SLOTS: tuple[tuple[str, str, str], ...] = (
    ("gguf_q4_k", "GGUF / GGML", "q4_k"),
    ("gguf_q5_0", "GGUF / GGML", "q5_0"),
    ("gguf_q8_0", "GGUF / GGML", "q8_0"),
    ("ct2_int8", "CTranslate2", "int8"),
    ("onnx_int8", "ONNX", "int8"),
)


def finite_float(val: Any) -> float | None:
    """Return a finite float or None for non-numeric, boolean, NaN, or Inf inputs."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def sanitize_finite(obj: Any, path: str = "root") -> Any:
    """Recursively validate that all float values are strictly finite for allow_nan=False JSON."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_finite(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite(v, f"{path}[{idx}]") for idx, v in enumerate(obj)]
    if hasattr(obj, "item"):
        return sanitize_finite(obj.item(), path)
    raise TypeError(f"Unsupported JSON value type at {path}: {type(obj).__name__}")


def assert_no_em_dashes(text: str, label: str = "output") -> str:
    """Verify generated text contains zero Unicode U+2014 em-dashes."""
    if "\u2014" in text:
        raise ValueError(f"Forbidden Unicode em-dash found in {label}")
    return text


def parse_int(val: Any, default: int = -1) -> int:
    """Parse integer step index safely, rejecting booleans."""
    if isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def parse_epoch(val: Any, default: float = -1.0) -> float:
    """Parse numeric, epoch_*, or mid-epoch eN_sM tags into sortable floats."""
    if isinstance(val, bool):
        return float(default)
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else float(default)
    if isinstance(val, str):
        s = val.strip()
        if s == "epoch_0_baseline":
            return 0.0
        m_mid = re.fullmatch(r"e(\d+)_s(\d+)", s, flags=re.IGNORECASE)
        if m_mid:
            e_num = int(m_mid.group(1))
            s_num = int(m_mid.group(2))
            if e_num >= 1:
                return float(e_num - 1) + min(0.999, max(0.001, s_num / 100000.0))
            return 0.001
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        if m:
            f = finite_float(m.group(0))
            return f if f is not None else float(default)
    return float(default)


def doc_composite_score(metrics: dict[str, Any] | None) -> float:
    """Compute Shobdo-Doc-v3 composite benchmark score in [0, 1] (higher is better)."""
    if not isinstance(metrics, dict):
        return 0.0
    rx = metrics.get("bd_prescription_test") or {}
    pt = metrics.get("porcha_table_test") or {}
    ht = metrics.get("bn_htrd_real_test") or {}
    brand_f1 = finite_float(rx.get("brand_f1")) or 0.0
    dosage_f1 = finite_float(rx.get("dosage_f1")) or 0.0
    cell_f1 = finite_float(pt.get("cell_f1")) or 0.0
    cer_val = finite_float(ht.get("cer_pct"))
    if cer_val is None:
        cer_val = 100.0
    return round(
        0.40 * brand_f1 + 0.25 * dosage_f1 + 0.25 * cell_f1 + 0.10 * max(0.0, 1.0 - cer_val / 100.0),
        4,
    )


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _round_opt(val: float | None, digits: int = 2) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _delta_opt(base_val: float | None, target_val: float | None, digits: int = 2) -> float | None:
    if base_val is None or target_val is None:
        return None
    diff = float(target_val) - float(base_val)
    return round(diff, digits) if math.isfinite(diff) else None


def parse_v3_results_tsv(tsv_path: Path) -> list[dict[str, Any]]:
    """Parse autoresearch/v3_results.tsv if present; returns [] when missing."""
    if not tsv_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for raw_row in reader:
            if not raw_row:
                continue
            cleaned: dict[str, Any] = {}
            for k, v in raw_row.items():
                if k is None:
                    continue
                key = str(k).strip()
                val_s = "" if v is None else str(v).strip()
                if key in ("budget_s", "primary_val", "size_mb", "onnx_mb", "step", "wer_pct", "cer_pct"):
                    num = finite_float(val_s)
                    cleaned[key] = num if num is not None else val_s
                else:
                    cleaned[key] = val_s
            if cleaned:
                rows.append(cleaned)
    return rows


def parse_asr_snapshot(
    payload: dict[str, Any] | None,
    *,
    track: str,
    default_base_model: str,
) -> dict[str, Any]:
    """Extract step-0 baseline, best, and latest checkpoint metrics from an ASR eval_metrics.json."""
    if not isinstance(payload, dict):
        return {
            "track": track,
            "repo_id": HF_REPOS.get(track, HF_REPOS["asr"]),
            "base_model": default_base_model,
            "has_data": False,
            "step0_step": None,
            "best_step": None,
            "latest_step": None,
            "step0_metrics": {},
            "best_metrics": {},
            "latest_metrics": {},
            "history_count": 0,
        }

    history = [h for h in (payload.get("history") or []) if isinstance(h, dict)]
    step0_ent = next((h for h in history if parse_int(h.get("step"), -1) == 0), None)
    trained = [h for h in history if parse_int(h.get("step"), 0) > 0 and isinstance(h.get("metrics"), dict)]
    latest_raw = payload.get("latest")
    latest_ent = (
        latest_raw
        if isinstance(latest_raw, dict) and isinstance(latest_raw.get("metrics"), dict)
        else (history[-1] if history else None)
    )
    if (
        isinstance(latest_ent, dict)
        and parse_int(latest_ent.get("step"), 0) > 0
        and latest_ent not in trained
    ):
        trained.append(latest_ent)

    def _mean_wer(metrics_obj: dict[str, Any]) -> float:
        vals = [
            finite_float((metrics_obj.get(sk) or {}).get("wer_pct"))
            for sk, _ in ASR_SPLITS
        ]
        finite_vals = [v for v in vals if v is not None]
        return sum(finite_vals) / len(finite_vals) if finite_vals else float("inf")

    best_ent = step0_ent or latest_ent
    if trained:
        def _asr_key(ent: dict[str, Any]) -> tuple[float, float, int]:
            m = ent.get("metrics") or {}
            fl_wer = finite_float((m.get("fleurs_bn_test") or {}).get("wer_pct"))
            score = fl_wer if fl_wer is not None else _mean_wer(m)
            fl_cer = finite_float((m.get("fleurs_bn_test") or {}).get("cer_pct"))
            return (
                score if math.isfinite(score) else float("inf"),
                fl_cer if fl_cer is not None else float("inf"),
                -parse_int(ent.get("step"), 0),
            )
        best_ent = min(trained, key=_asr_key)

    return {
        "track": track,
        "repo_id": HF_REPOS.get(track, HF_REPOS["asr"]),
        "base_model": str(payload.get("base_model") or default_base_model),
        "has_data": True,
        "step0_step": parse_int(step0_ent.get("step"), 0) if step0_ent else None,
        "best_step": parse_int(best_ent.get("step"), 0) if best_ent else None,
        "latest_step": parse_int(latest_ent.get("step"), parse_int(payload.get("step"), 0)) if latest_ent else None,
        "step0_metrics": (step0_ent or {}).get("metrics") or {},
        "best_metrics": (best_ent or {}).get("metrics") or {},
        "latest_metrics": (latest_ent or {}).get("metrics") or {},
        "history_count": len(history),
    }


def parse_doc_snapshot(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Extract step-0, best composite, and latest progression deltas for Shobdo-Doc-v3."""
    if not isinstance(payload, dict):
        return {
            "track": "doc",
            "repo_id": HF_REPOS["doc"],
            "base_model": "Qwen/Qwen3-VL-4B-Instruct",
            "has_data": False,
            "step0_step": None,
            "best_step": None,
            "latest_step": None,
            "composite_score": {"base": None, "best": None, "latest": None, "delta_best_vs_base": None},
            "splits": {},
        }

    history = [h for h in (payload.get("history") or []) if isinstance(h, dict)]
    step0_ent = next((h for h in history if parse_int(h.get("step"), -1) == 0), None)
    trained = [h for h in history if parse_int(h.get("step"), 0) > 0 and isinstance(h.get("metrics"), dict)]
    latest_raw = payload.get("latest")
    latest_ent = (
        latest_raw
        if isinstance(latest_raw, dict) and isinstance(latest_raw.get("metrics"), dict)
        else (history[-1] if history else None)
    )
    if (
        isinstance(latest_ent, dict)
        and parse_int(latest_ent.get("step"), 0) > 0
        and latest_ent not in trained
    ):
        trained.append(latest_ent)

    best_ent = step0_ent or latest_ent
    if trained:
        best_ent = max(
            trained,
            key=lambda ent: (
                doc_composite_score(ent.get("metrics") or {}),
                1 if ent.get("eval_only") else 0,
                parse_int(ent.get("step"), 0),
            ),
        )

    bm = (step0_ent or {}).get("metrics") or {}
    km = (best_ent or {}).get("metrics") or {}
    lm = (latest_ent or {}).get("metrics") or {}

    base_sc = doc_composite_score(bm) if bm else None
    best_sc = doc_composite_score(km) if km else None
    lat_sc = doc_composite_score(lm) if lm else None

    def _split_delta(split_key: str, fields: tuple[str, ...]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        b_sp = bm.get(split_key) or {}
        k_sp = km.get(split_key) or {}
        l_sp = lm.get(split_key) or {}
        for f in fields:
            digits = 4 if f.endswith("_f1") else 2
            bv = _round_opt(finite_float(b_sp.get(f)), digits)
            kv = _round_opt(finite_float(k_sp.get(f)), digits)
            lv = _round_opt(finite_float(l_sp.get(f)), digits)
            out[f] = {
                "base": bv,
                "best": kv,
                "latest": lv,
                "delta_best_vs_base": _delta_opt(bv, kv, digits),
            }
        return out

    return {
        "track": "doc",
        "repo_id": HF_REPOS["doc"],
        "base_model": str(payload.get("base_model") or "Qwen/Qwen3-VL-4B-Instruct"),
        "has_data": True,
        "step0_step": parse_int(step0_ent.get("step"), 0) if step0_ent else None,
        "best_step": parse_int(best_ent.get("step"), 0) if best_ent else None,
        "latest_step": parse_int(latest_ent.get("step"), parse_int(payload.get("step"), 0)) if latest_ent else None,
        "composite_score": {
            "base": base_sc,
            "best": best_sc,
            "latest": lat_sc,
            "delta_best_vs_base": _delta_opt(base_sc, best_sc, 4),
        },
        "splits": {
            "bn_htrd_real_test": _split_delta("bn_htrd_real_test", ("cer_pct", "wer_pct")),
            "porcha_table_test": _split_delta("porcha_table_test", ("cer_pct", "cell_f1")),
            "bd_prescription_test": _split_delta("bd_prescription_test", ("json_valid_pct", "brand_f1", "dosage_f1")),
        },
    }


def parse_tts_snapshot(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Extract epoch-0, best, and latest round-trip deltas for Shobdo-TTS-v3."""
    if not isinstance(payload, dict):
        return {
            "track": "tts",
            "repo_id": HF_REPOS["tts"],
            "base_model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "has_data": False,
            "epoch0": None,
            "best_epoch": None,
            "latest_epoch": None,
            "metrics": {},
        }

    history = [h for h in (payload.get("history") or []) if isinstance(h, dict)]
    ep0_ent = next((h for h in history if parse_epoch(h.get("epoch"), -1.0) == 0.0), None)
    trained = [h for h in history if parse_epoch(h.get("epoch"), 0.0) > 0.0 and isinstance(h.get("metrics"), dict)]
    latest_raw = payload.get("latest")
    latest_ent = (
        latest_raw
        if isinstance(latest_raw, dict) and isinstance(latest_raw.get("metrics"), dict)
        else (history[-1] if history else None)
    )
    if (
        isinstance(latest_ent, dict)
        and parse_epoch(latest_ent.get("epoch"), 0.0) > 0.0
        and latest_ent not in trained
    ):
        trained.append(latest_ent)

    best_ent = ep0_ent or latest_ent
    if trained:
        def _tts_key(ent: dict[str, Any]) -> tuple[float, float, float]:
            m = ent.get("metrics") or {}
            cer = finite_float(m.get("roundtrip_cer_pct"))
            wer = finite_float(m.get("roundtrip_wer_pct"))
            scer = finite_float(m.get("shobdo_asr_cer_pct"))
            return (
                cer if cer is not None else float("inf"),
                wer if wer is not None else float("inf"),
                scer if scer is not None else float("inf"),
            )
        best_ent = min(trained, key=_tts_key)

    bm = (ep0_ent or {}).get("metrics") or {}
    km = (best_ent or {}).get("metrics") or {}
    lm = (latest_ent or {}).get("metrics") or {}

    metrics_out: dict[str, Any] = {}
    for field in ("roundtrip_wer_pct", "roundtrip_cer_pct", "shobdo_asr_wer_pct", "shobdo_asr_cer_pct"):
        bv = _round_opt(finite_float(bm.get(field)), 2)
        kv = _round_opt(finite_float(km.get(field)), 2)
        lv = _round_opt(finite_float(lm.get(field)), 2)
        metrics_out[field] = {
            "base": bv,
            "best": kv,
            "latest": lv,
            "delta_best_vs_base_pp": _delta_opt(bv, kv, 2),
        }

    return {
        "track": "tts",
        "repo_id": HF_REPOS["tts"],
        "base_model": str(payload.get("base_model") or "Qwen/Qwen3-TTS-12Hz-0.6B-Base"),
        "has_data": True,
        "epoch0": str((ep0_ent or {}).get("sample_tag") or (ep0_ent or {}).get("epoch") or "epoch_0_baseline") if ep0_ent else None,
        "best_epoch": str((best_ent or {}).get("sample_tag") or (best_ent or {}).get("epoch") or payload.get("epoch") or "") if best_ent else None,
        "latest_epoch": str((latest_ent or {}).get("sample_tag") or (latest_ent or {}).get("epoch") or payload.get("epoch") or "") if latest_ent else None,
        "metrics": metrics_out,
    }


def _classify_slot(fmt_raw: str, quant_raw: str, rel_path: str) -> str | None:
    probe = f"{fmt_raw} {quant_raw} {rel_path}".lower()
    if "ctranslate2" in probe or "ct2" in probe or "faster-whisper" in probe:
        return "ct2_int8"
    if "onnx" in probe:
        return "onnx_int8"
    if "q4_k" in probe:
        return "gguf_q4_k"
    if "q5_0" in probe:
        return "gguf_q5_0"
    if "q8_0" in probe:
        return "gguf_q8_0"
    return None


def parse_offline_exports_snapshot(payload: dict[str, Any] | None, *, repo_id: str) -> dict[str, Any]:
    """Parse offline_exports.json into normalized GGUF/GGML, CTranslate2 INT8, and ONNX INT8 footprint rows."""
    slot_map: dict[str, dict[str, Any]] = {
        slot_id: {
            "slot": slot_id,
            "format": fmt,
            "quant": quant,
            "status": "pending",
            "rel_path": None,
            "mb": None,
            "bytes": None,
            "sha256_prefix": None,
            "url": f"https://huggingface.co/{repo_id}/tree/main",
        }
        for slot_id, fmt, quant in EXPORT_MATRIX_SLOTS
    }
    if not isinstance(payload, dict):
        return {
            "repo_id": repo_id,
            "has_manifest": False,
            "status": "pending",
            "artifact_count": 0,
            "total_mb": 0.0,
            "slots": list(slot_map.values()),
            "artifacts": [],
        }

    raw_items: list[dict[str, Any]] = []

    def _collect(node: Any, fmt_hint: str = "", quant_hint: str = "") -> None:
        if isinstance(node, list):
            for el in node:
                _collect(el, fmt_hint, quant_hint)
            return
        if not isinstance(node, dict):
            return
        if any(k in node for k in ("rel_path", "path_in_repo", "path", "filename", "file", "download_url", "url")):
            raw_items.append({"_fmt_hint": fmt_hint, "_quant_hint": quant_hint, **node})
            return
        for k, v in node.items():
            if k in ("schema_version", "dry_run", "hf_repo", "repo_id", "base_model", "mode", "prefix", "generated_at_utc", "verified_sample_wav", "onnx_status", "status"):
                continue
            nf = k if any(tok in k.lower() for tok in ("ggml", "gguf", "ct2", "ctranslate", "onnx")) else fmt_hint
            nq = k if any(tok in k.lower() for tok in ("q4", "q5", "q8", "int8", "f16", "fp16")) else quant_hint
            _collect(v, nf, nq)

    _collect(payload.get("artifacts") or payload.get("exports") or payload.get("files") or payload)

    artifacts: list[dict[str, Any]] = []
    for item in raw_items:
        if str(item.get("status") or "").strip().lower() in ("failed", "error", "skipped"):
            continue
        rel = str(item.get("rel_path") or item.get("path_in_repo") or item.get("path") or item.get("filename") or item.get("file") or "").strip().lstrip("./")
        fmt_raw = str(item.get("format") or item.get("kind") or item.get("_fmt_hint") or "")
        quant_raw = str(item.get("quant") or item.get("quantization") or item.get("_quant_hint") or "")
        size_b_f = finite_float(item.get("bytes") if item.get("bytes") is not None else item.get("size_bytes"))
        size_mb_f = finite_float(item.get("mb") if item.get("mb") is not None else item.get("size_mb"))
        if size_mb_f is None and size_b_f is not None:
            size_mb_f = size_b_f / (1024.0 * 1024.0)
        if size_b_f is None and size_mb_f is not None:
            size_b_f = size_mb_f * 1024.0 * 1024.0
        sha_full = str(item.get("sha256") or "").strip()
        sha_pref = sha_full[:12] if sha_full else None
        is_dir = bool(item.get("is_dir")) or (bool(rel) and "." not in Path(rel).name)
        url = str(item.get("download_url") or item.get("url") or "").strip()
        if not url:
            if rel:
                act = "tree" if is_dir else "resolve"
                url = f"https://huggingface.co/{repo_id}/{act}/main/{rel}"
            else:
                url = f"https://huggingface.co/{repo_id}/tree/main"
        slot_id = _classify_slot(fmt_raw, quant_raw, rel)
        rec = {
            "slot": slot_id or "other",
            "format": fmt_raw or "export",
            "quant": quant_raw or "standard",
            "rel_path": rel or None,
            "mb": _round_opt(size_mb_f, 2),
            "bytes": int(round(size_b_f)) if size_b_f is not None else None,
            "sha256_prefix": sha_pref,
            "url": url,
        }
        artifacts.append(rec)
        if slot_id and slot_id in slot_map:
            slot_map[slot_id] = {
                **slot_map[slot_id],
                "status": "live",
                "rel_path": rec["rel_path"],
                "mb": rec["mb"],
                "bytes": rec["bytes"],
                "sha256_prefix": sha_pref,
                "url": url,
            }

    total_mb = round(sum(a["mb"] for a in artifacts if a["mb"] is not None), 2)
    return {
        "repo_id": repo_id,
        "has_manifest": True,
        "status": "live" if artifacts else "pending",
        "artifact_count": len(artifacts),
        "total_mb": total_mb,
        "slots": list(slot_map.values()),
        "artifacts": artifacts,
    }


def build_dry_run_fixtures() -> dict[str, dict[str, Any]]:
    """Deterministic offline synthetic snapshot fixtures across all 4 v3 tracks and exports."""
    asr_base = {
        "fleurs_bn_test": {"wer_pct": 90.23, "cer_pct": 55.62, "n": 100},
        "subakko_bd_test": {"wer_pct": 95.45, "cer_pct": 60.68, "n": 100},
        "subakko_noisy_5db": {"wer_pct": 101.37, "cer_pct": 68.28, "n": 100},
        "ben10_dialect_test": {"wer_pct": 112.40, "cer_pct": 81.15, "n": 100},
        "commonvoice_bn_test": {"wer_pct": 88.90, "cer_pct": 44.80, "n": 100},
    }
    asr_flagship_best = {
        "fleurs_bn_test": {"wer_pct": 48.20, "cer_pct": 29.85, "n": 100},
        "subakko_bd_test": {"wer_pct": 47.90, "cer_pct": 33.40, "n": 100},
        "subakko_noisy_5db": {"wer_pct": 59.80, "cer_pct": 39.10, "n": 100},
        "ben10_dialect_test": {"wer_pct": 82.60, "cer_pct": 61.20, "n": 100},
        "commonvoice_bn_test": {"wer_pct": 41.30, "cer_pct": 13.40, "n": 100},
    }
    asr_mobile_base = {
        "fleurs_bn_test": {"wer_pct": 118.40, "cer_pct": 84.10, "n": 100},
        "subakko_bd_test": {"wer_pct": 121.60, "cer_pct": 86.50, "n": 100},
        "subakko_noisy_5db": {"wer_pct": 126.90, "cer_pct": 91.20, "n": 100},
        "ben10_dialect_test": {"wer_pct": 132.50, "cer_pct": 94.80, "n": 100},
        "commonvoice_bn_test": {"wer_pct": 115.20, "cer_pct": 78.30, "n": 100},
    }
    asr_mobile_best = {
        "fleurs_bn_test": {"wer_pct": 58.60, "cer_pct": 35.10, "n": 100},
        "subakko_bd_test": {"wer_pct": 56.40, "cer_pct": 38.20, "n": 100},
        "subakko_noisy_5db": {"wer_pct": 68.70, "cer_pct": 44.60, "n": 100},
        "ben10_dialect_test": {"wer_pct": 91.20, "cer_pct": 67.40, "n": 100},
        "commonvoice_bn_test": {"wer_pct": 51.80, "cer_pct": 17.90, "n": 100},
    }
    doc_base = {
        "bn_htrd_real_test": {"cer_pct": 79.65, "wer_pct": 98.27, "n": 15},
        "porcha_table_test": {"cer_pct": 46.98, "cell_f1": 0.1442, "n": 15},
        "bd_prescription_test": {"json_valid_pct": 40.0, "brand_f1": 0.3778, "dosage_f1": 0.1333, "n": 15},
    }
    doc_best = {
        "bn_htrd_real_test": {"cer_pct": 69.10, "wer_pct": 88.20, "n": 15},
        "porcha_table_test": {"cer_pct": 1.39, "cell_f1": 0.8750, "n": 15},
        "bd_prescription_test": {"json_valid_pct": 100.0, "brand_f1": 1.0, "dosage_f1": 0.9422, "n": 15},
    }
    tts_ep0 = {
        "roundtrip_wer_pct": 91.76,
        "roundtrip_cer_pct": 60.41,
        "shobdo_asr_wer_pct": 71.76,
        "shobdo_asr_cer_pct": 39.59,
        "n_samples": 6,
    }
    tts_best = {
        "roundtrip_wer_pct": 76.47,
        "roundtrip_cer_pct": 39.80,
        "shobdo_asr_wer_pct": 42.35,
        "shobdo_asr_cer_pct": 28.40,
        "n_samples": 6,
    }
    return {
        "asr": {
            "track": "asr",
            "base_model": "openai/whisper-large-v3-turbo",
            "step": 710,
            "latest": {"step": 710, "metrics": asr_flagship_best},
            "history": [
                {"step": 0, "metrics": asr_base},
                {"step": 710, "metrics": asr_flagship_best},
            ],
        },
        "asr_mobile": {
            "track": "asr_mobile",
            "training_mode": "full_finetune",
            "base_model": "openai/whisper-small",
            "step": 500,
            "latest": {"step": 500, "metrics": asr_mobile_best},
            "history": [
                {"step": 0, "metrics": asr_mobile_base},
                {"step": 500, "metrics": asr_mobile_best},
            ],
        },
        "doc": {
            "track": "doc",
            "base_model": "Qwen/Qwen3-VL-4B-Instruct",
            "step": 450,
            "latest": {"step": 450, "metrics": doc_best},
            "history": [
                {"step": 0, "metrics": doc_base},
                {"step": 450, "metrics": doc_best},
            ],
        },
        "tts": {
            "track": "tts",
            "base_model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "epoch": "epoch_2",
            "latest": {"epoch": 2, "sample_tag": "epoch_2", "metrics": tts_best},
            "history": [
                {"epoch": 0, "sample_tag": "epoch_0_baseline", "metrics": tts_ep0},
                {"epoch": 2, "sample_tag": "epoch_2", "metrics": tts_best},
            ],
        },
        "asr_mobile_offline": {
            "schema_version": 1,
            "dry_run": True,
            "hf_repo": HF_REPOS["asr_mobile"],
            "base_model": "openai/whisper-small",
            "artifacts": [
                {"rel_path": "gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin", "format": "ggml", "quant": "q4_k", "bytes": 157286400, "mb": 150.0, "sha256": "a1b2c3d4e5f60001"},
                {"rel_path": "gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin", "format": "ggml", "quant": "q5_0", "bytes": 188743680, "mb": 180.0, "sha256": "a1b2c3d4e5f60002"},
                {"rel_path": "gguf/ggml-shobdo-asr-v3-mobile-q8_0.bin", "format": "ggml", "quant": "q8_0", "bytes": 283115520, "mb": 270.0, "sha256": "a1b2c3d4e5f60003"},
                {"rel_path": "ct2-int8/model.bin", "format": "ctranslate2", "quant": "int8", "bytes": 262144000, "mb": 250.0, "sha256": "a1b2c3d4e5f60004"},
                {"rel_path": "onnx-int8/encoder_model_quantized.onnx", "format": "onnx", "quant": "int8", "bytes": 272629760, "mb": 260.0, "sha256": "a1b2c3d4e5f60005"},
            ],
        },
        "asr_offline": {
            "schema_version": 1,
            "dry_run": True,
            "hf_repo": HF_REPOS["asr"],
            "base_model": "openai/whisper-large-v3-turbo",
            "artifacts": [
                {"rel_path": "gguf/ggml-shobdo-asr-v3-q4_k.bin", "format": "ggml", "quant": "q4_k", "bytes": 503316480, "mb": 480.0, "sha256": "f0e1d2c3b4a50001"},
                {"rel_path": "gguf/ggml-shobdo-asr-v3-q5_0.bin", "format": "ggml", "quant": "q5_0", "bytes": 608174080, "mb": 580.0, "sha256": "f0e1d2c3b4a50002"},
                {"rel_path": "gguf/ggml-shobdo-asr-v3-q8_0.bin", "format": "ggml", "quant": "q8_0", "bytes": 922746880, "mb": 880.0, "sha256": "f0e1d2c3b4a50003"},
                {"rel_path": "ct2-int8/model.bin", "format": "ctranslate2", "quant": "int8", "bytes": 859832320, "mb": 820.0, "sha256": "f0e1d2c3b4a50004"},
                {"rel_path": "onnx-int8/encoder_model_quantized.onnx", "format": "onnx", "quant": "int8", "bytes": 943718400, "mb": 900.0, "sha256": "f0e1d2c3b4a50005"},
            ],
        },
    }


def fetch_hf_snapshots(results_dir: Path, *, refresh: bool = False) -> dict[str, str]:
    """Lazily import huggingface_hub and fetch eval_metrics.json + offline_exports.json from HF Hub."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --fetch-hf. Install it or run --dry-run."
        ) from exc

    targets: list[tuple[str, str, str, Path]] = [
        ("asr", HF_REPOS["asr"], "eval_metrics.json", results_dir / "asr" / "eval_metrics.json"),
        ("asr_offline", HF_REPOS["asr"], "offline_exports.json", results_dir / "asr" / "offline_exports.json"),
        ("asr_mobile", HF_REPOS["asr_mobile"], "eval_metrics.json", results_dir / "asr_mobile" / "eval_metrics.json"),
        ("asr_mobile_offline", HF_REPOS["asr_mobile"], "offline_exports.json", results_dir / "asr_mobile" / "offline_exports.json"),
        ("doc", HF_REPOS["doc"], "eval_metrics.json", results_dir / "doc" / "eval_metrics.json"),
        ("tts", HF_REPOS["tts"], "eval_metrics.json", results_dir / "tts" / "eval_metrics.json"),
    ]
    sources: dict[str, str] = {}
    for key, repo_id, remote_name, local_path in targets:
        if local_path.is_file() and not refresh:
            sources[key] = "local_file"
            continue
        try:
            dl = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=remote_name,
                    repo_type="model",
                    force_download=bool(refresh),
                )
            )
            parsed = json.loads(dl.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object in {repo_id}/{remote_name}")
            local_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dl, local_path)
            sources[key] = "hf_hub"
        except Exception as exc:
            sources[key] = f"pending ({type(exc).__name__})"
    return sources


def build_blind_ab_report(
    snapshots: dict[str, dict[str, Any] | None],
    *,
    tsv_rows: list[dict[str, Any]] | None = None,
    sources: dict[str, str] | None = None,
    mode: str = "dry_run",
) -> dict[str, Any]:
    """Build strict finite blind A/B comparison tables and summaries across all v3 tracks."""
    asr_sum = parse_asr_snapshot(
        snapshots.get("asr"),
        track="asr",
        default_base_model="openai/whisper-large-v3-turbo",
    )
    mob_sum = parse_asr_snapshot(
        snapshots.get("asr_mobile"),
        track="asr_mobile",
        default_base_model="openai/whisper-small",
    )
    doc_sum = parse_doc_snapshot(snapshots.get("doc"))
    tts_sum = parse_tts_snapshot(snapshots.get("tts"))
    mob_exp = parse_offline_exports_snapshot(
        snapshots.get("asr_mobile_offline"),
        repo_id=HF_REPOS["asr_mobile"],
    )
    flag_exp = parse_offline_exports_snapshot(
        snapshots.get("asr_offline"),
        repo_id=HF_REPOS["asr"],
    )

    ab_rows: list[dict[str, Any]] = []
    macro_buckets: dict[str, list[float]] = {
        "base_flagship_wer": [],
        "base_flagship_cer": [],
        "base_mobile_wer": [],
        "base_mobile_cer": [],
        "mobile_wer": [],
        "mobile_cer": [],
        "flagship_wer": [],
        "flagship_cer": [],
    }

    for split_key, split_label in ASR_SPLITS:
        bf = (asr_sum["step0_metrics"].get(split_key) or {})
        bm = (mob_sum["step0_metrics"].get(split_key) or {})
        mk = (mob_sum["best_metrics"].get(split_key) or {})
        fk = (asr_sum["best_metrics"].get(split_key) or {})

        bf_w = _round_opt(finite_float(bf.get("wer_pct")))
        bf_c = _round_opt(finite_float(bf.get("cer_pct")))
        bm_w = _round_opt(finite_float(bm.get("wer_pct")))
        bm_c = _round_opt(finite_float(bm.get("cer_pct")))
        mk_w = _round_opt(finite_float(mk.get("wer_pct")))
        mk_c = _round_opt(finite_float(mk.get("cer_pct")))
        fk_w = _round_opt(finite_float(fk.get("wer_pct")))
        fk_c = _round_opt(finite_float(fk.get("cer_pct")))

        for k, v in (
            ("base_flagship_wer", bf_w),
            ("base_flagship_cer", bf_c),
            ("base_mobile_wer", bm_w),
            ("base_mobile_cer", bm_c),
            ("mobile_wer", mk_w),
            ("mobile_cer", mk_c),
            ("flagship_wer", fk_w),
            ("flagship_cer", fk_c),
        ):
            if v is not None:
                macro_buckets[k].append(v)

        cand_scores: list[tuple[float, str]] = []
        ref_base = bf_w if bf_w is not None else bm_w
        if ref_base is not None:
            cand_scores.append((ref_base, "Base Whisper (step=0)"))
        if mk_w is not None:
            cand_scores.append((mk_w, "Shobdo-ASR-v3-Mobile"))
        if fk_w is not None:
            cand_scores.append((fk_w, "Shobdo-ASR-v3 Flagship"))
        winner = min(cand_scores, key=lambda pair: pair[0])[1] if cand_scores else "pending"

        ab_rows.append({
            "split": split_key,
            "label": split_label,
            "base_flagship_wer_pct": bf_w,
            "base_flagship_cer_pct": bf_c,
            "base_mobile_wer_pct": bm_w,
            "base_mobile_cer_pct": bm_c,
            "mobile_wer_pct": mk_w,
            "mobile_cer_pct": mk_c,
            "mobile_best_step": mob_sum["best_step"],
            "flagship_wer_pct": fk_w,
            "flagship_cer_pct": fk_c,
            "flagship_best_step": asr_sum["best_step"],
            "mobile_vs_mobile_base_wer_pp": _delta_opt(bm_w, mk_w),
            "mobile_vs_turbo_base_wer_pp": _delta_opt(bf_w, mk_w),
            "flagship_vs_base_wer_pp": _delta_opt(bf_w, fk_w),
            "flagship_vs_mobile_wer_pp": _delta_opt(mk_w, fk_w),
            "winner": winner,
        })

    def _mean_or_none(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 2) if vals else None

    macro = {
        "base_flagship_wer_pct": _mean_or_none(macro_buckets["base_flagship_wer"]),
        "base_flagship_cer_pct": _mean_or_none(macro_buckets["base_flagship_cer"]),
        "base_mobile_wer_pct": _mean_or_none(macro_buckets["base_mobile_wer"]),
        "base_mobile_cer_pct": _mean_or_none(macro_buckets["base_mobile_cer"]),
        "mobile_wer_pct": _mean_or_none(macro_buckets["mobile_wer"]),
        "mobile_cer_pct": _mean_or_none(macro_buckets["mobile_cer"]),
        "flagship_wer_pct": _mean_or_none(macro_buckets["flagship_wer"]),
        "flagship_cer_pct": _mean_or_none(macro_buckets["flagship_cer"]),
    }
    macro["mobile_vs_mobile_base_wer_pp"] = _delta_opt(macro["base_mobile_wer_pct"], macro["mobile_wer_pct"])
    macro["mobile_vs_turbo_base_wer_pp"] = _delta_opt(macro["base_flagship_wer_pct"], macro["mobile_wer_pct"])
    macro["flagship_vs_base_wer_pp"] = _delta_opt(macro["base_flagship_wer_pct"], macro["flagship_wer_pct"])
    macro["flagship_vs_mobile_wer_pp"] = _delta_opt(macro["mobile_wer_pct"], macro["flagship_wer_pct"])

    rows_list = list(tsv_rows or [])
    tsv_tracks = sorted({str(r.get("track") or "") for r in rows_list if r.get("track")})

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "sources": dict(sources or {}),
        "hf_repos": dict(HF_REPOS),
        "asr_blind_ab": {
            "splits": ab_rows,
            "macro_mean": macro,
            "tracks": {
                "asr": asr_sum,
                "asr_mobile": mob_sum,
            },
        },
        "doc_progression": doc_sum,
        "tts_progression": tts_sum,
        "mobile_offline_footprint": {
            "asr_mobile": mob_exp,
            "asr": flag_exp,
        },
        "autoresearch_v3_tsv": {
            "row_count": len(rows_list),
            "tracks": tsv_tracks,
            "rows": rows_list[-20:],
        },
    }
    return sanitize_finite(report)


def _fmt(val: float | None, suffix: str = "", digits: int = 2, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "pending"
    if signed:
        sign = "+" if val > 0 else ""
        return f"{sign}{val:.{digits}f}{suffix}"
    return f"{val:.{digits}f}{suffix}"


def _fmt_pair(w: float | None, c: float | None) -> str:
    if w is None and c is None:
        return "pending"
    return f"{_fmt(w, '%')} / {_fmt(c, '%')}"


def render_blind_ab_markdown(report: dict[str, Any]) -> str:
    """Render strict Markdown comparison tables for ASR Blind A/B, Doc, TTS, and Mobile Footprint."""
    ab = report["asr_blind_ab"]
    macro = ab["macro_mean"]
    doc = report["doc_progression"]
    tts = report["tts_progression"]
    foot = report["mobile_offline_footprint"]
    tsv = report["autoresearch_v3_tsv"]

    lines: list[str] = [
        "# Shobdo v3 Blind A/B Comparison & Telemetry Report",
        "",
        f"> **Mode:** `{report['mode']}` | **Generated (UTC):** `{report['generated_at_utc']}` | **Strict Finite JSON:** `allow_nan=False`",
        "",
        "## 1. ASR Blind A/B Comparison (Base Whisper step=0 vs Shobdo-ASR-v3-Mobile vs Shobdo-ASR-v3 Flagship)",
        "",
        "| Split | Base Turbo (`step=0`) WER / CER | Base Small (`step=0`) WER / CER | Shobdo-ASR-v3-Mobile (`whisper-small` FT) WER / CER | Shobdo-ASR-v3 Flagship (`whisper-large-v3-turbo`) WER / CER | Flagship vs Base | Flagship vs Mobile | Winner |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for row in ab["splits"]:
        lines.append(
            f"| `{row['split']}` ({row['label']}) | "
            f"{_fmt_pair(row['base_flagship_wer_pct'], row['base_flagship_cer_pct'])} | "
            f"{_fmt_pair(row['base_mobile_wer_pct'], row['base_mobile_cer_pct'])} | "
            f"{_fmt_pair(row['mobile_wer_pct'], row['mobile_cer_pct'])} | "
            f"{_fmt_pair(row['flagship_wer_pct'], row['flagship_cer_pct'])} | "
            f"{_fmt(row['flagship_vs_base_wer_pp'], ' pp', 2, True)} | "
            f"{_fmt(row['flagship_vs_mobile_wer_pp'], ' pp', 2, True)} | "
            f"{row['winner']} |"
        )
    lines.append(
        f"| **Macro Mean (Available Splits)** | "
        f"{_fmt_pair(macro['base_flagship_wer_pct'], macro['base_flagship_cer_pct'])} | "
        f"{_fmt_pair(macro['base_mobile_wer_pct'], macro['base_mobile_cer_pct'])} | "
        f"{_fmt_pair(macro['mobile_wer_pct'], macro['mobile_cer_pct'])} | "
        f"{_fmt_pair(macro['flagship_wer_pct'], macro['flagship_cer_pct'])} | "
        f"{_fmt(macro['flagship_vs_base_wer_pp'], ' pp', 2, True)} | "
        f"{_fmt(macro['flagship_vs_mobile_wer_pp'], ' pp', 2, True)} | "
        f"Flagship vs Mobile |"
    )

    doc_sc = doc["composite_score"]
    doc_splits = doc["splits"]
    ht = doc_splits.get("bn_htrd_real_test") or {}
    pt = doc_splits.get("porcha_table_test") or {}
    rx = doc_splits.get("bd_prescription_test") or {}

    lines.extend([
        "",
        "## 2. Shobdo-Doc-v3 Progression Deltas (`muhib-karim/shobdo-v3-doc`)",
        "",
        "| Metric | Step-0 Base | Best Checkpoint | Latest Checkpoint | Delta (Best vs Base) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Composite Score (`doc_composite_score`) | {_fmt(doc_sc.get('base'), '', 4)} | {_fmt(doc_sc.get('best'), '', 4)} | {_fmt(doc_sc.get('latest'), '', 4)} | {_fmt(doc_sc.get('delta_best_vs_base'), '', 4, True)} |",
        f"| `bn_htrd_real_test` CER | {_fmt((ht.get('cer_pct') or {}).get('base'), '%')} | {_fmt((ht.get('cer_pct') or {}).get('best'), '%')} | {_fmt((ht.get('cer_pct') or {}).get('latest'), '%')} | {_fmt((ht.get('cer_pct') or {}).get('delta_best_vs_base'), ' pp', 2, True)} |",
        f"| `porcha_table_test` Cell F1 | {_fmt((pt.get('cell_f1') or {}).get('base'), '', 4)} | {_fmt((pt.get('cell_f1') or {}).get('best'), '', 4)} | {_fmt((pt.get('cell_f1') or {}).get('latest'), '', 4)} | {_fmt((pt.get('cell_f1') or {}).get('delta_best_vs_base'), '', 4, True)} |",
        f"| `bd_prescription_test` JSON Valid % | {_fmt((rx.get('json_valid_pct') or {}).get('base'), '%')} | {_fmt((rx.get('json_valid_pct') or {}).get('best'), '%')} | {_fmt((rx.get('json_valid_pct') or {}).get('latest'), '%')} | {_fmt((rx.get('json_valid_pct') or {}).get('delta_best_vs_base'), ' pp', 2, True)} |",
        f"| `bd_prescription_test` Brand F1 | {_fmt((rx.get('brand_f1') or {}).get('base'), '', 4)} | {_fmt((rx.get('brand_f1') or {}).get('best'), '', 4)} | {_fmt((rx.get('brand_f1') or {}).get('latest'), '', 4)} | {_fmt((rx.get('brand_f1') or {}).get('delta_best_vs_base'), '', 4, True)} |",
        f"| `bd_prescription_test` Dosage F1 | {_fmt((rx.get('dosage_f1') or {}).get('base'), '', 4)} | {_fmt((rx.get('dosage_f1') or {}).get('best'), '', 4)} | {_fmt((rx.get('dosage_f1') or {}).get('latest'), '', 4)} | {_fmt((rx.get('dosage_f1') or {}).get('delta_best_vs_base'), '', 4, True)} |",
        "",
        "## 3. Shobdo-TTS-v3 Progression Deltas (`muhib-karim/shobdo-v3-tts`)",
        "",
        "| Evaluator Metric | Epoch-0 Base | Best Checkpoint | Latest Checkpoint | Delta (Best vs Base) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    tts_m = tts["metrics"]
    for key, label in (
        ("roundtrip_wer_pct", "Whisper Round-Trip WER"),
        ("roundtrip_cer_pct", "Whisper Round-Trip CER"),
        ("shobdo_asr_wer_pct", "Shobdo-ASR Round-Trip WER"),
        ("shobdo_asr_cer_pct", "Shobdo-ASR Round-Trip CER"),
    ):
        row = tts_m.get(key) or {}
        lines.append(
            f"| {label} | {_fmt(row.get('base'), '%')} | {_fmt(row.get('best'), '%')} | "
            f"{_fmt(row.get('latest'), '%')} | {_fmt(row.get('delta_best_vs_base_pp'), ' pp', 2, True)} |"
        )

    lines.extend([
        "",
        "## 4. Mobile & Desktop Offline Export Footprint Summary (GGUF/GGML, CTranslate2 INT8, ONNX INT8)",
        "",
        "| Model Repo | Slot / Format | Quant | Status | Size (MB) | SHA-256 Prefix | Path |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ])
    for repo_key in ("asr_mobile", "asr"):
        f_obj = foot[repo_key]
        for slot in f_obj["slots"]:
            mb_s = _fmt(slot.get("mb"), " MB", 1) if slot.get("mb") is not None else "pending"
            sha_s = f"`{slot['sha256_prefix']}`" if slot.get("sha256_prefix") else "pending"
            path_s = f"`{slot['rel_path']}`" if slot.get("rel_path") else "pending"
            lines.append(
                f"| `{f_obj['repo_id']}` | {slot['format']} | `{slot['quant']}` | {slot['status']} | {mb_s} | {sha_s} | {path_s} |"
            )

    lines.extend([
        "",
        "## 5. Autoresearch v3 Ledger (`autoresearch/v3_results.tsv`)",
        "",
        f"- Rows parsed: `{tsv['row_count']}` (tracks: {', '.join(tsv['tracks']) if tsv['tracks'] else 'none'})",
        "",
    ])
    return assert_no_em_dashes("\n".join(lines), "blind_ab_markdown")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Run offline using local JSONs and synthetic snapshot fixtures (zero network calls)")
    p.add_argument("--fetch-hf", action="store_true", help="Fetch live eval_metrics.json and offline_exports.json from Hugging Face Hub")
    p.add_argument("--refresh-hf", action="store_true", help="Force re-download from Hugging Face Hub even if cached locally")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help=f"Local results/v3 directory (default: {DEFAULT_RESULTS_DIR})")
    p.add_argument("--tsv-path", type=Path, default=DEFAULT_V3_TSV_PATH, help=f"Optional autoresearch v3 TSV path (default: {DEFAULT_V3_TSV_PATH})")
    p.add_argument("--out-json", type=Path, default=None, help="Optional output path for strict allow_nan=False JSON report")
    p.add_argument("--out-md", type=Path, default=None, help="Optional output path for Markdown comparison tables")
    p.add_argument("--json", action="store_true", help="Emit strict JSON report to stdout")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results_dir = args.results_dir if args.results_dir.is_absolute() else (REPO_ROOT / args.results_dir)
    tsv_path = args.tsv_path if args.tsv_path.is_absolute() else (REPO_ROOT / args.tsv_path)

    sources: dict[str, str] = {}
    if (args.fetch_hf or args.refresh_hf) and not args.dry_run:
        sources.update(fetch_hf_snapshots(results_dir, refresh=bool(args.refresh_hf)))

    file_map: dict[str, Path] = {
        "asr": results_dir / "asr" / "eval_metrics.json",
        "asr_mobile": results_dir / "asr_mobile" / "eval_metrics.json",
        "doc": results_dir / "doc" / "eval_metrics.json",
        "tts": results_dir / "tts" / "eval_metrics.json",
        "asr_offline": results_dir / "asr" / "offline_exports.json",
        "asr_mobile_offline": results_dir / "asr_mobile" / "offline_exports.json",
    }

    fixtures = build_dry_run_fixtures() if args.dry_run else {}
    snapshots: dict[str, dict[str, Any] | None] = {}
    for key, path in file_map.items():
        local_obj = _read_json_safe(path)
        if local_obj is not None:
            snapshots[key] = local_obj
            sources.setdefault(key, "local_file")
        elif args.dry_run:
            snapshots[key] = fixtures[key]
            sources[key] = "synthetic_dry_run"
        else:
            snapshots[key] = None
            sources.setdefault(key, "pending")

    tsv_rows = parse_v3_results_tsv(tsv_path)
    mode = "dry_run" if args.dry_run else ("fetch_hf" if (args.fetch_hf or args.refresh_hf) else "local")
    report = build_blind_ab_report(snapshots, tsv_rows=tsv_rows, sources=sources, mode=mode)
    md_text = render_blind_ab_markdown(report)
    json_text = assert_no_em_dashes(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        "blind_ab_json",
    )

    if args.out_json is not None:
        out_json = args.out_json if args.out_json.is_absolute() else (REPO_ROOT / args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json_text, encoding="utf-8")

    if args.out_md is not None:
        out_md = args.out_md if args.out_md.is_absolute() else (REPO_ROOT / args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")

    print(json_text if args.json else md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
