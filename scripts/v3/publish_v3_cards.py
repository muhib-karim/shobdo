#!/usr/bin/env python3
"""Generate and optionally publish Hugging Face Model Cards and docs/SHOBDO_V3_ROADMAP.md from real v3 metrics."""

from __future__ import annotations

import argparse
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
DEFAULT_CARDS_DIR = Path("/tmp/shobdo_v3_cards")
DEFAULT_ROADMAP_PATH = REPO_ROOT / "docs" / "SHOBDO_V3_ROADMAP.md"

HF_REPOS: dict[str, str] = {
    "asr": "muhib-karim/shobdo-v3-asr",
    "doc": "muhib-karim/shobdo-v3-doc",
    "tts": "muhib-karim/shobdo-v3-tts",
}
HF_SPACE_URL = "https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio"
V3_VERSION = "3.0.0-alpha.1"

_ASR_CORE_SPLITS: tuple[tuple[str, str], ...] = (
    ("fleurs_bn_test", "FLEURS `bn_in` Test (Zero-Shot)"),
    ("subakko_bd_test", "SUBAK.KO `bn-BD` Test"),
    ("subakko_noisy_5db", "SUBAK.KO Telephony 5 dB SNR"),
)
_ASR_OPTIONAL_SPLITS: tuple[tuple[str, str], ...] = (
    ("ben10_dialect_test", "Ben-10 Regional BD Dialect Held-Out"),
    ("commonvoice_bn_test", "Common Voice 17 `bn` Held-Out"),
)
_TTS_DEFAULT_PROMPT_LABELS: tuple[str, ...] = (
    "Standard Bangla prose",
    "Dhaka weather forecast",
    "bKash security notice",
    "BDT currency & date normalization",
    "Bangla prescription dosage schedule",
    "Sylhet & Chattogram dialect text",
)


def _asr_active_splits(sources: tuple[dict[str, Any], ...]) -> list[tuple[str, str]]:
    splits = list(_ASR_CORE_SPLITS)
    for key, label in _ASR_OPTIONAL_SPLITS:
        if any(isinstance(src.get(key), dict) for src in sources if isinstance(src, dict)):
            splits.append((key, label))
    return splits


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if math.isfinite(f):
            return f
    return None


def _has_finite_metric(sources: tuple[dict[str, Any], ...], keys: tuple[str, ...]) -> bool:
    for src in sources:
        if not isinstance(src, dict):
            continue
        for k in keys:
            if _finite_float(src.get(k)) is not None:
                return True
    return False


def _strip_em_dashes(text: str) -> str:
    return text.replace("\u2014", " - ")


def _assert_no_em_dashes(text: str, label: str) -> str:
    cleaned = _strip_em_dashes(text)
    if "\u2014" in cleaned:
        raise ValueError(f"Unicode em-dash detected in {label}")
    return cleaned


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:
        print(f"[publish-v3] Warning: unreadable JSON at {path}: {exc}", file=sys.stderr)
        return None


def _fmt_num(val: Any, suffix: str = "", digits: int | None = None) -> str:
    if val is None or isinstance(val, bool):
        return "pending"
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            return "pending"
        if digits is not None:
            return f"{f:.{digits}f}{suffix}"
        if isinstance(val, int):
            return f"{val}{suffix}"
        return f"{f:g}{suffix}"
    s = str(val).strip()
    return f"{s}{suffix}" if s else "pending"


def _fmt_pair(
    a: Any,
    b: Any,
    suffix_a: str = "%",
    suffix_b: str = "%",
    digits: int = 2,
    digits_b: int | None = None,
) -> str:
    fa = _fmt_num(a, suffix_a, digits=digits)
    fb = _fmt_num(b, suffix_b, digits=(digits if digits_b is None else digits_b))
    if fa == "pending" and fb == "pending":
        return "pending"
    return f"{fa} / {fb}"


def _fmt_delta(base_val: Any, best_val: Any, suffix: str = "", digits: int = 2) -> str:
    b = _finite_float(base_val)
    k = _finite_float(best_val)
    if b is None or k is None:
        return "pending"
    diff = k - b
    tol = 0.5 * (10.0 ** (-digits)) if digits > 0 else 0.5
    if abs(diff) < tol:
        return f"{0.0:.{digits}f}{suffix}"
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.{digits}f}{suffix}"


def _fmt_delta_pair(
    base_a: Any,
    base_b: Any,
    best_a: Any,
    best_b: Any,
    suffix_a: str = " pp",
    suffix_b: str = " pp",
    digits_a: int = 2,
    digits_b: int = 2,
) -> str:
    da = _fmt_delta(base_a, best_a, suffix=suffix_a, digits=digits_a)
    db = _fmt_delta(base_b, best_b, suffix=suffix_b, digits=digits_b)
    if da == "pending" and db == "pending":
        return "pending"
    return f"{da} / {db}"


def _fetch_from_hf(results_dir: Path, *, refresh: bool = False) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --fetch-hf. Install it or run with /tmp/shobdo_eval_venv/bin/python."
        ) from exc

    targets: list[tuple[str, str, Path]] = [
        (HF_REPOS["asr"], "eval_metrics.json", results_dir / "asr" / "eval_metrics.json"),
        (HF_REPOS["doc"], "eval_metrics.json", results_dir / "doc" / "eval_metrics.json"),
        (HF_REPOS["tts"], "eval_metrics.json", results_dir / "tts" / "eval_metrics.json"),
        (HF_REPOS["asr"], "baselines_v3.json", results_dir / "baselines" / "eval_metrics.json"),
    ]
    for repo_id, remote_name, local_path in targets:
        if local_path.is_file() and not refresh:
            print(f"[publish-v3] Using existing {local_path}", flush=True)
            continue
        try:
            dl_path = Path(hf_hub_download(repo_id=repo_id, filename=remote_name, repo_type="model", force_download=bool(refresh)))
            payload = json.loads(dl_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Downloaded JSON root is not an object")
            local_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dl_path, local_path)
            print(f"[publish-v3] Fetched {repo_id}/{remote_name} -> {local_path}", flush=True)
        except Exception as exc:
            print(f"[publish-v3] HF fetch skipped for {repo_id}/{remote_name}: {exc}", flush=True)


def _list_tts_hf_samples(fetch_hf: bool) -> list[str]:
    if not fetch_hf:
        return []
    try:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(HF_REPOS["tts"], repo_type="model")
        return sorted(f for f in files if f.endswith(".wav") and (f.startswith("samples/") or "/samples/" in f))
    except Exception:
        return []


def _parse_int(val: Any, default: int = -1) -> int:
    if isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _parse_epoch(val: Any, default: int = -1) -> int:
    parsed = _parse_int(val, default=default)
    if parsed != default:
        return parsed
    if isinstance(val, str):
        m = re.search(r"-?\d+", val)
        if m:
            try:
                return int(m.group(0))
            except ValueError:
                return default
    return default


def _doc_composite_score(metrics: dict[str, Any]) -> float:
    """Compute composite Doc VLM validation score (higher is better, bounded in [0, 1])."""
    if not isinstance(metrics, dict):
        return 0.0
    rx = metrics.get("bd_prescription_test") or {}
    pt = metrics.get("porcha_table_test") or {}
    ht = metrics.get("bn_htrd_real_test") or {}
    brand_f1 = _finite_float(rx.get("brand_f1")) or 0.0
    dosage_f1 = _finite_float(rx.get("dosage_f1")) or 0.0
    cell_f1 = _finite_float(pt.get("cell_f1")) or 0.0
    cer_val = _finite_float(ht.get("cer_pct"))
    if cer_val is None:
        cer_val = 100.0
    return (
        0.40 * brand_f1
        + 0.25 * dosage_f1
        + 0.25 * cell_f1
        + 0.10 * max(0.0, 1.0 - cer_val / 100.0)
    )


def _merge_baseline_metrics(ext_metrics: Any, step0_entry: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if isinstance(ext_metrics, dict):
        merged.update(ext_metrics)
    if step0_entry and isinstance(step0_entry.get("metrics"), dict):
        merged.update(step0_entry["metrics"])
    return merged


def _extract_asr_summary(asr_data: dict[str, Any] | None, baselines_data: dict[str, Any] | None) -> dict[str, Any]:
    base_model = str((asr_data or {}).get("base_model") or "openai/whisper-large-v3-turbo")
    history = [h for h in ((asr_data or {}).get("history") or []) if isinstance(h, dict)]
    step0_entry = next((h for h in history if _parse_int(h.get("step"), -1) == 0), None)
    trained_entries = [h for h in history if _parse_int(h.get("step"), 0) > 0]

    latest_raw = (asr_data or {}).get("latest")
    latest_entry = (
        latest_raw
        if isinstance(latest_raw, dict) and _parse_int(latest_raw.get("step"), 0) > 0
        else (trained_entries[-1] if trained_entries else None)
    )

    best_candidates = list(trained_entries)
    if not best_candidates and latest_entry is not None:
        best_candidates = [latest_entry]

    best_entry = None
    if best_candidates:
        def _asr_best_key(ent: dict[str, Any]) -> tuple[float, float, int]:
            fl = (ent.get("metrics") or {}).get("fleurs_bn_test") or {}
            wer = _finite_float(fl.get("wer_pct"))
            cer = _finite_float(fl.get("cer_pct"))
            return (
                wer if wer is not None else float("inf"),
                cer if cer is not None else float("inf"),
                -_parse_int(ent.get("step"), 0),
            )
        best_entry = min(best_candidates, key=_asr_best_key)

    asr_baselines = (baselines_data or {}).get("asr") or {}
    baseline_metrics = _merge_baseline_metrics((asr_baselines.get(base_model) or {}).get("metrics"), step0_entry)

    return {
        "has_data": bool(asr_data),
        "base_model": base_model,
        "lora_r": (asr_data or {}).get("lora_r"),
        "hf_subdir": str((asr_data or {}).get("hf_subdir") or "").strip("/"),
        "step": (asr_data or {}).get("step"),
        "best_fleurs_wer_pct": (asr_data or {}).get("best_fleurs_wer_pct"),
        "baseline_metrics": baseline_metrics,
        "latest_entry": latest_entry,
        "best_entry": best_entry,
        "history": history,
        "external_baselines": asr_baselines,
    }


def _extract_doc_summary(doc_data: dict[str, Any] | None, baselines_data: dict[str, Any] | None) -> dict[str, Any]:
    base_model = str((doc_data or {}).get("base_model") or "Qwen/Qwen3-VL-4B-Instruct")
    history = [h for h in ((doc_data or {}).get("history") or []) if isinstance(h, dict)]
    step0_entry = next((h for h in history if _parse_int(h.get("step"), -1) == 0), None)
    trained_entries = [h for h in history if _parse_int(h.get("step"), 0) > 0]

    latest_raw = (doc_data or {}).get("latest")
    latest_entry = (
        latest_raw
        if isinstance(latest_raw, dict) and _parse_int(latest_raw.get("step"), 0) > 0
        else (trained_entries[-1] if trained_entries else None)
    )

    best_candidates = list(trained_entries)
    if not best_candidates and latest_entry is not None:
        best_candidates = [latest_entry]

    best_entry = None
    if best_candidates:
        def _doc_best_key(ent: dict[str, Any]) -> tuple[float, int, int]:
            score = _doc_composite_score(ent.get("metrics") or {})
            return (score, 1 if ent.get("eval_only") else 0, _parse_int(ent.get("step"), 0))
        best_entry = max(best_candidates, key=_doc_best_key)

    doc_baselines = (baselines_data or {}).get("doc") or {}
    baseline_metrics = _merge_baseline_metrics((doc_baselines.get(base_model) or {}).get("metrics"), step0_entry)

    return {
        "has_data": bool(doc_data),
        "base_model": base_model,
        "hf_subdir": str((doc_data or {}).get("hf_subdir") or "").strip("/"),
        "step": (doc_data or {}).get("step"),
        "baseline_score": _doc_composite_score(baseline_metrics) if baseline_metrics else None,
        "best_score": _doc_composite_score(best_entry.get("metrics") or {}) if best_entry else None,
        "baseline_metrics": baseline_metrics,
        "latest_entry": latest_entry,
        "best_entry": best_entry,
        "history": history,
        "sample_predictions": (doc_data or {}).get("sample_predictions") or [],
    }


def _extract_tts_summary(tts_data: dict[str, Any] | None) -> dict[str, Any]:
    base_model = str((tts_data or {}).get("base_model") or "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    history = [h for h in ((tts_data or {}).get("history") or []) if isinstance(h, dict)]
    ep0_entry = next((h for h in history if _parse_epoch(h.get("epoch"), -1) == 0), None)
    trained_entries = [h for h in history if _parse_epoch(h.get("epoch"), 0) > 0]

    latest_raw = (tts_data or {}).get("latest")
    latest_entry = (
        latest_raw
        if isinstance(latest_raw, dict) and _parse_epoch(latest_raw.get("epoch"), 0) > 0
        else (trained_entries[-1] if trained_entries else None)
    )

    best_candidates = list(trained_entries)
    if not best_candidates and latest_entry is not None:
        best_candidates = [latest_entry]

    best_entry = None
    if best_candidates:
        def _tts_best_key(ent: dict[str, Any]) -> tuple[float, float, float, int]:
            m = ent.get("metrics") or {}
            cer = _finite_float(m.get("roundtrip_cer_pct"))
            wer = _finite_float(m.get("roundtrip_wer_pct"))
            shobdo_cer = _finite_float(m.get("shobdo_asr_cer_pct"))
            return (
                cer if cer is not None else float("inf"),
                wer if wer is not None else float("inf"),
                shobdo_cer if shobdo_cer is not None else float("inf"),
                -_parse_epoch(ent.get("epoch"), 0),
            )
        best_entry = min(best_candidates, key=_tts_best_key)

    return {
        "has_data": bool(tts_data),
        "base_model": base_model,
        "hf_subdir": str((tts_data or {}).get("hf_subdir") or "").strip("/"),
        "epoch_label": (tts_data or {}).get("epoch"),
        "baseline_entry": ep0_entry,
        "latest_entry": latest_entry,
        "best_entry": best_entry,
        "history": history,
    }


def _step_badge(ent: dict[str, Any] | None) -> str:
    if not isinstance(ent, dict) or ent.get("step") is None:
        return "pending"
    step_val = ent.get("step")
    return f"{step_val} (eval_only)" if ent.get("eval_only") else str(step_val)


def _tts_hf_url(rel_path: str) -> str:
    return f"https://huggingface.co/{HF_REPOS['tts']}/resolve/main/{rel_path}"


def _resolve_tts_sample_rows(tts: dict[str, Any], hf_samples: list[str]) -> list[tuple[str, str, str, str]]:
    """Build clickable 24 kHz HF Hub sample links for baseline vs best checkpoint."""
    subdir = str(tts.get("hf_subdir") or "").strip("/")
    prefix = f"{subdir}/" if subdir else ""
    ep0_ent = tts.get("baseline_entry") or {}
    best_ent = tts.get("best_entry") or {}
    ep0_m = ep0_ent.get("metrics") or {}
    best_m = best_ent.get("metrics") or {}

    best_ep_raw = best_ent.get("epoch")
    best_ep_num = _parse_epoch(best_ep_raw, -1)
    best_tag = f"epoch_{best_ep_num}" if best_ep_num > 0 else ""

    pairs = best_m.get("pairs") or ep0_m.get("pairs") or []
    n_from_metrics = max(
        _parse_int(best_m.get("n_samples"), 0),
        _parse_int(ep0_m.get("n_samples"), 0),
        len(pairs) if isinstance(pairs, list) else 0,
    )

    sample_set = set(hf_samples or ())
    if sample_set:
        pat_base = f"{prefix}samples/epoch_0_baseline/"
        pat_best = f"{prefix}samples/{best_tag}/" if best_tag else ""
        matched_base = sorted(f for f in sample_set if f.startswith(pat_base))
        matched_best = sorted(f for f in sample_set if pat_best and f.startswith(pat_best))
        count = max(len(matched_base), len(matched_best), min(n_from_metrics, 6))
    elif tts.get("has_data") and n_from_metrics > 0:
        count = min(n_from_metrics, 6)
    else:
        return []

    rows: list[tuple[str, str, str, str]] = []
    for idx in range(count):
        fname = f"sample_{idx:02d}.wav"
        prompt_preview = _TTS_DEFAULT_PROMPT_LABELS[idx] if idx < len(_TTS_DEFAULT_PROMPT_LABELS) else f"Eval prompt {idx}"
        if isinstance(pairs, list) and idx < len(pairs) and isinstance(pairs[idx], dict):
            ref_txt = str(pairs[idx].get("ref") or "").strip()
            if ref_txt:
                prompt_preview = ref_txt[:58] + ("..." if len(ref_txt) > 58 else "")

        base_rel = f"{prefix}samples/epoch_0_baseline/{fname}"
        best_rel = f"{prefix}samples/{best_tag}/{fname}" if best_tag else ""

        if sample_set:
            base_link = f"[{fname}]({_tts_hf_url(base_rel)})" if base_rel in sample_set else "pending"
            best_link = f"[{fname}]({_tts_hf_url(best_rel)})" if (best_rel and best_rel in sample_set) else "pending"
        else:
            base_link = f"[{fname}]({_tts_hf_url(base_rel)})" if ep0_ent else "pending"
            best_link = f"[{fname}]({_tts_hf_url(best_rel)})" if best_rel else "pending"

        rows.append((f"`{fname}`", prompt_preview, base_link, best_link))
    return rows


def render_asr_card(asr: dict[str, Any], challengers: dict[str, Any] | None = None) -> str:
    base_model = asr["base_model"]
    base_m = asr["baseline_metrics"]
    lat_ent = asr["latest_entry"] or {}
    best_ent = asr["best_entry"] or {}
    lat_m = lat_ent.get("metrics") or {}
    best_m = best_ent.get("metrics") or {}
    lat_step = lat_ent.get("step", "pending")
    best_step = best_ent.get("step", "pending")

    rows: list[str] = []
    for key, label in _asr_active_splits((base_m, lat_m, best_m)):
        bm = base_m.get(key) or {}
        lm = lat_m.get(key) or {}
        km = best_m.get(key) or {}
        n_val = km.get("n") or lm.get("n") or bm.get("n")
        n_str = str(n_val) if n_val is not None else "pending"
        base_str = _fmt_pair(bm.get("wer_pct"), bm.get("cer_pct"))
        lat_str = _fmt_pair(lm.get("wer_pct"), lm.get("cer_pct"))
        best_str = _fmt_pair(km.get("wer_pct"), km.get("cer_pct"))
        delta_str = _fmt_delta_pair(bm.get("wer_pct"), bm.get("cer_pct"), km.get("wer_pct"), km.get("cer_pct"))
        rows.append(f"| {label} | {n_str} | {base_str} | {lat_str} | {best_str} | {delta_str} |")

    hist_rows: list[str] = []
    active_splits = _asr_active_splits((base_m, lat_m, best_m, *(h.get("metrics") or {} for h in asr.get("history") or [])))
    split_keys = [k for k, _ in active_splits]
    asr_history = asr.get("history") or []
    best_in_hist = bool(best_ent) and any(h is best_ent for h in asr_history)
    for h in asr_history:
        hm = h.get("metrics") or {}
        s_val = h.get("step", "pending")
        is_best = bool(best_ent) and (h is best_ent if best_in_hist else _parse_int(s_val, -2) == _parse_int(best_step, -3))
        tag = f"Step {s_val} (Best)" if is_best and _parse_int(s_val, 0) > 0 else ("Step 0 (Base)" if _parse_int(s_val, -1) == 0 else f"Step {s_val}")
        vals = " | ".join(_fmt_pair((hm.get(sk) or {}).get("wer_pct"), (hm.get(sk) or {}).get("cer_pct")) for sk in split_keys)
        hist_rows.append(f"| {tag} | {vals} | {_fmt_num(h.get('elapsed_s'), ' s', 1)} |")
    hist_block = ""
    if hist_rows:
        hdr_cols = " | ".join(f"`{sk}` WER / CER" for sk in split_keys)
        sep_cols = " | ".join(":---:" for _ in split_keys)
        hist_block = f"""### Per-Checkpoint History (`eval_metrics.json`)

| Checkpoint | {hdr_cols} | Elapsed |
| :--- | {sep_cols} | :---: |
{chr(10).join(hist_rows)}

"""

    ext_rows: list[str] = []
    for model_id, entry in sorted((asr["external_baselines"] or {}).items()):
        if not isinstance(entry, dict) or entry.get("status") != "ok":
            continue
        em = entry.get("metrics") or {}
        fl = em.get("fleurs_bn_test") or {}
        sb = em.get("subakko_bd_test") or {}
        sn = em.get("subakko_noisy_5db") or {}
        ext_rows.append(
            f"| `{model_id}` | {_fmt_pair(fl.get('wer_pct'), fl.get('cer_pct'))} | "
            f"{_fmt_pair(sb.get('wer_pct'), sb.get('cer_pct'))} | "
            f"{_fmt_pair(sn.get('wer_pct'), sn.get('cer_pct'))} | "
            f"{_fmt_num(sb.get('rtf'), '', digits=4)} / {_fmt_num(sb.get('avg_latency_ms'), ' ms', digits=1)} |"
        )
    if not ext_rows:
        ext_rows.append("| `openai/whisper-medium` | pending | pending | pending | pending |")
        ext_rows.append("| `openai/whisper-large-v3-turbo` | pending | pending | pending | pending |")

    challenger_block = ""
    asr_r64 = (challengers or {}).get("asr_r64")
    if isinstance(asr_r64, dict) and asr_r64.get("has_data"):
        c_bm = asr_r64["baseline_metrics"]
        c_best = asr_r64["best_entry"] or {}
        c_km = c_best.get("metrics") or {}
        c_step = c_best.get("step", "pending")
        c_rows: list[str] = []
        for key, label in _asr_active_splits((c_bm, c_km)):
            cb = c_bm.get(key) or {}
            ck = c_km.get(key) or {}
            c_rows.append(
                f"| {label} | {_fmt_pair(cb.get('wer_pct'), cb.get('cer_pct'))} | "
                f"{_fmt_pair(ck.get('wer_pct'), ck.get('cer_pct'))} | "
                f"{_fmt_delta_pair(cb.get('wer_pct'), cb.get('cer_pct'), ck.get('wer_pct'), ck.get('cer_pct'))} |"
            )
        challenger_block = f"""### Challenger Run (`challengers/asr_r64`, LoRA `r=64`, step `{c_step}`)

| Held-Out Split | Step-0 Base WER / CER | Best `r=64` WER / CER (step `{c_step}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: |
{chr(10).join(c_rows)}

"""

    md = f"""---
license: apache-2.0
language:
  - bn
  - en
library_name: peft
pipeline_tag: automatic-speech-recognition
base_model:
  - {base_model}
tags:
  - bangla
  - bengali
  - banglish
  - asr
  - automatic-speech-recognition
  - whisper
  - lora
  - peft
  - telephony-asr
  - shobdo
  - shobdo-v3
datasets:
  - SUST-CSE-Speech/SUBAK.KO
  - SPRINGLab/IndicTTS_Bengali
  - bengaliAI/Ben-10
  - fsicoli/common_voice_17_0
  - google/fleurs
metrics:
  - wer
  - cer
---

# Shobdo-ASR-v3 (`{HF_REPOS["asr"]}`)

**Shobdo-ASR-v3** (`{V3_VERSION}`) is a LoRA PEFT adapter over `{base_model}` built for high-accuracy Bangladeshi (`bn-BD`), Indian (`bn-IN`), regional dialect, Banglish code-mixed, and noisy telephony (`300-3400 Hz`, `5 dB` SNR) Bangla automatic speech recognition.

> **Live Demo:** Try Shobdo-ASR-v3 in [Shobdo v3 Bangla Studio (Gradio Space)]({HF_SPACE_URL}).

## Honest Scope & Intended Use

- **Primary language scope:** Spoken Bangla (`bn-BD`, `bn-IN`, regional Bangladeshi dialects) and Bangla-English code-mixed speech transcribed into Unicode NFC Bangla (`language="bn"`, `task="transcribe"`).
- **Not a 99-language general Whisper replacement:** Training adapts attention and MLP projections (`q_proj, k_proj, v_proj, out_proj, fc1, fc2`) specifically for Bangla phonetics, telephony degradation, and `SpecAugment` robustness. Use the unmodified `{base_model}` base model for unrelated languages.
- **Zero-leakage evaluation:** Normalized text hashes from `google/fleurs` (`bn_in/test`) and `SUST-CSE-Speech/SUBAK.KO` (`test`) are excluded from all training shards (`SUBAK.KO` YouTube split also excluded).

## Evaluation Benchmarks (Baseline vs Best Checkpoint)

Latest checkpoint step: `{lat_step}` | Best `fleurs_bn_test` checkpoint step: `{best_step}`

| Held-Out Split | N | Step-0 Base WER / CER | Latest Checkpoint WER / CER (step `{lat_step}`) | Best Checkpoint WER / CER (step `{best_step}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(rows)}

{hist_block}{challenger_block}### Standalone GPU Baselines (`baselines_v3.json`)

| Baseline Model | `fleurs_bn_test` WER / CER | `subakko_bd_test` WER / CER | `subakko_noisy_5db` WER / CER | SUBAK.KO RTF / Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
{chr(10).join(ext_rows)}

## Sample Audio & Interactive Space

- **Interactive Studio:** [Shobdo v3 Bangla Studio (Gradio Space)]({HF_SPACE_URL})
- **Repository showcase clips (24 kHz WAV, resampled to 16 kHz for ASR):**
  - [voice_bd_female.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_bd_female.wav) (`docs/samples/audio/voice_bd_female.wav`)
  - [voice_bd_male.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_bd_male.wav) (`docs/samples/audio/voice_bd_male.wav`)
  - [voice_in_female.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_in_female.wav) (`docs/samples/audio/voice_in_female.wav`)
  - [voice_in_male.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_in_male.wav) (`docs/samples/audio/voice_in_male.wav`)
- **Held-out evaluation sets:** `google/fleurs` (`bn_in/test`), `SUST-CSE-Speech/SUBAK.KO` (`test` clean + deterministic `5 dB` telephony noise), `bengaliAI/Ben-10` (regional dialect held-out), and `fsicoli/common_voice_17_0` (`bn` held-out).

## Usage

### `shobdo v3` CLI

```bash
shobdo v3 transcribe docs/samples/audio/voice_bd_female.wav --hf-repo {HF_REPOS["asr"]}
```

### Python (`transformers` + `peft`)

```python
import soundfile as sf
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

base_id = "{base_model}"
adapter_id = "{HF_REPOS["asr"]}"

processor = WhisperProcessor.from_pretrained(adapter_id, language="bn", task="transcribe")
base = WhisperForConditionalGeneration.from_pretrained(base_id, torch_dtype=torch.float16).to("cuda")
model = PeftModel.from_pretrained(base, adapter_id).eval()

wav, sr = sf.read("docs/samples/audio/voice_bd_female.wav", dtype="float32")
feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", dtype=torch.float16)
with torch.inference_mode():
    ids = model.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=192)
print(processor.batch_decode(ids, skip_special_tokens=True)[0])
```

## License & Provenance

- **Adapter & Shobdo v3 code:** Apache-2.0 (`muhib-karim/shobdo`).
- **Base model:** `{base_model}` (MIT License, OpenAI).
- **Training datasets (permissive only):** `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0, YouTube split excluded), `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `bengaliAI/Ben-10` (CC0-1.0), `fsicoli/common_voice_17_0` (CC0-1.0). `google/fleurs` (`bn_in/test`) is used strictly for zero-shot evaluation.
"""
    return _assert_no_em_dashes(md, "asr_card")


def render_doc_card(doc: dict[str, Any], challengers: dict[str, Any] | None = None) -> str:
    base_model = doc["base_model"]
    base_m = doc["baseline_metrics"]
    lat_ent = doc["latest_entry"] or {}
    best_ent = doc["best_entry"] or {}
    lat_m = lat_ent.get("metrics") or {}
    best_m = best_ent.get("metrics") or {}
    lat_step = _step_badge(lat_ent)
    best_step = _step_badge(best_ent)

    base_score = _doc_composite_score(base_m) if base_m else None
    lat_score = _doc_composite_score(lat_m) if lat_ent else None
    best_score = _doc_composite_score(best_m) if best_ent else None

    def _mget(root: dict[str, Any], split: str, field: str, suffix: str = "", digits: int = 2) -> str:
        return _fmt_num((root.get(split) or {}).get(field), suffix=suffix, digits=digits)

    def _mdelta(split: str, field: str, suffix: str = "", digits: int = 2) -> str:
        return _fmt_delta((base_m.get(split) or {}).get(field), (best_m.get(split) or {}).get(field), suffix=suffix, digits=digits)

    def _nget(split: str) -> str:
        for src in (best_m, lat_m, base_m):
            v = (src.get(split) or {}).get("n")
            if v is not None:
                return str(v)
        return "pending"

    has_porcha_wer = _has_finite_metric(
        tuple((src.get("porcha_table_test") or {}) for src in (base_m, lat_m, best_m)),
        ("wer_pct",),
    )
    porcha_wer_row = (
        f"\n| `porcha_table_test` | WER (lower better) | {_nget('porcha_table_test')} | "
        f"{_mget(base_m, 'porcha_table_test', 'wer_pct', '%')} | {_mget(lat_m, 'porcha_table_test', 'wer_pct', '%')} | "
        f"{_mget(best_m, 'porcha_table_test', 'wer_pct', '%')} | {_mdelta('porcha_table_test', 'wer_pct', ' pp')} |"
        if has_porcha_wer
        else ""
    )

    hist_rows: list[str] = []
    for h in doc.get("history") or []:
        hm = h.get("metrics") or {}
        s_val = _parse_int(h.get("step"), -1)
        is_best = bool(best_ent) and (h is best_ent)
        tag = f"Step {h.get('step', 'pending')} (Best)" if is_best else ("Step 0 (Base)" if s_val == 0 else f"Step {h.get('step', 'pending')}")
        if h.get("eval_only"):
            tag += " [eval_only]"
        sc = _doc_composite_score(hm)
        ht = hm.get("bn_htrd_real_test") or {}
        pt = hm.get("porcha_table_test") or {}
        rx = hm.get("bd_prescription_test") or {}
        hist_rows.append(
            f"| {tag} | {_fmt_num(sc, '', 4)} | {_fmt_pair(ht.get('cer_pct'), ht.get('wer_pct'))} | "
            f"{_fmt_num(pt.get('cer_pct'), '%', 2)} / {_fmt_num(pt.get('cell_f1'), '', 4)} | "
            f"{_fmt_num(rx.get('json_valid_pct'), '%', 2)} | {_fmt_pair(rx.get('brand_f1'), rx.get('dosage_f1'), '', '', 4)} |"
        )
    hist_block = ""
    if hist_rows:
        hist_block = f"""### Per-Checkpoint Progression (`_doc_composite_score` Selection)

Best checkpoint is selected by `_doc_composite_score = 0.40 * brand_f1 + 0.25 * dosage_f1 + 0.25 * cell_f1 + 0.10 * max(0, 1 - htrd_cer / 100)`.

| Checkpoint | Composite Score | HTRd CER / WER | Porcha CER / Cell F1 | Rx JSON Valid % | Rx Brand F1 / Dosage F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(hist_rows)}

"""

    challenger_block = ""
    doc_hires = (challengers or {}).get("doc_hires")
    if isinstance(doc_hires, dict) and doc_hires.get("has_data"):
        c_best = doc_hires["best_entry"] or {}
        c_km = c_best.get("metrics") or {}
        c_step = _step_badge(c_best)
        c_sc = doc_hires.get("best_score")
        c_ht = c_km.get("bn_htrd_real_test") or {}
        c_pt = c_km.get("porcha_table_test") or {}
        c_rx = c_km.get("bd_prescription_test") or {}
        challenger_block = f"""### Challenger Run (`challengers/doc_hires`, step `{c_step}`)

| Checkpoint | Composite Score | HTRd CER / WER | Porcha CER / Cell F1 | Rx JSON Valid % | Rx Brand F1 / Dosage F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `challengers/doc_hires` (step `{c_step}`) | {_fmt_num(c_sc, '', 4)} | {_fmt_pair(c_ht.get('cer_pct'), c_ht.get('wer_pct'))} | {_fmt_num(c_pt.get('cer_pct'), '%', 2)} / {_fmt_num(c_pt.get('cell_f1'), '', 4)} | {_fmt_num(c_rx.get('json_valid_pct'), '%', 2)} | {_fmt_pair(c_rx.get('brand_f1'), c_rx.get('dosage_f1'), '', '', 4)} |

"""

    samples_block = ""
    if doc["sample_predictions"]:
        lines = ["## Sample Predictions (`eval_metrics.json`)", ""]
        for sp in doc["sample_predictions"][:6]:
            if isinstance(sp, dict):
                lines.append(f"- **{sp.get('track', 'doc')}**: gold=`{str(sp.get('gold', ''))[:140]}` | pred=`{str(sp.get('pred', ''))[:140]}`")
        samples_block = "\n".join(lines) + "\n\n"

    rx_highlight = (
        f"Evaluating Prescription JSON with a **1200-token** generation budget (`max_new_tokens=1200`, matching the Space and recommended inference config) prevents multi-medicine JSON truncation: "
        f"`json_valid_pct` {_mget(base_m, 'bd_prescription_test', 'json_valid_pct', '%')} -> **{_mget(best_m, 'bd_prescription_test', 'json_valid_pct', '%')}** ({_mdelta('bd_prescription_test', 'json_valid_pct', ' pp')}), "
        f"`brand_f1` {_mget(base_m, 'bd_prescription_test', 'brand_f1', '', 4)} -> **{_mget(best_m, 'bd_prescription_test', 'brand_f1', '', 4)}** ({_mdelta('bd_prescription_test', 'brand_f1', '', 4)}), "
        f"`dosage_f1` {_mget(base_m, 'bd_prescription_test', 'dosage_f1', '', 4)} -> **{_mget(best_m, 'bd_prescription_test', 'dosage_f1', '', 4)}** ({_mdelta('bd_prescription_test', 'dosage_f1', '', 4)})."
        if best_ent
        else "Evaluating Prescription JSON with a **1200-token** generation budget (`max_new_tokens=1200`) avoids multi-medicine JSON truncation; metrics pending harvest."
    )

    md = f"""---
license: apache-2.0
language:
  - bn
  - en
library_name: peft
pipeline_tag: image-text-to-text
base_model:
  - {base_model}
tags:
  - bangla
  - bengali
  - ocr
  - vlm
  - handwriting-ocr
  - document-understanding
  - prescription
  - porcha
  - khatian
  - qwen3-vl
  - qlora
  - peft
  - shobdo
  - shobdo-v3
datasets:
  - Reza2kn/bangla-ocr-double-benchmark
  - rifathridoy/bengali-ocr-synthetic
  - ai4bharat/sangraha
metrics:
  - cer
  - wer
---

# Shobdo-Doc-v3 (`{HF_REPOS["doc"]}`)

**Shobdo-Doc-v3** (`{V3_VERSION}`) is a 4-bit NF4 QLoRA adapter over `{base_model}` tailored for Bangladeshi document intelligence: (1) full-page handwritten Bangla OCR (`BN-HTRd` + `Bongabdo`), (2) Bangladeshi land-record Khatian/Porcha HTML `<table>` extraction, and (3) Bangladeshi medical prescription JSON parsing grounded to the `shobdo_v3.pharma_bd` DGDA/MedEx medicine catalog (`87` brands) with spoken Bangla dosage schedules.

> **Live Demo:** Try Prescription -> Plain Bangla Voice and Porcha OCR in [Shobdo v3 Bangla Studio (Gradio Space)]({HF_SPACE_URL}).

## Honest Scope & Clinical Safety Notice

- **Primary domain:** Full-page Bangla documents, land Porcha/Khatian tables, and bilingual English-Bangla Bangladeshi medical prescriptions (`Napa`, `Sergel`, `1+0+1` schedules).
- **Assistive tool disclaimer:** Prescription parsing (`doc_type`, `medicines`, `spoken_bangla`) is an OCR accessibility aid and MUST be verified by a licensed physician or pharmacist before taking medication.
- **Synthetic vs real coverage:** `bn_htrd_real_test` evaluates real full-page Bangla handwriting (`Reza2kn/bangla-ocr-double-benchmark`). `porcha_table_test` and `bd_prescription_test` evaluate deterministic camera-degraded pages rendered by `shobdo_v3/doc_synth.py` (fixed seeds `99002` and `99001`).

## Evaluation Benchmarks (Baseline vs Best Checkpoint)

Latest checkpoint step: `{lat_step}` | Best composite checkpoint step: `{best_step}` | Composite Score (`_doc_composite_score`): `{_fmt_num(base_score, '', 4)}` -> **`{_fmt_num(best_score, '', 4)}`** (`{_fmt_delta(base_score, best_score, '', 4)}`)

### 1. Real Handwritten Bangla & Porcha Land-Record Tables

| Held-Out Split | Metric | N | Step-0 Base (`{base_model}` NF4) | Latest Checkpoint (step `{lat_step}`) | Best Checkpoint (step `{best_step}`) | Delta (Best vs Base) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `bn_htrd_real_test` | CER (lower better) | {_nget("bn_htrd_real_test")} | {_mget(base_m, "bn_htrd_real_test", "cer_pct", "%")} | {_mget(lat_m, "bn_htrd_real_test", "cer_pct", "%")} | {_mget(best_m, "bn_htrd_real_test", "cer_pct", "%")} | {_mdelta("bn_htrd_real_test", "cer_pct", " pp")} |
| `bn_htrd_real_test` | WER (lower better) | {_nget("bn_htrd_real_test")} | {_mget(base_m, "bn_htrd_real_test", "wer_pct", "%")} | {_mget(lat_m, "bn_htrd_real_test", "wer_pct", "%")} | {_mget(best_m, "bn_htrd_real_test", "wer_pct", "%")} | {_mdelta("bn_htrd_real_test", "wer_pct", " pp")} |
| `porcha_table_test` | CER (lower better) | {_nget("porcha_table_test")} | {_mget(base_m, "porcha_table_test", "cer_pct", "%")} | {_mget(lat_m, "porcha_table_test", "cer_pct", "%")} | {_mget(best_m, "porcha_table_test", "cer_pct", "%")} | {_mdelta("porcha_table_test", "cer_pct", " pp")} |{porcha_wer_row}
| `porcha_table_test` | HTML `cell_f1` (higher better) | {_nget("porcha_table_test")} | {_mget(base_m, "porcha_table_test", "cell_f1", "", digits=4)} | {_mget(lat_m, "porcha_table_test", "cell_f1", "", digits=4)} | {_mget(best_m, "porcha_table_test", "cell_f1", "", digits=4)} | {_mdelta("porcha_table_test", "cell_f1", "", digits=4)} |

### 2. Bangladeshi Medical Prescription Extraction (`bd_prescription_test`, 1200-Token JSON)

> {rx_highlight}

| Metric | N | Step-0 Base (`{base_model}` NF4) | Latest Checkpoint (step `{lat_step}`) | Best Checkpoint (step `{best_step}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `json_valid_pct` (higher better) | {_nget("bd_prescription_test")} | {_mget(base_m, "bd_prescription_test", "json_valid_pct", "%")} | {_mget(lat_m, "bd_prescription_test", "json_valid_pct", "%")} | {_mget(best_m, "bd_prescription_test", "json_valid_pct", "%")} | {_mdelta("bd_prescription_test", "json_valid_pct", " pp")} |
| `brand_f1` (with `pharma_bd` grounding) | {_nget("bd_prescription_test")} | {_mget(base_m, "bd_prescription_test", "brand_f1", "", digits=4)} | {_mget(lat_m, "bd_prescription_test", "brand_f1", "", digits=4)} | {_mget(best_m, "bd_prescription_test", "brand_f1", "", digits=4)} | {_mdelta("bd_prescription_test", "brand_f1", "", digits=4)} |
| `dosage_f1` (`1+0+1` schedule) | {_nget("bd_prescription_test")} | {_mget(base_m, "bd_prescription_test", "dosage_f1", "", digits=4)} | {_mget(lat_m, "bd_prescription_test", "dosage_f1", "", digits=4)} | {_mget(best_m, "bd_prescription_test", "dosage_f1", "", digits=4)} | {_mdelta("bd_prescription_test", "dosage_f1", "", digits=4)} |

{hist_block}{challenger_block}{samples_block}## Interactive Space & Sample Generation

- **Interactive Studio:** [Shobdo v3 Bangla Studio (Gradio Space)]({HF_SPACE_URL})

```bash
# Generate synthetic camera-degraded Prescription, Porcha table, and Bangla Doc fixtures locally:
python3 -m shobdo_v3.doc_synth --smoke --out-dir /tmp/shobdo_v3_doc_smoke
```

## Usage

### `shobdo v3` CLI

```bash
shobdo v3 read-doc path/to/prescription_or_porcha.jpg --mode auto --hf-repo {HF_REPOS["doc"]}
# End-to-end Prescription VLM -> DGDA Grounding -> Plain Bangla -> 24 kHz WAV:
shobdo v3 read-prescription path/to/prescription.jpg --ref-audio docs/samples/audio/voice_bd_female.wav --out-wav rx_bangla.wav
```

### Python (`transformers` + `peft`, 4-bit NF4)

```python
import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

base_id = "{base_model}"
adapter_id = "{HF_REPOS["doc"]}"

processor = AutoProcessor.from_pretrained(adapter_id, min_pixels=256 * 256, max_pixels=768 * 768)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
base = Qwen3VLForConditionalGeneration.from_pretrained(base_id, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id).eval()

img = Image.open("/tmp/shobdo_v3_doc_smoke/rx_sample.png").convert("RGB")
prompt = "Read this Bangladeshi medical prescription photo accurately. Output valid JSON with keys 'doc_type', 'medicines' (each with brand, generic, strength, form, dosage, timing, duration), and 'spoken_bangla'."
msgs = [{{"role": "user", "content": [{{"type": "image", "image": img}}, {{"type": "text", "text": prompt}}]}}]
text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[img], return_tensors="pt").to("cuda")
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=1200, do_sample=False)
print(processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## License & Provenance

- **Adapter & Shobdo v3 code:** Apache-2.0 (`muhib-karim/shobdo`).
- **Base model:** `{base_model}` (Apache-2.0, Qwen Team).
- **Datasets:** `Reza2kn/bangla-ocr-double-benchmark` (CC-BY-4.0), `rifathridoy/bengali-ocr-synthetic`, `ai4bharat/sangraha` (`verified/ben`, CC-BY-4.0), and deterministic synthetic documents via `shobdo_v3/doc_synth.py`.
"""
    return _assert_no_em_dashes(md, "doc_card")


def render_tts_card(
    tts: dict[str, Any],
    hf_samples: list[str],
    challengers: dict[str, Any] | None = None,
) -> str:
    base_model = tts["base_model"]
    ep0_ent = tts["baseline_entry"] or {}
    lat_ent = tts["latest_entry"] or {}
    best_ent = tts["best_entry"] or {}

    ep0_m = ep0_ent.get("metrics") or {}
    lat_m = lat_ent.get("metrics") or {}
    best_m = best_ent.get("metrics") or {}

    lat_ep = lat_ent.get("epoch", "pending")
    best_ep = best_ent.get("epoch", "pending")
    tts_sources = (ep0_m, lat_m, best_m, *(ent.get("metrics") or {} for ent in tts["history"]))
    has_shobdo_rt = _has_finite_metric(tts_sources, ("shobdo_asr_wer_pct", "shobdo_asr_cer_pct"))

    shobdo_rt_rows = ""
    if has_shobdo_rt:
        shobdo_rt_rows = (
            f"\n| Shobdo-ASR Round-Trip WER (lower better) | {_fmt_num(ep0_m.get('shobdo_asr_wer_pct'), '%', 2)} | {_fmt_num(lat_m.get('shobdo_asr_wer_pct'), '%', 2)} | {_fmt_num(best_m.get('shobdo_asr_wer_pct'), '%', 2)} | {_fmt_delta(ep0_m.get('shobdo_asr_wer_pct'), best_m.get('shobdo_asr_wer_pct'), ' pp')} |"
            f"\n| Shobdo-ASR Round-Trip CER (lower better) | {_fmt_num(ep0_m.get('shobdo_asr_cer_pct'), '%', 2)} | {_fmt_num(lat_m.get('shobdo_asr_cer_pct'), '%', 2)} | {_fmt_num(best_m.get('shobdo_asr_cer_pct'), '%', 2)} | {_fmt_delta(ep0_m.get('shobdo_asr_cer_pct'), best_m.get('shobdo_asr_cer_pct'), ' pp')} |"
        )

    hist_rows: list[str] = []
    tts_history = tts["history"]
    best_in_tts_hist = bool(best_ent) and any(ent is best_ent for ent in tts_history)
    for ent in tts_history:
        em = ent.get("metrics") or {}
        ep_val = ent.get("epoch", "pending")
        is_best = bool(best_ent) and (ent is best_ent if best_in_tts_hist else _parse_epoch(ep_val, -2) == _parse_epoch(best_ep, -3))
        ep_label = f"Epoch {ep_val} (Best)" if is_best and _parse_epoch(ep_val, 0) > 0 else (f"Epoch 0 (Base)" if _parse_epoch(ep_val, -1) == 0 else f"Epoch {ep_val}")
        extra_cols = (
            f" {_fmt_num(em.get('shobdo_asr_wer_pct'), '%', 2)} | {_fmt_num(em.get('shobdo_asr_cer_pct'), '%', 2)} |"
            if has_shobdo_rt
            else ""
        )
        hist_rows.append(
            f"| {ep_label} | {_fmt_num(em.get('roundtrip_wer_pct'), '%', 2)} | "
            f"{_fmt_num(em.get('roundtrip_cer_pct'), '%', 2)} |{extra_cols} {_fmt_num(em.get('n_samples'))} | "
            f"{_fmt_num(ent.get('elapsed_s'), ' s', 1)} |"
        )
    if not hist_rows:
        if has_shobdo_rt:
            hist_rows.append("| Epoch 0 (Base) | pending | pending | pending | pending | pending | pending |")
            hist_rows.append("| Epoch 1+ (trained) | pending | pending | pending | pending | pending | pending |")
        else:
            hist_rows.append("| Epoch 0 (Base) | pending | pending | pending | pending |")
            hist_rows.append("| Epoch 1+ (trained) | pending | pending | pending | pending |")

    hist_header = (
        "| Epoch | Whisper WER | Whisper CER | Shobdo-ASR WER | Shobdo-ASR CER | Samples | Elapsed |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
        if has_shobdo_rt
        else "| Epoch | Whisper WER | Whisper CER | Samples | Elapsed |\n"
        "| :--- | :---: | :---: | :---: | :---: |"
    )

    sample_rows = _resolve_tts_sample_rows(tts, hf_samples)
    if sample_rows:
        best_col_hdr = f"Best (`epoch_{best_ep}`, 24 kHz)" if best_ep != "pending" else "Best Checkpoint (24 kHz)"
        sample_table_lines = [
            f"| Sample | Prompt | Epoch-0 Baseline (24 kHz) | {best_col_hdr} |",
            "| :--- | :--- | :---: | :---: |",
            *(f"| {fn} | {prompt} | {base_lnk} | {best_lnk} |" for fn, prompt, base_lnk, best_lnk in sample_rows),
        ]
        samples_section = "\n".join(sample_table_lines)
    else:
        samples_section = "\n".join([
            f"- Baseline round-trip WAVs: `samples/epoch_0_baseline/sample_00.wav` .. `sample_05.wav` in [`{HF_REPOS['tts']}`](https://huggingface.co/{HF_REPOS['tts']}/tree/main/samples) (status: pending harvest).",
            f"- Local v2 reference showcase clips in repo: [voice_bd_female.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_bd_female.wav), [voice_bd_male.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_bd_male.wav).",
        ])

    ch_blocks: list[str] = []
    for ch_key in ("tts_lowlr", "tts_17b", "tts_6k"):
        ch_sum = (challengers or {}).get(ch_key)
        if not isinstance(ch_sum, dict) or not ch_sum.get("has_data"):
            continue
        ch_subdir = str(ch_sum.get("hf_subdir") or f"challengers/{ch_key}").strip("/")
        c_ep0 = (ch_sum["baseline_entry"] or {}).get("metrics") or {}
        c_lat_ent = ch_sum["latest_entry"] or {}
        c_best_ent = ch_sum["best_entry"] or {}
        c_lat_m = c_lat_ent.get("metrics") or {}
        c_best_m = c_best_ent.get("metrics") or {}
        c_lat_ep = c_lat_ent.get("epoch", "pending")
        c_best_ep = c_best_ent.get("epoch", "pending")
        c_has_shobdo = _has_finite_metric((c_ep0, c_lat_m, c_best_m), ("shobdo_asr_wer_pct", "shobdo_asr_cer_pct"))
        c_shobdo_rows = ""
        if c_has_shobdo:
            c_shobdo_rows = (
                f"\n| Shobdo-ASR Round-Trip WER | {_fmt_num(c_ep0.get('shobdo_asr_wer_pct'), '%', 2)} | {_fmt_num(c_lat_m.get('shobdo_asr_wer_pct'), '%', 2)} | {_fmt_num(c_best_m.get('shobdo_asr_wer_pct'), '%', 2)} | {_fmt_delta(c_ep0.get('shobdo_asr_wer_pct'), c_best_m.get('shobdo_asr_wer_pct'), ' pp')} |"
                f"\n| Shobdo-ASR Round-Trip CER | {_fmt_num(c_ep0.get('shobdo_asr_cer_pct'), '%', 2)} | {_fmt_num(c_lat_m.get('shobdo_asr_cer_pct'), '%', 2)} | {_fmt_num(c_best_m.get('shobdo_asr_cer_pct'), '%', 2)} | {_fmt_delta(c_ep0.get('shobdo_asr_cer_pct'), c_best_m.get('shobdo_asr_cer_pct'), ' pp')} |"
            )
        c_sample_rows = _resolve_tts_sample_rows(ch_sum, hf_samples)
        c_sample_links = (
            " | ".join(best_lnk for _, _, _, best_lnk in c_sample_rows if best_lnk != "pending")
            if c_sample_rows
            else "pending"
        )
        c_sel_note = (
            f"(`Epoch {c_best_ep}` beats `Epoch {c_lat_ep}`)"
            if c_best_ep != c_lat_ep
            else f"(`Epoch {c_best_ep}`)"
        )
        ch_blocks.append(f"""### Challenger Run (`{ch_subdir}`, Best Epoch `{c_best_ep}` vs Latest Epoch `{c_lat_ep}`)

Selected by lowest `roundtrip_cer_pct` {c_sel_note}:

| Metric | Epoch-0 Base | Latest (Epoch `{c_lat_ep}`) | Best (Epoch `{c_best_ep}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| Whisper Round-Trip WER | {_fmt_num(c_ep0.get('roundtrip_wer_pct'), '%', 2)} | {_fmt_num(c_lat_m.get('roundtrip_wer_pct'), '%', 2)} | {_fmt_num(c_best_m.get('roundtrip_wer_pct'), '%', 2)} | {_fmt_delta(c_ep0.get('roundtrip_wer_pct'), c_best_m.get('roundtrip_wer_pct'), ' pp')} |
| Whisper Round-Trip CER | {_fmt_num(c_ep0.get('roundtrip_cer_pct'), '%', 2)} | {_fmt_num(c_lat_m.get('roundtrip_cer_pct'), '%', 2)} | {_fmt_num(c_best_m.get('roundtrip_cer_pct'), '%', 2)} | {_fmt_delta(c_ep0.get('roundtrip_cer_pct'), c_best_m.get('roundtrip_cer_pct'), ' pp')} |{c_shobdo_rows}

- Best `{ch_subdir}` 24 kHz WAVs (`epoch_{c_best_ep}`): {c_sample_links}

""")
    challenger_block = "".join(ch_blocks)

    eval_protocol_note = (
        "evaluated round-trip via dual evaluators: `openai/whisper-large-v3-turbo` (`language=\"bn\"`) and fine-tuned `Shobdo-ASR-v3`."
        if has_shobdo_rt
        else "evaluated round-trip via `openai/whisper-large-v3-turbo` (`language=\"bn\"`)."
    )

    md = f"""---
license: apache-2.0
language:
  - bn
  - en
library_name: qwen-tts
pipeline_tag: text-to-speech
base_model:
  - {base_model}
tags:
  - bangla
  - bengali
  - banglish
  - tts
  - text-to-speech
  - voice-cloning
  - zero-shot-tts
  - qwen3-tts
  - 24khz
  - shobdo
  - shobdo-v3
datasets:
  - SUST-CSE-Speech/SUBAK.KO
  - SPRINGLab/IndicTTS_Bengali
metrics:
  - wer
  - cer
---

# Shobdo-TTS-v3 (`{HF_REPOS["tts"]}`)

**Shobdo-TTS-v3** (`{V3_VERSION}`) fine-tunes `{base_model}` (12 Hz discrete audio tokenizer) on 24 kHz Bangladeshi (`SUST-CSE-Speech/SUBAK.KO`) and Indian (`SPRINGLab/IndicTTS_Bengali`) Bangla speech with same-speaker distinct reference clips for zero-shot Bangla and bilingual voice cloning, `shobdo_norm` text normalization, and spoken medical prescription readback.

> **Live Demo:** Audition Shobdo-TTS-v3 voice cloning and 24 kHz HF samples in [Shobdo v3 Bangla Studio (Gradio Space)]({HF_SPACE_URL}).

## Honest Scope & Intended Use

- **Primary language scope:** 24 kHz Bangla (`bn-BD`, `bn-IN`) and Bangla-English mixed sentences (`language="Auto"` with `Qwen3TTSModel`).
- **Voice cloning ethics:** Designed for assistive Bangla accessibility, prescription readback (`schedule_to_spoken_bangla`), and consenting speaker cloning. Do not use for non-consensual voice impersonation or fraud.
- **Evaluation protocol:** 6 fixed Bangla prompts (standard prose, Dhaka weather, bKash security notice, BDT currency/date normalization, Bangla prescription dosage schedule, and Sylhet/Chattogram dialect text) synthesized from held-out `SUBAK.KO` test reference clips and {eval_protocol_note}

## Evaluation Benchmarks (Baseline vs Best Checkpoint)

Latest epoch: `{lat_ep}` | Best `roundtrip_cer_pct` epoch: `{best_ep}`

| Metric (6 Held-Out Prompts) | Epoch-0 Base (`{base_model}`) | Latest Checkpoint (Epoch `{lat_ep}`) | Best Checkpoint (Epoch `{best_ep}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| Whisper Round-Trip WER (lower better) | {_fmt_num(ep0_m.get("roundtrip_wer_pct"), "%", 2)} | {_fmt_num(lat_m.get("roundtrip_wer_pct"), "%", 2)} | {_fmt_num(best_m.get("roundtrip_wer_pct"), "%", 2)} | {_fmt_delta(ep0_m.get("roundtrip_wer_pct"), best_m.get("roundtrip_wer_pct"), " pp")} |
| Whisper Round-Trip CER (lower better) | {_fmt_num(ep0_m.get("roundtrip_cer_pct"), "%", 2)} | {_fmt_num(lat_m.get("roundtrip_cer_pct"), "%", 2)} | {_fmt_num(best_m.get("roundtrip_cer_pct"), "%", 2)} | {_fmt_delta(ep0_m.get("roundtrip_cer_pct"), best_m.get("roundtrip_cer_pct"), " pp")} |{shobdo_rt_rows}
| Valid Generated Samples | {_fmt_num(ep0_m.get("n_samples"))} | {_fmt_num(lat_m.get("n_samples"))} | {_fmt_num(best_m.get("n_samples"))} | {_fmt_delta(ep0_m.get("n_samples"), best_m.get("n_samples"), "", digits=0)} |

### Per-Epoch History

{hist_header}
{chr(10).join(hist_rows)}

{challenger_block}## Interactive Space & 24 kHz Sample Audio Pointers

- **Interactive Studio:** [Shobdo v3 Bangla Studio (Gradio Space)]({HF_SPACE_URL})
- **Local v2 reference showcase clips in repo:** [voice_bd_female.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_bd_female.wav), [voice_bd_male.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_bd_male.wav)

{samples_section}

## Usage

### `shobdo v3` CLI

```bash
shobdo v3 speak-clone "আমি বাংলায় কথা বলছি।" --ref-audio docs/samples/audio/voice_bd_female.wav --hf-repo {HF_REPOS["tts"]} --out-wav out_v3.wav
```

### Python (`qwen-tts`)

```python
import soundfile as sf
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

tts = Qwen3TTSModel.from_pretrained("{HF_REPOS["tts"]}", device_map="cuda:0")
wavs, sr = tts.generate_voice_clone(
    text="আজ ঢাকায় হালকা বৃষ্টি হচ্ছে, তবে বিকেলে আবহাওয়া ভালো থাকবে।",
    language="Auto",
    ref_audio="docs/samples/audio/voice_bd_female.wav",
    x_vector_only_mode=True,
    non_streaming_mode=True,
    max_new_tokens=480,
)
sf.write("shobdo_v3_tts_out.wav", wavs[0], sr, subtype="PCM_16")
```

## License & Provenance

- **Weights & Shobdo v3 code:** Apache-2.0 (`muhib-karim/shobdo`).
- **Base model:** `{base_model}` (Apache-2.0, Qwen Team).
- **Training datasets:** `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0, YouTube split excluded) and `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), with held-out `SUBAK.KO` test speaker references excluded from training.
"""
    return _assert_no_em_dashes(md, "tts_card")


def render_roadmap(
    asr: dict[str, Any],
    doc: dict[str, Any],
    tts: dict[str, Any],
    baselines: dict[str, Any] | None,
    *,
    pushed: bool = False,
    hf_tts_samples: list[str] | None = None,
    challengers: dict[str, Any] | None = None,
) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def _track_status(has_data: bool, step_or_ep: Any, metric_str: str) -> str:
        if not has_data:
            return "pending"
        if step_or_ep in (None, 0, "epoch_0_baseline", "pending"):
            return f"baseline-only ({metric_str})"
        return f"trained ({metric_str})"

    asr_bm = asr["baseline_metrics"]
    asr_lat_ent = asr["latest_entry"] or {}
    asr_best_ent = asr["best_entry"] or {}
    asr_lat = asr_lat_ent.get("metrics") or {}
    asr_best = asr_best_ent.get("metrics") or {}
    asr_lat_step = asr_lat_ent.get("step", "pending")
    asr_best_step = asr_best_ent.get("step", "pending")
    asr_disp = asr_best if asr_best_ent else (asr_lat if asr_lat_ent else asr_bm)
    asr_fl = asr_disp.get("fleurs_bn_test") or {}
    asr_sb = asr_disp.get("subakko_bd_test") or {}
    asr_summary_parts = [
        f"FLEURS WER {_fmt_num(asr_fl.get('wer_pct'), '%', 2)}",
        f"SUBAK WER {_fmt_num(asr_sb.get('wer_pct'), '%', 2)}",
    ]
    if isinstance(asr_disp.get("ben10_dialect_test"), dict):
        asr_summary_parts.append(f"Ben-10 WER {_fmt_num(asr_disp['ben10_dialect_test'].get('wer_pct'), '%', 2)}")
    if isinstance(asr_disp.get("commonvoice_bn_test"), dict):
        asr_summary_parts.append(f"CV-bn WER {_fmt_num(asr_disp['commonvoice_bn_test'].get('wer_pct'), '%', 2)}")
    asr_step_disp = asr_best_step if asr_best_ent else asr["step"]
    asr_status = _track_status(
        asr["has_data"],
        asr_step_disp,
        f"best step {asr_step_disp}: {', '.join(asr_summary_parts)}",
    )
    asr_track1_rows = "\n".join(
        f"| `{key}` | {_fmt_pair((asr_bm.get(key) or {}).get('wer_pct'), (asr_bm.get(key) or {}).get('cer_pct'))} | "
        f"{_fmt_pair((asr_lat.get(key) or {}).get('wer_pct'), (asr_lat.get(key) or {}).get('cer_pct'))} | "
        f"{_fmt_pair((asr_best.get(key) or {}).get('wer_pct'), (asr_best.get(key) or {}).get('cer_pct'))} | "
        f"{_fmt_delta_pair((asr_bm.get(key) or {}).get('wer_pct'), (asr_bm.get(key) or {}).get('cer_pct'), (asr_best.get(key) or {}).get('wer_pct'), (asr_best.get(key) or {}).get('cer_pct'))} |"
        for key, _label in _asr_active_splits((asr_bm, asr_lat, asr_best))
    )

    doc_bm = doc["baseline_metrics"]
    doc_lat_ent = doc["latest_entry"] or {}
    doc_best_ent = doc["best_entry"] or {}
    doc_lat = doc_lat_ent.get("metrics") or {}
    doc_best = doc_best_ent.get("metrics") or {}
    doc_lat_step = _step_badge(doc_lat_ent)
    doc_best_step = _step_badge(doc_best_ent)
    doc_disp = doc_best if doc_best_ent else (doc_lat if doc_lat_ent else doc_bm)
    doc_ht = doc_disp.get("bn_htrd_real_test") or {}
    doc_pt = doc_disp.get("porcha_table_test") or {}
    doc_rx = doc_disp.get("bd_prescription_test") or {}
    doc_base_sc = _doc_composite_score(doc_bm) if doc_bm else None
    doc_lat_sc = _doc_composite_score(doc_lat) if doc_lat_ent else None
    doc_best_sc = _doc_composite_score(doc_best) if doc_best_ent else None
    doc_step_disp = doc_best_ent.get("step") if doc_best_ent else doc["step"]
    doc_status = _track_status(
        doc["has_data"],
        doc_step_disp,
        f"best step {doc_best_step}: score {_fmt_num(doc_best_sc, '', 4)}, HTRd CER {_fmt_num(doc_ht.get('cer_pct'), '%', 2)}, Porcha Cell F1 {_fmt_num(doc_pt.get('cell_f1'), '', 4)}, Rx Brand F1 {_fmt_num(doc_rx.get('brand_f1'), '', 4)}",
    )

    tts_ep0 = (tts["baseline_entry"] or {}).get("metrics") or {}
    tts_lat_ent = tts["latest_entry"] or {}
    tts_best_ent = tts["best_entry"] or {}
    tts_lat = tts_lat_ent.get("metrics") or {}
    tts_best = tts_best_ent.get("metrics") or {}
    tts_lat_ep = tts_lat_ent.get("epoch", "pending")
    tts_best_ep = tts_best_ent.get("epoch", "pending")
    tts_disp = tts_best if tts_best_ent else (tts_lat if tts_lat_ent else tts_ep0)
    tts_ep_num = tts_best_ent.get("epoch") if tts_best_ent else (tts_lat_ent.get("epoch", 0 if tts["baseline_entry"] else "pending"))
    tts_metric_summary = (
        f"best epoch {tts_ep_num}: Whisper RT-CER {_fmt_num(tts_disp.get('roundtrip_cer_pct'), '%', 2)}, "
        f"RT-WER {_fmt_num(tts_disp.get('roundtrip_wer_pct'), '%', 2)}"
    )
    if _has_finite_metric((tts_disp,), ("shobdo_asr_cer_pct", "shobdo_asr_wer_pct")):
        tts_metric_summary += (
            f", Shobdo-ASR CER {_fmt_num(tts_disp.get('shobdo_asr_cer_pct'), '%', 2)}, "
            f"WER {_fmt_num(tts_disp.get('shobdo_asr_wer_pct'), '%', 2)}"
        )
    tts_status = _track_status(
        tts["has_data"],
        tts_ep_num,
        tts_metric_summary,
    )
    tts_has_shobdo_rt = _has_finite_metric(
        (tts_ep0, tts_lat, tts_best, *(ent.get("metrics") or {} for ent in tts["history"])),
        ("shobdo_asr_wer_pct", "shobdo_asr_cer_pct"),
    )
    tts_shobdo_rows = ""
    if tts_has_shobdo_rt:
        tts_shobdo_rows = (
            f"\n| Shobdo-ASR Round-Trip WER | {_fmt_num(tts_ep0.get('shobdo_asr_wer_pct'), '%', 2)} | {_fmt_num(tts_lat.get('shobdo_asr_wer_pct'), '%', 2)} | {_fmt_num(tts_best.get('shobdo_asr_wer_pct'), '%', 2)} | {_fmt_delta(tts_ep0.get('shobdo_asr_wer_pct'), tts_best.get('shobdo_asr_wer_pct'), ' pp')} |"
            f"\n| Shobdo-ASR Round-Trip CER | {_fmt_num(tts_ep0.get('shobdo_asr_cer_pct'), '%', 2)} | {_fmt_num(tts_lat.get('shobdo_asr_cer_pct'), '%', 2)} | {_fmt_num(tts_best.get('shobdo_asr_cer_pct'), '%', 2)} | {_fmt_delta(tts_ep0.get('shobdo_asr_cer_pct'), tts_best.get('shobdo_asr_cer_pct'), ' pp')} |"
        )

    tts_sample_rows = _resolve_tts_sample_rows(tts, hf_tts_samples or [])
    tts_samples_block = ""
    if tts_sample_rows:
        best_sample_hdr = f"Best (`epoch_{tts_best_ep}`, 24 kHz)" if tts_best_ep != "pending" else "Best (24 kHz)"
        tts_samples_block = "\n" + "\n".join([
            "#### 24 kHz HF Evaluation Sample WAVs (`muhib-karim/shobdo-v3-tts`)",
            "",
            f"| Sample | Prompt | Epoch-0 Baseline (24 kHz) | {best_sample_hdr} |",
            "| :--- | :--- | :---: | :---: |",
            *(f"| {fn} | {prompt} | {base_lnk} | {best_lnk} |" for fn, prompt, base_lnk, best_lnk in tts_sample_rows),
        ]) + "\n"

    challenger_section = ""
    if challengers:
        ch_rows: list[str] = []
        if isinstance(challengers.get("asr_r64"), dict) and challengers["asr_r64"].get("has_data"):
            c = challengers["asr_r64"]
            cb = c["baseline_metrics"]
            ck_ent = c["best_entry"] or {}
            ck = ck_ent.get("metrics") or {}
            c_step = ck_ent.get("step", "pending")
            fl_b = cb.get("fleurs_bn_test") or {}
            fl_k = ck.get("fleurs_bn_test") or {}
            sb_b = cb.get("subakko_bd_test") or {}
            sb_k = ck.get("subakko_bd_test") or {}
            ch_rows.append(
                f"| `challengers/asr_r64` (LoRA `r=64`) | step `{c_step}` | "
                f"FLEURS WER {_fmt_num(fl_k.get('wer_pct'), '%', 2)} (delta {_fmt_delta(fl_b.get('wer_pct'), fl_k.get('wer_pct'), ' pp')}), "
                f"SUBAK WER {_fmt_num(sb_k.get('wer_pct'), '%', 2)} (delta {_fmt_delta(sb_b.get('wer_pct'), sb_k.get('wer_pct'), ' pp')}) |"
            )
        if isinstance(challengers.get("doc_hires"), dict) and challengers["doc_hires"].get("has_data"):
            c = challengers["doc_hires"]
            ck_ent = c["best_entry"] or {}
            ck = ck_ent.get("metrics") or {}
            c_step = _step_badge(ck_ent)
            c_sc = c.get("best_score")
            c_rx = ck.get("bd_prescription_test") or {}
            c_pt = ck.get("porcha_table_test") or {}
            ch_rows.append(
                f"| `challengers/doc_hires` | step `{c_step}` | "
                f"Composite {_fmt_num(c_sc, '', 4)}, Porcha F1 {_fmt_num(c_pt.get('cell_f1'), '', 4)}, "
                f"Rx Brand F1 {_fmt_num(c_rx.get('brand_f1'), '', 4)} |"
            )
        for tts_ch_key in ("tts_lowlr", "tts_17b", "tts_6k"):
            if isinstance(challengers.get(tts_ch_key), dict) and challengers[tts_ch_key].get("has_data"):
                c = challengers[tts_ch_key]
                ch_subdir = str(c.get("hf_subdir") or f"challengers/{tts_ch_key}").strip("/")
                cb = (c["baseline_entry"] or {}).get("metrics") or {}
                c_lat = c["latest_entry"] or {}
                ck_ent = c["best_entry"] or {}
                ck = ck_ent.get("metrics") or {}
                c_ep = ck_ent.get("epoch", "pending")
                c_lat_ep = c_lat.get("epoch", "pending")
                c_wav0 = f"[sample_00.wav]({_tts_hf_url(f'{ch_subdir}/samples/epoch_{c_ep}/sample_00.wav')})" if c_ep != "pending" else "pending"
                extra_sh = (
                    f", Shobdo-ASR CER {_fmt_num(ck.get('shobdo_asr_cer_pct'), '%', 2)}"
                    if _has_finite_metric((ck,), ("shobdo_asr_cer_pct",))
                    else ""
                )
                ch_rows.append(
                    f"| `{ch_subdir}` | best epoch `{c_ep}` (vs latest `{c_lat_ep}`) | "
                    f"Whisper CER {_fmt_num(ck.get('roundtrip_cer_pct'), '%', 2)} (delta {_fmt_delta(cb.get('roundtrip_cer_pct'), ck.get('roundtrip_cer_pct'), ' pp')}), "
                    f"WER {_fmt_num(ck.get('roundtrip_wer_pct'), '%', 2)}{extra_sh} ({c_wav0}) |"
                )
        if ch_rows:
            challenger_section = "\n" + "\n".join([
                "### Challenger Ablation Runs (`results/v3/{asr_r64,doc_hires,tts_lowlr,tts_17b,tts_6k}`)",
                "",
                "| Challenger | Best Selected Checkpoint | Best Metrics & Delta vs Base |",
                "| :--- | :---: | :--- |",
                *ch_rows,
            ]) + "\n"

    base_ok = bool(
        baselines
        and any(
            isinstance(v, dict) and v.get("status") == "ok"
            for v in {**(baselines.get("asr") or {}), **(baselines.get("doc") or {})}.values()
        )
    )
    base_status = "harvested" if base_ok else "pending"
    has_all_metrics = (
        bool(asr["has_data"] and asr["latest_entry"])
        and bool(doc["has_data"] and doc["latest_entry"])
        and bool(tts["has_data"] and tts["latest_entry"])
        and base_ok
    )
    harvest_mark = "x" if has_all_metrics else " "
    push_mark = "x" if pushed else " "

    asr_ext_lines: list[str] = []
    for mid, entry in sorted(((baselines or {}).get("asr") or {}).items()):
        if not isinstance(entry, dict) or entry.get("status") != "ok":
            continue
        em = entry.get("metrics") or {}
        fl = em.get("fleurs_bn_test") or {}
        sb = em.get("subakko_bd_test") or {}
        sn = em.get("subakko_noisy_5db") or {}
        asr_ext_lines.append(
            f"| `{mid}` | {_fmt_pair(fl.get('wer_pct'), fl.get('cer_pct'))} | "
            f"{_fmt_pair(sb.get('wer_pct'), sb.get('cer_pct'))} | "
            f"{_fmt_pair(sn.get('wer_pct'), sn.get('cer_pct'))} | "
            f"{_fmt_num(sb.get('rtf'), '', 4)} / {_fmt_num(sb.get('avg_latency_ms'), ' ms', 1)} |"
        )
    if not asr_ext_lines:
        asr_ext_lines.append("| `openai/whisper-medium` | pending | pending | pending | pending |")
        asr_ext_lines.append("| `openai/whisper-large-v3-turbo` | pending | pending | pending | pending |")

    md = f"""# Shobdo v3.0.0 Roadmap: Bangla Voice OS & Document/Prescription VLM

> **Version:** `{V3_VERSION}` | **Telemetry Sync:** `{now_utc}` | **Live Demo:** [Shobdo v3 Bangla Studio]({HF_SPACE_URL}) | **License:** Apache-2.0 (base models: MIT / Apache-2.0)

Shobdo v2.0.0 delivers 12 offline `<30 MB` ONNX edge modalities for browser WASM, CPU, and mobile. **Shobdo v3.0.0** adds a GPU/Cloud Flagship layer (**Bangla Voice OS** + **Document/Prescription/Porcha VLM**) trained on permissive corpora with strict zero-leakage evaluation splits, shared deterministic normalization (`shobdo_norm`), and Bangladesh pharmaceutical grounding (`shobdo_v3/pharma_bd.py`), deployed live on [Shobdo v3 Bangla Studio]({HF_SPACE_URL}).

---

## 1. v3.0.0 Architecture Overview

```mermaid
flowchart LR
    A["16 kHz Audio / Telephony 5 dB"] --> B["Shobdo-ASR-v3<br/>Whisper-large-v3-turbo LoRA"]
    B --> C["shobdo_norm (10-Stage Normalizer)"]
    D["Bangla Doc / Porcha / Rx Photo"] --> E["Shobdo-Doc-v3<br/>Qwen3-VL-4B-Instruct 4-bit QLoRA"]
    E --> F["Porcha HTML Table / HTRd Text"]
    E --> G["Rx JSON + pharma_bd Grounding<br/>(87 BD DGDA/MedEx Brands)"]
    G --> H["schedule_to_spoken_bangla()"]
    C --> I["Shobdo-TTS-v3<br/>Qwen3-TTS-12Hz (0.6B/1.7B) 24 kHz"]
    H --> I
```

### Core Packages & Training Fleet

| Component | Module / Script | Role in Shobdo v3 | Target Hub Repo |
| :--- | :--- | :--- | :--- |
| **Package & Registry** | `shobdo_v3/__init__.py` | `V3_VERSION`, `HF_REPOS`, and `ShobdoV3Engine` exports | `muhib-karim/shobdo` |
| **Runtime & CLI** | `shobdo_v3/runtime.py`, `shobdo/cli.py` | Lazy GPU/CPU loaders and `shobdo v3` CLI (`status`, `transcribe`, `read-doc`, `read-prescription`, `speak-clone`, `ground-med`, `explain-rx`) | `muhib-karim/shobdo` |
| **BD Pharma Grounding** | `shobdo_v3/pharma_bd.py` | 87-brand DGDA/MedEx catalog, `verify_and_ground_medicine()`, `schedule_to_spoken_bangla()` | `muhib-karim/shobdo` |
| **Bangla Doc Synthesizer** | `shobdo_v3/doc_synth.py` | Camera-degraded Bangladeshi prescriptions, Khatian/Porcha HTML tables, Sangraha docs | `muhib-karim/shobdo` |
| **Text Normalizer** | `shobdo_norm/` | 10-stage deterministic Bangla/currency/date/acronym/Banglish normalization | `muhib-karim/shobdo` |
| **Live Gradio Studio** | `hf_space/app.py` | Hosted 4-tab Gradio 5 UI (Prescription -> Bangla Voice, Porcha OCR, ASR, Voice Cloning) | [`muhib-karim/shobdo-v3-studio`]({HF_SPACE_URL}) |
| **Track 1: ASR Trainer** | `scripts/v3/train_asr_v3.py` | LoRA on `openai/whisper-large-v3-turbo` (`SUBAK.KO` + `IndicTTS` + `Ben-10` + `CommonVoice`) | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/{HF_REPOS["asr"]}) |
| **Track 2: Doc VLM Trainer** | `scripts/v3/train_doc_v3.py` | 4-bit NF4 QLoRA on `Qwen/Qwen3-VL-4B-Instruct` (`BN-HTRd`, `Bongabdo`, Porcha, Rx) | [`muhib-karim/shobdo-v3-doc`](https://huggingface.co/{HF_REPOS["doc"]}) |
| **Track 3: TTS Trainer** | `scripts/v3/train_tts_v3.py` | Zero-shot 24 kHz voice-clone fine-tuning on `Qwen3-TTS-12Hz-{{0.6B,1.7B}}-Base` | [`muhib-karim/shobdo-v3-tts`](https://huggingface.co/{HF_REPOS["tts"]}) |
| **Baseline Evaluator** | `scripts/v3/bench_v3_baselines.py` | Standalone zero-shot GPU eval (`whisper-medium`, `whisper-large-v3-turbo`, `Qwen3-VL-4B`) | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/{HF_REPOS["asr"]}) |
| **Card & Roadmap Publisher** | `scripts/v3/publish_v3_cards.py` | Reads `results/v3/*/eval_metrics.json`, selects best checkpoints, builds HF cards & syncs this roadmap | All 3 HF Hub repos |
| **Colab Fleet Launcher** | `scripts/v3/launch_v3_job.py` | Safe Colab launcher enforcing `>= 1600 CU` reserve and `<= 7` active VMs | Local orchestration |

---

## 2. Current Real Sprint Status & Harvested Metrics

> All numbers below are read directly from `results/v3/{{asr,doc,tts,baselines}}/eval_metrics.json`. Best checkpoints are selected from scored history (lowest `fleurs_bn_test.wer_pct` for ASR, highest `_doc_composite_score` for Doc, lowest `roundtrip_cer_pct` for TTS). Unharvested results are shown honestly as `pending`.

| Track | Hugging Face Repo | Base Model | Local Telemetry Status |
| :--- | :--- | :--- | :--- |
| **Shobdo-ASR-v3** | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/{HF_REPOS["asr"]}) | `{asr["base_model"]}` | {asr_status} |
| **Shobdo-Doc-v3** | [`muhib-karim/shobdo-v3-doc`](https://huggingface.co/{HF_REPOS["doc"]}) | `{doc["base_model"]}` | {doc_status} |
| **Shobdo-TTS-v3** | [`muhib-karim/shobdo-v3-tts`](https://huggingface.co/{HF_REPOS["tts"]}) | `{tts["base_model"]}` | {tts_status} |
| **V3 GPU Baselines** | [`baselines_v3.json`](https://huggingface.co/{HF_REPOS["asr"]}) | Whisper-medium / Turbo / Qwen3-VL-4B | {base_status} |
| **Live Gradio Space** | [`muhib-karim/shobdo-v3-studio`]({HF_SPACE_URL}) | Gradio 5 Interactive Studio | [Open Space]({HF_SPACE_URL}) |

### Track 1: Shobdo-ASR-v3 Held-Out WER / CER

| Split | Step-0 Base WER / CER | Latest Checkpoint WER / CER (step `{asr_lat_step}`) | Best Checkpoint WER / CER (step `{asr_best_step}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
{asr_track1_rows}

#### Standalone ASR Baselines (`results/v3/baselines/eval_metrics.json`)

| Model | `fleurs_bn_test` WER / CER | `subakko_bd_test` WER / CER | `subakko_noisy_5db` WER / CER | SUBAK.KO RTF / Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
{chr(10).join(asr_ext_lines)}

### Track 2: Shobdo-Doc-v3 Held-Out Handwriting, Porcha & 1200-Token Prescription Metrics

| Split & Metric | Step-0 Base (`Qwen3-VL-4B` NF4) | Latest Checkpoint (step `{doc_lat_step}`) | Best Checkpoint (step `{doc_best_step}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| Composite Score (`_doc_composite_score`, higher better) | {_fmt_num(doc_base_sc, "", 4)} | {_fmt_num(doc_lat_sc, "", 4)} | {_fmt_num(doc_best_sc, "", 4)} | {_fmt_delta(doc_base_sc, doc_best_sc, "", 4)} |
| `bn_htrd_real_test` CER / WER (lower better) | {_fmt_pair((doc_bm.get("bn_htrd_real_test") or {}).get("cer_pct"), (doc_bm.get("bn_htrd_real_test") or {}).get("wer_pct"))} | {_fmt_pair((doc_lat.get("bn_htrd_real_test") or {}).get("cer_pct"), (doc_lat.get("bn_htrd_real_test") or {}).get("wer_pct"))} | {_fmt_pair((doc_best.get("bn_htrd_real_test") or {}).get("cer_pct"), (doc_best.get("bn_htrd_real_test") or {}).get("wer_pct"))} | {_fmt_delta_pair((doc_bm.get("bn_htrd_real_test") or {}).get("cer_pct"), (doc_bm.get("bn_htrd_real_test") or {}).get("wer_pct"), (doc_best.get("bn_htrd_real_test") or {}).get("cer_pct"), (doc_best.get("bn_htrd_real_test") or {}).get("wer_pct"))} |
| `porcha_table_test` CER / `cell_f1` | {_fmt_pair((doc_bm.get("porcha_table_test") or {}).get("cer_pct"), (doc_bm.get("porcha_table_test") or {}).get("cell_f1"), "%", "", 2, 4)} | {_fmt_pair((doc_lat.get("porcha_table_test") or {}).get("cer_pct"), (doc_lat.get("porcha_table_test") or {}).get("cell_f1"), "%", "", 2, 4)} | {_fmt_pair((doc_best.get("porcha_table_test") or {}).get("cer_pct"), (doc_best.get("porcha_table_test") or {}).get("cell_f1"), "%", "", 2, 4)} | {_fmt_delta_pair((doc_bm.get("porcha_table_test") or {}).get("cer_pct"), (doc_bm.get("porcha_table_test") or {}).get("cell_f1"), (doc_best.get("porcha_table_test") or {}).get("cer_pct"), (doc_best.get("porcha_table_test") or {}).get("cell_f1"), " pp", "", 2, 4)} |
| `bd_prescription_test` (1200-token) JSON Valid % | {_fmt_num((doc_bm.get("bd_prescription_test") or {}).get("json_valid_pct"), "%", 2)} | {_fmt_num((doc_lat.get("bd_prescription_test") or {}).get("json_valid_pct"), "%", 2)} | {_fmt_num((doc_best.get("bd_prescription_test") or {}).get("json_valid_pct"), "%", 2)} | {_fmt_delta((doc_bm.get("bd_prescription_test") or {}).get("json_valid_pct"), (doc_best.get("bd_prescription_test") or {}).get("json_valid_pct"), " pp", 2)} |
| `bd_prescription_test` (1200-token) Brand F1 / Dosage F1 | {_fmt_pair((doc_bm.get("bd_prescription_test") or {}).get("brand_f1"), (doc_bm.get("bd_prescription_test") or {}).get("dosage_f1"), "", "", 4)} | {_fmt_pair((doc_lat.get("bd_prescription_test") or {}).get("brand_f1"), (doc_lat.get("bd_prescription_test") or {}).get("dosage_f1"), "", "", 4)} | {_fmt_pair((doc_best.get("bd_prescription_test") or {}).get("brand_f1"), (doc_best.get("bd_prescription_test") or {}).get("dosage_f1"), "", "", 4)} | {_fmt_delta_pair((doc_bm.get("bd_prescription_test") or {}).get("brand_f1"), (doc_bm.get("bd_prescription_test") or {}).get("dosage_f1"), (doc_best.get("bd_prescription_test") or {}).get("brand_f1"), (doc_best.get("bd_prescription_test") or {}).get("dosage_f1"), "", "", 4, 4)} |

### Track 3: Shobdo-TTS-v3 Round-Trip Intelligibility (`openai/whisper-large-v3-turbo`)

| Metric | Epoch-0 Baseline | Latest Checkpoint (Epoch `{tts_lat_ep}`) | Best Checkpoint (Epoch `{tts_best_ep}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| Whisper Round-Trip WER | {_fmt_num(tts_ep0.get("roundtrip_wer_pct"), "%", 2)} | {_fmt_num(tts_lat.get("roundtrip_wer_pct"), "%", 2)} | {_fmt_num(tts_best.get("roundtrip_wer_pct"), "%", 2)} | {_fmt_delta(tts_ep0.get("roundtrip_wer_pct"), tts_best.get("roundtrip_wer_pct"), " pp")} |
| Whisper Round-Trip CER | {_fmt_num(tts_ep0.get("roundtrip_cer_pct"), "%", 2)} | {_fmt_num(tts_lat.get("roundtrip_cer_pct"), "%", 2)} | {_fmt_num(tts_best.get("roundtrip_cer_pct"), "%", 2)} | {_fmt_delta(tts_ep0.get("roundtrip_cer_pct"), tts_best.get("roundtrip_cer_pct"), " pp")} |{tts_shobdo_rows}
| Valid Samples | {_fmt_num(tts_ep0.get("n_samples"))} | {_fmt_num(tts_lat.get("n_samples"))} | {_fmt_num(tts_best.get("n_samples"))} | {_fmt_delta(tts_ep0.get("n_samples"), tts_best.get("n_samples"), "", digits=0)} |
{tts_samples_block}{challenger_section}
---

## 3. Zero-Leakage & Licensing Hygiene

- **Audio zero-leakage:** Normalized `google/fleurs` (`bn_in/test`) and `SUST-CSE-Speech/SUBAK.KO` (`test`) utterances are registered in `held_texts` before any training shard (`SUBAK.KO` train, `IndicTTS`, `Ben-10`, `CommonVoice`) is accepted; `SUBAK.KO` YouTube rows (`"yt"` in `file_path`) are excluded across both training and evaluation.
- **Document zero-leakage:** Held-out `BN-HTRd` pages are isolated by both `source_id` (`held_sids`) and normalized label text (`held_texts`) prior to loading training shards. Synthetic Porcha and Prescription test splits use isolated seeds (`99002`, `99001`).
- **Permissive licensing:** All Shobdo v3 code and adapters are Apache-2.0 (`openai/whisper-large-v3-turbo` is MIT; `Qwen3-VL-4B-Instruct` and `Qwen3-TTS-12Hz` are Apache-2.0).

---

## 4. Reproducible Workflows

```bash
# 1. Run GPU baselines on Colab via launch_v3_job.py
python3 scripts/v3/launch_v3_job.py --account muhib --session shobdo-v3-bench --script scripts/v3/bench_v3_baselines.py --out-dir results/v3/baselines

# 2. Harvest real metrics from Hugging Face Hub and render Model Cards + Roadmap locally
python3 scripts/v3/publish_v3_cards.py --fetch-hf

# 3. Publish updated README.md model cards to all 3 Hugging Face repositories
python3 scripts/v3/publish_v3_cards.py --fetch-hf --push

# 4. Run Shobdo v3 CLI commands locally
shobdo v3 status
shobdo v3 transcribe docs/samples/audio/voice_bd_female.wav
shobdo v3 read-doc path/to/doc.jpg --mode auto
shobdo v3 read-prescription path/to/rx.jpg --ref-audio docs/samples/audio/voice_bd_female.wav --out-wav rx_out.wav
shobdo v3 speak-clone "আমি বাংলায় কথা বলছি।" --ref-audio docs/samples/audio/voice_bd_female.wav --out-wav tts_out.wav
```

---

## 5. Milestone Checklist

- [x] `shobdo_v3/` Bangla pharma grounding (`pharma_bd.py`), document/porcha/prescription synthesizer (`doc_synth.py`), and `ShobdoV3Engine` runtime (`runtime.py`)
- [x] `shobdo v3` CLI subcommands (`status`, `transcribe`, `read-doc`, `read-prescription`, `speak-clone`, `ground-med`, `explain-rx`)
- [x] `scripts/v3/train_asr_v3.py`, `scripts/v3/train_doc_v3.py`, `scripts/v3/train_tts_v3.py`, `scripts/v3/launch_v3_job.py`
- [x] `scripts/v3/bench_v3_baselines.py` standalone GPU baseline suite & strict finite JSON output
- [x] `scripts/v3/publish_v3_cards.py` dry card generation & `docs/SHOBDO_V3_ROADMAP.md` sync
- [{harvest_mark}] Harvest converged GPU `eval_metrics.json` across ASR, Doc, TTS, and Baselines
- [{push_mark}] Push final metric-backed model cards to Hugging Face Hub (`--fetch-hf --push`)
"""
    return _assert_no_em_dashes(md, "roadmap")


def _push_cards_to_hf(cards: dict[str, Path]) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --push. Install it or run with /tmp/shobdo_eval_venv/bin/python."
        ) from exc

    api = HfApi()
    for track, card_path in cards.items():
        repo_id = HF_REPOS[track]
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            commit_message=f"Update shobdo-v3-{track} model card ({V3_VERSION})",
        )
        print(f"[publish-v3] Pushed {card_path} -> {repo_id}/README.md", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help=f"Local v3 metrics dir (default: {DEFAULT_RESULTS_DIR})")
    p.add_argument("--out-cards-dir", type=Path, default=DEFAULT_CARDS_DIR, help=f"Output dir for generated README.md cards (default: {DEFAULT_CARDS_DIR})")
    p.add_argument("--roadmap-path", type=Path, default=DEFAULT_ROADMAP_PATH, help=f"Roadmap markdown output path (default: {DEFAULT_ROADMAP_PATH})")
    p.add_argument("--fetch-hf", action="store_true", help="Download missing eval_metrics.json files from HF Hub first")
    p.add_argument("--refresh-hf", action="store_true", help="Re-download eval_metrics.json from HF Hub even if local file exists")
    p.add_argument("--push", action="store_true", help="Upload generated README.md files to Hugging Face Hub repos")
    p.add_argument("--tracks", default="asr,doc,tts", help="Comma-separated cards to generate/push (default: asr,doc,tts)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = args.results_dir if args.results_dir.is_absolute() else (REPO_ROOT / args.results_dir)
    roadmap_path = args.roadmap_path if args.roadmap_path.is_absolute() else (REPO_ROOT / args.roadmap_path)

    if args.fetch_hf or args.refresh_hf:
        _fetch_from_hf(results_dir, refresh=bool(args.refresh_hf))

    asr_data = _read_json_safe(results_dir / "asr" / "eval_metrics.json")
    doc_data = _read_json_safe(results_dir / "doc" / "eval_metrics.json")
    tts_data = _read_json_safe(results_dir / "tts" / "eval_metrics.json")
    baselines_data = _read_json_safe(results_dir / "baselines" / "eval_metrics.json")

    asr_summary = _extract_asr_summary(asr_data, baselines_data)
    doc_summary = _extract_doc_summary(doc_data, baselines_data)
    tts_summary = _extract_tts_summary(tts_data)
    hf_tts_samples = _list_tts_hf_samples(bool(args.fetch_hf or args.refresh_hf))

    challengers: dict[str, Any] = {}
    asr_r64_data = _read_json_safe(results_dir / "asr_r64" / "eval_metrics.json")
    if asr_r64_data:
        challengers["asr_r64"] = _extract_asr_summary(asr_r64_data, baselines_data)
    doc_hires_data = _read_json_safe(results_dir / "doc_hires" / "eval_metrics.json")
    if doc_hires_data:
        challengers["doc_hires"] = _extract_doc_summary(doc_hires_data, baselines_data)
    for tts_ch_key in ("tts_lowlr", "tts_17b", "tts_6k"):
        tts_ch_data = _read_json_safe(results_dir / tts_ch_key / "eval_metrics.json")
        if tts_ch_data:
            challengers[tts_ch_key] = _extract_tts_summary(tts_ch_data)

    requested_tracks = [t.strip().lower() for t in str(args.tracks).split(",") if t.strip()]
    for t in requested_tracks:
        if t not in HF_REPOS:
            raise SystemExit(f"Unsupported track {t!r}; expected subset of {tuple(HF_REPOS)}")

    card_renderers = {
        "asr": lambda: render_asr_card(asr_summary, challengers=challengers or None),
        "doc": lambda: render_doc_card(doc_summary, challengers=challengers or None),
        "tts": lambda: render_tts_card(tts_summary, hf_tts_samples, challengers=challengers or None),
    }

    written_cards: dict[str, Path] = {}
    for track in requested_tracks:
        card_dir = args.out_cards_dir / track
        card_dir.mkdir(parents=True, exist_ok=True)
        card_path = card_dir / "README.md"
        card_text = card_renderers[track]()
        card_path.write_text(card_text, encoding="utf-8")
        written_cards[track] = card_path
        print(f"[publish-v3] Wrote {track} card -> {card_path} ({len(card_text):,} chars)", flush=True)

    roadmap_path.parent.mkdir(parents=True, exist_ok=True)
    roadmap_text = render_roadmap(
        asr_summary,
        doc_summary,
        tts_summary,
        baselines_data,
        pushed=bool(args.push),
        hf_tts_samples=hf_tts_samples,
        challengers=challengers or None,
    )
    roadmap_path.write_text(roadmap_text, encoding="utf-8")
    print(f"[publish-v3] Wrote roadmap -> {roadmap_path} ({len(roadmap_text):,} chars)", flush=True)

    if args.push:
        _push_cards_to_hf(written_cards)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
