#!/usr/bin/env python3
"""Generate and optionally publish Hugging Face Model Cards and docs/SHOBDO_V3_ROADMAP.md from real v3 metrics."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "v3"
DEFAULT_CARDS_DIR = Path("/tmp/shobdo_v3_cards")
DEFAULT_ROADMAP_PATH = REPO_ROOT / "docs" / "SHOBDO_V3_ROADMAP.md"


def _resolve_hf_token() -> str | None:
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        tok = (os.environ.get(env_key) or "").strip()
        if tok:
            return tok
    token_files = [
        os.environ.get("SHOBDO_HF_TOKEN_FILE", ""),
        str(Path.home() / ".cache" / "huggingface" / "token"),
        "/home/ubuntu/.cache/huggingface/token",
    ]
    for fp in token_files:
        try:
            if fp and Path(fp).is_file():
                tok = Path(fp).read_text(encoding="utf-8").strip()
                if tok:
                    return tok
        except OSError:
            continue
    return None

try:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from shobdo_v3.runtime import HF_REPOS as _RUNTIME_HF_REPOS, V3_VERSION as _RUNTIME_V3_VERSION

    HF_REPOS: dict[str, str] = dict(_RUNTIME_HF_REPOS)
    V3_VERSION = _RUNTIME_V3_VERSION
except Exception:
    HF_REPOS = {
        "asr": "muhib-karim/shobdo-v3-asr",
        "asr_mobile": "muhib-karim/shobdo-v3-asr-mobile",
        "doc": "muhib-karim/shobdo-v3-doc",
        "tts": "muhib-karim/shobdo-v3-tts",
    }
    V3_VERSION = "3.0.0-alpha.1"

_V35_EXTRA_REPOS: dict[str, str] = {
    "asr_ctc": "muhib-karim/shobdo-v3-asr-ctc",
    "asr_qwen": "muhib-karim/shobdo-v3-asr-qwen",
    "rescorer": "muhib-karim/shobdo-v3-rescorer",
}
_ALL_REPOS: dict[str, str] = {**HF_REPOS, **_V35_EXTRA_REPOS}
CORPUS_DATASET_REPO = "muhib-karim/shobdo-v3-asr-corpus"


def _pharma_catalog_count() -> int:
    try:
        from shobdo_v3.pharma_bd import BD_MEDICINES

        return len(BD_MEDICINES)
    except Exception:
        return 334


def _render_hf_model_index(
    name: str,
    task_type: str,
    results: list[dict[str, Any]],
) -> str:
    """Render HF Hub ``model-index`` YAML block with verified finite eval_results only."""
    lines = [
        "model-index:",
        f"  - name: {name}",
        "    results:",
    ]
    if not results:
        lines.extend([
            "      - task:",
            f"          type: {task_type}",
            "        dataset:",
            f"          name: {CORPUS_DATASET_REPO}",
            f"          type: {CORPUS_DATASET_REPO}",
            "        metrics: []",
        ])
        return "\n".join(lines)
    for group in results:
        metrics_list = [m for m in (group.get("metrics") or []) if _finite_float(m.get("value")) is not None]
        if not metrics_list:
            continue
        lines.extend([
            "      - task:",
            f"          type: {task_type}",
            "        dataset:",
            f"          name: {group['dataset_name']}",
            f"          type: {group['dataset_type']}",
        ])
        if group.get("split"):
            lines.append(f"          split: {group['split']}")
        lines.append("        metrics:")
        for met in metrics_list:
            val_f = float(met["value"])
            lines.extend([
                f"          - type: {met['type']}",
                f"            value: {val_f:.4f}" if met.get("digits") == 4 else f"            value: {val_f:.2f}",
                f"            name: {met['name']}",
            ])
    return "\n".join(lines)


def _asr_model_index_groups(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    split_meta = (
        ("fleurs_bn_test", "FLEURS bn_in test", "google/fleurs", "test"),
        ("subakko_bd_test", "SUBAK.KO bn-BD test", "SUST-CSE-Speech/SUBAK.KO", "test"),
        ("subakko_noisy_5db", "SUBAK.KO Telephony 5 dB", "SUST-CSE-Speech/SUBAK.KO", "noisy_5db"),
        ("ben10_dialect_test", "Ben-10 Regional BD Dialect", "bengaliAI/Ben-10", "test"),
        ("commonvoice_bn_test", "Common Voice bn test", "fsicoli/common_voice_22_0", "test"),
    )
    groups: list[dict[str, Any]] = []
    for key, dname, dtype, split in split_meta:
        ent = metrics.get(key)
        if not isinstance(ent, dict):
            continue
        mets: list[dict[str, Any]] = []
        wer = _finite_float(ent.get("wer_pct"))
        cer = _finite_float(ent.get("cer_pct"))
        if wer is not None:
            mets.append({"type": "wer", "value": wer, "name": f"WER ({key})"})
        if cer is not None:
            mets.append({"type": "cer", "value": cer, "name": f"CER ({key})"})
        if mets:
            groups.append({"dataset_name": dname, "dataset_type": dtype, "split": split, "metrics": mets})
    return groups


def _render_citation_section(repo_id: str, model_label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", model_label.lower()).strip("_") or "model"
    return f"""## Citation

If you use `{repo_id}` in research or production, please cite Shobdo:

```bibtex
@misc{{shobdo2026_{slug},
  author       = {{Muhib Karim}},
  title        = {{{model_label}: Clean-Room Apache-2.0 Bangla Model (Shobdo v3.5)}},
  year         = {{2026}},
  howpublished = {{\\url{{https://huggingface.co/{repo_id}}}}},
  note         = {{Code: https://github.com/muhib-karim/shobdo}}
}}
```
"""

HF_SPACE_URL = "https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio"
OFFLINE_DICTATION_DOC_URL = "https://github.com/muhib-karim/shobdo/blob/main/docs/OFFLINE_MOBILE_DICTATION.md"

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
        (HF_REPOS["asr"], "offline_exports.json", results_dir / "asr" / "offline_exports.json"),
        (HF_REPOS["asr_mobile"], "eval_metrics.json", results_dir / "asr_mobile" / "eval_metrics.json"),
        (HF_REPOS["asr_mobile"], "offline_exports.json", results_dir / "asr_mobile" / "offline_exports.json"),
        (HF_REPOS["doc"], "eval_metrics.json", results_dir / "doc" / "eval_metrics.json"),
        (HF_REPOS["tts"], "eval_metrics.json", results_dir / "tts" / "eval_metrics.json"),
        (HF_REPOS["asr"], "baselines_v3.json", results_dir / "baselines" / "eval_metrics.json"),
        (HF_REPOS["asr"], "challengers/asr_r64/eval_metrics.json", results_dir / "asr_r64" / "eval_metrics.json"),
        (HF_REPOS["asr"], "challengers/asr_v4_r64/eval_metrics.json", results_dir / "asr_v4_r64" / "eval_metrics.json"),
        (HF_REPOS["doc"], "challengers/doc_hires/eval_metrics.json", results_dir / "doc_hires" / "eval_metrics.json"),
        (HF_REPOS["tts"], "challengers/tts_lowlr/eval_metrics.json", results_dir / "tts_lowlr" / "eval_metrics.json"),
        (HF_REPOS["tts"], "challengers/tts_17b/eval_metrics.json", results_dir / "tts_17b" / "eval_metrics.json"),
        (HF_REPOS["tts"], "challengers/tts_6k/eval_metrics.json", results_dir / "tts_6k" / "eval_metrics.json"),
        (HF_REPOS["tts"], "challengers/tts_v4_polish/eval_metrics.json", results_dir / "tts_v4_polish" / "eval_metrics.json"),
        (HF_REPOS["tts"], "challengers/tts_v4_scale/eval_metrics.json", results_dir / "tts_v4_scale" / "eval_metrics.json"),
        (_V35_EXTRA_REPOS["asr_ctc"], "eval_metrics.json", results_dir / "asr_w2vbert" / "eval_metrics.json"),
        (_V35_EXTRA_REPOS["asr_qwen"], "eval_metrics.json", results_dir / "asr_qwen17b" / "eval_metrics.json"),
        (_V35_EXTRA_REPOS["rescorer"], "eval_metrics.json", results_dir / "asr_kenlm" / "eval_metrics.json"),
        (HF_REPOS["asr"], "baselines_v3.json", results_dir / "sota_baselines" / "baselines_v3.json"),
        (HF_REPOS["asr"], "nbest_rescore_metrics.json", results_dir / "asr_rescore" / "nbest_rescore_metrics.json"),
        (HF_REPOS["asr"], "ensemble_eval_metrics.json", results_dir / "asr_ensemble" / "eval_metrics.json"),
    ]
    hf_tok = _resolve_hf_token()
    for repo_id, remote_name, local_path in targets:
        if local_path.is_file() and not refresh:
            print(f"[publish-v3] Using existing {local_path}", flush=True)
            continue
        try:
            dl_path = Path(hf_hub_download(repo_id=repo_id, filename=remote_name, repo_type="model", force_download=bool(refresh), token=hf_tok))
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

        files = HfApi(token=_resolve_hf_token()).list_repo_files(HF_REPOS["tts"], repo_type="model")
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


def _parse_epoch(val: Any, default: float = -1.0) -> float:
    if isinstance(val, bool):
        return float(default)
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else float(default)
    if isinstance(val, str):
        s = val.strip()
        m_mid = re.fullmatch(r"e(\d+)_s(\d+)", s, flags=re.IGNORECASE)
        if m_mid:
            e_num = int(m_mid.group(1))
            s_num = int(m_mid.group(2))
            if e_num >= 1:
                return float(e_num - 1) + min(0.999, max(0.001, s_num / 100000.0))
            return 0.001
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        if m:
            try:
                f = float(m.group(0))
                return f if math.isfinite(f) else float(default)
            except ValueError:
                return float(default)
    return float(default)


def _tts_sample_tag(ent: dict[str, Any] | None) -> str:
    """Resolve the Hugging Face `samples/{tag}/` directory name for a TTS checkpoint entry."""
    if not isinstance(ent, dict) or not ent:
        return ""
    explicit = str(ent.get("sample_tag") or "").strip().strip("/")
    if explicit:
        return explicit
    ep_raw = ent.get("epoch")
    if isinstance(ep_raw, str):
        s = ep_raw.strip().strip("/")
        if re.fullmatch(r"e\d+_s\d+", s, flags=re.IGNORECASE):
            return s
        if s.startswith("epoch_"):
            return s
    ep_num = _parse_epoch(ep_raw, -1.0)
    if ep_num == 0.0:
        return "epoch_0_baseline"
    if ep_num > 0.0:
        if abs(ep_num - round(ep_num)) < 1e-6:
            return f"epoch_{int(round(ep_num))}"
        opt_steps = _parse_int(ent.get("opt_steps"), -1)
        if opt_steps > 0:
            return f"e{int(math.floor(ep_num)) + 1}_s{opt_steps}"
        return f"epoch_{ep_raw}"
    return ""


def _doc_composite_score(metrics: dict[str, Any]) -> float:
    """Unified Doc VLM composite score in [0, 1] matching autoresearch_v3.py & build_paper_v35_tables.py."""
    if not isinstance(metrics, dict):
        return 0.0
    rx = metrics.get("bd_prescription_test") or {}
    pt = metrics.get("porcha_table_test") or {}
    ht = metrics.get("bn_htrd_real_test") or {}
    ht_cer = _finite_float(ht.get("cer_pct"))
    ht_acc = max(0.0, min(1.0, (100.0 - (100.0 if ht_cer is None else ht_cer)) / 100.0))
    cell_f1 = _finite_float(pt.get("cell_f1")) or 0.0
    brand_f1 = _finite_float(rx.get("brand_f1")) or 0.0
    dosage_f1 = _finite_float(rx.get("dosage_f1")) or 0.0
    json_valid = _finite_float(rx.get("json_valid_pct")) or 0.0
    rx_j_frac = max(0.0, min(1.0, json_valid / 100.0))
    return round(0.25 * ht_acc + 0.30 * cell_f1 + 0.20 * brand_f1 + 0.15 * dosage_f1 + 0.10 * rx_j_frac, 4)


def _merge_baseline_metrics(ext_metrics: Any, step0_entry: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if isinstance(ext_metrics, dict):
        merged.update(ext_metrics)
    if step0_entry and isinstance(step0_entry.get("metrics"), dict):
        merged.update(step0_entry["metrics"])
    return merged


def _extract_asr_summary(
    asr_data: dict[str, Any] | None,
    baselines_data: dict[str, Any] | None,
    *,
    default_base_model: str = "openai/whisper-large-v3-turbo",
    track: str | None = None,
) -> dict[str, Any]:
    base_model = str((asr_data or {}).get("base_model") or default_base_model)
    resolved_track = str((asr_data or {}).get("track") or track or ("asr_mobile" if "whisper-small" in base_model.lower() else "asr"))
    training_mode = str((asr_data or {}).get("training_mode") or ("full_finetune" if resolved_track == "asr_mobile" else "lora"))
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
        "track": resolved_track,
        "training_mode": training_mode,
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

    best_tag = _tts_sample_tag(best_ent)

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


def _infer_export_format(fmt_raw: str, rel_path: str) -> str:
    fmt_l = fmt_raw.strip().lower()
    rel_l = rel_path.strip().lower()
    probe = f"{fmt_l} {rel_l}"
    if any(tok in probe for tok in ("ct2", "ctranslate2", "faster-whisper", "faster_whisper")):
        return "faster-whisper (CTranslate2 INT8)"
    if "onnx" in probe:
        return "ONNX Runtime"
    if fmt_l == "ggml" or rel_l.endswith(".bin"):
        return "whisper.cpp GGML"
    if fmt_l == "gguf" or rel_l.endswith(".gguf") or "gguf" in probe:
        return "whisper.cpp GGUF"
    if "merged" in probe or "safetensors" in probe:
        return "Merged HF Safetensors"
    return fmt_raw.strip() or "Offline Export"


def _infer_export_quant(item: dict[str, Any], name: str, rel_path: str) -> str:
    explicit = str(item.get("quant") or item.get("quantization") or item.get("dtype") or item.get("precision") or "").strip()
    if explicit:
        return explicit
    probe = f"{name} {rel_path}".lower()
    for q in ("q4_k_m", "q4_k", "q5_0", "q5_1", "q8_0", "int8", "fp16", "float16", "fp32", "float32"):
        if q in probe:
            return q
    return "standard"


def _extract_offline_export_rows(offline_exports: dict[str, Any] | None, repo_id: str) -> list[dict[str, str]]:
    if not isinstance(offline_exports, dict):
        return []
    target_repo = str(offline_exports.get("hf_repo") or repo_id).strip() or repo_id
    raw_items: list[dict[str, Any]] = []
    for container_key in ("artifacts", "exports", "files"):
        val = offline_exports.get(container_key)
        if isinstance(val, list):
            raw_items.extend(x for x in val if isinstance(x, dict))
        elif isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, dict):
                    raw_items.append({"_key": str(k), **v})
                elif isinstance(v, str):
                    raw_items.append({"_key": str(k), "path": v})
    if not raw_items:
        for group_key in ("gguf", "ggml", "ctranslate2", "ct2", "onnx", "merged"):
            val = offline_exports.get(group_key)
            if isinstance(val, dict):
                raw_items.append({"_key": group_key, **val})
            elif isinstance(val, list):
                raw_items.extend({"_key": group_key, **x} for x in val if isinstance(x, dict))

    rows: list[dict[str, str]] = []
    for item in raw_items:
        if str(item.get("status") or "").strip().lower() in ("failed", "error", "skipped"):
            continue
        rel_path = str(
            item.get("path_in_repo")
            or item.get("rel_path")
            or item.get("hf_path")
            or item.get("path")
            or item.get("filename")
            or item.get("file")
            or ""
        ).strip().lstrip("./")
        url = str(item.get("url") or item.get("download_url") or item.get("hf_url") or "").strip()
        if not rel_path and not url:
            continue
        is_dir = bool(item.get("is_dir")) or (bool(rel_path) and "." not in Path(rel_path).name)
        if not url and rel_path:
            action = "tree" if is_dir else "resolve"
            url = f"https://huggingface.co/{target_repo}/{action}/main/{rel_path}"
        name = str(item.get("name") or item.get("filename") or (Path(rel_path).name if rel_path else "") or item.get("_key") or "artifact").strip()
        fmt = _infer_export_format(
            str(item.get("format") or item.get("kind") or item.get("backend") or item.get("type") or item.get("_key") or ""),
            rel_path or name,
        )
        quant = _infer_export_quant(item, name, rel_path)
        size_mb = _finite_float(item.get("mb"))
        if size_mb is None:
            size_mb = _finite_float(item.get("size_mb"))
        if size_mb is None:
            size_bytes = _finite_float(item.get("bytes"))
            if size_bytes is None:
                size_bytes = _finite_float(item.get("size_bytes"))
            if size_bytes is not None:
                size_mb = size_bytes / (1024.0 * 1024.0)
        size_str = f"{size_mb:.1f} MB" if size_mb is not None else (str(item.get("size") or "").strip() or "pending")
        sha_short = str(item.get("sha256") or "").strip()[:12]
        if sha_short:
            size_str = f"{size_str} (`{sha_short}`)"
        runtime_target = str(item.get("target") or item.get("platform") or item.get("runtime") or item.get("notes") or "").strip()
        if not runtime_target:
            if "GGUF" in fmt or "GGML" in fmt:
                runtime_target = "iOS / Android / MacWhisper / whisper.cpp"
            elif "CTranslate2" in fmt:
                runtime_target = "Desktop CPU / GPU (`faster-whisper`)"
            elif "ONNX" in fmt:
                runtime_target = "Cross-platform ONNX Runtime / mobile"
            else:
                runtime_target = "Hugging Face Transformers / PyTorch"
        rows.append({
            "name": _strip_em_dashes(name),
            "format": _strip_em_dashes(fmt),
            "quant": _strip_em_dashes(quant),
            "size": _strip_em_dashes(size_str),
            "url": url,
            "target": _strip_em_dashes(runtime_target),
            "action_label": "Browse Files" if is_dir else "Download",
        })
    return rows


def _render_offline_downloads_section(
    repo_id: str,
    offline_exports: dict[str, Any] | None,
    *,
    heading_level: str = "##",
) -> str:
    rows = _extract_offline_export_rows(offline_exports, repo_id)
    lines = [
        f"{heading_level} One-Click Offline Mobile & Desktop Downloads (GGUF/GGML, faster-whisper CTranslate2 INT8, ONNX)",
        "",
        f"> **100% Offline Dictation Setup Guide (iOS, Android, macOS, Linux, Windows):** Read [docs/OFFLINE_MOBILE_DICTATION.md]({OFFLINE_DICTATION_DOC_URL}) or browse [`{repo_id}` files](https://huggingface.co/{repo_id}/tree/main).",
        "",
    ]
    if rows:
        lines.extend([
            "| Artifact | Format / Runtime | Quantization | Size | One-Click Download | Target Devices |",
            "| :--- | :--- | :---: | :---: | :---: | :--- |",
        ])
        for r in rows:
            lines.append(
                f"| `{r['name']}` | {r['format']} | `{r['quant']}` | {r['size']} | [{r['action_label']}]({r['url']}) | {r['target']} |"
            )
    else:
        lines.extend([
            "Offline quantized artifacts (`offline_exports.json`) are exported by `scripts/v3/export_asr_mobile.py` once checkpoint training converges; follow [docs/OFFLINE_MOBILE_DICTATION.md]({doc_url}) for ready-to-run commands:".format(doc_url=OFFLINE_DICTATION_DOC_URL),
            "",
            "| Export Target | Format / Runtime | Quantizations | Hub Download Location | Setup Guide |",
            "| :--- | :--- | :---: | :---: | :--- |",
            f"| `whisper.cpp` / WhisperKit / MacWhisper | GGUF / GGML | `q4_k`, `q5_0`, `q8_0` | [Browse `{repo_id}`](https://huggingface.co/{repo_id}/tree/main) (pending export) | [docs/OFFLINE_MOBILE_DICTATION.md]({OFFLINE_DICTATION_DOC_URL}) |",
            f"| `faster-whisper` Desktop / Server | CTranslate2 | `int8` | [Browse `{repo_id}`](https://huggingface.co/{repo_id}/tree/main) (pending export) | [docs/OFFLINE_MOBILE_DICTATION.md]({OFFLINE_DICTATION_DOC_URL}) |",
            f"| Cross-Platform Edge | ONNX (`encoder` / `decoder`) | `int8` / `fp32` | [Browse `{repo_id}`](https://huggingface.co/{repo_id}/tree/main) (pending export) | [docs/OFFLINE_MOBILE_DICTATION.md]({OFFLINE_DICTATION_DOC_URL}) |",
        ])
    lines.append("")
    return "\n".join(lines)


def _build_asr_benchmark_rows(asr: dict[str, Any], *, include_n: bool) -> list[str]:
    base_m = asr["baseline_metrics"]
    lat_m = (asr["latest_entry"] or {}).get("metrics") or {}
    best_m = (asr["best_entry"] or {}).get("metrics") or {}
    rows: list[str] = []
    for key, label in _asr_active_splits((base_m, lat_m, best_m)):
        bm = base_m.get(key) or {}
        lm = lat_m.get(key) or {}
        km = best_m.get(key) or {}
        base_str = _fmt_pair(bm.get("wer_pct"), bm.get("cer_pct"))
        lat_str = _fmt_pair(lm.get("wer_pct"), lm.get("cer_pct"))
        best_str = _fmt_pair(km.get("wer_pct"), km.get("cer_pct"))
        delta_str = _fmt_delta_pair(bm.get("wer_pct"), bm.get("cer_pct"), km.get("wer_pct"), km.get("cer_pct"))
        if include_n:
            n_val = km.get("n") or lm.get("n") or bm.get("n")
            n_str = str(n_val) if n_val is not None else "pending"
            rows.append(f"| {label} | {n_str} | {base_str} | {lat_str} | {best_str} | {delta_str} |")
        else:
            rows.append(f"| `{key}` | {base_str} | {lat_str} | {best_str} | {delta_str} |")
    return rows


def _weighted_4split_wer(metrics: dict[str, Any] | None) -> float | None:
    if not isinstance(metrics, dict):
        return None
    weights = (
        ("fleurs_bn_test", 0.35),
        ("subakko_bd_test", 0.35),
        ("subakko_noisy_5db", 0.15),
        ("ben10_dialect_test", 0.15),
    )
    total_w = 0.0
    weighted_sum = 0.0
    for sp, w in weights:
        ent = metrics.get(sp)
        if not isinstance(ent, dict):
            continue
        wer = _finite_float(ent.get("wer_pct"))
        if wer is not None:
            weighted_sum += w * wer
            total_w += w
    if total_w <= 0.0:
        return None
    return round(weighted_sum / total_w, 2)


def _best_step_by_composite(data: dict[str, Any] | None) -> tuple[Any, dict[str, Any], float | None]:
    if not isinstance(data, dict):
        return "pending", {}, None
    if isinstance(data.get("splits"), dict) and not data.get("history"):
        splits = data["splits"]
        comp = _finite_float(data.get("composite_wer_pct")) or _weighted_4split_wer(splits)
        return data.get("step", "rescore"), splits, round(comp, 2) if comp is not None else None
    hist = [h for h in (data.get("history") or []) if isinstance(h, dict)]
    trained = [h for h in hist if _parse_int(h.get("step"), 0) > 0]
    cands = trained
    if not cands and isinstance(data.get("latest"), dict):
        cands = [data["latest"]]
    if not cands and hist:
        cands = hist
    best_ent: dict[str, Any] | None = None
    best_comp: float | None = None
    best_key: tuple[float, float, int] | None = None
    for ent in cands:
        m = ent.get("metrics") or {}
        comp = _weighted_4split_wer(m)
        if comp is None:
            continue
        fl = _finite_float((m.get("fleurs_bn_test") or {}).get("wer_pct"))
        key = (comp, fl if fl is not None else float("inf"), -_parse_int(ent.get("step"), 0))
        if best_key is None or key < best_key:
            best_key = key
            best_ent = ent
            best_comp = comp
    if best_ent is None:
        return "pending", {}, None
    return best_ent.get("step", "pending"), (best_ent.get("metrics") or {}), best_comp


def _pick_best_candidate(paths: list[Path]) -> dict[str, Any] | None:
    best_info: dict[str, Any] | None = None
    for p in paths:
        data = _read_json_safe(p)
        if not data:
            continue
        step, metrics, comp = _best_step_by_composite(data)
        if not metrics:
            continue
        info = {
            "path": p,
            "data": data,
            "step": step,
            "metrics": metrics,
            "composite_wer": comp,
            "base_model": str(data.get("base_model") or ""),
        }
        if best_info is None:
            best_info = info
        elif comp is not None and (best_info["composite_wer"] is None or comp < best_info["composite_wer"]):
            best_info = info
    return best_info


def _load_ecosystem_metrics(results_dir: Path) -> dict[str, Any]:
    sota_candidates = [
        results_dir / "v3-sota-bench-02" / "eval_metrics.json",
        results_dir / "sota_baselines" / "eval_metrics.json",
        results_dir / "sota_baselines" / "baselines_v3.json",
        results_dir / "baselines" / "eval_metrics.json",
    ]
    sota_data: dict[str, Any] | None = None
    sota_source = ""
    sota_ok_n = -1
    for sp in sota_candidates:
        d = _read_json_safe(sp)
        if not d:
            continue
        asr_map = d.get("asr") or {}
        ok_n = sum(1 for v in asr_map.values() if isinstance(v, dict) and v.get("status") == "ok")
        if ok_n > sota_ok_n:
            sota_ok_n = ok_n
            sota_data = d
            sota_source = sp.parent.name + "/" + sp.name

    flagship = _pick_best_candidate([
        results_dir / "v3-asr-root-v6-m1-m2-m1" / "eval_metrics.json",
        results_dir / "asr" / "eval_metrics.json",
    ])
    mobile = _pick_best_candidate([results_dir / "asr_mobile" / "eval_metrics.json"])
    w2vbert = _pick_best_candidate([
        results_dir / "v3-w2vbert-01-m3" / "eval_metrics.json",
        results_dir / "asr_w2vbert" / "eval_metrics.json",
    ])
    qwen17b = _pick_best_candidate([results_dir / "asr_qwen17b" / "eval_metrics.json"])
    ensemble = _pick_best_candidate([results_dir / "asr_ensemble" / "eval_metrics.json"])
    rescore = _pick_best_candidate([
        results_dir / "asr_rescore" / "nbest_rescore_metrics.json",
        results_dir / "asr_rescore" / "eval_metrics.json",
    ])
    kenlm_data = _read_json_safe(results_dir / "asr_kenlm" / "eval_metrics.json")

    return {
        "flagship": flagship,
        "mobile": mobile,
        "w2vbert": w2vbert,
        "qwen17b": qwen17b,
        "ensemble": ensemble,
        "rescore": rescore,
        "kenlm": kenlm_data,
        "sota_data": sota_data,
        "sota_source": sota_source,
        "sota_ok_count": max(0, sota_ok_n),
    }


def _fmt_wer_cell(metrics: dict[str, Any], split_key: str) -> str:
    ent = metrics.get(split_key)
    if not isinstance(ent, dict):
        return "pending"
    return _fmt_num(ent.get("wer_pct"), "%", 2)


def _render_ecosystem_sota_section(ecosystem: dict[str, Any] | None, *, heading_level: str = "##") -> str:
    if not isinstance(ecosystem, dict):
        return ""
    model_rows: list[str] = []
    specs = (
        ("flagship", f"Shobdo-ASR-v3 Flagship (`{HF_REPOS['asr']}`)"),
        ("mobile", f"Shobdo-ASR-v3 Mobile (`{HF_REPOS['asr_mobile']}`)"),
        ("w2vbert", f"Shobdo-ASR-v3 W2V-BERT 2.0 CTC (`{_V35_EXTRA_REPOS['asr_ctc']}`)"),
        ("qwen17b", f"Shobdo-ASR-v3 Qwen3-ASR-1.7B (`{_V35_EXTRA_REPOS['asr_qwen']}`)"),
        ("ensemble", "Shobdo-ASR-v3 ROVER Ensemble (`asr_ensemble`)"),
        ("rescore", "Shobdo-ASR-v3 N-best KenLM + ROVER (`asr_rescore`)"),
    )
    for key, label in specs:
        info = ecosystem.get(key)
        if not isinstance(info, dict):
            continue
        m = info.get("metrics") or {}
        comp_s = _fmt_num(info.get("composite_wer"), "%", 2)
        step_s = str(info.get("step", "pending"))
        model_rows.append(
            f"| {label} | `{step_s}` | {comp_s} | {_fmt_wer_cell(m, 'fleurs_bn_test')} | "
            f"{_fmt_wer_cell(m, 'subakko_bd_test')} | {_fmt_wer_cell(m, 'subakko_noisy_5db')} | "
            f"{_fmt_wer_cell(m, 'ben10_dialect_test')} | {_fmt_wer_cell(m, 'commonvoice_bn_test')} |"
        )

    kenlm_note = ""
    klm = ecosystem.get("kenlm")
    if isinstance(klm, dict) and not klm.get("dry_run", False):
        lines_u = klm.get("lines_used")
        lines_s = f"{int(lines_u):,}" if isinstance(lines_u, (int, float)) and not isinstance(lines_u, bool) else "pending"
        vocab_u = klm.get("vocab_size")
        vocab_s = f"{int(vocab_u):,}" if isinstance(vocab_u, (int, float)) and not isinstance(vocab_u, bool) else "pending"
        kenlm_note = (
            f"\n- **5-gram KenLM Rescorer (`{_V35_EXTRA_REPOS['rescorer']}`):** "
            f"order=`{klm.get('order', 5)}`, lines=`{lines_s}`, vocab=`{vocab_s}`, "
            f"binary=`{_fmt_num(klm.get('klm_mb'), ' MB', 2)}`.\n"
        )

    sota_rows: list[tuple[float, str]] = []
    sota_data = ecosystem.get("sota_data") or {}
    for mid, entry in (sota_data.get("asr") or {}).items():
        if not isinstance(entry, dict) or entry.get("status") != "ok":
            continue
        em = entry.get("metrics") or {}
        comp = _weighted_4split_wer(em)
        sort_k = comp if comp is not None else float("inf")
        sota_rows.append((
            sort_k,
            f"| `{mid}` | {_fmt_num(comp, '%', 2)} | {_fmt_wer_cell(em, 'fleurs_bn_test')} | "
            f"{_fmt_wer_cell(em, 'subakko_bd_test')} | {_fmt_wer_cell(em, 'subakko_noisy_5db')} | "
            f"{_fmt_wer_cell(em, 'ben10_dialect_test')} | {_fmt_wer_cell(em, 'commonvoice_bn_test')} |",
        ))
    sota_rows.sort(key=lambda pair: pair[0])

    if not model_rows and not sota_rows and not kenlm_note:
        return ""

    h_sub = heading_level + "#"
    parts = [
        f"{heading_level} Shobdo v3.5 Multi-Architecture Ecosystem & 6/6 Head-to-Head SOTA Leaderboard",
        "",
        "All numbers below are loaded directly from real evaluation JSON artifacts (composite WER uses weights `0.35` FLEURS + `0.35` SUBAK.KO + `0.15` Noisy 5 dB + `0.15` Ben-10, re-normalized over available splits). Lower is better.",
        "",
    ]
    if model_rows:
        parts.extend([
            f"{h_sub} Shobdo v3.5 Multi-Architecture Family",
            "",
            "| System / HF Repo | Best Step | Composite WER | `fleurs_bn_test` | `subakko_bd_test` | `subakko_noisy_5db` | `ben10_dialect_test` | `commonvoice_bn_test` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            *model_rows,
            kenlm_note.rstrip(),
            "",
        ])
    if sota_rows:
        sota_src = ecosystem.get("sota_source") or "v3-sota-bench-02/eval_metrics.json"
        parts.extend([
            f"{h_sub} External SOTA Baselines ({len(sota_rows)}/{len(sota_rows)} Head-to-Head, `{sota_src}`)",
            "",
            "| External Baseline Model | Composite WER | `fleurs_bn_test` | `subakko_bd_test` | `subakko_noisy_5db` | `ben10_dialect_test` | `commonvoice_bn_test` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            *(row for _k, row in sota_rows),
            "",
        ])
    return "\n".join(parts) + "\n"


def render_asr_card(
    asr: dict[str, Any],
    challengers: dict[str, Any] | None = None,
    *,
    track: str | None = None,
    offline_exports: dict[str, Any] | None = None,
    ecosystem: dict[str, Any] | None = None,
) -> str:
    base_model = asr["base_model"]
    resolved_track = str(track or asr.get("track") or ("asr_mobile" if "whisper-small" in base_model.lower() else "asr"))
    repo_id = HF_REPOS.get(resolved_track, HF_REPOS["asr"])
    training_mode = str(asr.get("training_mode") or ("full_finetune" if resolved_track == "asr_mobile" else "lora"))
    is_mobile = resolved_track == "asr_mobile"
    is_full_ft = training_mode == "full_finetune"

    base_m = asr["baseline_metrics"]
    lat_ent = asr["latest_entry"] or {}
    best_ent = asr["best_entry"] or {}
    lat_m = lat_ent.get("metrics") or {}
    best_m = best_ent.get("metrics") or {}
    lat_step = lat_ent.get("step", "pending")
    best_step = best_ent.get("step", "pending")

    rows = _build_asr_benchmark_rows(asr, include_n=True)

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
        if is_mobile:
            ext_rows.append("| `openai/whisper-small` | pending | pending | pending | pending |")
        ext_rows.append("| `openai/whisper-medium` | pending | pending | pending | pending |")
        ext_rows.append("| `openai/whisper-large-v3-turbo` | pending | pending | pending | pending |")

    challenger_blocks: list[str] = []
    if not is_mobile:
        for ch_key, default_desc in (("asr_r64", "LoRA `r=64`"), ("asr_v4_r64", "Wave-4 LoRA `r=64`")):
            c_sum = (challengers or {}).get(ch_key)
            if not isinstance(c_sum, dict) or not c_sum.get("has_data"):
                continue
            c_subdir = str(c_sum.get("hf_subdir") or f"challengers/{ch_key}").strip("/")
            c_lora = c_sum.get("lora_r")
            c_desc = f"LoRA `r={c_lora}`" if c_lora else default_desc
            c_bm = c_sum["baseline_metrics"]
            c_best = c_sum["best_entry"] or {}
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
            challenger_blocks.append(f"""### Challenger Run (`{c_subdir}`, {c_desc}, step `{c_step}`)

| Held-Out Split | Step-0 Base WER / CER | Best `{ch_key}` WER / CER (step `{c_step}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: |
{chr(10).join(c_rows)}

""")
    challenger_block = "".join(challenger_blocks)

    offline_block = _render_offline_downloads_section(repo_id, offline_exports, heading_level="##")
    ecosystem_block = _render_ecosystem_sota_section(ecosystem, heading_level="##") if not is_mobile else ""

    lib_name = "transformers" if is_full_ft else "peft"
    extra_tags = (
        "  - mobile-asr\n  - offline-asr\n  - gguf\n  - ggml\n  - ctranslate2\n  - onnx"
        if is_mobile
        else "  - lora\n  - peft\n  - gguf\n  - ctranslate2\n  - onnx"
    )
    title = f"Shobdo-ASR-v3-Mobile (`{repo_id}`)" if is_mobile else f"Shobdo-ASR-v3 (`{repo_id}`)"
    intro_line = (
        f"**Shobdo-ASR-v3-Mobile** (`{V3_VERSION}`) is a full-finetuned `{base_model}` (244M parameters) model built for 100% offline mobile and desktop Bangla (`bn-BD`, `bn-IN`), regional dialect, Banglish code-mixed, and noisy telephony (`300-3400 Hz`, `5 dB` SNR) dictation via `whisper.cpp` (GGUF/GGML), `faster-whisper` (CTranslate2 INT8), and ONNX Runtime."
        if is_mobile
        else f"**Shobdo-ASR-v3** (`{V3_VERSION}`) is a LoRA PEFT adapter (with merged GGUF/GGML, CTranslate2 INT8, and ONNX exports) over `{base_model}` built for high-accuracy Bangladeshi (`bn-BD`), Indian (`bn-IN`), regional dialect, Banglish code-mixed, and noisy telephony (`300-3400 Hz`, `5 dB` SNR) Bangla automatic speech recognition."
    )
    scope_line = (
        f"- **Full fine-tuning for offline deployment:** All encoder and decoder weights of `{base_model}` are updated directly (`--full-finetune --source-balanced --include-fleurs-train`), so mobile/desktop conversions (`whisper.cpp` GGML/GGUF, `faster-whisper` CTranslate2 INT8, ONNX) run without adapter merging. Use the unmodified `{base_model}` base model for unrelated languages."
        if is_full_ft
        else f"- **Not a 99-language general Whisper replacement:** Training adapts attention and MLP projections (`q_proj, k_proj, v_proj, out_proj, fc1, fc2`) specifically for Bangla phonetics, telephony degradation, and `SpecAugment` robustness. Use the unmodified `{base_model}` base model for unrelated languages."
    )
    python_snippet = (
        f"""```python
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

model_id = "{repo_id}"

processor = WhisperProcessor.from_pretrained(model_id, language="bn", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda").eval()

wav, sr = sf.read("docs/samples/audio/voice_bd_female.wav", dtype="float32")
feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", dtype=torch.float16)
with torch.inference_mode():
    ids = model.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=440)
print(processor.batch_decode(ids, skip_special_tokens=True)[0])
```"""
        if is_full_ft
        else f"""```python
import soundfile as sf
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

base_id = "{base_model}"
adapter_id = "{repo_id}"

processor = WhisperProcessor.from_pretrained(adapter_id, language="bn", task="transcribe")
base = WhisperForConditionalGeneration.from_pretrained(base_id, torch_dtype=torch.float16).to("cuda")
model = PeftModel.from_pretrained(base, adapter_id).eval()

wav, sr = sf.read("docs/samples/audio/voice_bd_female.wav", dtype="float32")
feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", dtype=torch.float16)
with torch.inference_mode():
    ids = model.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=440)
print(processor.batch_decode(ids, skip_special_tokens=True)[0])
```"""
    )

    asr_model_index = _render_hf_model_index(
        "Shobdo-ASR-v3-Mobile" if is_mobile else "Shobdo-ASR-v3",
        "automatic-speech-recognition",
        _asr_model_index_groups(best_m),
    )
    citation_block = _render_citation_section(repo_id, "Shobdo-ASR-v3-Mobile" if is_mobile else "Shobdo-ASR-v3")

    md = f"""---
license: apache-2.0
language:
  - bn
  - en
library_name: {lib_name}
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
{extra_tags}
  - telephony-asr
  - shobdo
  - shobdo-v3
datasets:
  - muhib-karim/shobdo-v3-asr-corpus
  - amithm3/shrutilipi
  - SUST-CSE-Speech/SUBAK.KO
  - fsicoli/common_voice_22_0
  - SPRINGLab/IndicTTS_Bengali
  - bengaliAI/Ben-10
  - fsicoli/common_voice_17_0
  - google/fleurs
metrics:
  - wer
  - cer
{asr_model_index}
---

# {title}

{intro_line}

> **Live Demo:** Try {"Shobdo-ASR-v3-Mobile" if is_mobile else "Shobdo-ASR-v3"} in [Shobdo v3 Bangla Studio (Free HF Static Space)]({HF_SPACE_URL}).

{offline_block}
## Honest Scope & Intended Use

- **Primary language scope:** Spoken Bangla (`bn-BD`, `bn-IN`, regional Bangladeshi dialects) and Bangla-English code-mixed speech transcribed into Unicode NFC Bangla (`language="bn"`, `task="transcribe"`).
{scope_line}
- **Zero-leakage evaluation:** Normalized text hashes from `google/fleurs` (`bn_in/test`), `SUST-CSE-Speech/SUBAK.KO` (`test`), `bengaliAI/Ben-10` held-out, and `fsicoli/common_voice_17_0` (`bn/test`) are excluded from all training shards (`SUBAK.KO` YouTube split also excluded).

## Evaluation Benchmarks (Baseline vs Best Checkpoint)

Latest checkpoint step: `{lat_step}` | Best `fleurs_bn_test` checkpoint step: `{best_step}`

| Held-Out Split | N | Step-0 Base WER / CER | Latest Checkpoint WER / CER (step `{lat_step}`) | Best Checkpoint WER / CER (step `{best_step}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(rows)}

{hist_block}{challenger_block}### Standalone GPU Baselines (`baselines_v3.json`)

| Baseline Model | `fleurs_bn_test` WER / CER | `subakko_bd_test` WER / CER | `subakko_noisy_5db` WER / CER | SUBAK.KO RTF / Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
{chr(10).join(ext_rows)}

{ecosystem_block}## Sample Audio & Interactive Space

- **Interactive Studio:** [Shobdo v3 Bangla Studio (Free HF Static Space)]({HF_SPACE_URL})
- **Offline Mobile & Desktop Dictation Guide:** [docs/OFFLINE_MOBILE_DICTATION.md]({OFFLINE_DICTATION_DOC_URL})
- **Repository showcase clips (24 kHz WAV, resampled to 16 kHz for ASR):**
  - [voice_bd_female.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_bd_female.wav) (`docs/samples/audio/voice_bd_female.wav`)
  - [voice_bd_male.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_bd_male.wav) (`docs/samples/audio/voice_bd_male.wav`)
  - [voice_in_female.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_in_female.wav) (`docs/samples/audio/voice_in_female.wav`)
  - [voice_in_male.wav](https://github.com/muhib-karim/shobdo/blob/main/docs/samples/audio/voice_in_male.wav) (`docs/samples/audio/voice_in_male.wav`)
- **Held-out evaluation sets:** `google/fleurs` (`bn_in/test`), `SUST-CSE-Speech/SUBAK.KO` (`test` clean + deterministic `5 dB` telephony noise), `bengaliAI/Ben-10` (regional dialect held-out), and `fsicoli/common_voice_17_0` (`bn` held-out).

## Usage

### `shobdo v3` CLI

```bash
shobdo v3 transcribe docs/samples/audio/voice_bd_female.wav --hf-repo {repo_id}
```

### Python (`transformers`{"" if is_full_ft else " + `peft`"})

{python_snippet}

## License & Provenance

- **{"Weights" if is_full_ft else "Adapter"} & Shobdo v3 code:** Apache-2.0 (`muhib-karim/shobdo`).
- **Base model:** `{base_model}` (MIT License, OpenAI).
- **Training datasets (permissive only):** `muhib-karim/shobdo-v3-asr-corpus` (pre-packed clean-room shards), `amithm3/shrutilipi` (Apache-2.0 mirror of CC-BY-4.0 Shrutilipi), `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0, YouTube split excluded), `fsicoli/common_voice_22_0` (CC0-1.0), `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `bengaliAI/Ben-10` (CC0-1.0), `fsicoli/common_voice_17_0` (CC0-1.0), and `google/fleurs` (`bn_in` train+validation with `held_texts` zero-leakage guard; `bn_in/test` strictly held out for evaluation).

{citation_block}"""
    return _assert_no_em_dashes(md, f"{resolved_track}_card")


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

Best checkpoint is selected by `_doc_composite_score = 0.25 * max(0, 1 - htrd_cer / 100) + 0.30 * cell_f1 + 0.20 * brand_f1 + 0.15 * dosage_f1 + 0.10 * (json_valid_pct / 100)` (unified with `autoresearch_v3.py` and `build_paper_v35_tables.py`).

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

    pharma_count = _pharma_catalog_count()
    doc_index_groups: list[dict[str, Any]] = []
    ht_best = best_m.get("bn_htrd_real_test") or {}
    pt_best = best_m.get("porcha_table_test") or {}
    rx_best = best_m.get("bd_prescription_test") or {}
    if _finite_float(ht_best.get("cer_pct")) is not None:
        doc_index_groups.append({
            "dataset_name": "BN-HTRd Real Handwritten",
            "dataset_type": "Reza2kn/bangla-ocr-double-benchmark",
            "split": "test",
            "metrics": [{"type": "cer", "value": float(ht_best["cer_pct"]), "name": "CER (bn_htrd_real_test)"}],
        })
    if _finite_float(pt_best.get("cell_f1")) is not None:
        doc_index_groups.append({
            "dataset_name": "Porcha Land-Record Tables",
            "dataset_type": "shobdo_v3/doc_synth",
            "split": "test",
            "metrics": [
                {"type": "cer", "value": float(pt_best["cer_pct"]), "name": "CER (porcha_table_test)"}
                if _finite_float(pt_best.get("cer_pct")) is not None else {},
                {"type": "f1", "value": float(pt_best["cell_f1"]), "digits": 4, "name": "HTML cell_f1"},
            ],
        })
    if _finite_float(rx_best.get("brand_f1")) is not None:
        doc_index_groups.append({
            "dataset_name": "Bangladeshi Prescriptions (1200-tok)",
            "dataset_type": "shobdo_v3/doc_synth",
            "split": "test",
            "metrics": [
                {"type": "f1", "value": float(rx_best["brand_f1"]), "digits": 4, "name": "brand_f1"},
                {"type": "f1", "value": float(rx_best["dosage_f1"]), "digits": 4, "name": "dosage_f1"}
                if _finite_float(rx_best.get("dosage_f1")) is not None else {},
            ],
        })
    doc_model_index = _render_hf_model_index("Shobdo-Doc-v3", "image-text-to-text", doc_index_groups)
    doc_citation = _render_citation_section(HF_REPOS["doc"], "Shobdo-Doc-v3")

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
{doc_model_index}
---

# Shobdo-Doc-v3 (`{HF_REPOS["doc"]}`)

**Shobdo-Doc-v3** (`{V3_VERSION}`) is a 4-bit NF4 QLoRA adapter over `{base_model}` tailored for Bangladeshi document intelligence: (1) full-page handwritten Bangla OCR (`BN-HTRd` + `Bongabdo`), (2) Bangladeshi land-record Khatian/Porcha HTML `<table>` extraction, and (3) Bangladeshi medical prescription JSON parsing grounded to the `shobdo_v3.pharma_bd` DGDA/MedEx medicine catalog (`{pharma_count}` entries) with spoken Bangla dosage schedules.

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

{doc_citation}"""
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
    best_tag = _tts_sample_tag(best_ent)
    tts_history = tts["history"]
    best_in_tts_hist = bool(best_ent) and any(ent is best_ent for ent in tts_history)
    for ent in tts_history:
        em = ent.get("metrics") or {}
        ep_val = ent.get("epoch", "pending")
        ep_num = _parse_epoch(ep_val, -1.0)
        is_best = bool(best_ent) and (ent is best_ent if best_in_tts_hist else abs(ep_num - _parse_epoch(best_ep, -3.0)) < 1e-6)
        tag_str = str(ent.get("sample_tag") or "").strip()
        if ep_num == 0.0:
            ep_label = "Epoch 0 (Base)"
        elif is_best and ep_num > 0.0:
            ep_label = f"Epoch {ep_val} (`{tag_str}`, Best)" if tag_str else f"Epoch {ep_val} (Best)"
        else:
            ep_label = f"Epoch {ep_val} (`{tag_str}`)" if tag_str else f"Epoch {ep_val}"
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
        best_col_hdr = f"Best (`{best_tag}`, 24 kHz)" if best_tag else "Best Checkpoint (24 kHz)"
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
    for ch_key in ("tts_lowlr", "tts_17b", "tts_6k", "tts_v4_polish", "tts_v4_scale"):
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
        c_best_tag = _tts_sample_tag(c_best_ent)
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
        c_best_wav_tag = f"`{c_best_tag}`" if c_best_tag else "`pending`"
        ch_blocks.append(f"""### Challenger Run (`{ch_subdir}`, Best Epoch `{c_best_ep}` vs Latest Epoch `{c_lat_ep}`)

Selected by lowest `roundtrip_cer_pct` {c_sel_note}:

| Metric | Epoch-0 Base | Latest (Epoch `{c_lat_ep}`) | Best (Epoch `{c_best_ep}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| Whisper Round-Trip WER | {_fmt_num(c_ep0.get('roundtrip_wer_pct'), '%', 2)} | {_fmt_num(c_lat_m.get('roundtrip_wer_pct'), '%', 2)} | {_fmt_num(c_best_m.get('roundtrip_wer_pct'), '%', 2)} | {_fmt_delta(c_ep0.get('roundtrip_wer_pct'), c_best_m.get('roundtrip_wer_pct'), ' pp')} |
| Whisper Round-Trip CER | {_fmt_num(c_ep0.get('roundtrip_cer_pct'), '%', 2)} | {_fmt_num(c_lat_m.get('roundtrip_cer_pct'), '%', 2)} | {_fmt_num(c_best_m.get('roundtrip_cer_pct'), '%', 2)} | {_fmt_delta(c_ep0.get('roundtrip_cer_pct'), c_best_m.get('roundtrip_cer_pct'), ' pp')} |{c_shobdo_rows}

- Best `{ch_subdir}` 24 kHz WAVs ({c_best_wav_tag}): {c_sample_links}

""")
    challenger_block = "".join(ch_blocks)

    eval_protocol_note = (
        "evaluated round-trip via dual evaluators: `openai/whisper-large-v3-turbo` (`language=\"bn\"`) and fine-tuned `Shobdo-ASR-v3`."
        if has_shobdo_rt
        else "evaluated round-trip via `openai/whisper-large-v3-turbo` (`language=\"bn\"`)."
    )

    tts_mets: list[dict[str, Any]] = []
    if _finite_float(best_m.get("roundtrip_cer_pct")) is not None:
        tts_mets.append({"type": "cer", "value": float(best_m["roundtrip_cer_pct"]), "name": "Whisper Round-Trip CER"})
    if _finite_float(best_m.get("shobdo_asr_cer_pct")) is not None:
        tts_mets.append({"type": "cer", "value": float(best_m["shobdo_asr_cer_pct"]), "name": "Shobdo-ASR Round-Trip CER"})
    tts_model_index = _render_hf_model_index(
        "Shobdo-TTS-v3",
        "text-to-speech",
        [{"dataset_name": "Shobdo 6-prompt round-trip eval", "dataset_type": "SUST-CSE-Speech/SUBAK.KO", "split": "test", "metrics": tts_mets}]
        if tts_mets else [],
    )
    tts_citation = _render_citation_section(HF_REPOS["tts"], "Shobdo-TTS-v3")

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
{tts_model_index}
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

{tts_citation}"""
    return _assert_no_em_dashes(md, "tts_card")


def _summarize_asr_track_status(summary: dict[str, Any]) -> tuple[str, str, str, str]:
    bm = summary["baseline_metrics"]
    lat_ent = summary["latest_entry"] or {}
    best_ent = summary["best_entry"] or {}
    lat = lat_ent.get("metrics") or {}
    best = best_ent.get("metrics") or {}
    lat_step = str(lat_ent.get("step", "pending"))
    best_step = str(best_ent.get("step", "pending"))
    disp = best if best_ent else (lat if lat_ent else bm)
    fl = disp.get("fleurs_bn_test") or {}
    sb = disp.get("subakko_bd_test") or {}
    parts = [
        f"FLEURS WER {_fmt_num(fl.get('wer_pct'), '%', 2)}",
        f"SUBAK WER {_fmt_num(sb.get('wer_pct'), '%', 2)}",
    ]
    if isinstance(disp.get("ben10_dialect_test"), dict):
        parts.append(f"Ben-10 WER {_fmt_num(disp['ben10_dialect_test'].get('wer_pct'), '%', 2)}")
    if isinstance(disp.get("commonvoice_bn_test"), dict):
        parts.append(f"CV-bn WER {_fmt_num(disp['commonvoice_bn_test'].get('wer_pct'), '%', 2)}")
    step_disp = best_step if best_ent else summary["step"]
    return lat_step, best_step, str(step_disp), ", ".join(parts)


def render_asr_ctc_card(ecosystem: dict[str, Any] | None = None) -> str:
    repo_id = _V35_EXTRA_REPOS["asr_ctc"]
    info = (ecosystem or {}).get("w2vbert") if isinstance(ecosystem, dict) else None
    step_s = str(info.get("step", "pending")) if isinstance(info, dict) else "pending"
    comp_s = _fmt_num(info.get("composite_wer"), "%", 2) if isinstance(info, dict) else "pending"
    m = (info.get("metrics") or {}) if isinstance(info, dict) else {}
    rows = "\n".join(
        f"| `{sp}` | {_fmt_num((m.get(sp) or {}).get('wer_pct'), '%', 2)} | {_fmt_num((m.get(sp) or {}).get('cer_pct'), '%', 2)} | {_fmt_num((m.get(sp) or {}).get('n'))} |"
        for sp in ("fleurs_bn_test", "subakko_bd_test", "subakko_noisy_5db", "ben10_dialect_test", "commonvoice_bn_test")
    )
    ctc_model_index = _render_hf_model_index(
        "Shobdo-ASR-v3-CTC",
        "automatic-speech-recognition",
        _asr_model_index_groups(m),
    )
    ctc_citation = _render_citation_section(repo_id, "Shobdo-ASR-v3-CTC")
    md = f"""---
license: apache-2.0
language:
  - bn
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model:
  - facebook/w2v-bert-2.0
tags:
  - bangla
  - bengali
  - asr
  - ctc
  - w2v-bert
  - kenlm
  - onnx
  - shobdo
  - shobdo-v3
datasets:
  - muhib-karim/shobdo-v3-asr-corpus
  - amithm3/shrutilipi
  - SUST-CSE-Speech/SUBAK.KO
  - fsicoli/common_voice_22_0
  - bengaliAI/Ben-10
  - google/fleurs
metrics:
  - wer
  - cer
{ctc_model_index}
---

# Shobdo-ASR-v3-CTC (`{repo_id}`)

**Shobdo-ASR-v3-CTC** (`{V3_VERSION}`) is a native Bengali CTC speech recognition model fine-tuned from `facebook/w2v-bert-2.0` (MIT License) with optional 5-gram KenLM beam rescoring ([`{_V35_EXTRA_REPOS['rescorer']}`](https://huggingface.co/{_V35_EXTRA_REPOS['rescorer']})) and dynamic INT8 ONNX export support.

## Best Evaluated Checkpoint (Step `{step_s}`, Composite WER `{comp_s}`)

| Held-Out Split | WER | CER | N |
| :--- | :---: | :---: | :---: |
{rows}

## Usage

```python
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

model_id = "{repo_id}"
processor = Wav2Vec2BertProcessor.from_pretrained(model_id)
model = Wav2Vec2BertForCTC.from_pretrained(model_id).eval()
```

## License & Provenance

- **Model & Shobdo v3 code:** Apache-2.0 (`muhib-karim/shobdo`).
- **Base model:** `facebook/w2v-bert-2.0` (MIT License, Meta).
- **Zero-leakage splits:** Evaluated on the same 5 held-out Bengali splits as Shobdo-ASR-v3.

{ctc_citation}"""
    return _assert_no_em_dashes(md, "asr_ctc_card")


def render_asr_qwen_card(ecosystem: dict[str, Any] | None = None) -> str:
    repo_id = _V35_EXTRA_REPOS["asr_qwen"]
    info = (ecosystem or {}).get("qwen17b") if isinstance(ecosystem, dict) else None
    step_s = str(info.get("step", "pending")) if isinstance(info, dict) else "pending"
    comp_s = _fmt_num(info.get("composite_wer"), "%", 2) if isinstance(info, dict) else "pending"
    m = (info.get("metrics") or {}) if isinstance(info, dict) else {}
    rows = "\n".join(
        f"| `{sp}` | {_fmt_num((m.get(sp) or {}).get('wer_pct'), '%', 2)} | {_fmt_num((m.get(sp) or {}).get('cer_pct'), '%', 2)} | {_fmt_num((m.get(sp) or {}).get('n'))} |"
        for sp in ("fleurs_bn_test", "subakko_bd_test", "subakko_noisy_5db", "ben10_dialect_test", "commonvoice_bn_test")
    )
    qwen_model_index = _render_hf_model_index(
        "Shobdo-ASR-v3-Qwen",
        "automatic-speech-recognition",
        _asr_model_index_groups(m),
    )
    qwen_citation = _render_citation_section(repo_id, "Shobdo-ASR-v3-Qwen")
    md = f"""---
license: apache-2.0
language:
  - bn
  - en
library_name: peft
pipeline_tag: automatic-speech-recognition
base_model:
  - Qwen/Qwen3-ASR-1.7B
tags:
  - bangla
  - bengali
  - asr
  - qwen3-asr
  - lora
  - peft
  - shobdo
  - shobdo-v3
datasets:
  - muhib-karim/shobdo-v3-asr-corpus
  - amithm3/shrutilipi
  - SUST-CSE-Speech/SUBAK.KO
  - fsicoli/common_voice_22_0
  - bengaliAI/Ben-10
  - google/fleurs
metrics:
  - wer
  - cer
{qwen_model_index}
---

# Shobdo-ASR-v3-Qwen (`{repo_id}`)

**Shobdo-ASR-v3-Qwen** (`{V3_VERSION}`) is a LoRA PEFT adapter fine-tuned on `Qwen/Qwen3-ASR-1.7B` (Apache-2.0) for Bengali and code-mixed automatic speech recognition, serving as a diverse non-Whisper architecture in the Shobdo v3.5 multi-architecture ecosystem.

## Best Evaluated Checkpoint (Step `{step_s}`, Composite WER `{comp_s}`)

| Held-Out Split | WER | CER | N |
| :--- | :---: | :---: | :---: |
{rows}

## License & Provenance

- **Adapter & Shobdo v3 code:** Apache-2.0 (`muhib-karim/shobdo`).
- **Base model:** `Qwen/Qwen3-ASR-1.7B` (Apache-2.0, Alibaba Qwen Team).
- **Zero-leakage splits:** Evaluated on the same 5 held-out Bengali splits as Shobdo-ASR-v3.

{qwen_citation}"""
    return _assert_no_em_dashes(md, "asr_qwen_card")


def render_rescorer_card(ecosystem: dict[str, Any] | None = None) -> str:
    repo_id = _V35_EXTRA_REPOS["rescorer"]
    klm = (ecosystem or {}).get("kenlm") if isinstance(ecosystem, dict) else None
    order_s = str(klm.get("order", 5)) if isinstance(klm, dict) else "5"
    lines_u = klm.get("lines_used") if isinstance(klm, dict) else None
    lines_s = f"{int(lines_u):,}" if isinstance(lines_u, (int, float)) and not isinstance(lines_u, bool) else "pending"
    vocab_u = klm.get("vocab_size") if isinstance(klm, dict) else None
    vocab_s = f"{int(vocab_u):,}" if isinstance(vocab_u, (int, float)) and not isinstance(vocab_u, bool) else "pending"
    size_s = _fmt_num(klm.get("klm_mb"), " MB", 2) if isinstance(klm, dict) else "pending"
    gen_s = str(klm.get("generated_at_utc") or "pending") if isinstance(klm, dict) else "pending"
    rescorer_mets: list[dict[str, Any]] = []
    if isinstance(klm, dict) and _finite_float(klm.get("klm_mb")) is not None:
        rescorer_mets.append({"type": "model_size_mb", "value": float(klm["klm_mb"]), "name": "Binary Size (MB)"})
    rescorer_model_index = _render_hf_model_index(
        "Shobdo-v3-Rescorer",
        "fill-mask",
        [{"dataset_name": "Clean-room Bengali Prose", "dataset_type": "ai4bharat/sangraha", "split": "train", "metrics": rescorer_mets}]
        if rescorer_mets else [],
    )
    rescorer_citation = _render_citation_section(repo_id, "Shobdo-v3-Rescorer")
    md = f"""---
license: apache-2.0
language:
  - bn
tags:
  - bangla
  - bengali
  - kenlm
  - language-model
  - asr-rescoring
  - shobdo
  - shobdo-v3
datasets:
  - ai4bharat/sangraha
  - ai4bharat/IndicCorpV2
  - nahid-hub/BanglaGEC
{rescorer_model_index}
---

# Shobdo-v3-Rescorer (`{repo_id}`)

**Shobdo-v3-Rescorer** (`{V3_VERSION}`) provides a quantized {order_s}-gram Bengali KenLM trie (`kenlm/bangla_5gram.klm`) and unigram list (`kenlm/unigrams.txt`) trained on clean-room Bengali prose with held-out zero-leakage filtering for N-best Whisper rescoring, ROVER fusion, and W2V-BERT CTC beam decoding.

## Artifact Telemetry (`eval_metrics.json`)

| Metric | Value |
| :--- | :---: |
| N-gram Order | `{order_s}` |
| Clean-Room Lines Used | `{lines_s}` |
| Vocabulary Size | `{vocab_s}` |
| Quantized Binary Size | `{size_s}` |
| Generated UTC | `{gen_s}` |

## Usage

```python
from huggingface_hub import hf_hub_download
import kenlm

klm_path = hf_hub_download("{repo_id}", "kenlm/bangla_5gram.klm")
lm = kenlm.Model(klm_path)
print(lm.score("বাংলাদেশ একটি সুন্দর দেশ", bos=True, eos=True))
```

## License & Provenance

- **Rescorer artifact & build script:** Apache-2.0 (`muhib-karim/shobdo`, `scripts/v3/build_bangla_kenlm_v3.py`).
- **Leakage guard:** Normalized sentences from all held-out evaluation splits are excluded before KenLM estimation.

{rescorer_citation}"""
    return _assert_no_em_dashes(md, "rescorer_card")


def render_corpus_dataset_card(corpus_metrics: dict[str, Any] | None = None) -> str:
    """Render HF Dataset Card README.md for ``muhib-karim/shobdo-v3-asr-corpus``."""
    cm = corpus_metrics if isinstance(corpus_metrics, dict) else {}
    total_hours = _fmt_num(cm.get("total_hours"), " h", 2)
    utts_val = cm.get("total_utts")
    total_utts = f"{int(utts_val):,}" if isinstance(utts_val, (int, float)) and not isinstance(utts_val, bool) else "pending"
    gen_utc = str(cm.get("generated_at_utc") or "pending")
    citation = _render_citation_section(CORPUS_DATASET_REPO, "Shobdo-v3-ASR-Corpus")
    md = f"""---
license: cc-by-4.0
language:
  - bn
  - en
task_categories:
  - automatic-speech-recognition
pretty_name: Shobdo v3 Clean-Room Bengali ASR Corpus
tags:
  - bangla
  - bengali
  - asr
  - parquet
  - flac
  - clean-room
  - shobdo
  - shobdo-v3
size_categories:
  - 100K<n<1M
---

# Shobdo v3 Clean-Room Bengali ASR Corpus (`{CORPUS_DATASET_REPO}`)

Pre-packed 16 kHz mono FLAC Parquet training shards (`train/*.parquet`) and five locked 100-utterance held-out evaluation splits (`eval/*.parquet`) built by `scripts/v3/pack_asr_corpus_v3.py` with strict zero-leakage normalized text deduplication and permissive-only provenance (`data/provenance_registry.json`).

## Corpus Summary (`eval_metrics.json`)

| Field | Value |
| :--- | :---: |
| Total Audio Duration | `{total_hours}` |
| Total Utterances | `{total_utts}` |
| Generated UTC | `{gen_utc}` |
| Audio Encoding | 16 kHz mono FLAC bytes inside Parquet (`id`, `text`, `norm`, `dur`, `source`, `audio_bytes`) |

## Locked Held-Out Evaluation Splits (`eval/*.parquet`)

1. `eval/fleurs_bn_test.parquet` (`google/fleurs`, `bn_in/test`)
2. `eval/subakko_bd_test.parquet` (`SUST-CSE-Speech/SUBAK.KO`, `test`, YouTube split excluded)
3. `eval/subakko_noisy_5db.parquet` (deterministic 5 dB telephony noise over `subakko_bd_test`)
4. `eval/ben10_dialect_test.parquet` (`bengaliAI/Ben-10` regional Bangladeshi dialects held-out)
5. `eval/commonvoice_bn_test.parquet` (`fsicoli/common_voice_17_0` / `common_voice_22_0` held-out)

## Clean-Room Source Provenance

| Source Dataset | License (SPDX) | Role |
| :--- | :---: | :--- |
| `amithm3/shrutilipi` (mirror of `ai4bharat/Shrutilipi`) | Apache-2.0 / CC-BY-4.0 | Broadcast Bangla ASR training |
| `SUST-CSE-Speech/SUBAK.KO` (YouTube excluded) | CC-BY-4.0 | Bangladeshi Bangla studio training + locked test |
| `fsicoli/common_voice_22_0` / `common_voice_17_0` | CC0-1.0 | Crowd-mic Bengali ASR training + locked test |
| `bengaliAI/Ben-10` | CC0-1.0 | 10-district regional dialect training + locked test |
| `SPRINGLab/IndicTTS_Bengali` | CC-BY-4.0 | Studio `bn-IN` speech training |
| `kawshikbuet17/bengali-telecom-customer-care-speech` (v1/v2) | CC-BY-4.0 | Telephony robustness training |
| `akhikhan123/BanglaEnglishMixedAsrDataset` | MIT | Bangla-English code-mixed speech training |
| `google/fleurs` (`bn_in` train+val only; `test` locked) | CC-BY-4.0 | Read-speech training + locked test |

## Quick Evaluation

```bash
shobdo v3 eval muhib-karim/shobdo-v3-asr-mobile --save-preds mobile_preds.jsonl
shobdo v3 score mobile_preds.jsonl
```

{citation}"""
    return _assert_no_em_dashes(md, "asr_corpus_dataset_card")


def render_roadmap(
    asr: dict[str, Any],
    doc: dict[str, Any],
    tts: dict[str, Any],
    baselines: dict[str, Any] | None,
    asr_mobile: dict[str, Any] | None = None,
    offline_exports: dict[str, Any] | None = None,
    *,
    pushed: bool = False,
    hf_tts_samples: list[str] | None = None,
    challengers: dict[str, Any] | None = None,
    ecosystem: dict[str, Any] | None = None,
) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def _track_status(has_data: bool, step_or_ep: Any, metric_str: str) -> str:
        if not has_data:
            return "pending"
        if step_or_ep in (None, 0, "epoch_0_baseline", "pending"):
            return f"baseline-only ({metric_str})"
        return f"trained ({metric_str})"

    asr_lat_step, asr_best_step, asr_step_disp, asr_metric_str = _summarize_asr_track_status(asr)
    asr_status = _track_status(asr["has_data"], asr_step_disp, f"best step {asr_step_disp}: {asr_metric_str}")
    asr_track1_rows = "\n".join(_build_asr_benchmark_rows(asr, include_n=False))

    mob_sum = asr_mobile or _extract_asr_summary(None, baselines, default_base_model="openai/whisper-small", track="asr_mobile")
    mob_lat_step, mob_best_step, mob_step_disp, mob_metric_str = _summarize_asr_track_status(mob_sum)
    mob_status = _track_status(mob_sum["has_data"], mob_step_disp, f"best step {mob_step_disp}: {mob_metric_str}")
    mob_track_rows = "\n".join(_build_asr_benchmark_rows(mob_sum, include_n=False))

    exports_map: dict[str, dict[str, Any] | None] = {"asr": None, "asr_mobile": None}
    if isinstance(offline_exports, dict):
        if "asr" in offline_exports or "asr_mobile" in offline_exports:
            exports_map["asr"] = offline_exports.get("asr") if isinstance(offline_exports.get("asr"), dict) else None
            exports_map["asr_mobile"] = offline_exports.get("asr_mobile") if isinstance(offline_exports.get("asr_mobile"), dict) else None
        elif str(offline_exports.get("hf_repo") or "").strip() == HF_REPOS["asr"]:
            exports_map["asr"] = offline_exports
        else:
            exports_map["asr_mobile"] = offline_exports

    offline_blocks: list[str] = []
    for exp_track, exp_title in (("asr_mobile", "Shobdo-ASR-v3-Mobile (`muhib-karim/shobdo-v3-asr-mobile`)"), ("asr", "Shobdo-ASR-v3 (`muhib-karim/shobdo-v3-asr`)")):
        exp_payload = exports_map.get(exp_track)
        exp_rows = _extract_offline_export_rows(exp_payload, HF_REPOS[exp_track])
        if exp_rows:
            offline_blocks.append(f"#### Offline Exports: {exp_title}\n\n" + _render_offline_downloads_section(HF_REPOS[exp_track], exp_payload, heading_level="#####"))
    offline_roadmap_section = "".join(offline_blocks)
    if not offline_roadmap_section:
        offline_roadmap_section = (
            f"\n#### Offline Mobile & Desktop Dictation (GGUF/GGML, CTranslate2 INT8, ONNX)\n\n"
            f"- Guide: [docs/OFFLINE_MOBILE_DICTATION.md]({OFFLINE_DICTATION_DOC_URL}) (covers `muhib-karim/shobdo-v3-asr-mobile` and `muhib-karim/shobdo-v3-asr`).\n"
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
    tts_best_tag = _tts_sample_tag(tts_best_ent)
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
        best_sample_hdr = f"Best (`{tts_best_tag}`, 24 kHz)" if tts_best_tag else "Best (24 kHz)"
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
        active_ch_keys: list[str] = []
        for asr_ch_key in ("asr_r64", "asr_v4_r64"):
            if isinstance(challengers.get(asr_ch_key), dict) and challengers[asr_ch_key].get("has_data"):
                active_ch_keys.append(asr_ch_key)
                c = challengers[asr_ch_key]
                ch_subdir = str(c.get("hf_subdir") or f"challengers/{asr_ch_key}").strip("/")
                cb = c["baseline_metrics"]
                ck_ent = c["best_entry"] or {}
                ck = ck_ent.get("metrics") or {}
                c_step = ck_ent.get("step", "pending")
                fl_b = cb.get("fleurs_bn_test") or {}
                fl_k = ck.get("fleurs_bn_test") or {}
                sb_b = cb.get("subakko_bd_test") or {}
                sb_k = ck.get("subakko_bd_test") or {}
                b10_k = ck.get("ben10_dialect_test") or {}
                extra_b10 = f", Ben-10 WER {_fmt_num(b10_k.get('wer_pct'), '%', 2)}" if isinstance(ck.get("ben10_dialect_test"), dict) else ""
                ch_rows.append(
                    f"| `{ch_subdir}` (LoRA `r={c.get('lora_r') or 64}`) | step `{c_step}` | "
                    f"FLEURS WER {_fmt_num(fl_k.get('wer_pct'), '%', 2)} (delta {_fmt_delta(fl_b.get('wer_pct'), fl_k.get('wer_pct'), ' pp')}), "
                    f"SUBAK WER {_fmt_num(sb_k.get('wer_pct'), '%', 2)} (delta {_fmt_delta(sb_b.get('wer_pct'), sb_k.get('wer_pct'), ' pp')}){extra_b10} |"
                )
        if isinstance(challengers.get("doc_hires"), dict) and challengers["doc_hires"].get("has_data"):
            active_ch_keys.append("doc_hires")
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
        for tts_ch_key in ("tts_lowlr", "tts_17b", "tts_6k", "tts_v4_polish", "tts_v4_scale"):
            if isinstance(challengers.get(tts_ch_key), dict) and challengers[tts_ch_key].get("has_data"):
                active_ch_keys.append(tts_ch_key)
                c = challengers[tts_ch_key]
                ch_subdir = str(c.get("hf_subdir") or f"challengers/{tts_ch_key}").strip("/")
                cb = (c["baseline_entry"] or {}).get("metrics") or {}
                c_lat = c["latest_entry"] or {}
                ck_ent = c["best_entry"] or {}
                ck = ck_ent.get("metrics") or {}
                c_ep = ck_ent.get("epoch", "pending")
                c_lat_ep = c_lat.get("epoch", "pending")
                c_best_tag = _tts_sample_tag(ck_ent)
                c_wav0 = f"[sample_00.wav]({_tts_hf_url(f'{ch_subdir}/samples/{c_best_tag}/sample_00.wav')})" if c_best_tag else "pending"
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
            keys_str = ",".join(active_ch_keys)
            challenger_section = "\n" + "\n".join([
                f"### Challenger Ablation Runs (`results/v3/{{{keys_str}}}`)",
                "",
                "| Challenger | Best Selected Checkpoint | Best Metrics & Delta vs Base |",
                "| :--- | :---: | :--- |",
                *ch_rows,
            ]) + "\n"

    ecosystem_roadmap_section = _render_ecosystem_sota_section(ecosystem, heading_level="###")
    if ecosystem_roadmap_section:
        ecosystem_roadmap_section = "\n" + ecosystem_roadmap_section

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
        and bool(mob_sum["has_data"] and mob_sum["latest_entry"])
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

> **Version:** `{V3_VERSION}` | **Telemetry Sync:** `{now_utc}` | **Live Free HF Static Space:** [Shobdo v3 Bangla Studio]({HF_SPACE_URL}) | **License:** Apache-2.0 (base models: MIT / Apache-2.0)

Shobdo v2.0.0 delivers 12 offline `<30 MB` ONNX edge modalities for browser WASM, CPU, and mobile. **Shobdo v3.0.0** adds a GPU/Cloud Flagship & Offline Mobile layer (**Bangla Voice OS** + **Document/Prescription/Porcha VLM**) trained on permissive corpora with strict zero-leakage evaluation splits, shared deterministic normalization (`shobdo_norm`), and Bangladesh pharmaceutical grounding (`shobdo_v3/pharma_bd.py`), deployed live on the free HF Static Space [Shobdo v3 Bangla Studio]({HF_SPACE_URL}).

---

## 1. v3.0.0 Architecture Overview

```mermaid
flowchart LR
    A["16 kHz Audio / Telephony 5 dB"] --> B["Shobdo-ASR-v3<br/>Whisper-large-v3-turbo LoRA"]
    A --> BM["Shobdo-ASR-v3-Mobile<br/>Whisper-small Full Fine-Tune"]
    BM --> BX["GGUF/GGML + CTranslate2 INT8 + ONNX"]
    B --> C["shobdo_norm (10-Stage Normalizer)"]
    D["Bangla Doc / Porcha / Rx Photo"] --> E["Shobdo-Doc-v3<br/>Qwen3-VL-4B-Instruct 4-bit QLoRA"]
    E --> F["Porcha HTML Table / HTRd Text"]
    E --> G["Rx JSON + pharma_bd Grounding<br/>({_pharma_catalog_count()} BD DGDA/MedEx Entries)"]
    G --> H["schedule_to_spoken_bangla()"]
    C --> I["Shobdo-TTS-v3<br/>Qwen3-TTS-12Hz (0.6B/1.7B) 24 kHz"]
    H --> I
```

### Core Packages & Training Fleet

| Component | Module / Script | Role in Shobdo v3 | Target Hub Repo |
| :--- | :--- | :--- | :--- |
| **Package & Registry** | `shobdo_v3/__init__.py` | `V3_VERSION`, `HF_REPOS`, and `ShobdoV3Engine` exports | `muhib-karim/shobdo` |
| **Runtime & CLI** | `shobdo_v3/runtime.py`, `shobdo/cli.py` | Lazy GPU/CPU loaders and `shobdo v3` CLI (`status`, `transcribe`, `read-doc`, `read-prescription`, `speak-clone`, `ground-med`, `explain-rx`) | `muhib-karim/shobdo` |
| **BD Pharma Grounding** | `shobdo_v3/pharma_bd.py` | {_pharma_catalog_count()}-entry DGDA/MedEx catalog, `verify_and_ground_medicine()`, `schedule_to_spoken_bangla()` | `muhib-karim/shobdo` |
| **Bangla Doc Synthesizer** | `shobdo_v3/doc_synth.py` | Camera-degraded Bangladeshi prescriptions, Khatian/Porcha HTML tables, Sangraha docs | `muhib-karim/shobdo` |
| **Text Normalizer** | `shobdo_norm/` | 10-stage deterministic Bangla/currency/date/acronym/Banglish normalization | `muhib-karim/shobdo` |
| **Free HF Static Space** | `hf_space_static/`, `hf_space/app.py` | Hosted interactive UI (Prescription -> Bangla Voice, Porcha OCR, ASR, Voice Cloning) | [`muhib-karim/shobdo-v3-studio`]({HF_SPACE_URL}) |
| **Track 1: ASR Flagship Trainer** | `scripts/v3/train_asr_v3.py` | LoRA on `openai/whisper-large-v3-turbo` (`SUBAK.KO` + `IndicTTS` + `Ben-10` + `CommonVoice` + `FLEURS`) | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/{HF_REPOS["asr"]}) |
| **Track 1b: ASR Mobile & Exports** | `scripts/v3/train_asr_v3.py`, `scripts/v3/export_asr_mobile.py` | Full-finetuned `openai/whisper-small` + offline GGUF/GGML, CTranslate2 INT8, and ONNX exports ([Guide]({OFFLINE_DICTATION_DOC_URL})) | [`muhib-karim/shobdo-v3-asr-mobile`](https://huggingface.co/{HF_REPOS["asr_mobile"]}) |
| **Track 2: Doc VLM Trainer** | `scripts/v3/train_doc_v3.py` | 4-bit NF4 QLoRA on `Qwen/Qwen3-VL-4B-Instruct` (`BN-HTRd`, `Bongabdo`, Porcha, Rx) | [`muhib-karim/shobdo-v3-doc`](https://huggingface.co/{HF_REPOS["doc"]}) |
| **Track 3: TTS Trainer** | `scripts/v3/train_tts_v3.py` | Zero-shot 24 kHz voice-clone fine-tuning on `Qwen3-TTS-12Hz-{{0.6B,1.7B}}-Base` | [`muhib-karim/shobdo-v3-tts`](https://huggingface.co/{HF_REPOS["tts"]}) |
| **Baseline Evaluator** | `scripts/v3/bench_v3_baselines.py` | Standalone zero-shot GPU eval (`whisper-medium`, `whisper-large-v3-turbo`, `Qwen3-VL-4B`) | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/{HF_REPOS["asr"]}) |
| **Card & Roadmap Publisher** | `scripts/v3/publish_v3_cards.py` | Reads `results/v3/*/eval_metrics.json` + `offline_exports.json`, builds all 4 HF cards & syncs this roadmap | All 4 HF Hub repos |
| **Fleet Conductor & Launcher** | `scripts/v3/fleet_conductor.py`, `scripts/v3/launch_v3_job.py` | Multi-wave Colab orchestration (`>= 1600 CU` reserve, `<= 7` VMs), tournament promotion, offline export | Local orchestration |

---

## 2. Current Real Sprint Status & Harvested Metrics

> All numbers below are read directly from `results/v3/{{asr,asr_mobile,doc,tts,baselines}}/eval_metrics.json` and `offline_exports.json`. Best checkpoints are selected from scored history (lowest `fleurs_bn_test.wer_pct` for ASR tracks, highest `_doc_composite_score` for Doc, lowest `roundtrip_cer_pct` for TTS). Unharvested results are shown honestly as `pending`.

| Track | Hugging Face Repo | Base Model | Local Telemetry Status |
| :--- | :--- | :--- | :--- |
| **Shobdo-ASR-v3** | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/{HF_REPOS["asr"]}) | `{asr["base_model"]}` | {asr_status} |
| **Shobdo-ASR-v3-Mobile** | [`muhib-karim/shobdo-v3-asr-mobile`](https://huggingface.co/{HF_REPOS["asr_mobile"]}) | `{mob_sum["base_model"]}` | {mob_status} |
| **Shobdo-Doc-v3** | [`muhib-karim/shobdo-v3-doc`](https://huggingface.co/{HF_REPOS["doc"]}) | `{doc["base_model"]}` | {doc_status} |
| **Shobdo-TTS-v3** | [`muhib-karim/shobdo-v3-tts`](https://huggingface.co/{HF_REPOS["tts"]}) | `{tts["base_model"]}` | {tts_status} |
| **V3 GPU Baselines** | [`baselines_v3.json`](https://huggingface.co/{HF_REPOS["asr"]}) | Whisper-medium / Turbo / Qwen3-VL-4B | {base_status} |
| **Free HF Static Space** | [`muhib-karim/shobdo-v3-studio`]({HF_SPACE_URL}) | Free HF Static Space Studio | [Open Space]({HF_SPACE_URL}) |

### Track 1: Shobdo-ASR-v3 Held-Out WER / CER (`muhib-karim/shobdo-v3-asr`)

| Split | Step-0 Base WER / CER | Latest Checkpoint WER / CER (step `{asr_lat_step}`) | Best Checkpoint WER / CER (step `{asr_best_step}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
{asr_track1_rows}

### Track 1b: Shobdo-ASR-v3-Mobile Held-Out WER / CER (`muhib-karim/shobdo-v3-asr-mobile`)

| Split | Step-0 Base WER / CER | Latest Checkpoint WER / CER (step `{mob_lat_step}`) | Best Checkpoint WER / CER (step `{mob_best_step}`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
{mob_track_rows}
{offline_roadmap_section}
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
{tts_samples_block}{challenger_section}{ecosystem_roadmap_section}
---

## 3. Zero-Leakage & Licensing Hygiene

- **Audio zero-leakage:** Normalized `google/fleurs` (`bn_in/test`) and `SUST-CSE-Speech/SUBAK.KO` (`test`) utterances are registered in `held_texts` before any training shard (`SUBAK.KO` train, `IndicTTS`, `Ben-10`, `CommonVoice`) is accepted; `SUBAK.KO` YouTube rows (`"yt"` in `file_path`) are excluded across both training and evaluation.
- **Document zero-leakage:** Held-out `BN-HTRd` pages are isolated by both `source_id` (`held_sids`) and normalized label text (`held_texts`) prior to loading training shards. Synthetic Porcha and Prescription test splits use isolated seeds (`99002`, `99001`).
- **Permissive licensing:** All Shobdo v3 code, weights, and adapters are Apache-2.0 (`openai/whisper-large-v3-turbo` and `openai/whisper-small` are MIT; `Qwen3-VL-4B-Instruct` and `Qwen3-TTS-12Hz` are Apache-2.0).

---

## 4. Reproducible Workflows

```bash
# 1. Run GPU baselines on Colab via launch_v3_job.py
python3 scripts/v3/launch_v3_job.py --account muhib --session shobdo-v3-bench --script scripts/v3/bench_v3_baselines.py --out-dir results/v3/baselines

# 2. Harvest real metrics & offline_exports.json from Hugging Face Hub and render Model Cards + Roadmap locally
python3 scripts/v3/publish_v3_cards.py --fetch-hf

# 3. Publish updated README.md model cards to all 4 Hugging Face repositories
python3 scripts/v3/publish_v3_cards.py --fetch-hf --push

# 4. Run Shobdo v3 CLI commands locally
shobdo v3 status
shobdo v3 transcribe docs/samples/audio/voice_bd_female.wav
shobdo v3 transcribe docs/samples/audio/voice_bd_female.wav --hf-repo muhib-karim/shobdo-v3-asr-mobile
shobdo v3 read-doc path/to/doc.jpg --mode auto
shobdo v3 read-prescription path/to/rx.jpg --ref-audio docs/samples/audio/voice_bd_female.wav --out-wav rx_out.wav
shobdo v3 speak-clone "আমি বাংলায় কথা বলছি।" --ref-audio docs/samples/audio/voice_bd_female.wav --out-wav tts_out.wav
```

---

## 5. Milestone Checklist

- [x] `shobdo_v3/` Bangla pharma grounding (`pharma_bd.py`), document/porcha/prescription synthesizer (`doc_synth.py`), and `ShobdoV3Engine` runtime (`runtime.py`)
- [x] `shobdo v3` CLI subcommands (`status`, `transcribe`, `read-doc`, `read-prescription`, `speak-clone`, `ground-med`, `explain-rx`)
- [x] `scripts/v3/train_asr_v3.py`, `scripts/v3/train_doc_v3.py`, `scripts/v3/train_tts_v3.py`, `scripts/v3/launch_v3_job.py`, `scripts/v3/fleet_conductor.py`
- [x] `scripts/v3/bench_v3_baselines.py` standalone GPU baseline suite & strict finite JSON output
- [x] `scripts/v3/publish_v3_cards.py` dry card generation (4 tracks + offline exports + Wave-4 challengers) & `docs/SHOBDO_V3_ROADMAP.md` sync
- [{harvest_mark}] Harvest converged GPU `eval_metrics.json` across ASR, ASR-Mobile, Doc, TTS, and Baselines
- [{push_mark}] Push final metric-backed model cards to all 4 Hugging Face Hub repos (`--fetch-hf --push`)
"""
    return _assert_no_em_dashes(md, "roadmap")


def _push_cards_to_hf(cards: dict[str, Path]) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --push. Install it or run with /tmp/shobdo_eval_venv/bin/python."
        ) from exc

    api = HfApi(token=_resolve_hf_token())
    for track, card_path in cards.items():
        repo_id = _ALL_REPOS[track]
        slug = f"shobdo-v3-{track.replace('_', '-')}"
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            commit_message=f"Update {slug} model card ({V3_VERSION})",
        )
        print(f"[publish-v3] Pushed {card_path} -> {repo_id}/README.md", flush=True)


def _push_dataset_card_to_hf(card_path: Path, repo_id: str = CORPUS_DATASET_REPO) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --push-dataset-card. Install it or run with /tmp/shobdo_eval_venv/bin/python."
        ) from exc

    api = HfApi(token=_resolve_hf_token())
    api.upload_file(
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Update shobdo-v3-asr-corpus dataset card ({V3_VERSION})",
    )
    print(f"[publish-v3] Pushed {card_path} -> {repo_id}/README.md (dataset)", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help=f"Local v3 metrics dir (default: {DEFAULT_RESULTS_DIR})")
    p.add_argument("--out-cards-dir", type=Path, default=DEFAULT_CARDS_DIR, help=f"Output dir for generated README.md cards (default: {DEFAULT_CARDS_DIR})")
    p.add_argument("--roadmap-path", type=Path, default=DEFAULT_ROADMAP_PATH, help=f"Roadmap markdown output path (default: {DEFAULT_ROADMAP_PATH})")
    p.add_argument("--fetch-hf", action="store_true", help="Download missing eval_metrics.json and offline_exports.json files from HF Hub first")
    p.add_argument("--refresh-hf", action="store_true", help="Re-download eval_metrics.json and offline_exports.json from HF Hub even if local file exists")
    p.add_argument("--push", action="store_true", help="Upload generated README.md files to Hugging Face Hub repos (for tracks with data)")
    p.add_argument("--push-dataset-card", action="store_true", help="Generate and push README.md dataset card to muhib-karim/shobdo-v3-asr-corpus")
    p.add_argument("--tracks", default="asr,asr_mobile,doc,tts", help="Comma-separated cards to generate/push, or 'all' (default: asr,asr_mobile,doc,tts)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = args.results_dir if args.results_dir.is_absolute() else (REPO_ROOT / args.results_dir)
    roadmap_path = args.roadmap_path if args.roadmap_path.is_absolute() else (REPO_ROOT / args.roadmap_path)

    if args.fetch_hf or args.refresh_hf:
        _fetch_from_hf(results_dir, refresh=bool(args.refresh_hf))

    asr_data = _read_json_safe(results_dir / "asr" / "eval_metrics.json")
    asr_offline = _read_json_safe(results_dir / "asr" / "offline_exports.json")
    asr_mobile_data = _read_json_safe(results_dir / "asr_mobile" / "eval_metrics.json")
    asr_mobile_offline = _read_json_safe(results_dir / "asr_mobile" / "offline_exports.json")
    doc_data = _read_json_safe(results_dir / "doc" / "eval_metrics.json")
    tts_data = _read_json_safe(results_dir / "tts" / "eval_metrics.json")
    baselines_data = _read_json_safe(results_dir / "baselines" / "eval_metrics.json")

    asr_summary = _extract_asr_summary(asr_data, baselines_data, default_base_model="openai/whisper-large-v3-turbo", track="asr")
    asr_mobile_summary = _extract_asr_summary(asr_mobile_data, baselines_data, default_base_model="openai/whisper-small", track="asr_mobile")
    doc_summary = _extract_doc_summary(doc_data, baselines_data)
    tts_summary = _extract_tts_summary(tts_data)
    hf_tts_samples = _list_tts_hf_samples(bool(args.fetch_hf or args.refresh_hf))

    challengers: dict[str, Any] = {}
    for asr_ch_key in ("asr_r64", "asr_v4_r64"):
        asr_ch_data = _read_json_safe(results_dir / asr_ch_key / "eval_metrics.json")
        if asr_ch_data:
            challengers[asr_ch_key] = _extract_asr_summary(asr_ch_data, baselines_data)
    doc_hires_data = _read_json_safe(results_dir / "doc_hires" / "eval_metrics.json")
    if doc_hires_data:
        challengers["doc_hires"] = _extract_doc_summary(doc_hires_data, baselines_data)
    for tts_ch_key in ("tts_lowlr", "tts_17b", "tts_6k", "tts_v4_polish", "tts_v4_scale"):
        tts_ch_data = _read_json_safe(results_dir / tts_ch_key / "eval_metrics.json")
        if tts_ch_data:
            challengers[tts_ch_key] = _extract_tts_summary(tts_ch_data)

    ecosystem = _load_ecosystem_metrics(results_dir)

    raw_tracks = str(args.tracks).strip().lower()
    if raw_tracks == "all":
        requested_tracks = list(_ALL_REPOS.keys())
    else:
        requested_tracks = [t.strip().lower() for t in raw_tracks.split(",") if t.strip()]
    for t in requested_tracks:
        if t not in _ALL_REPOS:
            raise SystemExit(f"Unsupported track {t!r}; expected 'all' or subset of {tuple(_ALL_REPOS)}")

    card_renderers = {
        "asr": lambda: render_asr_card(asr_summary, challengers=challengers or None, track="asr", offline_exports=asr_offline, ecosystem=ecosystem),
        "asr_mobile": lambda: render_asr_card(asr_mobile_summary, challengers=None, track="asr_mobile", offline_exports=asr_mobile_offline),
        "doc": lambda: render_doc_card(doc_summary, challengers=challengers or None),
        "tts": lambda: render_tts_card(tts_summary, hf_tts_samples, challengers=challengers or None),
        "asr_ctc": lambda: render_asr_ctc_card(ecosystem),
        "asr_qwen": lambda: render_asr_qwen_card(ecosystem),
        "rescorer": lambda: render_rescorer_card(ecosystem),
    }
    track_has_data = {
        "asr": bool(asr_summary["has_data"] or _extract_offline_export_rows(asr_offline, HF_REPOS["asr"])),
        "asr_mobile": bool(asr_mobile_summary["has_data"] or _extract_offline_export_rows(asr_mobile_offline, HF_REPOS["asr_mobile"])),
        "doc": bool(doc_summary["has_data"]),
        "tts": bool(tts_summary["has_data"]),
        "asr_ctc": isinstance(ecosystem.get("w2vbert"), dict),
        "asr_qwen": isinstance(ecosystem.get("qwen17b"), dict),
        "rescorer": isinstance(ecosystem.get("kenlm"), dict) and not ecosystem["kenlm"].get("dry_run", False),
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

    offline_map = {
        k: v for k, v in (("asr", asr_offline), ("asr_mobile", asr_mobile_offline)) if isinstance(v, dict)
    }
    roadmap_path.parent.mkdir(parents=True, exist_ok=True)
    roadmap_text = render_roadmap(
        asr_summary,
        doc_summary,
        tts_summary,
        baselines_data,
        asr_mobile=asr_mobile_summary,
        offline_exports=offline_map or None,
        pushed=bool(args.push),
        hf_tts_samples=hf_tts_samples,
        challengers=challengers or None,
        ecosystem=ecosystem,
    )
    roadmap_path.write_text(roadmap_text, encoding="utf-8")
    print(f"[publish-v3] Wrote roadmap -> {roadmap_path} ({len(roadmap_text):,} chars)", flush=True)

    if args.push:
        push_targets = {t: p for t, p in written_cards.items() if track_has_data.get(t, False)}
        for t in written_cards:
            if t not in push_targets:
                print(f"[publish-v3] Skipping HF push for {t}: no local metrics/exports data", flush=True)
        if push_targets:
            _push_cards_to_hf(push_targets)

    should_write_dataset_card = bool(args.push_dataset_card or raw_tracks == "all")
    if should_write_dataset_card:
        corpus_metrics = _read_json_safe(results_dir / "asr_corpus" / "eval_metrics.json")
        ds_dir = args.out_cards_dir / "asr_corpus"
        ds_dir.mkdir(parents=True, exist_ok=True)
        ds_card_path = ds_dir / "README.md"
        ds_card_text = render_corpus_dataset_card(corpus_metrics)
        ds_card_path.write_text(ds_card_text, encoding="utf-8")
        print(f"[publish-v3] Wrote corpus dataset card -> {ds_card_path} ({len(ds_card_text):,} chars)", flush=True)
        if args.push_dataset_card or (args.push and raw_tracks == "all" and corpus_metrics is not None):
            _push_dataset_card_to_hf(ds_card_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
