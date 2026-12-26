#!/usr/bin/env python3
"""Build standalone zero-CDN Shobdo v3.5 Command Center HTML from verified repo artifacts."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "docs" / "shobdo_v35_command_center.html"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "v3"
DEFAULT_TSV_PATH = REPO_ROOT / "autoresearch" / "v3_results.tsv"
DEFAULT_GRAPH_PATH = REPO_ROOT / "autoresearch" / "v3_graph.json"
DEFAULT_SNAPSHOT_PATH = REPO_ROOT / "results" / "telemetry" / "v35_snapshot.json"

ASR_SPLITS: tuple[tuple[str, str], ...] = (
    ("fleurs_bn_test", "FLEURS"),
    ("subakko_bd_test", "SUBAK.KO"),
    ("subakko_noisy_5db", "Noisy 5dB"),
    ("ben10_dialect_test", "Ben-10"),
    ("commonvoice_bn_test", "CV-17"),
)

W5_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("subakko_bd_test", 0.35),
    ("fleurs_bn_test", 0.25),
    ("subakko_noisy_5db", 0.15),
    ("commonvoice_bn_test", 0.15),
    ("ben10_dialect_test", 0.10),
)

WAVE4_PRIORITY_IDS: tuple[str, ...] = (
    "V4-CORPUS-PACK-1000H",
    "V4-CORPUS-GATED-1500H",
    "V4-KENLM-5G-15M",
    "V4-GER-QWEN06B-01",
    "V4-SOTA-INDIC-CONFORMER-01",
    "V4-MOB-SUB10-01",
    "V4-ASR-MED-FULL-01",
    "V4-ASR-LV3-R128-01",
)

HF_FLEET: tuple[dict[str, str], ...] = (
    {
        "key": "asr_mobile",
        "title": "Shobdo-ASR-v3-Mobile",
        "repo": "muhib-karim/shobdo-v3-asr-mobile",
        "role": "244M Whisper-small Full FT (Android / iOS / Edge)",
        "footprint": "GGUF Q5_0",
    },
    {
        "key": "asr",
        "title": "Shobdo-ASR-v3 Flagship",
        "repo": "muhib-karim/shobdo-v3-asr",
        "role": "809M Whisper-large-v3-turbo LoRA r=32",
        "footprint": "GGUF Q5_0",
    },
    {
        "key": "asr_ctc",
        "title": "Shobdo-W2V-BERT-CTC",
        "repo": "muhib-karim/shobdo-v3-asr-ctc",
        "role": "605M Meta W2V-BERT 2.0 Native Bengali CTC",
        "footprint": "590 MB CTC",
    },
    {
        "key": "asr_qwen",
        "title": "Shobdo-Qwen3-ASR-1.7B",
        "repo": "muhib-karim/shobdo-v3-asr-qwen",
        "role": "1.7B Qwen3-ASR Native Bengali BPE LoRA r=32",
        "footprint": "1650 MB LoRA",
    },
    {
        "key": "rescorer",
        "title": "Shobdo-KenLM-5G",
        "repo": "muhib-karim/shobdo-v3-rescorer",
        "role": "5-Gram Quantized Bengali LM + GER Queue",
        "footprint": "KLM 5-gram",
    },
    {
        "key": "doc",
        "title": "Shobdo-Doc-v3",
        "repo": "muhib-karim/shobdo-v3-doc",
        "role": "4B Qwen3-VL NF4 QLoRA (Rx, Porcha, HTRd)",
        "footprint": "4B QLoRA",
    },
    {
        "key": "tts",
        "title": "Shobdo-TTS-v3",
        "repo": "muhib-karim/shobdo-v3-tts",
        "role": "24 kHz Qwen3-TTS-12Hz Zero-Shot Bangla Cloning",
        "footprint": "0.6B/1.7B 12Hz",
    },
)


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    return data


def _to_finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _w5_wer(metrics: dict[str, Any]) -> float | None:
    if not isinstance(metrics, dict):
        return None
    w_sum = 0.0
    v_sum = 0.0
    for key, weight in W5_WEIGHTS:
        entry = metrics.get(key)
        wer = _to_finite(entry.get("wer_pct") if isinstance(entry, dict) else None)
        if wer is not None:
            w_sum += weight
            v_sum += weight * wer
    if w_sum <= 0.0:
        return None
    return round(v_sum / w_sum, 2)


def _w4_wer(metrics: dict[str, Any]) -> float | None:
    if not isinstance(metrics, dict):
        return None
    w_sum = 0.0
    v_sum = 0.0
    for key, weight in (
        ("fleurs_bn_test", 0.35),
        ("subakko_bd_test", 0.35),
        ("subakko_noisy_5db", 0.15),
        ("ben10_dialect_test", 0.15),
    ):
        entry = metrics.get(key)
        wer = _to_finite(entry.get("wer_pct") if isinstance(entry, dict) else None)
        if wer is not None:
            w_sum += weight
            v_sum += weight * wer
    if w_sum <= 0.0:
        return None
    return round(v_sum / w_sum, 2)


def _best_history_entry(payload: dict[str, Any], score_fn) -> tuple[int | None, dict[str, Any]]:
    best_step: int | None = None
    best_metrics: dict[str, Any] = {}
    best_score = float("inf")
    for item in payload.get("history") or []:
        if not isinstance(item, dict) or not isinstance(item.get("metrics"), dict):
            continue
        sc = score_fn(item["metrics"])
        if sc is not None and sc < best_score:
            best_score = sc
            step_v = _to_finite(item.get("step"))
            best_step = int(step_v) if step_v is not None else None
            best_metrics = item["metrics"]
    if best_metrics:
        return best_step, best_metrics
    latest = payload.get("latest")
    if isinstance(latest, dict) and isinstance(latest.get("metrics"), dict):
        sv = _to_finite(latest.get("step"))
        return (int(sv) if sv is not None else None), latest["metrics"]
    return None, {}


def _pick_history_step(payload: dict[str, Any], target_step: int) -> dict[str, Any]:
    for item in payload.get("history") or []:
        if isinstance(item, dict) and int(_to_finite(item.get("step")) or -1) == target_step:
            m = item.get("metrics")
            if isinstance(m, dict):
                return m
    latest = payload.get("latest")
    if isinstance(latest, dict) and isinstance(latest.get("metrics"), dict):
        return latest["metrics"]
    return {}


def _load_tsv_rows(tsv_path: Path) -> list[dict[str, str]]:
    if not tsv_path.is_file():
        return []
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows: list[dict[str, str]] = []
        for idx, row in enumerate(reader, start=1):
            clean = {k: str(v or "").strip() for k, v in row.items() if k}
            clean["_seq"] = str(idx)
            rows.append(clean)
        return rows


def _collect_data(
    results_dir: Path,
    tsv_path: Path,
    graph_path: Path,
    snapshot_path: Path | None = DEFAULT_SNAPSHOT_PATH,
) -> dict[str, Any]:
    snapshot = _load_json(snapshot_path) if snapshot_path is not None else {}
    snap_files = snapshot.get("files") if isinstance(snapshot.get("files"), dict) else {}
    snap_graph = snapshot.get("graph_summary") if isinstance(snapshot.get("graph_summary"), dict) else {}
    snap_sizes = snap_graph.get("node_sizes_mb") if isinstance(snap_graph.get("node_sizes_mb"), dict) else {}

    def _load_rel(rel_path: str) -> dict[str, Any]:
        p = results_dir / rel_path
        if p.is_file():
            return _load_json(p)
        fb = snap_files.get(rel_path)
        return fb if isinstance(fb, dict) else {}

    flagship = _load_rel("v3-asr-root-v6-m1-m2-m1/eval_metrics.json")
    mobile = _load_rel("asr_mobile/eval_metrics.json")
    w2v = _load_rel("v3-w2vbert-01-m3/eval_metrics.json")
    qwen = _load_rel("asr_qwen17b/eval_metrics.json")
    ens = _load_rel("asr_ensemble/eval_metrics.json")
    sota = _load_rel("v3-sota-bench-02/eval_metrics.json")
    kenlm = _load_rel("asr_kenlm/eval_metrics.json")
    corpus = _load_rel("asr_corpus/eval_metrics.json")
    doc_v4 = _load_rel("doc_v4_htrd/eval_metrics.json")
    doc = doc_v4 if doc_v4 else _load_rel("doc/eval_metrics.json")
    doc_root = _load_rel("doc/eval_metrics.json")
    tts = _load_rel("tts/eval_metrics.json")
    exp_mob = _load_rel("asr_mobile/offline_exports.json")
    exp_flag = _load_rel("asr/offline_exports.json")
    graph = _load_json(graph_path)
    tsv_rows = _load_tsv_rows(tsv_path)

    flag_best_step, flag_best_m = _best_history_entry(flagship, _w5_wer)
    flag_lat_obj = flagship.get("latest") if isinstance(flagship.get("latest"), dict) else {}
    flag_lat_step = int(_to_finite(flag_lat_obj.get("step")) or flag_best_step or 0)
    flag_lat_m = flag_lat_obj.get("metrics") if isinstance(flag_lat_obj.get("metrics"), dict) else flag_best_m

    mob_lat_obj = mobile.get("latest") if isinstance(mobile.get("latest"), dict) else {}
    mob_lat_step = int(_to_finite(mob_lat_obj.get("step")) or 0)
    mob_lat_m = mob_lat_obj.get("metrics") if isinstance(mob_lat_obj.get("metrics"), dict) else {}
    mob_best_fl_step, mob_best_fl_m = _best_history_entry(
        mobile,
        lambda m: _to_finite((m.get("fleurs_bn_test") or {}).get("wer_pct")),
    )
    mob_best_fl_wer = _to_finite((mob_best_fl_m.get("fleurs_bn_test") or {}).get("wer_pct"))

    w2v_lat_obj = w2v.get("latest") if isinstance(w2v.get("latest"), dict) else {}
    w2v_lat_step = int(_to_finite(w2v_lat_obj.get("step")) or 0)
    w2v_lat_m = w2v_lat_obj.get("metrics") if isinstance(w2v_lat_obj.get("metrics"), dict) else {}
    qwen_lat_obj = qwen.get("latest") if isinstance(qwen.get("latest"), dict) else {}
    qwen_lat_step = int(_to_finite(qwen_lat_obj.get("step")) or 0)
    qwen_lat_m = qwen_lat_obj.get("metrics") if isinstance(qwen_lat_obj.get("metrics"), dict) else {}
    ens_lat_m = (ens.get("latest") or {}).get("metrics") or {}

    ext_asr = sota.get("asr") if isinstance(sota.get("asr"), dict) else {}

    def _artifact_mb(exp_payload: dict[str, Any], quant: str) -> float | None:
        for art in exp_payload.get("artifacts") or []:
            if isinstance(art, dict) and str(art.get("quant") or "").lower() == quant.lower():
                mb = _to_finite(art.get("mb"))
                if mb is not None and mb > 0:
                    return round(mb, 2)
        return None

    flag_detail = (
        f"Whisper-large-v3-turbo LoRA r=32 (step {flag_best_step or 0} best; step {flag_lat_step} latest)"
    )
    mob_fl_note = (
        f"; step {mob_best_fl_step} best FLEURS {mob_best_fl_wer:.2f}%"
        if (mob_best_fl_step is not None and mob_best_fl_wer is not None)
        else ""
    )
    mob_detail = f"Whisper-small Full FT (step {mob_lat_step}{mob_fl_note})"

    leaderboard: list[dict[str, Any]] = [
        {
            "key": "flagship",
            "label": "Shobdo Flagship 809M",
            "short": "Flagship 809M",
            "detail": flag_detail,
            "group": "shobdo",
            "metrics": flag_best_m,
            "w4": _w4_wer(flag_best_m),
            "w5": _w5_wer(flag_best_m),
            "color_cls": "series-emerald",
        },
        {
            "key": "mobile",
            "label": "Shobdo Mobile 244M",
            "short": "Mobile 244M",
            "detail": mob_detail,
            "group": "shobdo",
            "metrics": mob_lat_m,
            "w4": _w4_wer(mob_lat_m),
            "w5": _w5_wer(mob_lat_m),
            "color_cls": "series-teal",
        },
        {
            "key": "w2v",
            "label": "Shobdo W2V-BERT 605M",
            "short": "W2V-BERT CTC",
            "detail": f"Meta W2V-BERT 2.0 native Bengali CTC (step {w2v_lat_step}, MIT)",
            "group": "shobdo",
            "metrics": w2v_lat_m,
            "w4": _w4_wer(w2v_lat_m),
            "w5": _w5_wer(w2v_lat_m),
            "color_cls": "series-jute",
        },
        {
            "key": "qwen",
            "label": "Shobdo Qwen3-ASR 1.7B",
            "short": "Qwen3-ASR 1.7B",
            "detail": f"Qwen3-ASR-1.7B LoRA r=32 (step {qwen_lat_step}, Apache-2.0)",
            "group": "shobdo",
            "metrics": qwen_lat_m,
            "w4": _w4_wer(qwen_lat_m),
            "w5": _w5_wer(qwen_lat_m),
            "color_cls": "series-slate",
        },
        {
            "key": "ensemble",
            "label": "Shobdo ROVER Ensemble",
            "short": "ROVER Ens.",
            "detail": "4-arch word-confusion vote (Mobile+Turbo+Full+W2V-BERT)",
            "group": "shobdo",
            "metrics": ens_lat_m,
            "w4": _w4_wer(ens_lat_m),
            "w5": _w5_wer(ens_lat_m),
            "color_cls": "series-alta",
        },
    ]

    ext_order: tuple[tuple[str, str, str, str], ...] = (
        ("bengaliAI/tugstugi_bengaliai-asr_whisper-medium", "tugstugi Whisper-Med", "tugstugi", "series-ext-a"),
        ("bangla-speech-processing/BanglaASR", "BanglaASR (CV-tuned)", "BanglaASR", "series-ext-b"),
        ("openai/whisper-large-v3", "Whisper-large-v3 (ZS)", "Whisper-lv3 ZS", "series-ext-c"),
        ("openai/whisper-large-v3-turbo", "Whisper-turbo (ZS)", "Turbo ZS", "series-ext-d"),
        ("Qwen/Qwen3-ASR-1.7B", "Qwen3-ASR-1.7B (ZS)", "Qwen3 ZS", "series-ext-e"),
        ("openai/whisper-medium", "Whisper-medium (ZS)", "Medium ZS", "series-ext-f"),
    )
    for model_id, label, short, color_cls in ext_order:
        entry = ext_asr.get(model_id) if isinstance(ext_asr.get(model_id), dict) else {}
        m = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
        if m:
            leaderboard.append(
                {
                    "key": model_id,
                    "label": label,
                    "short": short,
                    "detail": model_id,
                    "group": "external",
                    "metrics": m,
                    "w4": _w4_wer(m),
                    "w5": _w5_wer(m),
                    "color_cls": color_cls,
                }
            )

    graph_nodes = graph.get("nodes") if isinstance(graph.get("nodes"), dict) else {}
    pareto_points: list[dict[str, Any]] = []

    def _add_pareto(label: str, mb: float | None, wer: float | None, kind: str) -> None:
        if mb is not None and wer is not None and mb > 0 and math.isfinite(mb) and math.isfinite(wer):
            pareto_points.append({"label": label, "mb": round(mb, 2), "wer": round(wer, 2), "kind": kind})

    def _node_size(eid: str) -> float | None:
        return _to_finite((graph_nodes.get(eid) or {}).get("model_size_mb")) or _to_finite(snap_sizes.get(eid))

    mob_q5_mb = _artifact_mb(exp_mob, "q5_0") or _node_size("V3-MOB-V6-02")
    mob_ct2_mb = _artifact_mb(exp_mob, "int8")
    flag_q5_mb = _artifact_mb(exp_flag, "q5_0")

    _add_pareto("Mobile Q5_0 (244M)", mob_q5_mb, _w5_wer(mob_lat_m), "gguf")
    _add_pareto("Mobile CT2-INT8 (244M)", mob_ct2_mb, _w5_wer(mob_lat_m), "ct2")
    _add_pareto("Flagship Q5_0 (809M)", flag_q5_mb, _w5_wer(flag_best_m), "gguf")
    _add_pareto("Flagship FP16 (809M)", _node_size("V3-ASR-ROOT-V6-M1-M2-M1"), _w5_wer(flag_lat_m), "fp16")
    _add_pareto("W2V-BERT 2.0 CTC (605M)", _node_size("V3-W2VBERT-01-M3"), _w5_wer(w2v_lat_m), "ctc")
    _add_pareto("Qwen3-ASR 1.7B (LoRA)", _node_size("V3-QWEN3-ASR-17B-01"), _w5_wer(qwen_lat_m), "llm")
    _add_pareto("ROVER Ensemble (4-arch)", _node_size("V3-ENS-EVAL-01"), _w5_wer(ens_lat_m), "ensemble")

    # Build Wave-4 / Wave-4.5 autonomous frontier & live queue from v3_graph.json
    wave4_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for nid in WAVE4_PRIORITY_IDS:
        seen_ids.add(nid)
        node = graph_nodes.get(nid)
        if isinstance(node, dict):
            wave4_items.append(
                {
                    "exp_id": nid,
                    "track": str(node.get("track") or ""),
                    "status": str(node.get("status") or "pending"),
                    "hf_repo": str(node.get("hf_repo") or ""),
                    "parent_id": str(node.get("parent_id") or ""),
                    "primary_val": _to_finite(node.get("score")) or _to_finite(node.get("composite_wer")),
                    "hypothesis": str(node.get("hypothesis") or ""),
                    "in_graph": True,
                }
            )
        else:
            wave4_items.append(
                {
                    "exp_id": nid,
                    "track": "asr_corpus" if "CORPUS" in nid else "queued",
                    "status": "not_registered",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-corpus" if "CORPUS" in nid else "",
                    "parent_id": "V4-CORPUS-PACK-1000H" if "1500H" in nid else "",
                    "primary_val": None,
                    "hypothesis": "Awaiting registration in autoresearch/v3_graph.json",
                    "in_graph": False,
                }
            )
    for nid, node in sorted(graph_nodes.items()):
        if nid in seen_ids or not isinstance(node, dict):
            continue
        st_low = str(node.get("status") or "").lower()
        if nid.startswith("V4-") or st_low == "running":
            wave4_items.append(
                {
                    "exp_id": nid,
                    "track": str(node.get("track") or ""),
                    "status": str(node.get("status") or "pending"),
                    "hf_repo": str(node.get("hf_repo") or ""),
                    "parent_id": str(node.get("parent_id") or ""),
                    "primary_val": _to_finite(node.get("score")) or _to_finite(node.get("composite_wer")),
                    "hypothesis": str(node.get("hypothesis") or ""),
                    "in_graph": True,
                }
            )

    graph_status_counts: dict[str, int] = {}
    for node in graph_nodes.values():
        if isinstance(node, dict):
            st_key = str(node.get("status") or "unknown").lower()
            graph_status_counts[st_key] = graph_status_counts.get(st_key, 0) + 1

    return {
        "flagship": flagship,
        "flag_best_step": flag_best_step,
        "flag_lat_step": flag_lat_step,
        "flag_best_m": flag_best_m,
        "flag_lat_m": flag_lat_m,
        "mobile": mobile,
        "mob_lat_step": mob_lat_step,
        "mob_lat_m": mob_lat_m,
        "mob_q5_mb": mob_q5_mb,
        "flag_q5_mb": flag_q5_mb,
        "w2v_lat_m": w2v_lat_m,
        "qwen_lat_m": qwen_lat_m,
        "ens_lat_m": ens_lat_m,
        "kenlm": kenlm,
        "corpus": corpus,
        "doc": doc,
        "doc_root": doc_root,
        "tts": tts,
        "graph": graph,
        "graph_status_counts": graph_status_counts,
        "wave4_items": wave4_items,
        "tsv_rows": tsv_rows,
        "leaderboard": leaderboard,
        "pareto_points": pareto_points,
        "updated_at": str(graph.get("updated_at_utc") or snap_graph.get("updated_at_utc") or sota.get("generated_at_utc") or kenlm.get("generated_at_utc") or "snapshot"),
    }


def _svg_convergence_chart(tsv_rows: list[dict[str, str]], data: dict[str, Any] | None = None) -> str:
    tracks: tuple[tuple[str, str, str], ...] = (
        ("asr_flagship", "Flagship 809M", "series-emerald"),
        ("asr_mobile", "Mobile 244M*", "series-teal"),
        ("asr_w2vbert", "W2V-BERT CTC", "series-jute"),
        ("asr_qwen3", "Qwen3-ASR 1.7B", "series-slate"),
        ("asr_ensemble", "ROVER Ens.", "series-alta"),
    )
    series_data: list[tuple[str, str, str, list[tuple[int, float, str]]]] = []
    max_seq = 1
    max_val = 100.0
    for track_key, label, cls in tracks:
        pts: list[tuple[int, float, str]] = []
        for row in tsv_rows:
            if row.get("track") != track_key:
                continue
            if row.get("status") not in ("BASELINE", "KEEP"):
                continue
            if row.get("primary_metric") not in ("asr_composite_wer_pct", "mobile_composite_wer_pct"):
                continue
            val = _to_finite(row.get("primary_val"))
            if val is None:
                continue
            seq = int(row.get("_seq") or 0)
            pts.append((seq, val, row.get("exp_id") or ""))
            max_seq = max(max_seq, seq)
            max_val = max(max_val, val)
        if pts:
            series_data.append((track_key, label, cls, pts))

    by_tk = {tk: pts for tk, _lbl, _cls, pts in series_data}
    flag_pts = by_tk.get("asr_flagship") or []
    mob_pts = by_tk.get("asr_mobile") or []
    flag_start = f"{flag_pts[0][1]:.2f}%" if flag_pts else "n/a"
    flag_end = f"{flag_pts[-1][1]:.2f}%" if flag_pts else "n/a"
    mob_start = f"{mob_pts[0][1]:.2f}%" if mob_pts else "n/a"
    mob_end_exp = mob_pts[-1][2] if mob_pts else "mobile"
    mob_end = f"{mob_pts[-1][1]:.2f}%" if mob_pts else "n/a"
    mob_lat_step = (data or {}).get("mob_lat_step") or 0
    mob_w5 = _w5_wer((data or {}).get("mob_lat_m") or {})
    mob_w4 = _w4_wer((data or {}).get("mob_lat_m") or {})
    mob_w5_txt = f"{mob_w5:.2f}%" if mob_w5 is not None else "n/a"
    mob_w4_txt = f"{mob_w4:.2f}%" if mob_w4 is not None else "n/a"

    w, h = 760, 320
    ml, mr, mt, mb = 58, 28, 30, 56
    pw, ph = w - ml - mr, h - mt - mb
    y_max = math.ceil(max_val / 20.0) * 20.0

    def sx(seq: int) -> float:
        return ml + (seq / max(1, max_seq)) * pw

    def sy(val: float) -> float:
        return mt + (1.0 - max(0.0, min(val, y_max)) / y_max) * ph

    desc_txt = (
        f"Sequential AutoResearch KEEP and BASELINE runs from v3_results.tsv plotted across {len(series_data)} ASR tracks, "
        f"dropping from {flag_start} (flagship base) and {mob_start} (mobile base) down to {flag_end} flagship 4-split composite "
        f"and {mob_end} mobile 2-split composite ({mob_end_exp}; 5-split W5 {mob_w5_txt} at step {mob_lat_step})."
    )
    parts: list[str] = [
        f'<svg id="svg-conv" class="viz-svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="svg-conv-title svg-conv-desc">',
        '<title id="svg-conv-title">AutoResearch WER-to-Zero Convergence Curve</title>',
        f'<desc id="svg-conv-desc">{_esc(desc_txt)}</desc>',
    ]
    for y_tick in range(0, int(y_max) + 1, 20):
        yy = sy(y_tick)
        parts.append(f'<line class="svg-grid" x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" />')
        parts.append(f'<text class="svg-tick" x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end">{y_tick}%</text>')

    for x_tick in range(0, max_seq + 1, max(10, (max_seq // 6))):
        xx = sx(x_tick)
        parts.append(f'<line class="svg-grid-v" x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" />')
        parts.append(f'<text class="svg-tick" x="{xx:.1f}" y="{mt + ph + 18}" text-anchor="middle">#{x_tick}</text>')

    parts.append(f'<line class="svg-axis" x1="{ml}" y1="{mt + ph}" x2="{w - mr}" y2="{mt + ph}" />')
    parts.append(f'<line class="svg-axis" x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" />')
    parts.append(f'<text class="svg-axis-label" x="{ml + pw / 2:.1f}" y="{h - 14}" text-anchor="middle">AutoResearch Run Sequence (v3_results.tsv)</text>')

    for tk, label, cls, pts in series_data:
        coords = " ".join(f"{sx(seq):.1f},{sy(val):.1f}" for seq, val, _ in pts)
        parts.append(f'<g class="conv-series" data-track="{_esc(tk)}">')
        if len(pts) > 1:
            parts.append(f'<polyline class="svg-line {cls}" points="{coords}" />')
        for seq, val, exp_id in pts:
            readout = f"{exp_id} ({label}): {val:.2f}% TSV composite"
            parts.append(
                f'<circle class="svg-dot {cls}" cx="{sx(seq):.1f}" cy="{sy(val):.1f}" r="4.2" tabindex="0" data-readout="{_esc(readout)}">'
                f'<title>{_esc(readout)}</title></circle>'
            )
        last_seq, last_val, _ = pts[-1]
        lx = min(w - mr - 4, sx(last_seq) + 7)
        ly = max(mt + 12, min(mt + ph - 4, sy(last_val) + 3))
        if tk == "asr_ensemble":
            ly += 10
        elif tk == "asr_flagship":
            ly -= 2
        anchor = "end" if sx(last_seq) > w - mr - 95 else "start"
        if anchor == "end":
            lx = sx(last_seq) - 7
        parts.append(f'<text class="svg-point-label {cls}" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}">{last_val:.1f}%</text>')
        parts.append("</g>")

    parts.append("</svg>")
    filter_pills = (
        '<div class="conv-filter-bar" role="group" aria-label="Filter convergence SVG tracks">'
        '<button type="button" class="track-pill" data-conv-filter="all" aria-pressed="true">All Tracks</button>'
        + "".join(
            f'<button type="button" class="track-pill" data-conv-filter="{_esc(tk)}" aria-pressed="false">'
            f'<span class="legend-swatch {cls}"></span>{_esc(label)}</button>'
            for tk, label, cls, _pts in series_data
        )
        + "</div>"
    )
    note_txt = (
        f"Metric basis: logged TSV composite WER (Flagship/W2V-BERT/Qwen/Ensemble = 4-split W4; "
        f"*Mobile {_esc(mob_end_exp)} logged 2-split FLEURS/SUBAK.KO mean {mob_end}, while at step {mob_lat_step} "
        f"5-split W5 = {mob_w5_txt} and 4-split W4 = {mob_w4_txt})."
    )
    return (
        f'{filter_pills}'
        f'<div class="viz-frame">{"".join(parts)}</div>'
        f'<p class="viz-note">{_esc(note_txt)}</p>'
    )


def _svg_sota_grouped_bars(leaderboard: list[dict[str, Any]]) -> str:
    chosen_keys = ("flagship", "mobile", "w2v", "ensemble", "bengaliAI/tugstugi_bengaliai-asr_whisper-medium", "bangla-speech-processing/BanglaASR", "openai/whisper-large-v3")
    by_key = {row["key"]: row for row in leaderboard}
    models = [by_key[k] for k in chosen_keys if k in by_key]

    def _m_wer(key: str, split: str) -> float | None:
        return _to_finite(((by_key.get(key) or {}).get("metrics") or {}).get(split, {}).get("wer_pct"))

    mob_sub = _m_wer("mobile", "subakko_bd_test")
    tug_sub = _m_wer("bengaliAI/tugstugi_bengaliai-asr_whisper-medium", "subakko_bd_test")
    mob_ben = _m_wer("mobile", "ben10_dialect_test")
    ens_ben = _m_wer("ensemble", "ben10_dialect_test")
    flag_ben = _m_wer("flagship", "ben10_dialect_test")
    tug_ben = _m_wer("bengaliAI/tugstugi_bengaliai-asr_whisper-medium", "ben10_dialect_test")
    ban_cv = _m_wer("bangla-speech-processing/BanglaASR", "commonvoice_bn_test")

    win_bits: list[str] = []
    if mob_sub is not None and tug_sub is not None:
        win_bits.append(f"Mobile 244M hits {mob_sub:.2f}% on SUBAK.KO (vs tugstugi {tug_sub:.2f}%)")
    if mob_ben is not None and ens_ben is not None and flag_ben is not None and tug_ben is not None:
        win_bits.append(
            f"Mobile {mob_ben:.2f}%, Ensemble {ens_ben:.2f}%, and Flagship {flag_ben:.2f}% beat tugstugi {tug_ben:.2f}% on Ben-10"
        )
    win_summary = "; ".join(win_bits) + (f". BanglaASR was trained directly on Common Voice ({ban_cv:.2f}%)." if ban_cv is not None else ".")

    w, h = 760, 340
    ml, mr, mt, mb = 54, 24, 26, 52
    pw, ph = w - ml - mr, h - mt - mb
    y_max = 140.0

    def sy(val: float) -> float:
        clamped = max(0.0, min(val, y_max))
        return mt + (1.0 - clamped / y_max) * ph

    desc_txt = (
        "Grouped bar chart comparing Shobdo Flagship 809M, Mobile 244M, W2V-BERT 605M CTC, and ROVER Ensemble "
        "against tugstugi, BanglaASR, and zero-shot Whisper-large-v3 across FLEURS, SUBAK.KO, Noisy 5dB, Ben-10 Dialect, "
        f"and Common Voice 17 (lower WER is better). {win_summary}"
    )
    parts: list[str] = [
        f'<svg class="viz-svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="svg-sota-title svg-sota-desc">',
        '<title id="svg-sota-title">5-Split Head-to-Head SOTA WER Comparison</title>',
        f'<desc id="svg-sota-desc">{_esc(desc_txt)}</desc>',
    ]
    for y_tick in range(0, 141, 20):
        yy = sy(y_tick)
        parts.append(f'<line class="svg-grid" x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" />')
        parts.append(f'<text class="svg-tick" x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end">{y_tick}%</text>')

    group_w = pw / max(1, len(ASR_SPLITS))
    inner_w = group_w * 0.78
    n_models = max(1, len(models))
    bar_gap = 2.0
    bar_w = max(5.0, (inner_w - bar_gap * (n_models - 1)) / n_models)

    for gi, (split_key, split_label) in enumerate(ASR_SPLITS):
        gx = ml + gi * group_w + (group_w - inner_w) / 2.0
        for mi, model in enumerate(models):
            val = _to_finite((model["metrics"].get(split_key) or {}).get("wer_pct"))
            if val is None:
                continue
            bx = gx + mi * (bar_w + bar_gap)
            by = sy(val)
            bh = (mt + ph) - by
            readout = f"{model['label']} | {split_label}: {val:.2f}% WER"
            parts.append(
                f'<rect class="svg-bar {model["color_cls"]}" x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(1.0, bh):.1f}" rx="1.5" tabindex="0" data-readout="{_esc(readout)}">'
                f'<title>{_esc(readout)}</title></rect>'
            )
        cx = ml + (gi + 0.5) * group_w
        parts.append(f'<text class="svg-cat-label" x="{cx:.1f}" y="{mt + ph + 20}" text-anchor="middle">{_esc(split_label)}</text>')

    parts.append(f'<line class="svg-axis" x1="{ml}" y1="{mt + ph}" x2="{w - mr}" y2="{mt + ph}" />')
    parts.append(f'<text class="svg-axis-label" x="{ml + pw / 2:.1f}" y="{h - 10}" text-anchor="middle">Held-Out Evaluation Split (n=100 clips each, lower WER % is better)</text>')
    parts.append("</svg>")

    legend = "".join(
        f'<span class="legend-item"><span class="legend-swatch {m["color_cls"]}"></span>{_esc(m["short"])}</span>'
        for m in models
    )
    return (
        f'<div class="viz-frame">{"".join(parts)}</div>'
        f'<div class="viz-legend">{legend}</div>'
        f'<p class="viz-note">Verified wins: {_esc(win_summary)}</p>'
    )


def _svg_pareto_scatter(points: list[dict[str, Any]]) -> str:
    w, h = 760, 320
    ml, mr, mt, mb = 58, 30, 28, 52
    pw, ph = w - ml - mr, h - mt - mb
    min_log = math.log10(120.0)
    max_log = math.log10(4500.0)

    wer_vals = [float(p["wer"]) for p in points if p.get("wer") is not None]
    min_wer = min(wer_vals) if wer_vals else 26.0
    max_wer = max(wer_vals) if wer_vals else 48.0
    # Dynamic lower bound guaranteed <= max(0.0, min_wer - 3.0)
    y_min = max(0.0, math.floor((min_wer - 3.0) / 2.0) * 2.0)
    y_max = max(y_min + 12.0, math.ceil((max_wer + 2.0) / 4.0) * 4.0)
    tick_step = 4.0 if (y_max - y_min) <= 28.0 else 5.0

    def sx(mb_val: float) -> float:
        lv = math.log10(max(120.0, min(4500.0, mb_val)))
        return ml + ((lv - min_log) / (max_log - min_log)) * pw

    def sy(wer: float) -> float:
        return mt + (1.0 - (max(y_min, min(y_max, wer)) - y_min) / max(1e-6, y_max - y_min)) * ph

    # Compute Pareto-optimal points (non-dominated: smaller MB AND lower WER)
    sorted_pts = sorted(points, key=lambda p: (p["mb"], p["wer"]))
    frontier: list[dict[str, Any]] = []
    best_wer = float("inf")
    for pt in sorted_pts:
        if pt["wer"] < best_wer:
            frontier.append(pt)
            best_wer = pt["wer"]

    frontier_desc = ", ".join(f"{p['label']} ({p['mb']:.2f} MB, {p['wer']:.2f}%)" for p in frontier)
    desc_txt = (
        f"Log-scale scatter chart plotting verified Shobdo model footprint in MB against weighted 5-split composite WER % "
        f"(y-axis {y_min:.0f}% to {y_max:.0f}%). Pareto frontier: {frontier_desc or 'n/a'}."
    )
    parts: list[str] = [
        f'<svg class="viz-svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="svg-pareto-title svg-pareto-desc">',
        '<title id="svg-pareto-title">Model Footprint vs Weighted 5-Split WER Pareto Frontier</title>',
        f'<desc id="svg-pareto-desc">{_esc(desc_txt)}</desc>',
    ]
    yt = y_min
    while yt <= y_max + 0.01:
        yy = sy(yt)
        parts.append(f'<line class="svg-grid" x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" />')
        parts.append(f'<text class="svg-tick" x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end">{yt:.0f}%</text>')
        yt += tick_step
    for xt in (150, 250, 500, 1000, 2000, 4000):
        xx = sx(xt)
        parts.append(f'<line class="svg-grid-v" x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" />')
        lbl = f"{xt / 1000:.0f} GB" if xt >= 1000 else f"{xt} MB"
        parts.append(f'<text class="svg-tick" x="{xx:.1f}" y="{mt + ph + 18}" text-anchor="middle">{lbl}</text>')

    parts.append(f'<line class="svg-axis" x1="{ml}" y1="{mt + ph}" x2="{w - mr}" y2="{mt + ph}" />')
    parts.append(f'<line class="svg-axis" x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" />')
    parts.append(f'<text class="svg-axis-label" x="{ml + pw / 2:.1f}" y="{h - 10}" text-anchor="middle">Verified Artifact Footprint (MB, log scale; left &amp; down = better)</text>')

    if len(frontier) >= 2:
        f_coords = " ".join(f"{sx(p['mb']):.1f},{sy(p['wer']):.1f}" for p in frontier)
        parts.append(f'<polyline class="svg-pareto-line" points="{f_coords}" />')

    frontier_set = {p["label"] for p in frontier}
    offsets: dict[str, tuple[float, float, str]] = {
        "Mobile Q5_0 (244M)": (10, -8, "start"),
        "Mobile CT2-INT8 (244M)": (10, 12, "start"),
        "Flagship Q5_0 (809M)": (0, -11, "middle"),
        "Flagship FP16 (809M)": (10, -4, "start"),
        "W2V-BERT 2.0 CTC (605M)": (10, -6, "start"),
        "Qwen3-ASR 1.7B (LoRA)": (10, 4, "start"),
        "ROVER Ensemble (4-arch)": (-10, 4, "end"),
    }
    for pt in points:
        cx, cy = sx(pt["mb"]), sy(pt["wer"])
        is_pf = pt["label"] in frontier_set
        cls = "svg-dot pareto-best" if is_pf else "svg-dot pareto-other"
        dx, dy, anchor = offsets.get(pt["label"], (10, -6, "start"))
        readout = f"{pt['label']}: {pt['mb']:.2f} MB, W5 {pt['wer']:.2f}%"
        parts.append(
            f'<circle class="{cls}" cx="{cx:.1f}" cy="{cy:.1f}" r="{"6.2" if is_pf else "4.8"}" tabindex="0" data-readout="{_esc(readout)}">'
            f'<title>{_esc(readout)}</title></circle>'
        )
        parts.append(
            f'<text class="svg-point-label {"series-emerald" if is_pf else "series-muted"}" '
            f'x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}">{_esc(pt["label"])}</text>'
        )

    parts.append("</svg>")
    return (
        f'<div class="viz-frame">{"".join(parts)}</div>'
        '<div class="viz-legend">'
        '<span class="legend-item"><span class="legend-swatch series-emerald"></span>Pareto-optimal Shobdo model</span>'
        '<span class="legend-item"><span class="legend-swatch series-muted"></span>Non-frontier architecture / FP16 baseline</span>'
        '</div>'
        '<p class="viz-note">Sizes read directly from verified offline_exports.json (GGUF Q5_0 / CT2-INT8) and autoresearch/v3_graph.json (FP16/CTC/LoRA/Ensemble). Y-axis lower bound scales dynamically from max(0, min_wer - 3).</p>'
    )


def _svg_architecture_diagram(data: dict[str, Any]) -> str:
    w, h = 760, 336
    corpus_hrs = _to_finite(data["corpus"].get("total_hours")) or 0.0
    corpus_utts = int(_to_finite(data["corpus"].get("total_utts")) or 0)
    shard_cnt = int(_to_finite(data["corpus"].get("shard_count")) or 52)
    kenlm_lines = int(_to_finite(data["kenlm"].get("lines_used")) or 0)
    kenlm_mb = _to_finite(data["kenlm"].get("klm_mb")) or 0.0
    mob_q5 = data.get("mob_q5_mb")
    flag_q5 = data.get("flag_q5_mb")
    mob_lbl = f"244M | Q5_0 {mob_q5:.0f} MB" if mob_q5 else "244M Whisper-small"
    flag_lbl = f"809M | Q5_0 {flag_q5:.0f} MB" if flag_q5 else "809M turbo LoRA"
    kenlm_lbl = f"5-Gram {kenlm_lines / 1e6:.1f}M ({kenlm_mb:.0f} MB)" if kenlm_lines > 0 else "5-Gram KenLM"

    repos = [
        ("shobdo-v3-asr-mobile", mob_lbl),
        ("shobdo-v3-asr", flag_lbl),
        ("shobdo-v3-asr-ctc", "605M W2V-BERT CTC"),
        ("shobdo-v3-asr-qwen", "1.7B Qwen3-ASR"),
        ("shobdo-v3-rescorer", f"{kenlm_lbl} + GER"),
        ("shobdo-v3-doc", "4B Qwen3-VL NF4"),
        ("shobdo-v3-tts", "24 kHz Qwen3-TTS"),
    ]
    corpus_line = f"{corpus_hrs:.2f}h FLAC ({shard_cnt} sh.) -> 1,000h+"
    rescore_line = f"{kenlm_lines / 1e6:.1f}M KenLM -> 15M + Qwen3 GER"
    parts: list[str] = [
        f'<svg class="viz-svg arch-svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="svg-arch-title svg-arch-desc">',
        '<title id="svg-arch-title">3-Lane Autonomous Colab, Wave-4.5 Pipeline and 7-Repo HF Hub Architecture</title>',
        f'<desc id="svg-arch-desc">Architecture diagram showing 3-lane Colab compute (GPU, TPU v5e-1, CPU-HM with {corpus_utts:,} utterances / {corpus_hrs:.2f}h FLAC scaling toward Wave-4.5 1,000h+ corpus and 15M KenLM) plus Qwen3-0.6B GER feeding through the AutoResearch gate into all 7 Hugging Face Hub repos and the static Studio Space.</desc>',
        '<text class="arch-col-hdr" x="115" y="22" text-anchor="middle">1. Wave-4.5 Corpus &amp; 3-Lane</text>',
        '<text class="arch-col-hdr" x="355" y="22" text-anchor="middle">2. Gate &amp; GER Rescore</text>',
        '<text class="arch-col-hdr" x="615" y="22" text-anchor="middle">3. 7-Repo HF Hub Fleet</text>',
        # Lane boxes
        '<rect class="arch-box arch-gpu" x="18" y="36" width="194" height="68" rx="8" />',
        '<text class="arch-title" x="32" y="57">GPU Lane (T4 / L4 / A100)</text>',
        '<text class="arch-sub" x="32" y="75">Whisper, W2V-BERT, Qwen3-ASR</text>',
        '<text class="arch-sub" x="32" y="91">IndicConformer, Doc &amp; TTS</text>',
        '<rect class="arch-box arch-tpu" x="18" y="114" width="194" height="64" rx="8" />',
        '<text class="arch-title" x="32" y="135">TPU v5e-1 Lane</text>',
        '<text class="arch-sub" x="32" y="153">High-memory scale sweeps</text>',
        '<text class="arch-sub" x="32" y="168">Large-v3 r128 &amp; Med Full-FT</text>',
        '<rect class="arch-box arch-cpu" x="18" y="188" width="194" height="84" rx="8" />',
        '<text class="arch-title" x="32" y="209">CPU-HM &amp; Wave-4.5 Pack</text>',
        f'<text class="arch-sub" x="32" y="228">{_esc(corpus_line)}</text>',
        f'<text class="arch-sub" x="32" y="244">{_esc(rescore_line)}</text>',
        '<text class="arch-sub" x="32" y="260">GGUF / CT2 / ONNX exports</text>',
        # Gate box
        '<rect class="arch-box arch-gate" x="268" y="64" width="174" height="172" rx="9" />',
        '<text class="arch-title" x="355" y="90" text-anchor="middle">AutoResearch v3.5</text>',
        '<text class="arch-title" x="355" y="106" text-anchor="middle">Gate + GER Rescorer</text>',
        '<line class="arch-div" x1="286" y1="118" x2="424" y2="118" />',
        '<text class="arch-sub" x="355" y="138" text-anchor="middle">5-Split Held-Out Eval</text>',
        '<text class="arch-sub" x="355" y="155" text-anchor="middle">Qwen3-0.6B GER Guard</text>',
        '<text class="arch-sub" x="355" y="172" text-anchor="middle">Bangla Canonicalizer</text>',
        '<text class="arch-sub" x="355" y="189" text-anchor="middle">SHA-256 Artifact Check</text>',
        '<text class="arch-sub" x="355" y="206" text-anchor="middle">KEEP / DISCARD Ledger</text>',
        '<text class="arch-sub arch-accent" x="355" y="224" text-anchor="middle">strict JSON + no NaN</text>',
        # Connectors lanes -> gate
        '<path class="arch-conn" d="M 212 70 C 242 70, 240 116, 268 116" />',
        '<path class="arch-conn" d="M 212 146 L 268 146" />',
        '<path class="arch-conn" d="M 212 230 C 242 230, 240 184, 268 184" />',
    ]

    for idx, (repo_name, meta) in enumerate(repos):
        ry = 34 + idx * 36
        parts.append(f'<rect class="arch-box arch-repo" x="492" y="{ry}" width="248" height="30" rx="6" />')
        parts.append(f'<text class="arch-repo-name" x="504" y="{ry + 19}">{_esc(repo_name)}</text>')
        parts.append(f'<text class="arch-repo-meta" x="728" y="{ry + 19}" text-anchor="end">{_esc(meta)}</text>')
        parts.append(f'<path class="arch-conn-sm" d="M 442 150 C 468 150, 466 {ry + 15}, 492 {ry + 15}" />')

    # Footer bar pointing to static Space
    parts.append('<rect class="arch-box arch-space" x="18" y="286" width="722" height="36" rx="7" />')
    parts.append('<text class="arch-title" x="379" y="309" text-anchor="middle">Live Consumer: muhib-karim/shobdo-v3-studio (Static HF Space + Zero-CDN Command Center)</text>')
    parts.append('<path class="arch-conn-sm" d="M 355 236 L 355 286" />')
    parts.append("</svg>")
    return f'<div class="viz-frame">{"".join(parts)}</div>'


def _render_wave4_panel(wave4_items: list[dict[str, Any]], graph_counts: dict[str, int]) -> str:
    n_run = graph_counts.get("running", 0)
    n_pend = graph_counts.get("pending", 0)
    n_keep = graph_counts.get("keep", 0)
    cards_html: list[str] = []
    for item in wave4_items:
        st_low = item["status"].lower()
        pill_cls = {
            "running": "pill-top",
            "keep": "pill-keep",
            "pending": "pill-warn",
            "crash": "pill-crash",
            "discard": "pill-warn",
            "not_registered": "pill-base",
        }.get(st_low, "pill-base")
        st_lbl = item["status"].upper().replace("_", " ")
        meta_bits = [x for x in (item["track"], item["hf_repo"].split("/")[-1] if item["hf_repo"] else "") if x]
        meta_line = " | ".join(meta_bits) if meta_bits else "wave4"
        parent_line = f'Parent: {item["parent_id"]}' if item["parent_id"] else "Frontier root"
        cards_html.append(
            f'<article class="wave4-card is-{_esc(st_low)}">'
            f'<div class="wave4-head"><code class="wave4-id">{_esc(item["exp_id"])}</code>'
            f'<span class="pill {pill_cls}">{_esc(st_lbl)}</span></div>'
            f'<p class="wave4-meta mono">{_esc(meta_line)} | {_esc(parent_line)}</p>'
            f'<p class="wave4-hyp">{_esc(item["hypothesis"])}</p>'
            '</article>'
        )
    summary_bar = (
        '<div class="wave4-summary">'
        f'<span class="pill pill-top">{n_run} RUNNING</span>'
        f'<span class="pill pill-warn">{n_pend} PENDING</span>'
        f'<span class="pill pill-keep">{n_keep} KEEP IN GRAPH</span>'
        '</div>'
    )
    return f'{summary_bar}<div class="wave4-grid">{"".join(cards_html)}</div>'


def _render_leaderboard_table(leaderboard: list[dict[str, Any]]) -> str:
    ext_tug = next((r for r in leaderboard if r["key"] == "bengaliAI/tugstugi_bengaliai-asr_whisper-medium"), None)
    ext_ban = next((r for r in leaderboard if r["key"] == "bangla-speech-processing/BanglaASR"), None)
    best_per_split: dict[str, float] = {}
    for sk, _ in ASR_SPLITS:
        vals = [
            v
            for r in leaderboard
            if (v := _to_finite((r["metrics"].get(sk) or {}).get("wer_pct"))) is not None
        ]
        if vals:
            best_per_split[sk] = min(vals)

    rows_html: list[str] = []
    for row in leaderboard:
        tr_cls = ' class="is-shobdo"' if row["group"] == "shobdo" else ""
        w5_str = f"{row['w5']:.2f}%" if row["w5"] is not None else "n/a"
        badge = ""
        if row["group"] == "shobdo" and row["w5"] is not None and ext_ban and ext_ban["w5"] is not None and row["w5"] < ext_ban["w5"]:
            badge = ' <span class="pill pill-keep">BEAT BanglaASR</span>'
        cells: list[str] = [
            f'<th scope="row"><span class="row-title">{_esc(row["label"])}</span><span class="row-sub">{_esc(row["detail"])}</span></th>',
            f'<td class="mono" data-label="W5 Comp.">{_esc(w5_str)}{badge}</td>',
        ]
        for sk, s_label in ASR_SPLITS:
            entry = row["metrics"].get(sk) or {}
            wer = _to_finite(entry.get("wer_pct"))
            cer = _to_finite(entry.get("cer_pct"))
            if wer is None:
                cells.append(f'<td class="mono" data-label="{_esc(s_label)}">n/a</td>')
                continue
            pill = ""
            if row["group"] == "shobdo":
                tug_wer = _to_finite(((ext_tug or {}).get("metrics") or {}).get(sk, {}).get("wer_pct"))
                ban_wer = _to_finite(((ext_ban or {}).get("metrics") or {}).get(sk, {}).get("wer_pct"))
                if sk in best_per_split and wer <= best_per_split[sk] + 1e-6:
                    pill = '<span class="pill pill-top">#1 BEST</span>'
                elif tug_wer is not None and wer < tug_wer:
                    pill = '<span class="pill pill-keep">BEAT tugstugi</span>'
                elif ban_wer is not None and wer < ban_wer:
                    pill = '<span class="pill pill-keep">BEAT BanglaASR</span>'
            cer_txt = f'<span class="cell-sub">CER {cer:.2f}%</span>' if cer is not None else ""
            cells.append(
                f'<td class="mono" data-label="{_esc(s_label)}">'
                f'<span class="cell-main">{wer:.2f}%</span>{cer_txt}{pill}</td>'
            )
        rows_html.append(f"<tr{tr_cls}>{''.join(cells)}</tr>")

    head_splits = "".join(f'<th scope="col">{_esc(sl)}</th>' for _, sl in ASR_SPLITS)
    return (
        '<div class="table-wrap" tabindex="0" role="region" aria-labelledby="sota-cap">'
        '<table class="data-table">'
        '<caption id="sota-cap">5-Split Head-to-Head ASR Benchmark Matrix (WER % &amp; CER %, n=100 per split)</caption>'
        f'<thead><tr><th scope="col">Model</th><th scope="col">W5 Comp.</th>{head_splits}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        '</table></div>'
    )


def _render_ledger_table(tsv_rows: list[dict[str, str]]) -> str:
    rows_html: list[str] = []
    for row in tsv_rows:
        seq = row.get("_seq") or "0"
        exp_id = row.get("exp_id") or ""
        track = row.get("track") or ""
        gpu = row.get("gpu") or ""
        step = row.get("step_or_epoch") or ""
        metric = row.get("primary_metric") or ""
        raw_val = row.get("primary_val") or ""
        num_val = _to_finite(raw_val)
        data_val = f"{num_val:.6f}" if num_val is not None else "999999"
        status = (row.get("status") or "").upper()
        badge_cls = {
            "KEEP": "pill-keep",
            "BASELINE": "pill-base",
            "DISCARD": "pill-warn",
            "CRASH": "pill-crash",
        }.get(status, "pill-base")
        hyp = row.get("hypothesis") or ""
        sec = row.get("secondary_summary") or ""
        search_blob = f"{exp_id} {track} {gpu} {row.get('hf_repo', '')} {status} {metric} {sec} {hyp}".lower()
        rows_html.append(
            f'<tr data-track="{_esc(track)}" data-status="{_esc(status)}" data-search="{_esc(search_blob)}">'
            f'<td class="mono" data-label="#" data-value="{_esc(seq)}">{_esc(seq)}</td>'
            f'<th scope="row" class="mono" data-value="{_esc(exp_id)}">{_esc(exp_id)}</th>'
            f'<td data-label="Track" data-value="{_esc(track)}">{_esc(track)}</td>'
            f'<td class="mono" data-label="GPU" data-value="{_esc(gpu)}">{_esc(gpu)}</td>'
            f'<td class="mono" data-label="Step/Epoch" data-value="{_esc(step)}">{_esc(step)}</td>'
            f'<td class="mono" data-label="Primary Metric" data-value="{_esc(data_val)}">{_esc(raw_val)}<span class="cell-sub">{_esc(metric)}</span></td>'
            f'<td data-label="Status" data-value="{_esc(status)}"><span class="pill {badge_cls}">{_esc(status)}</span></td>'
            f'<td class="cell-wide" data-label="Hypothesis / Summary">{_esc(hyp)}<span class="cell-sub">{_esc(sec)}</span></td>'
            '</tr>'
        )

    return (
        '<div class="table-wrap" tabindex="0" role="region" aria-labelledby="ledger-cap">'
        '<table id="ledger-table" class="data-table sortable">'
        '<caption id="ledger-cap">Verified AutoResearch Experiment Ledger (autoresearch/v3_results.tsv)</caption>'
        '<thead><tr>'
        '<th scope="col" data-type="number" aria-sort="ascending"><button type="button" commandfor="ledger-table" command="--sort" aria-description="Sortable">#</button></th>'
        '<th scope="col" data-type="text"><button type="button" commandfor="ledger-table" command="--sort" aria-description="Sortable">Experiment</button></th>'
        '<th scope="col" data-type="text"><button type="button" commandfor="ledger-table" command="--sort" aria-description="Sortable">Track</button></th>'
        '<th scope="col" data-type="text"><button type="button" commandfor="ledger-table" command="--sort" aria-description="Sortable">Lane/GPU</button></th>'
        '<th scope="col" data-type="text"><button type="button" commandfor="ledger-table" command="--sort" aria-description="Sortable">Step/Ep</button></th>'
        '<th scope="col" data-type="number"><button type="button" commandfor="ledger-table" command="--sort" aria-description="Sortable">Primary Val</button></th>'
        '<th scope="col" data-type="text"><button type="button" commandfor="ledger-table" command="--sort" aria-description="Sortable">Status</button></th>'
        '<th scope="col">Hypothesis &amp; Secondary Metrics</th>'
        '</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        '</table></div>'
    )


def build_command_center_html(
    *,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    tsv_path: Path | str = DEFAULT_TSV_PATH,
    graph_path: Path | str = DEFAULT_GRAPH_PATH,
    snapshot_path: Path | str | None = DEFAULT_SNAPSHOT_PATH,
) -> str:
    """Render the complete standalone zero-CDN Shobdo v3.5 Command Center HTML."""
    snap_p = Path(snapshot_path) if snapshot_path is not None else None
    data = _collect_data(Path(results_dir), Path(tsv_path), Path(graph_path), snapshot_path=snap_p)
    tsv_rows: list[dict[str, str]] = data["tsv_rows"]
    counts = {"KEEP": 0, "BASELINE": 0, "DISCARD": 0, "CRASH": 0}
    tracks_set: set[str] = set()
    for r in tsv_rows:
        st = (r.get("status") or "").upper()
        if st in counts:
            counts[st] += 1
        if r.get("track"):
            tracks_set.add(r["track"])

    flag_w5 = _w5_wer(data["flag_best_m"])
    mob_w5 = _w5_wer(data["mob_lat_m"])
    mob_w4 = _w4_wer(data["mob_lat_m"])
    mob_subak = _to_finite((data["mob_lat_m"].get("subakko_bd_test") or {}).get("wer_pct"))
    mob_ben10 = _to_finite((data["mob_lat_m"].get("ben10_dialect_test") or {}).get("wer_pct"))
    ens_ben10 = _to_finite((data["ens_lat_m"].get("ben10_dialect_test") or {}).get("wer_pct"))
    by_lb = {r["key"]: r for r in data["leaderboard"]}
    tug_lb = by_lb.get("bengaliAI/tugstugi_bengaliai-asr_whisper-medium") or {}
    ban_lb = by_lb.get("bangla-speech-processing/BanglaASR") or {}
    tug_subak = _to_finite((tug_lb.get("metrics") or {}).get("subakko_bd_test", {}).get("wer_pct"))
    tug_ben10 = _to_finite((tug_lb.get("metrics") or {}).get("ben10_dialect_test", {}).get("wer_pct"))
    tug_w4 = _to_finite(tug_lb.get("w4"))
    ban_w5 = _to_finite(ban_lb.get("w5"))
    flag_step = data.get("flag_best_step") or 0
    mob_step = data.get("mob_lat_step") or 0
    doc_best = _to_finite(data["doc"].get("best_score"))
    doc_porcha_f1 = _to_finite(((data["doc"].get("latest") or {}).get("metrics") or {}).get("porcha_table_test", {}).get("cell_f1"))
    doc_rx_json = _to_finite(((data["doc"].get("latest") or {}).get("metrics") or {}).get("bd_prescription_test", {}).get("json_valid_pct"))
    tts_best_asr_cer = _to_finite(data["tts"].get("best_shobdo_asr_cer_pct"))
    corpus_utts = int(_to_finite(data["corpus"].get("total_utts")) or 0)
    corpus_hrs = _to_finite(data["corpus"].get("total_hours")) or 0.0
    kenlm_lines = int(_to_finite(data["kenlm"].get("lines_used")) or 0)
    kenlm_vocab = int(_to_finite(data["kenlm"].get("vocab_size")) or 0)
    kenlm_mb = _to_finite(data["kenlm"].get("klm_mb")) or 0.0

    flag_sub = f"step {flag_step} ({flag_w5 - ban_w5:+.2f} pp vs BanglaASR)" if (flag_w5 is not None and ban_w5 is not None) else f"step {flag_step}"
    mob_sub = f"step {mob_step} (beats tugstugi {tug_subak:.2f}%)" if (mob_subak is not None and tug_subak is not None) else f"step {mob_step}"
    best_ben_val = min(v for v in (mob_ben10, ens_ben10) if v is not None) if (mob_ben10 is not None or ens_ben10 is not None) else None
    ben_sub = f"beats tugstugi {tug_ben10:.2f}% ({best_ben_val - tug_ben10:+.2f} pp)" if (best_ben_val is not None and tug_ben10 is not None) else "Ben-10 dialect split"
    mob_w4_sub = f"W4 #1 vs tugstugi {tug_w4:.2f}% | W5 {mob_w5:.2f}%" if (mob_w4 is not None and tug_w4 is not None and mob_w5 is not None) else "4-split weighted composite"
    doc_sub = f"Porcha F1 {doc_porcha_f1:.4f} | Rx JSON {doc_rx_json:.0f}%" if (doc_porcha_f1 is not None and doc_rx_json is not None) else "Doc VLM held-out"

    track_opts = "".join(
        f'<option value="{_esc(t)}">{_esc(t)}</option>'
        for t in sorted(tracks_set)
    )
    dynamic_fleet: list[dict[str, str]] = []
    for f in HF_FLEET:
        row_f = dict(f)
        if f["key"] == "asr_mobile" and data.get("mob_q5_mb"):
            row_f["footprint"] = f"{data['mob_q5_mb']:.1f} MB Q5_0 GGUF"
        elif f["key"] == "asr" and data.get("flag_q5_mb"):
            row_f["footprint"] = f"{data['flag_q5_mb']:.1f} MB Q5_0 GGUF"
        elif f["key"] == "rescorer" and kenlm_lines > 0:
            row_f["role"] = f"5-Gram Quantized Bengali LM ({kenlm_lines / 1e6:.1f}M lines, {kenlm_vocab // 1000}k vocab)"
            row_f["footprint"] = f"{kenlm_mb:.2f} MB KLM"
        dynamic_fleet.append(row_f)

    fleet_cards = "".join(
        '<article class="fleet-card">'
        f'<div class="fleet-card-head"><a href="https://huggingface.co/{_esc(f["repo"])}" target="_blank" rel="noopener">{_esc(f["title"])}</a>'
        f'<span class="pill pill-base">{_esc(f["footprint"])}</span></div>'
        f'<p class="fleet-role">{_esc(f["role"])}</p>'
        f'<code class="fleet-id">{_esc(f["repo"])}</code>'
        '</article>'
        for f in dynamic_fleet
    )

    conv_svg = _svg_convergence_chart(tsv_rows, data)
    sota_svg = _svg_sota_grouped_bars(data["leaderboard"])
    pareto_svg = _svg_pareto_scatter(data["pareto_points"])
    arch_svg = _svg_architecture_diagram(data)
    wave4_panel = _render_wave4_panel(data["wave4_items"], data["graph_status_counts"])
    sota_table = _render_leaderboard_table(data["leaderboard"])
    ledger_table = _render_ledger_table(tsv_rows)

    css = """
:root {
  color-scheme: light dark;
  --bg-l: #faf7f0; --bg-d: #101513;
  --surf-l: #ffffff; --surf-d: #17201c;
  --sub-l: #f3ede2; --sub-d: #1e2924;
  --bd-l: #ddd4c5; --bd-d: #2e3d36;
  --bds-l: #c5b9a5; --bds-d: #44584e;
  --ink-l: #151b18; --ink-d: #edf2ef;
  --mut-l: #4c5751; --mut-d: #a6b4ac;
  --acc-l: #b8292f; --acc-d: #e56f74;
  --em-l: #0d664e; --em-d: #4cc29e;
  --em-bg-l: #eef6f3; --em-bg-d: #173028;
  --teal-l: #17727d; --teal-d: #5bc2cd;
  --jute-l: #9a6012; --jute-d: #dfb15b;
  --warn-bg-l: #fcf5e8; --warn-bg-d: #332815;
  --crash-bg-l: #faeef0; --crash-bg-d: #361d20;
  --slate-l: #355070; --slate-d: #8baed6;

  --bg: var(--bg-l); --surface: var(--surf-l); --surface-sub: var(--sub-l);
  --border: var(--bd-l); --border-strong: var(--bds-l);
  --ink: var(--ink-l); --muted: var(--mut-l);
  --accent: var(--acc-l); --emerald: var(--em-l); --emerald-bg: var(--em-bg-l);
  --teal: var(--teal-l); --jute: var(--jute-l); --warn-bg: var(--warn-bg-l);
  --crash-bg: var(--crash-bg-l); --slate: var(--slate-l);
  --ext-a: #6a737d; --ext-b: #8f6b51; --ext-c: #b0a496; --ext-d: #c7bdb1; --ext-e: #9aa5b1; --ext-f: #d0cbc5;

  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --radius: 10px; --radius-sm: 7px; --max-w: 1220px;
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: var(--bg-d); --surface: var(--surf-d); --surface-sub: var(--sub-d);
    --border: var(--bd-d); --border-strong: var(--bds-d);
    --ink: var(--ink-d); --muted: var(--mut-d);
    --accent: var(--acc-d); --emerald: var(--em-d); --emerald-bg: var(--em-bg-d);
    --teal: var(--teal-d); --jute: var(--jute-d); --warn-bg: var(--warn-bg-d);
    --crash-bg: var(--crash-bg-d); --slate: var(--slate-d);
    --ext-a: #98a2ad; --ext-b: #c29b7d; --ext-c: #766d63; --ext-d: #5c564e; --ext-e: #667380; --ext-f: #4c4944;
  }
}

@supports (color: light-dark(white, black)) {
  :root {
    --bg: light-dark(var(--bg-l), var(--bg-d));
    --surface: light-dark(var(--surf-l), var(--surf-d));
    --surface-sub: light-dark(var(--sub-l), var(--sub-d));
    --border: light-dark(var(--bd-l), var(--bd-d));
    --border-strong: light-dark(var(--bds-l), var(--bds-d));
    --ink: light-dark(var(--ink-l), var(--ink-d));
    --muted: light-dark(var(--mut-l), var(--mut-d));
    --accent: light-dark(var(--acc-l), var(--acc-d));
    --emerald: light-dark(var(--em-l), var(--em-d));
    --emerald-bg: light-dark(var(--em-bg-l), var(--em-bg-d));
    --teal: light-dark(var(--teal-l), var(--teal-d));
    --jute: light-dark(var(--jute-l), var(--jute-d));
    --warn-bg: light-dark(var(--warn-bg-l), var(--warn-bg-d));
    --crash-bg: light-dark(var(--crash-bg-l), var(--crash-bg-d));
    --slate: light-dark(var(--slate-l), var(--slate-d));
    --ext-a: light-dark(#6a737d, #98a2ad);
    --ext-b: light-dark(#8f6b51, #c29b7d);
    --ext-c: light-dark(#b0a496, #766d63);
    --ext-d: light-dark(#c7bdb1, #5c564e);
    --ext-e: light-dark(#9aa5b1, #667380);
    --ext-f: light-dark(#d0cbc5, #4c4944);
  }
}

:root:has(> head > meta[name="color-scheme"][content="dark"]) { color-scheme: dark; }
:root:has(> head > meta[name="color-scheme"][content="light"]) { color-scheme: light; }

*, *::before, *::after { box-sizing: border-box; }
html { background: var(--bg); color: var(--ink); font-family: var(--font-sans); line-height: 1.55; scroll-behavior: smooth; }
body { margin: 0; background: var(--bg); color: var(--ink); overflow-wrap: break-word; }
.mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
.sr-only { position: absolute; inline-size: 1px; block-size: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }

.topbar {
  position: sticky; top: 0; z-index: 30;
  background: var(--bg); border-bottom: 1px solid var(--border);
}
.topbar-inner {
  max-inline-size: var(--max-w); margin-inline: auto; padding: 0.72rem 1.15rem;
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.65rem 1rem;
}
.brand { display: flex; align-items: baseline; gap: 0.55rem; font-weight: 800; letter-spacing: -0.02em; font-size: 1.05rem; }
.brand-tag { font-size: 0.75rem; font-weight: 700; color: var(--emerald); background: var(--emerald-bg); padding: 0.14rem 0.52rem; border-radius: 999px; border: 1px solid var(--emerald); }
.top-nav { display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem 0.85rem; }
.top-nav a { color: var(--muted); text-decoration: none; font-size: 0.86rem; font-weight: 600; }
.top-nav a:hover { color: var(--ink); text-decoration: underline; }
.theme-btn {
  appearance: none; cursor: pointer; display: inline-flex; align-items: center; gap: 0.38rem;
  padding: 0.36rem 0.75rem; border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong); background: var(--surface); color: var(--ink);
  font-size: 0.82rem; font-weight: 700; min-block-size: 32px;
  transition: border-color 140ms ease, background-color 140ms ease;
}
.theme-btn:hover { border-color: var(--ink); background: var(--surface-sub); }
.theme-btn:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible, .table-wrap:focus-visible, th button:focus-visible {
  outline: 2px solid var(--ink); outline-offset: 2px;
}
/* Non-color theme button label toggle driven by color-scheme state */
.theme-label-to-dark { display: inline; }
.theme-label-to-light { display: none; }
:root:has(> head > meta[name="color-scheme"][content="dark"]) .theme-label-to-dark { display: none; }
:root:has(> head > meta[name="color-scheme"][content="dark"]) .theme-label-to-light { display: inline; }
@media (prefers-color-scheme: dark) {
  :root:not(:has(> head > meta[name="color-scheme"][content="light"])) .theme-label-to-dark { display: none; }
  :root:not(:has(> head > meta[name="color-scheme"][content="light"])) .theme-label-to-light { display: inline; }
}

main { max-inline-size: var(--max-w); margin-inline: auto; padding: 1.5rem 1.15rem 3rem; }
.hero { padding-block-end: 1.35rem; border-bottom: 1px solid var(--border); }
.hero h1 { margin: 0 0 0.45rem; font-size: clamp(1.6rem, 1.2rem + 1.8vw, 2.35rem); letter-spacing: -0.025em; line-height: 1.16; }
.hero p { margin: 0; max-inline-size: 76ch; color: var(--muted); }
.hero-meta { margin-block-start: 0.7rem; display: flex; flex-wrap: wrap; gap: 0.5rem; font-size: 0.8rem; color: var(--muted); }

.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.8rem; margin-block: 1.35rem 1.6rem; }
.kpi-card { background: var(--surface); border: 1px solid var(--border); border-top: 3px solid var(--emerald); border-radius: var(--radius); padding: 0.9rem 1rem; }
.kpi-card.is-alta { border-top-color: var(--accent); }
.kpi-card.is-jute { border-top-color: var(--jute); }
.kpi-val { font-size: 1.45rem; font-weight: 800; letter-spacing: -0.025em; font-variant-numeric: tabular-nums; line-height: 1.18; }
.kpi-lbl { font-size: 0.82rem; font-weight: 700; color: var(--ink); margin-block-start: 0.25rem; }
.kpi-sub { font-size: 0.75rem; color: var(--muted); margin-block-start: 0.16rem; }

.section { padding-block: 1.6rem; border-top: 1px solid var(--border); }
.section-head { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 0.4rem 1rem; margin-block-end: 0.85rem; }
.section-head h2 { margin: 0; font-size: 1.28rem; letter-spacing: -0.02em; }
.section-desc { margin: 0 0 1rem; max-inline-size: 76ch; color: var(--muted); font-size: 0.92rem; }

.viz-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
.viz-card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 1rem 1.05rem; min-inline-size: 0; }
.viz-card.full-span { grid-column: 1 / -1; }
.viz-card h3 { margin: 0 0 0.55rem; font-size: 1rem; font-weight: 700; }
.viz-frame { inline-size: 100%; overflow-x: auto; }
.viz-svg { display: block; inline-size: 100%; min-inline-size: 560px; block-size: auto; }
.arch-svg { min-inline-size: 620px; }
.viz-legend { display: flex; flex-wrap: wrap; gap: 0.45rem 0.95rem; margin-block-start: 0.55rem; font-size: 0.78rem; color: var(--muted); }
.legend-item { display: inline-flex; align-items: center; gap: 0.35rem; }
.legend-swatch { inline-size: 12px; block-size: 12px; border-radius: 3px; display: inline-block; }
.viz-note { margin: 0.5rem 0 0; font-size: 0.77rem; color: var(--muted); }

/* Theme-adaptive SVG primitives */
.svg-grid { stroke: var(--border); stroke-width: 1; }
.svg-grid-v { stroke: var(--border); stroke-width: 0.8; stroke-dasharray: 3 3; opacity: 0.7; }
.svg-axis { stroke: var(--border-strong); stroke-width: 1.4; }
.svg-tick { fill: var(--muted); font-size: 10.5px; font-family: var(--font-mono); }
.svg-cat-label { fill: var(--ink); font-size: 11px; font-weight: 700; font-family: var(--font-sans); }
.svg-axis-label { fill: var(--muted); font-size: 11px; font-weight: 600; font-family: var(--font-sans); }
.svg-line { fill: none; stroke-width: 2.3; stroke-linejoin: round; stroke-linecap: round; }
.svg-pareto-line { fill: none; stroke: var(--emerald); stroke-width: 2; stroke-dasharray: 5 4; }
.svg-dot { stroke: var(--surface); stroke-width: 1.5; }
.svg-point-label { font-size: 10px; font-weight: 700; font-family: var(--font-mono); }
.svg-bar { stroke: none; }

.series-emerald { stroke: var(--emerald); fill: var(--emerald); color: var(--emerald); background: var(--emerald); }
.series-teal { stroke: var(--teal); fill: var(--teal); color: var(--teal); background: var(--teal); }
.series-jute { stroke: var(--jute); fill: var(--jute); color: var(--jute); background: var(--jute); }
.series-slate { stroke: var(--slate); fill: var(--slate); color: var(--slate); background: var(--slate); }
.series-alta { stroke: var(--accent); fill: var(--accent); color: var(--accent); background: var(--accent); }
.series-muted { stroke: var(--muted); fill: var(--muted); color: var(--muted); background: var(--muted); }
.series-ext-a { fill: var(--ext-a); background: var(--ext-a); }
.series-ext-b { fill: var(--ext-b); background: var(--ext-b); }
.series-ext-c { fill: var(--ext-c); background: var(--ext-c); }
.series-ext-d { fill: var(--ext-d); background: var(--ext-d); }
.series-ext-e { fill: var(--ext-e); background: var(--ext-e); }
.series-ext-f { fill: var(--ext-f); background: var(--ext-f); }
.svg-line.series-emerald, .svg-line.series-teal, .svg-line.series-jute, .svg-line.series-slate, .svg-line.series-alta { fill: none; }
.pareto-best { fill: var(--emerald); stroke: var(--surface); }
.pareto-other { fill: var(--muted); stroke: var(--surface); }

.arch-col-hdr { fill: var(--muted); font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; font-family: var(--font-sans); }
.arch-box { fill: var(--surface-sub); stroke: var(--border-strong); stroke-width: 1.25; }
.arch-gpu { stroke: var(--emerald); fill: var(--emerald-bg); }
.arch-tpu { stroke: var(--jute); fill: var(--warn-bg); }
.arch-cpu { stroke: var(--teal); fill: var(--surface-sub); }
.arch-gate { stroke: var(--accent); fill: var(--surface); stroke-width: 1.6; }
.arch-repo { fill: var(--surface); stroke: var(--border-strong); }
.arch-space { fill: var(--emerald-bg); stroke: var(--emerald); stroke-width: 1.4; }
.arch-div { stroke: var(--border); stroke-width: 1; }
.arch-conn { fill: none; stroke: var(--muted); stroke-width: 1.5; }
.arch-conn-sm { fill: none; stroke: var(--border-strong); stroke-width: 1.25; }
.arch-title { fill: var(--ink); font-size: 11.5px; font-weight: 700; font-family: var(--font-sans); }
.arch-sub { fill: var(--muted); font-size: 10px; font-family: var(--font-sans); }
.arch-accent { fill: var(--accent); font-weight: 700; }
.arch-repo-name { fill: var(--ink); font-size: 10px; font-weight: 700; font-family: var(--font-mono); }
.arch-repo-meta { fill: var(--muted); font-size: 9.2px; font-family: var(--font-mono); }

.fleet-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 0.7rem; margin-block-end: 1rem; }
.fleet-card { background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--emerald); border-radius: var(--radius-sm); padding: 0.75rem 0.9rem; min-inline-size: 0; }
.fleet-card-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.35rem; }
.fleet-card-head a { color: var(--ink); font-weight: 700; font-size: 0.9rem; text-decoration-color: var(--accent); }
.fleet-role { margin: 0.3rem 0 0.25rem; font-size: 0.8rem; color: var(--muted); }
.fleet-id { font-size: 0.74rem; color: var(--muted); overflow-wrap: anywhere; }

.filter-bar { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 0.7rem 0.9rem; margin-block-end: 0.85rem; }
.filter-field { display: flex; flex-direction: column; gap: 0.25rem; min-inline-size: 160px; flex: 1 1 180px; }
.filter-field label { font-size: 0.78rem; font-weight: 700; color: var(--muted); }
.filter-field input, .filter-field select {
  padding: 0.42rem 0.65rem; border: 1px solid var(--border-strong); border-radius: var(--radius-sm);
  background: var(--surface); color: var(--ink); font: inherit; font-size: 0.86rem; min-block-size: 34px;
}
.filter-count { font-size: 0.82rem; font-weight: 600; color: var(--muted); padding-block-end: 0.45rem; }

.table-wrap { container: tablewrap / inline-size; max-inline-size: 100%; max-block-size: 560px; overflow: auto; border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--surface); }
.data-table { inline-size: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.84rem; }
.data-table caption { caption-side: top; text-align: left; padding: 0.65rem 0.85rem 0.35rem; font-size: 0.8rem; font-weight: 700; color: var(--muted); background: var(--surface); }
.data-table th, .data-table td { padding: 0.56rem 0.72rem; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
.data-table thead th { position: sticky; inset-block-start: 0; z-index: 2; background: var(--surface-sub); color: var(--ink); font-weight: 700; white-space: nowrap; border-bottom: 1px solid var(--border-strong); }
.data-table thead th:has(> button) { padding: 0; }
.data-table thead th button {
  appearance: none; cursor: pointer; display: flex; align-items: center; justify-content: space-between; gap: 0.35rem;
  inline-size: 100%; min-block-size: 36px; padding: 0.56rem 0.72rem;
  border: 0; background: transparent; color: inherit; font: inherit; font-weight: 700; text-align: left;
}
.data-table thead th button::after { content: "↕"; font-size: 0.78rem; color: var(--muted); }
.data-table thead th[aria-sort="ascending"] button::after { content: "▲"; color: var(--emerald); }
.data-table thead th[aria-sort="descending"] button::after { content: "▼"; color: var(--emerald); }
.data-table tbody th { position: sticky; inset-inline-start: 0; z-index: 1; background: var(--surface); color: var(--ink); font-weight: 700; }
.data-table tbody tr.is-shobdo th, .data-table tbody tr.is-shobdo td { background: var(--emerald-bg); }
.data-table tbody tr:last-child th, .data-table tbody tr:last-child td { border-bottom: 0; }
.row-title { display: block; font-weight: 700; }
.row-sub { display: block; font-size: 0.73rem; font-weight: 400; color: var(--muted); }
.cell-main { display: block; font-weight: 700; }
.cell-sub { display: block; font-size: 0.72rem; color: var(--muted); margin-block-start: 0.1rem; }

.pill { display: inline-block; margin-block-start: 0.18rem; padding: 0.08rem 0.44rem; border-radius: 999px; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.02em; white-space: nowrap; border: 1px solid var(--border-strong); background: var(--surface-sub); color: var(--ink); }
.pill-keep { color: var(--emerald); background: var(--emerald-bg); border-color: var(--emerald); }
.pill-top { color: var(--surface); background: var(--emerald); border-color: var(--emerald); }
.pill-warn { color: var(--jute); background: var(--warn-bg); border-color: var(--jute); }
.pill-crash { color: var(--accent); background: var(--crash-bg); border-color: var(--accent); }
.pill-base { color: var(--ink); background: var(--surface-sub); border-color: var(--border-strong); }

.conv-filter-bar { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-block-end: 0.55rem; }
.track-pill {
  appearance: none; cursor: pointer; display: inline-flex; align-items: center; gap: 0.32rem;
  padding: 0.22rem 0.6rem; border-radius: 999px; border: 1px solid var(--border-strong);
  background: var(--surface); color: var(--muted); font-size: 0.75rem; font-weight: 700;
  transition: border-color 140ms ease, background-color 140ms ease, color 140ms ease;
}
.track-pill[aria-pressed="true"] { background: var(--ink); color: var(--surface); border-color: var(--ink); }
.conv-series.is-dimmed { opacity: 0.14; }
.svg-readout-bar {
  margin-block-start: 0.85rem; padding: 0.52rem 0.8rem; border: 1px solid var(--border);
  border-inline-start: 3px solid var(--emerald); border-radius: var(--radius-sm);
  background: var(--surface-sub); font-size: 0.82rem; font-family: var(--font-mono); color: var(--ink);
}
.svg-dot:focus-visible, .svg-bar:focus-visible { outline: 2px solid var(--ink); }

.wave4-summary { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-block-end: 0.85rem; }
.wave4-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 0.7rem; }
.wave4-card {
  background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--border-strong);
  border-radius: var(--radius-sm); padding: 0.75rem 0.9rem; min-inline-size: 0;
}
.wave4-card.is-running { border-left-color: var(--emerald); }
.wave4-card.is-pending { border-left-color: var(--jute); }
.wave4-card.is-keep { border-left-color: var(--emerald); background: var(--emerald-bg); }
.wave4-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.35rem; }
.wave4-id { font-size: 0.78rem; font-weight: 700; color: var(--ink); overflow-wrap: anywhere; }
.wave4-meta { margin: 0.28rem 0 0.22rem; font-size: 0.72rem; color: var(--muted); }
.wave4-hyp { margin: 0; font-size: 0.8rem; color: var(--ink); line-height: 1.42; }

footer { max-inline-size: var(--max-w); margin-inline: auto; padding: 1.35rem 1.15rem 2.2rem; border-top: 1px solid var(--border); font-size: 0.82rem; color: var(--muted); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.5rem 1rem; }
footer a { color: var(--accent); }

@container tablewrap (inline-size < 680px) {
  .data-table, .data-table thead, .data-table tbody, .data-table tr, .data-table th, .data-table td { display: block; inline-size: 100%; }
  .data-table thead { display: none; }
  .data-table tbody { display: grid; gap: 0.6rem; padding: 0.55rem; background: var(--surface-sub); }
  .data-table tbody tr { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 0.35rem 0.7rem; }
  .data-table tbody th { position: static; background: var(--surface-sub); border-radius: 4px; padding: 0.35rem 0.45rem; }
  .data-table td { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.25rem 0.75rem; padding: 0.4rem 0; border-bottom: 1px solid var(--border); }
  .data-table td::before { content: attr(data-label); font-size: 0.74rem; font-weight: 700; color: var(--muted); }
  .data-table td.cell-wide { flex-direction: column; }
  .data-table tbody tr td:last-child { border-bottom: 0; }
}

@media (max-width: 960px) {
  .viz-grid { grid-template-columns: 1fr; }
}
@media (forced-colors: active) {
  .kpi-card, .viz-card, .fleet-card, .table-wrap, .theme-btn { border: 1px solid CanvasText; }
  .pill { border: 1px solid CanvasText; }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after { transition-duration: 0.01ms !important; animation-duration: 0.01ms !important; }
}
""".strip()

    js = r"""
(() => {
  const THEME_KEY = "shobdo-cc-theme";
  const metaScheme = document.querySelector('meta[name="color-scheme"]');
  const themeBtn = document.getElementById("theme-toggle-btn");
  const mediaDark = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

  function osScheme() {
    return mediaDark && mediaDark.matches ? "dark" : "light";
  }

  function currentScheme() {
    const val = metaScheme ? metaScheme.getAttribute("content") : "light dark";
    if (val === "light" || val === "dark") return val;
    return osScheme();
  }

  function applyThemePref(pref) {
    if (!metaScheme) return;
    metaScheme.setAttribute("content", pref === "light" || pref === "dark" ? pref : "light dark");
  }

  themeBtn?.addEventListener("click", () => {
    const target = currentScheme() === "dark" ? "light" : "dark";
    try {
      if (target === osScheme()) {
        localStorage.removeItem(THEME_KEY);
        applyThemePref("light dark");
      } else {
        localStorage.setItem(THEME_KEY, target);
        applyThemePref(target);
      }
    } catch {
      applyThemePref(target);
    }
  });

  window.addEventListener("storage", (ev) => {
    if (ev.key === THEME_KEY) {
      applyThemePref(ev.newValue);
    }
  });

  const table = document.getElementById("ledger-table");
  const tbody = table?.tBodies?.[0] || null;
  const searchIn = document.getElementById("ledger-search");
  const trackSel = document.getElementById("ledger-track");
  const statusSel = document.getElementById("ledger-status");
  const countEl = document.getElementById("ledger-count");
  const liveStatus = document.getElementById("ledger-live-status");
  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

  function getCellVal(row, colIdx) {
    const cell = row.cells[colIdx];
    if (!cell) return "";
    return cell.getAttribute("data-value") ?? cell.textContent.trim();
  }

  function reorderRows(container, orderedRows) {
    const hasMoveBefore = typeof container.moveBefore === "function";
    for (const row of orderedRows) {
      if (hasMoveBefore) {
        container.moveBefore(row, null);
      } else {
        container.appendChild(row);
      }
    }
  }

  function sortBy(button) {
    if (!table || !tbody) return;
    const th = button.closest("th");
    if (!th) return;
    const direction = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
    for (const header of table.tHead.rows[0].cells) {
      header.removeAttribute("aria-sort");
    }
    th.setAttribute("aria-sort", direction);
    const colIdx = th.cellIndex;
    const colType = th.getAttribute("data-type") || "text";
    const factor = direction === "ascending" ? 1 : -1;
    const rows = Array.from(tbody.rows);
    rows.sort((a, b) => {
      const av = getCellVal(a, colIdx);
      const bv = getCellVal(b, colIdx);
      if (colType === "number") {
        return factor * (Number(av) - Number(bv));
      }
      return factor * collator.compare(av, bv);
    });
    reorderRows(tbody, rows);
    if (liveStatus) {
      liveStatus.textContent = `Sorted by ${button.textContent.trim()}, ${direction}, ${rows.length} rows`;
    }
  }

  if (table) {
    table.addEventListener("command", (event) => {
      if (event.command === "--sort" && event.source) {
        sortBy(event.source);
      }
    });
    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      for (const button of table.tHead.querySelectorAll('button[command="--sort"]')) {
        button.addEventListener("click", () => sortBy(button));
      }
    }
  }

  function applyFilters() {
    if (!tbody) return;
    const q = (searchIn?.value || "").trim().toLowerCase();
    const trk = trackSel?.value || "all";
    const st = statusSel?.value || "all";
    let visible = 0;
    const total = tbody.rows.length;
    for (const row of tbody.rows) {
      const okTrack = trk === "all" || row.getAttribute("data-track") === trk;
      const okStatus = st === "all" || row.getAttribute("data-status") === st;
      const okQuery = !q || (row.getAttribute("data-search") || "").includes(q);
      const show = okTrack && okStatus && okQuery;
      row.hidden = !show;
      if (show) visible += 1;
    }
    if (countEl) countEl.textContent = `Showing ${visible} / ${total} experiments`;
  }

  searchIn?.addEventListener("input", applyFilters);
  trackSel?.addEventListener("change", applyFilters);
  statusSel?.addEventListener("change", applyFilters);
  applyFilters();

  // Pure-DOM SVG convergence track filter pills & hover/focus readout
  const readoutEl = document.getElementById("svg-readout-bar");
  const convGroups = Array.from(document.querySelectorAll("#svg-conv .conv-series"));
  const convButtons = Array.from(document.querySelectorAll("[data-conv-filter]"));
  for (const btn of convButtons) {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-conv-filter") || "all";
      for (const b of convButtons) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      }
      for (const g of convGroups) {
        const match = target === "all" || g.getAttribute("data-track") === target;
        g.classList.toggle("is-dimmed", !match);
      }
      if (readoutEl) {
        readoutEl.textContent = target === "all"
          ? "Showing all ASR convergence tracks. Hover or focus any SVG dot/bar for exact telemetry."
          : `Filtered convergence SVG to track: ${target}`;
      }
    });
  }

  for (const el of document.querySelectorAll("[data-readout]")) {
    const showReadout = () => {
      if (readoutEl) readoutEl.textContent = el.getAttribute("data-readout") || "";
    };
    el.addEventListener("mouseenter", showReadout);
    el.addEventListener("focus", showReadout);
  }
})();
""".strip()

    meta_summary = {
        "updated_at": data["updated_at"],
        "tsv_runs": len(tsv_rows),
        "keep_runs": counts["KEEP"],
        "flagship_w5_wer_pct": flag_w5,
        "mobile_subakko_wer_pct": mob_subak,
        "ensemble_ben10_wer_pct": ens_ben10,
        "doc_best_score": doc_best,
        "tts_best_shobdo_asr_cer_pct": tts_best_asr_cer,
        "corpus_utts": corpus_utts,
        "kenlm_lines": kenlm_lines,
    }
    meta_json_str = json.dumps(meta_summary, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")

    html_out = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
  <meta name="color-scheme" content="light dark" />
  <script>try{{const t=localStorage.getItem("shobdo-cc-theme");if(t==="light"||t==="dark")document.querySelector('meta[name="color-scheme"]').content=t;}}catch{{}}</script>
  <title>Shobdo v3.5 Command Center | Autonomous Bangla Voice OS Observatory</title>
  <style>
{css}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <span>Shobdo v3.5 Command Center</span>
        <span class="brand-tag">Zero-CDN Observatory</span>
      </div>
      <nav class="top-nav" aria-label="Command Center sections">
        <a href="#charts">Visualizations</a>
        <a href="#wave4">Wave-4/4.5 Queue</a>
        <a href="#sota">5-Split SOTA</a>
        <a href="#fleet">7-Repo Fleet</a>
        <a href="#ledger">Experiment Ledger</a>
        <button id="theme-toggle-btn" class="theme-btn" type="button">
          <span class="theme-label-to-dark">Switch to dark</span>
          <span class="theme-label-to-light">Switch to light</span>
        </button>
      </nav>
    </div>
  </header>

  <main>
    <section class="hero">
      <h1>Shobdo v3.5 Autonomous Research &amp; SOTA Observatory</h1>
      <p>Single-file, zero-CDN engineering observatory generated directly from verified repository artifacts: <code>autoresearch/v3_results.tsv</code>, <code>autoresearch/v3_graph.json</code>, and <code>results/v3/*/eval_metrics.json</code>. Zero fabricated metrics, strict finite JSON, light/dark system-aware palette.</p>
      <div class="hero-meta">
        <span class="pill pill-base">Snapshot: {_esc(data["updated_at"])}</span>
        <span class="pill pill-keep">{counts["KEEP"]} KEEP / {len(tsv_rows)} logged runs</span>
        <span class="pill pill-base">Corpus: {corpus_utts:,} utts ({corpus_hrs:.2f}h)</span>
        <span class="pill pill-base">KenLM-5G: {kenlm_lines / 1e6:.1f}M lines ({kenlm_mb:.2f} MB)</span>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-val">{f"{mob_subak:.2f}%" if mob_subak is not None else "n/a"}</div>
          <div class="kpi-lbl">Mobile 244M SUBAK.KO</div>
          <div class="kpi-sub">{_esc(mob_sub)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-val">{f"{mob_w4:.2f}%" if mob_w4 is not None else "n/a"}</div>
          <div class="kpi-lbl">Mobile 4-Split W4 #1</div>
          <div class="kpi-sub">{_esc(mob_w4_sub)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-val">{f"{flag_w5:.2f}%" if flag_w5 is not None else "n/a"}</div>
          <div class="kpi-lbl">Flagship 809M W5 WER</div>
          <div class="kpi-sub">{_esc(flag_sub)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-val">{f"{best_ben_val:.2f}%" if best_ben_val is not None else "n/a"}</div>
          <div class="kpi-lbl">Ben-10 Dialect Best</div>
          <div class="kpi-sub">{_esc(ben_sub)}</div>
        </div>
        <div class="kpi-card is-jute">
          <div class="kpi-val">{f"{doc_best:.4f}" if doc_best is not None else "n/a"}</div>
          <div class="kpi-lbl">Doc VLM Composite</div>
          <div class="kpi-sub">{_esc(doc_sub)}</div>
        </div>
        <div class="kpi-card is-alta">
          <div class="kpi-val">{f"{tts_best_asr_cer:.2f}%" if tts_best_asr_cer is not None else "n/a"}</div>
          <div class="kpi-lbl">TTS Shobdo RT-CER</div>
          <div class="kpi-sub">24 kHz zero-shot ({len(tsv_rows)} TSV runs, {counts["KEEP"]} KEEP)</div>
        </div>
      </div>
    </section>

    <section id="charts" class="section">
      <div class="section-head">
        <h2>1. Native Inline SVG Research Visualizations</h2>
        <span class="pill pill-base">Computed directly from repo JSON/TSV</span>
      </div>
      <div class="viz-grid">
        <article class="viz-card">
          <h3>AutoResearch WER-to-Zero Convergence Curve</h3>
          {conv_svg}
        </article>
        <article class="viz-card">
          <h3>5-Split Head-to-Head SOTA Grouped Bars</h3>
          {sota_svg}
        </article>
        <article class="viz-card">
          <h3>Model Footprint vs W5 WER Pareto Frontier</h3>
          {pareto_svg}
        </article>
        <article class="viz-card">
          <h3>3-Lane Autonomous Colab, Wave-4.5 &amp; 7-Repo HF Hub</h3>
          {arch_svg}
        </article>
      </div>
      <div id="svg-readout-bar" class="svg-readout-bar" role="status" aria-live="polite">Hover or focus any SVG point or bar for exact telemetry readout.</div>
    </section>

    <section id="wave4" class="section">
      <div class="section-head">
        <h2>Wave-4 / Wave-4.5 Autonomous Frontier &amp; Live Queue</h2>
        <span class="pill pill-base">Sourced dynamically from autoresearch/v3_graph.json</span>
      </div>
      <p class="section-desc">Live DAG frontier tracking Wave-4 and Wave-4.5 corpus packing, 15M KenLM scaling, Qwen3-0.6B GER error correction, IndicConformer SOTA benchmarking, and active GPU/TPU/CPU runs.</p>
      {wave4_panel}
    </section>

    <section id="sota" class="section">
      <div class="section-head">
        <h2>2. 5-Split Head-to-Head SOTA Matrix</h2>
        <span class="pill pill-keep">Verified against v3-sota-bench-02</span>
      </div>
      <p class="section-desc">W5 composite = 0.35 SUBAK.KO + 0.25 FLEURS + 0.15 Noisy 5 dB + 0.15 Common Voice 17 + 0.10 Ben-10 Dialect. Win badges are computed directly from numeric WER comparisons against external baselines.</p>
      {sota_table}
    </section>

    <section id="fleet" class="section">
      <div class="section-head">
        <h2>3. 7-Repo Hugging Face Hub Fleet</h2>
        <span class="pill pill-base">Apache-2.0 / MIT Open Bangla AI</span>
      </div>
      <div class="fleet-grid">{fleet_cards}</div>
    </section>

    <section id="ledger" class="section">
      <div class="section-head">
        <h2>4. Sortable &amp; Filterable AutoResearch Experiment Ledger</h2>
        <span class="pill pill-base">{len(tsv_rows)} rows from autoresearch/v3_results.tsv</span>
      </div>
      <div class="filter-bar">
        <div class="filter-field">
          <label for="ledger-search">Search experiments</label>
          <input id="ledger-search" type="search" placeholder="Filter by ID, GPU, hypothesis..." />
        </div>
        <div class="filter-field">
          <label for="ledger-track">Track</label>
          <select id="ledger-track">
            <option value="all">All tracks</option>
            {track_opts}
          </select>
        </div>
        <div class="filter-field">
          <label for="ledger-status">Status</label>
          <select id="ledger-status">
            <option value="all">All statuses</option>
            <option value="KEEP">KEEP</option>
            <option value="BASELINE">BASELINE</option>
            <option value="DISCARD">DISCARD</option>
            <option value="CRASH">CRASH</option>
          </select>
        </div>
        <div id="ledger-count" class="filter-count">Showing {len(tsv_rows)} / {len(tsv_rows)} experiments</div>
      </div>
      <div id="ledger-live-status" class="sr-only" role="status" aria-live="polite"></div>
      {ledger_table}
    </section>
  </main>

  <footer>
    <span>Shobdo v3.5 Command Center | Built by <code>scripts/v3/build_command_center.py</code> | Zero-CDN standalone HTML</span>
    <span><a href="https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio" target="_blank" rel="noopener">Static Studio Space</a> | <a href="https://github.com/muhib-karim/shobdo" target="_blank" rel="noopener">GitHub</a></span>
  </footer>

  <script id="command-center-meta" type="application/json">{meta_json_str}</script>
  <script>
{js}
  </script>
</body>
</html>
"""
    if "\u2014" in html_out:
        raise ValueError("Generated HTML unexpectedly contains forbidden Unicode em-dash U+2014")
    return html_out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output HTML file path")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Path to results/v3 directory")
    parser.add_argument("--tsv-path", type=Path, default=DEFAULT_TSV_PATH, help="Path to autoresearch/v3_results.tsv")
    parser.add_argument("--graph-path", type=Path, default=DEFAULT_GRAPH_PATH, help="Path to autoresearch/v3_graph.json")
    parser.add_argument("--snapshot-path", type=Path, default=DEFAULT_SNAPSHOT_PATH, help="Fallback snapshot JSON when results/v3 is absent")
    parser.add_argument("--check", action="store_true", help="Exit 0 iff existing --out matches regenerated HTML")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rendered = build_command_center_html(
        results_dir=args.results_dir,
        tsv_path=args.tsv_path,
        graph_path=args.graph_path,
        snapshot_path=args.snapshot_path,
    )
    out_path: Path = args.out
    if args.check:
        if not out_path.is_file():
            print(f"[command-center] MISSING: {out_path}", file=sys.stderr)
            return 1
        existing = out_path.read_text(encoding="utf-8")
        if existing != rendered:
            print(f"[command-center] DRIFT: {out_path} does not match regenerated output", file=sys.stderr)
            return 1
        print(f"[command-center] OK: {out_path} matches regenerated output ({len(rendered.encode('utf-8'))} B)")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    print(f"[command-center] WROTE: {out_path} ({len(rendered.encode('utf-8'))} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
