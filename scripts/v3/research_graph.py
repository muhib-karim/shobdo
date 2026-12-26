#!/usr/bin/env python3
"""Karpathy-style Evolutionary Experiment DAG, Pareto Frontier & SVG Renderer for Shobdo v3.5."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = REPO_ROOT / "autoresearch" / "v3_graph.json"
GRAPH_SVG_PATH = REPO_ROOT / "autoresearch" / "v3_graph.svg"
TSV_PATH = REPO_ROOT / "autoresearch" / "v3_results.tsv"

_MODEL_SIZE_MB: dict[str, float] = {
    "asr_mobile": 185.0,       # whisper-small q5_0 offline binary (~185 MB)
    "asr_w2vbert": 590.0,      # w2v-bert-2.0 INT8 ONNX (~590 MB)
    "asr_qwen3_06b": 640.0,    # Qwen3-ASR-0.6B quantized
    "asr_qwen3": 1650.0,       # Qwen3-ASR-1.7B
    "asr_medium": 1480.0,      # whisper-medium merged
    "asr_flagship": 1550.0,    # whisper-large-v3-turbo
    "asr_dialects": 1550.0,
    "asr_full": 1550.0,
    "asr_soup": 1550.0,
    "asr_largev3": 2950.0,     # whisper-large-v3 1.55B
    "asr_ensemble": 3500.0,
    "asr_rescore": 1900.0,     # CT2 INT8 flagship + mobile + 5-gram KenLM
    "asr_ger": 650.0,          # Qwen3-0.6B LoRA Bangla generative error corrector
}

_ASR_GRAPH_TRACKS = {
    "asr_flagship",
    "asr_dialects",
    "asr_mobile",
    "asr_full",
    "asr_largev3",
    "asr_medium",
    "asr_w2vbert",
    "asr_qwen3",
    "asr_soup",
    "asr_ensemble",
    "asr_rescore",
}


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _infer_model_size_mb(track: str, exp_id: str = "", args: list[str] | None = None) -> float:
    eid_low = str(exp_id or "").lower()
    arg_str = " ".join(str(x) for x in (args or [])).lower()
    if "0.6b" in arg_str or "06b" in eid_low:
        return _MODEL_SIZE_MB["asr_qwen3_06b"]
    return _MODEL_SIZE_MB.get(track, 1550.0)


def _branch_key(node: dict[str, Any]) -> str:
    return f"{node.get('track', '')}::{str(node.get('hf_subdir') or 'root').strip('/') or 'root'}"


def _is_export_node(node: dict[str, Any], outcome: dict[str, Any] | None = None) -> bool:
    return bool(
        node.get("is_export")
        or str(node.get("exp_id") or "").startswith("V3-EXP-")
        or str(node.get("script") or "").endswith("export_asr_mobile.py")
        or str(node.get("primary_metric") or "") == "export_artifacts"
        or (isinstance(outcome, dict) and str(outcome.get("primary_metric") or "") == "export_artifacts")
    )


def _extract_split_wers(metrics_data: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(metrics_data, dict):
        return {}
    entries = list(metrics_data.get("history") or [])
    if not entries and isinstance(metrics_data.get("latest"), dict):
        entries = [metrics_data["latest"]]
    best_splits: dict[str, float] = {}
    for ent in reversed(entries):
        if not isinstance(ent, dict):
            continue
        m = ent.get("metrics") or {}
        if not isinstance(m, dict):
            continue
        for sp in ("fleurs_bn_test", "subakko_bd_test", "subakko_noisy_5db", "ben10_dialect_test", "commonvoice_bn_test"):
            v = (m.get(sp) or {}).get("wer_pct")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                best_splits[sp] = round(float(v), 2)
        if best_splits:
            break
    return best_splits


def load_or_init_graph(graph_path: Path = GRAPH_PATH, tsv_path: Path = TSV_PATH) -> dict[str, Any]:
    """Load existing v3_graph.json or seed a fresh Karpathy Experiment DAG from v3_results.tsv."""
    if graph_path.is_file():
        try:
            data = json.loads(graph_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("nodes"), dict):
                data.setdefault("schema_version", 1)
                data.setdefault("edges", [])
                data.setdefault("pareto_frontier", [])
                data.setdefault("families", {})
                return data
        except Exception:
            pass

    graph: dict[str, Any] = {
        "schema_version": 1,
        "updated_at_utc": _now_utc(),
        "nodes": {},
        "edges": [],
        "pareto_frontier": [],
        "families": {},
    }
    if tsv_path.is_file():
        lines = tsv_path.read_text(encoding="utf-8").splitlines()
        if len(lines) >= 2:
            hdr = [c.strip() for c in lines[0].split("\t")]
            idx = {name: i for i, name in enumerate(hdr)}
            prev_by_track: dict[str, str] = {}
            for row_i, raw in enumerate(lines[1:], 1):
                if not raw.strip():
                    continue
                parts = raw.split("\t")
                if len(parts) < len(hdr):
                    continue
                eid = parts[idx["exp_id"]].strip()
                tr = parts[idx["track"]].strip()
                st = parts[idx["status"]].strip()
                val_s = parts[idx["primary_val"]].strip()
                metric = parts[idx["primary_metric"]].strip()
                sub = parts[idx["hf_subdir"]].strip()
                gpu = parts[idx["gpu"]].strip()
                hyp = parts[idx["hypothesis"]].strip()
                repo = parts[idx["hf_repo"]].strip()
                if metric == "export_artifacts":
                    continue
                node_id = eid if eid not in graph["nodes"] else f"{eid}#{row_i}"
                val_f: float | None = None
                try:
                    vf = float(val_s)
                    if math.isfinite(vf):
                        val_f = vf
                except ValueError:
                    pass
                parent_id = prev_by_track.get(tr)
                node = {
                    "exp_id": node_id,
                    "track": tr,
                    "parent_id": parent_id,
                    "hf_repo": repo,
                    "hf_subdir": "" if sub == "root" else sub,
                    "model_size_mb": _infer_model_size_mb(tr, eid),
                    "hypothesis": hyp,
                    "status": st,
                    "primary_metric": metric,
                    "composite_wer": val_f if tr in _ASR_GRAPH_TRACKS else None,
                    "score": val_f,
                    "split_wers": {},
                    "gpu": gpu,
                    "created_at_utc": _now_utc(),
                    "updated_at_utc": _now_utc(),
                }
                graph["nodes"][node_id] = node
                if parent_id:
                    graph["edges"].append({"from_id": parent_id, "to_id": node_id, "mutation": "historical"})
                if st in ("BASELINE", "KEEP"):
                    prev_by_track[tr] = node_id
    compute_pareto_frontier(graph)
    return graph


def save_graph(graph: dict[str, Any], graph_path: Path = GRAPH_PATH) -> Path:
    graph["updated_at_utc"] = _now_utc()
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = graph_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(graph, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, graph_path)
    return graph_path


def register_node(
    graph: dict[str, Any],
    spec: dict[str, Any],
    *,
    parent_id: str | None = None,
    mutation: str = "seed",
    status: str = "running",
) -> str:
    eid = str(spec["exp_id"])
    tr = str(spec.get("track") or "asr_flagship")
    existing = graph["nodes"].get(eid)
    is_exp = _is_export_node(spec)
    node = {
        **(existing or {}),
        "exp_id": eid,
        "track": tr,
        "parent_id": parent_id or spec.get("parent_id") or (existing or {}).get("parent_id"),
        "hf_repo": str(spec.get("hf_repo") or ""),
        "hf_subdir": str(spec.get("hf_subdir") or "").strip("/"),
        "model_size_mb": float(spec.get("model_size_mb") or _infer_model_size_mb(tr, eid, spec.get("args"))),
        "hypothesis": str(spec.get("hypothesis") or ""),
        "script": str(spec.get("script") or ""),
        "args": list(spec.get("args") or []),
        **({"tiers": str(spec["tiers"])} if spec.get("tiers") else {}),
        **({"max_hours": float(spec["max_hours"])} if spec.get("max_hours") else {}),
        **({"keep_warm": bool(spec["keep_warm"])} if "keep_warm" in spec else {}),
        **({"local_dir": str(spec["local_dir"])} if spec.get("local_dir") else {}),
        **({"is_export": True} if is_exp else {}),
        "status": status,
        "created_at_utc": (existing or {}).get("created_at_utc") or _now_utc(),
        "updated_at_utc": _now_utc(),
    }
    graph["nodes"][eid] = node
    if node["parent_id"]:
        edge = {"from_id": str(node["parent_id"]), "to_id": eid, "mutation": str(spec.get("mutation") or mutation)}
        if edge not in graph["edges"]:
            graph["edges"].append(edge)
    return eid


def record_outcome(
    graph: dict[str, Any],
    exp_id: str,
    outcome: dict[str, Any],
    metrics_data: dict[str, Any] | None = None,
    *,
    gpu: str = "Colab",
    elapsed_s: float = 0.0,
) -> dict[str, Any]:
    node = graph["nodes"].setdefault(exp_id, {"exp_id": exp_id, "track": "unknown", "created_at_utc": _now_utc()})
    tr = str(node.get("track") or "unknown")
    st = str(outcome.get("status") or "DISCARD")
    sc = outcome.get("score")
    is_exp = _is_export_node(node, outcome)
    split_wers = {} if is_exp else _extract_split_wers(metrics_data)
    prev_crashes = int(node.get("crash_count", 0))
    next_crashes = (prev_crashes + 1) if st == "CRASH" else (0 if st == "KEEP" else prev_crashes)
    node.update({
        "status": st,
        "crash_count": next_crashes,
        "primary_metric": str(outcome.get("primary_metric") or ""),
        "score": float(sc) if isinstance(sc, (int, float)) and math.isfinite(float(sc)) else None,
        "composite_wer": (
            None
            if is_exp
            else (
                float(sc)
                if (tr in _ASR_GRAPH_TRACKS and isinstance(sc, (int, float)) and math.isfinite(float(sc)))
                else node.get("composite_wer")
            )
        ),
        "split_wers": split_wers if is_exp else (split_wers or node.get("split_wers") or {}),
        "step_or_epoch": str(outcome.get("step_or_epoch") or ""),
        "gpu": gpu,
        "elapsed_s": round(float(elapsed_s), 1),
        "updated_at_utc": _now_utc(),
        **({"is_export": True} if is_exp else {}),
    })

    if not is_exp:
        bkey = _branch_key(node)
        fam = graph["families"].setdefault(bkey, {"consecutive_discards": 0, "keeps": 0, "best_score": None, "pruned": False})
        if st == "KEEP":
            fam["consecutive_discards"] = 0
            fam["keeps"] = int(fam.get("keeps", 0)) + 1
            fam["pruned"] = False
            if node["score"] is not None:
                prev_b = fam.get("best_score")
                if prev_b is None or (tr == "doc_v3" and node["score"] > prev_b) or (tr != "doc_v3" and node["score"] < prev_b):
                    fam["best_score"] = node["score"]
        elif st == "DISCARD":
            fam["consecutive_discards"] = int(fam.get("consecutive_discards", 0)) + 1

    compute_pareto_frontier(graph)
    return node


def compute_pareto_frontier(graph: dict[str, Any]) -> list[str]:
    """Compute non-dominated ASR Pareto frontier (minimizing model_size_mb and composite_wer)."""
    cands: list[tuple[str, float, float]] = []
    for eid, n in graph.get("nodes", {}).items():
        if _is_export_node(n):
            continue
        if str(n.get("track") or "") not in _ASR_GRAPH_TRACKS:
            continue
        if str(n.get("status") or "") not in ("KEEP", "BASELINE"):
            continue
        wer = n.get("composite_wer")
        sz = n.get("model_size_mb")
        if isinstance(wer, (int, float)) and isinstance(sz, (int, float)) and math.isfinite(float(wer)) and math.isfinite(float(sz)):
            cands.append((eid, float(sz), float(wer)))

    frontier: list[str] = []
    for eid, sz, wer in sorted(cands, key=lambda x: (x[1], x[2])):
        dominated = False
        for o_id, o_sz, o_wer in cands:
            if o_id == eid:
                continue
            if (o_sz <= sz and o_wer <= wer) and (o_sz < sz or o_wer < wer):
                dominated = True
                break
        if not dominated:
            frontier.append(eid)
    graph["pareto_frontier"] = frontier
    return frontier


def prune_stalled_branches(graph: dict[str, Any], max_consecutive_discards: int = 2) -> list[str]:
    """Mark branches with >= max_consecutive_discards consecutive DISCARDs as pruned."""
    newly_pruned: list[str] = []
    for bkey, fam in graph.get("families", {}).items():
        if int(fam.get("consecutive_discards", 0)) >= max_consecutive_discards and not fam.get("pruned"):
            fam["pruned"] = True
            newly_pruned.append(bkey)
    return newly_pruned


def _set_flag(args: list[str], flag: str, val: str) -> list[str]:
    out = list(args)
    for idx, tok in enumerate(out):
        if tok == flag and idx + 1 < len(out):
            out[idx + 1] = val
            return out
    out.extend([flag, val])
    return out


def _worst_split_weights(split_wers: dict[str, float]) -> tuple[str, str]:
    """Return (worst_split_name, source_weights_str) targeted at highest-error split."""
    if not split_wers:
        return "ben10_dialect_test", "ben10=0.32,subakko=0.25,shrutilipi=0.18,telecom=0.12,common_voice=0.08,banglish=0.05"
    worst_sp = max(split_wers.items(), key=lambda kv: kv[1])[0]
    if "ben10" in worst_sp:
        return worst_sp, "ben10=0.36,subakko=0.22,shrutilipi=0.16,telecom=0.12,common_voice=0.08,banglish=0.06"
    if "noisy" in worst_sp:
        return worst_sp, "telecom=0.28,subakko=0.26,shrutilipi=0.18,ben10=0.14,common_voice=0.08,banglish=0.06"
    if "commonvoice" in worst_sp:
        return worst_sp, "common_voice=0.28,subakko=0.26,shrutilipi=0.20,ben10=0.14,telecom=0.08,banglish=0.04"
    return worst_sp, "subakko=0.30,shrutilipi=0.24,fleurs_train=0.14,ben10=0.14,telecom=0.10,common_voice=0.08"


def _wave4_clean_weights(split_wers: dict[str, float]) -> tuple[str, str]:
    """Return balanced Wave-4 sub-5% source weights keeping fleurs_train>=0.06 and ben10<=0.22."""
    if not split_wers:
        return (
            "subakko_bd_test",
            "subakko=0.32,shrutilipi=0.26,ben10=0.14,common_voice=0.10,telecom=0.08,fleurs_train=0.06,banglish=0.04",
        )
    worst_sp = max(split_wers.items(), key=lambda kv: kv[1])[0]
    if "ben10" in worst_sp:
        return (
            worst_sp,
            "ben10=0.22,subakko=0.26,shrutilipi=0.22,common_voice=0.10,telecom=0.08,fleurs_train=0.06,banglish=0.06",
        )
    return (
        worst_sp,
        "subakko=0.32,shrutilipi=0.26,ben10=0.14,common_voice=0.10,telecom=0.08,fleurs_train=0.06,banglish=0.04",
    )


def _wave5_1300h_weights(split_wers: dict[str, float]) -> tuple[str, str]:
    """Return balanced 11-source clean-room weights for the 1,300h+ Wave-5 push."""
    if not split_wers:
        return (
            "subakko_bd_test",
            "subakko=0.22,kathbath=0.14,indicvoices_r=0.13,vaani=0.12,shrutilipi=0.14,ben10=0.10,rasa=0.05,common_voice=0.04,telecom=0.03,fleurs_train=0.02,fleurs_r=0.01",
        )
    worst_sp = max(split_wers.items(), key=lambda kv: kv[1])[0]
    if "ben10" in worst_sp:
        return (
            worst_sp,
            "subakko=0.20,kathbath=0.13,indicvoices_r=0.12,vaani=0.12,shrutilipi=0.14,ben10=0.14,rasa=0.05,common_voice=0.04,telecom=0.03,fleurs_train=0.02,fleurs_r=0.01",
        )
    return (
        worst_sp,
        "subakko=0.22,kathbath=0.14,indicvoices_r=0.13,vaani=0.12,shrutilipi=0.14,ben10=0.10,rasa=0.05,common_voice=0.04,telecom=0.03,fleurs_train=0.02,fleurs_r=0.01",
    )


def _seed_v6_catalog() -> list[dict[str, Any]]:
    """Priority-ordered v3.5 breakthrough catalog across corpus, KenLM, W2V-BERT, Qwen3-ASR, Whisper & Doc."""
    corpus_args = [
        "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
        "--max-subak-shards", "47",
        "--max-indictts", "10000",
        "--max-ben10", "10000",
        "--max-cv", "35000",
        "--cv-repo", "fsicoli/common_voice_22_0",
        "--max-telecom", "15000",
        "--max-banglish", "5500",
        "--max-shrutilipi", "120000",
        "--eval-n", "100",
        "--include-fleurs-train",
        "--source-balanced",
    ]
    return [
        {
            "exp_id": "V3-CORPUS-PACK",
            "track": "asr_corpus",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-pack",
            "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_corpus",
            "script": "scripts/v3/pack_asr_corpus_v3.py",
            "tiers": "CPU-HM,CPU,L4,T4-HM,T4",
            "keep_warm": False,
            "max_hours": 5.0,
            "mutation": "infra_corpus",
            "hypothesis": "Pre-pack ~750h clean-room 16kHz FLAC Parquet corpus (SUBAK+Shrutilipi+CV22+Ben10+Telecom+Banglish)",
            "args": [
                "--target-repo", "muhib-karim/shobdo-v3-asr-corpus",
                "--max-shrutilipi", "120000",
                "--max-subak-shards", "47",
                "--max-cv", "44000",
                "--max-ben10", "12000",
                "--max-telecom", "17000",
                "--max-banglish", "5500",
                "--max-indictts", "10000",
                "--include-fleurs-train",
            ],
        },
        {
            "exp_id": "V3-KENLM-5G",
            "track": "asr_kenlm",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-kenlm",
            "hf_repo": "muhib-karim/shobdo-v3-rescorer",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_kenlm",
            "script": "scripts/v3/build_bangla_kenlm_v3.py",
            "tiers": "CPU-HM,CPU,L4,T4-HM,T4",
            "keep_warm": False,
            "max_hours": 2.0,
            "mutation": "infra_kenlm",
            "hypothesis": "Build 5-gram quantized Bengali KenLM on clean-room Sangraha + IndicCorpV2 + BanglaGEC prose",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-rescorer",
                "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                "--max-lines", "2200000",
                "--order", "5",
            ],
        },
        {
            "exp_id": "V3-W2VBERT-01",
            "track": "asr_w2vbert",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-w2vbert",
            "hf_repo": "muhib-karim/shobdo-v3-asr-ctc",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_w2vbert",
            "script": "scripts/v3/train_w2vbert_ctc_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 4.0,
            "mutation": "arch_w2vbert_ctc",
            "model_size_mb": 590.0,
            "hypothesis": "Meta W2V-BERT 2.0 (MIT) native Bengali CTC + 5-gram KenLM beam decoding + ONNX INT8 export",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-ctc",
                "--base-model", "facebook/w2v-bert-2.0",
                "--kenlm-repo", "muhib-karim/shobdo-v3-rescorer",
                "--max-steps", "5000",
                "--max-minutes", "195",
                "--eval-every", "250",
                "--lr", "8.0e-5",
                "--ema-decay", "0.999",
                "--noise-prob", "0.25",
                "--speed-perturb-prob", "0.25",
                "--export-onnx",
                *corpus_args,
            ],
        },
        {
            "exp_id": "V3-QWEN3-ASR-06B-01",
            "track": "asr_qwen3",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-qwen06b",
            "hf_repo": "muhib-karim/shobdo-v3-asr-qwen",
            "hf_subdir": "challengers/qwen3_06b",
            "local_dir": "results/v3/asr_qwen06b",
            "script": "scripts/v3/train_qwen3_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 4.0,
            "mutation": "arch_qwen3_06b",
            "model_size_mb": 640.0,
            "hypothesis": "Qwen3-ASR-0.6B (Apache-2.0) native Bengali BPE LoRA r=32 + EMA on 750h clean-room corpus",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-qwen",
                "--hf-subdir", "challengers/qwen3_06b",
                "--base-model", "Qwen/Qwen3-ASR-0.6B",
                "--lora-r", "32",
                "--max-steps", "3000",
                "--max-minutes", "195",
                "--eval-every", "250",
                "--lr", "1.0e-4",
                "--ema-decay", "0.999",
                "--noise-prob", "0.25",
                "--speed-perturb-prob", "0.20",
                *corpus_args,
            ],
        },
        {
            "exp_id": "V3-ASR-FULL-02",
            "track": "asr_full",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-asr-full",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v5_turbo_full",
            "local_dir": "results/v3/asr_v5_turbo_full",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 4.0,
            "mutation": "full_ft_ema_pack",
            "model_size_mb": 1550.0,
            "hypothesis": "Full FT Whisper-large-v3-turbo with Shrutilipi+CV22, 30s decode fix, EMA, audio packing, chunked eval",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v5_turbo_full",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--full-finetune",
                "--max-steps", "4500",
                "--max-minutes", "195",
                "--eval-every", "200",
                "--lr", "2.0e-5",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.30",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--label-smoothing", "0.04",
                "--eval-beams", "2",
                "--noise-prob", "0.25",
                *corpus_args,
            ],
        },
        {
            "exp_id": "V3-ASR-LV3-02",
            "track": "asr_largev3",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-asr-lv3",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v5_largev3_emb",
            "local_dir": "results/v3/asr_v5_largev3_emb",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 4.0,
            "mutation": "largev3_emb_ema",
            "model_size_mb": 2950.0,
            "hypothesis": "Whisper-large-v3 (1.55B) LoRA r=64 + embed_tokens/proj_out + Shrutilipi+CV22 + EMA + chunked eval",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v5_largev3_emb",
                "--base-model", "openai/whisper-large-v3",
                "--lora-r", "64",
                "--lora-train-embeddings",
                "--max-steps", "3500",
                "--max-minutes", "195",
                "--eval-every", "200",
                "--lr", "9.0e-5",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.25",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--label-smoothing", "0.04",
                "--eval-beams", "2",
                "--noise-prob", "0.25",
                *corpus_args,
            ],
        },
        {
            "exp_id": "V3-MOB-V6-01",
            "track": "asr_mobile",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-asr-mobile",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_mobile",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 4.0,
            "mutation": "mobile_shrutilipi_ema",
            "model_size_mb": 185.0,
            "hypothesis": "Whisper-small (244M) full FT push to 9000 steps on 750h corpus + EMA + audio packing + chunked eval",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                "--base-model", "openai/whisper-small",
                "--full-finetune",
                "--max-steps", "9000",
                "--max-minutes", "195",
                "--eval-every", "250",
                "--lr", "2.0e-5",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.30",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--specaug-prob", "0.55",
                "--label-smoothing", "0.03",
                "--eval-beams", "2",
                "--noise-prob", "0.22",
                "--skip-initial-eval",
                *corpus_args,
            ],
        },
        {
            "exp_id": "V3-ASR-MED-02",
            "track": "asr_medium",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-asr-med",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v5_medium_full",
            "local_dir": "results/v3/asr_v5_medium_full",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 4.0,
            "mutation": "medium_full_ema",
            "model_size_mb": 1480.0,
            "hypothesis": "Whisper-medium (769M) full FT to step 5500 on 750h corpus + EMA + audio packing + chunked eval",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v5_medium_full",
                "--base-model", "openai/whisper-medium",
                "--full-finetune",
                "--max-steps", "5500",
                "--max-minutes", "195",
                "--eval-every", "250",
                "--lr", "2.5e-5",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.30",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--label-smoothing", "0.04",
                "--eval-beams", "2",
                "--noise-prob", "0.25",
                *corpus_args,
            ],
        },
        {
            "exp_id": "V3-QWEN3-ASR-17B-01",
            "track": "asr_qwen3",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-qwen17b",
            "hf_repo": "muhib-karim/shobdo-v3-asr-qwen",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_qwen17b",
            "script": "scripts/v3/train_qwen3_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 4.0,
            "mutation": "arch_qwen3_17b",
            "model_size_mb": 1650.0,
            "hypothesis": "Qwen3-ASR-1.7B (Apache-2.0) native Bengali BPE LoRA r=32 + EMA on 750h clean-room corpus",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-qwen",
                "--base-model", "Qwen/Qwen3-ASR-1.7B",
                "--lora-r", "32",
                "--max-steps", "2500",
                "--max-minutes", "195",
                "--eval-every", "250",
                "--lr", "6.0e-5",
                "--ema-decay", "0.999",
                "--noise-prob", "0.25",
                "--speed-perturb-prob", "0.20",
                *corpus_args,
            ],
        },
        {
            "exp_id": "V3-ASR-ROOT-V6",
            "track": "asr_flagship",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-asr",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 4.0,
            "mutation": "root_lora_v6",
            "model_size_mb": 1550.0,
            "hypothesis": "Continue Whisper-large-v3-turbo flagship LoRA root to 7500 steps on 750h corpus + EMA + chunked eval",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--max-steps", "7500",
                "--max-minutes", "195",
                "--eval-every", "200",
                "--lr", "4.5e-5",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.25",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--label-smoothing", "0.03",
                "--eval-beams", "2",
                "--noise-prob", "0.20",
                "--skip-initial-eval",
                *corpus_args,
            ],
        },
        {
            "exp_id": "V3-DOC-HTRD-V6",
            "track": "doc_v3",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-doc-htrd",
            "hf_repo": "muhib-karim/shobdo-v3-doc",
            "hf_subdir": "challengers/doc_v6_htrd_lines",
            "local_dir": "results/v3/doc_v6_htrd",
            "script": "scripts/v3/train_doc_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.8,
            "mutation": "doc_cropped_htrd_lines",
            "hypothesis": "Qwen3-VL-4B Doc-VLM with 8,000 real cropped BN-HTRd_Splitted lines + 784k px hi-res + 75% HTRd balance",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-doc",
                "--hf-subdir", "challengers/doc_v6_htrd_lines",
                "--warm-start-root",
                "--max-htrd-lines", "8000",
                "--max-pixels", "784000",
                "--task-balanced",
                "--htrd-weight", "0.75",
                "--max-steps", "1400",
                "--max-minutes", "185",
                "--eval-every", "150",
                "--eval-max-tokens", "1200",
                "--skip-step0-eval",
            ],
        },
        {
            "exp_id": "V3-TTS-V6-01",
            "track": "tts",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-tts",
            "hf_repo": "muhib-karim/shobdo-v3-tts",
            "hf_subdir": "challengers/tts_v6_polish",
            "local_dir": "results/v3/tts_v6_polish",
            "script": "scripts/v3/train_tts_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.4,
            "mutation": "tts_polish",
            "hypothesis": "Qwen3-TTS 0.6B low-LR (2e-6) mid-epoch round-trip polish from root checkpoint",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-tts",
                "--hf-subdir", "challengers/tts_v6_polish",
                "--resume-hf",
                "--lr", "2.0e-6",
                "--num-epochs", "2",
                "--max-minutes", "160",
                "--eval-every-opt-steps", "300",
            ],
        },
        {
            "exp_id": "V3-ASR-TURBO-R128-EMB",
            "track": "asr_flagship",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-turbo-r128",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v6_turbo_r128_emb",
            "local_dir": "results/v3/asr_v6_turbo_r128_emb",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 4.0,
            "mutation": "turbo_r128_emb_warmstart",
            "model_size_mb": 1550.0,
            "hypothesis": "Warm-start Whisper-large-v3-turbo LoRA r=128 + embed_tokens/proj_out with Ben-10 dialect emphasis and EMA",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v6_turbo_r128_emb",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--lora-r", "128",
                "--lora-train-embeddings",
                "--warm-start-root",
                "--max-steps", "8000",
                "--max-minutes", "195",
                "--eval-every", "250",
                "--lr", "3.0e-5",
                "--chunk-eval-sec", "29.0",
                "--ema-decay", "0.999",
                "--eval-beams", "2",
                "--noise-prob", "0.22",
                "--label-smoothing", "0.03",
                "--source-weights", "ben10=0.34,subakko=0.22,shrutilipi=0.16,telecom=0.12,common_voice=0.10,banglish=0.06",
                *corpus_args,
            ],
        },
        {
            "exp_id": "V3-NBEST-KENLM-ROVER-01",
            "track": "asr_rescore",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-rescore",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_rescore",
            "script": "scripts/v3/rescore_nbest_v3.py",
            "tiers": "CPU-HM,CPU",
            "keep_warm": False,
            "max_hours": 2.5,
            "mutation": "cpu_nbest_kenlm_rover",
            "model_size_mb": 1900.0,
            "hypothesis": "Parallel CPU-HM N-best beam=5 + 5-gram KenLM rescoring + ROVER fusion + Bangla error anatomy",
            "args": [
                "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                "--beam-size", "5",
            ],
        },
        {
            "exp_id": "V3-ASR-DIALECT-CURRICULUM-01",
            "track": "asr_dialects",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-dialect-curr",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v6_dialect_curr",
            "local_dir": "results/v3/asr_v6_dialect_curr",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 4.0,
            "mutation": "dialect_curriculum_ben10_45",
            "model_size_mb": 1550.0,
            "hypothesis": "Warm-start Whisper-large-v3-turbo LoRA r=64 + embeddings targeting Ben-10 dialects (0.45) and noisy telephony",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v6_dialect_curr",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--warm-start-root",
                "--lora-r", "64",
                "--lora-train-embeddings",
                "--max-steps", "6000",
                "--max-minutes", "195",
                "--eval-every", "250",
                "--lr", "2.5e-5",
                "--noise-prob", "0.30",
                "--chunk-eval-sec", "29.0",
                "--source-weights", "ben10=0.45,subakko=0.20,shrutilipi=0.15,telecom=0.12,common_voice=0.05,banglish=0.03",
                *corpus_args,
            ],
        },
    ]


def propose_next_experiments(
    graph: dict[str, Any],
    *,
    active_ids: set[str],
    pending_ids: set[str],
    corpus_ready: bool = False,
    kenlm_ready: bool = False,
) -> list[dict[str, Any]]:
    """Propose next Karpathy DAG experiments: infra multipliers, multi-arch tournament, curriculum mutations, soup, pseudo, ensemble."""
    nodes = graph.get("nodes") or {}
    families = graph.get("families") or {}
    seen_ids = set(nodes.keys()) | set(active_ids) | set(pending_ids)
    # Skip completed/baseline nodes and live IDs so orphaned running/pending nodes resume on restart
    done_or_queued = {
        eid for eid, n in nodes.items()
        if str(n.get("status") or "") in ("KEEP", "DISCARD", "BASELINE")
        or (str(n.get("status") or "") == "CRASH" and int(n.get("crash_count", 0)) >= 2)
    } | set(active_ids) | set(pending_ids)

    proposals: list[dict[str, Any]] = []
    catalog = _seed_v6_catalog()
    by_id = {c["exp_id"]: c for c in catalog}

    # 0. Infra multipliers first (plus upgraded 6M-line 5-gram KenLM on parallel CPU-HM)
    if not corpus_ready and "V3-CORPUS-PACK" not in done_or_queued:
        proposals.append(dict(by_id["V3-CORPUS-PACK"]))
    if not kenlm_ready and "V3-KENLM-5G" not in done_or_queued:
        proposals.append(dict(by_id["V3-KENLM-5G"]))
    if (
        corpus_ready
        and kenlm_ready
        and str((nodes.get("V3-KENLM-5G") or {}).get("status") or "") == "KEEP"
        and "V3-KENLM-5G-V2" not in done_or_queued
        and not families.get("asr_kenlm::root", {}).get("pruned")
    ):
        klm2 = dict(by_id["V3-KENLM-5G"])
        klm2["exp_id"] = "V3-KENLM-5G-V2"
        klm2["parent_id"] = "V3-KENLM-5G"
        klm2["preferred_account"] = "karim"
        klm2["session_prefix"] = "shobdo-v3-kenlm-v2"
        klm2["tiers"] = "CPU-HM,CPU"
        klm2["keep_warm"] = False
        klm2["max_hours"] = 3.0
        klm2["mutation"] = "infra_kenlm_6m"
        klm2["hypothesis"] = "Upgrade 5-gram quantized Bengali KenLM from 2.2M to 6M clean-room lines on parallel CPU-HM"
        klm2["args"] = _set_flag(list(by_id["V3-KENLM-5G"]["args"]), "--max-lines", "6000000")
        proposals.append(klm2)

    rsc1_status = str((nodes.get("V3-NBEST-KENLM-ROVER-01") or {}).get("status") or "")
    if (
        corpus_ready
        and kenlm_ready
        and "V3-NBEST-KENLM-ROVER-01" not in done_or_queued
        and rsc1_status != "CRASH"
        and not families.get("asr_rescore::root", {}).get("pruned")
    ):
        proposals.append(dict(by_id["V3-NBEST-KENLM-ROVER-01"]))
    elif (
        corpus_ready
        and kenlm_ready
        and rsc1_status == "CRASH"
        and "V3-NBEST-KENLM-ROVER-02" not in done_or_queued
        and not families.get("asr_rescore::root", {}).get("pruned")
    ):
        rsc2 = dict(by_id["V3-NBEST-KENLM-ROVER-01"])
        rsc2["exp_id"] = "V3-NBEST-KENLM-ROVER-02"
        rsc2["parent_id"] = "V3-NBEST-KENLM-ROVER-01"
        rsc2["mutation"] = "cpu_nbest_kenlm_rover_npy_fix"
        rsc2["args"] = list(by_id["V3-NBEST-KENLM-ROVER-01"]["args"])
        proposals.append(rsc2)

    # 0b. Wave-4 Sub-5% WER Frontier (1,000h+ clean corpus, 15M KenLM, long-horizon Full FT, Qwen3-0.6B GER)
    if corpus_ready:
        w4_corpus_args = [
            "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
            "--max-subak-shards", "47",
            "--max-indictts", "15000",
            "--max-ben10", "15000",
            "--max-cv", "80000",
            "--cv-repo", "fsicoli/common_voice_22_0",
            "--max-telecom", "25000",
            "--max-banglish", "10000",
            "--max-shrutilipi", "300000",
            "--eval-n", "100",
            "--include-fleurs-train",
            "--source-balanced",
        ]
        w4_clean_sw = "subakko=0.22,kathbath=0.14,indicvoices_r=0.12,vaani=0.12,shrutilipi=0.14,ben10=0.10,rasa=0.05,common_voice=0.05,telecom=0.03,fleurs_train=0.02,banglish=0.01"
        pack_1000h_args = [
            "--target-repo", "muhib-karim/shobdo-v3-asr-corpus",
            "--reuse-existing-eval",
            "--max-subak-shards", "47",
            "--max-shrutilipi", "300000",
            "--max-cv", "80000",
            "--max-ben10", "15000",
            "--max-telecom", "25000",
            "--max-banglish", "10000",
            "--max-indictts", "15000",
            "--include-fleurs-train",
            "--include-fleurs-r",
        ]
        if (
            "V4-CORPUS-PACK-1000H" not in done_or_queued
            and not families.get("asr_corpus::root", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": "V4-CORPUS-PACK-1000H",
                "parent_id": "V3-CORPUS-PACK",
                "track": "asr_corpus",
                "preferred_account": "karim",
                "session_prefix": "shobdo-v4-pack-1000h",
                "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
                "hf_subdir": "",
                "local_dir": "results/v3/v4_corpus_1000h",
                "script": "scripts/v3/pack_asr_corpus_v3.py",
                "tiers": "CPU-HM,CPU",
                "keep_warm": False,
                "max_hours": 6.0,
                "mutation": "infra_corpus_1000h_locked_eval",
                "hypothesis": "Expand clean-room Bangla ASR corpus to 1,000h+ (Shrutilipi 300k, CV22 80k, FLEURS-R, Telecom 25k) preserving locked eval verbatim",
                "args": list(pack_1000h_args),
            })
        if (
            str((nodes.get("V4-CORPUS-PACK-1000H") or {}).get("status") or "") == "CRASH"
            and "V4-CORPUS-PACK-1000H-02" not in done_or_queued
            and not families.get("asr_corpus::root", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": "V4-CORPUS-PACK-1000H-02",
                "parent_id": "V4-CORPUS-PACK-1000H",
                "track": "asr_corpus",
                "preferred_account": "karim",
                "session_prefix": "shobdo-v4-pack-1000h-r2",
                "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
                "hf_subdir": "",
                "local_dir": "results/v3/v4_corpus_1000h",
                "script": "scripts/v3/pack_asr_corpus_v3.py",
                "tiers": "CPU-HM,CPU",
                "keep_warm": False,
                "max_hours": 6.0,
                "mutation": "infra_corpus_1000h_batched_retry",
                "hypothesis": "Retry 1,000h+ clean-room Bangla corpus pack with batched shard uploads and local pruning to stay under Colab CPU disk limits",
                "args": [*pack_1000h_args, "--upload-batch-shards", "16"],
            })
        pack_1000h_winner = (
            "V4-CORPUS-PACK-1000H-02"
            if str((nodes.get("V4-CORPUS-PACK-1000H-02") or {}).get("status") or "") == "KEEP"
            else (
                "V4-CORPUS-PACK-1000H"
                if str((nodes.get("V4-CORPUS-PACK-1000H") or {}).get("status") or "") == "KEEP"
                else None
            )
        )
        if (
            pack_1000h_winner is not None
            and "V4-CORPUS-GATED-1500H" not in done_or_queued
            and not families.get("asr_corpus::root", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": "V4-CORPUS-GATED-1500H",
                "parent_id": pack_1000h_winner,
                "track": "asr_corpus",
                "preferred_account": "karim",
                "session_prefix": "shobdo-v4-pack-gated",
                "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
                "hf_subdir": "",
                "local_dir": "results/v3/v4_corpus_gated_1500h",
                "script": "scripts/v3/pack_asr_corpus_v3.py",
                "tiers": "CPU-HM,CPU",
                "keep_warm": False,
                "max_hours": 5.5,
                "mutation": "infra_corpus_gated_1500h_append",
                "hypothesis": "Incrementally append unlocked clean-room Kathbath (~116h), Rasa (~57h), IndicVoices-R (~112h), Vaani (~162h), and opportunistic bangla-10k preview shards",
                "args": [
                    "--target-repo", "muhib-karim/shobdo-v3-asr-corpus",
                    "--append-existing",
                    "--reuse-existing-eval",
                    "--max-subak-shards", "0",
                    "--max-shrutilipi", "0",
                    "--max-cv", "0",
                    "--max-ben10", "0",
                    "--max-telecom", "0",
                    "--max-banglish", "0",
                    "--max-indictts", "0",
                    "--max-kathbath", "50000",
                    "--max-indicvoices-r", "42000",
                    "--max-rasa", "32000",
                    "--max-vaani", "65000",
                    "--max-vaani-shards", "180",
                    "--vaani-max-minutes", "110",
                    "--max-bangla10k", "120000",
                ],
            })
        if (
            "V4-SOTA-INDIC-CONFORMER-01" not in done_or_queued
            and not families.get("asr_sota_bench::root", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": "V4-SOTA-INDIC-CONFORMER-01",
                "track": "asr_sota_bench",
                "preferred_account": "muhib",
                "session_prefix": "shobdo-v4-sota-ic",
                "hf_repo": "muhib-karim/shobdo-v3-asr",
                "hf_subdir": "",
                "local_dir": "results/v3/v4_sota_indic_conformer",
                "script": "scripts/v3/bench_v3_baselines.py",
                "tiers": "H100,A100,G4,L4,T4-HM,T4",
                "keep_warm": True,
                "max_hours": 1.5,
                "mutation": "sota_bench_indic_conformer_600m",
                "hypothesis": "Benchmark unlocked MIT ai4bharat/indic-conformer-600m-multilingual across all 5 locked held-out Bangla splits",
                "args": [
                    "--skip-doc",
                    "--no-upload",
                    "--all-5-splits",
                    "--asr-baselines", "ai4bharat/indic-conformer-600m-multilingual",
                    "--eval-n-asr", "100",
                ],
            })
        if (
            kenlm_ready
            and str((nodes.get("V3-KENLM-5G-V2") or {}).get("status") or "") == "KEEP"
            and "V4-KENLM-5G-15M" not in done_or_queued
            and not families.get("asr_kenlm::root", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": "V4-KENLM-5G-15M",
                "parent_id": "V3-KENLM-5G-V2",
                "track": "asr_kenlm",
                "preferred_account": "karim",
                "session_prefix": "shobdo-v4-kenlm-15m",
                "hf_repo": "muhib-karim/shobdo-v3-rescorer",
                "hf_subdir": "",
                "local_dir": "results/v3/v4_kenlm_15m",
                "script": "scripts/v3/build_bangla_kenlm_v3.py",
                "tiers": "CPU-HM,CPU",
                "keep_warm": False,
                "max_hours": 4.0,
                "mutation": "infra_kenlm_15m",
                "hypothesis": "Scale 5-gram quantized Bengali KenLM from 6M to 15M clean-room sentences and 300k unigrams",
                "args": [
                    "--hf-repo", "muhib-karim/shobdo-v3-rescorer",
                    "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                    "--max-lines", "15000000",
                    "--max-unigrams", "300000",
                ],
            })
        if (
            str((nodes.get("V3-MOB-V6-02") or {}).get("status") or "") == "KEEP"
            and "V4-MOB-SUB10-01" not in done_or_queued
            and not families.get("asr_mobile::root", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": "V4-MOB-SUB10-01",
                "parent_id": "V3-MOB-V6-02",
                "track": "asr_mobile",
                "preferred_account": "muhib",
                "session_prefix": "shobdo-v4-mob-sub10",
                "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
                "hf_subdir": "",
                "local_dir": "results/v3/v4-mob-sub10-01",
                "script": "scripts/v3/train_asr_v3.py",
                "tiers": "H100,A100,G4,L4,T4-HM,T4",
                "max_hours": 4.0,
                "model_size_mb": 465.0,
                "mutation": "mobile_full_ft_18k_clean_beam4",
                "hypothesis": "Push Whisper-small 244M Full FT from step 7750 to 18k with dropout=0.08, beam=4, and balanced clean weights",
                "args": [
                    "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                    "--base-model", "openai/whisper-small",
                    "--full-finetune",
                    "--max-steps", "18000",
                    "--max-minutes", "210",
                    "--eval-every", "300",
                    "--lr", "1.2e-5",
                    "--model-dropout", "0.08",
                    "--speed-perturb-prob", "0.25",
                    "--pack-audio-prob", "0.30",
                    "--ema-decay", "0.999",
                    "--chunk-eval-sec", "29.0",
                    "--specaug-prob", "0.55",
                    "--label-smoothing", "0.04",
                    "--eval-beams", "4",
                    "--noise-prob", "0.22",
                    "--skip-initial-eval",
                    "--source-weights", w4_clean_sw,
                    *w4_corpus_args,
                ],
            })
        if (
            "V4-ASR-MED-FULL-01" not in done_or_queued
            and not families.get("asr_medium::challengers/asr_v7_medium_full", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": "V4-ASR-MED-FULL-01",
                "track": "asr_medium",
                "preferred_account": "karim",
                "session_prefix": "shobdo-v4-med-full",
                "hf_repo": "muhib-karim/shobdo-v3-asr",
                "hf_subdir": "challengers/asr_v7_medium_full",
                "local_dir": "results/v3/v4-asr-med-full-01",
                "script": "scripts/v3/train_asr_v3.py",
                "tiers": "H100,A100,G4,L4,T4-HM,T4",
                "max_hours": 4.0,
                "model_size_mb": 1530.0,
                "mutation": "whisper_medium_full_ft_16k_dropout",
                "hypothesis": "Train 24-decoder-layer Whisper-medium Full FT (Kaggle #1 architecture) with dropout=0.10, beam=4, clean balanced weights",
                "args": [
                    "--hf-repo", "muhib-karim/shobdo-v3-asr",
                    "--hf-subdir", "challengers/asr_v7_medium_full",
                    "--base-model", "openai/whisper-medium",
                    "--full-finetune",
                    "--max-steps", "16000",
                    "--max-minutes", "210",
                    "--eval-every", "400",
                    "--lr", "2.0e-5",
                    "--model-dropout", "0.10",
                    "--speed-perturb-prob", "0.25",
                    "--pack-audio-prob", "0.30",
                    "--ema-decay", "0.999",
                    "--chunk-eval-sec", "29.0",
                    "--specaug-prob", "0.50",
                    "--label-smoothing", "0.04",
                    "--eval-beams", "4",
                    "--noise-prob", "0.22",
                    "--skip-initial-eval",
                    "--source-weights", w4_clean_sw,
                    *w4_corpus_args,
                ],
            })
        if (
            "V4-ASR-LV3-R128-01" not in done_or_queued
            and not families.get("asr_largev3::challengers/asr_v7_largev3_r128", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": "V4-ASR-LV3-R128-01",
                "track": "asr_largev3",
                "preferred_account": "muhib",
                "session_prefix": "shobdo-v4-lv3-r128",
                "hf_repo": "muhib-karim/shobdo-v3-asr",
                "hf_subdir": "challengers/asr_v7_largev3_r128",
                "local_dir": "results/v3/v4-asr-lv3-r128-01",
                "script": "scripts/v3/train_asr_v3.py",
                "tiers": "H100,A100,G4,L4,T4-HM,T4",
                "max_hours": 4.0,
                "model_size_mb": 3090.0,
                "mutation": "whisper_largev3_r128_emb_12k",
                "hypothesis": "Train 32-decoder-layer Whisper-large-v3 (1.55B) LoRA r=128 + embeddings with beam=4 and balanced clean weights",
                "args": [
                    "--hf-repo", "muhib-karim/shobdo-v3-asr",
                    "--hf-subdir", "challengers/asr_v7_largev3_r128",
                    "--base-model", "openai/whisper-large-v3",
                    "--lora-r", "128",
                    "--lora-train-embeddings",
                    "--max-steps", "12000",
                    "--max-minutes", "210",
                    "--eval-every", "400",
                    "--lr", "4.0e-5",
                    "--speed-perturb-prob", "0.25",
                    "--pack-audio-prob", "0.25",
                    "--ema-decay", "0.999",
                    "--chunk-eval-sec", "29.0",
                    "--specaug-prob", "0.50",
                    "--label-smoothing", "0.04",
                    "--eval-beams", "4",
                    "--noise-prob", "0.22",
                    "--skip-initial-eval",
                    "--source-weights", w4_clean_sw,
                    *w4_corpus_args,
                ],
            })
        if (
            "V4-GER-QWEN06B-01" not in done_or_queued
            and not families.get("asr_ger::ger_qwen3_06b", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": "V4-GER-QWEN06B-01",
                "track": "asr_ger",
                "preferred_account": "karim",
                "session_prefix": "shobdo-v4-ger-06b",
                "hf_repo": "muhib-karim/shobdo-v3-rescorer",
                "hf_subdir": "ger_qwen3_06b",
                "local_dir": "results/v3/v4-ger-qwen06b-01",
                "script": "scripts/v3/train_ger_rescorer_v4.py",
                "tiers": "H100,A100,G4,L4,T4-HM,T4",
                "max_hours": 3.8,
                "model_size_mb": 650.0,
                "mutation": "ger_qwen3_06b_gec_asr",
                "hypothesis": "Train clean-room Qwen3-0.6B LoRA Bangla generative error corrector with hallucination guard on BanglaGEC + ASR transcripts",
                "args": [
                    "--hf-repo", "muhib-karim/shobdo-v3-rescorer",
                    "--hf-subdir", "ger_qwen3_06b",
                    "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                    "--max-steps", "3500",
                    "--max-minutes", "195",
                    "--eval-every", "500",
                    "--lr", "1.5e-4",
                    "--lora-r", "32",
                    "--max-gec-rows", "120000",
                ],
            })
        if (
            str((nodes.get("V3-ASR-FULL-03") or {}).get("status") or "") in ("KEEP", "DISCARD")
            and "V4-ASR-TURBO-FULL-04" not in done_or_queued
            and not families.get("asr_full::challengers/asr_v5_turbo_full", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": "V4-ASR-TURBO-FULL-04",
                "parent_id": "V3-ASR-FULL-03",
                "track": "asr_full",
                "preferred_account": "karim",
                "session_prefix": "shobdo-v4-turbo-full",
                "hf_repo": "muhib-karim/shobdo-v3-asr",
                "hf_subdir": "challengers/asr_v5_turbo_full",
                "local_dir": "results/v3/v4-asr-turbo-full-04",
                "script": "scripts/v3/train_asr_v3.py",
                "tiers": "H100,A100,G4,L4,T4-HM,T4",
                "max_hours": 4.0,
                "model_size_mb": 1550.0,
                "mutation": "turbo_full_ft_18k_clean_beam4",
                "hypothesis": "Continue Whisper-large-v3-turbo Full FT to 18k steps with dropout=0.08, beam=4, balanced clean weights",
                "args": [
                    "--hf-repo", "muhib-karim/shobdo-v3-asr",
                    "--hf-subdir", "challengers/asr_v5_turbo_full",
                    "--base-model", "openai/whisper-large-v3-turbo",
                    "--full-finetune",
                    "--max-steps", "18000",
                    "--max-minutes", "210",
                    "--eval-every", "400",
                    "--lr", "1.2e-5",
                    "--model-dropout", "0.08",
                    "--eval-beams", "4",
                    "--skip-initial-eval",
                    "--source-weights", "subakko=0.30,shrutilipi=0.25,ben10=0.16,common_voice=0.11,telecom=0.08,fleurs_train=0.05,banglish=0.05",
                    *w4_corpus_args,
                ],
            })
        if (
            kenlm_ready
            and (
                str((nodes.get("V4-KENLM-5G-15M") or {}).get("status") or "") == "KEEP"
                or str((nodes.get("V4-MOB-SUB10-01") or {}).get("status") or "") == "KEEP"
            )
            and "V4-NBEST-KENLM-ROVER-03" not in done_or_queued
            and not families.get("asr_rescore::root", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": "V4-NBEST-KENLM-ROVER-03",
                "parent_id": "V4-KENLM-5G-15M",
                "track": "asr_rescore",
                "preferred_account": "muhib",
                "session_prefix": "shobdo-v4-rescore",
                "hf_repo": "muhib-karim/shobdo-v3-asr",
                "hf_subdir": "",
                "local_dir": "results/v3/asr_rescore",
                "script": "scripts/v3/rescore_nbest_v3.py",
                "tiers": "CPU-HM,CPU",
                "keep_warm": False,
                "max_hours": 3.5,
                "mutation": "cpu_nbest_15m_kenlm_rover_v4",
                "model_size_mb": 1900.0,
                "hypothesis": "Re-score N-best beam=5 hypotheses using 15M-line 5-gram KenLM and updated Wave-4 checkpoints",
                "args": [
                    "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                    "--beam-size", "5",
                ],
            })

        # 0c. Wave-5 1,300h+ Breakthrough Push (unlocked once V4-CORPUS-GATED-1500H completes KEEP)
        if str((nodes.get("V4-CORPUS-GATED-1500H") or {}).get("status") or "") == "KEEP":
            _w5_sp, w5_clean_sw = _wave5_1300h_weights({})
            del _w5_sp
            if (
                "V5-MOB-1300H-PUSH" not in done_or_queued
                and not families.get("asr_mobile::root", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V5-MOB-1300H-PUSH",
                    "parent_id": "V4-CORPUS-GATED-1500H",
                    "track": "asr_mobile",
                    "preferred_account": "karim",
                    "session_prefix": "shobdo-v5-mob-1300h",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
                    "hf_subdir": "",
                    "local_dir": "results/v3/v5-mob-1300h-push",
                    "script": "scripts/v3/train_asr_v3.py",
                    "tiers": "H100,A100,G4,L4,T4-HM,T4",
                    "max_hours": 4.0,
                    "model_size_mb": 465.0,
                    "mutation": "wave5_mobile_25k_1300h",
                    "hypothesis": "Scale Whisper-small 244M Full FT to 25k steps on 1,300h+ 11-source clean Bangla corpus with beam=4",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                        "--base-model", "openai/whisper-small",
                        "--full-finetune",
                        "--max-steps", "25000",
                        "--max-minutes", "210",
                        "--eval-every", "400",
                        "--lr", "1.0e-5",
                        "--model-dropout", "0.08",
                        "--speed-perturb-prob", "0.25",
                        "--pack-audio-prob", "0.30",
                        "--ema-decay", "0.999",
                        "--chunk-eval-sec", "29.0",
                        "--specaug-prob", "0.55",
                        "--label-smoothing", "0.03",
                        "--eval-beams", "4",
                        "--noise-prob", "0.22",
                        "--skip-initial-eval",
                        "--source-weights", w5_clean_sw,
                        *w4_corpus_args,
                    ],
                })
            if (
                "V5-QWEN3-17B-1300H-R64" not in done_or_queued
                and not families.get("asr_qwen3::challengers/qwen3_17b_r64_1300h", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V5-QWEN3-17B-1300H-R64",
                    "parent_id": "V4-CORPUS-GATED-1500H",
                    "track": "asr_qwen3",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v5-qwen17b-r64",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-qwen",
                    "hf_subdir": "challengers/qwen3_17b_r64_1300h",
                    "local_dir": "results/v3/v5-qwen3-17b-1300h-r64",
                    "script": "scripts/v3/train_qwen3_asr_v3.py",
                    "tiers": "H100,A100,G4,L4,T4-HM,T4",
                    "max_hours": 4.0,
                    "model_size_mb": 3400.0,
                    "mutation": "wave5_qwen3_17b_r64_1300h",
                    "hypothesis": "Train Qwen3-ASR-1.7B LoRA r=64 on 1,300h+ 11-source clean Bangla corpus for 12k steps",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr-qwen",
                        "--hf-subdir", "challengers/qwen3_17b_r64_1300h",
                        "--base-model", "Qwen/Qwen3-ASR-1.7B",
                        "--lora-r", "64",
                        "--max-steps", "12000",
                        "--max-minutes", "210",
                        "--eval-every", "300",
                        "--lr", "3.0e-5",
                        "--ema-decay", "0.999",
                        "--noise-prob", "0.22",
                        "--speed-perturb-prob", "0.20",
                        "--source-weights", w5_clean_sw,
                        *w4_corpus_args,
                    ],
                })
            if (
                str((nodes.get("V4-ASR-MED-FULL-01") or {}).get("status") or "") in ("KEEP", "DISCARD")
                and "V5-MED-FULL-1300H-CONT" not in done_or_queued
                and not families.get("asr_medium::challengers/asr_v7_medium_full", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V5-MED-FULL-1300H-CONT",
                    "parent_id": "V4-ASR-MED-FULL-01",
                    "track": "asr_medium",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v5-med-1300h",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "challengers/asr_v7_medium_full",
                    "local_dir": "results/v3/v5-med-full-1300h-cont",
                    "script": "scripts/v3/train_asr_v3.py",
                    "tiers": "H100,A100,G4,L4,T4-HM,T4",
                    "max_hours": 4.0,
                    "model_size_mb": 1530.0,
                    "mutation": "wave5_medium_full_20k_1300h",
                    "hypothesis": "Continue Whisper-medium Full FT to 20k steps on 1,300h+ 11-source clean Bangla corpus with beam=4",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr",
                        "--hf-subdir", "challengers/asr_v7_medium_full",
                        "--base-model", "openai/whisper-medium",
                        "--full-finetune",
                        "--max-steps", "20000",
                        "--max-minutes", "210",
                        "--eval-every", "400",
                        "--lr", "1.5e-5",
                        "--model-dropout", "0.10",
                        "--speed-perturb-prob", "0.25",
                        "--pack-audio-prob", "0.30",
                        "--ema-decay", "0.999",
                        "--chunk-eval-sec", "29.0",
                        "--specaug-prob", "0.50",
                        "--label-smoothing", "0.04",
                        "--eval-beams", "4",
                        "--noise-prob", "0.22",
                        "--skip-initial-eval",
                        "--source-weights", w5_clean_sw,
                        *w4_corpus_args,
                    ],
                })
            if (
                "V5-TURBO-FULL-1300H" not in done_or_queued
                and not families.get("asr_full::challengers/asr_v5_turbo_full", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V5-TURBO-FULL-1300H",
                    "parent_id": "V4-CORPUS-GATED-1500H",
                    "track": "asr_full",
                    "preferred_account": "karim",
                    "session_prefix": "shobdo-v5-turbo-1300h",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "challengers/asr_v5_turbo_full",
                    "local_dir": "results/v3/v5-turbo-full-1300h",
                    "script": "scripts/v3/train_asr_v3.py",
                    "tiers": "H100,A100,G4,L4,T4-HM,T4",
                    "max_hours": 4.0,
                    "model_size_mb": 1550.0,
                    "mutation": "wave5_turbo_full_22k_1300h",
                    "hypothesis": "Push Whisper-large-v3-turbo Full FT to 22k steps on 1,300h+ 11-source clean Bangla corpus",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr",
                        "--hf-subdir", "challengers/asr_v5_turbo_full",
                        "--base-model", "openai/whisper-large-v3-turbo",
                        "--full-finetune",
                        "--max-steps", "22000",
                        "--max-minutes", "210",
                        "--eval-every", "400",
                        "--lr", "1.2e-5",
                        "--model-dropout", "0.08",
                        "--speed-perturb-prob", "0.25",
                        "--pack-audio-prob", "0.30",
                        "--ema-decay", "0.999",
                        "--chunk-eval-sec", "29.0",
                        "--specaug-prob", "0.50",
                        "--label-smoothing", "0.04",
                        "--eval-beams", "4",
                        "--noise-prob", "0.22",
                        "--skip-initial-eval",
                        "--source-weights", w5_clean_sw,
                        *w4_corpus_args,
                    ],
                })
            if (
                "V5-W2VBERT-1300H-KENLM15M" not in done_or_queued
                and not families.get("asr_w2vbert::root", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V5-W2VBERT-1300H-KENLM15M",
                    "parent_id": "V4-CORPUS-GATED-1500H",
                    "track": "asr_w2vbert",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v5-w2v-1300h",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-ctc",
                    "hf_subdir": "",
                    "local_dir": "results/v3/v5-w2vbert-1300h-kenlm15m",
                    "script": "scripts/v3/train_w2vbert_ctc_v3.py",
                    "tiers": "H100,A100,G4,L4,T4-HM,T4",
                    "max_hours": 4.0,
                    "model_size_mb": 2300.0,
                    "mutation": "wave5_w2vbert_16k_1300h_kenlm15m",
                    "hypothesis": "Scale W2V-BERT 2.0 CTC to 16k steps on 1,300h+ clean Bangla corpus with 15M-line KenLM decoding and ONNX export",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr-ctc",
                        "--base-model", "facebook/w2v-bert-2.0",
                        "--kenlm-repo", "muhib-karim/shobdo-v3-rescorer",
                        "--max-steps", "16000",
                        "--max-minutes", "210",
                        "--eval-every", "300",
                        "--lr", "3.5e-5",
                        "--ema-decay", "0.999",
                        "--noise-prob", "0.22",
                        "--speed-perturb-prob", "0.25",
                        "--export-onnx",
                        "--source-weights", w5_clean_sw,
                        *w4_corpus_args,
                    ],
                })
            has_v5_or_v4_mob_keep = (
                str((nodes.get("V4-MOB-SUB10-01") or {}).get("status") or "") == "KEEP"
                or any(
                    k.startswith("V5-") and k != "V5-NBEST-KENLM-ROVER-1300H" and str((v or {}).get("status") or "") == "KEEP"
                    for k, v in nodes.items()
                )
            )
            if (
                kenlm_ready
                and has_v5_or_v4_mob_keep
                and "V5-NBEST-KENLM-ROVER-1300H" not in done_or_queued
                and not families.get("asr_rescore::root", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V5-NBEST-KENLM-ROVER-1300H",
                    "parent_id": "V4-CORPUS-GATED-1500H",
                    "track": "asr_rescore",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v5-rescore",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "",
                    "local_dir": "results/v3/asr_rescore",
                    "script": "scripts/v3/rescore_nbest_v3.py",
                    "tiers": "CPU-HM,CPU",
                    "keep_warm": False,
                    "max_hours": 3.5,
                    "mutation": "cpu_nbest_15m_kenlm_rover_v5",
                    "model_size_mb": 1900.0,
                    "hypothesis": "Re-score Wave-5 1,300h+ N-best beam=5 hypotheses using 15M-line 5-gram KenLM and ROVER fusion",
                    "args": [
                        "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                        "--beam-size", "5",
                    ],
                })

            # 0d. Wave-6 Shobdo Apex Push (2,500h+ corpus, full-FT Turbo/Qwen3-0.6B, 5-family ROVER, real-ASR GER)
            w6_sw = f"{w5_clean_sw},yodas31=0.14,vaani_ext=0.12,indicvoices=0.14"
            if (
                "V6-CORPUS-YODAS-2500H" not in done_or_queued
                and not families.get("asr_corpus::root", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V6-CORPUS-YODAS-2500H",
                    "parent_id": "V4-CORPUS-GATED-1500H",
                    "track": "asr_corpus",
                    "preferred_account": "karim",
                    "session_prefix": "shobdo-v6-corpus-2500h",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
                    "hf_subdir": "",
                    "local_dir": "results/v3/asr_corpus",
                    "script": "scripts/v3/pack_asr_corpus_v3.py",
                    "tiers": "CPU-HM,CPU",
                    "keep_warm": False,
                    "max_hours": 4.0,
                    "mutation": "wave6_corpus_yodas31_vaani_ext_indicvoices",
                    "hypothesis": "Append CC-BY-4.0 YODAS 3.1 Bengali + disjoint Vaani shards + IndicVoices (if unlocked) to surpass 2,500h clean Bangla",
                    "args": [
                        "--target-repo", "muhib-karim/shobdo-v3-asr-corpus",
                        "--append-existing",
                        "--reuse-existing-eval",
                        "--max-subak-shards", "0",
                        "--max-shrutilipi", "0",
                        "--max-cv", "0",
                        "--max-ben10", "0",
                        "--max-telecom", "0",
                        "--max-banglish", "0",
                        "--max-indictts", "0",
                        "--max-yodas31", "150000",
                        "--max-yodas31-shards", "14",
                        "--yodas31-max-minutes", "130",
                        "--max-vaani-ext", "50000",
                        "--vaani-ext-start-shard", "180",
                        "--max-vaani-ext-shards", "240",
                        "--vaani-ext-max-minutes", "65",
                        "--max-indicvoices", "80000",
                    ],
                })
            if (
                "V6-TURBO-FULL-01" not in done_or_queued
                and not families.get("asr_full::challengers/asr_v6_turbo_full", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V6-TURBO-FULL-01",
                    "parent_id": "V4-CORPUS-GATED-1500H",
                    "track": "asr_full",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v6-turbo-full",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "challengers/asr_v6_turbo_full",
                    "local_dir": "results/v3/v6-turbo-full-01",
                    "script": "scripts/v3/train_asr_v3.py",
                    "tiers": "V6E1,V5E1",
                    "max_hours": 4.0,
                    "model_size_mb": 1550.0,
                    "mutation": "wave6_turbo_full_ft_25k_tpu",
                    "hypothesis": "Full-finetune Whisper-large-v3-turbo (809M) on TPU V6E1/V5E1 with Wave-6 clean Bangla corpus and low dropout",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr",
                        "--hf-subdir", "challengers/asr_v6_turbo_full",
                        "--base-model", "openai/whisper-large-v3-turbo",
                        "--full-finetune",
                        "--max-steps", "25000",
                        "--max-minutes", "210",
                        "--eval-every", "400",
                        "--lr", "2.5e-5",
                        "--model-dropout", "0.05",
                        "--speed-perturb-prob", "0.25",
                        "--pack-audio-prob", "0.30",
                        "--ema-decay", "0.999",
                        "--chunk-eval-sec", "29.0",
                        "--specaug-prob", "0.50",
                        "--label-smoothing", "0.03",
                        "--eval-beams", "4",
                        "--noise-prob", "0.22",
                        "--skip-initial-eval",
                        "--source-weights", w6_sw,
                        *w4_corpus_args,
                    ],
                })
            if (
                "V6-QWEN3-06B-FULL-01" not in done_or_queued
                and not families.get("asr_qwen3::challengers/qwen3_06b_full", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V6-QWEN3-06B-FULL-01",
                    "parent_id": "V4-CORPUS-GATED-1500H",
                    "track": "asr_qwen3",
                    "preferred_account": "karim",
                    "session_prefix": "shobdo-v6-qwen06b-full",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-qwen",
                    "hf_subdir": "challengers/qwen3_06b_full",
                    "local_dir": "results/v3/v6-qwen3-06b-full",
                    "script": "scripts/v3/train_qwen3_asr_v3.py",
                    "tiers": "H100,A100,G4,L4",
                    "max_hours": 4.0,
                    "model_size_mb": 1200.0,
                    "mutation": "wave6_qwen3_06b_full_ft_15k",
                    "hypothesis": "Full-finetune Qwen3-ASR-0.6B with 8-bit AdamW and Wave-6 Bangla corpus for fast high-accuracy edge ASR",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr-qwen",
                        "--hf-subdir", "challengers/qwen3_06b_full",
                        "--base-model", "Qwen/Qwen3-ASR-0.6B",
                        "--full-finetune",
                        "--max-steps", "15000",
                        "--max-minutes", "210",
                        "--eval-every", "400",
                        "--lr", "5.0e-5",
                        "--ema-decay", "0.999",
                        "--noise-prob", "0.22",
                        "--speed-perturb-prob", "0.20",
                        "--source-weights", w6_sw,
                        *w4_corpus_args,
                    ],
                })
            if (
                str((nodes.get("V5-ENS-EVAL-04") or {}).get("status") or "") in ("KEEP", "DISCARD", "CRASH")
                and "V6-ENS-SUPER-05" not in done_or_queued
                and not families.get("asr_ensemble::root", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V6-ENS-SUPER-05",
                    "parent_id": "V5-ENS-EVAL-04",
                    "track": "asr_ensemble",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v6-ens-v5",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "",
                    "local_dir": "results/v3/asr_ensemble",
                    "script": "scripts/v3/model_soup_v3.py",
                    "tiers": "H100,A100,G4,L4",
                    "max_hours": 2.2,
                    "model_size_mb": 4200.0,
                    "mutation": "wave6_5family_rover_indic_conformer_ger",
                    "hypothesis": "5-family ROVER super-ensemble adding IndicConformer-600M, Turbo full-FT, Qwen3-0.6B full-FT, L4-safe large-v3, KenLM, and GER",
                    "args": [
                        "--mode", "ensemble-eval",
                        "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                        "--eval-beams", "4",
                        "--ger-repo", "muhib-karim/shobdo-v3-rescorer",
                        "--ger-subdir", "ger_qwen3_06b",
                    ],
                })
            if (
                "V6-GER-HARVEST-REAL-01" not in done_or_queued
                and not families.get("asr_pseudo::root", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V6-GER-HARVEST-REAL-01",
                    "parent_id": "V4-CORPUS-GATED-1500H",
                    "track": "asr_pseudo",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v6-ger-harvest",
                    "hf_repo": "muhib-karim/shobdo-v3-rescorer",
                    "hf_subdir": "",
                    "local_dir": "results/v3/v6_ger_harvest",
                    "script": "scripts/v3/model_soup_v3.py",
                    "tiers": "H100,A100,G4,L4",
                    "max_hours": 3.0,
                    "model_size_mb": 650.0,
                    "mutation": "wave6_ger_harvest_real_asr_errors",
                    "hypothesis": "Harvest up to 25k real Shobdo-Mobile ASR (raw_hyp, gold) pairs from leak-guarded train shards for GER fine-tuning",
                    "args": [
                        "--mode", "harvest-ger",
                        "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                        "--out-repo", "muhib-karim/shobdo-v3-rescorer",
                        "--max-clips", "25000",
                    ],
                })
            if (
                str((nodes.get("V6-GER-HARVEST-REAL-01") or {}).get("status") or "") == "KEEP"
                and "V6-GER-REAL-01" not in done_or_queued
                and str((nodes.get("V6-GER-REAL-01") or {}).get("status") or "") != "CRASH"
                and not families.get("asr_ger::ger_qwen3_06b_real", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V6-GER-REAL-01",
                    "parent_id": "V6-GER-HARVEST-REAL-01",
                    "track": "asr_ger",
                    "preferred_account": "karim",
                    "session_prefix": "shobdo-v6-ger-real",
                    "hf_repo": "muhib-karim/shobdo-v3-rescorer",
                    "hf_subdir": "ger_qwen3_06b_real",
                    "local_dir": "results/v3/v6-ger-real-01",
                    "script": "scripts/v3/train_ger_rescorer_v4.py",
                    "tiers": "H100,A100,G4,L4",
                    "max_hours": 3.8,
                    "model_size_mb": 650.0,
                    "mutation": "wave6_ger_qwen3_06b_real_mistakes",
                    "hypothesis": "Train Qwen3-0.6B GER LoRA on real harvested Shobdo ASR mistakes plus BanglaGEC and corpus transcripts",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-rescorer",
                        "--hf-subdir", "ger_qwen3_06b_real",
                        "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                        "--real-nbest-file", "ger_real_nbest.parquet",
                        "--max-steps", "4000",
                        "--max-minutes", "195",
                        "--eval-every", "500",
                        "--lr", "1.2e-4",
                        "--lora-r", "32",
                        "--max-gec-rows", "80000",
                    ],
                })

            # 0e. Wave-7 "WER-to-Zero" push: continue YODAS3.1/Vaani corpus to ~2,000h+,
            # push mobile/ flagship on the full corpus, and repair the 5-family ROVER ensemble.
            v7_corpus_base_args = [
                "--target-repo", "muhib-karim/shobdo-v3-asr-corpus",
                "--append-existing",
                "--reuse-existing-eval",
                "--max-subak-shards", "0",
                "--max-shrutilipi", "0",
                "--max-cv", "0",
                "--max-ben10", "0",
                "--max-telecom", "0",
                "--max-banglish", "0",
                "--max-indictts", "0",
            ]
            if (
                str((nodes.get("V6-CORPUS-YODAS-2500H") or {}).get("status") or "") == "KEEP"
                and "V7-CORPUS-YODAS-1850H" not in done_or_queued
                and not families.get("asr_corpus::root", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V7-CORPUS-YODAS-1850H",
                    "parent_id": "V6-CORPUS-YODAS-2500H",
                    "track": "asr_corpus",
                    "preferred_account": "karim",
                    "session_prefix": "shobdo-v7-corpus-1850h",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
                    "hf_subdir": "",
                    "local_dir": "results/v3/asr_corpus",
                    "script": "scripts/v3/pack_asr_corpus_v3.py",
                    "tiers": "CPU-HM,CPU",
                    "keep_warm": False,
                    "max_hours": 6.0,
                    "mutation": "wave7_corpus_yodas31_part1_vaani_ext_rem",
                    "hypothesis": "Continue YODAS 3.1 bn shards 8-19 and remaining Vaani-ext shards 420-753 to push the clean-room Bangla corpus past 1,700h",
                    "args": [
                        *v7_corpus_base_args,
                        "--max-yodas31", "400000",
                        "--max-yodas31-shards", "12",
                        "--yodas31-start-shard", "8",
                        "--yodas31-max-minutes", "200",
                        "--max-vaani-ext", "100000",
                        "--vaani-ext-start-shard", "420",
                        "--max-vaani-ext-shards", "334",
                        "--vaani-ext-max-minutes", "75",
                    ],
                })
            if (
                str((nodes.get("V7-CORPUS-YODAS-1850H") or {}).get("status") or "") == "KEEP"
                and "V7-CORPUS-YODAS-2200H" not in done_or_queued
                and not families.get("asr_corpus::root", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V7-CORPUS-YODAS-2200H",
                    "parent_id": "V7-CORPUS-YODAS-1850H",
                    "track": "asr_corpus",
                    "preferred_account": "karim",
                    "session_prefix": "shobdo-v7-corpus-2200h",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
                    "hf_subdir": "",
                    "local_dir": "results/v3/asr_corpus",
                    "script": "scripts/v3/pack_asr_corpus_v3.py",
                    "tiers": "CPU-HM,CPU",
                    "keep_warm": False,
                    "max_hours": 5.0,
                    "mutation": "wave7_corpus_yodas31_part2",
                    "hypothesis": "Continue YODAS 3.1 bn shards 20-31 for an additional ~300 clean-room Bangla hours",
                    "args": [
                        *v7_corpus_base_args,
                        "--max-yodas31", "600000",
                        "--max-yodas31-shards", "12",
                        "--yodas31-start-shard", "20",
                        "--yodas31-max-minutes", "210",
                    ],
                })
            if (
                str((nodes.get("V7-CORPUS-YODAS-2200H") or {}).get("status") or "") == "KEEP"
                and "V7-CORPUS-YODAS-2500H" not in done_or_queued
                and not families.get("asr_corpus::root", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V7-CORPUS-YODAS-2500H",
                    "parent_id": "V7-CORPUS-YODAS-2200H",
                    "track": "asr_corpus",
                    "preferred_account": "karim",
                    "session_prefix": "shobdo-v7-corpus-2500h",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
                    "hf_subdir": "",
                    "local_dir": "results/v3/asr_corpus",
                    "script": "scripts/v3/pack_asr_corpus_v3.py",
                    "tiers": "CPU-HM,CPU",
                    "keep_warm": False,
                    "max_hours": 5.0,
                    "mutation": "wave7_corpus_yodas31_part3",
                    "hypothesis": "Finish remaining YODAS 3.1 bn shards 32-40 and take the clean-room Bangla corpus to ~2,500h",
                    "args": [
                        *v7_corpus_base_args,
                        "--max-yodas31", "800000",
                        "--max-yodas31-shards", "9",
                        "--yodas31-start-shard", "32",
                        "--yodas31-max-minutes", "200",
                    ],
                })

            w7_mob_sw = (
                "subakko=0.20,kathbath=0.13,indicvoices_r=0.12,vaani=0.12,shrutilipi=0.14,"
                "ben10=0.16,rasa=0.05,common_voice=0.04,telecom=0.03,fleurs_train=0.02,"
                "fleurs_r=0.01,yodas31=0.15,vaani_ext=0.10,indicvoices=0.12"
            )
            if (
                str((nodes.get("V5-MOB-1300H-PUSH-M7") or {}).get("status") or "") == "KEEP"
                and "V7-MOB-1426H-APEX-01" not in done_or_queued
                and not families.get("asr_mobile::root", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V7-MOB-1426H-APEX-01",
                    "parent_id": "V5-MOB-1300H-PUSH-M7",
                    "track": "asr_mobile",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v7-mob-apex",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
                    "hf_subdir": "",
                    "local_dir": "results/v3/v7-mob-1426h-apex-01",
                    "script": "scripts/v3/train_asr_v3.py",
                    "tiers": "T4-HM,T4,L4",
                    "max_hours": 4.0,
                    "model_size_mb": 185.0,
                    "mutation": "wave7_mobile_1426h_apex",
                    "hypothesis": "Continue Whisper-small full FT from 16.98% incumbent on the 1,426h YODAS/Vaani corpus with dialect/heavy-augmentation sampling",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                        "--base-model", "openai/whisper-small",
                        "--full-finetune",
                        "--max-steps", "36000",
                        "--max-minutes", "200",
                        "--eval-every", "400",
                        "--lr", "7.50e-06",
                        "--model-dropout", "0.08",
                        "--speed-perturb-prob", "0.25",
                        "--pack-audio-prob", "0.30",
                        "--ema-decay", "0.999",
                        "--chunk-eval-sec", "29.0",
                        "--specaug-prob", "0.55",
                        "--label-smoothing", "0.03",
                        "--eval-beams", "4",
                        "--noise-prob", "0.22",
                        "--skip-initial-eval",
                        "--source-weights", w7_mob_sw,
                        *w4_corpus_args,
                    ],
                })

            w7_ben10_sw = (
                "ben10=0.28,subakko=0.18,kathbath=0.14,indicvoices_r=0.10,vaani=0.12,"
                "shrutilipi=0.12,rasa=0.08,common_voice=0.07,telecom=0.05,banglish=0.06,"
                "fleurs_train=0.03,fleurs_r=0.02,yodas31=0.12,vaani_ext=0.10,indicvoices=0.10"
            )
            if (
                str((nodes.get("V5-MOB-1300H-PUSH-M7") or {}).get("status") or "") == "KEEP"
                and "V7-MOB-BEN10-01" not in done_or_queued
                and not families.get("asr_mobile::challengers/v7_mobile_ben10", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V7-MOB-BEN10-01",
                    "parent_id": "V5-MOB-1300H-PUSH-M7",
                    "track": "asr_mobile",
                    "preferred_account": "karim",
                    "session_prefix": "shobdo-v7-mob-ben10",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
                    "hf_subdir": "challengers/v7_mobile_ben10",
                    "local_dir": "results/v3/v7-mob-ben10-01",
                    "script": "scripts/v3/train_asr_v3.py",
                    "tiers": "T4-HM,T4,L4",
                    "max_hours": 4.0,
                    "model_size_mb": 185.0,
                    "mutation": "wave7_mobile_ben10_specialist",
                    "hypothesis": "Dialect/heavy-noise Whisper-small specialist warm-started from the 16.98% mobile incumbent for ROVER diversity and ben10 gains",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                        "--hf-subdir", "challengers/v7_mobile_ben10",
                        "--warm-start-root",
                        "--base-model", "openai/whisper-small",
                        "--full-finetune",
                        "--max-steps", "24000",
                        "--max-minutes", "200",
                        "--eval-every", "400",
                        "--lr", "9.00e-06",
                        "--model-dropout", "0.10",
                        "--speed-perturb-prob", "0.28",
                        "--pack-audio-prob", "0.30",
                        "--ema-decay", "0.999",
                        "--chunk-eval-sec", "29.0",
                        "--specaug-prob", "0.55",
                        "--label-smoothing", "0.03",
                        "--eval-beams", "4",
                        "--noise-prob", "0.25",
                        "--skip-initial-eval",
                        "--source-weights", w7_ben10_sw,
                        *w4_corpus_args,
                    ],
                })

            w7_mob_noise_sw = (
                "subakko=0.22,ben10=0.14,shrutilipi=0.12,telecom=0.09,banglish=0.09,"
                "common_voice=0.05,kathbath=0.10,rasa=0.05,indicvoices_r=0.10,vaani=0.10,"
                "fleurs_train=0.03,fleurs_r=0.02,yodas31=0.15,vaani_ext=0.10,indicvoices=0.08"
            )
            if (
                str((nodes.get("V5-MOB-1300H-PUSH-M7") or {}).get("status") or "") == "KEEP"
                and "V7-MOB-NOISE-02" not in done_or_queued
                and not families.get("asr_mobile::challengers/v7_mobile_noise", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V7-MOB-NOISE-02",
                    "parent_id": "V5-MOB-1300H-PUSH-M7",
                    "track": "asr_mobile",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v7-mob-noise",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
                    "hf_subdir": "challengers/v7_mobile_noise",
                    "local_dir": "results/v3/v7-mob-noise-02",
                    "script": "scripts/v3/train_asr_v3.py",
                    "tiers": "T4-HM,T4,L4",
                    "max_hours": 4.0,
                    "model_size_mb": 185.0,
                    "mutation": "wave7_mobile_heavy_noise_specialist",
                    "hypothesis": "Heavy-noise/telephony Whisper-small specialist warm-started from the 16.98% mobile incumbent for noisy-split gains and ROVER diversity",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                        "--hf-subdir", "challengers/v7_mobile_noise",
                        "--warm-start-root",
                        "--base-model", "openai/whisper-small",
                        "--full-finetune",
                        "--max-steps", "26000",
                        "--max-minutes", "200",
                        "--eval-every", "400",
                        "--lr", "8.00e-06",
                        "--model-dropout", "0.10",
                        "--speed-perturb-prob", "0.30",
                        "--pack-audio-prob", "0.30",
                        "--ema-decay", "0.999",
                        "--chunk-eval-sec", "29.0",
                        "--specaug-prob", "0.60",
                        "--label-smoothing", "0.03",
                        "--eval-beams", "4",
                        "--noise-prob", "0.32",
                        "--skip-initial-eval",
                        "--source-weights", w7_mob_noise_sw,
                        *w4_corpus_args,
                    ],
                })

            w7_mob_yodas_sw = (
                "yodas31=0.26,vaani_ext=0.18,subakko=0.16,shrutilipi=0.12,ben10=0.10,"
                "kathbath=0.10,indicvoices_r=0.08,common_voice=0.05,rasa=0.05,telecom=0.04,"
                "fleurs_train=0.03,fleurs_r=0.02,vaani=0.08,banglish=0.03,indicvoices=0.08"
            )
            if (
                str((nodes.get("V5-MOB-1300H-PUSH-M7") or {}).get("status") or "") == "KEEP"
                and "V7-MOB-YODAS-03" not in done_or_queued
                and not families.get("asr_mobile::challengers/v7_mobile_yodas", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V7-MOB-YODAS-03",
                    "parent_id": "V5-MOB-1300H-PUSH-M7",
                    "track": "asr_mobile",
                    "preferred_account": "karim",
                    "session_prefix": "shobdo-v7-mob-yodas",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
                    "hf_subdir": "challengers/v7_mobile_yodas",
                    "local_dir": "results/v3/v7-mob-yodas-03",
                    "script": "scripts/v3/train_asr_v3.py",
                    "tiers": "T4-HM,T4,L4",
                    "max_hours": 4.0,
                    "model_size_mb": 185.0,
                    "mutation": "wave7_mobile_yodas31_heavy_specialist",
                    "hypothesis": "YODAS 3.1 + Vaani-ext dominant Whisper-small specialist warm-started from the 16.98% mobile incumbent",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                        "--hf-subdir", "challengers/v7_mobile_yodas",
                        "--warm-start-root",
                        "--base-model", "openai/whisper-small",
                        "--full-finetune",
                        "--max-steps", "30000",
                        "--max-minutes", "200",
                        "--eval-every", "400",
                        "--lr", "7.00e-06",
                        "--model-dropout", "0.09",
                        "--speed-perturb-prob", "0.25",
                        "--pack-audio-prob", "0.30",
                        "--ema-decay", "0.999",
                        "--chunk-eval-sec", "29.0",
                        "--specaug-prob", "0.55",
                        "--label-smoothing", "0.03",
                        "--eval-beams", "4",
                        "--noise-prob", "0.22",
                        "--skip-initial-eval",
                        "--source-weights", w7_mob_yodas_sw,
                        *w4_corpus_args,
                    ],
                })

            w7_sw = (
                "subakko=0.20,kathbath=0.13,indicvoices_r=0.12,vaani=0.12,shrutilipi=0.14,"
                "ben10=0.14,rasa=0.05,common_voice=0.04,telecom=0.03,fleurs_train=0.02,"
                "fleurs_r=0.01,yodas31=0.15,vaani_ext=0.10,indicvoices=0.12"
            )
            if (
                str((nodes.get("V6-CORPUS-YODAS-2500H") or {}).get("status") or "") == "KEEP"
                and "V7-FLAG-CUDA-FULL-01" not in done_or_queued
                and not families.get("asr_flagship::challengers/asr_v7_turbo_full_cuda", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V7-FLAG-CUDA-FULL-01",
                    "parent_id": "V3-ASR-ROOT-V6-M1-M2-M1",
                    "track": "asr_flagship",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v7-flag-cuda",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "challengers/asr_v7_turbo_full_cuda",
                    "local_dir": "results/v3/v7-flagship-cuda-full",
                    "script": "scripts/v3/train_asr_v3.py",
                    "tiers": "A100,G4,L4",
                    "max_hours": 4.0,
                    "model_size_mb": 1550.0,
                    "mutation": "wave7_flagship_full_ft_cuda",
                    "hypothesis": "Whisper-large-v3-turbo full fine-tune on CUDA (bf16, 8-bit AdamW, grad-ckpt, lr 1e-5) after TPU full-FT collapses",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr",
                        "--hf-subdir", "challengers/asr_v7_turbo_full_cuda",
                        "--base-model", "openai/whisper-large-v3-turbo",
                        "--full-finetune",
                        "--max-steps", "16000",
                        "--max-minutes", "200",
                        "--eval-every", "500",
                        "--lr", "1.00e-05",
                        "--model-dropout", "0.06",
                        "--speed-perturb-prob", "0.25",
                        "--pack-audio-prob", "0.30",
                        "--ema-decay", "0.999",
                        "--chunk-eval-sec", "29.0",
                        "--specaug-prob", "0.50",
                        "--label-smoothing", "0.03",
                        "--eval-beams", "4",
                        "--noise-prob", "0.22",
                        "--skip-initial-eval",
                        "--source-weights", w7_sw,
                        *w4_corpus_args,
                    ],
                })

            if (
                str((nodes.get("V6-CORPUS-YODAS-2500H") or {}).get("status") or "") == "KEEP"
                and "V7-FLAG-BEN10-LORA-01" not in done_or_queued
                and not families.get("asr_flagship::challengers/asr_v7_ben10_lora", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V7-FLAG-BEN10-LORA-01",
                    "parent_id": "V3-ASR-ROOT-V6-M1-M2-M1",
                    "track": "asr_flagship",
                    "preferred_account": "karim",
                    "session_prefix": "shobdo-v7-flag-ben10",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "challengers/asr_v7_ben10_lora",
                    "local_dir": "results/v3/v7-flagship-ben10-lora",
                    "script": "scripts/v3/train_asr_v3.py",
                    "tiers": "T4-HM,T4,L4,G4,A100",
                    "max_hours": 4.0,
                    "model_size_mb": 1550.0,
                    "mutation": "wave7_flagship_lora_ben10_push",
                    "hypothesis": "Warm-start flagship LoRA r=64 + embeddings on dialect-heavy weights from the 32.79% incumbent",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr",
                        "--hf-subdir", "challengers/asr_v7_ben10_lora",
                        "--base-model", "openai/whisper-large-v3-turbo",
                        "--lora-r", "64",
                        "--lora-train-embeddings",
                        "--warm-start-root",
                        "--max-steps", "10000",
                        "--max-minutes", "200",
                        "--eval-every", "400",
                        "--lr", "1.80e-05",
                        "--speed-perturb-prob", "0.25",
                        "--pack-audio-prob", "0.30",
                        "--ema-decay", "0.999",
                        "--chunk-eval-sec", "29.0",
                        "--specaug-prob", "0.50",
                        "--label-smoothing", "0.03",
                        "--eval-beams", "4",
                        "--noise-prob", "0.24",
                        "--skip-initial-eval",
                        "--source-weights", w7_ben10_sw,
                        *w4_corpus_args,
                    ],
                })

            if (
                str((nodes.get("V6-CORPUS-YODAS-2500H") or {}).get("status") or "") == "KEEP"
                and "V7-FLAG-YODAS-LORA-02" not in done_or_queued
                and not families.get("asr_flagship::challengers/asr_v7_yodas_lora", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V7-FLAG-YODAS-LORA-02",
                    "parent_id": "V3-ASR-ROOT-V6-M1-M2-M1",
                    "track": "asr_flagship",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v7-flag-yodas",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "challengers/asr_v7_yodas_lora",
                    "local_dir": "results/v3/v7-flagship-yodas-lora",
                    "script": "scripts/v3/train_asr_v3.py",
                    "tiers": "T4-HM,T4,L4,G4,A100",
                    "max_hours": 4.0,
                    "model_size_mb": 1550.0,
                    "mutation": "wave7_flagship_lora_yodas31_push",
                    "hypothesis": "Warm-start flagship LoRA r=64 + embeddings on YODAS 3.1 / Vaani-ext heavy weights",
                    "args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr",
                        "--hf-subdir", "challengers/asr_v7_yodas_lora",
                        "--base-model", "openai/whisper-large-v3-turbo",
                        "--lora-r", "64",
                        "--lora-train-embeddings",
                        "--warm-start-root",
                        "--max-steps", "12000",
                        "--max-minutes", "200",
                        "--eval-every", "400",
                        "--lr", "2.00e-05",
                        "--speed-perturb-prob", "0.25",
                        "--pack-audio-prob", "0.30",
                        "--ema-decay", "0.999",
                        "--chunk-eval-sec", "29.0",
                        "--specaug-prob", "0.50",
                        "--label-smoothing", "0.03",
                        "--eval-beams", "4",
                        "--noise-prob", "0.22",
                        "--skip-initial-eval",
                        "--source-weights", w7_mob_yodas_sw,
                        *w4_corpus_args,
                    ],
                })

            if (
                str((nodes.get("V6-ENS-SUPER-05") or {}).get("status") or "") == "CRASH"
                and "V7-ENS-SUPER-06" not in done_or_queued
                and not families.get("asr_ensemble::root", {}).get("pruned")
            ):
                proposals.append({
                    "exp_id": "V7-ENS-SUPER-06",
                    "parent_id": "V6-ENS-SUPER-05",
                    "track": "asr_ensemble",
                    "preferred_account": "muhib",
                    "session_prefix": "shobdo-v7-ens-super",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "",
                    "local_dir": "results/v3/asr_ensemble",
                    "script": "scripts/v3/model_soup_v3.py",
                    "tiers": "L4,G4,A100,T4-HM,T4",
                    "max_hours": 3.6,
                    "model_size_mb": 4200.0,
                    "mutation": "wave7_rover_ensemble_stall_fix",
                    "hypothesis": "Repair the 5-family ROVER+KenLM+GER ensemble after the L4 stall (trim dead candidates, add progress heartbeats) and re-measure against 26.92%",
                    "args": [
                        "--mode", "ensemble-eval",
                        "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                        "--eval-beams", "4",
                        "--ger-repo", "muhib-karim/shobdo-v3-rescorer",
                        "--ger-subdir", "ger_qwen3_06b",
                    ],
                })

    # 1. Core multi-architecture WER-to-zero tournament
    for spec in catalog:
        eid = spec["exp_id"]
        if eid in ("V3-CORPUS-PACK", "V3-KENLM-5G", "V3-NBEST-KENLM-ROVER-01"):
            continue
        if eid == "V3-QWEN3-ASR-06B-01" and str((nodes.get(eid) or {}).get("status") or "") == "CRASH":
            continue
        bkey = _branch_key(spec)
        if families.get(bkey, {}).get("pruned"):
            continue
        if eid not in done_or_queued:
            proposals.append(dict(spec))

    if (
        nodes.get("V3-MOB-V6-01", {}).get("status") == "DISCARD"
        and "V3-MOB-V6-02" not in done_or_queued
        and not families.get("asr_mobile::root", {}).get("pruned")
    ):
        mob2 = dict(by_id["V3-MOB-V6-01"])
        mob2["exp_id"] = "V3-MOB-V6-02"
        mob2["parent_id"] = "V3-MOB-V6-01"
        mob2["mutation"] = "mobile_29s_eval_clean"
        mob2["hypothesis"] = "Whisper-small (244M) full FT clean 29s-window eval push to 9000 steps post-831d159 fix"
        mob2["args"] = list(by_id["V3-MOB-V6-01"]["args"])
        proposals.append(mob2)

    if (
        nodes.get("V3-QWEN3-ASR-06B-01", {}).get("status") == "CRASH"
        and "V3-QWEN3-ASR-06B-02" not in done_or_queued
        and not families.get("asr_qwen3::challengers/qwen3_06b", {}).get("pruned")
    ):
        qw2 = dict(by_id["V3-QWEN3-ASR-06B-01"])
        qw2["exp_id"] = "V3-QWEN3-ASR-06B-02"
        qw2["parent_id"] = "V3-QWEN3-ASR-06B-01"
        qw2["mutation"] = "qwen3_06b_thinker_grad_fix"
        qw2["args"] = list(by_id["V3-QWEN3-ASR-06B-01"]["args"])
        proposals.append(qw2)

    if (
        nodes.get("V3-ASR-FULL-02", {}).get("status") == "DISCARD"
        and "V3-ASR-FULL-03" not in done_or_queued
        and not families.get("asr_full::challengers/asr_v5_turbo_full", {}).get("pruned")
    ):
        full3 = dict(by_id["V3-ASR-FULL-02"])
        full3["exp_id"] = "V3-ASR-FULL-03"
        full3["parent_id"] = "V3-ASR-FULL-02"
        full3["mutation"] = "full_ft_clean_push"
        full3["hypothesis"] = "Whisper-large-v3-turbo full FT clean push to 8000 steps with dialect-balanced weights and 29s eval"
        f3_args = list(by_id["V3-ASR-FULL-02"]["args"])
        f3_args = _set_flag(f3_args, "--max-steps", "8000")
        f3_args = _set_flag(f3_args, "--lr", "1.5e-5")
        f3_args = _set_flag(f3_args, "--chunk-eval-sec", "29.0")
        f3_args = _set_flag(f3_args, "--eval-every", "250")
        f3_args = _set_flag(
            f3_args,
            "--source-weights",
            "ben10=0.30,subakko=0.22,shrutilipi=0.18,common_voice=0.12,telecom=0.10,banglish=0.05,fleurs_train=0.03",
        )
        full3["args"] = f3_args
        proposals.append(full3)

    # 0f. Wave-8 "Project 1000x" autonomous frontier:
    # self-training at 100k scale, corpus-long continuations, clean dictation
    # specialist, Qwen3 1.7B continuation, and a second-generation ROVER pool.
    # Re-declare the wave-7 training presets here so this block is independent
    # of the corpus_ready gate that scopes the Wave-7 proposals above.
    w4_corpus_args = [
        "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
        "--max-subak-shards", "47",
        "--max-indictts", "15000",
        "--max-ben10", "15000",
        "--max-cv", "80000",
        "--cv-repo", "fsicoli/common_voice_22_0",
        "--max-telecom", "25000",
        "--max-banglish", "10000",
        "--max-shrutilipi", "300000",
        "--eval-n", "100",
        "--include-fleurs-train",
        "--source-balanced",
    ]
    w7_mob_sw = (
        "subakko=0.20,kathbath=0.13,indicvoices_r=0.12,vaani=0.12,shrutilipi=0.14,"
        "ben10=0.16,rasa=0.05,common_voice=0.04,telecom=0.03,fleurs_train=0.02,"
        "fleurs_r=0.01,yodas31=0.15,vaani_ext=0.10,indicvoices=0.12"
    )
    w7_sw = (
        "subakko=0.20,kathbath=0.13,indicvoices_r=0.12,vaani=0.12,shrutilipi=0.14,"
        "ben10=0.14,rasa=0.05,common_voice=0.04,telecom=0.03,fleurs_train=0.02,"
        "fleurs_r=0.01,yodas31=0.15,vaani_ext=0.10,indicvoices=0.12"
    )
    if (
        "V8-PSEUDO-100K-01" not in done_or_queued
        and not families.get("asr_pseudo::root", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V8-PSEUDO-100K-01",
            "parent_id": "V5-ENS-EVAL-04",
            "track": "asr_pseudo",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v8-pseudo-100k",
            "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_pseudo_100k",
            "script": "scripts/v3/model_soup_v3.py",
            "tiers": "L4,G4,A100,T4-HM,T4",
            "max_hours": 5.0,
            "model_size_mb": 1550.0,
            "mutation": "wave8_pseudo_consensus_100k",
            "hypothesis": "Generate up to 100k high-agreement consensus pseudo-labels from unlabeled CommonVoice 22 other split using flagship and W2V-BERT CTC teachers",
            "args": [
                "--mode", "pseudo",
                "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                "--max-clips", "100000",
                "--out-rel", "pseudo/consensus_100k_v1.parquet",
            ],
        })

    # External Rambler baseline: evaluate the exact model shipping in Rambler
    # Offline Voice (SayedShaun/bangla-zipformer-onnx) on Shobdo's locked five
    # splits so the team has a directly comparable WER target.
    for v8_ext_id, v8_ext_prec, v8_ext_acct, v8_ext_mb in (
        ("V8-RAMBLER-ZIPFORMER-01", "int8", "muhib", 71.0),
        ("V8-RAMBLER-ZIPFORMER-02", "fp32", "karim", 254.0),
    ):
        if (
            v8_ext_id not in done_or_queued
            and not families.get("asr_sota_bench::root", {}).get("pruned")
        ):
            proposals.append({
                "exp_id": v8_ext_id,
                "parent_id": "V5-ENS-EVAL-04",
                "track": "asr_sota_bench",
                "preferred_account": v8_ext_acct,
                "session_prefix": f"shobdo-v8-rambler-zipformer-{v8_ext_prec}",
                "hf_repo": "muhib-karim/shobdo-v3-asr",
                "hf_subdir": "",
                "local_dir": f"results/v3/rambler_zipformer_{v8_ext_prec}",
                "script": "scripts/v3/eval_external_baseline_v3.py",
                "tiers": "CPU-HM,CPU",
                "keep_warm": False,
                "max_hours": 1.5,
                "model_size_mb": v8_ext_mb,
                "mutation": "wave8_rambler_zipformer_external_eval",
                "hypothesis": f"Evaluate Rambler's shipped zipformer-bn ONNX ({v8_ext_prec}, beam) on Shobdo's locked five splits for an apples-to-apples WER target",
                "args": [
                    "--model-repo", "SayedShaun/bangla-zipformer-onnx",
                    "--precision", v8_ext_prec,
                    "--decoding", "beam",
                    "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                    "--eval-n", "100",
                    "--out-dir", "/content/v3_out",
                ],
            })

    if (
        str((nodes.get("V8-PSEUDO-100K-01") or {}).get("status") or "") == "KEEP"
        and "V8-MOB-PSEUDO-04" not in done_or_queued
        and not families.get("asr_mobile::challengers/v8_mobile_pseudo100k", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V8-MOB-PSEUDO-04",
            "parent_id": "V8-PSEUDO-100K-01",
            "track": "asr_mobile",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v8-mob-pseudo",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "challengers/v8_mobile_pseudo100k",
            "local_dir": "results/v3/v8-mob-pseudo-04",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "T4-HM,T4,L4",
            "max_hours": 4.0,
            "model_size_mb": 185.0,
            "mutation": "wave8_mobile_pseudo100k_distill",
            "hypothesis": "Noisy-student fine-tune Whisper-small from the mobile incumbent with up to 100k consensus pseudo-labels from unlabeled audio",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                "--hf-subdir", "challengers/v8_mobile_pseudo100k",
                "--warm-start-root",
                "--base-model", "openai/whisper-small",
                "--full-finetune",
                "--pseudo-manifest", "muhib-karim/shobdo-v3-asr-corpus::pseudo/consensus_100k_v1.parquet",
                "--max-steps", "32000",
                "--max-minutes", "200",
                "--eval-every", "400",
                "--lr", "7.50e-06",
                "--model-dropout", "0.09",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.30",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--specaug-prob", "0.55",
                "--label-smoothing", "0.03",
                "--eval-beams", "4",
                "--noise-prob", "0.22",
                "--skip-initial-eval",
                "--source-weights", w7_mob_sw,
                *w4_corpus_args,
            ],
        })

    if (
        str((nodes.get("V8-PSEUDO-100K-01") or {}).get("status") or "") == "KEEP"
        and "V8-FLAG-PSEUDO-05" not in done_or_queued
        and not families.get("asr_flagship::challengers/asr_v8_pseudo100k_lora", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V8-FLAG-PSEUDO-05",
            "parent_id": "V8-PSEUDO-100K-01",
            "track": "asr_flagship",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v8-flag-pseudo",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v8_pseudo100k_lora",
            "local_dir": "results/v3/v8-flagship-pseudo-lora",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "T4-HM,T4,L4,G4,A100",
            "max_hours": 4.0,
            "model_size_mb": 1550.0,
            "mutation": "wave8_flagship_pseudo100k_lora",
            "hypothesis": "Warm-start flagship LoRA r=64 with 100k consensus pseudo-labels for self-training gains on the 1500h+ corpus",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v8_pseudo100k_lora",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--lora-r", "64",
                "--lora-train-embeddings",
                "--warm-start-root",
                "--pseudo-manifest", "muhib-karim/shobdo-v3-asr-corpus::pseudo/consensus_100k_v1.parquet",
                "--max-steps", "11000",
                "--max-minutes", "200",
                "--eval-every", "400",
                "--lr", "1.70e-05",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.30",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--specaug-prob", "0.50",
                "--label-smoothing", "0.03",
                "--eval-beams", "4",
                "--noise-prob", "0.22",
                "--skip-initial-eval",
                "--source-weights", w7_sw,
                *w4_corpus_args,
            ],
        })

    if (
        str((nodes.get("V7-CORPUS-YODAS-2500H") or {}).get("status") or "") == "KEEP"
        and str((nodes.get("V7-MOB-1426H-APEX-01") or {}).get("status") or "") in ("KEEP", "DISCARD")
        and "V8-MOB-APEX-02" not in done_or_queued
        and not families.get("asr_mobile::root", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V8-MOB-APEX-02",
            "parent_id": "V7-MOB-1426H-APEX-01",
            "track": "asr_mobile",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v8-mob-apex",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "local_dir": "results/v3/v8-mob-apex-02",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "T4-HM,T4,L4",
            "max_hours": 4.0,
            "model_size_mb": 185.0,
            "mutation": "wave8_mobile_2500h_apex_continue",
            "hypothesis": "Continue Whisper-small full FT from the mobile incumbent on the ~2,500h corpus for 42k steps at a cooled learning rate",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                "--base-model", "openai/whisper-small",
                "--full-finetune",
                "--max-steps", "42000",
                "--max-minutes", "200",
                "--eval-every", "400",
                "--lr", "6.50e-06",
                "--model-dropout", "0.08",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.30",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--specaug-prob", "0.55",
                "--label-smoothing", "0.03",
                "--eval-beams", "4",
                "--noise-prob", "0.22",
                "--skip-initial-eval",
                "--source-weights", w7_mob_sw,
                *w4_corpus_args,
            ],
        })

    w8_mob_clean_sw = (
        "subakko=0.24,kathbath=0.18,shrutilipi=0.16,indicvoices_r=0.12,vaani=0.10,"
        "vaani_ext=0.10,yodas31=0.12,common_voice=0.08,fleurs_train=0.04,fleurs_r=0.03,"
        "ben10=0.08,rasa=0.05,indicvoices=0.10,telecom=0.03,banglish=0.03"
    )
    if (
        str((nodes.get("V6-CORPUS-YODAS-2500H") or {}).get("status") or "") == "KEEP"
        and "V8-MOB-CLEAN-DICTATION-06" not in done_or_queued
        and not families.get("asr_mobile::challengers/v8_mobile_clean_dictation", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V8-MOB-CLEAN-DICTATION-06",
            "parent_id": "V5-MOB-1300H-PUSH-M7",
            "track": "asr_mobile",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v8-mob-clean",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "challengers/v8_mobile_clean_dictation",
            "local_dir": "results/v3/v8-mob-clean-dictation-06",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "T4-HM,T4,L4",
            "max_hours": 4.0,
            "model_size_mb": 185.0,
            "mutation": "wave8_mobile_clean_dictation_specialist",
            "hypothesis": "Clean-dictation Whisper-small specialist with low noise augmentation and clean-source skew, warm-started from the 16.98% mobile incumbent",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                "--hf-subdir", "challengers/v8_mobile_clean_dictation",
                "--warm-start-root",
                "--base-model", "openai/whisper-small",
                "--full-finetune",
                "--max-steps", "34000",
                "--max-minutes", "200",
                "--eval-every", "400",
                "--lr", "7.00e-06",
                "--model-dropout", "0.08",
                "--speed-perturb-prob", "0.18",
                "--pack-audio-prob", "0.35",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--specaug-prob", "0.45",
                "--label-smoothing", "0.03",
                "--eval-beams", "4",
                "--noise-prob", "0.12",
                "--skip-initial-eval",
                "--source-weights", w8_mob_clean_sw,
                *w4_corpus_args,
            ],
        })

    if (
        str((nodes.get("V8-MOB-APEX-02") or {}).get("status") or "") == "KEEP"
        and "V8-MOB-ULTIMATE-07" not in done_or_queued
        and not families.get("asr_mobile::root", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V8-MOB-ULTIMATE-07",
            "parent_id": "V8-MOB-APEX-02",
            "track": "asr_mobile",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v8-mob-ultimate",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "local_dir": "results/v3/v8-mob-ultimate-07",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "T4-HM,T4,L4",
            "max_hours": 4.0,
            "model_size_mb": 185.0,
            "mutation": "wave8_mobile_ultimate_50k",
            "hypothesis": "Final long-horizon Whisper-small full FT push from the Wave-8 apex incumbent to 50k steps at 6e-6",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                "--base-model", "openai/whisper-small",
                "--full-finetune",
                "--max-steps", "50000",
                "--max-minutes", "200",
                "--eval-every", "400",
                "--lr", "6.00e-06",
                "--model-dropout", "0.08",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.30",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--specaug-prob", "0.55",
                "--label-smoothing", "0.03",
                "--eval-beams", "4",
                "--noise-prob", "0.22",
                "--skip-initial-eval",
                "--source-weights", w7_mob_sw,
                *w4_corpus_args,
            ],
        })

    if (
        str((nodes.get("V7-CORPUS-YODAS-2500H") or {}).get("status") or "") == "KEEP"
        and str((nodes.get("V7-FLAG-CUDA-FULL-01") or {}).get("status") or "") == "KEEP"
        and "V8-FLAG-CUDA-FULL-02" not in done_or_queued
        and not families.get("asr_flagship::challengers/asr_v7_turbo_full_cuda", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V8-FLAG-CUDA-FULL-02",
            "parent_id": "V7-FLAG-CUDA-FULL-01",
            "track": "asr_flagship",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v8-flag-cuda",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v7_turbo_full_cuda",
            "local_dir": "results/v3/v8-flagship-cuda-full",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "A100,G4,L4",
            "max_hours": 4.0,
            "model_size_mb": 1550.0,
            "mutation": "wave8_flagship_cuda_full_continue",
            "hypothesis": "Continue the CUDA full fine-tune of Whisper-large-v3-turbo to 32k steps at cooled lr on the ~2,500h corpus",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v7_turbo_full_cuda",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--full-finetune",
                "--max-steps", "32000",
                "--max-minutes", "200",
                "--eval-every", "500",
                "--lr", "8.00e-06",
                "--model-dropout", "0.06",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.30",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--specaug-prob", "0.50",
                "--label-smoothing", "0.03",
                "--eval-beams", "4",
                "--noise-prob", "0.22",
                "--skip-initial-eval",
                "--source-weights", w7_sw,
                *w4_corpus_args,
            ],
        })

    if (
        str((nodes.get("V8-FLAG-CUDA-FULL-02") or {}).get("status") or "") == "KEEP"
        and "V8-FLAG-CUDA-FULL-03" not in done_or_queued
        and not families.get("asr_flagship::challengers/asr_v7_turbo_full_cuda", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V8-FLAG-CUDA-FULL-03",
            "parent_id": "V8-FLAG-CUDA-FULL-02",
            "track": "asr_flagship",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v8-flag-cuda3",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v7_turbo_full_cuda",
            "local_dir": "results/v3/v8-flagship-cuda-full-03",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "A100,G4,L4",
            "max_hours": 4.0,
            "model_size_mb": 1550.0,
            "mutation": "wave8_flagship_cuda_full_48k",
            "hypothesis": "Third CUDA full-FT leg for Whisper-large-v3-turbo to 48k steps at 6e-6 for long-horizon WER reduction",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v7_turbo_full_cuda",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--full-finetune",
                "--max-steps", "48000",
                "--max-minutes", "200",
                "--eval-every", "500",
                "--lr", "6.00e-06",
                "--model-dropout", "0.06",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.30",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--specaug-prob", "0.50",
                "--label-smoothing", "0.03",
                "--eval-beams", "4",
                "--noise-prob", "0.22",
                "--skip-initial-eval",
                "--source-weights", w7_sw,
                *w4_corpus_args,
            ],
        })

    if (
        "V8-QWEN3-17B-LORA-03" not in done_or_queued
        and not families.get("asr_qwen3::root", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V8-QWEN3-17B-LORA-03",
            "parent_id": "V3-QWEN3-ASR-17B-01-M5-M1-M2-M1-M1-M1-M1",
            "track": "asr_qwen3",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v8-qwen17b",
            "hf_repo": "muhib-karim/shobdo-v3-asr-qwen",
            "hf_subdir": "",
            "local_dir": "results/v3/v8-qwen3-17b-lora-03",
            "script": "scripts/v3/train_qwen3_asr_v3.py",
            "tiers": "H100,A100,G4,L4",
            "max_hours": 4.0,
            "model_size_mb": 1650.0,
            "mutation": "wave8_qwen3_17b_2500h_continue",
            "hypothesis": "Continue Qwen3-ASR-1.7B LoRA from the 34.29% incumbent on the expanded ~2,500h corpus at 6e-5 for 10k total steps",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-qwen",
                "--base-model", "Qwen/Qwen3-ASR-1.7B",
                "--lora-r", "32",
                "--max-steps", "10000",
                "--max-minutes", "200",
                "--eval-every", "500",
                "--lr", "6.00e-05",
                "--ema-decay", "0.999",
                "--noise-prob", "0.22",
                "--speed-perturb-prob", "0.20",
                "--source-weights", w7_sw,
                *w4_corpus_args,
            ],
        })

    if (
        (
            str((nodes.get("V7-ENS-SUPER-06") or {}).get("status") or "") in ("KEEP", "DISCARD", "CRASH")
            or str((nodes.get("V7-ENS-SUPER-06") or {}).get("status") or "") == ""
        )
        and any(
            str((nodes.get(eid) or {}).get("status") or "") == "KEEP"
            for eid in (
                "V7-MOB-BEN10-01",
                "V7-FLAG-BEN10-LORA-01",
                "V7-FLAG-CUDA-FULL-01",
                "V8-FLAG-PSEUDO-05",
            )
        )
        and "V8-ENS-SUPER-07" not in done_or_queued
        and not families.get("asr_ensemble::root", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V8-ENS-SUPER-07",
            "parent_id": "V7-ENS-SUPER-06",
            "track": "asr_ensemble",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v8-ens-super",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_ensemble_v8",
            "script": "scripts/v3/model_soup_v3.py",
            "tiers": "L4,G4,A100,T4-HM",
            "max_hours": 4.5,
            "model_size_mb": 4200.0,
            "mutation": "wave8_rover_second_generation_pool",
            "hypothesis": "Second-generation ROVER+KenLM+GER ensemble adding V7/V8 specialist Whisper challengers to the 26.92% incumbent",
            "args": [
                "--mode", "ensemble-eval",
                "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                "--eval-beams", "4",
                "--ger-repo", "muhib-karim/shobdo-v3-rescorer",
                "--ger-subdir", "ger_qwen3_06b",
                "--extra-candidates",
                ("muhib-karim/shobdo-v3-asr::challengers/asr_v7_ben10_lora,"
                 "muhib-karim/shobdo-v3-asr::challengers/asr_v7_yodas_lora,"
                 "muhib-karim/shobdo-v3-asr::challengers/asr_v8_pseudo100k_lora"),
            ],
        })

    # 0g. Wave-9 "Sub-5% WER" frontier: bigger backbones and a second
    # self-training generation, explicitly targeting the Rambler baseline
    # (14.44% test WER) and then sub-5% WER on the shared locked benchmark.
    if (
        str((nodes.get("V6-CORPUS-YODAS-2500H") or {}).get("status") or "") == "KEEP"
        and "V9-FLAG-LARGEV3-FULL-01" not in done_or_queued
        and not families.get("asr_largev3::challengers/asr_v9_largev3_full", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V9-FLAG-LARGEV3-FULL-01",
            "parent_id": "V5-ENS-EVAL-04",
            "track": "asr_largev3",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v9-largev3-full",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v9_largev3_full",
            "local_dir": "results/v3/v9-flagship-largev3-full",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "A100",
            "max_hours": 4.0,
            "model_size_mb": 3050.0,
            "mutation": "wave9_largev3_full_ft_sub5",
            "hypothesis": "Full fine-tune Whisper-large-v3 (1.55B) on A100 with 8-bit AdamW on the ~2,500h clean corpus to beat the 14.44% Rambler baseline and push toward sub-5% WER",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v9_largev3_full",
                "--base-model", "openai/whisper-large-v3",
                "--full-finetune",
                "--max-steps", "12000",
                "--max-minutes", "200",
                "--eval-every", "400",
                "--lr", "8.00e-06",
                "--model-dropout", "0.06",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.30",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--specaug-prob", "0.50",
                "--label-smoothing", "0.03",
                "--eval-beams", "4",
                "--noise-prob", "0.22",
                "--skip-initial-eval",
                "--source-weights", w7_sw,
                *w4_corpus_args,
            ],
        })

    if (
        str((nodes.get("V6-CORPUS-YODAS-2500H") or {}).get("status") or "") == "KEEP"
        and "V9-QWEN3-17B-FULL-01" not in done_or_queued
        and not families.get("asr_qwen3::challengers/qwen3_17b_full_v9", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V9-QWEN3-17B-FULL-01",
            "parent_id": "V3-QWEN3-ASR-17B-01-M5-M1-M2-M1-M1-M1-M1",
            "track": "asr_qwen3",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v9-qwen17b-full",
            "hf_repo": "muhib-karim/shobdo-v3-asr-qwen",
            "hf_subdir": "challengers/qwen3_17b_full_v9",
            "local_dir": "results/v3/v9-qwen3-17b-full",
            "script": "scripts/v3/train_qwen3_asr_v3.py",
            "tiers": "A100,G4",
            "max_hours": 4.0,
            "model_size_mb": 3400.0,
            "mutation": "wave9_qwen3_17b_full_ft_sub5",
            "hypothesis": "Full fine-tune Qwen3-ASR-1.7B (8-bit AdamW) on the ~2,500h clean corpus to unlock its full Bengali capacity and push toward sub-5% WER",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-qwen",
                "--hf-subdir", "challengers/qwen3_17b_full_v9",
                "--base-model", "Qwen/Qwen3-ASR-1.7B",
                "--full-finetune",
                "--max-steps", "6000",
                "--max-minutes", "200",
                "--eval-every", "500",
                "--lr", "4.00e-05",
                "--ema-decay", "0.999",
                "--noise-prob", "0.22",
                "--speed-perturb-prob", "0.20",
                "--source-weights", w7_sw,
                *w4_corpus_args,
            ],
        })

    if (
        str((nodes.get("V8-MOB-PSEUDO-04") or {}).get("status") or "") == "KEEP"
        and "V9-MOB-PSEUDO-ITER2-01" not in done_or_queued
        and not families.get("asr_mobile::challengers/v9_mobile_pseudo_iter2", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V9-MOB-PSEUDO-ITER2-01",
            "parent_id": "V8-MOB-PSEUDO-04",
            "track": "asr_mobile",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v9-mob-pseudo2",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "challengers/v9_mobile_pseudo_iter2",
            "local_dir": "results/v3/v9-mob-pseudo-iter2",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "T4-HM,T4,L4",
            "max_hours": 4.0,
            "model_size_mb": 185.0,
            "mutation": "wave9_mobile_pseudo_iter2_48k",
            "hypothesis": "Second-generation mobile self-training from the Wave-8 pseudo incumbent to 48k steps with 100k consensus pseudo-labels",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                "--hf-subdir", "challengers/v9_mobile_pseudo_iter2",
                "--warm-start-root",
                "--base-model", "openai/whisper-small",
                "--full-finetune",
                "--pseudo-manifest", "muhib-karim/shobdo-v3-asr-corpus::pseudo/consensus_100k_v1.parquet",
                "--max-steps", "48000",
                "--max-minutes", "200",
                "--eval-every", "400",
                "--lr", "5.50e-06",
                "--model-dropout", "0.08",
                "--speed-perturb-prob", "0.25",
                "--pack-audio-prob", "0.30",
                "--ema-decay", "0.999",
                "--chunk-eval-sec", "29.0",
                "--specaug-prob", "0.55",
                "--label-smoothing", "0.03",
                "--eval-beams", "4",
                "--noise-prob", "0.22",
                "--skip-initial-eval",
                "--source-weights", w7_mob_sw,
                *w4_corpus_args,
            ],
        })

    # 2. Evolutionary curriculum & step-extension mutations from KEEP ASR winners (branch-diverse top 6)
    asr_keeps = [
        n for n in nodes.values()
        if str(n.get("track") or "") in _ASR_GRAPH_TRACKS
        and str(n.get("status") or "") == "KEEP"
        and list(n.get("args") or [])
        and str(n.get("script") or "").endswith(("train_asr_v3.py", "train_w2vbert_ctc_v3.py", "train_qwen3_asr_v3.py"))
    ]
    asr_keeps.sort(key=lambda n: float(n.get("composite_wer") or 999.0))
    dedup_keeps: list[dict[str, Any]] = []
    seen_branches: set[str] = set()
    for cand_w in asr_keeps:
        bkey_w = _branch_key(cand_w)
        if bkey_w in seen_branches:
            continue
        seen_branches.add(bkey_w)
        dedup_keeps.append(cand_w)
    for winner in dedup_keeps[:6]:
        bkey = _branch_key(winner)
        if families.get(bkey, {}).get("pruned"):
            continue
        w_eid = str(winner["exp_id"])
        # Derive next child sequence index
        child_n = 1
        while f"{w_eid}-M{child_n}" in seen_ids:
            child_n += 1
        child_id = f"{w_eid}-M{child_n}"
        if child_id in done_or_queued:
            continue
        # Only spawn 1 in-flight child per winner at a time
        in_flight = set(active_ids) | set(pending_ids)
        if any(
            str(n.get("parent_id") or "") == w_eid and eid in in_flight
            for eid, n in nodes.items()
        ) or any(eid.startswith(f"{w_eid}-M") for eid in in_flight):
            continue

        c_args = list(winner.get("args") or [])
        cur_steps = 4000
        cur_lr = 5.0e-5
        for idx, tok in enumerate(c_args):
            if tok == "--max-steps" and idx + 1 < len(c_args):
                try:
                    cur_steps = int(c_args[idx + 1])
                except ValueError:
                    pass
            elif tok == "--lr" and idx + 1 < len(c_args):
                try:
                    cur_lr = float(c_args[idx + 1])
                except ValueError:
                    pass
        if w_eid.startswith("V5-"):
            new_steps = cur_steps + 5000
            new_lr = max(4.0e-6, cur_lr * 0.82)
            worst_sp, sw_str = _wave5_1300h_weights(winner.get("split_wers") or {})
        elif w_eid.startswith("V4-"):
            new_steps = cur_steps + 4000
            new_lr = max(4.0e-6, cur_lr * 0.80)
            worst_sp, sw_str = _wave4_clean_weights(winner.get("split_wers") or {})
        else:
            new_steps = cur_steps + 2500
            new_lr = max(5.0e-6, cur_lr * 0.72)
            worst_sp, sw_str = _worst_split_weights(winner.get("split_wers") or {})
        c_args = _set_flag(c_args, "--max-steps", str(new_steps))
        c_args = _set_flag(c_args, "--lr", f"{new_lr:.2e}")
        if str(winner.get("script") or "").endswith(("train_asr_v3.py", "train_w2vbert_ctc_v3.py", "train_qwen3_asr_v3.py")):
            c_args = _set_flag(c_args, "--source-weights", sw_str)

        proposals.append({
            "exp_id": child_id,
            "parent_id": w_eid,
            "mutation": f"curriculum_{worst_sp}_lr{new_lr:.1e}",
            "track": str(winner["track"]),
            "preferred_account": "karim" if winner["track"] in ("asr_mobile", "asr_largev3", "asr_w2vbert") else "muhib",
            "session_prefix": f"shobdo-v3-{winner['track'].replace('_', '-')[:12]}",
            "hf_repo": str(winner["hf_repo"]),
            "hf_subdir": str(winner.get("hf_subdir") or ""),
            "local_dir": f"results/v3/{child_id.lower()}",
            "script": str(winner["script"]),
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 4.0,
            "model_size_mb": float(winner.get("model_size_mb") or 1550.0),
            "hypothesis": f"Mutate {w_eid}: target worst split ({worst_sp}), steps={new_steps}, lr={new_lr:.2e}",
            "args": c_args,
        })

    # 3. Greedy Model Soup when >= 2 compatible Whisper-turbo KEEP branches exist
    whisper_keeps = [
        n for n in nodes.values()
        if str(n.get("status") or "") == "KEEP"
        and str(n.get("track") or "") in ("asr_flagship", "asr_dialects", "asr_full")
    ]
    if len(whisper_keeps) >= 2:
        soup_base = {
            "track": "asr_soup",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-soup",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v6_soup",
            "local_dir": "results/v3/asr_v6_soup",
            "script": "scripts/v3/model_soup_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 2.0,
            "mutation": "greedy_model_soup",
            "model_size_mb": 1550.0,
            "args": [
                "--mode", "soup",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--candidates", "muhib-karim/shobdo-v3-asr::,muhib-karim/shobdo-v3-asr::challengers/asr_v4_dialect,muhib-karim/shobdo-v3-asr::challengers/asr_v5_dialect_telecom,muhib-karim/shobdo-v3-asr::challengers/asr_v5_turbo_full,muhib-karim/shobdo-v3-asr::challengers/asr_r64",
                "--out-repo", "muhib-karim/shobdo-v3-asr",
                "--out-subdir", "challengers/asr_v6_soup",
            ],
        }
        if (
            str((nodes.get("V3-SOUP-02") or {}).get("status") or "") in ("CRASH", "DISCARD")
            and "V3-SOUP-03" not in done_or_queued
            and not families.get("asr_soup::challengers/asr_v6_soup", {}).get("pruned")
        ):
            proposals.append({
                **soup_base,
                "exp_id": "V3-SOUP-03",
                "parent_id": "V3-SOUP-02",
                "mutation": "greedy_model_soup_clean_reuse",
                "hypothesis": "Clean greedy weight-space Model Soup retry after fixing stale warm-reuse eval_metrics.json",
            })
        elif (
            nodes.get("V3-SOUP-01", {}).get("status") == "CRASH"
            and "V3-SOUP-02" not in done_or_queued
            and not families.get("asr_soup::challengers/asr_v6_soup", {}).get("pruned")
        ):
            proposals.append({
                **soup_base,
                "exp_id": "V3-SOUP-02",
                "parent_id": "V3-SOUP-01",
                "hypothesis": "Greedy weight-space Model Soup over shape-compatible Whisper-large-v3-turbo checkpoints",
            })
        elif nodes.get("V3-SOUP-01", {}).get("status") != "CRASH" and "V3-SOUP-01" not in done_or_queued:
            proposals.append({
                **soup_base,
                "exp_id": "V3-SOUP-01",
                "hypothesis": "Greedy weight-space Model Soup over top Whisper-large-v3-turbo checkpoints",
            })

    # 4. Consensus Pseudo-Labeling + Mobile Distillation once flagship + >=1 challenger finished
    if len(asr_keeps) >= 2 and "V3-PSEUDO-01" not in done_or_queued:
        proposals.append({
            "exp_id": "V3-PSEUDO-01",
            "track": "asr_pseudo",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-pseudo",
            "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_pseudo",
            "script": "scripts/v3/model_soup_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.0,
            "mutation": "cross_arch_pseudo_consensus",
            "hypothesis": "Generate high-agreement consensus pseudo-labels from unlabeled CommonVoice 22 other split",
            "args": [
                "--mode", "pseudo",
                "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                "--max-clips", "25000",
            ],
        })
    elif nodes.get("V3-PSEUDO-01", {}).get("status") == "KEEP":
        if "V3-MOB-DISTILL-01" not in done_or_queued:
            mob_spec = dict(by_id["V3-MOB-V6-01"])
            mob_spec["exp_id"] = "V3-MOB-DISTILL-01"
            mob_spec["parent_id"] = "V3-PSEUDO-01"
            mob_spec["mutation"] = "noisy_student_mobile_distill"
            mob_spec["args"] = _set_flag(list(mob_spec["args"]), "--pseudo-manifest", "muhib-karim/shobdo-v3-asr-corpus::pseudo/consensus_v1.parquet")
            mob_spec["args"] = _set_flag(list(mob_spec["args"]), "--max-steps", "12000")
            mob_spec["hypothesis"] = "Distill multi-architecture consensus pseudo-labels into Whisper-small (244M) mobile model"
            proposals.append(mob_spec)
        if "V3-ASR-DISTILL-01" not in done_or_queued and not families.get("asr_flagship::challengers/asr_v6_distill", {}).get("pruned"):
            flag_d = dict(by_id["V3-ASR-ROOT-V6"])
            flag_d["exp_id"] = "V3-ASR-DISTILL-01"
            flag_d["parent_id"] = "V3-PSEUDO-01"
            flag_d["hf_subdir"] = "challengers/asr_v6_distill"
            flag_d["local_dir"] = "results/v3/asr_v6_distill"
            flag_d["session_prefix"] = "shobdo-v3-asr-distill"
            flag_d["mutation"] = "noisy_student_flagship_distill"
            d_args = _set_flag(list(flag_d["args"]), "--hf-subdir", "challengers/asr_v6_distill")
            d_args = _set_flag(d_args, "--pseudo-manifest", "muhib-karim/shobdo-v3-asr-corpus::pseudo/consensus_v1.parquet")
            d_args = _set_flag(d_args, "--max-steps", "9000")
            d_args = _set_flag(d_args, "--lr", "2.5e-5")
            if "--warm-start-root" not in d_args:
                d_args.append("--warm-start-root")
            flag_d["args"] = d_args
            flag_d["hypothesis"] = "Noisy-student distill multi-arch consensus pseudo-labels into Whisper-large-v3-turbo challenger"
            proposals.append(flag_d)

    # 5. Multi-Architecture ROVER Ensemble & External SOTA Head-to-Head Benchmark
    distinct_arches = {str(n.get("track") or "") for n in nodes.values() if str(n.get("status") or "") == "KEEP"}
    has_multi_arch = len(distinct_arches & {"asr_w2vbert", "asr_full", "asr_medium", "asr_qwen3", "asr_flagship"}) >= 2
    if has_multi_arch and "V3-ENS-EVAL-01" not in done_or_queued:
        proposals.append({
            "exp_id": "V3-ENS-EVAL-01",
            "track": "asr_ensemble",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-ens",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_ensemble",
            "script": "scripts/v3/model_soup_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 1.8,
            "mutation": "rover_multi_arch_eval",
            "model_size_mb": 3500.0,
            "hypothesis": "ROVER weighted word-confusion ensemble across Whisper + W2V-BERT + Qwen3-ASR + Mobile architectures",
            "args": ["--mode", "ensemble-eval", "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus"],
        })
    elif str((nodes.get("V3-ENS-EVAL-01") or {}).get("status") or "") == "KEEP" and "V3-ENS-EVAL-02" not in done_or_queued:
        best_flag_wer = min(
            [float(n.get("composite_wer") or 999.0) for n in nodes.values() if str(n.get("track") or "") == "asr_flagship" and str(n.get("status") or "") == "KEEP"],
            default=999.0,
        )
        best_ctc_wer = min(
            [float(n.get("composite_wer") or 999.0) for n in nodes.values() if str(n.get("track") or "") == "asr_w2vbert" and str(n.get("status") or "") == "KEEP"],
            default=999.0,
        )
        has_ens2_trigger = (
            ("asr_qwen3" in distinct_arches)
            or ("asr_soup" in distinct_arches)
            or (best_flag_wer < 33.5 and best_ctc_wer < 45.0)
        )
        if has_ens2_trigger:
            proposals.append({
                "exp_id": "V3-ENS-EVAL-02",
                "parent_id": "V3-ENS-EVAL-01",
                "track": "asr_ensemble",
                "preferred_account": "muhib",
                "session_prefix": "shobdo-v3-ens-v2",
                "hf_repo": "muhib-karim/shobdo-v3-asr",
                "hf_subdir": "",
                "local_dir": "results/v3/asr_ensemble",
                "script": "scripts/v3/model_soup_v3.py",
                "tiers": "H100,A100,G4,L4,T4-HM,T4",
                "max_hours": 1.8,
                "mutation": "rover_multi_arch_refresh",
                "model_size_mb": 3500.0,
                "hypothesis": "Refresh ROVER + 5-gram KenLM ensemble with upgraded flagship, W2V-BERT CTC, Qwen3-ASR, and soup checkpoints",
                "args": ["--mode", "ensemble-eval", "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus"],
            })
    if (
        str((nodes.get("V3-ENS-EVAL-02") or {}).get("status") or "") in ("KEEP", "DISCARD", "CRASH")
        and str((nodes.get("V4-KENLM-5G-15M") or {}).get("status") or "") == "KEEP"
        and "V4-ENS-EVAL-03" not in done_or_queued
        and not families.get("asr_ensemble::root", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V4-ENS-EVAL-03",
            "parent_id": "V3-ENS-EVAL-02",
            "track": "asr_ensemble",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v4-ens-v3",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_ensemble",
            "script": "scripts/v3/model_soup_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 1.8,
            "mutation": "rover_multi_arch_cpp_kenlm_15m",
            "model_size_mb": 3500.0,
            "hypothesis": "ROVER multi-architecture ensemble with native C++ 15M-line 5-gram KenLM reranking fallback",
            "args": ["--mode", "ensemble-eval", "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus"],
        })
    if (
        str((nodes.get("V4-ENS-EVAL-03") or {}).get("status") or "") in ("KEEP", "DISCARD", "CRASH")
        and str((nodes.get("V4-GER-QWEN06B-01") or {}).get("status") or "") == "KEEP"
        and "V5-ENS-EVAL-04" not in done_or_queued
        and not families.get("asr_ensemble::root", {}).get("pruned")
    ):
        proposals.append({
            "exp_id": "V5-ENS-EVAL-04",
            "parent_id": "V4-ENS-EVAL-03",
            "track": "asr_ensemble",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v5-ens-v4",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_ensemble",
            "script": "scripts/v3/model_soup_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 2.0,
            "mutation": "rover_clean_mobile_ctc_kenlm_ger_v5",
            "model_size_mb": 3500.0,
            "hypothesis": "ROVER with cleaned mobile_small, dialect_curr, beam=4, C++ 15M-line KenLM CTC beam rescoring, and A/B-gated Qwen3-0.6B GER post-processing",
            "args": [
                "--mode", "ensemble-eval",
                "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus",
                "--eval-beams", "4",
                "--ger-repo", "muhib-karim/shobdo-v3-rescorer",
                "--ger-subdir", "ger_qwen3_06b",
            ],
        })
    if (corpus_ready or has_multi_arch) and "V3-SOTA-BENCH-01" not in done_or_queued:
        proposals.append({
            "exp_id": "V3-SOTA-BENCH-01",
            "track": "asr_sota_bench",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-sota",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/sota_baselines",
            "script": "scripts/v3/bench_v3_baselines.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 1.8,
            "mutation": "external_sota_benchmark",
            "hypothesis": "Head-to-head 5-split benchmark vs BanglaASR, Kaggle 1st-place tugstugi, whisper-large-v3, Qwen3-ASR-1.7B",
            "args": ["--extra-sota-baselines", "--skip-doc", "--no-upload"],
        })

    sota1 = nodes.get("V3-SOTA-BENCH-01") or {}
    if (
        str(sota1.get("status") or "") == "KEEP"
        and float(sota1.get("score") or 0.0) < 6.0
        and "V3-SOTA-BENCH-02" not in done_or_queued
    ):
        proposals.append({
            "exp_id": "V3-SOTA-BENCH-02",
            "parent_id": "V3-SOTA-BENCH-01",
            "track": "asr_sota_bench",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-sota",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/sota_baselines",
            "script": "scripts/v3/bench_v3_baselines.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 2.0,
            "mutation": "external_sota_benchmark_6of6",
            "hypothesis": "Full 6/6 head-to-head SOTA benchmark with fixed BanglaASR Whisper routing, tugstugi legacy generation_config, and Qwen3-ASR auto-detect",
            "args": ["--extra-sota-baselines", "--skip-doc", "--no-upload"],
        })

    return proposals


def render_graph_svg(graph: dict[str, Any], out_path: Path = GRAPH_SVG_PATH) -> Path:
    """Render an Alpona dark-obsidian Karpathy Experiment DAG & Pareto Frontier SVG (zero em-dashes)."""
    from xml.sax.saxutils import escape

    nodes = dict(graph.get("nodes") or {})
    frontier = set(graph.get("pareto_frontier") or [])
    edges = list(graph.get("edges") or [])

    ordered_nodes = sorted(
        nodes.values(),
        key=lambda n: (str(n.get("created_at_utc") or ""), str(n.get("exp_id") or "")),
    )[-16:]
    pos_map: dict[str, tuple[float, float]] = {}
    cols = 4
    w, h = 1120, 620
    card_w, card_h = 235, 76
    gap_x, gap_y = 265, 110
    start_x, start_y = 42, 128

    for idx, n in enumerate(ordered_nodes):
        r = idx // cols
        c = idx % cols
        pos_map[str(n["exp_id"])] = (start_x + c * gap_x, start_y + r * gap_y)

    status_color = {
        "KEEP": "#10b981",
        "BASELINE": "#38bdf8",
        "running": "#f59e0b",
        "pending": "#64748b",
        "DISCARD": "#f43f5e",
        "CRASH": "#ef4444",
    }

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Shobdo v3.5 Karpathy Experiment Graph">',
        '  <defs>',
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#070b19"/><stop offset="100%" stop-color="#0f172a"/>',
        '    </linearGradient>',
        '  </defs>',
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#bgGrad)"/>',
        '  <rect x="20" y="18" width="1080" height="72" rx="10" fill="#111b33" stroke="#1e293b"/>',
        '  <text x="40" y="47" font-family="system-ui, sans-serif" font-size="20" font-weight="800" fill="#f8fafc">Shobdo v3.5 Karpathy Experiment DAG &amp; WER-to-Zero Frontier</text>',
        f'  <text x="40" y="72" font-family="monospace" font-size="12" fill="#94a3b8">Nodes: {len(nodes)} | Edges: {len(edges)} | Pareto Frontier: {escape(", ".join(sorted(frontier)) or "pending")}</text>',
    ]

    for ed in edges:
        src = str(ed.get("from_id") or "")
        dst = str(ed.get("to_id") or "")
        if src in pos_map and dst in pos_map:
            x1, y1 = pos_map[src]
            x2, y2 = pos_map[dst]
            lines.append(
                f'  <line x1="{x1 + card_w / 2:.1f}" y1="{y1 + card_h:.1f}" '
                f'x2="{x2 + card_w / 2:.1f}" y2="{y2:.1f}" stroke="#334155" stroke-width="1.8" stroke-dasharray="4 3"/>'
            )

    for n in ordered_nodes:
        eid = str(n["exp_id"])
        x, y = pos_map[eid]
        st = str(n.get("status") or "pending")
        col = status_color.get(st, "#94a3b8")
        is_p = eid in frontier
        stroke_w = "2.6" if is_p else "1.4"
        badge = " *PARETO" if is_p else ""
        sc = n.get("composite_wer") if n.get("composite_wer") is not None else n.get("score")
        sc_txt = f"{float(sc):.2f}" if isinstance(sc, (int, float)) else "-"
        tr = str(n.get("track") or "")
        lines.extend([
            f'  <rect x="{x:.1f}" y="{y:.1f}" width="{card_w}" height="{card_h}" rx="10" fill="#0b1224" stroke="{col}" stroke-width="{stroke_w}"/>',
            f'  <text x="{x + 12:.1f}" y="{y + 24:.1f}" font-family="monospace" font-size="12" font-weight="700" fill="#f8fafc">{escape(eid[:24])}</text>',
            f'  <text x="{x + 12:.1f}" y="{y + 44:.1f}" font-family="monospace" font-size="11" fill="#94a3b8">{escape(tr)} | {escape(st)}{escape(badge)}</text>',
            f'  <text x="{x + 12:.1f}" y="{y + 63:.1f}" font-family="monospace" font-size="13" font-weight="700" fill="{col}">score={escape(sc_txt)}</text>',
        ])

    lines.append("</svg>\n")
    out_text = "\n".join(lines).replace("\u2014", "-")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_text, encoding="utf-8")
    return out_path
