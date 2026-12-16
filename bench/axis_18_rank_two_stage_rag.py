"""Axis 18: Two-Stage RAG Cross-Encoder Reranking Lift (Rank v1.0: Embed -> Rank)."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

from shobdo_rank import (
    MAX_RANK_ONNX_BYTES,
    RankConfig,
    RankONNX,
    estimate_rank_int8_bytes,
)
from .axes._common import all_finite as _all_finite, load_json_or_telemetry, strict_json_finite

REPO_ROOT = Path(__file__).resolve().parents[1]
AXIS_ID = 18
AXIS_NAME = "rank_two_stage_rag"
AXIS_TITLE = "Two-Stage RAG Cross-Encoder Reranking Lift (Rank v1.0: Embed -> Rank)"
RANK_TELEMETRY_FILE = "rank_v1.json"


def _run_pure_probes() -> dict[str, Any]:
    cfg = RankConfig()
    ranker = RankONNX(config=cfg, fallback_mode=True)
    cases = (
        (
            "ঢাকা মেট্রোরেল সকালের সময়সূচি",
            [
                "আজ সকালে ঢাকা মেট্রোরেল নিয়মিত সময়সূচি অনুযায়ী চলছে।",
                "চট্টগ্রাম বন্দরে পণ্য খালাস কার্যক্রম স্বাভাবিক রয়েছে।",
                "রাজশাহীতে আমের ফলন এই মৌসুমে অনেক ভালো হয়েছে।",
                "সিলেটের চা বাগানে পর্যটকদের ভিড় বেড়েছে।",
            ],
        ),
        (
            "sylhet tea garden weather",
            [
                "সিলেটের চা বাগানের আবহাওয়া আজ খুব মনোরম ও ঠান্ডা।",
                "খুলনার সুন্দরবনে ম্যানগ্রোভ বনাঞ্চল অবস্থিত।",
                "রংপুরে শীতকালীন সবজি চাষ শুরু হয়েছে।",
                "বরিশালে নদীপথে লঞ্চ চলাচল স্বাভাবিক আছে।",
            ],
        ),
        (
            "amar sonar bangla",
            [
                "আমার সোনার বাংলা আমি তোমায় ভালোবাসি।",
                "আজকের ক্রিকেট ম্যাচ ঢাকায় অনুষ্ঠিত হবে।",
                "কম্পিউটার প্রোগ্রামিং শেখা এখন অনেক সহজ।",
                "বর্ষাকালে পদ্মা নদীর পানি বেড়ে যায়।",
            ],
        ),
    )

    mrr_sum = 0.0
    r1_hits = 0
    total_pairs = 0
    total_ms = 0.0
    schema_ok = True

    for query, docs in cases:
        pairs = [(query, d) for d in docs]
        t0 = time.perf_counter()
        scores, reprs = ranker.score_pairs_with_repr(pairs, batch_size=8)
        total_ms += (time.perf_counter() - t0) * 1000.0
        total_pairs += len(pairs)

        ranked = ranker.rerank(query, docs, top_k=len(docs))
        if (
            len(scores) != len(docs)
            or len(reprs) != len(docs)
            or any(not math.isfinite(float(s)) for s in scores)
            or any(len(v) != cfg.d_model for v in reprs)
            or not ranked
            or any(not (0.0 < float(r["prob"]) < 1.0) for r in ranked)
            or any(ranked[i]["score"] < ranked[i + 1]["score"] for i in range(len(ranked) - 1))
        ):
            schema_ok = False

        gold_rank = next((idx + 1 for idx, r in enumerate(ranked) if int(r["index"]) == 0), None)
        if gold_rank is not None:
            mrr_sum += 1.0 / float(gold_rank)
            if gold_rank == 1:
                r1_hits += 1

    n_q = len(cases)
    smoke_mrr10 = mrr_sum / float(max(1, n_q))
    smoke_r1 = float(r1_hits) / float(max(1, n_q))
    ms_per_pair = total_ms / float(max(1, total_pairs))
    est_bytes = int(estimate_rank_int8_bytes(cfg))
    ok = (
        schema_ok
        and smoke_mrr10 >= 0.70
        and smoke_r1 >= 0.50
        and est_bytes < MAX_RANK_ONNX_BYTES
    )
    return {
        "ok": bool(ok),
        "n_queries": n_q,
        "smoke_mrr10": round(smoke_mrr10, 4),
        "smoke_r1": round(smoke_r1, 4),
        "smoke_ms_per_pair": round(ms_per_pair, 4),
        "est_int8_bytes": est_bytes,
        "cls_dim": int(cfg.d_model),
    }


def run(*, rank_path: Path | None = None) -> dict[str, Any]:
    probe = _run_pure_probes()
    tel = load_json_or_telemetry(rank_path, RANK_TELEMETRY_FILE, repo_root=REPO_ROOT)
    if tel is None:
        out = {
            "axis": AXIS_ID,
            "name": AXIS_NAME,
            "title": AXIS_TITLE,
            "status": "pending_colab_telemetry",
            "metrics": {
                "probe": probe,
                "rank_present": False,
                "rank_live": False,
            },
            "gates": {
                "unit_probes_ok": bool(probe["ok"]),
                "rank_telemetry_present": False,
                "strict_json_finite": True,
            },
        }
        assert _all_finite(out)
        return out

    ov = tel.get("heldout_overall") or {}
    ox = tel.get("onnx_export") or {}
    boot = tel.get("paired_bootstrap_stage2_vs_stage1") or {}
    rg = tel.get("rank_v1_gates") or {}
    tracks = tel.get("heldout_tracks") or {}

    s1_mrr = float(ov.get("stage1_embed_mrr10", 0.0))
    s2_mrr = float(ov.get("stage2_rank_mrr10", 0.0))
    s1_r1 = float(ov.get("stage1_r1", 0.0))
    s2_r1 = float(ov.get("stage2_r1", 0.0))
    metrics = {
        "rank_live": not bool(tel.get("dry_run", True)),
        "size_mb": float(ox.get("size_mb", 0.0)),
        "stage1_embed_mrr10": s1_mrr,
        "stage2_rank_mrr10": s2_mrr,
        "mrr10_lift": float(ov.get("mrr10_lift", s2_mrr - s1_mrr)),
        "stage1_r1": s1_r1,
        "stage2_r1": s2_r1,
        "r1_lift": float(ov.get("r1_lift", s2_r1 - s1_r1)),
        "paired_bootstrap_p_value": float(boot.get("p_value", 1.0)),
        "ms_per_pair_1t": float(ov.get("ms_per_pair_1t", 0.0)),
        "parity_max_err": float(tel.get("parity_max_err", ox.get("parity_max_err", 0.0))),
        "n_tracks": len(tracks) if isinstance(tracks, dict) else 0,
        "probe": probe,
    }
    gates = {
        "unit_probes_ok": bool(probe["ok"]),
        "rank_not_dry_run": not bool(tel.get("dry_run", True)),
        "rank_all_gates_passed": bool(rg.get("all_passed", False)),
        "strict_json_finite": strict_json_finite({"metrics": metrics}),
    }
    return {
        "axis": AXIS_ID,
        "name": AXIS_NAME,
        "title": AXIS_TITLE,
        "status": "ok" if all(gates.values()) else "failed",
        "metrics": metrics,
        "gates": gates,
    }
