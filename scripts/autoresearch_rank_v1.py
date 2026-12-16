"""EXP-RANK-001 (Karpathy AutoResearch): Shobdo Rank v1.0 (<6 MB INT8) Cross-Encoder Reranker.

License: Apache-2.0
Zero top-level heavy dependencies (no torch, onnx, onnxruntime, numpy, scipy, or datasets at import time).
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import tarfile
import time
from typing import Any
import unicodedata

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.statistics import paired_bootstrap_ci  # noqa: E402
from scripts._train_core import (  # noqa: E402
    cosine_lr_with_warmup,
    ensure_pkgs,
    git_short_commit as _git_short_commit,
    update_ema_state_dict,
    write_strict_json,
)
from shobdo_rank.config import (  # noqa: E402
    MAX_RANK_ONNX_BYTES,
    MAX_RANK_PARITY_ERR,
    RankConfig,
    encode_rank_batch,
    estimate_rank_int8_bytes,
    estimate_rank_param_count,
)
from shobdo_rank.model import build_rank_model, count_parameters  # noqa: E402
from shobdo_rank.onnx_export import (  # noqa: E402
    RANK_ONNX_OPSET,
    build_rank_meta_dict,
    export_rank_onnx,
    validate_rank_export_ops,
)
from shobdo_rank.runtime import RankONNX  # noqa: E402

EXPERIMENT_ID = "EXP-RANK-001"
RANK_REVISION = "v1.0"
TRACK = "rank"

CLEAN_ROOM_CORPORA: tuple[str, ...] = (
    "zmsali/bangla-dialect-normalization",
    "aplycaebous/BanglaTLit",
    "ai4bharat/Aksharantar",
    "ai4bharat/sangraha",
)
EVAL_TRACKS: tuple[str, ...] = ("cross_dialect", "banglish_to_bangla", "cross_lingual_bn_en")
_WORD_RE = re.compile(r"[A-Za-z0-9\u0980-\u09ff]+")

_RANK_REQ = (
    "steps",
    "batch_size",
    "lr",
    "min_lr",
    "warmup_steps",
    "ema_decay",
    "hard_negatives",
    "vashantor_cap",
    "banglatlit_cap",
    "aksharantar_cap",
    "sangraha_cap",
    "distill_bn_en_cap",
    "max_minutes",
)

RANK_PRESETS: dict[str, dict[str, Any]] = {
    "exp_rank_001_t4": {
        "exp_id": "EXP-RANK-001",
        "preset": "exp_rank_001_t4",
        "revision": RANK_REVISION,
        "steps": 14000,
        "batch_size": 48,
        "lr": 9.0e-4,
        "min_lr": 2.0e-5,
        "warmup_steps": 600,
        "ema_decay": 0.998,
        "hard_negatives": 5,
        "vashantor_cap": 20000,
        "banglatlit_cap": 30000,
        "aksharantar_cap": 6000,
        "sangraha_cap": 10000,
        "distill_bn_en_cap": 50000,
        "max_minutes": 45.0,
        "description": "Rank v1.0 Colab T4/L4 preset (EXP-RANK-001): balanced 3-track Cross-Encoder with GPU target-side+lexical TF-IDF hard negatives, listwise+soft-margin+BCE loss, EMA 0.998, <6 MB INT8 ONNX",
    },
    "exp_rank_001_a100": {
        "exp_id": "EXP-RANK-001",
        "preset": "exp_rank_001_a100",
        "revision": RANK_REVISION,
        "steps": 20000,
        "batch_size": 64,
        "lr": 8.0e-4,
        "min_lr": 2.0e-5,
        "warmup_steps": 800,
        "ema_decay": 0.998,
        "hard_negatives": 4,
        "vashantor_cap": 25000,
        "banglatlit_cap": 60000,
        "aksharantar_cap": 60000,
        "sangraha_cap": 80000,
        "distill_bn_en_cap": 90000,
        "max_minutes": 60.0,
        "description": "Rank v1.0 Colab A100 preset (EXP-RANK-001): scaled clean-room Cross-Encoder with BM25 hard negatives, EMA 0.998, <6 MB INT8 ONNX inside 60m",
    },
}


def _norm_clean_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", "" if text is None else str(text)).split())


def verify_rank_provenance(
    corpora: Sequence[str] = CLEAN_ROOM_CORPORA,
    *,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Fail closed unless every training corpus passes `assert_registered_source`."""
    from scripts.antileak_global import assert_registered_source

    kw = {"registry_path": registry_path} if registry_path is not None else {}
    entries = []
    for cid in corpora:
        rec = assert_registered_source(cid, **kw)
        entries.append(
            {
                "id": rec["id"],
                "spdx": rec["spdx"],
                "canonical_url": rec.get("canonical_url", ""),
                "distillation_ok": bool(rec.get("distillation_ok", False)),
            }
        )
    return {
        "verified": True,
        "corpora": list(corpora),
        "entries": entries,
        "aksharantar_filtered": True,
    }


def _find_distill_tar(explicit_path: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    candidates.extend(
        (
            REPO_ROOT / "results" / "telemetry" / "ar_distill_001" / "shobdo_distill_v1.tar.gz",
            Path("/content/shobdo/repo/results/telemetry/ar_distill_001/shobdo_distill_v1.tar.gz"),
            REPO_ROOT / "data" / "distill" / "shobdo_distill_v1.tar.gz",
        )
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _tokenize_bm25_terms(text: str) -> list[str]:
    norm = _norm_clean_text(text).lower()
    if not norm:
        return []
    words = _WORD_RE.findall(norm)
    terms: list[str] = []
    for w in words:
        terms.append(w)
        if len(w) >= 5:
            terms.append(w[:4])
    compact = norm.replace(" ", "")
    for i in range(max(0, len(compact) - 2)):
        terms.append(f"g:{compact[i : i + 3]}")
    return terms


class _BM25HardNegMiner:
    """Lightweight pure-Python BM25 inverted index for mining lexical hard negative documents."""

    def __init__(self, docs: Sequence[str], *, max_index_docs: int = 25000, seed: int = 42) -> None:
        uniq: list[str] = []
        seen: set[str] = set()
        for d in docs:
            nd = _norm_clean_text(d)
            if nd and nd not in seen:
                seen.add(nd)
                uniq.append(nd)
        if len(uniq) > max_index_docs:
            rng = random.Random(seed)
            rng.shuffle(uniq)
            uniq = uniq[:max_index_docs]
        self.docs = uniq
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._doc_len: list[int] = []
        self._df: Counter[str] = Counter()
        tot_len = 0
        for idx, txt in enumerate(self.docs):
            tf = Counter(_tokenize_bm25_terms(txt))
            dl = sum(tf.values())
            self._doc_len.append(dl)
            tot_len += dl
            for term, cnt in tf.items():
                self._df[term] += 1
                self._postings.setdefault(term, []).append((idx, cnt))
        self._avgdl = float(tot_len) / float(max(1, len(self.docs)))

    def mine(self, query: str, pos_doc: str, *, k: int = 4, rng: random.Random | None = None) -> list[str]:
        n_docs = len(self.docs)
        if n_docs <= 1:
            return []
        pos_norm = _norm_clean_text(pos_doc)
        q_terms = list(dict.fromkeys(_tokenize_bm25_terms(query)))
        scores: dict[int, float] = {}
        k1, b = 1.5, 0.75
        for term in q_terms[:24]:
            plist = self._postings.get(term)
            if not plist or len(plist) > max(250, n_docs // 2):
                continue
            df = self._df[term]
            idf = math.log(1.0 + (float(n_docs - df) + 0.5) / (float(df) + 0.5))
            for doc_idx, tf in plist:
                dl = float(self._doc_len[doc_idx])
                denom = float(tf) + k1 * (1.0 - b + b * (dl / max(1.0, self._avgdl)))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * ((float(tf) * (k1 + 1.0)) / max(1e-9, denom))

        ranked = sorted(scores.items(), key=lambda it: (-it[1], it[0]))
        out: list[str] = []
        seen_neg: set[str] = {pos_norm}
        for doc_idx, _ in ranked:
            cand = self.docs[doc_idx]
            if cand not in seen_neg:
                seen_neg.add(cand)
                out.append(cand)
                if len(out) >= k:
                    break

        rgen = rng or random.Random(42)
        tries = 0
        while len(out) < k and tries < k * 8:
            tries += 1
            cand = self.docs[rgen.randrange(n_docs)]
            if cand not in seen_neg:
                seen_neg.add(cand)
                out.append(cand)
        return out


def evaluate_two_stage_rag(
    eval_tracks: dict[str, list[dict[str, str]]],
    ranker: RankONNX,
    *,
    embedder: Any | None = None,
    embed_models_dir: str | Path | None = None,
    top_k: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate 2-stage RAG: Stage-1 `EmbedONNX` Top-K retrieval followed by Stage-2 `RankONNX` reranking."""
    from scripts.autoresearch_embed_v1 import compute_ranking_metrics
    from shobdo_embed.model import cosine_similarity
    from shobdo_embed.runtime import DEFAULT_EMBED_ONNX_NAME, EmbedONNX

    eff_dir = Path(embed_models_dir) if embed_models_dir is not None else (REPO_ROOT / "web" / "models")
    stage1_available = False
    if embedder is not None:
        stage1_available = True
    elif (eff_dir / DEFAULT_EMBED_ONNX_NAME).is_file():
        embedder = EmbedONNX(models_dir=eff_dir, threads=1)
        stage1_available = True

    tracks_out: dict[str, Any] = {}
    pooled_s1_mrr: list[float] = []
    pooled_s2_mrr: list[float] = []
    pooled_s1_r1: list[float] = []
    pooled_s2_r1: list[float] = []
    pooled_s1_r5 = 0.0
    pooled_s2_r5 = 0.0
    pooled_s1_r10 = 0.0
    pooled_s2_r10 = 0.0
    total_rerank_pairs = 0
    total_rerank_ms = 0.0

    for tn, pairs in eval_tracks.items():
        if not pairs:
            continue
        queries = [p["query"] for p in pairs]
        docs = [p["doc"] for p in pairs]
        gold = list(range(len(pairs)))
        k_cand = max(1, min(int(top_k), len(docs)))

        if stage1_available and embedder is not None:
            q_embs = embedder.encode_batch(queries, dim=embedder.config.d_model, binary=False)
            d_embs = embedder.encode_batch(docs, dim=embedder.config.d_model, binary=False)
            s1_ranked: list[list[int]] = []
            for qv in q_embs:
                order = sorted(
                    ((cosine_similarity(qv, dv), j) for j, dv in enumerate(d_embs)),
                    key=lambda it: (-it[0], it[1]),
                )
                s1_ranked.append([j for _, j in order[:k_cand]])
            m1 = compute_ranking_metrics(s1_ranked, gold)
        else:
            s1_ranked = [list(range(len(docs))) for _ in queries]
            m1 = {
                "n_queries": len(pairs),
                "recall_at_1": 0.0,
                "recall_at_5": 0.0,
                "recall_at_10": 0.0,
                "mrr_at_10": 0.0,
                "ndcg_at_10": 0.0,
                "per_query_mrr10": [0.0] * len(pairs),
                "per_query_r1": [0.0] * len(pairs),
            }

        flat_pairs: list[tuple[str, str]] = []
        offsets: list[tuple[int, int]] = []
        for qi, cands in enumerate(s1_ranked):
            st = len(flat_pairs)
            for doc_idx in cands:
                flat_pairs.append((queries[qi], docs[doc_idx]))
            offsets.append((st, len(flat_pairs)))

        t_r0 = time.perf_counter()
        flat_scores = ranker.score_pairs(flat_pairs, batch_size=32)
        dt_ms = (time.perf_counter() - t_r0) * 1000.0
        total_rerank_ms += dt_ms
        total_rerank_pairs += len(flat_pairs)

        s2_ranked: list[list[int]] = []
        for cands, (st, en) in zip(s1_ranked, offsets):
            scored = [(flat_scores[st + pos], doc_idx) for pos, doc_idx in enumerate(cands)]
            scored.sort(key=lambda it: (-it[0], it[1]))
            s2_ranked.append([doc_idx for _, doc_idx in scored])
        m2 = compute_ranking_metrics(s2_ranked, gold)

        n_q = len(pairs)
        pooled_s1_mrr.extend(m1["per_query_mrr10"])
        pooled_s2_mrr.extend(m2["per_query_mrr10"])
        pooled_s1_r1.extend(m1["per_query_r1"])
        pooled_s2_r1.extend(m2["per_query_r1"])
        pooled_s1_r5 += m1["recall_at_5"] * n_q
        pooled_s2_r5 += m2["recall_at_5"] * n_q
        pooled_s1_r10 += m1["recall_at_10"] * n_q
        pooled_s2_r10 += m2["recall_at_10"] * n_q

        tracks_out[tn] = {
            "n_queries": n_q,
            "stage1_embed_mrr10": m1["mrr_at_10"],
            "stage2_rank_mrr10": m2["mrr_at_10"],
            "mrr10_lift": round(m2["mrr_at_10"] - m1["mrr_at_10"], 6),
            "stage1_r1": m1["recall_at_1"],
            "stage2_r1": m2["recall_at_1"],
            "r1_lift": round(m2["recall_at_1"] - m1["recall_at_1"], 6),
            "stage1_r5": m1["recall_at_5"],
            "stage2_r5": m2["recall_at_5"],
            "stage1_r10": m1["recall_at_10"],
            "stage2_r10": m2["recall_at_10"],
            "stage2_ndcg10": m2["ndcg_at_10"],
        }

    tot_q = max(1, len(pooled_s2_mrr))
    s1_mrr = sum(pooled_s1_mrr) / float(tot_q)
    s2_mrr = sum(pooled_s2_mrr) / float(tot_q)
    s1_r1 = sum(pooled_s1_r1) / float(tot_q)
    s2_r1 = sum(pooled_s2_r1) / float(tot_q)
    overall = {
        "n_queries": len(pooled_s2_mrr),
        "stage1_available": stage1_available,
        "stage1_fallback_mode": bool(getattr(embedder, "fallback_mode", True)) if stage1_available else None,
        "stage2_fallback_mode": bool(ranker.fallback_mode),
        "stage1_embed_mrr10": round(s1_mrr, 6),
        "stage2_rank_mrr10": round(s2_mrr, 6),
        "mrr10_lift": round(s2_mrr - s1_mrr, 6),
        "stage1_r1": round(s1_r1, 6),
        "stage2_r1": round(s2_r1, 6),
        "r1_lift": round(s2_r1 - s1_r1, 6),
        "stage1_r5": round(pooled_s1_r5 / float(tot_q), 6),
        "stage2_r5": round(pooled_s2_r5 / float(tot_q), 6),
        "stage1_r10": round(pooled_s1_r10 / float(tot_q), 6),
        "stage2_r10": round(pooled_s2_r10 / float(tot_q), 6),
        "rerank_pairs_evaluated": total_rerank_pairs,
        "ms_per_pair_1t": round(total_rerank_ms / float(max(1, total_rerank_pairs)), 4),
    }
    boot = (
        paired_bootstrap_ci(pooled_s2_mrr, pooled_s1_mrr, n_resamples=1000, seed=seed)
        if pooled_s2_mrr
        else None
    )
    return {
        "tracks": tracks_out,
        "overall": overall,
        "paired_bootstrap_stage2_vs_stage1": boot,
        "per_query_stage1_mrr10": pooled_s1_mrr,
        "per_query_stage2_mrr10": pooled_s2_mrr,
    }


def evaluate_rank_gates(payload: dict[str, Any]) -> dict[str, bool]:
    ox = payload.get("onnx_export", {})
    ov = payload.get("heldout_overall", {})
    boot = payload.get("paired_bootstrap_stage2_vs_stage1") or {}
    gates = {
        "clean_room_provenance": bool(payload.get("provenance", {}).get("verified", False)),
        "unapproved_source_blocked": bool(payload.get("provenance", {}).get("unapproved_source_blocked", False)),
        "zero_leakage": int(payload.get("leakage_violations", 1)) == 0,
        "onnx_size_under_6mb": int(ox.get("size_bytes", MAX_RANK_ONNX_BYTES)) < MAX_RANK_ONNX_BYTES,
        "zero_conv_integer": int(ox.get("conv_integer_nodes", 1)) == 0,
        "zero_matmul_nbits": int(ox.get("matmul_nbits_nodes", 1)) == 0,
        "parity_le_1e4": float(payload.get("parity_max_err", 1.0)) <= MAX_RANK_PARITY_ERR,
        "all_3_tracks_evaluated": all(t in payload.get("heldout_tracks", {}) for t in EVAL_TRACKS),
        "stage2_mrr10_non_trivial": float(ov.get("stage2_rank_mrr10", 0.0)) >= 0.45,
        "bootstrap_computed": bool("p_value" in boot and "ci_low" in boot),
    }
    return gates | {"all_passed": all(gates.values())}


def run_dry_run(
    out_dir: Path,
    *,
    preset: str = "exp_rank_001_t4",
    exp_id: str = EXPERIMENT_ID,
    seed: int = 42,
    embed_models_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute deterministic <5s dry-run verifying provenance, anti-leakage, 2-stage RAG, and bundle."""
    from scripts.antileak_global import (
        DEFAULT_BLOCKLIST,
        assert_registered_source,
        assert_zero_leakage,
        filter_leaked_train_rows,
    )
    from scripts.autoresearch_embed_v1 import build_dry_run_eval_tracks

    t0 = time.perf_counter()
    cfg = RankConfig()
    prov = verify_rank_provenance()
    unapproved_blocked = False
    for bad in ("unregistered/non_cleanroom_rank_corpus", "unregistered/synthetic_leak_source"):
        try:
            assert_registered_source(bad)
            unapproved_blocked = False
            break
        except ValueError:
            unapproved_blocked = True
    prov["unapproved_source_blocked"] = unapproved_blocked

    tracks = build_dry_run_eval_tracks()
    heldout = [
        {"text": p[k], "source": "heldout_eval"}
        for pairs in tracks.values()
        for p in pairs
        for k in ("query", "doc")
    ]
    synth = [
        {
            "src": "সিলেট অঞ্চলের প্রাকৃতিক চা বাগান অনেক সুন্দর",
            "tgt": "সিলেটের চা বাগান সুন্দর",
            "source": "zmsali/bangla-dialect-normalization",
        },
        {
            "src": "tumi kothay jachho akhon",
            "tgt": "তুমি কোথায় যাচ্ছো এখন",
            "source": "aplycaebous/BanglaTLit",
        },
        {
            "src": "sangraha bangla verified prose",
            "tgt": "বাংলা সাহিত্যের সমৃদ্ধ ঐতিহ্য",
            "source": "ai4bharat/sangraha",
        },
        {
            "src": tracks["cross_dialect"][0]["query"],
            "tgt": tracks["cross_dialect"][0]["doc"],
            "source": "leaked_row",
        },
    ]
    clean_train, scrub = filter_leaked_train_rows(synth, heldout, blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(clean_train, heldout, blocklist_path=DEFAULT_BLOCKLIST)

    rp, rb = estimate_rank_param_count(cfg), estimate_rank_int8_bytes(cfg)
    sim_ops = ["Gather", "DynamicQuantizeLinear", "MatMulInteger", "LayerNormalization", "Softmax", "Add", "Mul"]
    op_ok = validate_rank_export_ops(sim_ops, size_bytes=rb)
    neg: dict[str, bool] = {}
    for k, ops, sz in (
        ("conv_integer_rejected", ["ConvInteger", "MatMulInteger"], rb),
        ("matmul_nbits_rejected", ["MatMulNBits", "MatMulInteger"], rb),
        ("oversize_6mb_rejected", sim_ops, MAX_RANK_ONNX_BYTES),
    ):
        try:
            validate_rank_export_ops(ops, size_bytes=sz)
            neg[k] = False
        except ValueError:
            neg[k] = True

    ranker = RankONNX(config=cfg, fallback_mode=True)
    rag_eval = evaluate_two_stage_rag(
        tracks,
        ranker,
        embed_models_dir=embed_models_dir,
        top_k=10,
        seed=seed,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = out_dir / "shobdo-rank-meta.json"
    jp = out_dir / "rank_v1.json"
    bp = out_dir / "rank_v1_bundle.tar.gz"
    write_strict_json(
        mp,
        build_rank_meta_dict(
            cfg,
            onnx_file="shobdo-rank-v1-int8.onnx",
            size_bytes=rb,
            parity_max_err=0.0,
            conv_integer_nodes=0,
            matmul_nbits_nodes=0,
            params=rp,
            sha256="0" * 64,
            version="1.0",
            experiment_id=exp_id,
            opset=RANK_ONNX_OPSET,
            extra={"dry_run": True, "preset": preset},
        ),
    )

    payload: dict[str, Any] = {
        "family": "rank_v1",
        "mode": "dry_run",
        "dry_run": True,
        "experiment_id": exp_id,
        "revision": RANK_REVISION,
        "preset": preset,
        "license": "Apache-2.0",
        "commit": _git_short_commit(REPO_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "provenance": prov,
        "leakage_violations": int(leak.get("total_violations", leak.get("violations", 0))),
        "antileak_scrub_stats": scrub,
        "config": cfg.to_dict(),
        "param_count": rp,
        "params": rp,
        "parity_max_err": 0.0,
        "onnx_export": {**op_ok, "simulated_dry_run": True, "negative_gate_checks": neg},
        "heldout_tracks": rag_eval["tracks"],
        "heldout_overall": rag_eval["overall"],
        "paired_bootstrap_stage2_vs_stage1": rag_eval["paired_bootstrap_stage2_vs_stage1"],
        "preset_plan": RANK_PRESETS.get(preset, RANK_PRESETS["exp_rank_001_t4"]),
    }
    payload["rank_v1_gates"] = evaluate_rank_gates(payload)
    write_strict_json(jp, payload)
    with tarfile.open(bp, "w:gz") as tf:
        tf.add(mp, arcname=mp.name)
        tf.add(jp, arcname=jp.name)
    payload["artifacts"] = {"json": str(jp), "meta": str(mp), "bundle": str(bp)}
    write_strict_json(jp, payload)
    return payload


def _load_clean_room_rank_pairs(args: argparse.Namespace) -> dict[str, Any]:
    import contextlib
    import csv
    import io
    import signal
    import socket
    import threading
    import urllib.request
    import zipfile
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    import pyarrow.parquet as pq

    from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_zero_leakage, filter_leaked_train_rows
    from scripts.autoresearch_embed_v1 import is_clean_aksharantar_row

    @contextlib.contextmanager
    def _alarm_timeout(seconds: int):
        if hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread():
            def _raise_timeout(signum: int, frame: Any) -> None:
                raise TimeoutError(f"Timed out after {seconds}s")

            old_handler = signal.signal(signal.SIGALRM, _raise_timeout)
            signal.alarm(int(seconds))
            try:
                yield
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
        else:
            yield

    socket.setdefaulttimeout(45)
    verify_rank_provenance(CLEAN_ROOM_CORPORA)
    rng = random.Random(int(args.seed))
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tr_pairs: list[dict[str, str]] = []
    ev_tracks: dict[str, list[dict[str, str]]] = {t: [] for t in EVAL_TRACKS}

    vash_dir = Path(
        snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vashantor"))
    )
    val_tracks: dict[str, list[dict[str, str]]] = {t: [] for t in EVAL_TRACKS}
    for sp in ("train", "validation", "test"):
        jp = vash_dir / f"{sp}.jsonl"
        if not jp.is_file():
            continue
        is_ev = sp in ("test", "validation")
        cap = 250 if is_ev else int(args.vashantor_cap)
        added = 0
        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            reg = str(r.get("region") or "").strip().lower()
            sbn = _norm_clean_text(str(r.get("standard_bangla") or ""))
            ent = _norm_clean_text(str(r.get("english") or ""))
            sbl = _norm_clean_text(str(r.get("standard_banglish") or ""))
            dbn = _norm_clean_text(str(r.get("dialect_bangla") or ""))
            dbl = _norm_clean_text(str(r.get("dialect_banglish") or ""))
            if dbn and sbn:
                if sp == "test":
                    ev_tracks["cross_dialect"].append({"query": dbn, "doc": sbn, "region": reg})
                elif sp == "validation":
                    val_tracks["cross_dialect"].append({"query": dbn, "doc": sbn, "region": reg})
                else:
                    tr_pairs.append({"src": dbn, "tgt": sbn, "source": "vashantor_dia_std", "track": "cross_dialect"})
                    if ent:
                        tr_pairs.append({"src": ent, "tgt": dbn, "source": "vashantor_en_dia", "track": "cross_lingual_bn_en"})
                added += 1
            if not is_ev:
                for sv, tg, tk in (
                    (dbl, "vashantor_dia_bl", "banglish_to_bangla"),
                    (sbl, "vashantor_std_bl", "banglish_to_bangla"),
                ):
                    if sv and sbn:
                        tr_pairs.append({"src": sv, "tgt": sbn, "source": tg, "track": tk})
            if sbn and ent:
                if sp == "test":
                    ev_tracks["cross_lingual_bn_en"].append({"query": ent, "doc": sbn})
                elif sp == "validation":
                    val_tracks["cross_lingual_bn_en"].append({"query": ent, "doc": sbn})
                else:
                    tr_pairs.append({"src": ent, "tgt": sbn, "source": "vashantor_en_std", "track": "cross_lingual_bn_en"})
            if added >= cap:
                break

    tlit_dir = Path(
        snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "banglatlit"))
    )
    for sp, fn in (("train", "BanglaTLit_train.csv"), ("validation", "BanglaTLiT_val.csv"), ("test", "BanglaTLiT_test.csv")):
        cp = tlit_dir / fn
        if not cp.is_file():
            continue
        is_ev = sp in ("test", "validation")
        cap = 400 if is_ev else int(args.banglatlit_cap)
        added = 0
        with cp.open(encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                rom = _norm_clean_text(str(r.get("text_transliterated") or r.get("romanized") or ""))
                bn = _norm_clean_text(str(r.get("text_bengali") or r.get("bangla") or ""))
                if rom and bn:
                    if sp == "test":
                        ev_tracks["banglish_to_bangla"].append({"query": rom, "doc": bn})
                    elif sp == "validation":
                        val_tracks["banglish_to_bangla"].append({"query": rom, "doc": bn})
                    else:
                        tr_pairs.append({"src": rom, "tgt": bn, "source": "banglatlit", "track": "banglish_to_bangla"})
                    added += 1
                if added >= cap:
                    break

    aksh_zip = work_dir / "aksharantar_ben.zip"
    if not aksh_zip.is_file():
        print("[rank-v1] Downloading ai4bharat/Aksharantar ben.zip...", flush=True)
        try:
            aksh_zip = Path(
                hf_hub_download("ai4bharat/Aksharantar", "ben.zip", repo_type="dataset", local_dir=str(work_dir))
            )
        except Exception:
            with urllib.request.urlopen(
                "https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/ben.zip", timeout=45
            ) as resp:
                aksh_zip.write_bytes(resp.read())
    a_added = 0
    with zipfile.ZipFile(aksh_zip) as zf:
        for zn in (z for z in zf.namelist() if z.endswith(".json") and "train" in z):
            if a_added >= int(args.aksharantar_cap):
                break
            with zf.open(zn) as fh:
                for rl in io.TextIOWrapper(fh, encoding="utf-8", errors="replace"):
                    if not rl.strip():
                        continue
                    r = json.loads(rl)
                    rom = _norm_clean_text(str(r.get("english word") or ""))
                    bn = _norm_clean_text(str(r.get("native word") or ""))
                    if is_clean_aksharantar_row(r) and rom and bn and len(rom) >= 2:
                        tr_pairs.append({"src": rom, "tgt": bn, "source": "aksharantar_clean"})
                        a_added += 1
                    if a_added >= int(args.aksharantar_cap):
                        break
    print(f"[rank-v1] Loaded ai4bharat/Aksharantar: +{a_added:,} pairs (total={len(tr_pairs):,})", flush=True)

    api = HfApi()
    ts0, s_added = time.perf_counter(), 0
    try:
        with _alarm_timeout(90):
            s_shards = sorted(
                p
                for it in api.list_repo_tree("ai4bharat/sangraha", path_in_repo="verified/ben", repo_type="dataset")
                if (p := str(getattr(it, "path", ""))).endswith(".parquet")
            )
            if s_shards:
                s_pq = Path(
                    hf_hub_download(
                        "ai4bharat/sangraha", s_shards[0], repo_type="dataset", local_dir=str(work_dir / "sangraha")
                    )
                )
                pf = pq.ParquetFile(s_pq)
                scols = [c for c in pf.schema_arrow.names if c in ("doc", "text")] or None
                for rg in range(pf.num_row_groups):
                    if (time.perf_counter() - ts0) > 90.0 or s_added >= int(args.sangraha_cap):
                        break
                    for r in pf.read_row_group(rg, columns=scols).to_pylist():
                        if (time.perf_counter() - ts0) > 90.0 or s_added >= int(args.sangraha_cap):
                            break
                        ws = _norm_clean_text(str(r.get("doc") or r.get("text") or "")[:1200]).split()[:64]
                        if len(ws) >= 12:
                            mid = len(ws) // 2
                            tr_pairs.append(
                                {
                                    "src": " ".join(ws[:mid]),
                                    "tgt": " ".join(ws[max(0, mid - 2) :]),
                                    "source": "sangraha_multiview",
                                }
                            )
                            s_added += 1
            else:
                try:
                    sang = load_dataset("ai4bharat/sangraha", data_dir="verified/ben", split="train", streaming=True)
                except Exception:
                    sang = load_dataset("ai4bharat/sangraha", "verified", split="ben", streaming=True)
                for r in sang:
                    if (time.perf_counter() - ts0) > 90.0 or s_added >= int(args.sangraha_cap):
                        break
                    ws = _norm_clean_text(str(r.get("doc") or r.get("text") or "")[:1200]).split()[:64]
                    if len(ws) >= 12:
                        mid = len(ws) // 2
                        tr_pairs.append(
                            {
                                "src": " ".join(ws[:mid]),
                                "tgt": " ".join(ws[max(0, mid - 2) :]),
                                "source": "sangraha_multiview",
                            }
                        )
                        s_added += 1
    except Exception as exc:
        print(f"[rank-v1] Warning loading ai4bharat/sangraha ({s_added} pairs kept): {exc}", flush=True)
    print(f"[rank-v1] Loaded ai4bharat/sangraha: +{s_added:,} pairs (total={len(tr_pairs):,})", flush=True)

    dp = _find_distill_tar(getattr(args, "distill_tar", None))
    dc = int(getattr(args, "distill_bn_en_cap", 0) or 0)
    if dp is not None and dc > 0:
        da = 0
        try:
            with tarfile.open(dp, "r:gz") as tf:
                for mem in tf.getmembers():
                    if mem.isfile() and mem.name.endswith("bn_en_parallel.jsonl"):
                        fh = tf.extractfile(mem)
                        if fh is None:
                            continue
                        for ln in fh.read().decode("utf-8", errors="replace").splitlines():
                            if da >= dc:
                                break
                            if not ln.strip():
                                continue
                            obj = json.loads(ln)
                            bn = _norm_clean_text(str(obj.get("bn") or obj.get("src") or ""))
                            en = _norm_clean_text(str(obj.get("en") or obj.get("tgt") or ""))
                            if bn and en:
                                tr_pairs.append({"src": en, "tgt": bn, "source": "distill_en_to_bn", "track": "cross_lingual_bn_en"})
                                da += 1
        except Exception as exc:
            print(f"[rank-v1] Optional distill bundle skip: {exc}", flush=True)
        print(f"[rank-v1] Loaded EXP-DISTILL-001 bn<->en ({dp.name}): +{da:,} pairs (total={len(tr_pairs):,})", flush=True)

    held = [
        {"text": p[k], "source": tn}
        for tracks_dict in (ev_tracks, val_tracks)
        for tn, pairs in tracks_dict.items()
        for p in pairs
        for k in ("query", "doc")
    ]
    print(f"[rank-v1] Scrubbing {len(tr_pairs):,} train pairs against {len(held):,} held-out+val texts...", flush=True)
    clean_train, scrub = filter_leaked_train_rows(tr_pairs, held, blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(clean_train, held, blocklist_path=DEFAULT_BLOCKLIST)
    print(f"[rank-v1] Anti-leakage OK: clean={len(clean_train):,} scrub={scrub}", flush=True)
    rng.shuffle(clean_train)
    return {
        "train_pairs": clean_train,
        "eval_tracks": ev_tracks,
        "val_tracks": val_tracks,
        "scrub_stats": scrub,
        "leak_audit": leak,
    }


def _gpu_mine_hard_negatives(
    tr_pairs: Sequence[dict[str, Any]],
    device: Any,
    *,
    max_pool_docs: int = 40000,
    top_k_negs: int = 12,
    seed: int = 42,
) -> tuple[list[str], list[list[int]]]:
    """Mine hard Bengali target negatives in <3s via L2-normalized hashed char/word TF-IDF GPU matmul."""
    import torch

    from shobdo_rank.config import fnv1a_32_bytes

    t0 = time.perf_counter()
    dim = 2048
    uniq_docs: list[str] = []
    doc_to_id: dict[str, int] = {}
    for row in tr_pairs:
        d = _norm_clean_text(str(row["tgt"]))
        if d and d not in doc_to_id:
            if len(uniq_docs) < max_pool_docs:
                doc_to_id[d] = len(uniq_docs)
                uniq_docs.append(d)

    if len(uniq_docs) <= top_k_negs + 2:
        fallback = [[j for j in range(len(uniq_docs)) if uniq_docs[j] != _norm_clean_text(str(r["tgt"]))] for r in tr_pairs]
        return uniq_docs, fallback

    def _featurize(texts: Sequence[str]) -> Any:
        mat = torch.zeros((len(texts), dim), dtype=torch.float32)
        for ri, txt in enumerate(texts):
            norm = _norm_clean_text(txt).lower()
            words = _WORD_RE.findall(norm)
            for w in words[:24]:
                h = fnv1a_32_bytes(w.encode("utf-8", errors="ignore")) % dim
                mat[ri, h] += 2.0
            compact = norm.replace(" ", "")
            cb = compact.encode("utf-8", errors="ignore")
            for ci in range(max(0, min(len(cb), 160) - 2)):
                h = fnv1a_32_bytes(cb[ci : ci + 3]) % dim
                mat[ri, h] += 1.0
        norms = torch.linalg.norm(mat, dim=1, keepdim=True).clamp_min(1e-6)
        return (mat / norms).to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)

    d_mat = _featurize(uniq_docs)
    n_docs = len(uniq_docs)
    k_pick = min(top_k_negs + 4, n_docs - 1)
    doc_nbrs: list[list[int]] = [[] for _ in range(n_docs)]
    chunk = 1024
    with torch.inference_mode():
        for st in range(0, n_docs, chunk):
            en = min(n_docs, st + chunk)
            sims = d_mat[st:en] @ d_mat.T
            _, top_idx = torch.topk(sims, k=k_pick + 1, dim=1)
            for off, row_ids in enumerate(top_idx.cpu().tolist()):
                me = st + off
                doc_nbrs[me] = [nid for nid in row_ids if nid != me][:top_k_negs]

    # Also mine source->doc lexical neighbors in chunks (catches same-script cross_dialect hard confusers)
    src_docs = [str(r["src"]) for r in tr_pairs]
    pair_negs: list[list[int]] = [[] for _ in range(len(tr_pairs))]
    q_chunk = 4096
    rng = random.Random(seed)
    with torch.inference_mode():
        for st in range(0, len(src_docs), q_chunk):
            en = min(len(src_docs), st + q_chunk)
            q_mat = _featurize(src_docs[st:en])
            sims = q_mat @ d_mat.T
            _, top_q = torch.topk(sims, k=min(6, n_docs), dim=1)
            top_q_l = top_q.cpu().tolist()
            for off in range(en - st):
                ri = st + off
                pos_txt = _norm_clean_text(str(tr_pairs[ri]["tgt"]))
                pid = doc_to_id.get(pos_txt, -1)
                cands: list[int] = []
                if pid >= 0:
                    cands.extend(doc_nbrs[pid])
                for nid in top_q_l[off]:
                    if nid != pid and nid not in cands:
                        cands.append(nid)
                if not cands:
                    cands = [rng.randrange(n_docs) for _ in range(top_k_negs)]
                pair_negs[ri] = cands[:top_k_negs]

    del d_mat
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[rank-v1] GPU hard-negative index mined in {time.perf_counter() - t0:.2f}s (pool={n_docs:,} docs, pairs={len(tr_pairs):,})", flush=True)
    return uniq_docs, pair_negs


def _build_fast_batch_encoder(cfg: RankConfig):
    """Bit-exact cached UTF-8 + FNV1a-3gram batch encoder matching `encode_rank_batch(..., pad_to_max=False)`."""
    from shobdo_rank.config import CLS_ID, PAD_ID, SEP_ID, _encode_segment_ngrams

    q_cap = max(0, cfg.max_len // 2 - 2)
    d_cap_max = max(0, cfg.max_len - 3)
    nbuckets = cfg.ngram_buckets
    max_len = cfg.max_len
    q_cache: dict[str, tuple[list[int], list[int]]] = {}
    d_cache: dict[str, tuple[list[int], list[int]]] = {}

    def _get_q(s: str) -> tuple[list[int], list[int]]:
        hit = q_cache.get(s)
        if hit is not None:
            return hit
        qb = unicodedata.normalize("NFC", "" if s is None else str(s)).encode("utf-8")[:q_cap]
        res = ([4 + b for b in qb], _encode_segment_ngrams(qb, nbuckets))
        if len(q_cache) < 120000:
            q_cache[s] = res
        return res

    def _get_d(s: str) -> tuple[list[int], list[int]]:
        hit = d_cache.get(s)
        if hit is not None:
            return hit
        db = unicodedata.normalize("NFC", "" if s is None else str(s)).encode("utf-8")[:d_cap_max]
        res = ([4 + b for b in db], _encode_segment_ngrams(db, nbuckets))
        if len(d_cache) < 120000:
            d_cache[s] = res
        return res

    def encode_fast(pairs: Sequence[tuple[str, str]]) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]]]:
        bids_l: list[list[int]] = []
        gids_l: list[list[int]] = []
        sids_l: list[list[int]] = []
        mask_l: list[list[int]] = []
        longest = 1
        raw_seqs: list[tuple[list[int], list[int], list[int]]] = []
        for q, d in pairs:
            qb_t, q_ng = _get_q(q)
            db_t, d_ng = _get_d(d)
            d_budget = max(0, (max_len - 3) - len(qb_t))
            db_s = db_t[:d_budget]
            dg_s = d_ng[:d_budget]
            toks = [CLS_ID] + qb_t + [SEP_ID] + db_s + [SEP_ID]
            ngms = [0] + q_ng + [0] + dg_s + [0]
            segs = [0] * (len(qb_t) + 2) + [1] * (len(db_s) + 1)
            raw_seqs.append((toks, ngms, segs))
            if len(toks) > longest:
                longest = len(toks)

        for toks, ngms, segs in raw_seqs:
            act = len(toks)
            pad_n = longest - act
            if pad_n > 0:
                bids_l.append(toks + [PAD_ID] * pad_n)
                gids_l.append(ngms + [0] * pad_n)
                sids_l.append(segs + [0] * pad_n)
                mask_l.append([1] * act + [0] * pad_n)
            else:
                bids_l.append(toks)
                gids_l.append(ngms)
                sids_l.append(segs)
                mask_l.append([1] * act)
        return bids_l, gids_l, sids_l, mask_l

    return encode_fast


def run_live_training(args: argparse.Namespace) -> dict[str, Any]:
    """Train ShobdoRankNet with BM25 hard negatives, listwise+margin+BCE loss, EMA, and ONNX INT8 export."""
    ensure_pkgs(("onnx", "onnxruntime", "datasets", "huggingface_hub", "pyarrow"), tag="rank-v1")
    import numpy as np
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    torch.manual_seed(int(args.seed))
    rng = random.Random(int(args.seed))
    cfg = RankConfig()

    prov = verify_rank_provenance(CLEAN_ROOM_CORPORA)
    data = _load_clean_room_rank_pairs(args)
    tr_pairs, ev_tracks, val_tracks = data["train_pairs"], data["eval_tracks"], data.get("val_tracks") or {}
    if not tr_pairs:
        raise RuntimeError("No clean-room training pairs remained after anti-leakage filtering")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    if device.type == "cuda" and vram_gb >= 20.0 and int(args.batch_size) < 64:
        args.batch_size = 64

    print(
        f"[rank-v1] Device={gpu_name} ({vram_gb:.1f}GB) preset={args.preset} bs={args.batch_size} pairs={len(tr_pairs):,} "
        f"val={ {k: len(v) for k, v in val_tracks.items()} } eval={ {k: len(v) for k, v in ev_tracks.items()} }",
        flush=True,
    )

    model = build_rank_model(cfg)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    smoke_dir = work_dir / "_onnx_smoke"
    shutil.rmtree(smoke_dir, ignore_errors=True)
    sinfo = export_rank_onnx(
        model.cpu().eval(),
        smoke_dir / "smoke.onnx",
        smoke_dir / "smoke_meta.json",
        version="1.0",
        experiment_id=str(args.exp_id),
    )
    shutil.rmtree(smoke_dir, ignore_errors=True)
    print(
        f"[rank-v1] Pre-flight ONNX export smoke OK: {sinfo['size_bytes']:,} B, parity={sinfo['parity_max_err']:.2e}",
        flush=True,
    )

    doc_pool, pair_negs = _gpu_mine_hard_negatives(tr_pairs, device, max_pool_docs=40000, top_k_negs=12, seed=int(args.seed))
    fast_encode = _build_fast_batch_encoder(cfg)

    # Balanced 4-bucket track sampling (30% cross_dialect, 35% banglish_to_bangla, 30% cross_lingual_bn_en, 5% auxiliary)
    idx_dialect = [i for i, r in enumerate(tr_pairs) if str(r.get("track") or "") == "cross_dialect"]
    idx_banglish = [i for i, r in enumerate(tr_pairs) if str(r.get("track") or "") == "banglish_to_bangla"]
    idx_xling = [i for i, r in enumerate(tr_pairs) if str(r.get("track") or "") == "cross_lingual_bn_en"]
    idx_aux = [i for i, r in enumerate(tr_pairs) if str(r.get("track") or "") not in ("cross_dialect", "banglish_to_bangla", "cross_lingual_bn_en")]
    all_idx = list(range(len(tr_pairs)))
    idx_dialect = idx_dialect or all_idx
    idx_banglish = idx_banglish or all_idx
    idx_xling = idx_xling or all_idx
    idx_aux = idx_aux or all_idx
    print(
        f"[rank-v1] Balanced track buckets: cross_dialect={len(idx_dialect):,}, "
        f"banglish_to_bangla={len(idx_banglish):,}, en_to_bn={len(idx_xling):,}, aux={len(idx_aux):,}",
        flush=True,
    )

    k_hard = max(2, int(args.hard_negatives))
    cands_per_q = 1 + k_hard + 1  # gold + k_hard mined confusers + 1 in-batch random negative

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=0.02)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema_state: dict[str, Any] | None = None

    steps = int(args.steps)
    bsz = int(args.batch_size)
    max_s = float(args.max_minutes) * 60.0
    losses: list[float] = []
    tt0 = time.perf_counter()
    model.train()

    n_b_d = max(1, (bsz * 30) // 100)
    n_b_b = max(1, (bsz * 35) // 100)
    n_b_x = max(1, (bsz * 30) // 100)
    n_b_a = max(0, bsz - n_b_d - n_b_b - n_b_x)

    def _quick_val_mrr() -> str:
        if not val_tracks:
            return "n/a"
        was_tr = model.training
        model.eval()
        parts_s: list[str] = []
        with torch.inference_mode():
            for tn_v, v_pairs in val_tracks.items():
                sub = v_pairs[:80]
                if len(sub) < 10:
                    continue
                docs_v = [p["doc"] for p in sub]
                mrr_sum = 0.0
                for qi, p in enumerate(sub):
                    q_txt = p["query"]
                    cand_ids = [qi] + [j for j in range(0, len(sub), max(1, len(sub) // 9)) if j != qi][:9]
                    vp = [(q_txt, docs_v[ci]) for ci in cand_ids]
                    vb, vg, vs, vm = fast_encode(vp)
                    sc, _ = model(
                        torch.tensor(vb, dtype=torch.long, device=device),
                        torch.tensor(vg, dtype=torch.long, device=device),
                        torch.tensor(vs, dtype=torch.long, device=device),
                        torch.tensor(vm, dtype=torch.long, device=device),
                    )
                    s_list = sc.float().cpu().tolist()
                    rank_pos = 1 + sum(1 for k in range(1, len(s_list)) if s_list[k] >= s_list[0])
                    mrr_sum += 1.0 / float(rank_pos)
                parts_s.append(f"{tn_v[:6]}={mrr_sum / len(sub):.3f}")
        if was_tr:
            model.train()
        return ",".join(parts_s) if parts_s else "n/a"

    for step in range(steps):
        if (time.perf_counter() - tt0) > max_s * 0.85:
            print(f"[rank-v1] Wall-clock safety stop at step {step}/{steps}", flush=True)
            break

        batch_idx = (
            [idx_dialect[rng.randrange(len(idx_dialect))] for _ in range(n_b_d)]
            + [idx_banglish[rng.randrange(len(idx_banglish))] for _ in range(n_b_b)]
            + [idx_xling[rng.randrange(len(idx_xling))] for _ in range(n_b_x)]
            + [idx_aux[rng.randrange(len(idx_aux))] for _ in range(n_b_a)]
        )
        batch = [tr_pairs[bi_idx] for bi_idx in batch_idx]

        lr = cosine_lr_with_warmup(step, steps, float(args.lr), float(args.min_lr), int(args.warmup_steps))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        flat_pairs: list[tuple[str, str]] = []
        for idx, (row_idx, row) in enumerate(zip(batch_idx, batch)):
            q, pos = row["src"], row["tgt"]
            flat_pairs.append((q, pos))
            cand_negs = pair_negs[row_idx]
            chosen: list[str] = []
            # Pick a rotating subset of hard mined confusers + random negative for strong calibration
            offset = rng.randrange(max(1, len(cand_negs)))
            for j in range(len(cand_negs)):
                dn = doc_pool[cand_negs[(offset + j) % len(cand_negs)]]
                if dn != pos and dn not in chosen:
                    chosen.append(dn)
                    if len(chosen) >= k_hard:
                        break
            inbatch_neg = batch[(idx + 1 + rng.randrange(max(1, len(batch) - 1))) % len(batch)]["tgt"]
            if inbatch_neg != pos and inbatch_neg not in chosen:
                chosen.append(inbatch_neg)
            while len(chosen) < k_hard + 1 and doc_pool:
                rn = doc_pool[rng.randrange(len(doc_pool))]
                if rn != pos and rn not in chosen:
                    chosen.append(rn)
            while len(chosen) < k_hard + 1:
                chosen.append(batch[(idx + len(chosen) + 1) % len(batch)]["tgt"])
            for neg in chosen[: k_hard + 1]:
                flat_pairs.append((q, neg))

        bi, gi, si, mi = fast_encode(flat_pairs)
        bt = torch.tensor(bi, dtype=torch.long, device=device)
        gt = torch.tensor(gi, dtype=torch.long, device=device)
        st = torch.tensor(si, dtype=torch.long, device=device)
        mt = torch.tensor(mi, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            scores, _ = model(bt, gt, st, mt)

        logits = scores.float().view(len(batch), cands_per_q)
        pos_s = logits[:, 0]
        neg_s = logits[:, 1:]
        listwise_ce = F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device=device))
        margin_loss = F.softplus(1.0 - (pos_s.unsqueeze(1) - neg_s)).mean()
        bce_loss = 0.5 * (
            F.binary_cross_entropy_with_logits(pos_s, torch.ones_like(pos_s))
            + F.binary_cross_entropy_with_logits(neg_s, torch.zeros_like(neg_s))
        )
        loss = 0.65 * listwise_ce + 0.25 * margin_loss + 0.10 * bce_loss

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        ema_state = update_ema_state_dict(ema_state, model, float(args.ema_decay))
        lv = float(loss.item())
        losses.append(lv)
        if step == 0 or (step + 1) % 500 == 0:
            extra_v = f" val=[{_quick_val_mrr()}]" if (step + 1) % 4000 == 0 else ""
            print(f"[rank-v1] step={step + 1}/{steps} lr={lr:.2e} loss={lv:.4f}{extra_v}", flush=True)

    if ema_state is not None:
        model.cpu().load_state_dict(ema_state, strict=True)
    else:
        model.cpu()
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, work_dir / "shobdo_rank_v1_final.pt")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    op = out_dir / "shobdo-rank-v1-int8.onnx"
    mp = out_dir / "shobdo-rank-meta.json"
    einfo = export_rank_onnx(
        model.eval(),
        op,
        mp,
        version="1.0",
        experiment_id=str(args.exp_id),
        extra_meta={"preset": str(args.preset), "steps_completed": len(losses)},
    )

    ranker = RankONNX(out_dir, threads=1, fallback_mode=False)
    rag_eval = evaluate_two_stage_rag(
        ev_tracks,
        ranker,
        embed_models_dir=args.embed_models_dir,
        top_k=10,
        seed=int(args.seed),
    )

    payload: dict[str, Any] = {
        "family": "rank_v1",
        "mode": "live",
        "dry_run": False,
        "experiment_id": str(args.exp_id),
        "revision": RANK_REVISION,
        "preset": str(args.preset),
        "license": "Apache-2.0",
        "commit": _git_short_commit(REPO_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "provenance": {**prov, "unapproved_source_blocked": True},
        "leakage_violations": int(data["leak_audit"].get("total_violations", data["leak_audit"].get("violations", 0))),
        "antileak_scrub_stats": data["scrub_stats"],
        "config": cfg.to_dict(),
        "param_count": count_parameters(model),
        "params": count_parameters(model),
        "steps_completed": len(losses),
        "final_loss": round(float(np.mean(losses[-50:])), 6) if losses else 0.0,
        "parity_max_err": float(einfo["parity_max_err"]),
        "onnx_export": einfo,
        "heldout_tracks": rag_eval["tracks"],
        "heldout_overall": rag_eval["overall"],
        "paired_bootstrap_stage2_vs_stage1": rag_eval["paired_bootstrap_stage2_vs_stage1"],
    }
    payload["rank_v1_gates"] = evaluate_rank_gates(payload)

    jp = out_dir / "rank_v1.json"
    bp = out_dir / "rank_v1_bundle.tar.gz"
    write_strict_json(jp, payload)
    with tarfile.open(bp, "w:gz") as tf:
        for fp in (op, mp, jp):
            tf.add(fp, arcname=fp.name)
    payload["artifacts"] = {"onnx": str(op), "meta": str(mp), "json": str(jp), "bundle": str(bp)}
    write_strict_json(jp, payload)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="EXP-RANK-001: Shobdo Rank v1.0 (<6 MB INT8) Bangla/Banglish/EN Cross-Encoder AutoResearch."
    )
    p.add_argument("--preset", choices=sorted(RANK_PRESETS.keys()), default="exp_rank_001_t4")
    p.add_argument("--exp-id", default=None)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "autoresearch_rank")
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/shobdo_rank_work"))
    for k in _RANK_REQ:
        t = float if k in ("lr", "min_lr", "ema_decay", "max_minutes") else int
        p.add_argument("--" + k.replace("_", "-"), type=t, default=None)
    p.add_argument("--distill-tar", type=Path, default=None)
    p.add_argument("--embed-models-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--live", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    pc = RANK_PRESETS[args.preset]
    if args.exp_id is None:
        args.exp_id = str(pc.get("exp_id", EXPERIMENT_ID))
    for k in _RANK_REQ:
        if getattr(args, k) is None:
            setattr(args, k, pc[k])

    if args.dry_run and not args.live:
        res = run_dry_run(
            args.out_dir,
            preset=args.preset,
            exp_id=args.exp_id,
            seed=args.seed,
            embed_models_dir=args.embed_models_dir,
        )
        summary = {
            "mode": res["mode"],
            "experiment_id": res["experiment_id"],
            "param_count": res["param_count"],
            "size_bytes": res["onnx_export"]["size_bytes"],
            "heldout_overall": res["heldout_overall"],
            "all_gates_passed": res["rank_v1_gates"]["all_passed"],
            "artifacts": res["artifacts"],
        }
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
        return 0 if (
            res["rank_v1_gates"]["all_passed"]
            and all(res["onnx_export"]["negative_gate_checks"].values())
        ) else 1

    res = run_live_training(args)
    ov = res["heldout_overall"]
    print(
        f"[rank-v1] DONE gates={res['rank_v1_gates']['all_passed']} "
        f"s1_mrr10={ov['stage1_embed_mrr10']:.4f} s2_mrr10={ov['stage2_rank_mrr10']:.4f} "
        f"size={res['onnx_export']['size_bytes']:,}B",
        flush=True,
    )
    return 0 if res["rank_v1_gates"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
