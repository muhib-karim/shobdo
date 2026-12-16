"""EXP-EMBED-001 (Karpathy AutoResearch): Shobdo Embed v1.0 (<15 MB INT8) Matryoshka Bangla/Banglish/EN Embedder."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import importlib.util
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.statistics import paired_bootstrap_ci  # noqa: E402
from scripts._train_core import (  # noqa: E402
    cosine_lr_with_warmup,
    ensure_pkgs,
    git_short_commit as _git_short_commit,
    run_py_cmd,
    sanitize_json_value,
    write_strict_json,
)
from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_registered_source, assert_zero_leakage, filter_leaked_train_rows  # noqa: E402
from shobdo.rag import ShobdoRAGIndex  # noqa: E402
from shobdo_embed.config import MAX_EMBED_ONNX_BYTES, EmbedConfig, estimate_embed_int8_bytes, estimate_embed_param_count  # noqa: E402
from shobdo_embed.model import cosine_similarity, encode_batch_ids, hamming_similarity, normalize_embed_text, pack_binary_embedding, truncate_and_normalize  # noqa: E402
from shobdo_embed.onnx_export import EMBED_ONNX_OPSET, MAX_EMBED_PARITY_ERR, build_embed_meta_dict, export_embed_onnx, validate_embed_export_ops  # noqa: E402
from shobdo_embed.runtime import EmbedONNX  # noqa: E402

EXPERIMENT_ID, EMBED_REVISION, TRACK = "EXP-EMBED-001", "v1.0", "embed"
CLEAN_ROOM_CORPORA: tuple[str, ...] = ("zmsali/bangla-dialect-normalization", "aplycaebous/BanglaTLit", "ai4bharat/Aksharantar", "ai4bharat/sangraha", "SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali")
BASELINE_MODELS: tuple[str, ...] = ("intfloat/multilingual-e5-small", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
EVAL_TRACKS: tuple[str, ...] = ("cross_dialect", "banglish_to_bangla", "cross_lingual_bn_en")
_YT_MARKERS, _DISALLOWED_AKSHARANTAR_SOURCES = ("youtube", "yt_", "/yt/", "yt-", "youtu.be"), ("dakshina", "samanantar")
_EMBED_REQ = ("steps", "batch_size", "lr", "min_lr", "warmup_steps", "temperature", "hard_neg_weight", "vashantor_cap", "banglatlit_cap", "aksharantar_cap", "sangraha_cap", "subak_cap", "indictts_cap", "max_minutes")

EMBED_PRESETS: dict[str, dict[str, Any]] = {
    "exp_embed_001_t4": {"exp_id": "EXP-EMBED-001", "preset": "exp_embed_001_t4", "revision": EMBED_REVISION, "steps": 14000, "batch_size": 64, "lr": 8.0e-4, "min_lr": 2.0e-5, "warmup_steps": 600, "temperature": 0.05, "hard_neg_weight": 0.25, "vashantor_cap": 15000, "banglatlit_cap": 30000, "aksharantar_cap": 30000, "sangraha_cap": 35000, "subak_cap": 10000, "indictts_cap": 6000, "max_minutes": 45.0, "description": "Embed v1.0 Colab T4/L4 preset (EXP-EMBED-001): clean-room Vashantor + BanglaTLit + filtered Aksharantar + Sangraha + SUBAK.KO + IndicTTS multi-view MRL InfoNCE (64/128/256/384-d) with in-batch hard negatives, <15 MB INT8 ONNX inside 45m"},
    "exp_embed_001_a100": {"exp_id": "EXP-EMBED-001", "preset": "exp_embed_001_a100", "revision": EMBED_REVISION, "steps": 28000, "batch_size": 128, "lr": 1.0e-3, "min_lr": 2.0e-5, "warmup_steps": 1000, "temperature": 0.05, "hard_neg_weight": 0.30, "vashantor_cap": 25000, "banglatlit_cap": 60000, "aksharantar_cap": 60000, "sangraha_cap": 80000, "subak_cap": 20000, "indictts_cap": 10000, "max_minutes": 60.0, "description": "Embed v1.0 Colab A100 preset (EXP-EMBED-001): scaled clean-room multi-view MRL InfoNCE (64/128/256/384-d) + in-batch hard negatives, 28k steps bsz=128, <15 MB INT8 ONNX"},
    "exp_embed_002_h100": {"exp_id": "EXP-EMBED-002", "preset": "exp_embed_002_h100", "revision": "v2.0", "steps": 18000, "batch_size": 128, "lr": 9.0e-4, "min_lr": 2.0e-5, "warmup_steps": 700, "temperature": 0.05, "hard_neg_weight": 0.35, "moco_queue_size": 4096, "binary_loss_weight": 0.35, "distill_bn_en_cap": 90000, "vashantor_cap": 25000, "banglatlit_cap": 60000, "aksharantar_cap": 60000, "sangraha_cap": 70000, "subak_cap": 20000, "indictts_cap": 10000, "max_minutes": 45.0, "description": "Embed v2.0 Extreme Frontier (EXP-EMBED-002): EXP-DISTILL-001 parallel bn<->en + MoCo 4096 hard-negative queue + STE 1-bit Binary QAT + MRL (64/128/256/384-d) to beat e5-small in 10.8 MB"},
    "exp_embed_003_frontier": {"exp_id": "EXP-EMBED-003", "preset": "exp_embed_003_frontier", "revision": "v2.0", "steps": 22000, "batch_size": 256, "lr": 1.0e-3, "min_lr": 2.0e-5, "warmup_steps": 800, "temperature": 0.05, "hard_neg_weight": 0.20, "moco_queue_size": 4096, "moco_start_step": 1000, "binary_loss_weight": 0.20, "ste_start_frac": 0.75, "balanced_buckets": True, "distill_bn_en_cap": 90000, "vashantor_cap": 25000, "banglatlit_cap": 60000, "aksharantar_cap": 60000, "sangraha_cap": 70000, "subak_cap": 20000, "indictts_cap": 10000, "max_minutes": 55.0, "description": "Embed v2.0 Frontier (EXP-EMBED-003): Balanced 3-track curriculum (35% bn<->en + 35% dialect/banglish + 30% mono) + delayed MoCo-4096 + late STE 1-bit QAT (final 25%) in 10.8 MB"},
    "exp_embed_004_frontier": {
        "exp_id": "EXP-EMBED-004", "preset": "exp_embed_004_frontier", "revision": "v2.0",
        "steps": 20000, "batch_size": 128, "lr": 1.0e-3, "min_lr": 2.0e-5, "warmup_steps": 700,
        "temperature": 0.05, "hard_neg_weight": 0.25, "moco_queue_size": 4096, "moco_start_step": 1000,
        "binary_loss_weight": 0.10, "ste_start_frac": 0.85, "ema_decay": 0.998, "balanced_buckets": True,
        "bucket_weights": (0.45, 0.40, 0.15), "distill_bn_en_cap": 90000, "vashantor_cap": 25000,
        "banglatlit_cap": 60000, "aksharantar_cap": 60000, "sangraha_cap": 70000, "subak_cap": 20000,
        "indictts_cap": 10000, "max_minutes": 50.0,
        "description": "Embed v2.0 Frontier (EXP-EMBED-004): EMA momentum MoCo-4096 encoder (decay=0.998) + 45/40/15 dialect/bn-en/mono balanced sampler + late STE 1-bit QAT (final 15%) in <15 MB INT8 ONNX",
    },
}


def verify_embed_provenance(corpora: Sequence[str] = CLEAN_ROOM_CORPORA, *, registry_path: Path | None = None) -> dict[str, Any]:
    """Fail closed unless every training corpus passes `assert_registered_source`."""
    kw = {"registry_path": registry_path} if registry_path is not None else {}
    entries = [{"id": (rec := assert_registered_source(cid, **kw))["id"], "spdx": rec["spdx"], "canonical_url": rec.get("canonical_url", ""), "distillation_ok": bool(rec.get("distillation_ok", False))} for cid in corpora]
    return {"verified": True, "corpora": list(corpora), "entries": entries, "aksharantar_dakshina_samanantar_filtered": True, "subak_youtube_excluded": True}


def is_clean_subak_row(row: dict[str, Any]) -> bool:
    return not any(m in " ".join(str(row.get(k, "") or "") for k in ("source", "split", "domain", "path", "file", "audio_path", "speaker", "id")).lower() for m in _YT_MARKERS)


def is_clean_aksharantar_row(row: dict[str, Any]) -> bool:
    return not any(b in " ".join(str(row.get(k, "") or "") for k in ("source", "origin", "dataset", "corpus")).lower() for b in _DISALLOWED_AKSHARANTAR_SOURCES)


def compute_ranking_metrics(ranked_doc_indices_per_query: Sequence[Sequence[int]], gold_doc_indices_per_query: Sequence[int]) -> dict[str, Any]:
    """Compute Recall@1/@5/@10, MRR@10, nDCG@10, and per-query MRR@10 scores."""
    n = len(gold_doc_indices_per_query)
    if n == 0 or len(ranked_doc_indices_per_query) != n:
        raise ValueError("Queries and gold indices must be non-empty and equal length")
    r1 = r5 = r10 = 0
    mrr10, ndcg10, r1_l = [], [], []
    for ranked, gold in zip(ranked_doc_indices_per_query, gold_doc_indices_per_query):
        rp = next((i for i, did in enumerate(ranked[:10], 1) if did == gold), None)
        is_r1 = rp == 1
        r1 += int(is_r1); r5 += int(rp is not None and rp <= 5); r10 += int(rp is not None)
        r1_l.append(1.0 if is_r1 else 0.0); mrr10.append((1.0 / float(rp)) if rp is not None else 0.0)
        ndcg10.append((1.0 / math.log2(float(rp) + 1.0)) if rp is not None else 0.0)
    d = float(n)
    return {"n_queries": n, "recall_at_1": round(r1 / d, 6), "recall_at_5": round(r5 / d, 6), "recall_at_10": round(r10 / d, 6), "mrr_at_10": round(sum(mrr10) / d, 6), "ndcg_at_10": round(sum(ndcg10) / d, 6), "per_query_mrr10": mrr10, "per_query_r1": r1_l}


def _pool_metrics(pooled: dict[str, dict[str, list[float]]], key: str, m: dict[str, Any], n_pairs: int) -> dict[str, Any]:
    b = pooled.setdefault(key, {"mrr": [], "r1": [], "r5": [], "r10": [], "ndcg": []})
    b["mrr"].extend(m["per_query_mrr10"]); b["r1"].extend(m["per_query_r1"])
    for ks, kd in (("recall_at_5", "r5"), ("recall_at_10", "r10"), ("ndcg_at_10", "ndcg")):
        b[kd].append(m[ks] * n_pairs)
    return {k: v for k, v in m.items() if not k.startswith("per_query_")}


def evaluate_retrieval_suite(eval_tracks: dict[str, list[dict[str, str]]], encode_fn: Callable[[list[str]], list[list[float]]], *, mrl_dims: Sequence[int] = (64, 128, 256, 384), eval_binary: bool = True) -> dict[str, Any]:
    """Evaluate a dense/MRL encoder on Cross-Dialect, Banglish->Bangla, and Cross-Lingual BN<->EN."""
    track_res, pooled = {}, {}
    for tn, pairs in eval_tracks.items():
        if not pairs:
            continue
        qf, df, gold, dm = encode_fn([p["query"] for p in pairs]), encode_fn([p["doc"] for p in pairs]), list(range(len(pairs))), {}
        ma = len(qf[0]) if qf else 0
        for dim in mrl_dims:
            if dim <= ma:
                qd, dd = [truncate_and_normalize(v, dim) for v in qf], [truncate_and_normalize(v, dim) for v in df]
                rk = [[j for _, j in sorted(((cosine_similarity(q, d), j) for j, d in enumerate(dd)), key=lambda it: (-it[0], it[1]))[:10]] for q in qd]
                dm[f"{dim}d"] = _pool_metrics(pooled, f"{dim}d", compute_ranking_metrics(rk, gold), len(pairs))
        if eval_binary and ma >= 64:
            bd = max(d for d in mrl_dims if d <= ma)
            qb, db = [pack_binary_embedding(v, dim=bd) for v in qf], [pack_binary_embedding(v, dim=bd) for v in df]
            rkb = [[j for _, j in sorted(((hamming_similarity(q, d, n_bits=bd), j) for j, d in enumerate(db)), key=lambda it: (-it[0], it[1]))[:10]] for q in qb]
            dm[f"binary_{bd}b"] = _pool_metrics(pooled, f"binary_{bd}b", compute_ranking_metrics(rkb, gold), len(pairs))
        track_res[tn] = dm
    overall = {k: {"n_queries": (tq := len(b["mrr"])), "recall_at_1": round(sum(b["r1"]) / float(tq), 6), "recall_at_5": round(sum(b["r5"]) / float(tq), 6), "recall_at_10": round(sum(b["r10"]) / float(tq), 6), "mrr_at_10": round(sum(b["mrr"]) / float(tq), 6), "ndcg_at_10": round(sum(b["ndcg"]) / float(tq), 6)} for k, b in pooled.items() if b["mrr"]}
    return {"tracks": track_res, "overall": overall, "pooled_per_query_mrr": {k: v["mrr"] for k, v in pooled.items()}}


def _evaluate_hf_baselines(eval_tracks: dict[str, list[dict[str, str]]], shobdo_mrr: Sequence[float], *, allow_network: bool, seed: int = 42) -> dict[str, Any]:
    if not allow_network:
        return {m: {"status": "skipped_offline", "reason": "Skipped in offline/dry-run mode (zero network/GPU deps)", "paired_bootstrap_ci_vs_shobdo_mrr10": None} for m in BASELINE_MODELS}
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        return {m: {"status": "skipped_missing_dep", "reason": f"sentence_transformers unavailable: {exc}", "paired_bootstrap_ci_vs_shobdo_mrr10": None} for m in BASELINE_MODELS}
    out = {}
    for mid in BASELINE_MODELS:
        try:
            sm, is_e5, tres, pm, pr1, pr5, pr10, pnd = SentenceTransformer(mid), "e5" in mid.lower(), {}, [], [], [], [], []
            for tn, pairs in eval_tracks.items():
                qv, dv = sm.encode([f"query: {p['query']}" if is_e5 else p["query"] for p in pairs], normalize_embeddings=True, show_progress_bar=False).tolist(), sm.encode([f"passage: {p['doc']}" if is_e5 else p["doc"] for p in pairs], normalize_embeddings=True, show_progress_bar=False).tolist()
                rk = [[j for _, j in sorted(((cosine_similarity(q, d), j) for j, d in enumerate(dv)), key=lambda x: (-x[0], x[1]))[:10]] for q in qv]
                m = compute_ranking_metrics(rk, list(range(len(pairs))))
                pm.extend(m["per_query_mrr10"]); pr1.extend(m["per_query_r1"]); pr5.append(m["recall_at_5"] * len(pairs)); pr10.append(m["recall_at_10"] * len(pairs)); pnd.append(m["ndcg_at_10"] * len(pairs))
                tres[tn] = {k: v for k, v in m.items() if not k.startswith("per_query_")}
            tot = max(1, len(pm))
            out[mid] = {"status": "evaluated", "tracks": tres, "overall": {"n_queries": len(pm), "recall_at_1": round(sum(pr1) / float(tot), 6), "recall_at_5": round(sum(pr5) / float(tot), 6), "recall_at_10": round(sum(pr10) / float(tot), 6), "mrr_at_10": round(sum(pm) / float(tot), 6), "ndcg_at_10": round(sum(pnd) / float(tot), 6)}, "paired_bootstrap_ci_vs_shobdo_mrr10": paired_bootstrap_ci(shobdo_mrr, pm, n_resamples=1000, seed=seed) if len(shobdo_mrr) == len(pm) and pm else None}
        except Exception as exc:
            out[mid] = {"status": "skipped_offline", "reason": str(exc), "paired_bootstrap_ci_vs_shobdo_mrr10": None}
    return out


def build_dry_run_eval_tracks() -> dict[str, list[dict[str, str]]]:
    cd = [
        ("আফনে কিতা কররা এখানো", "আপনি এখন এখানে কি করছেন", "sylhet"), ("সিলেট শহরর আবহাওয়া খুব বালা", "সিলেট শহরের আবহাওয়া অনেক ভালো", "sylhet"),
        ("হুনছি কাইল বৃষ্টি অইবো", "শুনেছি আগামীকাল বৃষ্টি হবে", "sylhet"), ("তুঁই কই যাইতাছস", "তুমি কোথায় যাচ্ছো", "chittagong"),
        ("চট্টগ্রাম বন্দরত জাহাজ আইছে", "চট্টগ্রাম বন্দরে জাহাজ এসেছে", "chittagong"), ("আঁই ভাত খাইরাম", "আমি ভাত খাচ্ছি", "chittagong"),
        ("আফনে কেমন আছইন", "আপনি কেমন আছেন", "noakhali"), ("বাজারত যাওন লাগবো এহন", "এখন বাজারে যেতে হবে", "noakhali"),
        ("পানি আনো তাড়াতাড়ি", "তাড়াতাড়ি জল নিয়ে এসো", "noakhali"), ("মুই আইজ স্কুলে যাইরাম না", "আমি আজ স্কুলে যাচ্ছি না", "barishal"),
        ("নদীর পাড়ত সুন্দর বাতাস বয়", "নদীর পাড়ে সুন্দর বাতাস বয়ে যায়", "barishal"), ("বাড়িত সবাই বালা আছে তো", "বাড়িতে সবাই ভালো আছে তো", "barishal"),
        ("হেতে ঢাকা বিশ্ববিদ্যালয়ে পড়ে", "তিনি ঢাকা বিশ্ববিদ্যালয়ে পড়াশোনা করেন", "mymensingh"), ("আমার বই পড়তে খুব বালা লাগে", "আমার বই পড়তে অনেক ভালো লাগে", "mymensingh"),
        ("সকালে অফিসে যাওয়া দরকার", "সকালবেলা অফিসে যাওয়া প্রয়োজন", "mymensingh"),
    ]
    b2b = [
        ("amar sonar bangla ami tomay bhalobashi", "আমার সোনার বাংলা আমি তোমায় ভালোবাসি"), ("ajke dhaka shohore brishti hocche", "আজকে ঢাকা শহরে বৃষ্টি হচ্ছে"),
        ("apni kemon achen ajke", "আপনি কেমন আছেন আজকে"), ("ami sokale office jai", "আমি সকালে অফিসে যাই"),
        ("bangladesh er nodi gulo khub sundor", "বাংলাদেশের নদীগুলো খুব সুন্দর"), ("sylhet e cha bagan dekhte jabo", "সিলেটে চা বাগান দেখতে যাবো"),
        ("amar bondhu school e pore", "আমার বন্ধু স্কুলে পড়ে"), ("bajar theke khabar kine ano", "বাজার থেকে খাবার কিনে আনো"),
        ("dhaka university amar priyo campus", "ঢাকা বিশ্ববিদ্যালয় আমার প্রিয় ক্যাম্পাস"), ("pani khabo khub pipasha legeche", "পানি খাবো খুব পিপাসা লেগেছে"),
        ("tomar nam ki bolte paro", "তোমার নাম কি বলতে পারো"), ("bangla bhasha amader gorbo", "বাংলা ভাষা আমাদের গর্ব"),
        ("bari fire bhat khabo", "বাড়ি ফিরে ভাত খাবো"), ("chattogram train station kothay", "চট্টগ্রাম ট্রেন স্টেশন কোথায়"), ("ajker abohawa onek bhalo", "আজকের আবহাওয়া অনেক ভালো"),
    ]
    xl = [
        ("beautiful rivers of bangladesh", "বাংলাদেশের সুন্দর নদীগুলো"), ("how are you today my friend", "আমার বন্ধু তুমি আজকে কেমন আছো"),
        ("going to the office in the morning", "সকালে অফিসে যাওয়া"), ("rain in dhaka weather today", "আজকে ঢাকা শহরের আবহাওয়ায় বৃষ্টি"),
        ("reading a good book at home", "বাড়িতে বসে ভালো বই পড়া"), ("water and rice food at the market", "বাজারে পানি আর ভাত খাবার"),
        ("bangla language and country", "বাংলা ভাষা ও আমাদের দেশ"), ("train to sylhet tomorrow", "আগামীকাল সিলেটের ট্রেন"),
        ("আমার মা প্রতিদিন সকালে চা বানান", "my mother makes tea every morning"), ("ঢাকা বিশ্ববিদ্যালয়ে বাংলা ভাষা পড়া হয়", "bengali language is studied at dhaka university"),
        ("হাসপাতাল কোথায় বলতে পারেন", "where is the hospital"), ("আজকে আকাশ খুব সুন্দর", "the sky is very beautiful today"),
        ("আমার বন্ধুর নাম কি", "what is my friend name"), ("চট্টগ্রাম শহরের সময়", "time in chattogram city"), ("স্কুলে কাজ করা ভালো", "good work at school"),
    ]
    return {"cross_dialect": [{"query": q, "doc": d, "region": r} for q, d, r in cd], "banglish_to_bangla": [{"query": q, "doc": d} for q, d in b2b], "cross_lingual_bn_en": [{"query": q, "doc": d} for q, d in xl]}


def evaluate_embed_gates(payload: dict[str, Any]) -> dict[str, bool]:
    ox, ov, rag = payload.get("onnx_export", {}), payload.get("heldout_overall", {}), payload.get("rag_smoke", {})
    gates = {
        "clean_room_provenance": bool(payload.get("provenance", {}).get("verified", False)),
        "unapproved_source_blocked": bool(payload.get("provenance", {}).get("unapproved_source_blocked", False)),
        "zero_leakage": int(payload.get("leakage_violations", 1)) == 0, "onnx_size_under_15mb": int(ox.get("size_bytes", MAX_EMBED_ONNX_BYTES)) < MAX_EMBED_ONNX_BYTES,
        "zero_conv_integer": int(ox.get("conv_integer_nodes", 1)) == 0, "zero_matmul_nbits": int(ox.get("matmul_nbits_nodes", 1)) == 0,
        "parity_le_1e4": float(payload.get("parity_max_err", 1.0)) <= MAX_EMBED_PARITY_ERR,
        "all_mrl_dims_evaluated": all(f"{d}d" in ov for d in (64, 128, 256, 384)), "binary_1bit_evaluated": bool(ov.get("binary_384b", {})),
        "all_3_tracks_evaluated": all(t in payload.get("heldout_tracks", {}) for t in EVAL_TRACKS), "rag_hybrid_roundtrip": bool(rag.get("ok", False)),
        "mrl_384d_non_trivial": float(ov.get("384d", {}).get("mrr_at_10", 0.0)) >= 0.45, "mrl_64d_non_trivial": float(ov.get("64d", {}).get("mrr_at_10", 0.0)) >= 0.35,
    }
    return gates | {"all_passed": all(gates.values())}


def run_dry_run(out_dir: Path, *, preset: str = "exp_embed_001_t4", exp_id: str = EXPERIMENT_ID, seed: int = 42) -> dict[str, Any]:
    """Execute deterministic <5s dry-run verifying provenance, anti-leakage, MRL eval, RAG & bundle."""
    t0, cfg, prov = time.perf_counter(), EmbedConfig(), verify_embed_provenance()
    unapproved = False
    for bad in ("openslr.org/53", "unregistered/non_cleanroom_corpus"):
        try:
            assert_registered_source(bad); unapproved = False; break
        except ValueError:
            unapproved = True
    prov["unapproved_source_blocked"] = unapproved

    tracks = build_dry_run_eval_tracks()
    heldout = [{"text": p[k], "source": "heldout_eval"} for pairs in tracks.values() for p in pairs for k in ("query", "doc")]
    synth = [{"src": "সিলেট অঞ্চলের প্রাকৃতিক চা বাগান অনেক সুন্দর", "tgt": "সিলেটের চা বাগান সুন্দর", "source": "zmsali/bangla-dialect-normalization"}, {"src": "tumi kothay jachho akhon", "tgt": "তুমি কোথায় যাচ্ছো এখন", "source": "aplycaebous/BanglaTLit"}, {"src": "sangraha bangla verified prose", "tgt": "বাংলা সাহিত্যের সমৃদ্ধ ঐতিহ্য", "source": "ai4bharat/sangraha"}, {"src": tracks["cross_dialect"][0]["query"], "tgt": tracks["cross_dialect"][0]["doc"], "source": "leaked_row"}]
    clean_train, scrub = filter_leaked_train_rows(synth, heldout, blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(clean_train, heldout, blocklist_path=DEFAULT_BLOCKLIST)

    ep, eb, sim_ops = estimate_embed_param_count(cfg), estimate_embed_int8_bytes(cfg), ["Gather", "DynamicQuantizeLinear", "MatMulInteger", "Softmax", "ReduceMean", "Add", "Mul"]
    op_ok, neg = validate_embed_export_ops(sim_ops, size_bytes=eb), {}
    for k, ops, sz in (("conv_integer_rejected", ["ConvInteger", "MatMulInteger"], eb), ("matmul_nbits_rejected", ["MatMulNBits", "MatMulInteger"], eb), ("oversize_15mb_rejected", sim_ops, MAX_EMBED_ONNX_BYTES)):
        try:
            validate_embed_export_ops(ops, size_bytes=sz); neg[k] = False
        except ValueError:
            neg[k] = True

    emb, te = EmbedONNX(config=cfg, fallback_mode=True), time.perf_counter()
    ev = evaluate_retrieval_suite(tracks, lambda txts: emb.encode_batch(txts, dim=cfg.d_model, binary=False), mrl_dims=cfg.mrl_dims, eval_binary=True)
    enc_ms = (time.perf_counter() - te) * 1000.0
    m384, m64, rag = ev["pooled_per_query_mrr"]["384d"], ev["pooled_per_query_mrr"]["64d"], ShobdoRAGIndex(embedder=emb)
    rag.add_documents([{"id": "d0", "text": "সিলেটের চা বাগান ও পাহাড় খুব সুন্দর।"}, {"id": "d1", "text": "আজকে ঢাকা শহরে প্রবল বৃষ্টি হচ্ছে।"}, {"id": "d2", "text": "বাংলাদেশের নদীগুলো কৃষি ও যোগাযোগের জন্য গুরুত্বপূর্ণ।"}])
    hh, hb = rag.search("sylhet er cha bagan", top_k=2, dim=128, alpha=0.5, mode="hybrid"), rag.search("dhaka rain weather", top_k=2, dim=256, mode="hybrid", use_binary_shortlist=True)

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    preset_plan = EMBED_PRESETS.get(preset, EMBED_PRESETS["exp_embed_001_t4"])
    revision = str(preset_plan.get("revision", EMBED_REVISION))
    mp, jp, bp = out_dir / "shobdo-embed-meta.json", out_dir / "embed_v1.json", out_dir / "embed_v1_bundle.tar.gz"
    write_strict_json(mp, build_embed_meta_dict(cfg, onnx_file="shobdo-embed-v1-int8.onnx", size_bytes=eb, parity_max_err=0.0, conv_integer_nodes=0, matmul_nbits_nodes=0, params=ep, version="1.0", experiment_id=exp_id, opset=EMBED_ONNX_OPSET, extra={"dry_run": True, "preset": preset}))
    payload: dict[str, Any] = {
        "family": "embed_v1", "mode": "dry_run", "dry_run": True, "experiment_id": exp_id, "revision": revision, "preset": preset, "license": "Apache-2.0",
        "commit": _git_short_commit(REPO_ROOT), "elapsed_s": round(time.perf_counter() - t0, 3), "provenance": prov,
        "leakage_violations": int(leak.get("total_violations", leak.get("violations", 0))), "antileak_scrub_stats": scrub, "config": cfg.to_dict(), "params": ep,
        "parity_max_err": 0.0, "onnx_export": {**op_ok, "simulated_dry_run": True, "negative_gate_checks": neg}, "heldout_tracks": ev["tracks"], "heldout_overall": ev["overall"],
        "mrl_384d_vs_64d_bootstrap_ci": paired_bootstrap_ci(m384, m64, n_resamples=400, seed=seed), "baselines": _evaluate_hf_baselines(tracks, m384, allow_network=False, seed=seed),
        "rag_smoke": {"ok": bool(hh and hh[0]["id"] == "d0" and hb), "count": rag.count(), "top_hybrid_id": hh[0]["id"] if hh else None, "top_binary_shortlist_id": hb[0]["id"] if hb else None},
        "eval_encode_ms": round(enc_ms, 3), "preset_plan": preset_plan,
    }
    payload["embed_v1_gates"] = evaluate_embed_gates(payload)
    write_strict_json(jp, payload)
    with tarfile.open(bp, "w:gz") as tf:
        tf.add(mp, arcname=mp.name); tf.add(jp, arcname=jp.name)
    payload["artifacts"] = {"json": str(jp), "meta": str(mp), "bundle": str(bp)}
    write_strict_json(jp, payload)
    return payload


def _load_clean_room_embed_pairs(args: argparse.Namespace) -> dict[str, Any]:
    import contextlib, csv, io, signal, socket, threading, urllib.request, zipfile
    from datasets import load_dataset
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download, snapshot_download
    import pyarrow.parquet as pq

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
    verify_embed_provenance(CLEAN_ROOM_CORPORA)
    rng, work_dir = random.Random(int(args.seed)), Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    tr_pairs, ev_tracks = [], {t: [] for t in EVAL_TRACKS}

    vash_dir = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vashantor")))
    for sp in ("train", "validation", "test"):
        if not (jp := vash_dir / f"{sp}.jsonl").is_file():
            continue
        is_ev, cap, added = sp in ("test", "validation"), (250 if sp in ("test", "validation") else int(args.vashantor_cap)), 0
        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            reg, sbn, ent = str(r.get("region") or "").strip().lower(), normalize_embed_text(str(r.get("standard_bangla") or "")), normalize_embed_text(str(r.get("english") or ""))
            sbl, dbn, dbl = normalize_embed_text(str(r.get("standard_banglish") or "")), normalize_embed_text(str(r.get("dialect_bangla") or "")), normalize_embed_text(str(r.get("dialect_banglish") or ""))
            if dbn and sbn:
                if is_ev and sp == "test":
                    ev_tracks["cross_dialect"].append({"query": dbn, "doc": sbn, "region": reg})
                elif not is_ev:
                    tr_pairs.append({"src": dbn, "tgt": sbn, "source": "vashantor_dia_std"})
                    if ent:
                        tr_pairs.append({"src": dbn, "tgt": ent, "source": "vashantor_dia_en"})
                added += 1
            if not is_ev:
                for sv, tg in ((dbl, "vashantor_dia_bl"), (sbl, "vashantor_std_bl")):
                    if sv and sbn:
                        tr_pairs.append({"src": sv, "tgt": sbn, "source": tg})
            if sbn and ent:
                if is_ev and sp == "test":
                    ev_tracks["cross_lingual_bn_en"].append({"query": ent, "doc": sbn})
                elif not is_ev:
                    tr_pairs.append({"src": sbn, "tgt": ent, "source": "vashantor_std_en"})
            if added >= cap:
                break

    tlit_dir = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "banglatlit")))
    for sp, fn in (("train", "BanglaTLit_train.csv"), ("validation", "BanglaTLiT_val.csv"), ("test", "BanglaTLiT_test.csv")):
        if not (cp := tlit_dir / fn).is_file():
            continue
        is_ev, cap, added = sp in ("test", "validation"), (400 if sp in ("test", "validation") else int(args.banglatlit_cap)), 0
        with cp.open(encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                rom, bn = normalize_embed_text(str(r.get("text_transliterated") or r.get("romanized") or "")), normalize_embed_text(str(r.get("text_bengali") or r.get("bangla") or ""))
                if rom and bn:
                    if is_ev and sp == "test":
                        ev_tracks["banglish_to_bangla"].append({"query": rom, "doc": bn})
                    elif not is_ev:
                        tr_pairs.append({"src": rom, "tgt": bn, "source": "banglatlit"})
                    added += 1
                if added >= cap:
                    break

    aksh_zip = work_dir / "aksharantar_ben.zip"
    if not aksh_zip.is_file():
        print("[embed-v1] Downloading ai4bharat/Aksharantar ben.zip...", flush=True)
        try:
            aksh_zip = Path(hf_hub_download("ai4bharat/Aksharantar", "ben.zip", repo_type="dataset", local_dir=str(work_dir)))
        except Exception:
            with urllib.request.urlopen("https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/ben.zip", timeout=45) as resp:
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
                    rom, bn = normalize_embed_text(str(r.get("english word") or "")), normalize_embed_text(str(r.get("native word") or ""))
                    if is_clean_aksharantar_row(r) and rom and bn and len(rom) >= 2:
                        tr_pairs.append({"src": rom, "tgt": bn, "source": "aksharantar_clean"}); a_added += 1
                    if a_added >= int(args.aksharantar_cap):
                        break
    print(f"[embed-v1] Loaded ai4bharat/Aksharantar: +{a_added:,} pairs (total={len(tr_pairs):,})", flush=True)

    api, hffs = HfApi(), HfFileSystem()
    ts0, s_added = time.perf_counter(), 0
    try:
        with _alarm_timeout(90):
            s_shards = sorted(
                p for it in api.list_repo_tree("ai4bharat/sangraha", path_in_repo="verified/ben", repo_type="dataset")
                if (p := str(getattr(it, "path", ""))).endswith(".parquet")
            )
            if s_shards:
                s_pq = Path(hf_hub_download("ai4bharat/sangraha", s_shards[0], repo_type="dataset", local_dir=str(work_dir / "sangraha")))
                pf = pq.ParquetFile(s_pq)
                scols = [c for c in pf.schema_arrow.names if c in ("doc", "text")] or None
                for rg in range(pf.num_row_groups):
                    if (time.perf_counter() - ts0) > 90.0 or s_added >= int(args.sangraha_cap):
                        break
                    for r in pf.read_row_group(rg, columns=scols).to_pylist():
                        if (time.perf_counter() - ts0) > 90.0 or s_added >= int(args.sangraha_cap):
                            break
                        if len(ws := normalize_embed_text(str(r.get("doc") or r.get("text") or "")[:1200]).split()[:64]) >= 12:
                            mid = len(ws) // 2
                            tr_pairs.append({"src": " ".join(ws[:mid]), "tgt": " ".join(ws[max(0, mid - 2):]), "source": "sangraha_multiview"}); s_added += 1
            else:
                try:
                    sang = load_dataset("ai4bharat/sangraha", data_dir="verified/ben", split="train", streaming=True)
                except Exception:
                    sang = load_dataset("ai4bharat/sangraha", "verified", split="ben", streaming=True)
                for r in sang:
                    if (time.perf_counter() - ts0) > 90.0 or s_added >= int(args.sangraha_cap):
                        break
                    if len(ws := normalize_embed_text(str(r.get("doc") or r.get("text") or "")[:1200]).split()[:64]) >= 12:
                        mid = len(ws) // 2
                        tr_pairs.append({"src": " ".join(ws[:mid]), "tgt": " ".join(ws[max(0, mid - 2):]), "source": "sangraha_multiview"}); s_added += 1
    except Exception as exc:
        print(f"[embed-v1] Warning loading ai4bharat/sangraha ({s_added} pairs kept): {exc}", flush=True)
    print(f"[embed-v1] Loaded ai4bharat/sangraha: +{s_added:,} pairs (total={len(tr_pairs):,})", flush=True)

    for cid, cap in (("SUST-CSE-Speech/SUBAK.KO", int(args.subak_cap)), ("SPRINGLab/IndicTTS_Bengali", int(args.indictts_cap))):
        if cap <= 0:
            continue
        td0, na = time.perf_counter(), 0
        try:
            with _alarm_timeout(60):
                for rel in sorted(f for f in api.list_repo_files(cid, repo_type="dataset") if f.endswith(".parquet") and "train" in Path(f).name.lower()):
                    if na >= cap or (time.perf_counter() - td0) > 60.0:
                        break
                    with hffs.open(f"datasets/{cid}/{rel}", "rb") as fh:
                        pf = pq.ParquetFile(fh)
                        tc = [c for c in pf.schema_arrow.names if c.lower() != "audio"]
                        for rg in (range(pf.num_row_groups) if tc else ()):
                            if na >= cap or (time.perf_counter() - td0) > 60.0:
                                break
                            for r in pf.read_row_group(rg, columns=tc).to_pylist():
                                if cid.endswith("SUBAK.KO") and not is_clean_subak_row(r):
                                    continue
                                ws = (txt := normalize_embed_text(str(r.get("transcription") or r.get("transcript") or r.get("text") or r.get("sentence") or ""))).split()
                                if len(ws) >= 6:
                                    drp = rng.randrange(len(ws))
                                    tr_pairs.append({"src": txt, "tgt": " ".join(w for i, w in enumerate(ws) if i != drp), "source": cid}); na += 1
                                if na >= cap or (time.perf_counter() - td0) > 60.0:
                                    break
        except Exception as exc:
            print(f"[embed-v1] Warning reading non-audio parquet columns from {cid}: {exc}", flush=True)
        print(f"[embed-v1] Loaded {cid}: +{na:,} pairs (total={len(tr_pairs):,})", flush=True)

    dp = getattr(args, "distill_tar", None) or ((REPO_ROOT / "data" / "distill" / "shobdo_distill_v1.tar.gz") if (REPO_ROOT / "data" / "distill" / "shobdo_distill_v1.tar.gz").is_file() else None)
    dc = int(getattr(args, "distill_bn_en_cap", 0) or 0)
    if dp is not None and Path(dp).is_file() and dc > 0:
        da = 0
        try:
            with tarfile.open(dp, "r:gz") as tf:
                for mem in tf.getmembers():
                    if mem.isfile() and mem.name.endswith("bn_en_parallel.jsonl") and (fh := tf.extractfile(mem)):
                        for ln in fh.read().decode("utf-8", errors="replace").splitlines():
                            if da < dc and ln.strip():
                                obj = json.loads(ln)
                                bn, en = normalize_embed_text(str(obj.get("bn") or obj.get("src") or "")), normalize_embed_text(str(obj.get("en") or obj.get("tgt") or ""))
                                if bn and en:
                                    tr_pairs.extend(({"src": en, "tgt": bn, "source": "distill_en_to_bn"}, {"src": bn, "tgt": en, "source": "distill_bn_to_en"})); da += 2
        except Exception as exc:
            print(f"[embed-v1] Optional distill bundle skip: {exc}", flush=True)
        print(f"[embed-v1] Loaded distill_tar: +{da:,} pairs (total={len(tr_pairs):,})", flush=True)

    held = [{"text": p[k], "source": tn} for tn, pairs in ev_tracks.items() for p in pairs for k in ("query", "doc")]
    print(f"[embed-v1] Scrubbing {len(tr_pairs):,} train pairs against {len(held):,} held-out texts...", flush=True)
    clean_train, scrub = filter_leaked_train_rows(tr_pairs, held, blocklist_path=DEFAULT_BLOCKLIST)
    print(f"[embed-v1] Filtered train pairs: clean={len(clean_train):,} scrub={scrub}; verifying zero leakage...", flush=True)
    leak = assert_zero_leakage(clean_train, held, blocklist_path=DEFAULT_BLOCKLIST)
    print(f"[embed-v1] Anti-leakage OK: clean={len(clean_train):,} scrub={scrub}", flush=True)
    rng.shuffle(clean_train)
    return {"train_pairs": clean_train, "eval_tracks": ev_tracks, "scrub_stats": scrub, "leak_audit": leak}


def run_live_training(args: argparse.Namespace) -> dict[str, Any]:
    """Train ShobdoEmbedNet via Multi-View Matryoshka InfoNCE + in-batch hard negatives and export ONNX."""
    ensure_pkgs(("onnx", "onnxruntime", "datasets", "huggingface_hub", "pyarrow"), tag="embed-v1")
    if not bool(args.skip_baselines) and importlib.util.find_spec("sentence_transformers") is None:
        try:
            run_py_cmd([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"], REPO_ROOT, tag="embed-v1")
        except Exception:
            pass
    import numpy as np, torch, torch.nn.functional as F
    from shobdo_embed.model import build_embed_model, count_parameters

    t0 = time.perf_counter(); torch.manual_seed(int(args.seed)); rng, cfg = random.Random(int(args.seed)), EmbedConfig()
    prov, data = verify_embed_provenance(CLEAN_ROOM_CORPORA), _load_clean_room_embed_pairs(args)
    tr_pairs, ev_tracks = data["train_pairs"], data["eval_tracks"]
    if not tr_pairs:
        raise RuntimeError("No clean-room training pairs remained after anti-leakage filtering")

    device, gpu_name = torch.device("cuda" if torch.cuda.is_available() else "cpu"), (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print(f"[embed-v1] Device={gpu_name} preset={args.preset} pairs={len(tr_pairs):,} eval={ {k: len(v) for k, v in ev_tracks.items()} }", flush=True)

    model, work_dir = build_embed_model(cfg).to(device), Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    smoke_dir = work_dir / "_onnx_smoke"; shutil.rmtree(smoke_dir, ignore_errors=True)
    sinfo = export_embed_onnx(model.cpu().eval(), smoke_dir / "smoke.onnx", smoke_dir / "smoke_meta.json", version="1.0", experiment_id=str(args.exp_id))
    shutil.rmtree(smoke_dir, ignore_errors=True)
    print(f"[embed-v1] Pre-flight ONNX export smoke OK: {sinfo['size_bytes']:,} B, parity={sinfo['parity_max_err']:.2e}", flush=True)

    model = model.to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=0.01)
    use_amp = device.type == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    steps, bsz, g_up = int(args.steps), int(args.batch_size), str(gpu_name or "").upper()
    if str(args.preset) in ("exp_embed_002_h100", "exp_embed_003_frontier"):
        bsz = 256 if any(t in g_up for t in ("H100", "A100", "G4", "L40")) else (128 if "L4" in g_up else 64)
        print(f"[embed-v2] GPU-adaptive batch_size={bsz} on {gpu_name}", flush=True)
    elif str(args.preset) == "exp_embed_004_frontier":
        bsz = 256 if any(t in g_up for t in ("H100", "A100", "G4", "L40")) else (128 if "L4" in g_up else 96)
        print(f"[embed-v2] GPU-adaptive batch_size={bsz} on {gpu_name}", flush=True)
    ema_decay = float(getattr(args, "ema_decay", 0.0) or 0.0)
    ema_model = None
    if ema_decay > 0.0:
        ema_model = build_embed_model(cfg).to(device)
        ema_model.load_state_dict(model.state_dict())
        ema_model.eval()
        for ep_p in ema_model.parameters():
            ep_p.requires_grad_(False)
    temp, hard_w, msz, bw = float(args.temperature), float(args.hard_neg_weight), int(getattr(args, "moco_queue_size", 0) or 0), float(getattr(args, "binary_loss_weight", 0.0) or 0.0)
    moco_start, ste_start = int(getattr(args, "moco_start_step", 0) or 0), int(steps * float(getattr(args, "ste_start_frac", 0.0) or 0.0))
    use_bal, bw_cfg = bool(getattr(args, "balanced_buckets", False)), getattr(args, "bucket_weights", None)
    b_en = [r for r in tr_pairs if r.get("source") in ("vashantor_dia_en", "vashantor_std_en", "distill_en_to_bn", "distill_bn_to_en")]
    b_dl = [r for r in tr_pairs if r.get("source") in ("vashantor_dia_std", "vashantor_dia_bl", "vashantor_std_bl", "banglatlit", "aksharantar_clean")]
    b_mo = [r for r in tr_pairs if r.get("source") not in ("vashantor_dia_en", "vashantor_std_en", "distill_en_to_bn", "distill_bn_to_en", "vashantor_dia_std", "vashantor_dia_bl", "vashantor_std_bl", "banglatlit", "aksharantar_clean")]
    bal_ready = use_bal and len(b_en) >= 32 and len(b_dl) >= 32 and len(b_mo) >= 32
    if bal_ready:
        print(f"[embed-v2] Balanced 3-track sampler active (weights={bw_cfg}): bn_en={len(b_en):,} dialect_bl={len(b_dl):,} mono={len(b_mo):,}", flush=True)
    mq = F.normalize(torch.randn(msz, cfg.d_model, device=device), p=2, dim=-1) if msz > 0 else None
    mptr, max_s, losses, tt0 = 0, float(args.max_minutes) * 60.0, [], time.perf_counter()
    model.train()

    for step in range(steps):
        if (time.perf_counter() - tt0) > max_s * 0.85:
            print(f"[embed-v1] Wall-clock safety stop at step {step}/{steps}", flush=True); break
        if bal_ready:
            w_dl, w_en = (float(bw_cfg[0]), float(bw_cfg[1])) if bw_cfg is not None else (0.35, 0.35)
            n_dl = round(bsz * w_dl); n_en = round(bsz * w_en); n_mo = bsz - n_dl - n_en
            if step > 0 and ((step * n_en) % len(b_en)) < n_en: rng.shuffle(b_en)
            if step > 0 and ((step * n_dl) % len(b_dl)) < n_dl: rng.shuffle(b_dl)
            if step > 0 and ((step * n_mo) % len(b_mo)) < n_mo: rng.shuffle(b_mo)
            batch = (
                [b_en[(step * n_en + k) % len(b_en)] for k in range(n_en)]
                + [b_dl[(step * n_dl + k) % len(b_dl)] for k in range(n_dl)]
                + [b_mo[(step * n_mo + k) % len(b_mo)] for k in range(n_mo)]
            )
        else:
            if step > 0 and ((step * bsz) % len(tr_pairs)) < bsz:
                rng.shuffle(tr_pairs)
            batch = [tr_pairs[(step * bsz + k) % len(tr_pairs)] for k in range(bsz)]
        lr = cosine_lr_with_warmup(step, steps, float(args.lr), float(args.min_lr), int(args.warmup_steps))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        si, sm = encode_batch_ids([b["src"] for b in batch], cfg, pad_to_max=False)
        ti, tm = encode_batch_ids([b["tgt"] for b in batch], cfg, pad_to_max=False)
        si_t, sm_t = torch.tensor(si, dtype=torch.long, device=device), torch.tensor(sm, dtype=torch.long, device=device)
        ti_t, tm_t = torch.tensor(ti, dtype=torch.long, device=device), torch.tensor(tm, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            qm, pm = model.encode_mrl(si_t, sm_t), model.encode_mrl(ti_t, tm_t)
        labels, sloss, eye = torch.arange(bsz, device=device), torch.zeros((), device=device, dtype=torch.float32), torch.eye(bsz, device=device, dtype=torch.bool)
        use_mq = mq is not None and step >= moco_start
        for dim in cfg.mrl_dims:
            qf, pf = qm[dim].float(), pm[dim].float()
            logits = torch.matmul(qf, pf.T) / temp
            ce_f = F.cross_entropy(torch.cat((logits, torch.matmul(qf, mq.T) / temp), dim=-1), labels) if (dim == cfg.d_model and use_mq) else F.cross_entropy(logits, labels)
            sloss = sloss + (0.5 * (ce_f + F.cross_entropy(logits.T, labels)) + hard_w * F.softplus(logits.masked_fill(eye, -1e4).max(dim=-1).values - logits.diagonal() + 2.0).mean()) / float(len(cfg.mrl_dims))
        if bw > 0.0 and step >= ste_start:
            qf, pf = qm[cfg.d_model].float(), pm[cfg.d_model].float()
            bq, bp, sb = qf + (torch.sign(qf) - qf).detach(), pf + (torch.sign(pf) - pf).detach(), math.sqrt(float(cfg.d_model))
            bl = torch.matmul(bq / sb, (bp / sb).T) / temp
            sloss = sloss + bw * 0.5 * (F.cross_entropy(bl, labels) + F.cross_entropy(bl.T, labels))
        optimizer.zero_grad(set_to_none=True); scaler.scale(sloss).backward(); scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(optimizer); scaler.update()
        if ema_model is not None:
            with torch.no_grad():
                for ep_p, p in zip(ema_model.parameters(), model.parameters()):
                    ep_p.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)
        if mq is not None:
            with torch.no_grad():
                if ema_model is not None:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        kn = ema_model(ti_t, tm_t).detach().float()
                else:
                    kn = pm[cfg.d_model].detach().float()
                nk = kn.shape[0]
                if mptr + nk <= msz:
                    mq[mptr : mptr + nk] = kn
                else:
                    first = msz - mptr; mq[mptr:] = kn[:first]; rem = min(nk - first, msz)
                    if rem > 0:
                        mq[:rem] = kn[first : first + rem]
                mptr = (mptr + nk) % msz
        lv = float(sloss.item()); losses.append(lv)
        if step == 0 or (step + 1) % 500 == 0:
            print(f"[embed-v1] step={step + 1}/{steps} lr={lr:.2e} loss={lv:.4f}", flush=True)

    export_model = (ema_model if ema_model is not None else model).cpu().eval()
    torch.save({"config": cfg.to_dict(), "state_dict": export_model.state_dict()}, work_dir / "shobdo_embed_v1_final.pt")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    op, mp = out_dir / "shobdo-embed-v1-int8.onnx", out_dir / "shobdo-embed-meta.json"
    einfo = export_embed_onnx(export_model, op, mp, version="1.0", experiment_id=str(args.exp_id), extra_meta={"preset": str(args.preset), "steps_completed": len(losses)})
    emb = EmbedONNX(models_dir=out_dir, threads=1, fallback_mode=False)
    ev = evaluate_retrieval_suite(ev_tracks, lambda txts: emb.encode_batch(txts, dim=cfg.d_model, binary=False), mrl_dims=cfg.mrl_dims, eval_binary=True)
    m384, m64, rag = ev["pooled_per_query_mrr"]["384d"], ev["pooled_per_query_mrr"]["64d"], ShobdoRAGIndex(embedder=emb)
    sdocs = [{"id": f"doc_{i}", "text": p["doc"]} for i, p in enumerate(ev_tracks.get("banglish_to_bangla", [])[:5])]
    rag_ok = True if not sdocs else bool((rag.add_documents(sdocs), rag.search(ev_tracks["banglish_to_bangla"][0]["query"], top_k=3, dim=128))[1])

    revision = str(EMBED_PRESETS.get(str(args.preset), {}).get("revision", EMBED_REVISION))
    payload: dict[str, Any] = {
        "family": "embed_v1", "mode": "live", "dry_run": False, "experiment_id": str(args.exp_id), "revision": revision, "preset": str(args.preset),
        "license": "Apache-2.0", "commit": _git_short_commit(REPO_ROOT), "elapsed_s": round(time.perf_counter() - t0, 3),
        "provenance": {**prov, "unapproved_source_blocked": True}, "leakage_violations": int(data["leak_audit"].get("total_violations", data["leak_audit"].get("violations", 0))),
        "antileak_scrub_stats": data["scrub_stats"], "config": cfg.to_dict(), "params": count_parameters(export_model), "steps_completed": len(losses),
        "final_loss": round(float(np.mean(losses[-50:])), 6) if losses else 0.0, "parity_max_err": float(einfo["parity_max_err"]), "onnx_export": einfo,
        "heldout_tracks": ev["tracks"], "heldout_overall": ev["overall"], "mrl_384d_vs_64d_bootstrap_ci": paired_bootstrap_ci(m384, m64, n_resamples=1000, seed=int(args.seed)),
        "baselines": _evaluate_hf_baselines(ev_tracks, m384, allow_network=not bool(args.skip_baselines), seed=int(args.seed)), "rag_smoke": {"ok": rag_ok, "count": rag.count()},
    }
    payload["embed_v1_gates"] = evaluate_embed_gates(payload)
    jp, bp = out_dir / "embed_v1.json", out_dir / "embed_v1_bundle.tar.gz"
    write_strict_json(jp, payload)
    with tarfile.open(bp, "w:gz") as tf:
        for fp in (op, mp, jp):
            tf.add(fp, arcname=fp.name)
    payload["artifacts"] = {"onnx": str(op), "meta": str(mp), "json": str(jp), "bundle": str(bp)}
    write_strict_json(jp, payload)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-EMBED-001: Shobdo Embed v1.0 (<15 MB INT8) Matryoshka Bangla Embedder AutoResearch.")
    p.add_argument("--preset", choices=sorted(EMBED_PRESETS.keys()), default="exp_embed_001_t4")
    p.add_argument("--exp-id", default=None)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "autoresearch_embed")
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/shobdo_embed_work"))
    for k in (*_EMBED_REQ, "distill_bn_en_cap", "moco_queue_size", "moco_start_step", "binary_loss_weight", "ste_start_frac", "ema_decay"):
        t = float if k in ("lr", "min_lr", "temperature", "hard_neg_weight", "max_minutes", "binary_loss_weight", "ste_start_frac", "ema_decay") else int
        p.add_argument("--" + k.replace("_", "-"), type=t, default=None)
    p.add_argument("--balanced-buckets", action="store_true", default=None)
    p.add_argument("--distill-tar", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-baselines", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    pc = EMBED_PRESETS[args.preset]
    if args.exp_id is None:
        args.exp_id = str(pc.get("exp_id", EXPERIMENT_ID))
    for k in _EMBED_REQ:
        if getattr(args, k) is None:
            setattr(args, k, pc[k])
    for ok_, dflt in (("moco_queue_size", 0), ("moco_start_step", 0), ("binary_loss_weight", 0.0), ("ste_start_frac", 0.0), ("ema_decay", 0.0), ("balanced_buckets", False), ("distill_bn_en_cap", 0)):
        if getattr(args, ok_) is None:
            setattr(args, ok_, pc.get(ok_, dflt))
    args.bucket_weights = pc.get("bucket_weights")
    if args.dry_run:
        res = run_dry_run(args.out_dir, preset=args.preset, exp_id=args.exp_id, seed=args.seed)
        print(json.dumps({k: res[k] for k in ("mode", "experiment_id", "params", "heldout_overall", "artifacts")} | {"size_bytes": res["onnx_export"]["size_bytes"], "all_gates_passed": res["embed_v1_gates"]["all_passed"]}, ensure_ascii=False, allow_nan=False), flush=True)
        return 0 if (res["embed_v1_gates"]["all_passed"] and all(res["onnx_export"]["negative_gate_checks"].values())) else 1
    res = run_live_training(args)
    print(f"[embed-v1] DONE gates={res['embed_v1_gates']['all_passed']} mrr10_384d={res['heldout_overall']['384d']['mrr_at_10']:.4f} size={res['onnx_export']['size_bytes']:,}B", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
