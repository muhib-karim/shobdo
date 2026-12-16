"""Dynamic MatMul-INT8 ONNX exporter and protobuf validator for Shobdo Rank v1.0.

License: Apache-2.0
Zero top-level heavy dependencies (torch, onnx, onnxruntime, numpy imported lazily).
"""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import math
from pathlib import Path
from typing import Any

from shobdo_rank.config import (
    MAX_RANK_ONNX_BYTES,
    MAX_RANK_PARITY_ERR,
    RankConfig,
    encode_rank_batch,
    estimate_rank_param_count,
)

RANK_ONNX_OPSET = 17
PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = ("score_head",)


def _core():
    from shobdo import _core

    return _core


def _canonicalize_rank_onnx(onnx_path: Path) -> None:
    _core().dedup_canonicalize_onnx(onnx_path)


def _sanitize_finite_json(obj: Any) -> Any:
    return _core().sanitize_finite_json(obj)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_rank_export_ops(
    op_types: Iterable[str],
    *,
    size_bytes: int,
    max_bytes: int = MAX_RANK_ONNX_BYTES,
) -> dict[str, Any]:
    """Enforce zero ConvInteger, zero MatMulNBits, and strict <6 MB file size cap."""
    return _core().validate_edge_onnx_ops(
        "Shobdo Rank",
        op_types,
        size_bytes=size_bytes,
        max_bytes=max_bytes,
    )


def build_rank_meta_dict(
    config: RankConfig,
    *,
    onnx_file: str,
    size_bytes: int,
    parity_max_err: float,
    conv_integer_nodes: int = 0,
    matmul_nbits_nodes: int = 0,
    params: int | None = None,
    sha256: str = "",
    version: str = "1.0",
    experiment_id: str = "EXP-RANK-001",
    opset: int = RANK_ONNX_OPSET,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build strict-finite `shobdo-rank-meta.json` metadata dictionary."""
    if not math.isfinite(float(parity_max_err)):
        raise ValueError(f"parity_max_err must be finite, got {parity_max_err!r}")
    p_cnt = int(estimate_rank_param_count(config) if params is None else params)
    meta = {
        "model": "shobdo-rank-v1",
        "version": str(version),
        "experiment_id": str(experiment_id),
        "license": "Apache-2.0",
        "onnx_file": str(onnx_file),
        "opset": int(opset),
        "param_count": p_cnt,
        "params": p_cnt,
        "size_bytes": int(size_bytes),
        "size_kb": round(int(size_bytes) / 1024.0, 2),
        "size_mb": round(int(size_bytes) / 1e6, 4),
        "sha256": str(sha256),
        "conv_integer_nodes": int(conv_integer_nodes),
        "matmul_nbits_nodes": int(matmul_nbits_nodes),
        "parity_max_err": float(parity_max_err),
        "inputs": {
            "byte_ids": ["batch_size", "seq_len"],
            "ngram_ids": ["batch_size", "seq_len"],
            "segment_ids": ["batch_size", "seq_len"],
            "attention_mask": ["batch_size", "seq_len"],
        },
        "outputs": {
            "score": ["batch_size"],
            "cls_repr": ["batch_size", config.d_model],
        },
        "tokenizer": {
            "kind": "utf8_byte_fnv1a_3gram_pair_v1",
            "normalizer": "NFC",
            "max_len": config.max_len,
            "byte_vocab": config.byte_vocab,
            "ngram_buckets": config.ngram_buckets,
            "type_vocab": config.type_vocab,
        },
        "config": config.to_dict(),
        **(extra or {}),
    }
    return _sanitize_finite_json(meta)


def verify_rank_onnx_parity(
    model: Any,
    onnx_path: str | Path,
    *,
    max_err: float = MAX_RANK_PARITY_ERR,
    seed: int = 42,
) -> float:
    """Verify PyTorch <-> ONNX Runtime FP32 parity across Bangla/Banglish/EN probes."""
    import numpy as np
    import torch

    cfg: RankConfig = model.config
    model = model.cpu().eval()
    sess = _core().create_ort_session(onnx_path, 1)
    probes = [
        [("ঢাকা বিশ্ববিদ্যালয়", "আমি প্রতিদিন সকালে ঢাকা বিশ্ববিদ্যালয়ে যাই।")],
        [
            ("amar sonar bangla", "আমার সোনার বাংলা আমি তোমায় ভালোবাসি"),
            ("Sylhet weather update", "সিলেটের আবহাওয়া আজ খুব সুন্দর ও ঠান্ডা।"),
        ],
        [
            ("রংপুর আবহাওয়া", "আজকে রংপুর ও চট্টগ্রামে হালকা বৃষ্টি হতে পারে।"),
            ("kemon achen", "আপনি আজকে কেমন আছেন বন্ধু?"),
            ("Dhaka metro rail", "ঢাকা মেট্রোরেল যাত্রীদের সময় বাঁচাচ্ছে।"),
        ],
    ]
    worst = 0.0
    for pairs in probes:
        b_l, g_l, s_l, m_l = encode_rank_batch(pairs, cfg, pad_to_max=False)
        b_np = np.asarray(b_l, dtype=np.int64)
        g_np = np.asarray(g_l, dtype=np.int64)
        s_np = np.asarray(s_l, dtype=np.int64)
        m_np = np.asarray(m_l, dtype=np.int64)
        with torch.inference_mode():
            pt_score, pt_cls = model(
                torch.from_numpy(b_np),
                torch.from_numpy(g_np),
                torch.from_numpy(s_np),
                torch.from_numpy(m_np),
            )
        ort_outs = sess.run(
            None,
            {"byte_ids": b_np, "ngram_ids": g_np, "segment_ids": s_np, "attention_mask": m_np},
        )
        if any(not bool(np.all(np.isfinite(arr))) for arr in ort_outs):
            raise RuntimeError("Non-finite output produced during Shobdo Rank ONNX parity check")
        worst = max(
            worst,
            float(np.abs(pt_score.numpy() - ort_outs[0]).max()),
            float(np.abs(pt_cls.numpy() - ort_outs[1]).max()),
        )

    rng = np.random.default_rng(int(seed))
    plen = min(48, cfg.max_len)
    rb = rng.integers(4, cfg.byte_vocab, size=(2, plen), dtype=np.int64)
    rb[:, 0], rb[:, 18], rb[:, -1], rb[0, -6:] = cfg.cls_id, cfg.sep_id, cfg.sep_id, cfg.pad_id
    rg = rng.integers(0, cfg.ngram_buckets, size=(2, plen), dtype=np.int64)
    rs = np.zeros_like(rb, dtype=np.int64)
    rs[:, 19:] = 1
    rs[0, -6:] = 0
    rm = np.ones_like(rb, dtype=np.int64)
    rm[0, -6:] = 0
    with torch.inference_mode():
        pt_rs, pt_rc = model(
            torch.from_numpy(rb),
            torch.from_numpy(rg),
            torch.from_numpy(rs),
            torch.from_numpy(rm),
        )
    ort_r = sess.run(None, {"byte_ids": rb, "ngram_ids": rg, "segment_ids": rs, "attention_mask": rm})
    if any(not bool(np.all(np.isfinite(arr))) for arr in ort_r):
        raise RuntimeError("Non-finite output produced on random padded ONNX parity probe")
    worst = max(
        worst,
        float(np.abs(pt_rs.numpy() - ort_r[0]).max()),
        float(np.abs(pt_rc.numpy() - ort_r[1]).max()),
    )
    if not math.isfinite(worst) or worst > float(max_err):
        raise RuntimeError(f"Shobdo Rank ONNX parity violated: max_err={worst:.3e} > {max_err:.3e}")
    return worst


def export_rank_onnx(
    model: Any,
    out_onnx_path: str | Path,
    meta_path: str | Path | None = None,
    *,
    opset: int = RANK_ONNX_OPSET,
    max_bytes: int = MAX_RANK_ONNX_BYTES,
    max_parity_err: float = MAX_RANK_PARITY_ERR,
    keep_fp32: bool = False,
    version: str = "1.0",
    experiment_id: str = "EXP-RANK-001",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export FP32 opset-17 ONNX, verify parity <= 1e-4, selectively INT8 quantize, and validate gates."""
    import numpy as np
    import onnx
    import torch

    out_int8 = Path(out_onnx_path)
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    resolved_meta = Path(meta_path) if meta_path is not None else (out_int8.parent / "shobdo-rank-meta.json")
    cfg: RankConfig = model.config
    model = model.cpu().eval()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite weights detected in ShobdoRankNet prior to ONNX export")

    fp32_path = out_int8.with_suffix(".fp32.onnx")
    demo_len = min(32, cfg.max_len)
    dummy_b = torch.ones((2, demo_len), dtype=torch.long)
    dummy_g = torch.zeros((2, demo_len), dtype=torch.long)
    dummy_s = torch.zeros((2, demo_len), dtype=torch.long)
    dummy_s[:, demo_len // 2 :] = 1
    dummy_m = torch.ones((2, demo_len), dtype=torch.long)

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_b, dummy_g, dummy_s, dummy_m),
            str(fp32_path),
            input_names=["byte_ids", "ngram_ids", "segment_ids", "attention_mask"],
            output_names=["score", "cls_repr"],
            dynamic_axes={
                "byte_ids": {0: "batch_size", 1: "seq_len"},
                "ngram_ids": {0: "batch_size", 1: "seq_len"},
                "segment_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "score": {0: "batch_size"},
                "cls_repr": {0: "batch_size"},
            },
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )

    _canonicalize_rank_onnx(fp32_path)
    fp32_size_bytes = fp32_path.stat().st_size
    fp32_err = verify_rank_onnx_parity(model, fp32_path, max_err=max_parity_err)

    _core().quantize_selective_matmul_int8(
        fp32_path,
        out_int8,
        exclude_keywords=PROTECTED_HEAD_KEYWORDS,
        per_channel=True,
    )

    pb, pg, ps, pm = encode_rank_batch(
        [
            ("amar sonar bangla", "আমার সোনার বাংলা আমি তোমায় ভালোবাসি"),
            ("dhaka rain weather", "আজকে ঢাকা শহরে বৃষ্টি হচ্ছে"),
        ],
        cfg,
        pad_to_max=False,
    )
    b_np = np.asarray(pb, dtype=np.int64)
    g_np = np.asarray(pg, dtype=np.int64)
    s_np = np.asarray(ps, dtype=np.int64)
    m_np = np.asarray(pm, dtype=np.int64)
    with torch.inference_mode():
        pt_score, pt_cls = model(
            torch.from_numpy(b_np),
            torch.from_numpy(g_np),
            torch.from_numpy(s_np),
            torch.from_numpy(m_np),
        )
    i8_sess = _core().create_ort_session(out_int8, 1)
    i8_score, i8_cls = i8_sess.run(
        None,
        {"byte_ids": b_np, "ngram_ids": g_np, "segment_ids": s_np, "attention_mask": m_np},
    )
    if not (bool(np.all(np.isfinite(i8_score))) and bool(np.all(np.isfinite(i8_cls)))):
        raise RuntimeError("Non-finite output produced by quantized Shobdo Rank INT8 ONNX session")
    score_diff = float(np.abs(pt_score.numpy() - i8_score).max())
    pt_cls_n = pt_cls.numpy() / np.maximum(np.linalg.norm(pt_cls.numpy(), axis=-1, keepdims=True), 1e-12)
    i8_cls_n = i8_cls / np.maximum(np.linalg.norm(i8_cls, axis=-1, keepdims=True), 1e-12)
    cls_min_cos = float(np.sum(pt_cls_n * i8_cls_n, axis=-1).min())

    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)

    i8_model = onnx.load(str(out_int8))
    onnx.checker.check_model(i8_model)
    gate = validate_rank_export_ops(
        [n.op_type for n in i8_model.graph.node],
        size_bytes=out_int8.stat().st_size,
        max_bytes=max_bytes,
    )
    digest = _sha256_file(out_int8)
    n_params = int(sum(int(p.numel()) for p in model.parameters()))
    meta = build_rank_meta_dict(
        cfg,
        onnx_file=out_int8.name,
        size_bytes=gate["size_bytes"],
        parity_max_err=fp32_err,
        conv_integer_nodes=gate["conv_integer_nodes"],
        matmul_nbits_nodes=gate["matmul_nbits_nodes"],
        params=n_params,
        sha256=digest,
        version=version,
        experiment_id=experiment_id,
        opset=opset,
        extra={
            "int8_fp32_score_max_diff": round(score_diff, 6),
            "int8_fp32_cls_min_cosine": round(cls_min_cos, 6),
            **(extra_meta or {}),
        },
    )
    _core().write_strict_json(resolved_meta, meta)
    return {
        **gate,
        "fp32_size_bytes": int(fp32_size_bytes),
        "params": n_params,
        "param_count": n_params,
        "sha256": digest,
        "parity_max_err": fp32_err,
        "int8_fp32_score_max_diff": round(score_diff, 6),
        "int8_fp32_cls_min_cosine": round(cls_min_cos, 6),
        "onnx_path": str(out_int8),
        "meta_path": str(resolved_meta),
    }


__all__ = [
    "MAX_RANK_ONNX_BYTES",
    "MAX_RANK_PARITY_ERR",
    "PROTECTED_HEAD_KEYWORDS",
    "RANK_ONNX_OPSET",
    "build_rank_meta_dict",
    "export_rank_onnx",
    "validate_rank_export_ops",
    "verify_rank_onnx_parity",
]
