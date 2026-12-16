"""Selective MatMul-only INT8 ONNX exporter for Shobdo Vibe v1.0 (<4 MB, 0 ConvInteger, 0 MatMulNBits).

License: Apache-2.0.
Zero top-level heavy dependencies (`torch`, `onnx`, `onnxruntime`, `numpy` imported lazily).
"""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import math
from pathlib import Path
from typing import Any

from shobdo_vibe.config import (
    EMOTION_LABELS,
    MAX_VIBE_ONNX_BYTES,
    MAX_VIBE_PARITY_ERR,
    REGISTER_LABELS,
    SENTIMENT_LABELS,
    URGENCY_LABELS,
    VIBE_ONNX_OPSET,
    VibeConfig,
    estimate_vibe_param_count,
)

PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = (
    "sentiment_head",
    "emotion_head",
    "register_head",
    "urgency_head",
    "attn_pool_score",
)


def _core():
    from shobdo import _core

    return _core


def _canonicalize_vibe_onnx(onnx_path: Path) -> None:
    _core().dedup_canonicalize_onnx(onnx_path)


def _sanitize_finite_json(obj: Any) -> Any:
    return _core().sanitize_finite_json(obj)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_vibe_export_ops(
    op_types: Iterable[str],
    *,
    size_bytes: int,
    max_bytes: int = MAX_VIBE_ONNX_BYTES,
) -> dict[str, Any]:
    """Enforce `ConvInteger == 0`, `MatMulNBits == 0`, and `< 4 MB` size cap."""
    return _core().validate_edge_onnx_ops(
        "Shobdo Vibe",
        op_types,
        size_bytes=size_bytes,
        max_bytes=max_bytes,
    )


def build_vibe_meta_dict(
    config: VibeConfig,
    *,
    onnx_file: str,
    size_bytes: int,
    parity_max_err: float,
    sha256: str = "",
    conv_integer_nodes: int = 0,
    matmul_nbits_nodes: int = 0,
    param_count: int | None = None,
    version: str = "1.0",
    experiment_id: str = "EXP-VIBE-001",
    opset: int = VIBE_ONNX_OPSET,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build strict finite metadata JSON payload for Shobdo Vibe v1.0."""
    if not math.isfinite(float(parity_max_err)):
        raise ValueError(f"parity_max_err must be finite, got {parity_max_err!r}")
    p_count = int(estimate_vibe_param_count(config) if param_count is None else param_count)
    meta = {
        "model": "shobdo-vibe-v1",
        "version": str(version),
        "experiment_id": str(experiment_id),
        "license": "Apache-2.0",
        "onnx_file": str(onnx_file),
        "opset": int(opset),
        "param_count": p_count,
        "params": p_count,
        "size_bytes": int(size_bytes),
        "size_mb": round(int(size_bytes) / 1e6, 4),
        "sha256": str(sha256),
        "conv_integer_nodes": int(conv_integer_nodes),
        "matmul_nbits_nodes": int(matmul_nbits_nodes),
        "parity_max_err": float(parity_max_err),
        "sentiment_labels": list(SENTIMENT_LABELS),
        "emotion_labels": list(EMOTION_LABELS),
        "register_labels": list(REGISTER_LABELS),
        "urgency_labels": list(URGENCY_LABELS),
        "inputs": {
            "byte_ids": ["batch", config.max_len],
            "ngram_ids": ["batch", config.max_len],
            "attention_mask": ["batch", config.max_len],
        },
        "outputs": {
            "sentiment_logits": ["batch", config.n_sentiment],
            "emotion_logits": ["batch", config.n_emotion],
            "register_logits": ["batch", config.n_register],
            "urgency_logit": ["batch", 1],
            "pooled": ["batch", config.d_model],
        },
        "config": config.to_dict(),
        **(extra or {}),
    }
    return _sanitize_finite_json(meta)


def export_vibe_onnx(
    model: Any,
    out_onnx_path: str | Path,
    meta_path: str | Path | None = None,
    *,
    opset: int = VIBE_ONNX_OPSET,
    max_bytes: int = MAX_VIBE_ONNX_BYTES,
    max_parity_err: float = MAX_VIBE_PARITY_ERR,
    keep_fp32: bool = False,
    version: str = "1.0",
    experiment_id: str = "EXP-VIBE-001",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export `ShobdoVibeNet` to opset-17 selective-INT8 ONNX with parity and size gates."""
    import numpy as np
    import onnx
    import torch

    out_int8 = Path(out_onnx_path)
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    resolved_meta = Path(meta_path) if meta_path is not None else (out_int8.parent / "shobdo-vibe-meta.json")
    cfg: VibeConfig = model.config
    model = model.cpu().eval()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite weights detected in ShobdoVibeNet prior to ONNX export")

    fp32_path = out_int8.with_suffix(".fp32.onnx")
    seq_demo = cfg.max_len
    dummy_b = torch.randint(1, cfg.byte_vocab, (2, seq_demo), dtype=torch.long)
    dummy_g = torch.randint(1, cfg.ngram_buckets, (2, seq_demo), dtype=torch.long)
    dummy_m = torch.ones((2, seq_demo), dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_b, dummy_g, dummy_m),
            str(fp32_path),
            input_names=["byte_ids", "ngram_ids", "attention_mask"],
            output_names=[
                "sentiment_logits",
                "emotion_logits",
                "register_logits",
                "urgency_logit",
                "pooled",
            ],
            dynamic_axes={
                "byte_ids": {0: "batch", 1: "seq_len"},
                "ngram_ids": {0: "batch", 1: "seq_len"},
                "attention_mask": {0: "batch", 1: "seq_len"},
                "sentiment_logits": {0: "batch"},
                "emotion_logits": {0: "batch"},
                "register_logits": {0: "batch"},
                "urgency_logit": {0: "batch"},
                "pooled": {0: "batch"},
            },
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )

    _canonicalize_vibe_onnx(fp32_path)
    fp32_size_bytes = fp32_path.stat().st_size
    _core().quantize_selective_matmul_int8(
        fp32_path,
        out_int8,
        exclude_keywords=PROTECTED_HEAD_KEYWORDS,
        per_channel=True,
    )

    fp32_sess = _core().create_ort_session(fp32_path, 1)
    int8_sess = _core().create_ort_session(out_int8, 1)
    rng = np.random.default_rng(42)
    worst_fp32 = 0.0
    worst_int8 = 0.0
    for plen in (16, cfg.max_len):
        b_np = rng.integers(1, cfg.byte_vocab, (1, plen), dtype=np.int64)
        g_np = rng.integers(1, cfg.ngram_buckets, (1, plen), dtype=np.int64)
        m_np = np.ones((1, plen), dtype=np.int64)
        with torch.inference_mode():
            pt_outs = model(
                torch.from_numpy(b_np),
                torch.from_numpy(g_np),
                torch.from_numpy(m_np),
            )
        feed = {"byte_ids": b_np, "ngram_ids": g_np, "attention_mask": m_np}
        o_outs = fp32_sess.run(None, feed)
        i_outs = int8_sess.run(None, feed)
        if any(not np.all(np.isfinite(arr)) for arr in i_outs):
            raise RuntimeError("Non-finite output produced by Shobdo Vibe INT8 ONNX session")
        worst_fp32 = max(
            worst_fp32,
            *(float(np.abs(pt.numpy() - o).max()) for pt, o in zip(pt_outs, o_outs)),
        )
        worst_int8 = max(
            worst_int8,
            *(float(np.abs(o - i8).max()) for o, i8 in zip(o_outs, i_outs)),
        )

    if not math.isfinite(worst_fp32) or worst_fp32 > float(max_parity_err):
        raise RuntimeError(
            f"Shobdo Vibe ONNX FP32 parity violated: {worst_fp32:.3e} > {max_parity_err:.3e}"
        )
    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)

    i8_m = onnx.load(str(out_int8))
    onnx.checker.check_model(i8_m)
    gate = validate_vibe_export_ops(
        [n.op_type for n in i8_m.graph.node],
        size_bytes=out_int8.stat().st_size,
        max_bytes=max_bytes,
    )
    sha256 = _sha256_file(out_int8)
    n_params = int(sum(int(p.numel()) for p in model.parameters()))
    merged_extra = {"int8_fp32_max_err": round(worst_int8, 6), **(extra_meta or {})}
    meta = build_vibe_meta_dict(
        cfg,
        onnx_file=out_int8.name,
        size_bytes=gate["size_bytes"],
        parity_max_err=worst_fp32,
        sha256=sha256,
        conv_integer_nodes=gate["conv_integer_nodes"],
        matmul_nbits_nodes=gate["matmul_nbits_nodes"],
        param_count=n_params,
        version=version,
        experiment_id=experiment_id,
        opset=opset,
        extra=merged_extra,
    )
    _core().write_strict_json(resolved_meta, meta)
    return {
        **gate,
        "fp32_size_bytes": int(fp32_size_bytes),
        "param_count": n_params,
        "params": n_params,
        "parity_max_err": worst_fp32,
        "int8_fp32_max_err": worst_int8,
        "sha256": sha256,
        "onnx_path": str(out_int8),
        "meta_path": str(resolved_meta),
    }


__all__ = [
    "MAX_VIBE_ONNX_BYTES",
    "MAX_VIBE_PARITY_ERR",
    "PROTECTED_HEAD_KEYWORDS",
    "VIBE_ONNX_OPSET",
    "build_vibe_meta_dict",
    "export_vibe_onnx",
    "validate_vibe_export_ops",
]
