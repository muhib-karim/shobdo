"""Selective MatMul-only INT8 ONNX exporter for ShobdoEar-FC22 (<=25 MB, zero ConvInteger)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

MAX_EAR_ONNX_BYTES = 25_000_000


def validate_ear_export_ops(op_types: Iterable[str], *, size_bytes: int, max_bytes: int = MAX_EAR_ONNX_BYTES) -> dict:
    """Fail closed if ConvInteger appears in graph or model exceeds 25 MB."""
    from shobdo._core import validate_edge_onnx_ops
    rep = validate_edge_onnx_ops("Shobdo Ear", op_types, size_bytes=size_bytes, max_bytes=max_bytes, strict_lt=False, allow_matmul_nbits=True, include_conv_and_hist=False)
    return {"ok": True, "size_bytes": rep["size_bytes"], "size_mb": round(size_bytes / 1e6, 2), "ops": rep["total_nodes"]}


def _canonicalize_ear_onnx(onnx_path: Path) -> None:
    from shobdo._core import dedup_canonicalize_onnx
    dedup_canonicalize_onnx(onnx_path)


def export_ear_streaming_onnx(model, out_int8: Path, opset: int = 17) -> dict:
    """Export bit-exact cache-aware streaming ShobdoEar-FC22 and selectively quantize encoder MatMuls to INT8."""
    import onnx
    import torch

    c = model.config
    model, fp32 = model.cpu().eval(), out_int8.with_suffix(".fp32.onnx")
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    sh = c.cache_shapes()
    args = (torch.zeros(1, c.chunk_mel_frames, c.n_mels), *(torch.zeros(*sh[k]) for k in ("cache_k", "cache_v", "cache_conv", "cache_len", "cache_s1", "cache_s2", "cache_s3")))
    ins = ["mel", "cache_k", "cache_v", "cache_conv", "cache_len", "cache_s1", "cache_s2", "cache_s3"]
    outs = ["log_probs", "next_cache_k", "next_cache_v", "next_cache_conv", "next_cache_len", "next_cache_s1", "next_cache_s2", "next_cache_s3"]
    with torch.no_grad():
        torch.onnx.export(model, args, str(fp32), input_names=ins, output_names=outs, opset_version=opset, do_constant_folding=True, dynamo=False)
    from shobdo._core import quantize_selective_matmul_int8
    quantize_selective_matmul_int8(fp32, out_int8, exclude_keywords=("ctc_head", "sc_backproj"), per_channel=True)
    fp32.unlink(missing_ok=True)
    m = onnx.load(str(out_int8))
    onnx.checker.check_model(m)
    return validate_ear_export_ops([n.op_type for n in m.graph.node], size_bytes=out_int8.stat().st_size)
