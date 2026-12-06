"""Selective MatMul-only INT8 ONNX exporter for ShobdoEar-FC22 (<=25 MB, zero ConvInteger)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

MAX_EAR_ONNX_BYTES = 25_000_000


def validate_ear_export_ops(op_types: Iterable[str], *, size_bytes: int, max_bytes: int = MAX_EAR_ONNX_BYTES) -> dict:
    """Fail closed if ConvInteger appears in graph or model exceeds 25 MB."""
    ops = list(op_types)
    if "ConvInteger" in ops:
        raise ValueError("Shobdo Ear ONNX must NOT contain ConvInteger (fails WASM/WebGPU/NNAPI)")
    if int(size_bytes) > int(max_bytes):
        raise ValueError(f"Shobdo Ear ONNX exceeds {max_bytes / 1e6:.1f} MB cap: {size_bytes:,} bytes")
    return {"ok": True, "size_bytes": int(size_bytes), "size_mb": round(size_bytes / 1e6, 2), "ops": len(ops)}


def export_ear_streaming_onnx(model, out_int8: Path, opset: int = 17) -> dict:
    """Export cache-aware streaming ShobdoEar-FC22 and selectively quantize MatMuls to INT8."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch

    c = model.config
    model = model.cpu().eval()
    fp32 = out_int8.with_suffix(".fp32.onnx")
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    mel = torch.zeros(1, c.chunk_mel_frames, c.n_mels)
    ck = torch.zeros(*c.cache_shapes()["cache_k"])
    cv = torch.zeros(*c.cache_shapes()["cache_v"])
    cc = torch.zeros(*c.cache_shapes()["cache_conv"])

    with torch.no_grad():
        torch.onnx.export(
            model,
            (mel, ck, cv, cc),
            str(fp32),
            input_names=["mel", "cache_k", "cache_v", "cache_conv"],
            output_names=["log_probs", "next_cache_k", "next_cache_v", "next_cache_conv"],
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    quantize_dynamic(str(fp32), str(out_int8), weight_type=QuantType.QUInt8, per_channel=True, op_types_to_quantize=["MatMul"])
    fp32.unlink(missing_ok=True)
    m = onnx.load(str(out_int8))
    onnx.checker.check_model(m)
    return validate_ear_export_ops([n.op_type for n in m.graph.node], size_bytes=out_int8.stat().st_size)
