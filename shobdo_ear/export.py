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


def _canonicalize_ear_onnx(onnx_path: Path) -> None:
    """Strip Identity wrappers and deduplicate shared ctc_head/sc_backproj initializers before quantization."""
    import hashlib
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    id_map = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Identity"}

    def _resolve(name: str) -> str:
        seen = set()
        while name in id_map and name not in seen:
            seen.add(name)
            name = id_map[name]
        return name

    for n in m.graph.node:
        for i, inp in enumerate(n.input):
            n.input[i] = _resolve(inp)
    g_outs = {o.name for o in m.graph.output}
    kept = [n for n in m.graph.node if not (n.op_type == "Identity" and n.output[0] not in g_outs)]
    used = {inp for n in kept for inp in n.input} | g_outs
    seen_hash, dedup, final_inits = {}, {}, []
    for t in m.graph.initializer:
        if t.name not in used:
            continue
        arr = numpy_helper.to_array(t)
        key = (str(arr.dtype), arr.shape, hashlib.sha256(arr.tobytes()).hexdigest())
        if key in seen_hash:
            dedup[t.name] = seen_hash[key]
        else:
            seen_hash[key] = t.name
            final_inits.append(t)
    for n in kept:
        for i, inp in enumerate(n.input):
            if inp in dedup:
                n.input[i] = dedup[inp]
    del m.graph.node[:]
    m.graph.node.extend(kept)
    del m.graph.initializer[:]
    m.graph.initializer.extend(final_inits)
    onnx.save(m, str(onnx_path))


def export_ear_streaming_onnx(model, out_int8: Path, opset: int = 17) -> dict:
    """Export bit-exact cache-aware streaming ShobdoEar-FC22 and selectively quantize encoder MatMuls to INT8."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch

    c = model.config
    model = model.cpu().eval()
    fp32 = out_int8.with_suffix(".fp32.onnx")
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    sh = c.cache_shapes()
    mel = torch.zeros(1, c.chunk_mel_frames, c.n_mels)
    ck = torch.zeros(*sh["cache_k"])
    cv = torch.zeros(*sh["cache_v"])
    cc = torch.zeros(*sh["cache_conv"])
    cl = torch.zeros(*sh["cache_len"])
    cs1 = torch.zeros(*sh["cache_s1"])
    cs2 = torch.zeros(*sh["cache_s2"])
    cs3 = torch.zeros(*sh["cache_s3"])

    with torch.no_grad():
        torch.onnx.export(
            model,
            (mel, ck, cv, cc, cl, cs1, cs2, cs3),
            str(fp32),
            input_names=["mel", "cache_k", "cache_v", "cache_conv", "cache_len", "cache_s1", "cache_s2", "cache_s3"],
            output_names=[
                "log_probs",
                "next_cache_k",
                "next_cache_v",
                "next_cache_conv",
                "next_cache_len",
                "next_cache_s1",
                "next_cache_s2",
                "next_cache_s3",
            ],
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    _canonicalize_ear_onnx(fp32)
    fp32_g = onnx.load(str(fp32))
    exclude = [
        n.name
        for n in fp32_g.graph.node
        if n.op_type == "MatMul" and any(k in n.name for k in ("ctc_head", "sc_backproj"))
    ]
    quantize_dynamic(
        str(fp32),
        str(out_int8),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul"],
        nodes_to_exclude=exclude,
    )
    _canonicalize_ear_onnx(out_int8)
    fp32.unlink(missing_ok=True)
    m = onnx.load(str(out_int8))
    onnx.checker.check_model(m)
    return validate_ear_export_ops([n.op_type for n in m.graph.node], size_bytes=out_int8.stat().st_size)
