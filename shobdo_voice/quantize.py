"""Safe-INT8 quantization helpers keeping source-filter DSP nodes strictly in FP32."""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
from pathlib import Path

_DSP_KEYWORDS = (
    "vocoder", "stft", "istft", "cepstrum", "dirichlet", "pulse",
    "treble", "polish", "analysis", "synthesis", "harmonic", "noise", "flap_gate",
    "prosody_head", "prosody_projection", "frame_position", "speaker_film", "ap_head",
    "duration", "excitation_net", "/se/", "blocks.4/project",
)

_ONNX_DTYPE_BYTES: dict[int, int] = {
    1: 4,   # FLOAT
    2: 1,   # UINT8
    3: 1,   # INT8
    4: 2,   # UINT16
    5: 2,   # INT16
    6: 4,   # INT32
    7: 8,   # INT64
    9: 1,   # BOOL
    10: 2,  # FLOAT16
    11: 8,  # DOUBLE
    12: 4,  # UINT32
    13: 8,  # UINT64
    16: 2,  # BFLOAT16
}


def _constant_tensor_attr(node):
    """Return the TensorProto attribute of a single-output tensor Constant node, or None."""
    if getattr(node, "op_type", "") != "Constant":
        return None
    if len(getattr(node, "output", ())) != 1:
        return None
    attrs = getattr(node, "attribute", ())
    if len(attrs) != 1:
        return None
    attr = attrs[0]
    if getattr(attr, "name", "") != "value":
        return None
    has_field = getattr(attr, "HasField", None)
    if callable(has_field):
        if not has_field("t"):
            return None
    elif getattr(attr, "t", None) is None:
        return None
    atype = getattr(attr, "type", 4)
    if atype not in (0, 4):
        return None
    return attr.t


def _tensor_fingerprint_and_nbytes(tensor) -> tuple[str | None, int]:
    """Compute a content-addressed SHA-256 fingerprint and byte size for an ONNX TensorProto."""
    if int(getattr(tensor, "data_location", 0) or 0) != 0:
        return None, 0
    dims = tuple(int(d) for d in getattr(tensor, "dims", ()))
    dtype = int(getattr(tensor, "data_type", 0) or 0)
    raw_data = bytes(getattr(tensor, "raw_data", b"") or b"")
    h = hashlib.sha256()
    h.update(f"dt={dtype};dims={dims};".encode("ascii"))
    if raw_data:
        h.update(b"raw:")
        h.update(raw_data)
        return h.hexdigest(), len(raw_data)
    elem_bytes = _ONNX_DTYPE_BYTES.get(dtype, 4)
    typed_count = 0
    for fname in ("float_data", "int32_data", "int64_data", "double_data", "uint64_data"):
        vals = tuple(getattr(tensor, fname, ()) or ())
        if vals:
            typed_count += len(vals)
            h.update(f"{fname}:".encode("ascii"))
            h.update(repr(vals).encode("ascii"))
    if typed_count == 0:
        return None, 0
    return h.hexdigest(), typed_count * elem_bytes


def _remap_graph_inputs(graph, remap: dict[str, str]) -> None:
    """Rewrite remapped tensor names across all nodes and nested subgraphs."""
    for node in graph.node:
        for i, inp in enumerate(node.input):
            if inp in remap:
                node.input[i] = remap[inp]
        for attr in getattr(node, "attribute", ()):
            has_field = getattr(attr, "HasField", None)
            if callable(has_field):
                if has_field("g"):
                    _remap_graph_inputs(attr.g, remap)
            elif getattr(attr, "g", None) is not None:
                _remap_graph_inputs(attr.g, remap)
            for sg in getattr(attr, "graphs", ()):
                _remap_graph_inputs(sg, remap)


def deduplicate_constant_nodes_in_graph(graph, *, min_bytes: int = 4096) -> dict:
    """Merge identical large Constant TensorProto nodes in an ONNX GraphProto in-place.

    Preserves the first topological occurrence of each unique tensor payload (>= min_bytes),
    rewires downstream consumers to the canonical output tensor, and drops redundant Constant
    nodes (freeing ~1.15 MB of duplicate DSP STFT/cepstrum buffers while staying bit-exact).
    """
    graph_outputs = {getattr(o, "name", "") for o in getattr(graph, "output", ())}
    seen: dict[str, str] = {}
    remap: dict[str, str] = {}
    dup_indices: list[int] = []
    bytes_saved = 0

    for idx, node in enumerate(graph.node):
        tensor = _constant_tensor_attr(node)
        if tensor is None:
            continue
        fp, nbytes = _tensor_fingerprint_and_nbytes(tensor)
        if fp is None or nbytes < int(min_bytes):
            continue
        out_name = node.output[0]
        if fp not in seen:
            seen[fp] = out_name
        else:
            if out_name in graph_outputs:
                continue
            remap[out_name] = seen[fp]
            dup_indices.append(idx)
            bytes_saved += nbytes

    if dup_indices:
        for idx in reversed(dup_indices):
            del graph.node[idx]
        _remap_graph_inputs(graph, remap)
        vi_list = getattr(graph, "value_info", None)
        if vi_list is not None:
            vi_drop = [i for i, vi in enumerate(vi_list) if getattr(vi, "name", "") in remap]
            for i in reversed(vi_drop):
                del vi_list[i]

    return {
        "removed_nodes": len(dup_indices),
        "bytes_saved": int(bytes_saved),
        "remapped_tensors": dict(remap),
    }


def deduplicate_onnx_constants(onnx_path: Path, *, min_bytes: int = 4096) -> dict:
    """Deduplicate identical large Constant tensors in a saved ONNX file (safe no-op if `onnx` is unavailable)."""
    try:
        import onnx
    except ImportError:
        return {"applied": False, "reason": "onnx_not_installed", "removed_nodes": 0, "bytes_saved": 0}
    model = onnx.load(str(onnx_path))
    stats = deduplicate_constant_nodes_in_graph(model.graph, min_bytes=min_bytes)
    if stats["removed_nodes"] > 0:
        onnx.save(model, str(onnx_path))
    return {
        "applied": True,
        "removed_nodes": stats["removed_nodes"],
        "bytes_saved": stats["bytes_saved"],
    }


def find_dsp_nodes(node_names: Iterable[str]) -> list[str]:
    """Identify every ONNX graph node belonging to the FP32-sensitive DSP vocoder/Polish path."""
    out: list[str] = []
    for name in node_names:
        low = str(name).lower()
        if any(kw in low for kw in _DSP_KEYWORDS):
            out.append(str(name))
    return sorted(set(out))


def verify_int8_parity(
    *,
    size_bytes: int,
    delta_per_pct: float,
    max_bytes: int = 10_500_000,
    max_delta_per: float = 0.15,
) -> dict:
    """Fail-closed promotion gate for Shobdo Voice Safe-INT8 artifacts."""
    if int(size_bytes) > int(max_bytes):
        raise ValueError(f"Safe-INT8 artifact exceeds size cap: {size_bytes:,} > {max_bytes:,} bytes")
    if float(delta_per_pct) > float(max_delta_per):
        raise ValueError(f"Safe-INT8 PER regression exceeds gate: +{delta_per_pct:.3f}% > +{max_delta_per:.3f}%")
    return {
        "ok": True,
        "size_bytes": int(size_bytes),
        "size_mb": round(size_bytes / 1e6, 2),
        "delta_per_pct": round(float(delta_per_pct), 4),
    }


def quantize_safe_int8(
    fp32_onnx: Path,
    out_int8_onnx: Path,
    max_bytes: int | None = None,
    *,
    per_channel: bool = True,
) -> dict:
    """Dynamically quantize encoder/prosody/acoustic MatMul weights to per-channel INT8 while keeping DSP/SE/excitation/duration nodes in FP32."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(str(fp32_onnx))
    exclude = find_dsp_nodes(n.name for n in model.graph.node if n.name)
    # ORT's replace_gemm_with_matmul rewrites excluded Gemm nodes to `<name>_MatMul` before checking nodes_to_exclude
    exclude = sorted(set(exclude) | {f"{nm}_MatMul" for nm in exclude if "gemm" in nm.lower()})
    out_int8_onnx.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(out_int8_onnx),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QUInt8,
        per_channel=bool(per_channel),
        nodes_to_exclude=exclude,
    )
    q_model = onnx.load(str(out_int8_onnx))
    dedup = deduplicate_constant_nodes_in_graph(q_model.graph)
    if dedup["removed_nodes"] > 0:
        onnx.save(q_model, str(out_int8_onnx))
    conv_integer_nodes = sum(1 for n in q_model.graph.node if n.op_type == "ConvInteger")
    if conv_integer_nodes != 0:
        raise ValueError(f"Safe-INT8 ONNX {out_int8_onnx.name} contains {conv_integer_nodes} forbidden ConvInteger nodes")
    size_bytes = out_int8_onnx.stat().st_size
    if max_bytes is not None and size_bytes > int(max_bytes):
        raise ValueError(f"Safe-INT8 ONNX {out_int8_onnx.name} exceeds cap: {size_bytes:,} > {int(max_bytes):,} bytes")
    return {
        "input": str(fp32_onnx),
        "output": str(out_int8_onnx),
        "excluded_dsp_nodes": len(exclude),
        "per_channel": bool(per_channel),
        "conv_integer_nodes": conv_integer_nodes,
        "deduplicated_constants": dedup["removed_nodes"],
        "deduplicated_bytes": dedup["bytes_saved"],
        "size_bytes": size_bytes,
    }
