"""Safe-INT8 quantization helpers keeping source-filter DSP nodes strictly in FP32."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

_DSP_KEYWORDS = (
    "vocoder", "stft", "istft", "cepstrum", "dirichlet", "pulse",
    "treble", "polish", "analysis", "synthesis", "harmonic", "noise", "flap_gate",
    "prosody_head", "prosody_projection", "frame_position", "speaker_film", "ap_head",
)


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


def quantize_safe_int8(fp32_onnx: Path, out_int8_onnx: Path, max_bytes: int | None = None) -> dict:
    """Dynamically quantize encoder/prosody/acoustic MatMul weights to INT8 while excluding DSP nodes."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(str(fp32_onnx))
    exclude = find_dsp_nodes(n.name for n in model.graph.node if n.name)
    out_int8_onnx.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(out_int8_onnx),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QUInt8,
        nodes_to_exclude=exclude,
    )
    size_bytes = out_int8_onnx.stat().st_size
    if max_bytes is not None and size_bytes > int(max_bytes):
        raise ValueError(f"Safe-INT8 ONNX {out_int8_onnx.name} exceeds cap: {size_bytes:,} > {int(max_bytes):,} bytes")
    return {
        "input": str(fp32_onnx),
        "output": str(out_int8_onnx),
        "excluded_dsp_nodes": len(exclude),
        "size_bytes": size_bytes,
    }
