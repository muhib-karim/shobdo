"""INT8 ONNX exporter & fail-closed size/SGM-strip validator for Shobdo Read (<=12 MB total)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

MAX_READ_TOTAL_BYTES = 12_000_000


def validate_read_export_bundle(*, det_bytes: int, rec_bytes: int, rec_node_names: Iterable[str]) -> dict:
    """Enforce <=12 MB combined INT8 budget and zero training-only SGM nodes in exported recognizer."""
    leaked = [n for n in rec_node_names if "sgm" in str(n).lower()]
    if leaked:
        raise ValueError(f"Training-only SGM nodes leaked into exported recognizer ONNX: {leaked[:5]}")
    total = int(det_bytes) + int(rec_bytes)
    if total > MAX_READ_TOTAL_BYTES:
        raise ValueError(f"Shobdo Read INT8 bundle exceeds 12 MB cap: {total:,} bytes")
    return {"ok": True, "det_bytes": int(det_bytes), "rec_bytes": int(rec_bytes), "total_mb": round(total / 1e6, 2)}


def export_read_onnx(det_model, rec_model, out_dir: Path, opset: int = 17) -> dict:
    """Export DBNet-Lite + SGM-stripped SVTR-LCNet to INT8 ONNX with dynamic shapes."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    det_fp32, det_int8 = out_dir / "det_fp32.onnx", out_dir / "shobdo-read-det-int8.onnx"
    rec_fp32, rec_int8 = out_dir / "rec_fp32.onnx", out_dir / "shobdo-read-rec-int8.onnx"
    det_model = det_model.cpu().eval()
    rec_model = rec_model.cpu().eval().strip_sgm_for_export()

    with torch.no_grad():
        torch.onnx.export(det_model, torch.zeros(1, 3, 256, 256), str(det_fp32), input_names=["image"], output_names=["prob_map"], dynamic_axes={"image": {2: "h", 3: "w"}, "prob_map": {2: "h", 3: "w"}}, opset_version=opset, dynamo=False)
        torch.onnx.export(rec_model, torch.zeros(1, 3, 48, 160), str(rec_fp32), input_names=["line_img"], output_names=["log_probs"], dynamic_axes={"line_img": {3: "w"}, "log_probs": {1: "t"}}, opset_version=opset, dynamo=False)

    # Keep DBNet-Lite in clean FP32 (~1.5 MB, zero ConvInteger ops for universal WASM/WebGPU/Android)
    # and apply MatMul-only dynamic INT8 to SVTR-LCNet (~4.7 MB, zero ConvInteger, zero SGM nodes).
    import shutil
    shutil.copy2(det_fp32, det_int8)
    quantize_dynamic(str(rec_fp32), str(rec_int8), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul"])
    det_fp32.unlink(missing_ok=True)
    rec_fp32.unlink(missing_ok=True)
    det_g, rec_g = onnx.load(str(det_int8)), onnx.load(str(rec_int8))
    onnx.checker.check_model(det_g)
    onnx.checker.check_model(rec_g)
    for tag, g in (("det", det_g), ("rec", rec_g)):
        if any(n.op_type == "ConvInteger" for n in g.graph.node):
            raise ValueError(f"Disallowed ConvInteger op in exported Shobdo Read {tag} ONNX")
    return validate_read_export_bundle(
        det_bytes=det_int8.stat().st_size,
        rec_bytes=rec_int8.stat().st_size,
        rec_node_names=[n.name for n in rec_g.graph.node],
    )
