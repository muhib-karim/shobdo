"""Selective MatMul-only INT8 ONNX exporter for Shobdo Echo v1.0 (<6.5 MB, 0 ConvInteger)."""

from __future__ import annotations

from collections.abc import Iterable
import math
from pathlib import Path
from typing import Any

from shobdo_echo.config import ECHO_ONNX_OPSET, MAX_ECHO_ONNX_BYTES, MAX_ECHO_PARITY_ERR, EchoConfig, estimate_echo_param_count

PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = ("emb_proj",)


def _core():
    from shobdo import _core
    return _core


def _canonicalize_onnx(onnx_path: Path) -> None:
    _core().dedup_canonicalize_onnx(onnx_path)


def _sanitize_finite_json(obj: Any) -> Any:
    return _core().sanitize_finite_json(obj)


def validate_echo_export_ops(op_types: Iterable[str], *, size_bytes: int, max_bytes: int = MAX_ECHO_ONNX_BYTES) -> dict[str, Any]:
    return _core().validate_edge_onnx_ops("Shobdo Echo", op_types, size_bytes=size_bytes, max_bytes=max_bytes)


def build_echo_meta_dict(
    config: EchoConfig, *, onnx_file: str, size_bytes: int, parity_max_err: float,
    conv_integer_nodes: int = 0, matmul_nbits_nodes: int = 0, params: int | None = None,
    version: str = "1.0", experiment_id: str = "EXP-ECHO-001", opset: int = ECHO_ONNX_OPSET, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not math.isfinite(float(parity_max_err)):
        raise ValueError("parity_max_err must be finite")
    meta = {
        "model": "shobdo-echo-v1", "version": str(version), "experiment_id": str(experiment_id), "license": "Apache-2.0",
        "onnx_file": str(onnx_file), "opset": int(opset), "params": int(estimate_echo_param_count(config) if params is None else params),
        "size_bytes": int(size_bytes), "size_kb": round(int(size_bytes) / 1024.0, 2), "size_mb": round(int(size_bytes) / 1e6, 4),
        "conv_integer_nodes": int(conv_integer_nodes), "matmul_nbits_nodes": int(matmul_nbits_nodes),
        "parity_max_err": float(parity_max_err), "inputs": {"log_mel": ["batch_size", "frames", config.n_mels]},
        "outputs": {"embedding": ["batch_size", config.d_model]}, "mrl_dims": list(config.mrl_dims),
        "config": config.to_dict(), **(extra or {}),
    }
    return _sanitize_finite_json(meta)


def export_echo_onnx(
    model: Any, onnx_path: str | Path, meta_path: str | Path | None = None, *, max_bytes: int = MAX_ECHO_ONNX_BYTES,
    max_parity_err: float = MAX_ECHO_PARITY_ERR, opset: int = ECHO_ONNX_OPSET, version: str = "1.0",
    experiment_id: str = "EXP-ECHO-001", extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export ShobdoEchoNet to Selective MatMul-INT8 ONNX with <=1e-4 parity & 0 ConvInteger."""
    import numpy as np
    import onnx
    import torch

    cfg, onnx_out = model.config, Path(onnx_path)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    fp32_path, model_cpu = onnx_out.with_suffix(".fp32.tmp.onnx"), model.cpu().eval()
    torch.onnx.export(model_cpu, (torch.randn(2, 150, cfg.n_mels),), str(fp32_path), input_names=["log_mel"], output_names=["embedding"],
                      dynamic_axes={"log_mel": {0: "batch_size", 1: "frames"}, "embedding": {0: "batch_size"}}, opset_version=int(opset), do_constant_folding=True, dynamo=False)
    _core().quantize_selective_matmul_int8(fp32_path, onnx_out, exclude_keywords=PROTECTED_HEAD_KEYWORDS, matmul_only_excl=False)
    op_check = validate_echo_export_ops((n.op_type for n in onnx.load(str(onnx_out)).graph.node), size_bytes=onnx_out.stat().st_size, max_bytes=max_bytes)

    probe = np.random.default_rng(20261216).standard_normal((4, 140, cfg.n_mels)).astype(np.float32)
    with torch.inference_mode():
        pt_emb = model_cpu(torch.from_numpy(probe)).numpy()
    fp32_err = float(np.max(np.abs(pt_emb - _core().create_ort_session(fp32_path, 1).run(None, {"log_mel": probe})[0])))
    if not math.isfinite(fp32_err) or fp32_err > float(max_parity_err):
        raise RuntimeError(f"Echo FP32 ONNX parity violated: {fp32_err} > {max_parity_err}")
    cos_min = float(np.min(np.sum(pt_emb * _core().create_ort_session(onnx_out, 1).run(None, {"log_mel": probe})[0], axis=-1)))
    if not math.isfinite(cos_min) or cos_min < 0.995:
        raise RuntimeError(f"Echo INT8 cosine parity violated: cos_min={cos_min} < 0.995")
    fp32_path.unlink(missing_ok=True)

    params = sum(int(p.numel()) for p in model_cpu.parameters())
    resolved_meta = Path(meta_path) if meta_path is not None else onnx_out.with_name("shobdo-echo-meta.json")
    meta = build_echo_meta_dict(cfg, onnx_file=onnx_out.name, size_bytes=op_check["size_bytes"], parity_max_err=fp32_err,
                                conv_integer_nodes=op_check["conv_integer_nodes"], matmul_nbits_nodes=op_check["matmul_nbits_nodes"],
                                params=params, version=version, experiment_id=experiment_id, opset=opset,
                                extra={"min_cosine_similarity": round(cos_min, 6), "fp32_parity_max_err": fp32_err, **(extra_meta or {})})
    _core().write_strict_json(resolved_meta, meta)
    return {**op_check, "params": params, "parity_max_err": fp32_err, "min_cosine_similarity": round(cos_min, 6), "onnx_path": str(onnx_out), "meta_path": str(resolved_meta)}
