"""Selective MatMul-only INT8 ONNX exporter for Shobdo Clear v1.0 (<2.5 MB, 0 ConvInteger)."""

from __future__ import annotations

from collections.abc import Iterable
import math
from pathlib import Path
from typing import Any

from shobdo_clear.config import CLEAR_ONNX_OPSET, MAX_CLEAR_ONNX_BYTES, MAX_CLEAR_PARITY_ERR, ClearConfig, estimate_clear_param_count

PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = ("crm_head", "mag_gain_head", "gru")


def _core():
    from shobdo import _core
    return _core


def _canonicalize_onnx(onnx_path: Path) -> None:
    _core().dedup_canonicalize_onnx(onnx_path)


def _sanitize_finite_json(obj: Any) -> Any:
    return _core().sanitize_finite_json(obj)


def validate_clear_export_ops(op_types: Iterable[str], *, size_bytes: int, max_bytes: int = MAX_CLEAR_ONNX_BYTES) -> dict[str, Any]:
    return _core().validate_edge_onnx_ops("Shobdo Clear", op_types, size_bytes=size_bytes, max_bytes=max_bytes)


def build_clear_meta_dict(
    config: ClearConfig, *, onnx_file: str, size_bytes: int, streaming_parity_max_err: float,
    conv_integer_nodes: int = 0, matmul_nbits_nodes: int = 0, params: int | None = None,
    version: str = "1.0", experiment_id: str = "EXP-CLEAR-001", opset: int = CLEAR_ONNX_OPSET, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not math.isfinite(float(streaming_parity_max_err)):
        raise ValueError("streaming_parity_max_err must be finite")
    meta = {
        "model": "shobdo-clear-v1", "version": str(version), "experiment_id": str(experiment_id), "license": "Apache-2.0",
        "onnx_file": str(onnx_file), "opset": int(opset), "params": int(estimate_clear_param_count(config) if params is None else params),
        "size_bytes": int(size_bytes), "size_kb": round(int(size_bytes) / 1024.0, 2), "size_mb": round(int(size_bytes) / 1e6, 4),
        "conv_integer_nodes": int(conv_integer_nodes), "matmul_nbits_nodes": int(matmul_nbits_nodes),
        "streaming_parity_max_err": float(streaming_parity_max_err),
        "inputs": {"spec_ri": ["batch_size", "frames", 2 * config.n_bins], "cache_in": ["batch_size", config.cache_dim]},
        "outputs": {"clean_ri": ["batch_size", "frames", 2 * config.n_bins], "cache_out": ["batch_size", config.cache_dim]},
        "cache_shapes": {k: list(v) for k, v in config.cache_shapes().items()}, "cache_ram_bytes": config.cache_ram_bytes(dtype_bytes=4),
        "config": config.to_dict(), **(extra or {}),
    }
    return _sanitize_finite_json(meta)


def export_clear_onnx(
    model: Any, onnx_path: str | Path, meta_path: str | Path | None = None, *, max_bytes: int = MAX_CLEAR_ONNX_BYTES,
    max_parity_err: float = MAX_CLEAR_PARITY_ERR, opset: int = CLEAR_ONNX_OPSET, version: str = "1.0",
    experiment_id: str = "EXP-CLEAR-001", extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export ShobdoClearNet to Selective MatMul-INT8 ONNX and verify streaming parity & zero ConvInteger."""
    import numpy as np
    import onnx
    import torch

    cfg, onnx_out = model.config, Path(onnx_path)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    fp32_path, model_cpu = onnx_out.with_suffix(".fp32.tmp.onnx"), model.cpu().eval()

    class _Wrap(torch.nn.Module):
        def __init__(self, core: Any) -> None:
            super().__init__(); self.core = core
        def forward(self, spec_ri: torch.Tensor, cache_in: torch.Tensor):
            return self.core(spec_ri, cache_in)

    torch.onnx.export(
        _Wrap(model_cpu), (torch.randn(1, 1, 2 * cfg.n_bins), torch.zeros(1, cfg.cache_dim)), str(fp32_path),
        input_names=["spec_ri", "cache_in"], output_names=["clean_ri", "cache_out"],
        dynamic_axes={"spec_ri": {0: "batch_size", 1: "frames"}, "cache_in": {0: "batch_size"}, "clean_ri": {0: "batch_size", 1: "frames"}, "cache_out": {0: "batch_size"}},
        opset_version=int(opset), do_constant_folding=True, dynamo=False,
    )
    fp32_sess = _core().create_ort_session(fp32_path, 1)
    probe_spec = (np.random.default_rng(20261216).standard_normal((1, 8, 2 * cfg.n_bins)) * 0.5).astype(np.float32)
    with torch.inference_mode():
        pt_off = model_cpu(torch.from_numpy(probe_spec))[0].numpy()

    def _run_stream(osess: Any) -> Any:
        c, fr = np.zeros((1, cfg.cache_dim), dtype=np.float32), []
        for t in range(probe_spec.shape[1]):
            cr, c = osess.run(None, {"spec_ri": probe_spec[:, t : t + 1, :], "cache_in": c})
            fr.append(cr)
        return np.concatenate(fr, axis=1)

    fp32_st = _run_stream(fp32_sess)
    fp32_err = float(np.max(np.abs(pt_off - fp32_st)))
    if not math.isfinite(fp32_err) or fp32_err > float(max_parity_err):
        raise RuntimeError(f"Clear FP32 streaming parity violated: {fp32_err} > {max_parity_err}")

    root_mm = tuple(
        n.name for n in onnx.load(str(fp32_path)).graph.node
        if n.op_type == "MatMul" and n.name and n.name.count("/") == 1
    )
    excl, op_check, int8_st, det_err, snr_db, cos_sim = [], {}, None, 0.0, 0.0, 0.0
    tiers = (PROTECTED_HEAD_KEYWORDS, PROTECTED_HEAD_KEYWORDS + ("post_fc", "in_proj"))
    for idx_t, kw_tier in enumerate(tiers):
        excl = _core().quantize_selective_matmul_int8(
            fp32_path, onnx_out, exclude_keywords=kw_tier, exact_exclude_nodes=root_mm, matmul_only_excl=False, per_channel=True
        )
        op_check = validate_clear_export_ops((n.op_type for n in onnx.load(str(onnx_out)).graph.node), size_bytes=onnx_out.stat().st_size, max_bytes=max_bytes)
        sess = _core().create_ort_session(onnx_out, 1)
        int8_st = _run_stream(sess)
        det_err = float(np.max(np.abs(int8_st - _run_stream(sess))))
        if not math.isfinite(det_err) or det_err > 1e-6 or tuple(int8_st.shape) != (1, probe_spec.shape[1], 2 * cfg.n_bins):
            raise RuntimeError(f"Clear INT8 streaming check failed: det={det_err}, shape={int8_st.shape}")
        snr_db = round(10.0 * math.log10((float(np.mean(fp32_st ** 2)) + 1e-12) / (float(np.mean((fp32_st - int8_st) ** 2)) + 1e-12)), 2)
        cos_sim = float(np.sum(fp32_st * int8_st) / ((float(np.linalg.norm(fp32_st)) + 1e-12) * (float(np.linalg.norm(int8_st)) + 1e-12)))
        if math.isfinite(snr_db) and not ((snr_db < 25.0 and cos_sim < 0.995) or cos_sim < 0.990):
            break
        if idx_t == len(tiers) - 1:
            raise RuntimeError(f"Clear INT8 vs FP32 degradation too high: snr={snr_db}dB cos={cos_sim}")
    fp32_path.unlink(missing_ok=True)

    params = sum(int(p.numel()) for p in model_cpu.parameters())
    resolved_meta = Path(meta_path) if meta_path is not None else onnx_out.with_name("shobdo-clear-meta.json")
    meta = build_clear_meta_dict(cfg, onnx_file=onnx_out.name, size_bytes=op_check["size_bytes"], streaming_parity_max_err=fp32_err,
                                 conv_integer_nodes=op_check["conv_integer_nodes"], matmul_nbits_nodes=op_check["matmul_nbits_nodes"],
                                 params=params, version=version, experiment_id=experiment_id, opset=opset,
                                 extra={"fp32_stream_parity_max_err": fp32_err, "int8_stream_parity_max_err": det_err, "int8_vs_fp32_snr_db": snr_db, "int8_vs_fp32_cos_sim": round(cos_sim, 6), **(extra_meta or {})})
    _core().write_strict_json(resolved_meta, meta)
    return {**op_check, "params": params, "parity_max_err": fp32_err, "fp32_stream_parity_max_err": fp32_err, "int8_stream_parity_max_err": det_err,
            "int8_vs_fp32_snr_db": snr_db, "int8_vs_fp32_cos_sim": round(cos_sim, 6), "excluded_nodes": len(excl), "onnx_path": str(onnx_out), "meta_path": str(resolved_meta)}
