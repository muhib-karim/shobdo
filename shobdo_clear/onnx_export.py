"""Selective MatMul-only INT8 ONNX exporter for Shobdo Clear v1.0 (<2.5 MB, 0 ConvInteger)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from shobdo_clear.config import (
    CLEAR_ONNX_OPSET,
    MAX_CLEAR_ONNX_BYTES,
    MAX_CLEAR_PARITY_ERR,
    ClearConfig,
    estimate_clear_param_count,
)

PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = ("crm_head", "mag_gain_head")


def validate_clear_export_ops(
    op_types: Iterable[str],
    *,
    size_bytes: int,
    max_bytes: int = MAX_CLEAR_ONNX_BYTES,
) -> dict[str, Any]:
    ops = [str(op) for op in op_types]
    hist = Counter(ops)
    conv_int = int(hist.get("ConvInteger", 0))
    matmul_nbits = int(hist.get("MatMulNBits", 0))
    if conv_int > 0:
        raise ValueError(f"Shobdo Clear ONNX must NOT contain ConvInteger (found {conv_int})")
    if matmul_nbits > 0:
        raise ValueError(f"Shobdo Clear ONNX must NOT contain MatMulNBits (found {matmul_nbits})")
    sz = int(size_bytes)
    cap = int(max_bytes)
    if sz <= 0 or sz >= cap:
        raise ValueError(f"Shobdo Clear ONNX must be in (0, {cap:,}) bytes, got {sz:,}")
    return {
        "ok": True,
        "size_bytes": sz,
        "size_kb": round(sz / 1024.0, 2),
        "size_mb": round(sz / 1e6, 4),
        "conv_integer_nodes": conv_int,
        "matmul_nbits_nodes": matmul_nbits,
        "matmul_integer_nodes": int(hist.get("MatMulInteger", 0)),
        "dynamic_quantize_nodes": int(hist.get("DynamicQuantizeLinear", 0)),
        "conv_nodes": int(hist.get("Conv", 0)),
        "total_nodes": len(ops),
        "op_histogram": dict(sorted(hist.items())),
    }


def _sanitize_finite_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in Clear JSON: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite_json(v) for v in obj]
    return obj


def build_clear_meta_dict(
    config: ClearConfig,
    *,
    onnx_file: str,
    size_bytes: int,
    streaming_parity_max_err: float,
    conv_integer_nodes: int = 0,
    matmul_nbits_nodes: int = 0,
    params: int | None = None,
    version: str = "1.0",
    experiment_id: str = "EXP-CLEAR-001",
    opset: int = CLEAR_ONNX_OPSET,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not math.isfinite(float(streaming_parity_max_err)):
        raise ValueError("streaming_parity_max_err must be finite")
    meta: dict[str, Any] = {
        "model": "shobdo-clear-v1",
        "version": str(version),
        "experiment_id": str(experiment_id),
        "license": "Apache-2.0",
        "onnx_file": str(onnx_file),
        "opset": int(opset),
        "params": int(estimate_clear_param_count(config) if params is None else params),
        "size_bytes": int(size_bytes),
        "size_kb": round(int(size_bytes) / 1024.0, 2),
        "size_mb": round(int(size_bytes) / 1e6, 4),
        "conv_integer_nodes": int(conv_integer_nodes),
        "matmul_nbits_nodes": int(matmul_nbits_nodes),
        "streaming_parity_max_err": float(streaming_parity_max_err),
        "inputs": {"spec_ri": ["batch_size", "frames", 2 * config.n_bins], "cache_in": ["batch_size", config.cache_dim]},
        "outputs": {"clean_ri": ["batch_size", "frames", 2 * config.n_bins], "cache_out": ["batch_size", config.cache_dim]},
        "cache_shapes": {k: list(v) for k, v in config.cache_shapes().items()},
        "cache_ram_bytes": config.cache_ram_bytes(dtype_bytes=4),
        "config": config.to_dict(),
    }
    if extra:
        meta.update(extra)
    return _sanitize_finite_json(meta)


def _canonicalize_onnx(onnx_path: Path) -> None:
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    id_map = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Identity"}

    def _resolve(name: str) -> str:
        seen: set[str] = set()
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
    seen_hash: dict[tuple[str, tuple[int, ...], str], str] = {}
    dedup: dict[str, str] = {}
    final_inits = []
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


def export_clear_onnx(
    model: Any,
    onnx_path: str | Path,
    meta_path: str | Path | None = None,
    *,
    max_bytes: int = MAX_CLEAR_ONNX_BYTES,
    max_parity_err: float = MAX_CLEAR_PARITY_ERR,
    opset: int = CLEAR_ONNX_OPSET,
    version: str = "1.0",
    experiment_id: str = "EXP-CLEAR-001",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export ShobdoClearNet to Selective MatMul-INT8 ONNX and verify streaming parity & zero ConvInteger."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch

    cfg = model.config
    onnx_out = Path(onnx_path)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    fp32_path = onnx_out.with_suffix(".fp32.tmp.onnx")
    model_cpu = model.cpu().eval()

    dummy_spec = torch.randn(1, 1, 2 * cfg.n_bins, dtype=torch.float32)
    dummy_cache = torch.zeros(1, cfg.cache_dim, dtype=torch.float32)

    class _ClearExportWrapper(torch.nn.Module):
        def __init__(self, core: Any) -> None:
            super().__init__()
            self.core = core

        def forward(self, spec_ri: torch.Tensor, cache_in: torch.Tensor):
            return self.core(spec_ri, cache_in)

    torch.onnx.export(
        _ClearExportWrapper(model_cpu),
        (dummy_spec, dummy_cache),
        str(fp32_path),
        input_names=["spec_ri", "cache_in"],
        output_names=["clean_ri", "cache_out"],
        dynamic_axes={
            "spec_ri": {0: "batch_size", 1: "frames"},
            "cache_in": {0: "batch_size"},
            "clean_ri": {0: "batch_size", 1: "frames"},
            "cache_out": {0: "batch_size"},
        },
        opset_version=int(opset),
        do_constant_folding=True,
        dynamo=False,
    )
    _canonicalize_onnx(fp32_path)
    fp32_model = onnx.load(str(fp32_path))
    exclude_nodes = [
        n.name for n in fp32_model.graph.node
        if n.name and any(kw in n.name for kw in PROTECTED_HEAD_KEYWORDS)
    ]
    quantize_dynamic(
        str(fp32_path),
        str(onnx_out),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QUInt8,
        nodes_to_exclude=exclude_nodes,
    )
    _canonicalize_onnx(onnx_out)

    q_model = onnx.load(str(onnx_out))
    op_check = validate_clear_export_ops(
        (n.op_type for n in q_model.graph.node),
        size_bytes=onnx_out.stat().st_size,
        max_bytes=max_bytes,
    )

    # Two-stage ONNX verification BEFORE removing fp32_path:
    # 1) FP32 ONNX streaming vs PyTorch FP32 offline (<= 1e-4)
    # 2) INT8 ONNX streaming vs INT8 ONNX offline (<= 1e-4) AND INT8 vs FP32 SNR >= 25 dB (cos >= 0.995)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    fp32_sess = ort.InferenceSession(str(fp32_path), opts, providers=["CPUExecutionProvider"])
    sess = ort.InferenceSession(str(onnx_out), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20261216)
    probe_spec = (rng.standard_normal((1, 8, 2 * cfg.n_bins)) * 0.5).astype(np.float32)
    with torch.inference_mode():
        pt_off = model_cpu(torch.from_numpy(probe_spec))[0].numpy()

    def _run_stream(ort_sess: Any) -> Any:
        cache = np.zeros((1, cfg.cache_dim), dtype=np.float32)
        frames = []
        for t in range(probe_spec.shape[1]):
            cr, cache = ort_sess.run(None, {"spec_ri": probe_spec[:, t : t + 1, :], "cache_in": cache})
            frames.append(cr)
        return np.concatenate(frames, axis=1)

    fp32_st = _run_stream(fp32_sess)
    fp32_stream_parity = float(np.max(np.abs(pt_off - fp32_st)))
    if not math.isfinite(fp32_stream_parity) or fp32_stream_parity > float(max_parity_err):
        raise RuntimeError(f"Clear FP32 streaming parity violated: {fp32_stream_parity} > {max_parity_err}")

    zero_cache = np.zeros((1, cfg.cache_dim), dtype=np.float32)
    int8_off = sess.run(None, {"spec_ri": probe_spec, "cache_in": zero_cache})[0]
    int8_st = _run_stream(sess)
    int8_stream_parity = float(np.max(np.abs(int8_off - int8_st)))
    if not math.isfinite(int8_stream_parity) or int8_stream_parity > float(max_parity_err):
        raise RuntimeError(f"Clear INT8 streaming parity violated: {int8_stream_parity} > {max_parity_err}")

    diff_pwr = float(np.mean((fp32_st - int8_st) ** 2)) + 1e-12
    sig_pwr = float(np.mean(fp32_st ** 2)) + 1e-12
    int8_vs_fp32_snr_db = round(10.0 * math.log10(sig_pwr / diff_pwr), 2)
    n_f = float(np.linalg.norm(fp32_st)) + 1e-12
    n_q = float(np.linalg.norm(int8_st)) + 1e-12
    cos_sim = float(np.sum(fp32_st * int8_st) / (n_f * n_q))
    if not math.isfinite(int8_vs_fp32_snr_db) or (int8_vs_fp32_snr_db < 25.0 and cos_sim < 0.995):
        raise RuntimeError(f"Clear INT8 vs FP32 degradation too high: snr={int8_vs_fp32_snr_db}dB cos={cos_sim}")

    fp32_path.unlink(missing_ok=True)
    parity_max_err = max(fp32_stream_parity, int8_stream_parity)

    params = sum(int(p.numel()) for p in model_cpu.parameters())
    resolved_meta = Path(meta_path) if meta_path is not None else onnx_out.with_name("shobdo-clear-meta.json")
    meta = build_clear_meta_dict(
        cfg,
        onnx_file=onnx_out.name,
        size_bytes=op_check["size_bytes"],
        streaming_parity_max_err=parity_max_err,
        conv_integer_nodes=op_check["conv_integer_nodes"],
        matmul_nbits_nodes=op_check["matmul_nbits_nodes"],
        params=params,
        version=version,
        experiment_id=experiment_id,
        opset=opset,
        extra={
            "fp32_stream_parity_max_err": fp32_stream_parity,
            "int8_stream_parity_max_err": int8_stream_parity,
            "int8_vs_fp32_snr_db": int8_vs_fp32_snr_db,
            "int8_vs_fp32_cos_sim": round(cos_sim, 6),
            **(extra_meta or {}),
        },
    )
    resolved_meta.parent.mkdir(parents=True, exist_ok=True)
    resolved_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {
        **op_check,
        "params": params,
        "parity_max_err": parity_max_err,
        "fp32_stream_parity_max_err": fp32_stream_parity,
        "int8_stream_parity_max_err": int8_stream_parity,
        "int8_vs_fp32_snr_db": int8_vs_fp32_snr_db,
        "int8_vs_fp32_cos_sim": round(cos_sim, 6),
        "excluded_nodes": len(exclude_nodes),
        "onnx_path": str(onnx_out),
        "meta_path": str(resolved_meta),
    }
