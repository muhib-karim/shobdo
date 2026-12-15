"""Selective MatMul-only INT8 ONNX exporter for Shobdo Pulse v1.0 (<500 KB, 0 ConvInteger, 0 MatMulNBits)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from shobdo_pulse.model import PulseConfig, estimate_pulse_param_count

MAX_PULSE_ONNX_BYTES = 512_000  # Strictly < 500 KiB (< 512,000 B)
MAX_PULSE_PARITY_ERR = 1e-4
PULSE_ONNX_OPSET = 17
PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = (
    "speech_head",
    "endpoint_head",
    "accent_head",
    "snr_head",
)


def validate_pulse_export_ops(
    op_types: Iterable[str],
    *,
    size_bytes: int,
    max_bytes: int = MAX_PULSE_ONNX_BYTES,
) -> dict[str, Any]:
    """Fail closed if ConvInteger/MatMulNBits appear or Pulse ONNX reaches/exceeds 512,000 bytes."""
    ops = [str(op) for op in op_types]
    hist = Counter(ops)
    conv_int = int(hist.get("ConvInteger", 0))
    matmul_nbits = int(hist.get("MatMulNBits", 0))
    if conv_int > 0:
        raise ValueError(
            f"Shobdo Pulse ONNX must NOT contain ConvInteger (found {conv_int}; fails WASM/WebGPU/NNAPI)"
        )
    if matmul_nbits > 0:
        raise ValueError(
            f"Shobdo Pulse ONNX must NOT contain MatMulNBits (found {matmul_nbits}; violates opset-17 edge contract)"
        )
    sz = int(size_bytes)
    cap = int(max_bytes)
    if sz <= 0:
        raise ValueError(f"Shobdo Pulse ONNX size_bytes must be positive, got {sz}")
    if sz >= cap:
        raise ValueError(
            f"Shobdo Pulse ONNX must be strictly < {cap:,} bytes (<500 KB), got {sz:,} bytes ({sz / 1024.0:.2f} KB)"
        )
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
            raise ValueError(f"Non-finite float encountered during strict JSON serialization: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite_json(v) for v in obj]
    return obj


def build_pulse_meta_dict(
    config: PulseConfig,
    *,
    onnx_file: str,
    size_bytes: int,
    streaming_parity_max_err: float,
    conv_integer_nodes: int = 0,
    matmul_nbits_nodes: int = 0,
    params: int | None = None,
    mel_mean: Sequence[float] | None = None,
    mel_inv_std: Sequence[float] | None = None,
    version: str = "1.0",
    experiment_id: str = "EXP-VAD-001",
    opset: int = PULSE_ONNX_OPSET,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build strict finite `shobdo-pulse-meta.json` metadata dictionary."""
    if not math.isfinite(float(streaming_parity_max_err)):
        raise ValueError(f"streaming_parity_max_err must be finite, got {streaming_parity_max_err!r}")
    meta: dict[str, Any] = {
        "model": "shobdo-pulse-v1",
        "version": str(version),
        "experiment_id": str(experiment_id),
        "license": "Apache-2.0",
        "onnx_file": str(onnx_file),
        "opset": int(opset),
        "params": int(estimate_pulse_param_count(config) if params is None else params),
        "size_bytes": int(size_bytes),
        "size_kb": round(int(size_bytes) / 1024.0, 2),
        "conv_integer_nodes": int(conv_integer_nodes),
        "matmul_nbits_nodes": int(matmul_nbits_nodes),
        "streaming_parity_max_err": float(streaming_parity_max_err),
        "inputs": {
            "mel": [1, 1, config.n_mels],
            "cache_in": [1, config.cache_dim],
        },
        "outputs": {
            "speech_prob": [1, 1],
            "endpoint_prob": [1, 1],
            "accent_logits": [1, 1, config.n_accent_classes],
            "snr_est_db": [1, 1],
            "cache_out": [1, config.cache_dim],
        },
        "cache_shapes": {k: list(v) for k, v in config.cache_shapes().items()},
        "cache_ram_bytes": config.cache_ram_bytes(dtype_bytes=4),
        "config": config.to_dict(),
    }
    if mel_mean is not None and mel_inv_std is not None:
        meta["mel_mean"] = [round(float(v), 6) for v in mel_mean]
        meta["mel_inv_std"] = [round(float(v), 6) for v in mel_inv_std]
    if extra:
        meta.update(extra)
    return _sanitize_finite_json(meta)


def _canonicalize_pulse_onnx(onnx_path: Path) -> None:
    """Strip Identity wrappers and deduplicate identical initializers before/after quantization."""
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


def verify_pulse_streaming_parity(
    model: Any,
    *,
    n_frames: int = 32,
    max_err: float = MAX_PULSE_PARITY_ERR,
    seed: int = 42,
) -> float:
    """Verify 1-frame streaming (`cache_in -> cache_out`) matches full batch forward within `<= max_err`."""
    import torch

    cfg: PulseConfig = model.config
    model = model.cpu().eval()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    probe = torch.randn(1, int(n_frames), cfg.n_mels, generator=gen, dtype=torch.float32)

    with torch.inference_mode():
        b_sp, b_ep, b_acc, b_snr = model(probe, None)
        cache = torch.zeros(1, cfg.cache_dim, dtype=torch.float32)
        s_sp_list, s_ep_list, s_acc_list, s_snr_list = [], [], [], []
        for t in range(int(n_frames)):
            sp, ep, acc, snr, cache = model(probe[:, t : t + 1, :], cache)
            s_sp_list.append(sp)
            s_ep_list.append(ep)
            s_acc_list.append(acc)
            s_snr_list.append(snr)
        diffs = [
            float((b_sp - torch.cat(s_sp_list, dim=1)).abs().max().item()),
            float((b_ep - torch.cat(s_ep_list, dim=1)).abs().max().item()),
            float((b_acc - torch.cat(s_acc_list, dim=1)).abs().max().item()),
            float((b_snr - torch.cat(s_snr_list, dim=1)).abs().max().item()),
        ]
    worst = max(diffs)
    if not math.isfinite(worst) or worst > float(max_err):
        raise RuntimeError(
            f"Shobdo Pulse streaming-vs-batch parity violated: max_err={worst:.3e} > {max_err:.3e} (diffs={diffs})"
        )
    return worst


def export_pulse_streaming_onnx(
    model: Any,
    out_onnx_path: str | Path,
    meta_path: str | Path | None = None,
    *,
    opset: int = PULSE_ONNX_OPSET,
    max_bytes: int = MAX_PULSE_ONNX_BYTES,
    max_parity_err: float = MAX_PULSE_PARITY_ERR,
    keep_fp32: bool = False,
    mel_mean: Sequence[float] | None = None,
    mel_inv_std: Sequence[float] | None = None,
    version: str = "1.0",
    experiment_id: str = "EXP-VAD-001",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export opset-17 FP32 + Selective-INT8 streaming ONNX (<500 KB, 0 ConvInteger) and write meta JSON."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch

    out_int8 = Path(out_onnx_path)
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    resolved_meta = Path(meta_path) if meta_path is not None else (out_int8.parent / "shobdo-pulse-meta.json")
    resolved_meta.parent.mkdir(parents=True, exist_ok=True)

    cfg: PulseConfig = model.config
    model = model.cpu().eval()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite weights detected in ShobdoPulseNet prior to ONNX export")

    parity_err = verify_pulse_streaming_parity(model, n_frames=32, max_err=max_parity_err)

    fp32_path = out_int8.with_suffix(".fp32.onnx")
    dummy_mel = torch.zeros(1, 1, cfg.n_mels, dtype=torch.float32)
    dummy_cache = torch.zeros(1, cfg.cache_dim, dtype=torch.float32)
    in_names = ["mel", "cache_in"]
    out_names = ["speech_prob", "endpoint_prob", "accent_logits", "snr_est_db", "cache_out"]

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_mel, dummy_cache),
            str(fp32_path),
            input_names=in_names,
            output_names=out_names,
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )
    _canonicalize_pulse_onnx(fp32_path)
    fp32_size_bytes = fp32_path.stat().st_size

    # Selective-INT8 quantization: quantize MatMul ONLY (protecting all Conv layers -> 0 ConvInteger
    # and protecting tiny final output heads for calibrated probabilities & SNR estimation).
    fp32_graph = onnx.load(str(fp32_path))
    exclude = [
        n.name
        for n in fp32_graph.graph.node
        if n.op_type == "MatMul" and any(k in n.name for k in PROTECTED_HEAD_KEYWORDS)
    ]
    quantize_dynamic(
        str(fp32_path),
        str(out_int8),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul"],
        nodes_to_exclude=exclude,
    )
    _canonicalize_pulse_onnx(out_int8)

    # Verify ONNX FP32 streaming parity vs PyTorch and smoke-test INT8 session finiteness.
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    fp32_sess = ort.InferenceSession(str(fp32_path), opts, providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(out_int8), opts, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(1234)
    probe_np = rng.standard_normal((1, 16, cfg.n_mels), dtype=np.float32)
    cache_ort = np.zeros((1, cfg.cache_dim), dtype=np.float32)
    cache_i8 = np.zeros((1, cfg.cache_dim), dtype=np.float32)
    ort_sp_list, ort_ep_list, ort_acc_list, ort_snr_list = [], [], [], []
    with torch.inference_mode():
        pt_sp, pt_ep, pt_acc, pt_snr = model(torch.from_numpy(probe_np), None)
    for t in range(probe_np.shape[1]):
        step_mel = probe_np[:, t : t + 1, :]
        o_sp, o_ep, o_acc, o_snr, cache_ort = fp32_sess.run(None, {"mel": step_mel, "cache_in": cache_ort})
        i_sp, i_ep, i_acc, i_snr, cache_i8 = int8_sess.run(None, {"mel": step_mel, "cache_in": cache_i8})
        for arr in (i_sp, i_ep, i_acc, i_snr, cache_i8):
            if not np.all(np.isfinite(arr)):
                raise RuntimeError("Non-finite output produced by quantized Shobdo Pulse INT8 ONNX session")
        ort_sp_list.append(o_sp)
        ort_ep_list.append(o_ep)
        ort_acc_list.append(o_acc)
        ort_snr_list.append(o_snr)

    ort_parity_err = max(
        float(np.abs(pt_sp.numpy() - np.concatenate(ort_sp_list, axis=1)).max()),
        float(np.abs(pt_ep.numpy() - np.concatenate(ort_ep_list, axis=1)).max()),
        float(np.abs(pt_acc.numpy() - np.concatenate(ort_acc_list, axis=1)).max()),
        float(np.abs(pt_snr.numpy() - np.concatenate(ort_snr_list, axis=1)).max()),
    )
    worst_parity = max(parity_err, ort_parity_err)
    if worst_parity > float(max_parity_err):
        raise RuntimeError(
            f"Shobdo Pulse ONNX streaming parity violated: {worst_parity:.3e} > {max_parity_err:.3e}"
        )

    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)

    int8_model = onnx.load(str(out_int8))
    onnx.checker.check_model(int8_model)
    gate = validate_pulse_export_ops(
        [n.op_type for n in int8_model.graph.node],
        size_bytes=out_int8.stat().st_size,
        max_bytes=max_bytes,
    )
    n_params = int(sum(int(p.numel()) for p in model.parameters()))
    meta = build_pulse_meta_dict(
        cfg,
        onnx_file=out_int8.name,
        size_bytes=gate["size_bytes"],
        streaming_parity_max_err=worst_parity,
        conv_integer_nodes=gate["conv_integer_nodes"],
        matmul_nbits_nodes=gate["matmul_nbits_nodes"],
        params=n_params,
        mel_mean=mel_mean,
        mel_inv_std=mel_inv_std,
        version=version,
        experiment_id=experiment_id,
        opset=opset,
        extra=extra_meta,
    )
    resolved_meta.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        **gate,
        "fp32_size_bytes": int(fp32_size_bytes),
        "params": n_params,
        "streaming_parity_max_err": worst_parity,
        "onnx_path": str(out_int8),
        "meta_path": str(resolved_meta),
    }


__all__ = [
    "MAX_PULSE_ONNX_BYTES",
    "MAX_PULSE_PARITY_ERR",
    "PROTECTED_HEAD_KEYWORDS",
    "PULSE_ONNX_OPSET",
    "build_pulse_meta_dict",
    "export_pulse_streaming_onnx",
    "validate_pulse_export_ops",
    "verify_pulse_streaming_parity",
]
