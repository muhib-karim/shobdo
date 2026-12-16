"""Selective MatMul-only INT8 ONNX exporter for Shobdo Pulse v1.0 (<500 KB, 0 ConvInteger, 0 MatMulNBits)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from pathlib import Path
from typing import Any

from shobdo_pulse.model import PulseConfig, estimate_pulse_param_count

MAX_PULSE_ONNX_BYTES = 512_000
MAX_PULSE_PARITY_ERR = 1e-4
PULSE_ONNX_OPSET = 17
PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = ("speech_head", "endpoint_head", "accent_head", "snr_head")


def _core():
    from shobdo import _core
    return _core


def _canonicalize_pulse_onnx(onnx_path: Path) -> None:
    _core().dedup_canonicalize_onnx(onnx_path)


def _sanitize_finite_json(obj: Any) -> Any:
    return _core().sanitize_finite_json(obj)


def validate_pulse_export_ops(op_types: Iterable[str], *, size_bytes: int, max_bytes: int = MAX_PULSE_ONNX_BYTES) -> dict[str, Any]:
    return _core().validate_edge_onnx_ops("Shobdo Pulse", op_types, size_bytes=size_bytes, max_bytes=max_bytes)


def build_pulse_meta_dict(
    config: PulseConfig, *, onnx_file: str, size_bytes: int, streaming_parity_max_err: float,
    conv_integer_nodes: int = 0, matmul_nbits_nodes: int = 0, params: int | None = None,
    mel_mean: Sequence[float] | None = None, mel_inv_std: Sequence[float] | None = None,
    version: str = "1.0", experiment_id: str = "EXP-VAD-001", opset: int = PULSE_ONNX_OPSET, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not math.isfinite(float(streaming_parity_max_err)):
        raise ValueError(f"streaming_parity_max_err must be finite, got {streaming_parity_max_err!r}")
    meta: dict[str, Any] = {
        "model": "shobdo-pulse-v1", "version": str(version), "experiment_id": str(experiment_id), "license": "Apache-2.0",
        "onnx_file": str(onnx_file), "opset": int(opset), "params": int(estimate_pulse_param_count(config) if params is None else params),
        "size_bytes": int(size_bytes), "size_kb": round(int(size_bytes) / 1024.0, 2),
        "conv_integer_nodes": int(conv_integer_nodes), "matmul_nbits_nodes": int(matmul_nbits_nodes),
        "streaming_parity_max_err": float(streaming_parity_max_err),
        "inputs": {"mel": [1, 1, config.n_mels], "cache_in": [1, config.cache_dim]},
        "outputs": {"speech_prob": [1, 1], "endpoint_prob": [1, 1], "accent_logits": [1, 1, config.n_accent_classes], "snr_est_db": [1, 1], "cache_out": [1, config.cache_dim]},
        "cache_shapes": {k: list(v) for k, v in config.cache_shapes().items()}, "cache_ram_bytes": config.cache_ram_bytes(dtype_bytes=4),
        "config": config.to_dict(),
    }
    if mel_mean is not None and mel_inv_std is not None:
        meta["mel_mean"], meta["mel_inv_std"] = [round(float(v), 6) for v in mel_mean], [round(float(v), 6) for v in mel_inv_std]
    if extra:
        meta.update(extra)
    return _sanitize_finite_json(meta)


def verify_pulse_streaming_parity(model: Any, *, n_frames: int = 32, max_err: float = MAX_PULSE_PARITY_ERR, seed: int = 42) -> float:
    import torch

    cfg: PulseConfig = model.config
    model = model.cpu().eval()
    probe = torch.randn(1, int(n_frames), cfg.n_mels, generator=torch.Generator("cpu").manual_seed(int(seed)), dtype=torch.float32)
    with torch.inference_mode():
        b_outs = model(probe, None)
        cache, step_lists = torch.zeros(1, cfg.cache_dim, dtype=torch.float32), ([], [], [], [])
        for t in range(int(n_frames)):
            *steps, cache = model(probe[:, t : t + 1, :], cache)
            for lst, v in zip(step_lists, steps):
                lst.append(v)
        diffs = [float((bo - torch.cat(lst, dim=1)).abs().max().item()) for bo, lst in zip(b_outs, step_lists)]
    if not math.isfinite(worst := max(diffs)) or worst > float(max_err):
        raise RuntimeError(f"Shobdo Pulse streaming-vs-batch parity violated: max_err={worst:.3e} > {max_err:.3e} (diffs={diffs})")
    return worst


def export_pulse_streaming_onnx(
    model: Any, out_onnx_path: str | Path, meta_path: str | Path | None = None, *, opset: int = PULSE_ONNX_OPSET,
    max_bytes: int = MAX_PULSE_ONNX_BYTES, max_parity_err: float = MAX_PULSE_PARITY_ERR, keep_fp32: bool = False,
    mel_mean: Sequence[float] | None = None, mel_inv_std: Sequence[float] | None = None,
    version: str = "1.0", experiment_id: str = "EXP-VAD-001", extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import numpy as np
    import onnx
    import torch

    out_int8 = Path(out_onnx_path)
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    resolved_meta = Path(meta_path) if meta_path is not None else (out_int8.parent / "shobdo-pulse-meta.json")
    cfg: PulseConfig = model.config
    model = model.cpu().eval()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite weights detected in ShobdoPulseNet prior to ONNX export")

    parity_err = verify_pulse_streaming_parity(model, n_frames=32, max_err=max_parity_err)
    fp32_path = out_int8.with_suffix(".fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(model, (torch.zeros(1, 1, cfg.n_mels), torch.zeros(1, cfg.cache_dim)), str(fp32_path), input_names=["mel", "cache_in"],
                          output_names=["speech_prob", "endpoint_prob", "accent_logits", "snr_est_db", "cache_out"], opset_version=int(opset), do_constant_folding=True, dynamo=False)
    _core().quantize_selective_matmul_int8(fp32_path, out_int8, exclude_keywords=PROTECTED_HEAD_KEYWORDS, per_channel=True)
    fp32_size_bytes = fp32_path.stat().st_size

    fp32_sess, int8_sess = _core().create_ort_session(fp32_path, 1), _core().create_ort_session(out_int8, 1)
    probe_np = np.random.default_rng(1234).standard_normal((1, 16, cfg.n_mels), dtype=np.float32)
    c_ort, c_i8, ort_lists = np.zeros((1, cfg.cache_dim), dtype=np.float32), np.zeros((1, cfg.cache_dim), dtype=np.float32), ([], [], [], [])
    with torch.inference_mode():
        pt_outs = model(torch.from_numpy(probe_np), None)
    for t in range(probe_np.shape[1]):
        sm = probe_np[:, t : t + 1, :]
        *o_s, c_ort = fp32_sess.run(None, {"mel": sm, "cache_in": c_ort})
        *i_s, c_i8 = int8_sess.run(None, {"mel": sm, "cache_in": c_i8})
        if any(not np.all(np.isfinite(arr)) for arr in (*i_s, c_i8)):
            raise RuntimeError("Non-finite output produced by quantized Shobdo Pulse INT8 ONNX session")
        for lst, v in zip(ort_lists, o_s):
            lst.append(v)
    worst = max(parity_err, *(float(np.abs(pt.numpy() - np.concatenate(lst, axis=1)).max()) for pt, lst in zip(pt_outs, ort_lists)))
    if worst > float(max_parity_err):
        raise RuntimeError(f"Shobdo Pulse ONNX streaming parity violated: {worst:.3e} > {max_parity_err:.3e}")
    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)
    i8_m = onnx.load(str(out_int8))
    onnx.checker.check_model(i8_m)
    gate = validate_pulse_export_ops([n.op_type for n in i8_m.graph.node], size_bytes=out_int8.stat().st_size, max_bytes=max_bytes)
    n_params = int(sum(int(p.numel()) for p in model.parameters()))
    meta = build_pulse_meta_dict(cfg, onnx_file=out_int8.name, size_bytes=gate["size_bytes"], streaming_parity_max_err=worst,
                                 conv_integer_nodes=gate["conv_integer_nodes"], matmul_nbits_nodes=gate["matmul_nbits_nodes"], params=n_params,
                                 mel_mean=mel_mean, mel_inv_std=mel_inv_std, version=version, experiment_id=experiment_id, opset=opset, extra=extra_meta)
    _core().write_strict_json(resolved_meta, meta)
    return {**gate, "fp32_size_bytes": int(fp32_size_bytes), "params": n_params, "streaming_parity_max_err": worst, "onnx_path": str(out_int8), "meta_path": str(resolved_meta)}


__all__ = ["MAX_PULSE_ONNX_BYTES", "MAX_PULSE_PARITY_ERR", "PROTECTED_HEAD_KEYWORDS", "PULSE_ONNX_OPSET",
           "build_pulse_meta_dict", "export_pulse_streaming_onnx", "validate_pulse_export_ops", "verify_pulse_streaming_parity"]
