"""Selective MatMul-only INT8 ONNX exporter for Shobdo Guard v1.0 (<8 MB, 0 ConvInteger, 0 MatMulNBits).

Zero top-level heavy dependencies (torch, onnx, onnxruntime, numpy imported lazily).
"""

from __future__ import annotations

from collections.abc import Iterable
import math
from pathlib import Path
from typing import Any

from shobdo_guard.model import GuardConfig, MAX_GUARD_ONNX_BYTES, estimate_guard_param_count
from shobdo_guard.pii import INTENT_LABELS, PII_BIO_LABELS, SAFETY_LABELS

MAX_GUARD_PARITY_ERR = 1e-4
GUARD_ONNX_OPSET = 17
PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = ("safety_head", "pii_head", "intent_head")


def _core():
    from shobdo import _core
    return _core


def _canonicalize_guard_onnx(onnx_path: Path) -> None:
    _core().dedup_canonicalize_onnx(onnx_path)


def _sanitize_finite_json(obj: Any) -> Any:
    return _core().sanitize_finite_json(obj)


def validate_guard_export_ops(op_types: Iterable[str], *, size_bytes: int, max_bytes: int = MAX_GUARD_ONNX_BYTES) -> dict[str, Any]:
    return _core().validate_edge_onnx_ops("Shobdo Guard", op_types, size_bytes=size_bytes, max_bytes=max_bytes)


def build_guard_meta_dict(
    config: GuardConfig, *, onnx_file: str, size_bytes: int, parity_max_err: float,
    conv_integer_nodes: int = 0, matmul_nbits_nodes: int = 0, params: int | None = None,
    version: str = "1.0", experiment_id: str = "EXP-GUARD-001", opset: int = GUARD_ONNX_OPSET, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not math.isfinite(float(parity_max_err)):
        raise ValueError(f"parity_max_err must be finite, got {parity_max_err!r}")
    meta = {
        "model": "shobdo-guard-v1", "version": str(version), "experiment_id": str(experiment_id), "license": "Apache-2.0",
        "onnx_file": str(onnx_file), "opset": int(opset), "params": int(estimate_guard_param_count(config) if params is None else params),
        "size_bytes": int(size_bytes), "size_mb": round(int(size_bytes) / 1e6, 4),
        "conv_integer_nodes": int(conv_integer_nodes), "matmul_nbits_nodes": int(matmul_nbits_nodes), "parity_max_err": float(parity_max_err),
        "safety_labels": list(SAFETY_LABELS), "pii_bio_labels": list(PII_BIO_LABELS), "intent_labels": list(INTENT_LABELS),
        "inputs": {"byte_ids": ["batch", "seq_len"], "ngram_ids": ["batch", "seq_len"], "attention_mask": ["batch", "seq_len"]},
        "outputs": {"safety_logits": ["batch", config.n_safety_classes], "pii_logits": ["batch", "seq_len", config.n_pii_tags], "intent_logits": ["batch", config.n_intent_classes]},
        "config": config.to_dict(), **(extra or {}),
    }
    return _sanitize_finite_json(meta)


def export_guard_onnx(
    model: Any, out_onnx_path: str | Path, meta_path: str | Path | None = None, *, opset: int = GUARD_ONNX_OPSET,
    max_bytes: int = MAX_GUARD_ONNX_BYTES, max_parity_err: float = MAX_GUARD_PARITY_ERR, keep_fp32: bool = False,
    version: str = "1.0", experiment_id: str = "EXP-GUARD-001", extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import numpy as np
    import onnx
    import torch

    out_int8 = Path(out_onnx_path)
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    resolved_meta = Path(meta_path) if meta_path is not None else (out_int8.parent / "shobdo-guard-meta.json")
    cfg: GuardConfig = model.config
    model = model.cpu().eval()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite weights detected in ShobdoGuardNet prior to ONNX export")

    fp32_path, seq_demo = out_int8.with_suffix(".fp32.onnx"), min(32, cfg.max_seq_len)
    with torch.no_grad():
        torch.onnx.export(
            model, (torch.randint(1, cfg.byte_vocab_size, (2, seq_demo)), torch.randint(1, cfg.ngram_buckets, (2, seq_demo)), torch.ones((2, seq_demo))),
            str(fp32_path), input_names=["byte_ids", "ngram_ids", "attention_mask"], output_names=["safety_logits", "pii_logits", "intent_logits"],
            dynamic_axes={"byte_ids": {0: "batch", 1: "seq_len"}, "ngram_ids": {0: "batch", 1: "seq_len"}, "attention_mask": {0: "batch", 1: "seq_len"},
                          "safety_logits": {0: "batch"}, "pii_logits": {0: "batch", 1: "seq_len"}, "intent_logits": {0: "batch"}},
            opset_version=int(opset), do_constant_folding=True, dynamo=False,
        )
    _core().quantize_selective_matmul_int8(fp32_path, out_int8, exclude_keywords=PROTECTED_HEAD_KEYWORDS, per_channel=True)
    fp32_size_bytes = fp32_path.stat().st_size

    fp32_sess, int8_sess = _core().create_ort_session(fp32_path, 1), _core().create_ort_session(out_int8, 1)
    rng, worst = np.random.default_rng(42), 0.0
    for plen in (16, min(64, cfg.max_seq_len)):
        b_np, g_np, m_np = rng.integers(1, cfg.byte_vocab_size, (1, plen), dtype=np.int64), rng.integers(1, cfg.ngram_buckets, (1, plen), dtype=np.int64), np.ones((1, plen), dtype=np.float32)
        with torch.inference_mode():
            pt_outs = model(torch.from_numpy(b_np), torch.from_numpy(g_np), torch.from_numpy(m_np))
        feed = {"byte_ids": b_np, "ngram_ids": g_np, "attention_mask": m_np}
        o_outs, i_outs = fp32_sess.run(None, feed), int8_sess.run(None, feed)
        if any(not np.all(np.isfinite(arr)) for arr in i_outs):
            raise RuntimeError("Non-finite output produced by Shobdo Guard INT8 ONNX session")
        worst = max(worst, *(float(np.abs(pt.numpy() - o).max()) for pt, o in zip(pt_outs, o_outs)))
    if not math.isfinite(worst) or worst > float(max_parity_err):
        raise RuntimeError(f"Shobdo Guard ONNX FP32 parity violated: {worst:.3e} > {max_parity_err:.3e}")
    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)
    i8_m = onnx.load(str(out_int8))
    onnx.checker.check_model(i8_m)
    gate = validate_guard_export_ops([n.op_type for n in i8_m.graph.node], size_bytes=out_int8.stat().st_size, max_bytes=max_bytes)
    n_params = int(sum(int(p.numel()) for p in model.parameters()))
    meta = build_guard_meta_dict(cfg, onnx_file=out_int8.name, size_bytes=gate["size_bytes"], parity_max_err=worst,
                                 conv_integer_nodes=gate["conv_integer_nodes"], matmul_nbits_nodes=gate["matmul_nbits_nodes"],
                                 params=n_params, version=version, experiment_id=experiment_id, opset=opset, extra=extra_meta)
    _core().write_strict_json(resolved_meta, meta)
    return {**gate, "fp32_size_bytes": int(fp32_size_bytes), "params": n_params, "parity_max_err": worst, "onnx_path": str(out_int8), "meta_path": str(resolved_meta)}


__all__ = ["GUARD_ONNX_OPSET", "MAX_GUARD_ONNX_BYTES", "MAX_GUARD_PARITY_ERR", "PROTECTED_HEAD_KEYWORDS",
           "build_guard_meta_dict", "export_guard_onnx", "validate_guard_export_ops"]
