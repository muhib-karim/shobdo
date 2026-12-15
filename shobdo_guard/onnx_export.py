"""Selective MatMul-only INT8 ONNX exporter for Shobdo Guard v1.0 (<8 MB, 0 ConvInteger, 0 MatMulNBits).

License: Apache-2.0.
Zero top-level heavy dependencies (torch, onnx, onnxruntime, numpy imported lazily).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from shobdo_guard.model import (
    GuardConfig,
    MAX_GUARD_ONNX_BYTES,
    estimate_guard_param_count,
)
from shobdo_guard.pii import INTENT_LABELS, PII_BIO_LABELS, SAFETY_LABELS

MAX_GUARD_PARITY_ERR = 1e-4
GUARD_ONNX_OPSET = 17
PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = (
    "safety_head",
    "pii_head",
    "intent_head",
)


def validate_guard_export_ops(
    op_types: Iterable[str],
    *,
    size_bytes: int,
    max_bytes: int = MAX_GUARD_ONNX_BYTES,
) -> dict[str, Any]:
    """Fail closed if ConvInteger/MatMulNBits appear or Guard ONNX reaches/exceeds 8 MB."""
    ops = [str(op) for op in op_types]
    hist = Counter(ops)
    conv_int = int(hist.get("ConvInteger", 0))
    matmul_nbits = int(hist.get("MatMulNBits", 0))
    if conv_int > 0:
        raise ValueError(
            f"Shobdo Guard ONNX must NOT contain ConvInteger (found {conv_int})"
        )
    if matmul_nbits > 0:
        raise ValueError(
            f"Shobdo Guard ONNX must NOT contain MatMulNBits (found {matmul_nbits})"
        )
    sz = int(size_bytes)
    cap = int(max_bytes)
    if sz <= 0:
        raise ValueError(f"Shobdo Guard ONNX size_bytes must be positive, got {sz}")
    if sz >= cap:
        raise ValueError(
            f"Shobdo Guard ONNX must be strictly < {cap:,} bytes (<8 MB), got {sz:,} bytes ({sz / 1e6:.2f} MB)"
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
            raise ValueError(f"Non-finite float encountered in strict Guard JSON: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite_json(v) for v in obj]
    return obj


def build_guard_meta_dict(
    config: GuardConfig,
    *,
    onnx_file: str,
    size_bytes: int,
    parity_max_err: float,
    conv_integer_nodes: int = 0,
    matmul_nbits_nodes: int = 0,
    params: int | None = None,
    version: str = "1.0",
    experiment_id: str = "EXP-GUARD-001",
    opset: int = GUARD_ONNX_OPSET,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build strict finite `shobdo-guard-meta.json` metadata dictionary."""
    if not math.isfinite(float(parity_max_err)):
        raise ValueError(f"parity_max_err must be finite, got {parity_max_err!r}")
    meta: dict[str, Any] = {
        "model": "shobdo-guard-v1",
        "version": str(version),
        "experiment_id": str(experiment_id),
        "license": "Apache-2.0",
        "onnx_file": str(onnx_file),
        "opset": int(opset),
        "params": int(estimate_guard_param_count(config) if params is None else params),
        "size_bytes": int(size_bytes),
        "size_mb": round(int(size_bytes) / 1e6, 4),
        "conv_integer_nodes": int(conv_integer_nodes),
        "matmul_nbits_nodes": int(matmul_nbits_nodes),
        "parity_max_err": float(parity_max_err),
        "safety_labels": list(SAFETY_LABELS),
        "pii_bio_labels": list(PII_BIO_LABELS),
        "intent_labels": list(INTENT_LABELS),
        "inputs": {
            "byte_ids": ["batch", "seq_len"],
            "ngram_ids": ["batch", "seq_len"],
            "attention_mask": ["batch", "seq_len"],
        },
        "outputs": {
            "safety_logits": ["batch", config.n_safety_classes],
            "pii_logits": ["batch", "seq_len", config.n_pii_tags],
            "intent_logits": ["batch", config.n_intent_classes],
        },
        "config": config.to_dict(),
    }
    if extra:
        meta.update(extra)
    return _sanitize_finite_json(meta)


def _canonicalize_guard_onnx(onnx_path: Path) -> None:
    """Strip Identity wrappers and deduplicate identical initializers."""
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


def export_guard_onnx(
    model: Any,
    out_onnx_path: str | Path,
    meta_path: str | Path | None = None,
    *,
    opset: int = GUARD_ONNX_OPSET,
    max_bytes: int = MAX_GUARD_ONNX_BYTES,
    max_parity_err: float = MAX_GUARD_PARITY_ERR,
    keep_fp32: bool = False,
    version: str = "1.0",
    experiment_id: str = "EXP-GUARD-001",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export opset-17 FP32 + Selective-INT8 ONNX (<8 MB, 0 ConvInteger, parity <=1e-4) + meta JSON."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch

    out_int8 = Path(out_onnx_path)
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    resolved_meta = Path(meta_path) if meta_path is not None else (out_int8.parent / "shobdo-guard-meta.json")
    resolved_meta.parent.mkdir(parents=True, exist_ok=True)

    cfg: GuardConfig = model.config
    model = model.cpu().eval()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite weights detected in ShobdoGuardNet prior to ONNX export")

    fp32_path = out_int8.with_suffix(".fp32.onnx")
    seq_demo = min(32, cfg.max_seq_len)
    dummy_bytes = torch.randint(1, cfg.byte_vocab_size, (2, seq_demo), dtype=torch.long)
    dummy_ngrams = torch.randint(1, cfg.ngram_buckets, (2, seq_demo), dtype=torch.long)
    dummy_mask = torch.ones((2, seq_demo), dtype=torch.float32)

    in_names = ["byte_ids", "ngram_ids", "attention_mask"]
    out_names = ["safety_logits", "pii_logits", "intent_logits"]
    dyn_axes = {
        "byte_ids": {0: "batch", 1: "seq_len"},
        "ngram_ids": {0: "batch", 1: "seq_len"},
        "attention_mask": {0: "batch", 1: "seq_len"},
        "safety_logits": {0: "batch"},
        "pii_logits": {0: "batch", 1: "seq_len"},
        "intent_logits": {0: "batch"},
    }

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_bytes, dummy_ngrams, dummy_mask),
            str(fp32_path),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes=dyn_axes,
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )
    _canonicalize_guard_onnx(fp32_path)
    fp32_size_bytes = fp32_path.stat().st_size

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
    _canonicalize_guard_onnx(out_int8)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    fp32_sess = ort.InferenceSession(str(fp32_path), opts, providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(out_int8), opts, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(42)
    worst_parity = 0.0
    for probe_len in (16, min(64, cfg.max_seq_len)):
        b_np = rng.integers(1, cfg.byte_vocab_size, size=(1, probe_len), dtype=np.int64)
        g_np = rng.integers(1, cfg.ngram_buckets, size=(1, probe_len), dtype=np.int64)
        m_np = np.ones((1, probe_len), dtype=np.float32)
        with torch.inference_mode():
            pt_s, pt_p, pt_i = model(torch.from_numpy(b_np), torch.from_numpy(g_np), torch.from_numpy(m_np))
        feed = {"byte_ids": b_np, "ngram_ids": g_np, "attention_mask": m_np}
        o_s, o_p, o_i = fp32_sess.run(None, feed)
        i_s, i_p, i_i = int8_sess.run(None, feed)
        for arr in (i_s, i_p, i_i):
            if not np.all(np.isfinite(arr)):
                raise RuntimeError("Non-finite output produced by Shobdo Guard INT8 ONNX session")
        err = max(
            float(np.abs(pt_s.numpy() - o_s).max()),
            float(np.abs(pt_p.numpy() - o_p).max()),
            float(np.abs(pt_i.numpy() - o_i).max()),
        )
        worst_parity = max(worst_parity, err)

    if not math.isfinite(worst_parity) or worst_parity > float(max_parity_err):
        raise RuntimeError(
            f"Shobdo Guard ONNX FP32 parity violated: {worst_parity:.3e} > {max_parity_err:.3e}"
        )

    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)

    int8_model = onnx.load(str(out_int8))
    onnx.checker.check_model(int8_model)
    gate = validate_guard_export_ops(
        [n.op_type for n in int8_model.graph.node],
        size_bytes=out_int8.stat().st_size,
        max_bytes=max_bytes,
    )
    n_params = int(sum(int(p.numel()) for p in model.parameters()))
    meta = build_guard_meta_dict(
        cfg,
        onnx_file=out_int8.name,
        size_bytes=gate["size_bytes"],
        parity_max_err=worst_parity,
        conv_integer_nodes=gate["conv_integer_nodes"],
        matmul_nbits_nodes=gate["matmul_nbits_nodes"],
        params=n_params,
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
        "parity_max_err": worst_parity,
        "onnx_path": str(out_int8),
        "meta_path": str(resolved_meta),
    }


__all__ = [
    "GUARD_ONNX_OPSET",
    "MAX_GUARD_ONNX_BYTES",
    "MAX_GUARD_PARITY_ERR",
    "PROTECTED_HEAD_KEYWORDS",
    "build_guard_meta_dict",
    "export_guard_onnx",
    "validate_guard_export_ops",
]
