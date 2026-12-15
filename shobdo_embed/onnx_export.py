"""Dynamic MatMul-INT8 ONNX exporter and protobuf validator for Shobdo Embed v1.0.

License: Apache-2.0
Zero top-level heavy dependencies (torch, onnx, onnxruntime, numpy are imported lazily inside functions).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from shobdo_embed.config import (
    MAX_EMBED_ONNX_BYTES,
    EmbedConfig,
    estimate_embed_param_count,
)
from shobdo_embed.model import encode_batch_ids

MAX_EMBED_PARITY_ERR = 1e-4
EMBED_ONNX_OPSET = 17
PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = (
    "mrl_proj",
    "attn_pool_score",
)


def validate_embed_export_ops(
    op_types: Iterable[str],
    *,
    size_bytes: int,
    max_bytes: int = MAX_EMBED_ONNX_BYTES,
) -> dict[str, Any]:
    """Fail closed if ConvInteger/MatMulNBits appear or Embed ONNX reaches/exceeds 15 MB."""
    ops = [str(op) for op in op_types]
    hist = Counter(ops)
    conv_int = int(hist.get("ConvInteger", 0))
    matmul_nbits = int(hist.get("MatMulNBits", 0))
    if conv_int > 0:
        raise ValueError(
            f"Shobdo Embed ONNX must NOT contain ConvInteger (found {conv_int}; fails WASM/WebGPU/NNAPI)"
        )
    if matmul_nbits > 0:
        raise ValueError(
            f"Shobdo Embed ONNX must NOT contain MatMulNBits (found {matmul_nbits}; violates opset-17 edge contract)"
        )
    sz = int(size_bytes)
    cap = int(max_bytes)
    if sz <= 0:
        raise ValueError(f"Shobdo Embed ONNX size_bytes must be positive, got {sz}")
    if sz >= cap:
        raise ValueError(
            f"Shobdo Embed ONNX must be strictly < {cap:,} bytes (<15 MB), got {sz:,} bytes ({sz / 1e6:.2f} MB)"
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


def build_embed_meta_dict(
    config: EmbedConfig,
    *,
    onnx_file: str,
    size_bytes: int,
    parity_max_err: float,
    conv_integer_nodes: int = 0,
    matmul_nbits_nodes: int = 0,
    params: int | None = None,
    version: str = "1.0",
    experiment_id: str = "EXP-EMBED-001",
    opset: int = EMBED_ONNX_OPSET,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build strict finite `shobdo-embed-meta.json` metadata dictionary."""
    if not math.isfinite(float(parity_max_err)):
        raise ValueError(f"parity_max_err must be finite, got {parity_max_err!r}")
    meta: dict[str, Any] = {
        "model": "shobdo-embed-v1",
        "version": str(version),
        "experiment_id": str(experiment_id),
        "license": "Apache-2.0",
        "onnx_file": str(onnx_file),
        "opset": int(opset),
        "params": int(estimate_embed_param_count(config) if params is None else params),
        "size_bytes": int(size_bytes),
        "size_kb": round(int(size_bytes) / 1024.0, 2),
        "size_mb": round(int(size_bytes) / 1e6, 4),
        "conv_integer_nodes": int(conv_integer_nodes),
        "matmul_nbits_nodes": int(matmul_nbits_nodes),
        "parity_max_err": float(parity_max_err),
        "mrl_dims": list(config.mrl_dims),
        "inputs": {
            "input_ids": ["batch_size", "seq_len"],
            "attention_mask": ["batch_size", "seq_len"],
        },
        "outputs": {
            "embedding": ["batch_size", config.d_model],
        },
        "tokenizer": {
            "kind": "deterministic_char_ngram_subword_v1",
            "normalizer": "NFKC+NFC+BanglaNukta+Lower",
            "vocab_size": config.vocab_size,
            "max_seq_len": config.max_seq_len,
        },
        "config": config.to_dict(),
    }
    if extra:
        meta.update(extra)
    return _sanitize_finite_json(meta)


def _canonicalize_embed_onnx(onnx_path: Path) -> None:
    """Strip Identity wrappers and deduplicate identical initializers via ONNX protobuf inspection."""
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


def verify_embed_onnx_parity(
    model: Any,
    onnx_path: str | Path,
    *,
    max_err: float = MAX_EMBED_PARITY_ERR,
    seed: int = 42,
) -> float:
    """Verify exported ONNX model matches PyTorch FP32 within `<= max_err` across dynamic batch/seq shapes."""
    import numpy as np
    import onnxruntime as ort
    import torch

    cfg: EmbedConfig = model.config
    model = model.cpu().eval()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

    probe_batches = [
        ["আমি প্রতিদিন সকালে ঢাকা বিশ্ববিদ্যালয়ে যাই।"],
        ["amar sonar bangla ami tomay bhalobashi", "Sylhet region dialect probe sentence"],
        [
            "Bangladesh weather update today with rain in Chattogram",
            "কেমন আছেন আপনি আজকে?",
            "Noakhali and Barishal coastal river bridge",
        ],
    ]
    worst = 0.0
    rng = np.random.default_rng(int(seed))
    for texts in probe_batches:
        ids_list, mask_list = encode_batch_ids(texts, cfg, pad_to_max=False)
        ids_np = np.asarray(ids_list, dtype=np.int64)
        mask_np = np.asarray(mask_list, dtype=np.int64)
        with torch.inference_mode():
            pt_out = model(torch.from_numpy(ids_np), torch.from_numpy(mask_np)).numpy()
        ort_out = sess.run(None, {"input_ids": ids_np, "attention_mask": mask_np})[0]
        if not bool(np.all(np.isfinite(ort_out))):
            raise RuntimeError("Non-finite output produced during ONNX parity verification")
        diff = float(np.abs(pt_out - ort_out).max())
        worst = max(worst, diff)

    # Also test random dynamic token batch shape
    rand_ids = rng.integers(4, cfg.vocab_size, size=(2, min(40, cfg.max_seq_len)), dtype=np.int64)
    rand_ids[:, 0] = cfg.bos_id
    rand_ids[:, -1] = cfg.eos_id
    rand_mask = np.ones_like(rand_ids, dtype=np.int64)
    rand_mask[0, -6:] = 0
    rand_ids[0, -6:] = cfg.pad_id
    with torch.inference_mode():
        pt_rand = model(torch.from_numpy(rand_ids), torch.from_numpy(rand_mask)).numpy()
    ort_rand = sess.run(None, {"input_ids": rand_ids, "attention_mask": rand_mask})[0]
    worst = max(worst, float(np.abs(pt_rand - ort_rand).max()))

    if not math.isfinite(worst) or worst > float(max_err):
        raise RuntimeError(
            f"Shobdo Embed ONNX parity violated: max_err={worst:.3e} > {max_err:.3e}"
        )
    return worst


def export_embed_onnx(
    model: Any,
    out_onnx_path: str | Path,
    meta_path: str | Path | None = None,
    *,
    opset: int = EMBED_ONNX_OPSET,
    max_bytes: int = MAX_EMBED_ONNX_BYTES,
    max_parity_err: float = MAX_EMBED_PARITY_ERR,
    keep_fp32: bool = False,
    version: str = "1.0",
    experiment_id: str = "EXP-EMBED-001",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export opset-17 FP32 + Selective MatMul-INT8 ONNX (<15 MB, 0 ConvInteger, 0 MatMulNBits) and meta JSON."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch

    out_int8 = Path(out_onnx_path)
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    resolved_meta = (
        Path(meta_path)
        if meta_path is not None
        else (out_int8.parent / "shobdo-embed-meta.json")
    )
    resolved_meta.parent.mkdir(parents=True, exist_ok=True)

    cfg: EmbedConfig = model.config
    model = model.cpu().eval()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite weights detected in ShobdoEmbedNet prior to ONNX export")

    fp32_path = out_int8.with_suffix(".fp32.onnx")
    dummy_ids = torch.ones(2, min(32, cfg.max_seq_len), dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids, dtype=torch.long)

    class _EmbedExportWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.inner(input_ids, attention_mask)

    export_mod = _EmbedExportWrapper(model).eval()
    with torch.no_grad():
        torch.onnx.export(
            export_mod,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["embedding"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "embedding": {0: "batch_size"},
            },
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )
    _canonicalize_embed_onnx(fp32_path)
    fp32_size_bytes = fp32_path.stat().st_size

    fp32_parity_err = verify_embed_onnx_parity(
        model, fp32_path, max_err=max_parity_err
    )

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
    _canonicalize_embed_onnx(out_int8)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    int8_sess = ort.InferenceSession(str(out_int8), opts, providers=["CPUExecutionProvider"])

    probe_ids_l, probe_mask_l = encode_batch_ids(
        [
            "আমার সোনার বাংলা আমি তোমায় ভালোবাসি",
            "amar sonar bangla ami tomay bhalobashi",
        ],
        cfg,
        pad_to_max=False,
    )
    probe_ids = np.asarray(probe_ids_l, dtype=np.int64)
    probe_mask = np.asarray(probe_mask_l, dtype=np.int64)
    with torch.inference_mode():
        pt_emb = model(torch.from_numpy(probe_ids), torch.from_numpy(probe_mask)).numpy()
    i8_emb = int8_sess.run(None, {"input_ids": probe_ids, "attention_mask": probe_mask})[0]
    if not bool(np.all(np.isfinite(i8_emb))):
        raise RuntimeError("Non-finite output produced by quantized Shobdo Embed INT8 ONNX session")
    int8_cos_sim = float(np.sum(pt_emb * i8_emb, axis=-1).min())

    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)

    int8_model = onnx.load(str(out_int8))
    onnx.checker.check_model(int8_model)
    gate = validate_embed_export_ops(
        [n.op_type for n in int8_model.graph.node],
        size_bytes=out_int8.stat().st_size,
        max_bytes=max_bytes,
    )
    n_params = int(sum(int(p.numel()) for p in model.parameters()))
    meta = build_embed_meta_dict(
        cfg,
        onnx_file=out_int8.name,
        size_bytes=gate["size_bytes"],
        parity_max_err=fp32_parity_err,
        conv_integer_nodes=gate["conv_integer_nodes"],
        matmul_nbits_nodes=gate["matmul_nbits_nodes"],
        params=n_params,
        version=version,
        experiment_id=experiment_id,
        opset=opset,
        extra={"int8_fp32_min_cosine": round(int8_cos_sim, 6), **(extra_meta or {})},
    )
    resolved_meta.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        **gate,
        "fp32_size_bytes": int(fp32_size_bytes),
        "params": n_params,
        "parity_max_err": fp32_parity_err,
        "int8_fp32_min_cosine": round(int8_cos_sim, 6),
        "onnx_path": str(out_int8),
        "meta_path": str(resolved_meta),
    }


__all__ = [
    "EMBED_ONNX_OPSET",
    "MAX_EMBED_ONNX_BYTES",
    "MAX_EMBED_PARITY_ERR",
    "PROTECTED_HEAD_KEYWORDS",
    "build_embed_meta_dict",
    "export_embed_onnx",
    "validate_embed_export_ops",
    "verify_embed_onnx_parity",
]
