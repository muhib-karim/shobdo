"""Dynamic MatMul-INT8 ONNX exporter and protobuf validator for Shobdo Embed v1.0.

Zero top-level heavy dependencies (torch, onnx, onnxruntime, numpy are imported lazily inside functions).
"""

from __future__ import annotations

from collections.abc import Iterable
import math
from pathlib import Path
from typing import Any

from shobdo_embed.config import MAX_EMBED_ONNX_BYTES, EmbedConfig, estimate_embed_param_count
from shobdo_embed.model import encode_batch_ids

MAX_EMBED_PARITY_ERR = 1e-4
EMBED_ONNX_OPSET = 17
PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = ("mrl_proj", "attn_pool_score")


def _core():
    from shobdo import _core
    return _core


def _canonicalize_embed_onnx(onnx_path: Path) -> None:
    _core().dedup_canonicalize_onnx(onnx_path)


def _sanitize_finite_json(obj: Any) -> Any:
    return _core().sanitize_finite_json(obj)


def validate_embed_export_ops(op_types: Iterable[str], *, size_bytes: int, max_bytes: int = MAX_EMBED_ONNX_BYTES) -> dict[str, Any]:
    return _core().validate_edge_onnx_ops("Shobdo Embed", op_types, size_bytes=size_bytes, max_bytes=max_bytes)


def build_embed_meta_dict(
    config: EmbedConfig, *, onnx_file: str, size_bytes: int, parity_max_err: float,
    conv_integer_nodes: int = 0, matmul_nbits_nodes: int = 0, params: int | None = None,
    version: str = "1.0", experiment_id: str = "EXP-EMBED-001", opset: int = EMBED_ONNX_OPSET, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not math.isfinite(float(parity_max_err)):
        raise ValueError(f"parity_max_err must be finite, got {parity_max_err!r}")
    meta = {
        "model": "shobdo-embed-v1", "version": str(version), "experiment_id": str(experiment_id), "license": "Apache-2.0",
        "onnx_file": str(onnx_file), "opset": int(opset), "params": int(estimate_embed_param_count(config) if params is None else params),
        "size_bytes": int(size_bytes), "size_kb": round(int(size_bytes) / 1024.0, 2), "size_mb": round(int(size_bytes) / 1e6, 4),
        "conv_integer_nodes": int(conv_integer_nodes), "matmul_nbits_nodes": int(matmul_nbits_nodes),
        "parity_max_err": float(parity_max_err), "mrl_dims": list(config.mrl_dims),
        "inputs": {"input_ids": ["batch_size", "seq_len"], "attention_mask": ["batch_size", "seq_len"]},
        "outputs": {"embedding": ["batch_size", config.d_model]},
        "tokenizer": {"kind": "deterministic_char_ngram_subword_v1", "normalizer": "NFKC+NFC+BanglaNukta+Lower",
                      "vocab_size": config.vocab_size, "max_seq_len": config.max_seq_len},
        "config": config.to_dict(), **(extra or {}),
    }
    return _sanitize_finite_json(meta)


def verify_embed_onnx_parity(model: Any, onnx_path: str | Path, *, max_err: float = MAX_EMBED_PARITY_ERR, seed: int = 42) -> float:
    import numpy as np
    import torch

    cfg: EmbedConfig = model.config
    model, sess = model.cpu().eval(), _core().create_ort_session(onnx_path, 1)
    probes = [
        ["আমি প্রতিদিন সকালে ঢাকা বিশ্ববিদ্যালয়ে যাই।"],
        ["amar sonar bangla ami tomay bhalobashi", "Sylhet region dialect probe sentence"],
        ["Bangladesh weather update today with rain in Chattogram", "কেমন আছেন আপনি আজকে?", "Noakhali and Barishal coastal river bridge"],
    ]
    worst = 0.0
    for texts in probes:
        il, ml = encode_batch_ids(texts, cfg, pad_to_max=False)
        in_np, mk_np = np.asarray(il, dtype=np.int64), np.asarray(ml, dtype=np.int64)
        with torch.inference_mode():
            pt_out = model(torch.from_numpy(in_np), torch.from_numpy(mk_np)).numpy()
        ort_out = sess.run(None, {"input_ids": in_np, "attention_mask": mk_np})[0]
        if not bool(np.all(np.isfinite(ort_out))):
            raise RuntimeError("Non-finite output produced during ONNX parity verification")
        worst = max(worst, float(np.abs(pt_out - ort_out).max()))

    r_ids = np.random.default_rng(int(seed)).integers(4, cfg.vocab_size, size=(2, min(40, cfg.max_seq_len)), dtype=np.int64)
    r_ids[:, 0], r_ids[:, -1], r_ids[0, -6:] = cfg.bos_id, cfg.eos_id, cfg.pad_id
    r_mk = np.ones_like(r_ids, dtype=np.int64); r_mk[0, -6:] = 0
    with torch.inference_mode():
        pt_r = model(torch.from_numpy(r_ids), torch.from_numpy(r_mk)).numpy()
    worst = max(worst, float(np.abs(pt_r - sess.run(None, {"input_ids": r_ids, "attention_mask": r_mk})[0]).max()))
    if not math.isfinite(worst) or worst > float(max_err):
        raise RuntimeError(f"Shobdo Embed ONNX parity violated: max_err={worst:.3e} > {max_err:.3e}")
    return worst


def export_embed_onnx(
    model: Any, out_onnx_path: str | Path, meta_path: str | Path | None = None, *, opset: int = EMBED_ONNX_OPSET,
    max_bytes: int = MAX_EMBED_ONNX_BYTES, max_parity_err: float = MAX_EMBED_PARITY_ERR, keep_fp32: bool = False,
    version: str = "1.0", experiment_id: str = "EXP-EMBED-001", extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import numpy as np
    import onnx
    import torch

    out_int8 = Path(out_onnx_path)
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    resolved_meta = Path(meta_path) if meta_path is not None else (out_int8.parent / "shobdo-embed-meta.json")
    cfg: EmbedConfig = model.config
    model = model.cpu().eval()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite weights detected in ShobdoEmbedNet prior to ONNX export")

    class _Wrap(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__(); self.inner = inner
        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.inner(input_ids, attention_mask)

    fp32_path = out_int8.with_suffix(".fp32.onnx")
    dummy_ids = torch.ones(2, min(32, cfg.max_seq_len), dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(_Wrap(model).eval(), (dummy_ids, torch.ones_like(dummy_ids)), str(fp32_path), input_names=["input_ids", "attention_mask"], output_names=["embedding"],
                          dynamic_axes={"input_ids": {0: "batch_size", 1: "seq_len"}, "attention_mask": {0: "batch_size", 1: "seq_len"}, "embedding": {0: "batch_size"}},
                          opset_version=int(opset), do_constant_folding=True, dynamo=False)
    _canonicalize_embed_onnx(fp32_path)
    fp32_size_bytes = fp32_path.stat().st_size
    fp32_err = verify_embed_onnx_parity(model, fp32_path, max_err=max_parity_err)
    _core().quantize_selective_matmul_int8(fp32_path, out_int8, exclude_keywords=PROTECTED_HEAD_KEYWORDS, per_channel=True)

    pil, pml = encode_batch_ids(["আমার সোনার বাংলা আমি তোমায় ভালোবাসি", "amar sonar bangla ami tomay bhalobashi"], cfg, pad_to_max=False)
    pids, pmk = np.asarray(pil, dtype=np.int64), np.asarray(pml, dtype=np.int64)
    with torch.inference_mode():
        pt_emb = model(torch.from_numpy(pids), torch.from_numpy(pmk)).numpy()
    i8_emb = _core().create_ort_session(out_int8, 1).run(None, {"input_ids": pids, "attention_mask": pmk})[0]
    if not bool(np.all(np.isfinite(i8_emb))):
        raise RuntimeError("Non-finite output produced by quantized Shobdo Embed INT8 ONNX session")
    int8_cos = float(np.sum(pt_emb * i8_emb, axis=-1).min())
    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)
    i8_m = onnx.load(str(out_int8))
    onnx.checker.check_model(i8_m)
    gate = validate_embed_export_ops([n.op_type for n in i8_m.graph.node], size_bytes=out_int8.stat().st_size, max_bytes=max_bytes)
    n_params = int(sum(int(p.numel()) for p in model.parameters()))
    meta = build_embed_meta_dict(cfg, onnx_file=out_int8.name, size_bytes=gate["size_bytes"], parity_max_err=fp32_err,
                                 conv_integer_nodes=gate["conv_integer_nodes"], matmul_nbits_nodes=gate["matmul_nbits_nodes"], params=n_params,
                                 version=version, experiment_id=experiment_id, opset=opset, extra={"int8_fp32_min_cosine": round(int8_cos, 6), **(extra_meta or {})})
    _core().write_strict_json(resolved_meta, meta)
    return {**gate, "fp32_size_bytes": int(fp32_size_bytes), "params": n_params, "parity_max_err": fp32_err,
            "int8_fp32_min_cosine": round(int8_cos, 6), "onnx_path": str(out_int8), "meta_path": str(resolved_meta)}


__all__ = ["EMBED_ONNX_OPSET", "MAX_EMBED_ONNX_BYTES", "MAX_EMBED_PARITY_ERR", "PROTECTED_HEAD_KEYWORDS",
           "build_embed_meta_dict", "export_embed_onnx", "validate_embed_export_ops", "verify_embed_onnx_parity"]
