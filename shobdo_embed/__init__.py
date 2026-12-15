"""Shobdo Embed v1.0: Ultra-compact (<15 MB INT8) Matryoshka Bangla/Banglish/English sentence embedder.

License: Apache-2.0
Zero top-level heavy dependencies (no torch, onnx, onnxruntime, numpy, or datasets at import time).
"""

from __future__ import annotations

from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EMBED_ONNX_OPSET": ("shobdo_embed.onnx_export", "EMBED_ONNX_OPSET"),
    "EmbedConfig": ("shobdo_embed.config", "EmbedConfig"),
    "EmbedONNX": ("shobdo_embed.runtime", "EmbedONNX"),
    "MAX_EMBED_ONNX_BYTES": ("shobdo_embed.config", "MAX_EMBED_ONNX_BYTES"),
    "MAX_EMBED_PARITY_ERR": ("shobdo_embed.onnx_export", "MAX_EMBED_PARITY_ERR"),
    "build_embed_meta_dict": ("shobdo_embed.onnx_export", "build_embed_meta_dict"),
    "build_embed_model": ("shobdo_embed.model", "build_embed_model"),
    "cosine_similarity": ("shobdo_embed.model", "cosine_similarity"),
    "count_parameters": ("shobdo_embed.model", "count_parameters"),
    "encode_batch_ids": ("shobdo_embed.model", "encode_batch_ids"),
    "encode_text_ids": ("shobdo_embed.model", "encode_text_ids"),
    "estimate_embed_int8_bytes": ("shobdo_embed.config", "estimate_embed_int8_bytes"),
    "estimate_embed_param_count": ("shobdo_embed.config", "estimate_embed_param_count"),
    "export_embed_onnx": ("shobdo_embed.onnx_export", "export_embed_onnx"),
    "hamming_distance": ("shobdo_embed.model", "hamming_distance"),
    "hamming_similarity": ("shobdo_embed.model", "hamming_similarity"),
    "normalize_embed_text": ("shobdo_embed.model", "normalize_embed_text"),
    "pack_binary_embedding": ("shobdo_embed.model", "pack_binary_embedding"),
    "truncate_and_normalize": ("shobdo_embed.model", "truncate_and_normalize"),
    "validate_embed_export_ops": ("shobdo_embed.onnx_export", "validate_embed_export_ops"),
    "verify_embed_onnx_parity": ("shobdo_embed.onnx_export", "verify_embed_onnx_parity"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'shobdo_embed' has no attribute {name!r}")
    mod_name, attr_name = target
    import importlib

    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
