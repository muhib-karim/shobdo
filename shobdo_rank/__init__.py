"""Shobdo Rank v1.0: Ultra-compact (<6 MB INT8) Bangla/Banglish/English Cross-Encoder Reranker.

License: Apache-2.0
Zero top-level heavy dependencies (no torch, onnx, onnxruntime, numpy, scipy, or datasets at import time).
"""

from __future__ import annotations

from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CLS_ID": ("shobdo_rank.config", "CLS_ID"),
    "DEFAULT_RANK_META_NAME": ("shobdo_rank.runtime", "DEFAULT_RANK_META_NAME"),
    "DEFAULT_RANK_ONNX_NAME": ("shobdo_rank.runtime", "DEFAULT_RANK_ONNX_NAME"),
    "FNV1A_OFFSET_BASIS": ("shobdo_rank.config", "FNV1A_OFFSET_BASIS"),
    "FNV1A_PRIME": ("shobdo_rank.config", "FNV1A_PRIME"),
    "MAX_RANK_ONNX_BYTES": ("shobdo_rank.config", "MAX_RANK_ONNX_BYTES"),
    "MAX_RANK_PARITY_ERR": ("shobdo_rank.config", "MAX_RANK_PARITY_ERR"),
    "PAD_ID": ("shobdo_rank.config", "PAD_ID"),
    "PROTECTED_HEAD_KEYWORDS": ("shobdo_rank.onnx_export", "PROTECTED_HEAD_KEYWORDS"),
    "RANK_ONNX_OPSET": ("shobdo_rank.onnx_export", "RANK_ONNX_OPSET"),
    "RankConfig": ("shobdo_rank.config", "RankConfig"),
    "RankONNX": ("shobdo_rank.runtime", "RankONNX"),
    "SEP_ID": ("shobdo_rank.config", "SEP_ID"),
    "ShobdoRankNet": ("shobdo_rank.model", "ShobdoRankNet"),
    "UNK_ID": ("shobdo_rank.config", "UNK_ID"),
    "build_rank_meta_dict": ("shobdo_rank.onnx_export", "build_rank_meta_dict"),
    "build_rank_model": ("shobdo_rank.model", "build_rank_model"),
    "count_parameters": ("shobdo_rank.model", "count_parameters"),
    "encode_rank_batch": ("shobdo_rank.config", "encode_rank_batch"),
    "encode_rank_pair": ("shobdo_rank.config", "encode_rank_pair"),
    "estimate_rank_int8_bytes": ("shobdo_rank.config", "estimate_rank_int8_bytes"),
    "estimate_rank_param_count": ("shobdo_rank.config", "estimate_rank_param_count"),
    "export_rank_onnx": ("shobdo_rank.onnx_export", "export_rank_onnx"),
    "fnv1a_32_bytes": ("shobdo_rank.config", "fnv1a_32_bytes"),
    "sigmoid": ("shobdo_rank.model", "sigmoid"),
    "validate_rank_export_ops": ("shobdo_rank.onnx_export", "validate_rank_export_ops"),
    "verify_rank_onnx_parity": ("shobdo_rank.onnx_export", "verify_rank_onnx_parity"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'shobdo_rank' has no attribute {name!r}")
    mod_name, attr_name = target
    import importlib

    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
