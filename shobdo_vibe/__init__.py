"""Shobdo Vibe v1.0: Compact (<4 MB INT8) BN/Banglish/EN Sentiment, Emotion, Register & Urgency Analyzer.

License: Apache-2.0.
Zero top-level heavy dependencies (no torch, onnx, onnxruntime, scipy, datasets, or numpy at import time).
"""

from __future__ import annotations

from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CLS_ID": ("shobdo_vibe.config", "CLS_ID"),
    "EMOTION_LABELS": ("shobdo_vibe.config", "EMOTION_LABELS"),
    "MAX_VIBE_ONNX_BYTES": ("shobdo_vibe.config", "MAX_VIBE_ONNX_BYTES"),
    "MAX_VIBE_PARITY_ERR": ("shobdo_vibe.config", "MAX_VIBE_PARITY_ERR"),
    "PAD_ID": ("shobdo_vibe.config", "PAD_ID"),
    "PROTECTED_HEAD_KEYWORDS": ("shobdo_vibe.onnx_export", "PROTECTED_HEAD_KEYWORDS"),
    "REGISTER_LABELS": ("shobdo_vibe.config", "REGISTER_LABELS"),
    "SENTIMENT_LABELS": ("shobdo_vibe.config", "SENTIMENT_LABELS"),
    "SEP_ID": ("shobdo_vibe.config", "SEP_ID"),
    "ShobdoVibeNet": ("shobdo_vibe.model", "ShobdoVibeNet"),
    "UNK_ID": ("shobdo_vibe.config", "UNK_ID"),
    "URGENCY_LABELS": ("shobdo_vibe.config", "URGENCY_LABELS"),
    "VIBE_ONNX_OPSET": ("shobdo_vibe.config", "VIBE_ONNX_OPSET"),
    "VibeConfig": ("shobdo_vibe.config", "VibeConfig"),
    "VibeONNX": ("shobdo_vibe.runtime", "VibeONNX"),
    "analyze_vibe_lexical": ("shobdo_vibe.runtime", "analyze_vibe_lexical"),
    "build_vibe_meta_dict": ("shobdo_vibe.onnx_export", "build_vibe_meta_dict"),
    "build_vibe_model": ("shobdo_vibe.model", "build_vibe_model"),
    "count_parameters": ("shobdo_vibe.model", "count_parameters"),
    "encode_vibe_text": ("shobdo_vibe.config", "encode_vibe_text"),
    "estimate_vibe_int8_bytes": ("shobdo_vibe.config", "estimate_vibe_int8_bytes"),
    "estimate_vibe_param_count": ("shobdo_vibe.config", "estimate_vibe_param_count"),
    "export_vibe_onnx": ("shobdo_vibe.onnx_export", "export_vibe_onnx"),
    "fnv1a_32_window": ("shobdo_vibe.config", "fnv1a_32_window"),
    "get_vibe_net_cls": ("shobdo_vibe.model", "get_vibe_net_cls"),
    "sigmoid_py": ("shobdo_vibe.config", "sigmoid_py"),
    "softmax_py": ("shobdo_vibe.config", "softmax_py"),
    "urgency_to_label": ("shobdo_vibe.config", "urgency_to_label"),
    "validate_vibe_export_ops": ("shobdo_vibe.onnx_export", "validate_vibe_export_ops"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'shobdo_vibe' has no attribute {name!r}")
    mod_name, attr_name = target
    import importlib

    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
