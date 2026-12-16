"""Shobdo Guard v1.0: Ultra-compact (<8 MB INT8) Bangla/Banglish/English PII redactor, prompt-injection firewall, safety classifier, and commercial intent router.

License: Apache-2.0.
Zero top-level heavy dependencies (no torch, onnx, onnxruntime, or numpy at import time).
"""

from __future__ import annotations

from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GUARD_ONNX_OPSET": ("shobdo_guard.onnx_export", "GUARD_ONNX_OPSET"),
    "GuardConfig": ("shobdo_guard.model", "GuardConfig"),
    "GuardONNX": ("shobdo_guard.runtime", "GuardONNX"),
    "INTENT_LABELS": ("shobdo_guard.pii", "INTENT_LABELS"),
    "MAX_GUARD_ONNX_BYTES": ("shobdo_guard.model", "MAX_GUARD_ONNX_BYTES"),
    "MAX_GUARD_PARITY_ERR": ("shobdo_guard.onnx_export", "MAX_GUARD_PARITY_ERR"),
    "PII_BIO_LABELS": ("shobdo_guard.pii", "PII_BIO_LABELS"),
    "PII_ENTITY_TYPES": ("shobdo_guard.pii", "PII_ENTITY_TYPES"),
    "SAFETY_LABELS": ("shobdo_guard.pii", "SAFETY_LABELS"),
    "ShobdoGuardNet": ("shobdo_guard.model", "ShobdoGuardNet"),
    "build_guard_meta_dict": ("shobdo_guard.onnx_export", "build_guard_meta_dict"),
    "build_guard_model": ("shobdo_guard.model", "build_guard_model"),
    "classify_intent": ("shobdo_guard.pii", "classify_intent"),
    "classify_safety": ("shobdo_guard.pii", "classify_safety"),
    "count_parameters": ("shobdo_guard.model", "count_parameters"),
    "decode_pii_bio_logits": ("shobdo_guard.model", "decode_pii_bio_logits"),
    "detect_pii": ("shobdo_guard.pii", "detect_pii"),
    "detect_prompt_injection": ("shobdo_guard.pii", "detect_prompt_injection"),
    "encode_guard_chunks": ("shobdo_guard.model", "encode_guard_chunks"),
    "encode_guard_sequence": ("shobdo_guard.model", "encode_guard_sequence"),
    "estimate_guard_int8_bytes": ("shobdo_guard.model", "estimate_guard_int8_bytes"),
    "estimate_guard_param_count": ("shobdo_guard.model", "estimate_guard_param_count"),
    "export_guard_onnx": ("shobdo_guard.onnx_export", "export_guard_onnx"),
    "extract_guard_features": ("shobdo_guard.model", "extract_guard_features"),
    "normalize_bengali_digits": ("shobdo_guard.pii", "normalize_bengali_digits"),
    "redact_text": ("shobdo_guard.pii", "redact_text"),
    "validate_guard_export_ops": ("shobdo_guard.onnx_export", "validate_guard_export_ops"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'shobdo_guard' has no attribute {name!r}")
    mod_name, attr_name = target
    import importlib

    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
