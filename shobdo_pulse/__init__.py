"""Shobdo Pulse v1.0: Ultra-tiny (<500 KB INT8) causal Bangla streaming VAD, endpointer, accent & SNR estimator.

Zero top-level heavy dependencies (no torch, onnx, onnxruntime, or numpy at import time).
"""

from __future__ import annotations

from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ACCENT_DISPLAY_NAMES": ("shobdo_pulse.model", "ACCENT_DISPLAY_NAMES"),
    "ACCENT_LABELS": ("shobdo_pulse.model", "ACCENT_LABELS"),
    "MAX_PULSE_ONNX_BYTES": ("shobdo_pulse.export", "MAX_PULSE_ONNX_BYTES"),
    "PulseConfig": ("shobdo_pulse.model", "PulseConfig"),
    "PulseFrameResult": ("shobdo_pulse.model", "PulseFrameResult"),
    "PulseONNX": ("shobdo_pulse.runtime", "PulseONNX"),
    "StreamingEndpointer": ("shobdo_pulse.model", "StreamingEndpointer"),
    "build_pulse_model": ("shobdo_pulse.model", "build_pulse_model"),
    "count_parameters": ("shobdo_pulse.model", "count_parameters"),
    "estimate_pulse_int8_bytes": ("shobdo_pulse.model", "estimate_pulse_int8_bytes"),
    "estimate_pulse_param_count": ("shobdo_pulse.model", "estimate_pulse_param_count"),
    "export_pulse_streaming_onnx": ("shobdo_pulse.export", "export_pulse_streaming_onnx"),
    "extract_pulse_logmel_frame": ("shobdo_pulse.model", "extract_pulse_logmel_frame"),
    "extract_pulse_logmel_frames": ("shobdo_pulse.model", "extract_pulse_logmel_frames"),
    "validate_pulse_export_ops": ("shobdo_pulse.export", "validate_pulse_export_ops"),
}

__all__ = [
    "ACCENT_DISPLAY_NAMES",
    "ACCENT_LABELS",
    "MAX_PULSE_ONNX_BYTES",
    "PulseConfig",
    "PulseFrameResult",
    "PulseONNX",
    "StreamingEndpointer",
    "build_pulse_model",
    "count_parameters",
    "estimate_pulse_int8_bytes",
    "estimate_pulse_param_count",
    "export_pulse_streaming_onnx",
    "extract_pulse_logmel_frame",
    "extract_pulse_logmel_frames",
    "validate_pulse_export_ops",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'shobdo_pulse' has no attribute {name!r}")
    mod_name, attr_name = target
    import importlib

    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
