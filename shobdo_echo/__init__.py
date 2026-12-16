"""Modality #9 — Shobdo Echo v1.0: Ultra-compact (<6.5 MB INT8) Speaker Verification & Multi-Speaker Diarization.

License: Apache-2.0
Zero top-level heavy imports (`torch`, `onnx`, `onnxruntime`, `numpy` are loaded lazily).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from shobdo_echo.config import (
    DEFAULT_ECHO_MRL_DIM,
    ECHO_MRL_DIMS,
    ECHO_ONNX_OPSET,
    MAX_ECHO_ONNX_BYTES,
    MAX_ECHO_PARITY_ERR,
    EchoConfig,
    cosine_similarity_py,
    estimate_echo_int8_bytes,
    estimate_echo_param_count,
)

if TYPE_CHECKING:
    from shobdo_echo.runtime import EchoONNX

__all__ = [
    "DEFAULT_ECHO_MRL_DIM",
    "ECHO_MRL_DIMS",
    "ECHO_ONNX_OPSET",
    "EchoConfig",
    "EchoONNX",
    "MAX_ECHO_ONNX_BYTES",
    "MAX_ECHO_PARITY_ERR",
    "build_echo_model",
    "cosine_similarity_py",
    "count_parameters",
    "estimate_echo_int8_bytes",
    "estimate_echo_param_count",
    "export_echo_onnx",
    "validate_echo_export_ops",
]


def __getattr__(name: str) -> Any:
    if name in ("build_echo_model", "count_parameters"):
        from shobdo_echo import model as _m

        return getattr(_m, name)
    if name in ("export_echo_onnx", "validate_echo_export_ops", "build_echo_meta_dict"):
        from shobdo_echo import onnx_export as _ox

        return getattr(_ox, name)
    if name == "EchoONNX":
        from shobdo_echo import runtime as _rt

        return _rt.EchoONNX
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
