"""Modality #10 — Shobdo Bridge v1.0: Tri-Modal Audio + Document/Scene Vision + Text Platonic Space.

License: Apache-2.0
Combined 3-tower Selective-INT8 budget: `<15.0 MB` (`audio <4.5 MB`, `vision <5.0 MB`, `text <5.0 MB`),
`0 ConvInteger`, `0 MatMulNBits`, `384-d` MRL (`64/128/256/384-d`) + 1-bit Binary Platonic codes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from shobdo_bridge.config import (
    BRIDGE_MRL_DIMS,
    BRIDGE_ONNX_OPSET,
    DEFAULT_BRIDGE_DIM,
    MAX_BRIDGE_AUDIO_BYTES,
    MAX_BRIDGE_PARITY_ERR,
    MAX_BRIDGE_TEXT_BYTES,
    MAX_BRIDGE_TOTAL_BYTES,
    MAX_BRIDGE_VISION_BYTES,
    BridgeConfig,
    cosine_similarity_py,
    estimate_bridge_int8_bytes,
    estimate_bridge_param_counts,
)

if TYPE_CHECKING:
    from shobdo_bridge.runtime import BridgeONNX

__all__ = [
    "BRIDGE_MRL_DIMS",
    "BRIDGE_ONNX_OPSET",
    "BridgeConfig",
    "BridgeONNX",
    "DEFAULT_BRIDGE_DIM",
    "MAX_BRIDGE_AUDIO_BYTES",
    "MAX_BRIDGE_PARITY_ERR",
    "MAX_BRIDGE_TEXT_BYTES",
    "MAX_BRIDGE_TOTAL_BYTES",
    "MAX_BRIDGE_VISION_BYTES",
    "build_bridge_models",
    "cosine_similarity_py",
    "count_parameters",
    "estimate_bridge_int8_bytes",
    "estimate_bridge_param_counts",
    "export_bridge_onnx_bundle",
    "validate_bridge_tower_ops",
]


def __getattr__(name: str) -> Any:
    if name in ("build_bridge_models", "count_parameters"):
        from shobdo_bridge import model as _m

        return getattr(_m, name)
    if name in ("export_bridge_onnx_bundle", "validate_bridge_tower_ops", "build_bridge_meta_dict"):
        from shobdo_bridge import onnx_export as _ox

        return getattr(_ox, name)
    if name == "BridgeONNX":
        from shobdo_bridge import runtime as _rt

        return _rt.BridgeONNX
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
