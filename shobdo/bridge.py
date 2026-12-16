"""Shobdo SDK facade for Modality #10: Shobdo Bridge v1.0 tri-modal Audio+Vision+Text Platonic space."""

from __future__ import annotations

from shobdo_bridge import (
    BRIDGE_MRL_DIMS,
    BRIDGE_ONNX_OPSET,
    DEFAULT_BRIDGE_DIM,
    MAX_BRIDGE_AUDIO_BYTES,
    MAX_BRIDGE_PARITY_ERR,
    MAX_BRIDGE_TEXT_BYTES,
    MAX_BRIDGE_TOTAL_BYTES,
    MAX_BRIDGE_VISION_BYTES,
    BridgeConfig,
    BridgeONNX,
    cosine_similarity_py,
)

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
    "cosine_similarity_py",
]
