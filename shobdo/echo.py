"""Shobdo SDK facade for Modality #9: Shobdo Echo v1.0 speaker verification & diarization."""

from __future__ import annotations

from shobdo_echo import (
    DEFAULT_ECHO_MRL_DIM,
    ECHO_MRL_DIMS,
    ECHO_ONNX_OPSET,
    MAX_ECHO_ONNX_BYTES,
    MAX_ECHO_PARITY_ERR,
    EchoConfig,
    EchoONNX,
    cosine_similarity_py,
)

__all__ = [
    "DEFAULT_ECHO_MRL_DIM",
    "ECHO_MRL_DIMS",
    "ECHO_ONNX_OPSET",
    "EchoConfig",
    "EchoONNX",
    "MAX_ECHO_ONNX_BYTES",
    "MAX_ECHO_PARITY_ERR",
    "cosine_similarity_py",
]
