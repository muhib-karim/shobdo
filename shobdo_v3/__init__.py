"""Shobdo v3.0.0 -- Flagship H100/GPU Bangla Voice OS & Document/Prescription VLM."""

from __future__ import annotations

from .pharma_bd import schedule_to_spoken_bangla, verify_and_ground_medicine
from .runtime import HF_REPOS, V3_VERSION, ShobdoV3Engine

__all__ = [
    "HF_REPOS",
    "ShobdoV3Engine",
    "V3_VERSION",
    "schedule_to_spoken_bangla",
    "verify_and_ground_medicine",
]
