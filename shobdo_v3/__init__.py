"""Shobdo v3.0.0 -- Flagship H100/GPU Bangla Voice OS & Document/Prescription VLM."""

from __future__ import annotations

from .dictation import OfflineDictationPipeline
from .pharma_bd import extract_and_ground_prescription, schedule_to_spoken_bangla, verify_and_ground_medicine
from .postprocess import postprocess_dictation_text
from .runtime import HF_REPOS, V3_VERSION, ShobdoV3Engine

__all__ = [
    "HF_REPOS",
    "OfflineDictationPipeline",
    "ShobdoV3Engine",
    "V3_VERSION",
    "extract_and_ground_prescription",
    "postprocess_dictation_text",
    "schedule_to_spoken_bangla",
    "verify_and_ground_medicine",
]
