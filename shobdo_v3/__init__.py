"""Shobdo v3.0.0 -- Flagship H100/GPU Bangla Voice OS & Document/Prescription VLM."""

from __future__ import annotations

from .cascade import CascadeRouter, score_hypothesis_confidence
from .dictation import OfflineDictationPipeline
from .error_anatomy import align_words, analyze_asr_errors, recommend_source_weights
from .pharma_bd import extract_and_ground_prescription, schedule_to_spoken_bangla, verify_and_ground_medicine
from .postprocess import postprocess_dictation_text
from .runtime import HF_REPOS, V3_VERSION, ShobdoV3Engine
from .streaming import LocalAgreementStabilizer, StreamingBanglaDictator

__all__ = [
    "CascadeRouter",
    "HF_REPOS",
    "LocalAgreementStabilizer",
    "OfflineDictationPipeline",
    "ShobdoV3Engine",
    "StreamingBanglaDictator",
    "V3_VERSION",
    "align_words",
    "analyze_asr_errors",
    "extract_and_ground_prescription",
    "postprocess_dictation_text",
    "recommend_source_weights",
    "schedule_to_spoken_bangla",
    "score_hypothesis_confidence",
    "verify_and_ground_medicine",
]
