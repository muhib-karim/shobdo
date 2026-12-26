"""Shobdo v3.5.0 -- Flagship H100/GPU Bangla Voice OS & Document/Prescription VLM."""

from __future__ import annotations

from pathlib import Path
import shutil

from .cascade import CascadeRouter, score_hypothesis_confidence
from .dictation import DICTATION_TIERS, OfflineDictationPipeline
from .ensemble import rerank_nbest_with_lm, rover_vote
from .error_anatomy import align_words, analyze_asr_errors, recommend_source_weights
from .pharma_bd import extract_and_ground_prescription, schedule_to_spoken_bangla, verify_and_ground_medicine
from .postprocess import postprocess_dictation_text
from .runtime import HF_REPOS, V3_VERSION, ShobdoV3Engine, probe_v3_backends
from .streaming import LocalAgreementStabilizer, StreamingBanglaDictator


def _resolve_transcribe_tier(model: str, backend: str) -> str:
    norm_model = str(model or "auto").strip().lower()
    if norm_model in DICTATION_TIERS:
        return norm_model
    if norm_model == "auto":
        if backend == "onnx-ctc":
            return "w2vbert-onnx"
        if backend == "whisper-cli":
            return "flagship-q5_0"
        if backend == "faster-whisper":
            return "flagship-ct2-int8"
        return "flagship-q5_0" if shutil.which("whisper-cli") else "flagship-ct2-int8"
    if norm_model == "flagship":
        return "flagship-ct2-int8" if backend == "faster-whisper" else "flagship-q5_0"
    if norm_model == "mobile":
        return "ct2-int8" if backend == "faster-whisper" else "mobile-q5_0"
    if norm_model in ("ctc", "w2vbert", "w2vbert-onnx"):
        return "w2vbert-onnx"
    raise ValueError(
        f"Unsupported model {model!r}; expected 'auto', 'flagship', 'mobile', 'ctc', or one of {tuple(DICTATION_TIERS)}"
    )


def transcribe(
    audio_path: str | Path,
    *,
    model: str = "auto",
    backend: str = "auto",
    postprocess: bool = True,
    dry_run: bool = False,
) -> str:
    """One-line Bangla ASR transcription returning cleaned Unicode text."""
    norm_backend = str(backend or "auto").strip().lower().replace("_", "-")
    if norm_backend == "transformers":
        eng = ShobdoV3Engine()
        hf_key = "asr_mobile" if str(model or "").strip().lower() == "mobile" else "asr"
        res = eng.transcribe(audio_path, dry_run=dry_run, hf_repo=HF_REPOS[hf_key])
        raw_text = str(res.get("text") or "")
        return postprocess_dictation_text(raw_text, spoken_punctuation=True, dedup=True) if postprocess else raw_text

    tier = _resolve_transcribe_tier(model, norm_backend)
    pipe = OfflineDictationPipeline(tier=tier)
    res = pipe.transcribe_audio(
        audio_path,
        backend=norm_backend,
        spoken_punctuation=bool(postprocess),
        dedup=bool(postprocess),
        dry_run=dry_run,
    )
    return str(res["text"] if postprocess else res["raw_text"])


__all__ = [
    "CascadeRouter",
    "DICTATION_TIERS",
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
    "probe_v3_backends",
    "recommend_source_weights",
    "rerank_nbest_with_lm",
    "rover_vote",
    "schedule_to_spoken_bangla",
    "score_hypothesis_confidence",
    "transcribe",
    "verify_and_ground_medicine",
]
