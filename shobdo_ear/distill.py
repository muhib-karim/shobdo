"""Dual-teacher (Whisper-v3-turbo + BanglaASR, both MIT) consensus filter & CTC KD loss for Shobdo Ear."""

from __future__ import annotations

from scripts.antileak_global import assert_registered_source
from scripts.mine_asr_errors import char_error_rate

TEACHER_MODELS = (
    "openai/whisper-large-v3-turbo",
    "bangla-speech-processing/BanglaASR",
    "ai4bharat/indic-conformer-600m-multilingual",
)


def validate_ear_teachers() -> list[dict]:
    return [assert_registered_source(m, require_distillation=True) for m in TEACHER_MODELS]


def consensus_keep(hyp_a: str, hyp_b: str, max_cer: float = 0.08) -> bool:
    """Keep pseudo-labeled audio only when independent MIT teachers agree within <=8% CER."""
    return bool(hyp_a.strip() and hyp_b.strip() and char_error_rate(hyp_a.strip(), hyp_b.strip()) <= max_cer)


def compute_ear_kd_loss(student_logp, inter_logps, targets, input_lengths, target_lengths, teacher_probs=None):
    """Combined SC-CTC + optional frame-level KL distillation: 0.70*CTC + 0.15*SC-CTC + 0.15*KL."""
    import torch
    import torch.nn.functional as F

    ctc = F.ctc_loss(student_logp.transpose(0, 1), targets, input_lengths, target_lengths, blank=0, zero_infinity=True)
    sc = sum(
        F.ctc_loss(lp.transpose(0, 1), targets, input_lengths, target_lengths, blank=0, zero_infinity=True)
        for lp in inter_logps
    ) / max(len(inter_logps), 1) if inter_logps else student_logp.new_zeros(())
    if teacher_probs is not None:
        kl = F.kl_div(student_logp, teacher_probs.detach(), reduction="batchmean")
        return 0.70 * ctc + 0.15 * sc + 0.15 * kl
    return 0.85 * ctc + 0.15 * sc
