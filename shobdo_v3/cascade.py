"""Confidence-gated mobile-to-flagship Bangla ASR cascade router."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Any, Callable
import unicodedata
import wave

from shobdo_v3.ensemble import rover_vote
from shobdo_v3.postprocess import canonicalize_bangla_unicode

_DEFAULT_DRY_RUN_DRAFT = "আমি বাংলায় কথা বলছি দাঁড়ি"
_DEFAULT_DRY_RUN_FLAGSHIP = "আমি বাংলায় কথা বলছি।"
_MOBILE_SPEEDUP_ESTIMATE = 4.5
_FLAGSHIP_PLUS_MOBILE_SPEEDUP = round(1.0 / (1.0 + (1.0 / _MOBILE_SPEEDUP_ESTIMATE)), 2)


def _count_repetition_bursts(tokens: list[str], max_ngram: int = 3) -> tuple[int, int]:
    """Return ``(burst_count, repeated_extra_tokens)`` for consecutive >=3x n-gram loops."""
    bursts = 0
    extra_tokens = 0
    total = len(tokens)
    idx = 0
    while idx < total:
        matched = False
        for ng in range(1, max_ngram + 1):
            if idx + ng * 3 <= total:
                pat = tokens[idx : idx + ng]
                count = 1
                while idx + (count + 1) * ng <= total and tokens[idx + count * ng : idx + (count + 1) * ng] == pat:
                    count += 1
                if count >= 3:
                    bursts += 1
                    extra_tokens += (count - 1) * ng
                    idx += count * ng
                    matched = True
                    break
        if not matched:
            idx += 1
    return bursts, extra_tokens


def _script_anomaly_ratio(text: str) -> float:
    total = 0
    anomalous = 0
    for ch in text:
        if ch.isspace() or ch in ("\u200c", "\u200d"):
            continue
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "N", "Z")):
            continue
        total += 1
        cp = ord(ch)
        is_bangla = 0x0980 <= cp <= 0x09FF
        is_ascii_latin = (0x41 <= cp <= 0x5A) or (0x61 <= cp <= 0x7A)
        if not (is_bangla or is_ascii_latin):
            anomalous += 1
    if total == 0:
        return 0.0
    return float(anomalous) / float(total)


def _safe_lm_score(text: str, kenlm_model: Any) -> float | None:
    if kenlm_model is None or not text:
        return None
    try:
        if hasattr(kenlm_model, "score") and callable(kenlm_model.score):
            raw = float(kenlm_model.score(text))
        elif callable(kenlm_model):
            raw = float(kenlm_model(text))
        else:
            return None
    except Exception:
        return None
    return round(raw, 4) if math.isfinite(raw) else None


def score_hypothesis_confidence(
    text: str,
    *,
    duration_s: float = 0.0,
    kenlm_model: Any = None,
) -> dict[str, Any]:
    """Score ASR hypothesis quality heuristically (plus optional KenLM) in ``[0.0, 1.0]``."""
    clean = canonicalize_bangla_unicode(str(text or ""))
    tokens = clean.split()
    n_words = len(tokens)
    dur = float(duration_s) if (duration_s is not None and math.isfinite(float(duration_s)) and float(duration_s) > 0.0) else 0.0
    words_per_sec = round(float(n_words) / dur, 4) if dur > 0.0 else 0.0

    if not clean or n_words == 0:
        return {
            "confidence": 0.0,
            "words_per_sec": words_per_sec,
            "repetition_penalty": 0.0,
            "empty_penalty": 1.0,
            "script_anomaly_penalty": 0.0,
            "lm_score": None,
        }

    bursts, extra_toks = _count_repetition_bursts(tokens, max_ngram=3)
    rep_pen = 0.0
    if bursts > 0:
        rep_pen = min(0.65, 0.28 * bursts + 0.05 * extra_toks)
    elif n_words >= 5:
        top_freq = max(tokens.count(t) for t in set(tokens))
        dom_ratio = float(top_freq) / float(n_words)
        if dom_ratio >= 0.6:
            rep_pen = min(0.45, (dom_ratio - 0.4) * 0.9)
    rep_pen = round(max(0.0, min(1.0, rep_pen)), 4)

    anom_ratio = _script_anomaly_ratio(clean)
    script_pen = round(max(0.0, min(0.65, anom_ratio * 1.25)), 4)

    rate_pen = 0.0
    if dur >= 1.0:
        if words_per_sec < 0.5:
            rate_pen = min(0.35, (0.5 - words_per_sec) * 0.8)
        elif words_per_sec > 6.0:
            rate_pen = min(0.35, (words_per_sec - 6.0) * 0.08)

    lm_score = _safe_lm_score(clean, kenlm_model)
    lm_adj = 0.0
    if lm_score is not None:
        avg_lp = lm_score / float(max(1, n_words))
        if avg_lp >= -2.5:
            lm_adj = min(0.06, (avg_lp + 2.5) * 0.03)
        elif avg_lp < -4.0:
            lm_adj = -min(0.25, (-4.0 - avg_lp) * 0.06)

    raw_conf = 0.90 - rep_pen - script_pen - rate_pen + lm_adj
    confidence = round(max(0.0, min(1.0, raw_conf)), 4)

    return {
        "confidence": confidence,
        "words_per_sec": words_per_sec,
        "repetition_penalty": rep_pen,
        "empty_penalty": 0.0,
        "script_anomaly_penalty": script_pen,
        "lm_score": lm_score,
    }


def _probe_wav_duration_s(audio_path: Path) -> float:
    if not audio_path.is_file():
        return 0.0
    try:
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            frames = wf.getnframes()
            if sr > 0 and frames >= 0:
                return float(frames) / float(sr)
    except Exception:
        return 0.0
    return 0.0


def _invoke_decoder(decoder: Callable[[str | Path], Any], audio_path: str | Path) -> str:
    out = decoder(audio_path)
    if isinstance(out, dict):
        return str(out.get("text", "") or "")
    return str(out or "")


class CascadeRouter:
    """Two-tier ASR router: run fast mobile tier first, escalate only on low confidence."""

    def __init__(
        self,
        *,
        threshold: float = 0.72,
        mobile_decoder: Callable[[str | Path], Any] | None = None,
        flagship_decoder: Callable[[str | Path], Any] | None = None,
        use_rover: bool = True,
        kenlm_model: Any = None,
    ) -> None:
        thr = float(threshold)
        if not math.isfinite(thr) or not (0.0 <= thr <= 1.0):
            raise ValueError(f"threshold must be finite in [0.0, 1.0], got {threshold!r}")
        self.threshold = thr
        self.mobile_decoder = mobile_decoder
        self.flagship_decoder = flagship_decoder
        self.use_rover = bool(use_rover)
        self.kenlm_model = kenlm_model
        self._cache_lock = threading.RLock()
        self._pipeline_cache: dict[str, Any] = {}

    def _get_pipeline(self, tier: str) -> Any:
        with self._cache_lock:
            pipe = self._pipeline_cache.get(tier)
            if pipe is None:
                from shobdo_v3.dictation import DICTATION_TIERS, OfflineDictationPipeline

                pipe = OfflineDictationPipeline(repo_id=DICTATION_TIERS[tier]["repo"], tier=tier)
                self._pipeline_cache[tier] = pipe
            return pipe

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        dry_run: bool = False,
        draft_override: str | None = None,
        flagship_override: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe via mobile draft and escalate to flagship (+ optional ROVER) when uncertain."""
        t0 = time.perf_counter()
        p = Path(audio_path)
        duration_s = _probe_wav_duration_s(p)
        if duration_s <= 0.0 and dry_run:
            duration_s = 3.0

        if draft_override is not None:
            draft_text = str(draft_override)
        elif self.mobile_decoder is not None:
            draft_text = _invoke_decoder(self.mobile_decoder, p)
        elif dry_run:
            draft_text = _DEFAULT_DRY_RUN_DRAFT
        else:
            pipe = self._get_pipeline("mobile-q5_0")
            draft_text = str(pipe.transcribe_audio(p, dry_run=False).get("text", ""))

        draft_clean = canonicalize_bangla_unicode(draft_text)
        conf_info = score_hypothesis_confidence(
            draft_clean,
            duration_s=duration_s,
            kenlm_model=self.kenlm_model,
        )
        confidence = float(conf_info["confidence"])
        escalated = bool(confidence < self.threshold)

        flagship_text: str | None = None
        if escalated:
            if flagship_override is not None:
                flagship_text = str(flagship_override)
            elif self.flagship_decoder is not None:
                flagship_text = _invoke_decoder(self.flagship_decoder, p)
            elif dry_run:
                flagship_text = _DEFAULT_DRY_RUN_FLAGSHIP
            else:
                pipe = self._get_pipeline("flagship-q5_0")
                flagship_text = str(pipe.transcribe_audio(p, dry_run=False).get("text", ""))

            flagship_clean = canonicalize_bangla_unicode(flagship_text)
            if self.use_rover and draft_clean and flagship_clean:
                final_text = rover_vote([flagship_clean, draft_clean], weights=[0.7, 0.3])
            else:
                final_text = flagship_clean
            tier_used = "flagship"
            estimated_speedup_x = _FLAGSHIP_PLUS_MOBILE_SPEEDUP
        else:
            final_text = draft_clean
            tier_used = "mobile"
            estimated_speedup_x = _MOBILE_SPEEDUP_ESTIMATE

        return {
            "text": final_text,
            "tier_used": tier_used,
            "escalated": escalated,
            "confidence": confidence,
            "threshold": self.threshold,
            "draft_text": draft_text,
            "flagship_text": flagship_text,
            "final_text": final_text,
            "estimated_speedup_x": estimated_speedup_x,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


__all__ = [
    "CascadeRouter",
    "score_hypothesis_confidence",
]
