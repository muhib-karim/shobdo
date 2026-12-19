"""Streaming Bangla dictation with LocalAgreement prefix stabilization and live DGDA highlighting."""

from __future__ import annotations

from array import array
import math
import re
import sys
from typing import Any, Callable

from shobdo_v3.pharma_bd import verify_and_ground_medicine
from shobdo_v3.postprocess import postprocess_dictation_text

_ASCII_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9\-]*$")
_ENGLISH_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "can", "will", "into",
})
_DRY_RUN_STREAM_HYPS: tuple[str, ...] = (
    "আমি",
    "আমি সকালে",
    "আমি সকালে Napa",
    "আমি সকালে Napa 500mg",
    "আমি সকালে Napa 500mg খেয়েছি",
    "আমি সকালে Napa 500mg খেয়েছি দাঁড়ি",
    "আমি সকালে Napa 500mg খেয়েছি দাঁড়ি এখন",
    "আমি সকালে Napa 500mg খেয়েছি দাঁড়ি এখন ভালো আছি দাঁড়ি",
)


def _pcm16_rms(chunk_bytes: bytes) -> float:
    usable_len = len(chunk_bytes) - (len(chunk_bytes) % 2)
    if usable_len <= 0:
        return 0.0
    samples = array("h")
    samples.frombytes(chunk_bytes[:usable_len])
    if sys.byteorder != "little":
        samples.byteswap()
    acc = 0.0
    for val in samples:
        norm = float(val) / 32768.0
        acc += norm * norm
    return math.sqrt(acc / float(len(samples)))


def _longest_common_prefix_len(seqs: list[list[str]]) -> int:
    if not seqs:
        return 0
    min_len = min(len(s) for s in seqs)
    lcp = 0
    while lcp < min_len:
        tok = seqs[0][lcp]
        if all(s[lcp] == tok for s in seqs[1:]):
            lcp += 1
        else:
            break
    return lcp


def _clean_brand_token(tok: str) -> str:
    return tok.strip(".,?!।:;\"'()[]{}")


def _extract_matched_brands(text: str) -> list[dict[str, Any]]:
    if not text:
        return []
    tokens = [_clean_brand_token(t) for t in str(text).split()]
    tokens = [t for t in tokens if t]
    seen: set[str] = set()
    hits: list[dict[str, Any]] = []
    for idx, tok in enumerate(tokens):
        candidates: list[str] = []
        if _ASCII_WORD_RE.match(tok) and len(tok) >= 3 and tok.lower() not in _ENGLISH_STOPWORDS:
            if idx + 1 < len(tokens) and re.match(r"^[A-Za-z0-9]+$", tokens[idx + 1]):
                candidates.append(f"{tok} {tokens[idx + 1]}")
            candidates.append(tok)
        for cand in candidates:
            try:
                res = verify_and_ground_medicine(cand)
            except Exception:
                continue
            entry = res.get("entry")
            if not (res.get("matched") and entry and float(res.get("confidence", 0.0)) >= 0.85):
                continue
            brand_key = str(entry.get("brand", "")).lower()
            if brand_key and brand_key not in seen:
                seen.add(brand_key)
                hits.append({
                    "query": cand,
                    "brand": entry["brand"],
                    "generic": entry["generic"],
                    "strength": entry["strength"],
                    "form": entry["form"],
                    "confidence": float(res["confidence"]),
                })
                break
    return hits


class LocalAgreementStabilizer:
    """Commit the longest common word prefix confirmed across ``confirm_window`` updates."""

    def __init__(self, confirm_window: int = 2) -> None:
        win = int(confirm_window)
        if win < 1:
            raise ValueError(f"confirm_window must be >= 1, got {confirm_window!r}")
        self.confirm_window = win
        self._committed: list[str] = []
        self._history: list[list[str]] = []

    def update(self, hyp_text: str) -> dict[str, Any]:
        """Ingest a rolling ASR hypothesis and return committed/tentative word slices."""
        tokens = str(hyp_text or "").split()
        self._history.append(tokens)
        if len(self._history) > self.confirm_window:
            self._history = self._history[-self.confirm_window :]

        newly: list[str] = []
        if len(self._history) >= self.confirm_window:
            lcp_len = _longest_common_prefix_len(self._history)
            lcp = self._history[-1][:lcp_len]
            if len(lcp) > len(self._committed):
                newly = lcp[len(self._committed) :]
                self._committed.extend(newly)

        tentative = tokens[len(self._committed) :] if len(tokens) > len(self._committed) else []
        committed_text = " ".join(self._committed)
        tentative_text = " ".join(tentative)
        full_text = " ".join(p for p in (committed_text, tentative_text) if p)
        return {
            "committed_text": committed_text,
            "tentative_text": tentative_text,
            "full_text": full_text,
            "newly_committed": " ".join(newly),
        }

    def flush(self) -> dict[str, Any]:
        """Commit any remaining unconfirmed tail tokens from the latest hypothesis."""
        newly: list[str] = []
        if self._history:
            latest = self._history[-1]
            if len(latest) > len(self._committed):
                newly = latest[len(self._committed) :]
                self._committed.extend(newly)
            self._history.clear()
        committed_text = " ".join(self._committed)
        return {
            "committed_text": committed_text,
            "tentative_text": "",
            "full_text": committed_text,
            "newly_committed": " ".join(newly),
        }


class StreamingBanglaDictator:
    """Sliding-window PCM16 Bangla dictation with RMS VAD, LocalAgreement, and DGDA grounding."""

    def __init__(
        self,
        *,
        decoder_fn: Callable[[bytes, int], Any] | None = None,
        confirm_window: int = 2,
        energy_threshold: float = 0.008,
        window_ms: int = 2500,
        dry_run: bool = False,
    ) -> None:
        thr = float(energy_threshold)
        if not math.isfinite(thr) or thr < 0.0:
            raise ValueError(f"energy_threshold must be finite and >= 0.0, got {energy_threshold!r}")
        if int(window_ms) <= 0:
            raise ValueError(f"window_ms must be > 0, got {window_ms!r}")
        self.decoder_fn = decoder_fn
        self.energy_threshold = thr
        self.window_ms = int(window_ms)
        self.dry_run = bool(dry_run)
        self._stabilizer = LocalAgreementStabilizer(confirm_window=confirm_window)
        self._buffer = bytearray()
        self._active_chunks = 0
        self._last_tentative = ""

    def feed_pcm16(self, chunk_bytes: bytes, sr: int = 16000) -> dict[str, Any]:
        """Process one mono PCM16 audio chunk and return live stabilized dictation state."""
        sample_rate = int(sr)
        if sample_rate <= 0:
            raise ValueError(f"sr must be positive, got {sr!r}")
        raw = bytes(chunk_bytes or b"")
        usable_len = len(raw) - (len(raw) % 2)
        chunk_ms = round((float(usable_len // 2) / float(sample_rate)) * 1000.0, 2)
        rms = _pcm16_rms(raw[:usable_len])
        speech_active = bool(rms >= self.energy_threshold)

        max_buf_bytes = max(2, int(sample_rate * 2 * (self.window_ms / 1000.0)))
        max_buf_bytes -= max_buf_bytes % 2
        if usable_len > 0:
            self._buffer.extend(raw[:usable_len])
            if len(self._buffer) > max_buf_bytes:
                del self._buffer[:-max_buf_bytes]

        committed_text = " ".join(self._stabilizer._committed)
        tentative_text = self._last_tentative

        if speech_active:
            raw_hyp: str | None = None
            if self.decoder_fn is not None:
                out = self.decoder_fn(bytes(self._buffer), sample_rate)
                raw_hyp = str(out.get("text", "") if isinstance(out, dict) else (out or ""))
            elif self.dry_run:
                idx = min(self._active_chunks, len(_DRY_RUN_STREAM_HYPS) - 1)
                raw_hyp = _DRY_RUN_STREAM_HYPS[idx]
            self._active_chunks += 1
            if raw_hyp is not None:
                stab = self._stabilizer.update(raw_hyp)
                committed_text = stab["committed_text"]
                tentative_text = stab["tentative_text"]
                self._last_tentative = tentative_text

        combined = " ".join(p for p in (committed_text, tentative_text) if p).strip()
        display_text = postprocess_dictation_text(combined, spoken_punctuation=True, dedup=True)
        matched_brands = _extract_matched_brands(display_text)

        return {
            "speech_active": speech_active,
            "rms": round(rms, 6),
            "committed_text": committed_text,
            "tentative_text": tentative_text,
            "display_text": display_text,
            "matched_brands": matched_brands,
            "chunk_ms": chunk_ms,
        }

    def flush(self) -> dict[str, Any]:
        """Flush remaining tentative words and emit final post-processed dictation."""
        stab = self._stabilizer.flush()
        self._last_tentative = ""
        self._buffer.clear()
        display_text = postprocess_dictation_text(
            stab["committed_text"],
            spoken_punctuation=True,
            dedup=True,
        )
        matched_brands = _extract_matched_brands(display_text)
        return {
            "speech_active": False,
            "rms": 0.0,
            "committed_text": stab["committed_text"],
            "tentative_text": "",
            "display_text": display_text,
            "matched_brands": matched_brands,
            "chunk_ms": 0.0,
        }


__all__ = [
    "LocalAgreementStabilizer",
    "StreamingBanglaDictator",
]
