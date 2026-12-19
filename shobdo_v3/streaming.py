"""Streaming Bangla dictation with LocalAgreement prefix stabilization and live DGDA highlighting."""

from __future__ import annotations

from array import array
import math
from pathlib import Path
import re
import sys
import tempfile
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


def _suffix_prefix_overlap_len(prefix_words: list[str], new_words: list[str], max_overlap: int = 12) -> int:
    limit = min(int(max_overlap), len(prefix_words), len(new_words))
    for k in range(limit, 0, -1):
        if prefix_words[-k:] == new_words[:k]:
            return k
    return 0


def _strip_overlap_prefix(prefix_words: list[str], new_words: list[str], max_overlap: int = 12) -> list[str]:
    ov = _suffix_prefix_overlap_len(prefix_words, new_words, max_overlap=max_overlap)
    return list(new_words[ov:])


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

    def reset(self) -> None:
        """Reset active window state so the next utterance segment starts cleanly."""
        self._committed.clear()
        self._history.clear()


class StreamingBanglaDictator:
    """Sliding-window PCM16 Bangla dictation with RMS VAD, LocalAgreement, and DGDA grounding."""

    def __init__(
        self,
        *,
        decoder_fn: Callable[[bytes, int], Any] | None = None,
        confirm_window: int = 2,
        energy_threshold: float = 0.008,
        window_ms: int = 2500,
        overlap_ms: int = 500,
        silence_hangover_chunks: int = 3,
        tier: str = "mobile-q5_0",
        dry_run: bool = False,
    ) -> None:
        thr = float(energy_threshold)
        if not math.isfinite(thr) or thr < 0.0:
            raise ValueError(f"energy_threshold must be finite and >= 0.0, got {energy_threshold!r}")
        if int(window_ms) <= 0:
            raise ValueError(f"window_ms must be > 0, got {window_ms!r}")
        if int(overlap_ms) < 0:
            raise ValueError(f"overlap_ms must be >= 0, got {overlap_ms!r}")
        if int(silence_hangover_chunks) < 1:
            raise ValueError(f"silence_hangover_chunks must be >= 1, got {silence_hangover_chunks!r}")
        self.decoder_fn = decoder_fn
        self.energy_threshold = thr
        self.window_ms = int(window_ms)
        self.overlap_ms = int(overlap_ms)
        self.silence_hangover_chunks = int(silence_hangover_chunks)
        self.tier = str(tier or "mobile-q5_0").strip().lower()
        self.dry_run = bool(dry_run)
        self._stabilizer = LocalAgreementStabilizer(confirm_window=confirm_window)
        self._buffer = bytearray()
        self._active_chunks = 0
        self._last_tentative = ""
        self._finalized_segments: list[str] = []
        self._finalized_words: list[str] = []
        self._had_speech_in_segment = False
        self._silence_run = 0
        self._pipeline: Any = None
        self._default_decoder: Callable[[bytes, int], Any] | None = None

    def _get_default_decoder(self) -> Callable[[bytes, int], Any]:
        if self._default_decoder is None:
            def _decode(pcm_bytes: bytes, sample_rate: int) -> dict[str, Any]:
                if self._pipeline is None:
                    from shobdo_v3.dictation import OfflineDictationPipeline

                    self._pipeline = OfflineDictationPipeline(tier=self.tier)
                from shobdo_v3._audio import write_pcm16_wav

                with tempfile.TemporaryDirectory(prefix="shobdo_stream_") as tmpdir:
                    wav_path = write_pcm16_wav(
                        Path(tmpdir) / "window.wav",
                        pcm_bytes,
                        sample_rate=sample_rate,
                        channels=1,
                    )
                    return self._pipeline.transcribe_audio(wav_path, dry_run=False)

            self._default_decoder = _decode
        return self._default_decoder

    def _finalize_active_segment(self, *, keep_overlap_bytes: int = 0) -> None:
        stab = self._stabilizer.flush()
        seg_words = stab["committed_text"].split()
        if seg_words:
            dedup_words = _strip_overlap_prefix(self._finalized_words, seg_words)
            if dedup_words:
                self._finalized_segments.append(" ".join(dedup_words))
                self._finalized_words.extend(dedup_words)
        self._stabilizer.reset()
        self._last_tentative = ""
        self._had_speech_in_segment = False
        self._silence_run = 0
        if keep_overlap_bytes > 0:
            if len(self._buffer) > keep_overlap_bytes:
                del self._buffer[:-keep_overlap_bytes]
        else:
            self._buffer.clear()

    def _compose_transcript(self, active_committed: list[str], active_tentative: list[str]) -> tuple[str, str]:
        dedup_committed = _strip_overlap_prefix(self._finalized_words, active_committed)
        committed_words = self._finalized_words + dedup_committed
        if not active_committed and active_tentative:
            tentative_words = _strip_overlap_prefix(self._finalized_words, active_tentative)
        else:
            tentative_words = list(active_tentative)
        return " ".join(committed_words), " ".join(tentative_words)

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
        overlap_bytes = min(
            max(0, max_buf_bytes // 2),
            max(0, int(sample_rate * 2 * (self.overlap_ms / 1000.0))),
        )
        overlap_bytes -= overlap_bytes % 2

        if usable_len > 0:
            if self._buffer and (len(self._buffer) + usable_len > max_buf_bytes):
                if self._had_speech_in_segment:
                    self._finalize_active_segment(keep_overlap_bytes=overlap_bytes)
                else:
                    keep = max(0, max_buf_bytes - usable_len)
                    if keep == 0:
                        self._buffer.clear()
                    elif len(self._buffer) > keep:
                        del self._buffer[:-keep]
            self._buffer.extend(raw[:usable_len])
            if len(self._buffer) > max_buf_bytes:
                del self._buffer[:-max_buf_bytes]

        if speech_active:
            self._silence_run = 0
            self._had_speech_in_segment = True
            raw_hyp: str | None = None
            decoder = self.decoder_fn
            if decoder is None and not self.dry_run:
                decoder = self._get_default_decoder()
            if decoder is not None:
                out = decoder(bytes(self._buffer), sample_rate)
                raw_hyp = str(out.get("text", "") if isinstance(out, dict) else (out or ""))
            elif self.dry_run:
                idx = min(self._active_chunks, len(_DRY_RUN_STREAM_HYPS) - 1)
                raw_hyp = _DRY_RUN_STREAM_HYPS[idx]
            self._active_chunks += 1
            if raw_hyp is not None:
                stab = self._stabilizer.update(raw_hyp)
                active_committed = stab["committed_text"].split()
                active_tentative = stab["tentative_text"].split()
                self._last_tentative = stab["tentative_text"]
            else:
                active_committed = list(self._stabilizer._committed)
                active_tentative = self._last_tentative.split()
            committed_text, tentative_text = self._compose_transcript(active_committed, active_tentative)
        else:
            if self._had_speech_in_segment:
                self._silence_run += 1
                if self._silence_run >= self.silence_hangover_chunks:
                    self._finalize_active_segment(keep_overlap_bytes=0)
                    committed_text = " ".join(self._finalized_words)
                    tentative_text = ""
                else:
                    committed_text, tentative_text = self._compose_transcript(
                        list(self._stabilizer._committed),
                        self._last_tentative.split(),
                    )
            else:
                committed_text = " ".join(self._finalized_words)
                tentative_text = ""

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
            "finalized_segments": list(self._finalized_segments),
            "chunk_ms": chunk_ms,
        }

    def flush(self) -> dict[str, Any]:
        """Flush remaining tentative words and emit final post-processed dictation."""
        self._finalize_active_segment(keep_overlap_bytes=0)
        committed_text = " ".join(self._finalized_words)
        display_text = postprocess_dictation_text(
            committed_text,
            spoken_punctuation=True,
            dedup=True,
        )
        matched_brands = _extract_matched_brands(display_text)
        return {
            "speech_active": False,
            "rms": 0.0,
            "committed_text": committed_text,
            "tentative_text": "",
            "display_text": display_text,
            "matched_brands": matched_brands,
            "finalized_segments": list(self._finalized_segments),
            "chunk_ms": 0.0,
        }


__all__ = [
    "LocalAgreementStabilizer",
    "StreamingBanglaDictator",
]
