"""Shobdo Full-Duplex Real-Time Bangla Voice-to-Voice Conversational Pipeline."""

from __future__ import annotations
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
import math, threading, time
from typing import Any
from shobdo.pipeline import CalibratedRepairGuard, RepairDecision
from shobdo.streaming_api import split_bangla_sentences
from shobdo_ear import route_to_sense_mode
from shobdo_ear.frontend import resample_fir
from shobdo_pulse.model import ACCENT_LABELS, PulseConfig, PulseFrameResult, StreamingEndpointer
from shobdo_pulse.runtime import PulseONNX

REGIONAL_DIALECT_ACCENTS: frozenset[str] = frozenset({"sylhet", "chittagong", "noakhali_barishal"})


def _finite_nonneg(value: float) -> float:
    return val if math.isfinite(val := float(value)) and val >= 0.0 else 0.0


@dataclass(frozen=True)
class DuplexConfig:
    """Configuration for real-time full-duplex Bangla Voice-to-Voice streaming."""
    input_sample_rate: int = 16000
    output_sample_rate: int = 24000
    frame_ms: int = 20
    onset_threshold: float = 0.55
    offset_threshold: float = 0.35
    endpoint_threshold: float = 0.65
    min_speech_ms: int = 120
    hangover_ms: int = 400
    endpoint_fast_hangover_ms: int = 160
    barge_in_ms: int = 100
    barge_in_threshold: float | None = None
    preroll_ms: int = 160
    use_kn3_lm: bool = True
    sense_mode: str | None = "auto"
    dialect_confidence_threshold: float = 0.55
    voice: str = "bd_female"
    speed: float = 1.0
    tts_chunk_chars: int = 120
    max_utterance_ms: int = 20000

    def __post_init__(self) -> None:
        if self.input_sample_rate <= 0 or self.output_sample_rate <= 0: raise ValueError("Sample rates must be positive integers")
        if self.frame_ms <= 0: raise ValueError(f"frame_ms must be positive, got {self.frame_ms!r}")
        if self.tts_chunk_chars < 16: raise ValueError(f"tts_chunk_chars must be >= 16, got {self.tts_chunk_chars!r}")
        if self.max_utterance_ms < self.min_speech_ms: raise ValueError("max_utterance_ms must be >= min_speech_ms")
        if not math.isfinite(float(self.speed)) or float(self.speed) <= 0.0: raise ValueError(f"speed must be a finite positive float, got {self.speed!r}")

    @property
    def frame_samples(self) -> int: return (self.input_sample_rate * self.frame_ms) // 1000
    @property
    def preroll_frames(self) -> int: return max(1, math.ceil(self.preroll_ms / self.frame_ms))
    @property
    def max_utterance_samples(self) -> int: return (self.input_sample_rate * self.max_utterance_ms) // 1000
    def to_dict(self) -> dict[str, Any]: return asdict(self)


@dataclass(frozen=True)
class DuplexLatencyBreakdown:
    """Per-stage millisecond latency accounting for a full-duplex conversational turn."""
    vad_ms: float; asr_ms: float; sense_ms: float; tts_first_audio_ms: float; tts_total_ms: float; total_turn_ms: float

    def to_dict(self) -> dict[str, float]:
        return {k: round(_finite_nonneg(getattr(self, k)), 4) for k in ("vad_ms", "asr_ms", "sense_ms", "tts_first_audio_ms", "tts_total_ms", "total_turn_ms")}


@dataclass(frozen=True)
class DuplexTurnResult:
    """Structured outcome of one completed or barge-in-interrupted Voice-to-Voice turn."""
    turn_id: int; ear_text: str; sense_text: str; sense_mode: str; response_text: str
    accent_label: str; accent_confidence: float; mean_snr_db: float; utterance_duration_ms: float
    audio_chunks: tuple[tuple[float, ...], ...]; output_sample_rate: int
    interrupted_by_barge_in: bool; barge_in_at_chunk: int | None; barge_in_count: int
    latency: DuplexLatencyBreakdown; repair_decision: dict[str, Any] | None = None
    speaker_id: str | None = None; speaker_embedding_norm: float | None = None

    @property
    def total_output_samples(self) -> int: return sum(len(c) for c in self.audio_chunks)

    def to_dict(self, *, include_audio: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "turn_id": int(self.turn_id), "ear_text": str(self.ear_text), "sense_text": str(self.sense_text),
            "sense_mode": str(self.sense_mode), "response_text": str(self.response_text),
            "accent_label": str(self.accent_label), "accent_confidence": round(float(self.accent_confidence), 6),
            "mean_snr_db": round(float(self.mean_snr_db), 4), "utterance_duration_ms": round(_finite_nonneg(self.utterance_duration_ms), 3),
            "num_audio_chunks": len(self.audio_chunks), "total_output_samples": self.total_output_samples,
            "output_sample_rate": int(self.output_sample_rate), "interrupted_by_barge_in": bool(self.interrupted_by_barge_in),
            "barge_in_at_chunk": self.barge_in_at_chunk, "barge_in_count": int(self.barge_in_count), "latency": self.latency.to_dict(),
        }
        if self.repair_decision is not None: payload["repair_decision"] = self.repair_decision
        if self.speaker_id is not None: payload["speaker_id"] = self.speaker_id
        if self.speaker_embedding_norm is not None: payload["speaker_embedding_norm"] = round(float(self.speaker_embedding_norm), 6)
        if include_audio: payload["audio_chunks"] = [list(c) for c in self.audio_chunks]
        return payload


class ShobdoDuplexEngine:
    """Real-time full-duplex Bangla Voice-to-Voice engine with Pulse VAD barge-in cancellation."""

    def __init__(self, *, config: DuplexConfig | None = None, pulse: PulseONNX | None = None, ear: Any = None,
                 sense: Any = None, voice: Any = None, clear: Any = None, echo: Any = None,
                 asr_fn: Callable[[Sequence[float], int], str] | None = None,
                 sense_fn: Callable[[str, str], str] | None = None,
                 responder_fn: Callable[[str, dict[str, Any]], str] | None = None,
                 tts_fn: Callable[[str, str, float], tuple[Sequence[float], int]] | None = None,
                 repair_guard: CalibratedRepairGuard | None = None,
                 on_barge_in: Callable[[dict[str, Any]], None] | None = None,
                 on_audio_chunk: Callable[[Sequence[float], int, int], None] | None = None,
                 barge_in_probe_fn: Callable[[int], Sequence[float] | None] | None = None,
                 clock_fn: Callable[[], float] | None = None) -> None:
        self.config = config or DuplexConfig()
        if pulse is not None:
            self.pulse = pulse
        else:
            ep = StreamingEndpointer(
                frame_ms=self.config.frame_ms, onset_threshold=self.config.onset_threshold,
                offset_threshold=self.config.offset_threshold, endpoint_threshold=self.config.endpoint_threshold,
                min_speech_ms=self.config.min_speech_ms, hangover_ms=self.config.hangover_ms,
                endpoint_fast_hangover_ms=self.config.endpoint_fast_hangover_ms,
                barge_in_ms=self.config.barge_in_ms, barge_in_threshold=self.config.barge_in_threshold,
            )
            self.pulse = PulseONNX(config=PulseConfig(sample_rate=self.config.input_sample_rate, frame_ms=self.config.frame_ms), endpointer=ep, fallback_mode=True)
        self.ear, self.sense, self.voice, self.clear, self.echo = ear, sense, voice, clear, echo
        self.asr_fn, self.sense_fn, self.responder_fn, self.tts_fn = asr_fn, sense_fn, responder_fn, tts_fn
        self.repair_guard, self.on_barge_in, self.on_audio_chunk, self.barge_in_probe_fn = repair_guard, on_barge_in, on_audio_chunk, barge_in_probe_fn
        self._clock: Callable[[], float] = clock_fn or time.perf_counter
        self._cancel_event = threading.Event()
        self.reset()

    def reset(self) -> None:
        """Reset streaming audio buffers, Pulse state, turn counter, and barge-in flags."""
        self.pulse.reset_state()
        self._pcm_remainder: list[float] = []
        self._preroll_frames: deque[list[float]] = deque(maxlen=self.config.preroll_frames)
        self._utterance_pcm: list[float] = []
        self._utterance_frames: list[PulseFrameResult] = []
        self._collecting, self._turn_vad_ms, self._turn_counter = False, 0.0, 0
        self.is_speaking_tts = self.tts_cancelled = False
        self._cancel_event.clear()
        self.barge_in_events: list[dict[str, Any]] = []
        self.last_frames: list[PulseFrameResult] = []

    def begin_tts_playback(self) -> None: self._cancel_event.clear(); self.tts_cancelled = False; self.is_speaking_tts = True
    def end_tts_playback(self) -> None: self.is_speaking_tts = False

    def cancel_tts(self, *, reason: str = "user_barge_in", frame: PulseFrameResult | None = None, chunk_index: int | None = None) -> dict[str, Any]:
        """Immediately cancel active TTS synthesis/playback and emit a barge-in audit event."""
        self.tts_cancelled, self.is_speaking_tts = True, False
        self._cancel_event.set()
        event = {
            "reason": str(reason), "timestamp_ms": round(frame.timestamp_ms, 3) if frame is not None else 0.0,
            "frame_index": int(frame.frame_index) if frame is not None else -1,
            "speech_prob": round(frame.speech_prob, 6) if frame is not None else 0.0,
            "snr_est_db": round(frame.snr_est_db, 4) if frame is not None else 0.0, "chunk_index": chunk_index,
        }
        self.barge_in_events.append(event)
        if self.on_barge_in is not None: self.on_barge_in(event)
        return event

    def _default_output_sr(self) -> int:
        meta = getattr(self.voice, "meta", None)
        return int(meta["sample_rate"]) if isinstance(meta, dict) and "sample_rate" in meta else int(self.config.output_sample_rate)

    def _aggregate_accent_and_snr(self, frames: list[PulseFrameResult]) -> tuple[str, float, float]:
        if not frames: return ACCENT_LABELS[0], 1.0, 0.0
        sf = [f for f in frames if f.state != "hangover"] or frames
        n_cls = self.pulse.config.n_accent_classes
        denom = float(len(sf))
        avg = [sum(f.accent_probs[i] for f in sf if i < len(f.accent_probs)) / denom for i in range(n_cls)]
        best_i = max(range(max(1, n_cls - 1)), key=lambda i: avg[i])
        labels = self.pulse.config.accent_labels
        return (labels[best_i] if best_i < len(labels) else f"accent_{best_i}"), avg[best_i], sum(f.snr_est_db for f in sf) / denom

    def _resolve_sense_mode(self, ear_text: str, accent_label: str, accent_conf: float) -> str:
        if not (mode := self.config.sense_mode): return ""
        if mode != "auto": return str(mode)
        return route_to_sense_mode(ear_text, dialect_hint=(accent_label in REGIONAL_DIALECT_ACCENTS and accent_conf >= float(self.config.dialect_confidence_threshold)))

    def _run_asr(self, pcm: list[float]) -> str:
        asr_pcm = self.clear.enhance_pcm(pcm, sample_rate=self.config.input_sample_rate) if self.clear is not None else pcm
        if self.asr_fn is not None: return str(self.asr_fn(asr_pcm, self.config.input_sample_rate) or "").strip()
        if self.ear is not None:
            try: out = self.ear.transcribe(asr_pcm, sample_rate=self.config.input_sample_rate, nbest_lm=self.config.use_kn3_lm)
            except TypeError: out = self.ear.transcribe(asr_pcm, sample_rate=self.config.input_sample_rate)
            return str((out.get("text") if isinstance(out, dict) else out) or "").strip()
        raise ValueError("ShobdoDuplexEngine requires either `ear` or `asr_fn` to transcribe speech")

    def _run_sense(self, ear_text: str, eff_mode: str) -> tuple[str, RepairDecision | None]:
        if not ear_text or not eff_mode or (self.sense_fn is None and self.sense is None): return ear_text, None
        def _invoke(text: str) -> str:
            if self.sense_fn is not None: return str(self.sense_fn(text, eff_mode) or "").strip()
            return str(self.sense.run(text, mode=eff_mode) or "").strip() if self.sense is not None else text
        if self.repair_guard is not None:
            dec = self.repair_guard.repair(ear_text, _invoke, confidence=getattr(self.ear, "last_confidence", None) if self.ear is not None else None)
            return dec.text, dec
        return _invoke(ear_text), None

    def _synthesize_segment(self, text: str) -> tuple[tuple[float, ...], int]:
        fn = self.tts_fn if self.tts_fn is not None else (self.voice.speak if self.voice is not None else None)
        if fn is None: raise ValueError("ShobdoDuplexEngine requires either `voice` or `tts_fn` to synthesize speech")
        audio, sr = fn(text, self.config.voice, self.config.speed) if self.tts_fn is not None else self.voice.speak(text, voice=self.config.voice, speed=self.config.speed)
        return tuple(float(x) for x in audio), int(sr)

    def _probe_barge_in_during_tts(self, mic_pcm: Sequence[float], *, chunk_index: int) -> bool:
        if not (samples := [float(x) for x in mic_pcm]): return False
        step, buf, pos, fired = self.config.frame_samples, self._pcm_remainder + samples, 0, False
        while pos + step <= len(buf):
            frame = buf[pos : pos + step]; pos += step; t0 = self._clock()
            fr = self.pulse.process_frame(frame, tts_active=(not fired and self.is_speaking_tts))
            self._turn_vad_ms += (self._clock() - t0) * 1000.0; self.last_frames.append(fr)
            if fr.is_barge_in: self.cancel_tts(reason="user_barge_in", frame=fr, chunk_index=chunk_index); self._start_utterance_capture(frame, fr); fired = True
            elif fired and self._collecting: self._append_utterance_frame(frame, fr)
            else: self._preroll_frames.append(frame)
        self._pcm_remainder = buf[pos:]
        return fired

    def _start_utterance_capture(self, frame: list[float], fr: PulseFrameResult) -> None:
        self._collecting, self._utterance_pcm, self._utterance_frames = True, [x for pre in self._preroll_frames for x in pre] + frame, [fr]

    def _append_utterance_frame(self, frame: list[float], fr: PulseFrameResult) -> None:
        if len(self._utterance_pcm) + len(frame) <= self.config.max_utterance_samples:
            self._utterance_pcm.extend(frame); self._utterance_frames.append(fr)

    def _pop_and_finalize(self, *, barge_in_probe_fn: Callable[[int], Sequence[float] | None] | None = None, flush_ep: bool = False) -> DuplexTurnResult:
        if flush_ep: self.pulse.endpointer.flush()
        pcm, frames, vad_ms = list(self._utterance_pcm), list(self._utterance_frames), self._turn_vad_ms
        self._collecting, self._utterance_pcm, self._utterance_frames, self._turn_vad_ms = False, [], [], 0.0
        return self._finalize_turn(pcm, frames, vad_ms, barge_in_probe_fn=barge_in_probe_fn)

    def _finalize_turn(self, utterance_pcm: list[float], utterance_frames: list[PulseFrameResult], vad_ms: float, *,
                       barge_in_probe_fn: Callable[[int], Sequence[float] | None] | None = None) -> DuplexTurnResult:
        self._turn_counter += 1; turn_id = self._turn_counter
        utt_dur_ms = 1000.0 * len(utterance_pcm) / float(self.config.input_sample_rate)
        accent_label, accent_conf, mean_snr = self._aggregate_accent_and_snr(utterance_frames)
        barge_before, speaker_id, speaker_emb_norm = len(self.barge_in_events), None, None
        if self.echo is not None and utterance_pcm:
            emb = self.echo.embed_audio(utterance_pcm, sample_rate=self.config.input_sample_rate)
            speaker_emb_norm = float(sum(float(v) * float(v) for v in emb) ** 0.5)
            speaker_id = f"spk_{int(''.join('1' if float(v) >= 0.0 else '0' for v in emb[:16]) or '0', 2):04x}"
        t0 = self._clock(); ear_text = self._run_asr(utterance_pcm); asr_ms = max(0.0, (self._clock() - t0) * 1000.0)
        eff_mode = self._resolve_sense_mode(ear_text, accent_label, accent_conf)
        t0 = self._clock(); sense_text, decision = self._run_sense(ear_text, eff_mode); sense_ms = max(0.0, (self._clock() - t0) * 1000.0)
        if self.responder_fn is not None and sense_text:
            ctx = {"turn_id": turn_id, "ear_text": ear_text, "sense_mode": eff_mode, "accent_label": accent_label, "accent_confidence": accent_conf, "mean_snr_db": mean_snr}
            response_text = str(self.responder_fn(sense_text, ctx) or "").strip()
        else:
            response_text = sense_text
        audio_chunks: list[tuple[float, ...]] = []
        out_sr, tts_first_ms, tts_total_ms, interrupted, barge_chunk = self._default_output_sr(), 0.0, 0.0, False, None
        probe_fn = barge_in_probe_fn if barge_in_probe_fn is not None else self.barge_in_probe_fn
        if response_text and (self.tts_fn is not None or self.voice is not None):
            segments = split_bangla_sentences(response_text, max_chars=self.config.tts_chunk_chars)
            self.begin_tts_playback(); t_tts = self._clock()
            try:
                for idx, seg in enumerate(segments):
                    if self._cancel_event.is_set() or self.tts_cancelled or (probe_fn is not None and (mic := probe_fn(idx)) and self._probe_barge_in_during_tts(mic, chunk_index=idx)):
                        interrupted, barge_chunk = True, idx; break
                    seg_pcm, seg_sr = self._synthesize_segment(seg); out_sr = int(seg_sr)
                    if idx == 0: tts_first_ms = max(0.0, (self._clock() - t_tts) * 1000.0)
                    audio_chunks.append(seg_pcm)
                    if self.on_audio_chunk is not None: self.on_audio_chunk(seg_pcm, out_sr, idx)
                    if self._cancel_event.is_set() or self.tts_cancelled: interrupted, barge_chunk = True, idx + 1; break
            finally:
                tts_total_ms = max(0.0, (self._clock() - t_tts) * 1000.0); self.end_tts_playback()
        return DuplexTurnResult(
            turn_id=turn_id, ear_text=ear_text, sense_text=sense_text, sense_mode=eff_mode, response_text=response_text,
            accent_label=accent_label, accent_confidence=accent_conf, mean_snr_db=mean_snr, utterance_duration_ms=utt_dur_ms,
            audio_chunks=tuple(audio_chunks), output_sample_rate=out_sr, interrupted_by_barge_in=interrupted,
            barge_in_at_chunk=barge_chunk, barge_in_count=len(self.barge_in_events) - barge_before,
            latency=DuplexLatencyBreakdown(vad_ms=vad_ms, asr_ms=asr_ms, sense_ms=sense_ms, tts_first_audio_ms=tts_first_ms, tts_total_ms=tts_total_ms, total_turn_ms=vad_ms + asr_ms + sense_ms + tts_total_ms),
            repair_decision=asdict(decision) if decision is not None else None, speaker_id=speaker_id, speaker_embedding_norm=speaker_emb_norm,
        )

    def feed_audio_chunk(self, pcm_chunk: Sequence[float], *, sample_rate: int | None = None, tts_active: bool | None = None,
                         barge_in_probe_fn: Callable[[int], Sequence[float] | None] | None = None) -> list[DuplexTurnResult]:
        """Feed streaming 16 kHz PCM into the full-duplex pipeline and return any completed turns."""
        sr = self.config.input_sample_rate if sample_rate is None else int(sample_rate)
        samples = [float(x) for x in pcm_chunk]
        if sr != self.config.input_sample_rate and samples: samples = resample_fir(samples, sr, self.config.input_sample_rate)
        self._pcm_remainder.extend(samples)
        step, completed, pos, total, explicit_tts = self.config.frame_samples, [], 0, len(self._pcm_remainder), tts_active
        self.last_frames = []
        while pos + step <= total:
            frame = self._pcm_remainder[pos : pos + step]; pos += step
            eff_tts = self.is_speaking_tts if explicit_tts is None else (explicit_tts and not self.tts_cancelled)
            t0 = self._clock(); fr = self.pulse.process_frame(frame, tts_active=eff_tts)
            self._turn_vad_ms += max(0.0, (self._clock() - t0) * 1000.0); self.last_frames.append(fr)
            if fr.is_barge_in: self.cancel_tts(reason="user_barge_in", frame=fr); explicit_tts = False; self._start_utterance_capture(frame, fr)
            elif fr.state == "onset": self._start_utterance_capture(frame, fr)
            elif fr.state in ("speech", "hangover"):
                if not self._collecting: self._start_utterance_capture(frame, fr)
                else: self._append_utterance_frame(frame, fr)
                if len(self._utterance_pcm) >= self.config.max_utterance_samples:
                    completed.append(self._pop_and_finalize(barge_in_probe_fn=barge_in_probe_fn, flush_ep=True))
            elif fr.is_endpoint:
                if self._collecting and self._utterance_pcm: completed.append(self._pop_and_finalize(barge_in_probe_fn=barge_in_probe_fn))
            else: self._preroll_frames.append(frame)
        if pos > 0: self._pcm_remainder = self._pcm_remainder[pos:]
        return completed

    def flush(self, *, barge_in_probe_fn: Callable[[int], Sequence[float] | None] | None = None) -> DuplexTurnResult | None:
        """Force-commit any in-progress user speech utterance at end-of-stream."""
        return self._pop_and_finalize(barge_in_probe_fn=barge_in_probe_fn, flush_ep=True) if (self._collecting and self._utterance_pcm) else None

    def stream_session(self, audio_chunks: Iterable[Sequence[float]], *, sample_rate: int | None = None, flush_tail: bool = True) -> list[DuplexTurnResult]:
        turns = [t for ch in audio_chunks for t in self.feed_audio_chunk(ch, sample_rate=sample_rate)]
        if flush_tail and (tail := self.flush()) is not None: turns.append(tail)
        return turns


__all__ = ["DuplexConfig", "DuplexLatencyBreakdown", "DuplexTurnResult", "REGIONAL_DIALECT_ACCENTS", "ShobdoDuplexEngine"]
