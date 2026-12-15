"""Lightweight ONNX Runtime + pure-Python fallback wrapper for Shobdo Pulse v1.0 streaming VAD."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any

from shobdo_ear.frontend import resample_fir
from shobdo_pulse.model import (
    PULSE_LOG_FLOOR,
    PULSE_SNR_MAX_DB,
    PULSE_SNR_MIN_DB,
    PulseConfig,
    PulseFrameResult,
    StreamingEndpointer,
    _softmax,
    build_pulse_hann_window,
    build_pulse_mel_bank,
    extract_pulse_logmel_frame,
)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return lo
    return lo if val < lo else hi if val > hi else val


class PulseONNX:
    """Lightweight 1-thread ONNX Runtime streaming wrapper for Shobdo Pulse v1.0.

    Supports both:
    - Live Selective-INT8 ONNX inference (`model_path=".../shobdo-pulse-v1-int8.onnx"`, `threads=1`)
    - Deterministic zero-dependency pure-Python energy/spectral fallback mode (`fallback_mode=True`
      or `model_path=None`) for lightweight environments and unit testing without model weights.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        threads: int = 1,
        config: PulseConfig | None = None,
        endpointer: StreamingEndpointer | None = None,
        fallback_mode: bool | None = None,
    ) -> None:
        self.threads = max(1, int(threads))
        self.meta: dict[str, Any] = {}
        self.session: Any = None
        self._np: Any = None
        self.model_path: Path | None = None

        use_fallback = bool(fallback_mode) if fallback_mode is not None else (model_path is None)
        self.fallback_mode: bool = use_fallback

        if not self.fallback_mode:
            if model_path is None:
                raise ValueError("model_path is required when fallback_mode=False")
            raw_path = Path(model_path)
            resolved = (raw_path / "shobdo-pulse-v1-int8.onnx") if raw_path.is_dir() else raw_path
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"Shobdo Pulse ONNX model not found: {resolved}. "
                    "Pass fallback_mode=True to use pure-Python energy/spectral fallback."
                )
            self.model_path = resolved
            cand_meta = [
                resolved.parent / "shobdo-pulse-meta.json",
                resolved.with_suffix(".json"),
            ]
            meta_p = next((p for p in cand_meta if p.is_file()), None)
            if meta_p is not None:
                self.meta = json.loads(meta_p.read_text(encoding="utf-8"))

        if config is not None:
            self.config = config
        else:
            cfg_meta = self.meta.get("config") if isinstance(self.meta.get("config"), dict) else {}
            valid_keys = {
                "sample_rate",
                "frame_ms",
                "n_fft",
                "n_mels",
                "fmin",
                "fmax",
                "preemph",
                "d_model",
                "n_blocks",
                "conv_kernel",
                "d_ff",
                "gru_hidden",
                "n_accent_classes",
                "dropout",
            }
            filtered = {k: cfg_meta[k] for k in valid_keys if k in cfg_meta}
            self.config = PulseConfig(**filtered) if filtered else PulseConfig()

        self.mel_mean: list[float] | None = (
            [float(v) for v in self.meta["mel_mean"]]
            if isinstance(self.meta.get("mel_mean"), list) and len(self.meta["mel_mean"]) == self.config.n_mels
            else None
        )
        self.mel_inv_std: list[float] | None = (
            [float(v) for v in self.meta["mel_inv_std"]]
            if isinstance(self.meta.get("mel_inv_std"), list) and len(self.meta["mel_inv_std"]) == self.config.n_mels
            else None
        )

        self.endpointer: StreamingEndpointer = (
            endpointer
            if endpointer is not None
            else StreamingEndpointer(frame_ms=self.config.frame_ms)
        )

        if not self.fallback_mode:
            import numpy as np
            import onnxruntime as ort

            self._np = np
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(self.model_path), opts, providers=["CPUExecutionProvider"]
            )
            self._input_names = [i.name for i in self.session.get_inputs()]
            self._output_names = [o.name for o in self.session.get_outputs()]
            self._win_np = np.asarray(
                build_pulse_hann_window(self.config.frame_samples), dtype=np.float32
            )
            mel_bank = build_pulse_mel_bank(
                self.config.sample_rate,
                self.config.n_fft,
                self.config.n_mels,
                self.config.fmin,
                self.config.fmax,
            )
            mel_mat = np.zeros(
                (self.config.n_fft // 2 + 1, self.config.n_mels), dtype=np.float32
            )
            for m, sparse in enumerate(mel_bank):
                for k, w in sparse:
                    mel_mat[int(k), m] = np.float32(w)
            self._mel_mat_np = mel_mat
            self._mel_mean_np = (
                np.asarray(self.mel_mean, dtype=np.float32)
                if self.mel_mean is not None
                else None
            )
            self._mel_inv_std_np = (
                np.asarray(self.mel_inv_std, dtype=np.float32)
                if self.mel_inv_std is not None
                else None
            )
            self._log_floor_f32 = float(math.log(PULSE_LOG_FLOOR))

        self.reset_state()

    def reset_state(self) -> None:
        """Reset all causal audio buffers, model caches, noise tracker, and endpointer state."""
        self._pcm_remainder: list[float] = []
        self._prev_sample: float = 0.0
        self._frame_index: int = 0
        self._noise_floor_power: float = 1e-5
        self._speech_ema_power: float = 0.0
        self._prev_speech_prob: float = 0.0
        self.endpointer.reset()
        if not self.fallback_mode and self._np is not None:
            self._cache = self._np.zeros((1, self.config.cache_dim), dtype=self._np.float32)
        else:
            self._cache = None

    def _extract_frame_mel_np(self, frame_pcm: Sequence[float]) -> tuple[Any, float]:
        """Vectorized NumPy 40-bin causal log-mel extraction matching extract_pulse_logmel_frame."""
        np = self._np
        win_len = self.config.frame_samples
        preemph = np.float32(self.config.preemph)
        prev0 = float(self._prev_sample) if math.isfinite(float(self._prev_sample)) else 0.0
        raw = np.asarray(frame_pcm, dtype=np.float32).reshape(-1)
        if raw.size >= win_len:
            buf = raw[:win_len]
            if not bool(np.all(np.isfinite(buf))):
                buf = np.where(np.isfinite(buf), buf, np.float32(0.0))
            next_prev = float(buf[-1])
        else:
            buf = np.zeros((win_len,), dtype=np.float32)
            if raw.size > 0:
                clean_raw = raw if bool(np.all(np.isfinite(raw))) else np.where(np.isfinite(raw), raw, np.float32(0.0))
                buf[: raw.size] = clean_raw
            next_prev = 0.0
        prev_arr = np.empty((win_len,), dtype=np.float32)
        prev_arr[0] = np.float32(prev0)
        prev_arr[1:] = buf[:-1]
        windowed = (buf - preemph * prev_arr) * self._win_np
        spec = np.fft.rfft(windowed, n=self.config.n_fft)
        pwr = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel = np.log(np.maximum(pwr @ self._mel_mat_np, np.float32(PULSE_LOG_FLOOR)))
        if self._mel_mean_np is not None and self._mel_inv_std_np is not None:
            mel = (mel - self._mel_mean_np) * self._mel_inv_std_np
        if not bool(np.all(np.isfinite(mel))):
            mel = np.where(np.isfinite(mel), mel, np.float32(self._log_floor_f32))
        return mel.astype(np.float32, copy=False).reshape(1, 1, self.config.n_mels), next_prev

    def _infer_frame_onnx(self, mel_40: Any) -> tuple[float, float, tuple[float, ...], float]:
        np = self._np
        mel_arr = (
            mel_40
            if (hasattr(mel_40, "shape") and mel_40.shape == (1, 1, self.config.n_mels))
            else np.asarray(mel_40, dtype=np.float32).reshape(1, 1, self.config.n_mels)
        )
        feed = {"mel": mel_arr, "cache_in": self._cache}
        outs = self.session.run(None, feed)
        out_map = {name: outs[idx] for idx, name in enumerate(self._output_names)}
        sp = float(out_map.get("speech_prob", outs[0]).reshape(-1)[0])
        ep = float(out_map.get("endpoint_prob", outs[1]).reshape(-1)[0])
        acc_raw = out_map.get("accent_logits", outs[2]).reshape(-1).tolist()
        snr = float(out_map.get("snr_est_db", outs[3]).reshape(-1)[0])
        self._cache = out_map.get("cache_out", outs[4])
        sp = _clamp(sp, 0.0, 1.0)
        ep = _clamp(ep, 0.0, 1.0)
        acc = tuple(float(v) if math.isfinite(float(v)) else 0.0 for v in acc_raw)
        snr = _clamp(snr, PULSE_SNR_MIN_DB, PULSE_SNR_MAX_DB)
        return sp, ep, acc, snr

    def _infer_frame_fallback(
        self,
        frame_pcm: Sequence[float],
        mel_40: list[float],
    ) -> tuple[float, float, tuple[float, ...], float]:
        """Deterministic pure-Python energy + spectral-band + ZCR speech/endpoint/accent/SNR estimator."""
        n = len(frame_pcm)
        if n == 0:
            n_cls = self.config.n_accent_classes
            logits = tuple(-2.0 if i < n_cls - 1 else 2.5 for i in range(n_cls))
            return 0.0, 0.0, logits, PULSE_SNR_MIN_DB

        power = 0.0
        zc = 0
        prev_s = 0.0
        for idx, raw in enumerate(frame_pcm):
            s = float(raw) if math.isfinite(float(raw)) else 0.0
            power += s * s
            if idx > 0 and ((prev_s >= 0.0) != (s >= 0.0)):
                zc += 1
            prev_s = s
        mean_power = power / float(n)
        rms = math.sqrt(mean_power)
        zcr = zc / float(max(n - 1, 1))

        # Speech formant band (~250-3400 Hz -> bins 4..26 of 40-bin mel) vs upper noise band (bins 28..39).
        n_mels = len(mel_40)
        lo_s = max(1, n_mels // 10)
        hi_s = max(lo_s + 1, int(n_mels * 0.65))
        voice_band = sum(mel_40[lo_s:hi_s]) / float(max(hi_s - lo_s, 1))
        high_band = sum(mel_40[hi_s:]) / float(max(n_mels - hi_s, 1))
        spectral_tilt = voice_band - high_band  # Voiced speech has strong positive formant tilt vs white noise.

        # Spectral concentration (peakiness across mel bins: voiced harmonics peak strongly vs flat noise).
        mel_mean = sum(mel_40) / float(max(n_mels, 1))
        mel_var = sum((v - mel_mean) ** 2 for v in mel_40) / float(max(n_mels, 1))
        mel_std = math.sqrt(mel_var)

        # Estimate SNR against slowly tracking noise floor.
        snr_ratio = max(mean_power, 1e-10) / max(self._noise_floor_power, 1e-10)
        snr_est_db = _clamp(10.0 * math.log10(snr_ratio), PULSE_SNR_MIN_DB, PULSE_SNR_MAX_DB)

        # Combine RMS energy, formant tilt, spectral peakiness, SNR margin, and speech ZCR range.
        rms_db = 20.0 * math.log10(max(rms, 1e-6))
        zcr_penalty = 0.0 if (0.005 <= zcr <= 0.42) else -3.0
        # Flat white noise has mel_std ~ 0.4-0.8 and spectral_tilt <= 0.2; voiced Bangla speech has higher tilt & peakiness.
        vad_logit = (
            0.22 * (rms_db + 34.0)
            + 0.45 * (spectral_tilt - 0.55)
            + 0.55 * (mel_std - 1.10)
            + 0.14 * (snr_est_db - 4.0)
            + zcr_penalty
        )
        speech_prob = _clamp(_sigmoid(vad_logit), 0.0, 1.0)

        # Update adaptive noise floor only during non-speech frames to avoid speech tracking.
        if speech_prob < 0.35:
            alpha = 0.08 if mean_power < self._noise_floor_power else 0.02
            self._noise_floor_power = max(1e-7, (1.0 - alpha) * self._noise_floor_power + alpha * mean_power)
        else:
            self._speech_ema_power = 0.85 * self._speech_ema_power + 0.15 * mean_power

        # Endpoint probability rises cleanly when speech drops sharply after active energy.
        energy_drop = (self._speech_ema_power > 2e-4) and (mean_power < 0.20 * self._speech_ema_power)
        ep_logit = (
            2.2 * (self._prev_speech_prob - speech_prob)
            + (1.8 if (energy_drop and speech_prob < 0.35) else -1.8)
        )
        endpoint_prob = _clamp(_sigmoid(ep_logit), 0.0, 1.0)
        self._prev_speech_prob = 0.7 * self._prev_speech_prob + 0.3 * speech_prob

        # Deterministic 6-class accent logits (non_speech wins on silence/noise; standard_bd default on voiced speech).
        n_cls = self.config.n_accent_classes
        raw_logits = [-1.2] * n_cls
        if speech_prob < 0.35:
            raw_logits[-1] = 2.6 - 2.0 * speech_prob
            raw_logits[0] = -0.8 + 1.2 * speech_prob
        else:
            raw_logits[0] = 1.6 + 0.25 * _clamp(spectral_tilt, -2.0, 4.0)
            if n_cls > 1:
                raw_logits[1] = 0.35 + 0.10 * _clamp(mel_std, 0.0, 4.0)
            if n_cls > 2:
                raw_logits[2] = -0.35
            if n_cls > 3:
                raw_logits[3] = -0.45
            if n_cls > 4:
                raw_logits[4] = -0.50
            raw_logits[-1] = -2.2
        return speech_prob, endpoint_prob, tuple(raw_logits), snr_est_db

    def process_frame(
        self,
        frame_pcm: Sequence[float],
        *,
        tts_active: bool = False,
    ) -> PulseFrameResult:
        """Process a single 20 ms causal PCM frame and step the StreamingEndpointer."""
        if self.fallback_mode or self._np is None:
            mel_40, next_prev = extract_pulse_logmel_frame(
                frame_pcm,
                config=self.config,
                prev_sample=self._prev_sample,
                mean=self.mel_mean,
                inv_std=self.mel_inv_std,
                return_state=True,
            )
            self._prev_sample = next_prev
            if self.fallback_mode:
                sp, ep, acc_logits, snr_db = self._infer_frame_fallback(frame_pcm, mel_40)
            else:
                sp, ep, acc_logits, snr_db = self._infer_frame_onnx(mel_40)
        else:
            mel_arr, next_prev = self._extract_frame_mel_np(frame_pcm)
            self._prev_sample = next_prev
            sp, ep, acc_logits, snr_db = self._infer_frame_onnx(mel_arr)

        state = self.endpointer.step(sp, ep, tts_active=tts_active)
        acc_probs = _softmax(acc_logits)
        labels = self.config.accent_labels
        best_idx = max(range(len(acc_logits)), key=lambda i: acc_logits[i]) if acc_logits else 0
        accent_label = labels[best_idx] if best_idx < len(labels) else f"accent_{best_idx}"

        idx = self._frame_index
        self._frame_index += 1
        return PulseFrameResult(
            frame_index=idx,
            timestamp_ms=float(idx * self.config.frame_ms),
            speech_prob=sp,
            endpoint_prob=ep,
            accent_logits=acc_logits,
            accent_probs=acc_probs,
            accent_label=accent_label,
            snr_est_db=snr_db,
            state=state,
            is_speech=state in ("onset", "speech", "hangover", "barge_in"),
            is_endpoint=(state == "endpoint"),
            is_barge_in=(state == "barge_in"),
        )

    def process_chunk(
        self,
        pcm_f32: Sequence[float],
        *,
        tts_active: bool = False,
        sample_rate: int | None = None,
    ) -> list[PulseFrameResult]:
        """Stream an arbitrary-length float32 PCM chunk into 20 ms causal Pulse frames."""
        sr = self.config.sample_rate if sample_rate is None else int(sample_rate)
        samples = pcm_f32.tolist() if hasattr(pcm_f32, "tolist") else [float(x) for x in pcm_f32]
        if sr != self.config.sample_rate and samples:
            samples = resample_fir(samples, sr, self.config.sample_rate)

        self._pcm_remainder.extend(samples)
        step = self.config.frame_samples
        results: list[PulseFrameResult] = []
        pos = 0
        total = len(self._pcm_remainder)
        while pos + step <= total:
            frame = self._pcm_remainder[pos : pos + step]
            results.append(self.process_frame(frame, tts_active=tts_active))
            pos += step
        if pos > 0:
            self._pcm_remainder = self._pcm_remainder[pos:]
        return results

    def detect_speech_segments(
        self,
        pcm_f32: Sequence[float],
        *,
        sample_rate: int | None = None,
        pad_tail_silence_ms: int = 500,
    ) -> list[dict[str, Any]]:
        """Offline utterance segmenter returning start/end ms, speech prob, SNR, and accent summary."""
        self.reset_state()
        sr = self.config.sample_rate if sample_rate is None else int(sample_rate)
        samples = pcm_f32.tolist() if hasattr(pcm_f32, "tolist") else [float(x) for x in pcm_f32]
        if sr != self.config.sample_rate and samples:
            samples = resample_fir(samples, sr, self.config.sample_rate)
        if not samples:
            return []

        pad_samples = max(0, int(round(self.config.sample_rate * pad_tail_silence_ms / 1000.0)))
        padded = samples + ([0.0] * pad_samples)
        frames = self.process_chunk(padded)

        segments: list[dict[str, Any]] = []
        active_frames: list[PulseFrameResult] = []
        seg_start_idx: int | None = None
        orig_duration_ms = 1000.0 * len(samples) / float(self.config.sample_rate)

        for idx_in_list, fr in enumerate(frames):
            if fr.state in ("onset", "barge_in"):
                lookback = (
                    self.endpointer.min_speech_frames
                    if fr.state == "onset"
                    else self.endpointer.barge_in_frames
                )
                seg_start_idx = max(0, fr.frame_index - lookback + 1)
                start_list_pos = max(0, idx_in_list - lookback + 1)
                active_frames = list(frames[start_list_pos : idx_in_list + 1])
            elif fr.state in ("speech", "hangover") and seg_start_idx is not None:
                active_frames.append(fr)
            elif fr.state == "endpoint" and seg_start_idx is not None:
                speech_only = [f for f in active_frames if f.state != "hangover"] or active_frames
                end_idx = speech_only[-1].frame_index + 1
                segments.append(self._summarize_segment(seg_start_idx, end_idx, active_frames, orig_duration_ms))
                seg_start_idx = None
                active_frames = []

        if seg_start_idx is not None and active_frames:
            end_idx = active_frames[-1].frame_index + 1
            segments.append(self._summarize_segment(seg_start_idx, end_idx, active_frames, orig_duration_ms))

        self.reset_state()
        return segments

    def _summarize_segment(
        self,
        start_frame: int,
        end_frame: int,
        frames: list[PulseFrameResult],
        max_ms: float,
    ) -> dict[str, Any]:
        fms = self.config.frame_ms
        start_ms = min(max_ms, float(start_frame * fms))
        end_ms = min(max_ms, float(end_frame * fms))
        if end_ms < start_ms:
            end_ms = start_ms
        n = max(len(frames), 1)
        mean_sp = sum(f.speech_prob for f in frames) / float(n)
        mean_snr = sum(f.snr_est_db for f in frames) / float(n)

        # Average speech-weighted accent probability distribution across non-hangover speech frames.
        speech_only = [f for f in frames if f.state != "hangover"] or frames
        n_cls = self.config.n_accent_classes
        agg = [0.0] * n_cls
        for f in speech_only:
            for idx in range(min(n_cls, len(f.accent_probs))):
                agg[idx] += f.accent_probs[idx]
        denom = float(max(len(speech_only), 1))
        avg_probs = [v / denom for v in agg]
        # Exclude non_speech class (last index) when picking the spoken region accent if speech classes exist.
        speech_cls_count = max(1, n_cls - 1)
        best_idx = max(range(speech_cls_count), key=lambda i: avg_probs[i])
        labels = self.config.accent_labels
        return {
            "start_ms": round(start_ms, 2),
            "end_ms": round(end_ms, 2),
            "start_sample": int(round(start_ms * self.config.sample_rate / 1000.0)),
            "end_sample": int(round(end_ms * self.config.sample_rate / 1000.0)),
            "duration_ms": round(end_ms - start_ms, 2),
            "mean_speech_prob": round(mean_sp, 6),
            "mean_snr_db": round(mean_snr, 3),
            "accent_label": labels[best_idx] if best_idx < len(labels) else f"accent_{best_idx}",
            "accent_confidence": round(avg_probs[best_idx], 6),
        }


__all__ = ["PulseONNX"]
