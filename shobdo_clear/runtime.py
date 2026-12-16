"""Lightweight 1-thread ONNX Runtime + pure-Python fallback wrapper for Shobdo Clear v1.0."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
import json
import math
from pathlib import Path
from typing import Any

from shobdo_clear.config import ClearConfig, build_clear_sqrt_hann
from shobdo_ear.frontend import resample_fir


class ClearONNX:
    """Causal streaming Bangla speech denoiser / enhancer (`<2.5 MB` INT8 ONNX + zero-dep fallback)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        threads: int = 1,
        config: ClearConfig | None = None,
        fallback_mode: bool | None = None,
    ) -> None:
        self.threads = max(1, int(threads))
        self.meta: dict[str, Any] = {}
        self.session: Any = None
        self._np: Any = None
        self.model_path: Path | None = None

        resolved: Path | None = None
        if model_path is not None:
            rp = Path(model_path)
            resolved = (rp / "shobdo-clear-v1-int8.onnx") if rp.is_dir() else rp

        if fallback_mode is True or model_path is None:
            self.fallback_mode = True
        elif fallback_mode is False:
            if resolved is None or not resolved.is_file():
                raise FileNotFoundError(f"Shobdo Clear ONNX model not found: {resolved}")
            self.fallback_mode = False
        else:
            self.fallback_mode = not (resolved is not None and resolved.is_file())

        if not self.fallback_mode and resolved is not None:
            self.model_path = resolved
            for cand in (resolved.parent / "shobdo-clear-meta.json", resolved.with_suffix(".json")):
                if cand.is_file():
                    self.meta = json.loads(cand.read_text(encoding="utf-8"))
                    break

        if config is not None:
            self.config = config
        else:
            cfg_meta = self.meta.get("config") if isinstance(self.meta.get("config"), dict) else {}
            valid_keys = {
                "sample_rate", "n_fft", "hop_length", "win_length", "n_erb",
                "d_model", "n_blocks", "conv_kernel", "d_ff", "gru_hidden", "dropout",
            }
            filt = {k: cfg_meta[k] for k in valid_keys if k in cfg_meta}
            self.config = ClearConfig(**filt) if filt else ClearConfig()

        if not self.fallback_mode:
            try:
                import numpy as np
                from shobdo._core import create_ort_session

                self._np = np
                self.session = create_ort_session(self.model_path, self.threads)
                self._win_np = np.asarray(build_clear_sqrt_hann(self.config.win_length), dtype=np.float32)
            except ImportError:
                if fallback_mode is False:
                    raise
                self.fallback_mode = True
                self.session = None
                self._np = None

        self.reset_state()

    def reset_state(self) -> None:
        n_fft = self.config.n_fft
        hop = self.config.hop_length
        self._in_buf: list[float] = [0.0] * (n_fft - hop)
        self._ola_buf: list[float] = [0.0] * (n_fft - hop)
        self._pending: list[float] = []
        if not self.fallback_mode and self._np is not None:
            self._cache = self._np.zeros((1, self.config.cache_dim), dtype=self._np.float32)
            self._in_buf_np = self._np.zeros((n_fft - hop,), dtype=self._np.float32)
            self._ola_np = self._np.zeros((n_fft - hop,), dtype=self._np.float32)
        else:
            self._cache = None
            self._noise_mag: list[float] | None = None

    def _enhance_hop_onnx(self, hop_samples: Any) -> Any:
        np = self._np
        hop = self.config.hop_length
        n_fft = self.config.n_fft
        nb = self.config.n_bins
        frame = np.concatenate((self._in_buf_np, hop_samples[:hop]), axis=0)
        self._in_buf_np = frame[hop:].copy()
        spec = np.fft.rfft(frame * self._win_np, n=n_fft)
        spec_ri = np.concatenate((spec.real.astype(np.float32), spec.imag.astype(np.float32)), axis=0)[None, None, :]
        clean_ri, self._cache = self.session.run(None, {"spec_ri": spec_ri, "cache_in": self._cache})
        cr = clean_ri[0, 0, :nb]
        ci = clean_ri[0, 0, nb:]
        td = np.fft.irfft(cr + 1j * ci, n=n_fft).astype(np.float32) * self._win_np
        out_hop = self._ola_np + td[:hop]
        self._ola_np = td[hop:].copy()
        return out_hop

    def _enhance_hop_fallback(self, hop_samples: Sequence[float]) -> list[float]:
        """Pure-Python causal spectral Wiener attenuation fallback."""
        hop = self.config.hop_length
        pwr = sum(float(x) * float(x) for x in hop_samples) / float(max(len(hop_samples), 1))
        if pwr < 1e-6:
            return [float(x) * 0.15 for x in hop_samples]
        gain = max(0.25, min(1.0, math.sqrt(pwr / (pwr + 0.002))))
        return [max(-1.0, min(1.0, float(x) * gain)) for x in hop_samples]

    def enhance_chunk(self, pcm_samples: Sequence[float], *, sample_rate: int | None = None) -> list[float]:
        """Causally enhance a streaming PCM chunk (resamples cleanly to 16 kHz if needed)."""
        sr = int(sample_rate or self.config.sample_rate)
        raw = [float(x) if math.isfinite(float(x)) else 0.0 for x in pcm_samples]
        if sr != self.config.sample_rate:
            raw = resample_fir(raw, sr, self.config.sample_rate)
        self._pending.extend(raw)
        hop = self.config.hop_length
        out: list[float] = []
        while len(self._pending) >= hop:
            blk = self._pending[:hop]
            del self._pending[:hop]
            if self.fallback_mode:
                out.extend(self._enhance_hop_fallback(blk))
            else:
                np = self._np
                arr = np.asarray(blk, dtype=np.float32)
                y = self._enhance_hop_onnx(arr)
                out.extend(y.tolist())
        return out

    def enhance_pcm(self, pcm_samples: Sequence[float], *, sample_rate: int | None = None) -> list[float]:
        """Enhance a complete speech clip deterministically with exact length preservation."""
        self.reset_state()
        sr = int(sample_rate or self.config.sample_rate)
        raw = [float(x) if math.isfinite(float(x)) else 0.0 for x in pcm_samples]
        if sr != self.config.sample_rate:
            raw = resample_fir(raw, sr, self.config.sample_rate)
        n_orig = len(raw)
        if n_orig == 0:
            return []
        hop = self.config.hop_length
        pad = hop - (n_orig % hop) if (n_orig % hop) != 0 else 0
        if self.fallback_mode:
            enhanced = self.enhance_chunk(raw + [0.0] * pad, sample_rate=self.config.sample_rate)
            aligned = enhanced[:n_orig]
        else:
            padded = raw + [0.0] * (pad + hop)  # +1 hop lookahead flush for STFT overlap-add
            enhanced = self.enhance_chunk(padded, sample_rate=self.config.sample_rate)
            # Drop initial hop overlap latency so enhanced[0] aligns 1-to-1 with raw[0]
            aligned = enhanced[hop : hop + n_orig]
        if len(aligned) < n_orig:
            aligned.extend([0.0] * (n_orig - len(aligned)))
        return [max(-1.0, min(1.0, float(v))) for v in aligned[:n_orig]]

    def enhance_stream(self, chunks: Iterable[Sequence[float]], *, sample_rate: int | None = None) -> Iterator[list[float]]:
        """Yield enhanced PCM chunks across an incoming audio stream."""
        self.reset_state()
        for ch in chunks:
            out = self.enhance_chunk(ch, sample_rate=sample_rate)
            if out:
                yield out
        if self._pending:
            tail = self.enhance_chunk([0.0] * self.config.hop_length, sample_rate=self.config.sample_rate)
            if tail:
                yield tail
