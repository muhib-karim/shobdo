"""Configuration, ERB filterbank, SQRT-Hann window, and SI-SDR math for Shobdo Clear v1.0."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

MAX_CLEAR_ONNX_BYTES = 2_500_000  # Strictly < 2.5 MB
MAX_CLEAR_PARITY_ERR = 1e-4
CLEAR_ONNX_OPSET = 17


@dataclass(frozen=True)
class ClearConfig:
    """Immutable architecture & STFT configuration for causal streaming Shobdo Clear v1.0."""

    sample_rate: int = 16000
    n_fft: int = 320
    hop_length: int = 160
    win_length: int = 320
    n_erb: int = 48
    d_model: int = 128
    n_blocks: int = 4
    conv_kernel: int = 5
    d_ff: int = 256
    gru_hidden: int = 128
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate!r}")
        if self.n_fft <= 0 or self.n_fft % 2 != 0:
            raise ValueError(f"n_fft must be a positive even integer, got {self.n_fft!r}")
        if self.hop_length <= 0 or self.win_length != self.n_fft:
            raise ValueError("hop_length must be positive and win_length must equal n_fft")
        if self.n_erb < 8 or self.d_model < 16 or self.n_blocks < 1:
            raise ValueError("Invalid Shobdo Clear model dimensions")
        if self.conv_kernel < 3 or self.conv_kernel % 2 == 0:
            raise ValueError(f"conv_kernel must be an odd integer >= 3, got {self.conv_kernel!r}")

    @property
    def n_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def frame_ms(self) -> float:
        return 1000.0 * self.hop_length / float(self.sample_rate)

    @property
    def conv_cache_width(self) -> int:
        return self.conv_kernel - 1

    @property
    def conv_cache_dim(self) -> int:
        return self.n_blocks * self.d_model * self.conv_cache_width

    @property
    def cache_dim(self) -> int:
        return self.conv_cache_dim + self.gru_hidden

    def cache_shapes(self) -> dict[str, tuple[int, ...]]:
        return {"cache_in": (1, self.cache_dim)}

    def cache_ram_bytes(self, dtype_bytes: int = 4) -> int:
        return int(self.cache_dim * dtype_bytes)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["n_bins"] = self.n_bins
        out["cache_dim"] = self.cache_dim
        out["frame_ms"] = self.frame_ms
        return out


def build_clear_sqrt_hann(win_length: int = 320) -> tuple[float, ...]:
    """Periodic Hann window raised to 0.5 for exact 50%-overlap COLA synthesis."""
    n = int(win_length)
    return tuple(math.sqrt(0.5 * (1.0 - math.cos(2.0 * math.pi * k / float(n)))) for k in range(n))


def build_erb_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 320,
    n_erb: int = 48,
) -> tuple[tuple[float, ...], ...]:
    """Build normalized [n_erb, n_bins] triangular ERB filterbank matrix."""
    n_bins = n_fft // 2 + 1

    def _hz_to_erb(hz: float) -> float:
        return 21.4 * math.log10(max(1.0 + 0.00437 * hz, 1e-6))

    def _erb_to_hz(erb: float) -> float:
        return (10.0 ** (erb / 21.4) - 1.0) / 0.00437

    e_lo = _hz_to_erb(0.0)
    e_hi = _hz_to_erb(sample_rate / 2.0)
    pts = [_erb_to_hz(e_lo + (e_hi - e_lo) * i / float(n_erb + 1)) for i in range(n_erb + 2)]
    freqs = [sample_rate * k / float(n_fft) for k in range(n_bins)]
    rows: list[tuple[float, ...]] = []
    for m in range(n_erb):
        left, ctr, right = pts[m], pts[m + 1], pts[m + 2]
        w_row = [0.0] * n_bins
        for k, f in enumerate(freqs):
            if left < f < ctr:
                w_row[k] = (f - left) / max(ctr - left, 1e-12)
            elif ctr <= f < right:
                w_row[k] = (right - f) / max(right - ctr, 1e-12)
        s = sum(w_row)
        if s <= 1e-12:
            nearest = min(range(n_bins), key=lambda k: abs(freqs[k] - ctr))
            w_row[nearest] = 1.0
            s = 1.0
        rows.append(tuple(v / s for v in w_row))
    return tuple(rows)


def compute_si_sdr_db(ref: Sequence[float], est: Sequence[float], eps: float = 1e-8) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR, dB) in pure Python."""
    n = min(len(ref), len(est))
    if n == 0:
        return 0.0
    r = [float(ref[i]) for i in range(n)]
    e = [float(est[i]) for i in range(n)]
    r_mean = sum(r) / float(n)
    e_mean = sum(e) / float(n)
    r0 = [x - r_mean for x in r]
    e0 = [x - e_mean for x in e]
    r_pow = sum(x * x for x in r0)
    if r_pow <= eps:
        return 0.0
    dot = sum(e0[i] * r0[i] for i in range(n))
    alpha = dot / (r_pow + eps)
    proj_pow = sum((alpha * r0[i]) ** 2 for i in range(n))
    noise_pow = sum((e0[i] - alpha * r0[i]) ** 2 for i in range(n))
    val = 10.0 * math.log10((proj_pow + eps) / (noise_pow + eps))
    return val if math.isfinite(val) else 0.0


def estimate_clear_param_count(config: ClearConfig | None = None) -> int:
    """Exact parameter count matching ShobdoClearNet."""
    c = config or ClearConfig()
    d, f, k, h, b, nb = c.d_model, c.d_ff, c.conv_kernel, c.gru_hidden, c.n_bins, c.n_erb
    in_proj = (3 * b + nb) * d + 2 * d
    per_blk = (d * 2 * d) + (d * k + d) + (d * d + d) + (d * f + f) + (f * d + d) + 3 * d
    gru = (d * 3 * h + 3 * h) + (h * 3 * h + 3 * h)
    post = h + (h * h + h) + (h * d + d) + d
    head = (d * 2 * b + 2 * b) + (d * b + b)
    return int(in_proj + c.n_blocks * per_blk + gru + post + head)


def estimate_clear_int8_bytes(config: ClearConfig | None = None, *, overhead_bytes: int = 45_000) -> int:
    """Conservative Selective-INT8 ONNX size estimate (MatMul INT8, Conv/Norm/Head FP32)."""
    c = config or ClearConfig()
    d, f, k, h, b, nb = c.d_model, c.d_ff, c.conv_kernel, c.gru_hidden, c.n_bins, c.n_erb
    int8_p = (
        (3 * b + nb) * d
        + c.n_blocks * (2 * d * d + d * d + 2 * d * f)
        + 2 * (d * 3 * h + h * 3 * h) // 2
        + h * h
        + h * d
    )
    fp32_p = estimate_clear_param_count(c) - int8_p
    return int(int8_p + 4 * max(0, fp32_p) + overhead_bytes)
