"""Shobdo Pulse v1.0 core config, 40-bin causal log-mel frontend, StreamingEndpointer, and lazy PyTorch network.

Design goals:
- Zero top-level heavy deps: works in pure Python 3.10+ with optional NumPy acceleration.
- Causal 20 ms (320-sample @ 16 kHz) 40-bin log-mel extractor with 0 ms algorithmic lookahead.
- Stateful StreamingEndpointer with hysteresis onset/offset, min-speech-ms, hangover-ms,
  neural fast-endpointing, and full-duplex barge-in detection.
- Lazy PyTorch ShobdoPulseNet (~172K params) built from causal depthwise-separable TCN blocks
  + explicit MatMul-only causal GRU so Selective-INT8 ONNX quantizes all dense/recurrent
  weights to MatMulInteger with 0 ConvInteger, 0 MatMulNBits, and <500 KB (<512,000 B) total size.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
import math
from typing import Any

ACCENT_LABELS: tuple[str, ...] = (
    "standard_bd",
    "standard_in",
    "sylhet",
    "chittagong",
    "noakhali_barishal",
    "non_speech",
)

ACCENT_DISPLAY_NAMES: dict[str, str] = {
    "standard_bd": "Standard-BD",
    "standard_in": "Standard-IN",
    "sylhet": "Sylhet",
    "chittagong": "Chittagong",
    "noakhali_barishal": "Noakhali/Barishal",
    "non_speech": "Noise/Non-Speech",
}

PULSE_LOG_FLOOR = 1e-6
PULSE_SNR_MIN_DB = -15.0
PULSE_SNR_MAX_DB = 35.0
PULSE_SNR_CENTER_DB = 10.0
PULSE_SNR_HALF_SPAN_DB = 25.0


def _ensure_finite_float(name: str, value: float) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _softmax(logits: Sequence[float]) -> tuple[float, ...]:
    vals = [float(x) if math.isfinite(float(x)) else 0.0 for x in logits]
    if not vals:
        return ()
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        u = 1.0 / float(len(vals))
        return tuple(u for _ in vals)
    return tuple(e / denom for e in exps)


@dataclass(frozen=True)
class PulseConfig:
    """Immutable architecture and frontend configuration for Shobdo Pulse v1.0."""

    sample_rate: int = 16000
    frame_ms: int = 20
    n_fft: int = 512
    n_mels: int = 40
    fmin: float = 50.0
    fmax: float = 7600.0
    preemph: float = 0.97
    d_model: int = 48
    n_blocks: int = 3
    conv_kernel: int = 5
    d_ff: int = 192
    gru_hidden: int = 128
    n_accent_classes: int = 6
    dropout: float = 0.05

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate!r}")
        if self.frame_ms <= 0:
            raise ValueError(f"frame_ms must be positive, got {self.frame_ms!r}")
        if self.n_fft <= 0 or (self.n_fft & (self.n_fft - 1)) != 0:
            raise ValueError(f"n_fft must be a positive power of two, got {self.n_fft!r}")
        if self.frame_samples > self.n_fft:
            raise ValueError(
                f"frame_samples ({self.frame_samples}) must be <= n_fft ({self.n_fft})"
            )
        if self.n_mels < 8:
            raise ValueError(f"n_mels must be >= 8, got {self.n_mels!r}")
        if not (0.0 <= self.fmin < self.fmax <= self.sample_rate / 2.0):
            raise ValueError(
                f"Expected 0 <= fmin < fmax <= nyquist, got [{self.fmin}, {self.fmax}] for sr={self.sample_rate}"
            )
        if self.d_model < 8 or self.n_blocks < 1 or self.conv_kernel < 2:
            raise ValueError("Invalid Pulse model backbone dimensions")
        if self.gru_hidden < 8 or self.d_ff < 8:
            raise ValueError("Invalid Pulse hidden/FFN dimensions")
        if self.n_accent_classes < 2:
            raise ValueError(f"n_accent_classes must be >= 2, got {self.n_accent_classes!r}")

    @property
    def frame_samples(self) -> int:
        return (self.sample_rate * self.frame_ms) // 1000

    @property
    def conv_cache_width(self) -> int:
        return self.conv_kernel - 1

    @property
    def conv_cache_dim(self) -> int:
        return self.n_blocks * self.d_model * self.conv_cache_width

    @property
    def cache_dim(self) -> int:
        """Total flattened state cache dimension packed into cache_in / cache_out."""
        return self.conv_cache_dim + self.gru_hidden

    @property
    def accent_labels(self) -> tuple[str, ...]:
        if self.n_accent_classes <= len(ACCENT_LABELS):
            return ACCENT_LABELS[: self.n_accent_classes]
        extra = tuple(f"accent_{i}" for i in range(len(ACCENT_LABELS), self.n_accent_classes))
        return ACCENT_LABELS + extra

    def cache_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "cache_in": (1, self.cache_dim),
            "cache_conv": (self.n_blocks, 1, self.d_model, self.conv_cache_width),
            "cache_h": (1, self.gru_hidden),
        }

    def cache_ram_bytes(self, dtype_bytes: int = 4) -> int:
        return self.cache_dim * int(dtype_bytes)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["frame_samples"] = self.frame_samples
        out["cache_dim"] = self.cache_dim
        out["accent_labels"] = list(self.accent_labels)
        return out


def estimate_pulse_param_count(config: PulseConfig | None = None) -> int:
    """Exact analytical parameter count matching PyTorch ShobdoPulseNet(config)."""
    c = config or PulseConfig()
    d, m, k, f, h, b, a = (
        c.d_model,
        c.n_mels,
        c.conv_kernel,
        c.d_ff,
        c.gru_hidden,
        c.n_blocks,
        c.n_accent_classes,
    )
    stem = m * d + 2 * d
    per_block = (3 * d * d + 2 * d * f) + (d * k + 6 * d + f)
    gru = 3 * (d + h) * h + 6 * h
    post = (h * h + h * d) + (2 * h + 2 * d)
    heads = (d + 1) + (d + 1) + (d * a + a) + (d + 1)
    return int(stem + b * per_block + gru + post + heads)


def estimate_pulse_int8_bytes(config: PulseConfig | None = None, *, overhead_bytes: int = 48_000) -> int:
    """Conservative Selective-INT8 ONNX file size estimate (MatMul INT8 + Conv/norm/head FP32)."""
    c = config or PulseConfig()
    d, m, k, f, h, b, a = (
        c.d_model,
        c.n_mels,
        c.conv_kernel,
        c.d_ff,
        c.gru_hidden,
        c.n_blocks,
        c.n_accent_classes,
    )
    int8_params = (m * d) + b * (3 * d * d + 2 * d * f) + (3 * (d + h) * h) + (h * h + h * d)
    fp32_params = (2 * d) + b * (d * k + 6 * d + f) + (6 * h) + (2 * h + 2 * d) + ((d + 1) * 3 + d * a + a)
    return int(int8_params + 4 * fp32_params + overhead_bytes)


@dataclass(frozen=True)
class PulseFrameResult:
    """Structured per-20ms-frame output from Shobdo Pulse VAD + endpointer + accent/SNR heads."""

    frame_index: int
    timestamp_ms: float
    speech_prob: float
    endpoint_prob: float
    accent_logits: tuple[float, ...]
    accent_probs: tuple[float, ...]
    accent_label: str
    snr_est_db: float
    state: str
    is_speech: bool
    is_endpoint: bool
    is_barge_in: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "timestamp_ms": round(float(self.timestamp_ms), 3),
            "speech_prob": round(float(self.speech_prob), 6),
            "endpoint_prob": round(float(self.endpoint_prob), 6),
            "accent_logits": [round(float(v), 6) for v in self.accent_logits],
            "accent_probs": [round(float(v), 6) for v in self.accent_probs],
            "accent_label": str(self.accent_label),
            "snr_est_db": round(float(self.snr_est_db), 4),
            "state": str(self.state),
            "is_speech": bool(self.is_speech),
            "is_endpoint": bool(self.is_endpoint),
            "is_barge_in": bool(self.is_barge_in),
        }


# ---------------------------------------------------------------------------
# Deterministic 40-Bin Causal Log-Mel Frontend (Pure-Python + Optional NumPy)
# ---------------------------------------------------------------------------


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def build_pulse_hann_window(win_len: int = 320) -> tuple[float, ...]:
    return tuple(0.5 - 0.5 * math.cos(2.0 * math.pi * i / win_len) for i in range(win_len))


@lru_cache(maxsize=8)
def build_pulse_mel_bank(
    sr: int = 16000,
    n_fft: int = 512,
    n_mels: int = 40,
    fmin: float = 50.0,
    fmax: float = 7600.0,
) -> tuple[tuple[tuple[int, float], ...], ...]:
    n_bins = n_fft // 2 + 1
    m_lo = _hz_to_mel(fmin)
    m_hi = _hz_to_mel(fmax)
    m_pts = [m_lo + (m_hi - m_lo) * i / (n_mels + 1) for i in range(n_mels + 2)]
    hz_pts = [_mel_to_hz(m) for m in m_pts]
    freqs = [sr * k / float(n_fft) for k in range(n_bins)]
    bank: list[tuple[tuple[int, float], ...]] = []
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        sparse: list[tuple[int, float]] = []
        for k, f in enumerate(freqs):
            if left < f < center:
                w = (f - left) / max(center - left, 1e-12)
            elif center <= f < right:
                w = (right - f) / max(right - center, 1e-12)
            else:
                w = 0.0
            if w > 0.0:
                sparse.append((k, w))
        # Ensure narrow low-frequency mel bands always touch at least their nearest FFT bin.
        if not sparse:
            nearest_k = min(range(n_bins), key=lambda k: abs(freqs[k] - center))
            sparse.append((nearest_k, 1.0))
        bank.append(tuple(sparse))
    return tuple(bank)


def _radix2_power_spectrum(frame: list[float], n_fft: int) -> list[float]:
    re = list(frame) + [0.0] * (n_fft - len(frame))
    im = [0.0] * n_fft
    j = 0
    for i in range(1, n_fft):
        bit = n_fft >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
    length = 2
    while length <= n_fft:
        half = length >> 1
        ang = -2.0 * math.pi / length
        wlen_r, wlen_i = math.cos(ang), math.sin(ang)
        for i in range(0, n_fft, length):
            wr, wi = 1.0, 0.0
            for k in range(half):
                u_r, u_i = re[i + k], im[i + k]
                v_r = re[i + k + half] * wr - im[i + k + half] * wi
                v_i = re[i + k + half] * wi + im[i + k + half] * wr
                re[i + k], im[i + k] = u_r + v_r, u_i + v_i
                re[i + k + half], im[i + k + half] = u_r - v_r, u_i - v_i
                wr, wi = wr * wlen_r - wi * wlen_i, wr * wlen_i + wi * wlen_r
        length <<= 1
    n_bins = n_fft // 2 + 1
    return [re[k] * re[k] + im[k] * im[k] for k in range(n_bins)]


def extract_pulse_logmel_frame(
    pcm_frame: Sequence[float],
    *,
    config: PulseConfig | None = None,
    prev_sample: float = 0.0,
    mean: Sequence[float] | None = None,
    inv_std: Sequence[float] | None = None,
    return_state: bool = False,
) -> list[float] | tuple[list[float], float]:
    """Extract a deterministic causal 40-bin log-mel vector from one 20 ms (320-sample) PCM frame.

    Non-finite input samples are sanitized to 0.0 so output features are guaranteed finite.
    """
    cfg = config or PulseConfig()
    win_len = cfg.frame_samples
    preemph = cfg.preemph
    prev = float(prev_sample) if math.isfinite(float(prev_sample)) else 0.0

    n_in = len(pcm_frame)
    win = build_pulse_hann_window(win_len)
    windowed = [0.0] * win_len
    limit = min(n_in, win_len)
    for i in range(limit):
        raw = float(pcm_frame[i])
        s = raw if math.isfinite(raw) else 0.0
        windowed[i] = (s - preemph * prev) * win[i]
        prev = s
    if limit < win_len:
        for i in range(limit, win_len):
            windowed[i] = (0.0 - preemph * prev) * win[i]
            prev = 0.0

    pwr = _radix2_power_spectrum(windowed, cfg.n_fft)
    bank = build_pulse_mel_bank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)

    mel_vec: list[float] = []
    use_norm = mean is not None and inv_std is not None
    for m, sparse in enumerate(bank):
        energy = 0.0
        for k, w in sparse:
            energy += pwr[k] * w
        lv = math.log(max(energy, PULSE_LOG_FLOOR))
        if use_norm:
            lv = (lv - float(mean[m])) * float(inv_std[m])  # type: ignore[index]
        mel_vec.append(lv if math.isfinite(lv) else math.log(PULSE_LOG_FLOOR))

    if return_state:
        return mel_vec, prev
    return mel_vec


def extract_pulse_logmel_frames(
    pcm: Sequence[float],
    *,
    config: PulseConfig | None = None,
    prev_sample: float = 0.0,
    mean: Sequence[float] | None = None,
    inv_std: Sequence[float] | None = None,
    pad_last: bool = False,
) -> tuple[list[list[float]], float]:
    """Extract consecutive 20 ms causal 40-bin log-mel frames across a PCM stream."""
    cfg = config or PulseConfig()
    step = cfg.frame_samples
    n = len(pcm)
    if n == 0:
        return [], (float(prev_sample) if math.isfinite(float(prev_sample)) else 0.0)
    frames: list[list[float]] = []
    prev = float(prev_sample) if math.isfinite(float(prev_sample)) else 0.0
    pos = 0
    while pos + step <= n:
        vec, prev = extract_pulse_logmel_frame(
            pcm[pos : pos + step],
            config=cfg,
            prev_sample=prev,
            mean=mean,
            inv_std=inv_std,
            return_state=True,
        )
        frames.append(vec)
        pos += step
    if pad_last and pos < n:
        vec, prev = extract_pulse_logmel_frame(
            pcm[pos:],
            config=cfg,
            prev_sample=prev,
            mean=mean,
            inv_std=inv_std,
            return_state=True,
        )
        frames.append(vec)
    return frames, prev


# ---------------------------------------------------------------------------
# StreamingEndpointer: Hysteresis VAD + Hangover + Neural Fast-Endpoint + Barge-In
# ---------------------------------------------------------------------------


class StreamingEndpointer:
    """Stateful streaming voice-activity endpointer with hysteresis and full-duplex barge-in detection.

    Events emitted by `step(...)`:
      - "silence": no active speech segment
      - "onset": speech confirmed after `min_speech_ms` consecutive frames >= `onset_threshold`
      - "speech": active speech continuing (>= `offset_threshold` via hysteresis)
      - "hangover": speech dropped below `offset_threshold`, waiting up to `hangover_ms`
      - "endpoint": utterance committed after hangover (or faster when `endpoint_prob >= endpoint_threshold`)
      - "barge_in": user speech sustained for `>= barge_in_ms` while assistant TTS playback is active
    """

    def __init__(
        self,
        *,
        frame_ms: int = 20,
        onset_threshold: float = 0.55,
        offset_threshold: float = 0.35,
        endpoint_threshold: float = 0.65,
        min_speech_ms: int = 120,
        hangover_ms: int = 400,
        endpoint_fast_hangover_ms: int = 160,
        barge_in_ms: int = 100,
        barge_in_threshold: float | None = None,
    ) -> None:
        if int(frame_ms) <= 0:
            raise ValueError(f"frame_ms must be > 0, got {frame_ms!r}")
        onset = _ensure_finite_float("onset_threshold", onset_threshold)
        offset = _ensure_finite_float("offset_threshold", offset_threshold)
        ep_thr = _ensure_finite_float("endpoint_threshold", endpoint_threshold)
        if not (0.0 < offset <= onset < 1.0):
            raise ValueError(
                f"Hysteresis thresholds must satisfy 0 < offset <= onset < 1, got offset={offset}, onset={onset}"
            )
        if not (0.0 < ep_thr <= 1.0):
            raise ValueError(f"endpoint_threshold must be in (0, 1], got {ep_thr}")
        b_thr = onset if barge_in_threshold is None else _ensure_finite_float("barge_in_threshold", barge_in_threshold)
        if not (0.0 < b_thr < 1.0):
            raise ValueError(f"barge_in_threshold must be in (0, 1), got {b_thr}")

        self.frame_ms = int(frame_ms)
        self.onset_threshold = onset
        self.offset_threshold = offset
        self.endpoint_threshold = ep_thr
        self.barge_in_threshold = b_thr

        self.min_speech_ms = max(self.frame_ms, int(min_speech_ms))
        self.hangover_ms = max(self.frame_ms, int(hangover_ms))
        self.endpoint_fast_hangover_ms = max(
            self.frame_ms, min(self.hangover_ms, int(endpoint_fast_hangover_ms))
        )
        self.barge_in_ms = max(self.frame_ms, int(barge_in_ms))

        self.min_speech_frames = max(1, math.ceil(self.min_speech_ms / self.frame_ms))
        self.hangover_frames = max(1, math.ceil(self.hangover_ms / self.frame_ms))
        self.endpoint_fast_frames = max(1, math.ceil(self.endpoint_fast_hangover_ms / self.frame_ms))
        self.barge_in_frames = max(1, math.ceil(self.barge_in_ms / self.frame_ms))

        self.reset()

    def reset(self) -> None:
        self.in_speech: bool = False
        self.frame_index: int = 0
        self.segment_start_frame: int | None = None
        self.last_segment_frames: tuple[int, int] | None = None
        self._onset_run: int = 0
        self._speech_frames: int = 0
        self._hangover_run: int = 0
        self._endpoint_high_run: int = 0
        self._barge_in_run: int = 0
        self._barge_in_triggered: bool = False

    def step(
        self,
        speech_prob: float,
        endpoint_prob: float = 0.0,
        *,
        tts_active: bool = False,
    ) -> str:
        """Advance endpointer by one 20 ms frame and return state/event string."""
        sp = max(0.0, min(1.0, _ensure_finite_float("speech_prob", speech_prob)))
        ep = max(0.0, min(1.0, _ensure_finite_float("endpoint_prob", endpoint_prob)))
        cur_idx = self.frame_index
        self.frame_index += 1

        # Full-duplex barge-in detection while assistant TTS is playing.
        if tts_active:
            if not self._barge_in_triggered:
                if sp >= self.barge_in_threshold:
                    self._barge_in_run += 1
                    if self._barge_in_run >= self.barge_in_frames:
                        self._barge_in_triggered = True
                        self.in_speech = True
                        self._onset_run = 0
                        self._speech_frames = self._barge_in_run
                        self._hangover_run = 0
                        self._endpoint_high_run = 0
                        self.segment_start_frame = max(0, cur_idx - self._barge_in_run + 1)
                        return "barge_in"
                else:
                    self._barge_in_run = 0
                return "silence"
        else:
            self._barge_in_run = 0
            self._barge_in_triggered = False

        if not self.in_speech:
            if sp >= self.onset_threshold:
                self._onset_run += 1
                if self._onset_run >= self.min_speech_frames:
                    self.in_speech = True
                    self._speech_frames = self._onset_run
                    self._hangover_run = 0
                    self._endpoint_high_run = 0
                    self.segment_start_frame = max(0, cur_idx - self._onset_run + 1)
                    self._onset_run = 0
                    return "onset"
            else:
                self._onset_run = 0
            return "silence"

        # Active speech state with hysteresis lower bound (offset_threshold <= onset_threshold).
        if sp >= self.offset_threshold:
            self._hangover_run = 0
            self._endpoint_high_run = 0
            self._speech_frames += 1
            return "speech"

        self._hangover_run += 1
        if ep >= self.endpoint_threshold:
            self._endpoint_high_run += 1
        else:
            self._endpoint_high_run = 0

        fast_commit = (
            self._hangover_run >= self.endpoint_fast_frames
            and self._endpoint_high_run >= self.endpoint_fast_frames
        )
        if self._hangover_run >= self.hangover_frames or fast_commit:
            seg_start = self.segment_start_frame if self.segment_start_frame is not None else cur_idx
            self.last_segment_frames = (seg_start, cur_idx + 1)
            self.in_speech = False
            self.segment_start_frame = None
            self._onset_run = 0
            self._speech_frames = 0
            self._hangover_run = 0
            self._endpoint_high_run = 0
            return "endpoint"

        self._speech_frames += 1
        return "hangover"

    def flush(self) -> str | None:
        """Force-commit an open speech segment at end-of-stream."""
        if not self.in_speech:
            return None
        seg_start = self.segment_start_frame if self.segment_start_frame is not None else max(0, self.frame_index - 1)
        self.last_segment_frames = (seg_start, self.frame_index)
        self.in_speech = False
        self.segment_start_frame = None
        self._onset_run = 0
        self._speech_frames = 0
        self._hangover_run = 0
        self._endpoint_high_run = 0
        return "endpoint"


# ---------------------------------------------------------------------------
# Lazy PyTorch ShobdoPulseNet (Zero Top-Level Torch Import!)
# ---------------------------------------------------------------------------

_PULSE_NET_CLS: type | None = None


def _get_pulse_net_cls() -> type:
    global _PULSE_NET_CLS
    if _PULSE_NET_CLS is not None:
        return _PULSE_NET_CLS

    import torch
    from torch import nn
    import torch.nn.functional as F

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight

    class _CausalTCNBlock(nn.Module):
        """Causal GLU depthwise-separable Conv1d + Pre-Norm FFN block with fixed-width rolling cache."""

        def __init__(self, cfg: PulseConfig) -> None:
            super().__init__()
            d = cfg.d_model
            k = cfg.conv_kernel
            f = cfg.d_ff
            self.k = k
            self.norm1 = _RMSNorm(d)
            self.pw1 = nn.Linear(d, 2 * d, bias=False)
            self.dw_conv = nn.Conv1d(d, d, kernel_size=k, groups=d, bias=True)
            self.dw_norm = _RMSNorm(d)
            self.pw2 = nn.Linear(d, d, bias=False)
            self.pw2_bias = nn.Parameter(torch.zeros(d))
            self.norm2 = _RMSNorm(d)
            self.ff1 = nn.Linear(d, f, bias=False)
            self.ff1_bias = nn.Parameter(torch.zeros(f))
            self.ff2 = nn.Linear(f, d, bias=False)
            self.ff2_bias = nn.Parameter(torch.zeros(d))
            self.drop = nn.Dropout(cfg.dropout)

            res_scale = (2.0 * cfg.n_blocks) ** -0.5
            self.pw2.weight.data.mul_(res_scale)
            self.ff2.weight.data.mul_(res_scale)

        def forward(
            self,
            x: torch.Tensor,
            cache_conv: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            # x: [B, T, D]
            c_in = F.glu(self.pw1(self.norm1(x)), dim=-1).transpose(1, 2)  # [B, D, T]
            if cache_conv is not None:
                c_cat = torch.cat((cache_conv, c_in), dim=-1)
                next_conv = c_cat[:, :, -(self.k - 1) :]
            else:
                c_cat = F.pad(c_in, (self.k - 1, 0))
                next_conv = None
            c_out = self.pw2(F.silu(self.dw_norm(self.dw_conv(c_cat).transpose(1, 2)))) + self.pw2_bias
            x = x + self.drop(c_out)
            ff_h = F.silu(self.ff1(self.norm2(x)) + self.ff1_bias)
            ff_out = self.ff2(self.drop(ff_h)) + self.ff2_bias
            x = x + self.drop(ff_out)
            return x, next_conv

    class _CausalMatMulGRU(nn.Module):
        """Explicit MatMul-only single-layer causal GRU so ONNX dynamic INT8 quantizes all gate weights."""

        def __init__(self, d_in: int, hidden: int) -> None:
            super().__init__()
            self.hidden = hidden
            self.w_ih = nn.Linear(d_in, 3 * hidden, bias=False)
            self.b_ih = nn.Parameter(torch.zeros(3 * hidden))
            self.w_hh = nn.Linear(hidden, 3 * hidden, bias=False)
            self.b_hh = nn.Parameter(torch.zeros(3 * hidden))

        def forward(
            self,
            x: torch.Tensor,
            h_in: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # x: [B, T, d_in], h_in: [B, H] or None
            b, t_steps, _ = x.shape
            h = x.new_zeros(b, self.hidden) if h_in is None else h_in
            gi_all = self.w_ih(x) + self.b_ih  # [B, T, 3H]
            if t_steps == 1:
                gi = gi_all[:, 0, :]
                gh = self.w_hh(h) + self.b_hh
                i_r, i_z, i_n = gi.chunk(3, dim=-1)
                h_r, h_z, h_n = gh.chunk(3, dim=-1)
                r = torch.sigmoid(i_r + h_r)
                z = torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n)
                h_next = (1.0 - z) * n + z * h
                return h_next.unsqueeze(1), h_next

            outs: list[torch.Tensor] = []
            for idx in range(t_steps):
                gi = gi_all[:, idx, :]
                gh = self.w_hh(h) + self.b_hh
                i_r, i_z, i_n = gi.chunk(3, dim=-1)
                h_r, h_z, h_n = gh.chunk(3, dim=-1)
                r = torch.sigmoid(i_r + h_r)
                z = torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n)
                h = (1.0 - z) * n + z * h
                outs.append(h)
            return torch.stack(outs, dim=1), h

    class ShobdoPulseNet(nn.Module):
        """~172K-param Causal Streaming Bangla VAD + Endpointer + 5-Region Accent + SNR Estimator."""

        def __init__(self, config: PulseConfig = PulseConfig()) -> None:
            super().__init__()
            self.config = config
            d = config.d_model
            h = config.gru_hidden
            self.in_proj = nn.Linear(config.n_mels, d, bias=False)
            self.in_bias = nn.Parameter(torch.zeros(d))
            self.in_norm = _RMSNorm(d)
            self.blocks = nn.ModuleList([_CausalTCNBlock(config) for _ in range(config.n_blocks)])
            self.gru = _CausalMatMulGRU(d, h)
            self.post_norm = _RMSNorm(h)
            self.post_fc1 = nn.Linear(h, h, bias=False)
            self.post_fc1_bias = nn.Parameter(torch.zeros(h))
            self.post_fc2 = nn.Linear(h, d, bias=False)
            self.post_fc2_bias = nn.Parameter(torch.zeros(d))
            self.head_norm = _RMSNorm(d)

            # Heads kept FP32 during selective INT8 export for calibrated probabilities & SNR.
            self.speech_head = nn.Linear(d, 1, bias=True)
            self.endpoint_head = nn.Linear(d, 1, bias=True)
            self.accent_head = nn.Linear(d, config.n_accent_classes, bias=True)
            self.snr_head = nn.Linear(d, 1, bias=True)
            self.drop = nn.Dropout(config.dropout)

        def unpack_cache(self, cache_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            c = self.config
            b = cache_in.shape[0]
            conv_flat = cache_in[:, : c.conv_cache_dim]
            h_in = cache_in[:, c.conv_cache_dim :]
            cache_conv = conv_flat.reshape(b, c.n_blocks, c.d_model, c.conv_cache_width)
            return cache_conv, h_in

        def pack_cache(self, next_convs: list[torch.Tensor], h_out: torch.Tensor) -> torch.Tensor:
            b = h_out.shape[0]
            conv_stack = torch.stack(next_convs, dim=1).reshape(b, -1)
            return torch.cat((conv_stack, h_out), dim=-1)

        def forward(
            self,
            mel: torch.Tensor,
            cache_in: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, ...]:
            """Run batch (`cache_in=None`) or cache-aware streaming (`cache_in=[B, cache_dim]`) forward pass.

            Args:
                mel: [B, T, n_mels] float32 log-mel frames.
                cache_in: Optional [B, cache_dim] packed causal TCN + GRU state.

            Returns:
                When `cache_in is not None`:
                    `(speech_prob, endpoint_prob, accent_logits, snr_est_db, cache_out)`
                When `cache_in is None`:
                    `(speech_prob, endpoint_prob, accent_logits, snr_est_db)`
            """
            x = self.in_norm(self.in_proj(mel) + self.in_bias)
            if cache_in is not None:
                cache_conv, h_in = self.unpack_cache(cache_in)
                next_convs: list[torch.Tensor] = []
                for idx, blk in enumerate(self.blocks):
                    x, nc = blk(x, cache_conv[:, idx, :, :])
                    assert nc is not None
                    next_convs.append(nc)
                gru_out, h_out = self.gru(x, h_in)
                cache_out = self.pack_cache(next_convs, h_out)
            else:
                for blk in self.blocks:
                    x, _ = blk(x, None)
                gru_out, _ = self.gru(x, None)
                cache_out = None

            p = F.silu(self.post_fc1(self.post_norm(gru_out)) + self.post_fc1_bias)
            feat = self.head_norm(self.post_fc2(self.drop(p)) + self.post_fc2_bias + x)

            speech_prob = torch.sigmoid(self.speech_head(feat).squeeze(-1).float())
            endpoint_prob = torch.sigmoid(self.endpoint_head(feat).squeeze(-1).float())
            accent_logits = self.accent_head(feat).float()
            snr_est_db = (
                PULSE_SNR_CENTER_DB
                + PULSE_SNR_HALF_SPAN_DB * torch.tanh(self.snr_head(feat).squeeze(-1).float())
            )
            if cache_out is not None:
                return speech_prob, endpoint_prob, accent_logits, snr_est_db, cache_out
            return speech_prob, endpoint_prob, accent_logits, snr_est_db

    _PULSE_NET_CLS = ShobdoPulseNet
    return _PULSE_NET_CLS


def build_pulse_model(config: PulseConfig | None = None) -> Any:
    """Instantiate a PyTorch ShobdoPulseNet (lazy-imports torch only when called)."""
    cfg = config or PulseConfig()
    cls = _get_pulse_net_cls()
    return cls(cfg)


def count_parameters(model: Any) -> int:
    """Return total trainable + non-trainable parameter count of a PyTorch model."""
    return int(sum(int(p.numel()) for p in model.parameters()))


__all__ = [
    "ACCENT_DISPLAY_NAMES",
    "ACCENT_LABELS",
    "PULSE_LOG_FLOOR",
    "PULSE_SNR_MAX_DB",
    "PULSE_SNR_MIN_DB",
    "PulseConfig",
    "PulseFrameResult",
    "StreamingEndpointer",
    "build_pulse_model",
    "build_pulse_hann_window",
    "build_pulse_mel_bank",
    "count_parameters",
    "estimate_pulse_int8_bytes",
    "estimate_pulse_param_count",
    "extract_pulse_logmel_frame",
    "extract_pulse_logmel_frames",
]
