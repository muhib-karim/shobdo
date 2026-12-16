"""Shobdo Pulse v1.0 core config, 40-bin causal log-mel frontend, StreamingEndpointer, and lazy PyTorch network."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
import math
from typing import Any

ACCENT_LABELS: tuple[str, ...] = ("standard_bd", "standard_in", "sylhet", "chittagong", "noakhali_barishal", "non_speech")
ACCENT_DISPLAY_NAMES: dict[str, str] = {"standard_bd": "Standard-BD", "standard_in": "Standard-IN", "sylhet": "Sylhet",
                                        "chittagong": "Chittagong", "noakhali_barishal": "Noakhali/Barishal", "non_speech": "Noise/Non-Speech"}
PULSE_LOG_FLOOR, PULSE_SNR_MIN_DB, PULSE_SNR_MAX_DB, PULSE_SNR_CENTER_DB, PULSE_SNR_HALF_SPAN_DB = 1e-6, -15.0, 35.0, 10.0, 25.0


def _ensure_finite_float(name: str, value: float) -> float:
    if not math.isfinite(out := float(value)):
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
        return tuple(1.0 / float(len(vals)) for _ in vals)
    return tuple(e / denom for e in exps)


@dataclass(frozen=True)
class PulseConfig:
    sample_rate: int = 16000; frame_ms: int = 20; n_fft: int = 512; n_mels: int = 40
    fmin: float = 50.0; fmax: float = 7600.0; preemph: float = 0.97; d_model: int = 48
    n_blocks: int = 3; conv_kernel: int = 5; d_ff: int = 192; gru_hidden: int = 128
    n_accent_classes: int = 6; dropout: float = 0.05

    def __post_init__(self) -> None:
        if self.sample_rate <= 0 or self.frame_ms <= 0 or self.n_fft <= 0 or (self.n_fft & (self.n_fft - 1)) != 0 or self.frame_samples > self.n_fft or self.n_mels < 8:
            raise ValueError("Invalid Pulse frontend/FFT configuration")
        if not (0.0 <= self.fmin < self.fmax <= self.sample_rate / 2.0):
            raise ValueError(f"Expected 0 <= fmin < fmax <= nyquist, got [{self.fmin}, {self.fmax}]")
        if self.d_model < 8 or self.n_blocks < 1 or self.conv_kernel < 2 or self.gru_hidden < 8 or self.d_ff < 8 or self.n_accent_classes < 2:
            raise ValueError("Invalid Pulse backbone/head dimensions")

    @property
    def frame_samples(self) -> int: return (self.sample_rate * self.frame_ms) // 1000
    @property
    def conv_cache_width(self) -> int: return self.conv_kernel - 1
    @property
    def conv_cache_dim(self) -> int: return self.n_blocks * self.d_model * self.conv_cache_width
    @property
    def cache_dim(self) -> int: return self.conv_cache_dim + self.gru_hidden
    @property
    def accent_labels(self) -> tuple[str, ...]:
        return ACCENT_LABELS[: self.n_accent_classes] if self.n_accent_classes <= len(ACCENT_LABELS) else ACCENT_LABELS + tuple(f"accent_{i}" for i in range(len(ACCENT_LABELS), self.n_accent_classes))

    def cache_shapes(self) -> dict[str, tuple[int, ...]]:
        return {"cache_in": (1, self.cache_dim), "cache_conv": (self.n_blocks, 1, self.d_model, self.conv_cache_width), "cache_h": (1, self.gru_hidden)}
    def cache_ram_bytes(self, dtype_bytes: int = 4) -> int: return self.cache_dim * int(dtype_bytes)
    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "frame_samples": self.frame_samples, "cache_dim": self.cache_dim, "accent_labels": list(self.accent_labels)}


def estimate_pulse_param_count(config: PulseConfig | None = None) -> int:
    c = config or PulseConfig()
    d, m, k, f, h, b, a = c.d_model, c.n_mels, c.conv_kernel, c.d_ff, c.gru_hidden, c.n_blocks, c.n_accent_classes
    return int((m * d + 2 * d) + b * (3 * d * d + 2 * d * f + d * k + 6 * d + f) + (3 * (d + h) * h + 6 * h) + (h * h + h * d + 2 * h + 2 * d) + (3 * (d + 1) + d * a + a))


def estimate_pulse_int8_bytes(config: PulseConfig | None = None, *, overhead_bytes: int = 48_000) -> int:
    c = config or PulseConfig()
    d, m, k, f, h, b, a = c.d_model, c.n_mels, c.conv_kernel, c.d_ff, c.gru_hidden, c.n_blocks, c.n_accent_classes
    i8 = (m * d) + b * (3 * d * d + 2 * d * f) + (3 * (d + h) * h) + (h * h + h * d)
    fp = (2 * d) + b * (d * k + 6 * d + f) + (6 * h) + (2 * h + 2 * d) + ((d + 1) * 3 + d * a + a)
    return int(i8 + 4 * fp + overhead_bytes)


@dataclass(frozen=True)
class PulseFrameResult:
    frame_index: int; timestamp_ms: float; speech_prob: float; endpoint_prob: float
    accent_logits: tuple[float, ...]; accent_probs: tuple[float, ...]; accent_label: str
    snr_est_db: float; state: str; is_speech: bool; is_endpoint: bool; is_barge_in: bool

    def to_dict(self) -> dict[str, Any]:
        return {"frame_index": int(self.frame_index), "timestamp_ms": round(float(self.timestamp_ms), 3),
                "speech_prob": round(float(self.speech_prob), 6), "endpoint_prob": round(float(self.endpoint_prob), 6),
                "accent_logits": [round(float(v), 6) for v in self.accent_logits], "accent_probs": [round(float(v), 6) for v in self.accent_probs],
                "accent_label": str(self.accent_label), "snr_est_db": round(float(self.snr_est_db), 4),
                "state": str(self.state), "is_speech": bool(self.is_speech), "is_endpoint": bool(self.is_endpoint), "is_barge_in": bool(self.is_barge_in)}


def _hz_to_mel(hz: float) -> float: return 2595.0 * math.log10(1.0 + hz / 700.0)
def _mel_to_hz(mel: float) -> float: return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def build_pulse_hann_window(win_len: int = 320) -> tuple[float, ...]:
    return tuple(0.5 - 0.5 * math.cos(2.0 * math.pi * i / win_len) for i in range(win_len))


@lru_cache(maxsize=8)
def build_pulse_mel_bank(sr: int = 16000, n_fft: int = 512, n_mels: int = 40, fmin: float = 50.0, fmax: float = 7600.0) -> tuple[tuple[tuple[int, float], ...], ...]:
    n_bins, m_lo, m_hi = n_fft // 2 + 1, _hz_to_mel(fmin), _hz_to_mel(fmax)
    hz_pts = [_mel_to_hz(m_lo + (m_hi - m_lo) * i / (n_mels + 1)) for i in range(n_mels + 2)]
    freqs = [sr * k / float(n_fft) for k in range(n_bins)]
    bank = []
    for m in range(n_mels):
        l, c, r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        sp = [(k, (f - l) / max(c - l, 1e-12) if l < f < c else ((r - f) / max(r - c, 1e-12) if c <= f < r else 0.0)) for k, f in enumerate(freqs)]
        sp = [(k, w) for k, w in sp if w > 0.0] or [(min(range(n_bins), key=lambda k: abs(freqs[k] - c)), 1.0)]
        bank.append(tuple(sp))
    return tuple(bank)


def _radix2_power_spectrum(frame: list[float], n_fft: int) -> list[float]:
    re, im, j = list(frame) + [0.0] * (n_fft - len(frame)), [0.0] * n_fft, 0
    for i in range(1, n_fft):
        bit = n_fft >> 1
        while j & bit: j ^= bit; bit >>= 1
        j ^= bit
        if i < j: re[i], re[j] = re[j], re[i]
    length = 2
    while length <= n_fft:
        half, ang = length >> 1, -2.0 * math.pi / length
        wlr, wli = math.cos(ang), math.sin(ang)
        for i in range(0, n_fft, length):
            wr, wi = 1.0, 0.0
            for k in range(half):
                ur, ui = re[i + k], im[i + k]
                vr, vi = re[i + k + half] * wr - im[i + k + half] * wi, re[i + k + half] * wi + im[i + k + half] * wr
                re[i + k], im[i + k], re[i + k + half], im[i + k + half] = ur + vr, ui + vi, ur - vr, ui - vi
                wr, wi = wr * wlr - wi * wli, wr * wli + wi * wlr
        length <<= 1
    return [re[k] * re[k] + im[k] * im[k] for k in range(n_fft // 2 + 1)]


def extract_pulse_logmel_frame(
    pcm_frame: Sequence[float], *, config: PulseConfig | None = None, prev_sample: float = 0.0,
    mean: Sequence[float] | None = None, inv_std: Sequence[float] | None = None, return_state: bool = False,
) -> list[float] | tuple[list[float], float]:
    cfg = config or PulseConfig()
    win_len, pre = cfg.frame_samples, cfg.preemph
    prev = float(prev_sample) if math.isfinite(float(prev_sample)) else 0.0
    win, windowed, limit = build_pulse_hann_window(win_len), [0.0] * win_len, min(len(pcm_frame), win_len)
    for i in range(win_len):
        s = (float(pcm_frame[i]) if math.isfinite(float(pcm_frame[i])) else 0.0) if i < limit else 0.0
        windowed[i], prev = (s - pre * prev) * win[i], s
    pwr = _radix2_power_spectrum(windowed, cfg.n_fft)
    bank = build_pulse_mel_bank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
    use_norm = mean is not None and inv_std is not None
    mel_vec = []
    for m, sp in enumerate(bank):
        lv = math.log(max(sum(pwr[k] * w for k, w in sp), PULSE_LOG_FLOOR))
        if use_norm: lv = (lv - float(mean[m])) * float(inv_std[m])  # type: ignore[index]
        mel_vec.append(lv if math.isfinite(lv) else math.log(PULSE_LOG_FLOOR))
    return (mel_vec, prev) if return_state else mel_vec


def extract_pulse_logmel_frames(
    pcm: Sequence[float], *, config: PulseConfig | None = None, prev_sample: float = 0.0,
    mean: Sequence[float] | None = None, inv_std: Sequence[float] | None = None, pad_last: bool = False,
) -> tuple[list[list[float]], float]:
    cfg = config or PulseConfig()
    step, n = cfg.frame_samples, len(pcm)
    prev = float(prev_sample) if math.isfinite(float(prev_sample)) else 0.0
    if n == 0:
        return [], prev
    frames, pos = [], 0
    while pos + step <= n:
        vec, prev = extract_pulse_logmel_frame(pcm[pos : pos + step], config=cfg, prev_sample=prev, mean=mean, inv_std=inv_std, return_state=True)
        frames.append(vec); pos += step
    if pad_last and pos < n:
        vec, prev = extract_pulse_logmel_frame(pcm[pos:], config=cfg, prev_sample=prev, mean=mean, inv_std=inv_std, return_state=True)
        frames.append(vec)
    return frames, prev


class StreamingEndpointer:
    def __init__(
        self, *, frame_ms: int = 20, onset_threshold: float = 0.55, offset_threshold: float = 0.35,
        endpoint_threshold: float = 0.65, min_speech_ms: int = 120, hangover_ms: int = 400,
        endpoint_fast_hangover_ms: int = 160, barge_in_ms: int = 100, barge_in_threshold: float | None = None,
    ) -> None:
        if int(frame_ms) <= 0:
            raise ValueError(f"frame_ms must be > 0, got {frame_ms!r}")
        onset, offset, ep_thr = _ensure_finite_float("onset_threshold", onset_threshold), _ensure_finite_float("offset_threshold", offset_threshold), _ensure_finite_float("endpoint_threshold", endpoint_threshold)
        if not (0.0 < offset <= onset < 1.0) or not (0.0 < ep_thr <= 1.0):
            raise ValueError(f"Invalid hysteresis/endpoint thresholds offset={offset}, onset={onset}, ep={ep_thr}")
        b_thr = onset if barge_in_threshold is None else _ensure_finite_float("barge_in_threshold", barge_in_threshold)
        if not (0.0 < b_thr < 1.0):
            raise ValueError(f"barge_in_threshold must be in (0, 1), got {b_thr}")
        self.frame_ms, self.onset_threshold, self.offset_threshold, self.endpoint_threshold, self.barge_in_threshold = int(frame_ms), onset, offset, ep_thr, b_thr
        self.min_speech_ms, self.hangover_ms = max(self.frame_ms, int(min_speech_ms)), max(self.frame_ms, int(hangover_ms))
        self.endpoint_fast_hangover_ms = max(self.frame_ms, min(self.hangover_ms, int(endpoint_fast_hangover_ms)))
        self.barge_in_ms = max(self.frame_ms, int(barge_in_ms))
        for attr, val in (("min_speech_frames", self.min_speech_ms), ("hangover_frames", self.hangover_ms),
                          ("endpoint_fast_frames", self.endpoint_fast_hangover_ms), ("barge_in_frames", self.barge_in_ms)):
            setattr(self, attr, max(1, math.ceil(val / self.frame_ms)))
        self.reset()

    def reset(self) -> None:
        self.in_speech, self.frame_index, self.segment_start_frame, self.last_segment_frames = False, 0, None, None
        self._onset_run = self._speech_frames = self._hangover_run = self._endpoint_high_run = self._barge_in_run = 0
        self._barge_in_triggered = False

    def _clear_active(self) -> None:
        self.in_speech, self.segment_start_frame = False, None
        self._onset_run = self._speech_frames = self._hangover_run = self._endpoint_high_run = 0

    def step(self, speech_prob: float, endpoint_prob: float = 0.0, *, tts_active: bool = False) -> str:
        sp, ep = max(0.0, min(1.0, _ensure_finite_float("speech_prob", speech_prob))), max(0.0, min(1.0, _ensure_finite_float("endpoint_prob", endpoint_prob)))
        cur = self.frame_index; self.frame_index += 1
        if tts_active:
            if not self._barge_in_triggered:
                if sp >= self.barge_in_threshold:
                    self._barge_in_run += 1
                    if self._barge_in_run >= self.barge_in_frames:
                        self._barge_in_triggered, self.in_speech, self._onset_run = True, True, 0
                        self._speech_frames, self._hangover_run, self._endpoint_high_run = self._barge_in_run, 0, 0
                        self.segment_start_frame = max(0, cur - self._barge_in_run + 1)
                        return "barge_in"
                else:
                    self._barge_in_run = 0
                return "silence"
        else:
            self._barge_in_run, self._barge_in_triggered = 0, False
        if not self.in_speech:
            if sp >= self.onset_threshold:
                self._onset_run += 1
                if self._onset_run >= self.min_speech_frames:
                    self.in_speech, self._speech_frames, self._hangover_run, self._endpoint_high_run = True, self._onset_run, 0, 0
                    self.segment_start_frame, self._onset_run = max(0, cur - self._onset_run + 1), 0
                    return "onset"
            else:
                self._onset_run = 0
            return "silence"
        if sp >= self.offset_threshold:
            self._hangover_run = self._endpoint_high_run = 0; self._speech_frames += 1
            return "speech"
        self._hangover_run += 1
        self._endpoint_high_run = (self._endpoint_high_run + 1) if ep >= self.endpoint_threshold else 0
        if self._hangover_run >= self.hangover_frames or (self._hangover_run >= self.endpoint_fast_frames and self._endpoint_high_run >= self.endpoint_fast_frames):
            self.last_segment_frames = (self.segment_start_frame if self.segment_start_frame is not None else cur, cur + 1)
            self._clear_active(); return "endpoint"
        self._speech_frames += 1
        return "hangover"

    def flush(self) -> str | None:
        if not self.in_speech:
            return None
        self.last_segment_frames = (self.segment_start_frame if self.segment_start_frame is not None else max(0, self.frame_index - 1), self.frame_index)
        self._clear_active(); return "endpoint"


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
            super().__init__(); self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float(); return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight

    class _CausalTCNBlock(nn.Module):
        def __init__(self, cfg: PulseConfig) -> None:
            super().__init__(); d, k, f = cfg.d_model, cfg.conv_kernel, cfg.d_ff; self.k = k
            self.norm1, self.pw1 = _RMSNorm(d), nn.Linear(d, 2 * d, bias=False)
            self.dw_conv, self.dw_norm = nn.Conv1d(d, d, kernel_size=k, groups=d, bias=True), _RMSNorm(d)
            self.pw2, self.pw2_bias, self.norm2 = nn.Linear(d, d, bias=False), nn.Parameter(torch.zeros(d)), _RMSNorm(d)
            self.ff1, self.ff1_bias = nn.Linear(d, f, bias=False), nn.Parameter(torch.zeros(f))
            self.ff2, self.ff2_bias, self.drop = nn.Linear(f, d, bias=False), nn.Parameter(torch.zeros(d)), nn.Dropout(cfg.dropout)
            rs = (2.0 * cfg.n_blocks) ** -0.5; self.pw2.weight.data.mul_(rs); self.ff2.weight.data.mul_(rs)

        def forward(self, x: torch.Tensor, cache_conv: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
            c_in = F.glu(self.pw1(self.norm1(x)), dim=-1).transpose(1, 2)
            c_cat, next_conv = (torch.cat((cache_conv, c_in), dim=-1), None) if cache_conv is not None else (F.pad(c_in, (self.k - 1, 0)), None)
            if cache_conv is not None: next_conv = c_cat[:, :, -(self.k - 1) :]
            x = x + self.drop(self.pw2(F.silu(self.dw_norm(self.dw_conv(c_cat).transpose(1, 2)))) + self.pw2_bias)
            return x + self.drop(self.ff2(self.drop(F.silu(self.ff1(self.norm2(x)) + self.ff1_bias))) + self.ff2_bias), next_conv

    class _CausalMatMulGRU(nn.Module):
        def __init__(self, d_in: int, hidden: int) -> None:
            super().__init__(); self.hidden = hidden
            self.w_ih, self.b_ih = nn.Linear(d_in, 3 * hidden, bias=False), nn.Parameter(torch.zeros(3 * hidden))
            self.w_hh, self.b_hh = nn.Linear(hidden, 3 * hidden, bias=False), nn.Parameter(torch.zeros(3 * hidden))

        def _step(self, gi: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
            gh = self.w_hh(h) + self.b_hh
            ir, iz, in_ = gi.chunk(3, dim=-1); hr, hz, hn = gh.chunk(3, dim=-1)
            r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
            return (1.0 - z) * torch.tanh(in_ + r * hn) + z * h

        def forward(self, x: torch.Tensor, h_in: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            b, t_steps, _ = x.shape
            h, gi_all = (x.new_zeros(b, self.hidden) if h_in is None else h_in), self.w_ih(x) + self.b_ih
            if t_steps == 1:
                hn = self._step(gi_all[:, 0, :], h); return hn.unsqueeze(1), hn
            outs = []
            for idx in range(t_steps): h = self._step(gi_all[:, idx, :], h); outs.append(h)
            return torch.stack(outs, dim=1), h

    class ShobdoPulseNet(nn.Module):
        def __init__(self, config: PulseConfig = PulseConfig()) -> None:
            super().__init__(); self.config, d, h = config, config.d_model, config.gru_hidden
            self.in_proj, self.in_bias, self.in_norm = nn.Linear(config.n_mels, d, bias=False), nn.Parameter(torch.zeros(d)), _RMSNorm(d)
            self.blocks, self.gru = nn.ModuleList([_CausalTCNBlock(config) for _ in range(config.n_blocks)]), _CausalMatMulGRU(d, h)
            self.post_norm, self.post_fc1, self.post_fc1_bias = _RMSNorm(h), nn.Linear(h, h, bias=False), nn.Parameter(torch.zeros(h))
            self.post_fc2, self.post_fc2_bias, self.head_norm = nn.Linear(h, d, bias=False), nn.Parameter(torch.zeros(d)), _RMSNorm(d)
            self.speech_head, self.endpoint_head = nn.Linear(d, 1, bias=True), nn.Linear(d, 1, bias=True)
            self.accent_head, self.snr_head, self.drop = nn.Linear(d, config.n_accent_classes, bias=True), nn.Linear(d, 1, bias=True), nn.Dropout(config.dropout)

        def unpack_cache(self, cache_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            c = self.config
            return cache_in[:, : c.conv_cache_dim].reshape(cache_in.shape[0], c.n_blocks, c.d_model, c.conv_cache_width), cache_in[:, c.conv_cache_dim :]

        def pack_cache(self, next_convs: list[torch.Tensor], h_out: torch.Tensor) -> torch.Tensor:
            return torch.cat((torch.stack(next_convs, dim=1).reshape(h_out.shape[0], -1), h_out), dim=-1)

        def forward(self, mel: torch.Tensor, cache_in: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
            x = self.in_norm(self.in_proj(mel) + self.in_bias)
            if cache_in is not None:
                cc, hi = self.unpack_cache(cache_in); ncs = []
                for idx, blk in enumerate(self.blocks):
                    x, nc = blk(x, cc[:, idx, :, :]); assert nc is not None; ncs.append(nc)
                go, ho = self.gru(x, hi); co = self.pack_cache(ncs, ho)
            else:
                for blk in self.blocks: x, _ = blk(x, None)
                go, _ = self.gru(x, None); co = None
            feat = self.head_norm(self.post_fc2(self.drop(F.silu(self.post_fc1(self.post_norm(go)) + self.post_fc1_bias))) + self.post_fc2_bias + x)
            res = (torch.sigmoid(self.speech_head(feat).squeeze(-1).float()), torch.sigmoid(self.endpoint_head(feat).squeeze(-1).float()),
                   self.accent_head(feat).float(), PULSE_SNR_CENTER_DB + PULSE_SNR_HALF_SPAN_DB * torch.tanh(self.snr_head(feat).squeeze(-1).float()))
            return (*res, co) if co is not None else res

    _PULSE_NET_CLS = ShobdoPulseNet
    return _PULSE_NET_CLS


def build_pulse_model(config: PulseConfig | None = None) -> Any: return _get_pulse_net_cls()(config or PulseConfig())
def count_parameters(model: Any) -> int: return int(sum(int(p.numel()) for p in model.parameters()))


__all__ = ["ACCENT_DISPLAY_NAMES", "ACCENT_LABELS", "PULSE_LOG_FLOOR", "PULSE_SNR_MAX_DB", "PULSE_SNR_MIN_DB", "PulseConfig",
           "PulseFrameResult", "StreamingEndpointer", "build_pulse_model", "build_pulse_hann_window", "build_pulse_mel_bank",
           "count_parameters", "estimate_pulse_int8_bytes", "estimate_pulse_param_count", "extract_pulse_logmel_frame", "extract_pulse_logmel_frames"]
