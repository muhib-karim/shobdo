"""Pro-B Matcha-Lite: 4->2-step OT-CFM mel flow decoder + Vocos iSTFT head for Colab bake-off vs Pro-A SF+."""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class _SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1))
        args = t[:, None].float() * freqs[None, :]
        emb = torch.cat((args.sin(), args.cos()), dim=-1)
        return self.mlp(emb.to(t.dtype))


class _ConvNeXt1D(nn.Module):
    def __init__(self, dim: int, hidden: int, kernel: int = 7):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, hidden)
        self.pw2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        return x + self.gamma * h


class OTFlowEstimator(nn.Module):
    """Lightweight ConvNeXt-1D velocity estimator for 4-step OT-CFM mel synthesis."""

    def __init__(self, n_mels: int = 80, cond_dim: int = 192, hidden: int = 256, layers: int = 6):
        super().__init__()
        self.in_proj = nn.Linear(n_mels + cond_dim, hidden)
        self.time_emb = _SinusoidalTimeEmb(hidden)
        self.blocks = nn.ModuleList([_ConvNeXt1D(hidden, hidden * 2, kernel=7) for _ in range(layers)])
        self.norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, n_mels)

    def forward(self, x_t: torch.Tensor, cond: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(torch.cat((x_t, cond), dim=-1)) + self.time_emb(t)[:, None, :]
        m = mask[..., None].to(h.dtype)
        for blk in self.blocks:
            h = blk(h * m) * m
        return self.out_proj(self.norm(h)) * m


class VocosISTFTHead(nn.Module):
    """Compact ConvNeXt + direct magnitude/phase iSTFT vocoder head (zero upsampling artifacts)."""

    def __init__(self, n_mels: int = 80, dim: int = 256, layers: int = 6, n_fft: int = 1024, hop: int = 256):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.in_conv = nn.Conv1d(n_mels, dim, 7, padding=3)
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([_ConvNeXt1D(dim, dim * 2, kernel=7) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(dim)
        self.spec_head = nn.Linear(dim, n_fft + 2)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.in_conv(mel.transpose(1, 2)).transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        spec = self.spec_head(self.out_norm(h))
        mag_log, phase_raw = spec.chunk(2, dim=-1)
        mag = torch.exp(mag_log.clamp(-10.0, 6.0))
        x = torch.cos(phase_raw) * mag
        y = torch.sin(phase_raw) * mag
        comp = torch.complex(x.float(), y.float()).transpose(1, 2)
        return torch.istft(comp, self.n_fft, self.hop, window=self.window, center=True)


class MatchaLiteVocos(nn.Module):
    """Pro-B Matcha-Lite OT-CFM + Vocos iSTFT decoder (~6.5M params, 4->2 Euler steps)."""

    def __init__(self, n_mels: int = 80, cond_dim: int = 192, n_fft: int = 1024, hop: int = 256):
        super().__init__()
        self.n_mels = n_mels
        self.estimator = OTFlowEstimator(n_mels=n_mels, cond_dim=cond_dim)
        self.vocos = VocosISTFTHead(n_mels=n_mels, n_fft=n_fft, hop=hop)

    def cfm_loss(self, mel_target: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor, sigma_min: float = 1e-4) -> torch.Tensor:
        b = mel_target.shape[0]
        t = torch.rand(b, device=mel_target.device, dtype=mel_target.dtype)
        z = torch.randn_like(mel_target)
        t_view = t[:, None, None]
        x_t = (1.0 - (1.0 - sigma_min) * t_view) * z + t_view * mel_target
        target_v = mel_target - (1.0 - sigma_min) * z
        pred_v = self.estimator(x_t, cond, t, mask)
        m = mask[..., None].to(mel_target.dtype)
        return ((pred_v - target_v).square() * m).sum() / (m.sum() * self.n_mels).clamp_min(1.0)

    @torch.inference_mode()
    def sample_mel(self, cond: torch.Tensor, mask: torch.Tensor, steps: int = 4, temperature: float = 0.667) -> torch.Tensor:
        x = torch.randn(cond.shape[0], cond.shape[1], self.n_mels, device=cond.device, dtype=cond.dtype) * temperature
        dt = 1.0 / max(1, int(steps))
        for k in range(steps):
            t = torch.full((cond.shape[0],), k * dt, device=cond.device, dtype=cond.dtype)
            x = x + dt * self.estimator(x, cond, t, mask)
        return x * mask[..., None].to(x.dtype)

    @torch.inference_mode()
    def synthesize_wave(self, cond: torch.Tensor, mask: torch.Tensor, steps: int = 4) -> torch.Tensor:
        mel = self.sample_mel(cond, mask, steps=steps)
        return self.vocos(mel)
