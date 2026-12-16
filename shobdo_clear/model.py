"""Causal Streaming Complex-Ratio-Mask + Residual Magnitude Network (`ShobdoClearNet`).

License: Apache-2.0
Zero top-level heavy dependencies: PyTorch is imported lazily inside `_get_clear_net_cls()`.
"""

from __future__ import annotations

from typing import Any
from shobdo_clear.config import ClearConfig, build_erb_filterbank

_CLEAR_NET_CLS: type | None = None

def _get_clear_net_cls() -> type:
    global _CLEAR_NET_CLS
    if _CLEAR_NET_CLS is not None: return _CLEAR_NET_CLS
    import torch
    from torch import nn
    import torch.nn.functional as F

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__(); self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight

    class _CausalTCNBlock(nn.Module):
        def __init__(self, cfg: ClearConfig) -> None:
            super().__init__(); d, k, f = cfg.d_model, cfg.conv_kernel, cfg.d_ff; self.k = k
            self.norm1, self.pw1, self.dw_conv, self.dw_norm = _RMSNorm(d), nn.Linear(d, 2 * d, bias=False), nn.Conv1d(d, d, k, groups=d), _RMSNorm(d)
            self.pw2, self.pw2_bias, self.norm2 = nn.Linear(d, d, bias=False), nn.Parameter(torch.zeros(d)), _RMSNorm(d)
            self.ff1, self.ff1_bias, self.ff2, self.ff2_bias, self.drop = nn.Linear(d, f, bias=False), nn.Parameter(torch.zeros(f)), nn.Linear(f, d, bias=False), nn.Parameter(torch.zeros(d)), nn.Dropout(cfg.dropout)
            rs = (2.0 * cfg.n_blocks) ** -0.5; self.pw2.weight.data.mul_(rs); self.ff2.weight.data.mul_(rs)

        def forward(self, x: torch.Tensor, cache_conv: torch.Tensor | None = None):
            c_in = F.glu(self.pw1(self.norm1(x)), dim=-1).transpose(1, 2)
            if cache_conv is not None: c_cat = torch.cat((cache_conv, c_in), dim=-1); next_conv = c_cat[:, :, -(self.k - 1) :]
            else: c_cat, next_conv = F.pad(c_in, (self.k - 1, 0)), None
            x = x + self.drop(self.pw2(F.silu(self.dw_norm(self.dw_conv(c_cat).transpose(1, 2)))) + self.pw2_bias)
            return x + self.drop(self.ff2(self.drop(F.silu(self.ff1(self.norm2(x)) + self.ff1_bias))) + self.ff2_bias), next_conv

    class _CausalMatMulGRU(nn.Module):
        def __init__(self, d_in: int, hidden: int) -> None:
            super().__init__(); self.hidden = hidden
            self.w_ih, self.b_ih = nn.Linear(d_in, 3 * hidden, bias=False), nn.Parameter(torch.zeros(3 * hidden))
            self.w_hh, self.b_hh = nn.Linear(hidden, 3 * hidden, bias=False), nn.Parameter(torch.zeros(3 * hidden))

        def _step(self, gi: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
            i_r, i_z, i_n = gi.chunk(3, dim=-1)
            h_r, h_z, h_n = (self.w_hh(h) + self.b_hh).chunk(3, dim=-1)
            r, z = torch.sigmoid(i_r + h_r), torch.sigmoid(i_z + h_z)
            return (1.0 - z) * torch.tanh(i_n + r * h_n) + z * h

        def forward(self, x: torch.Tensor, h_in: torch.Tensor | None = None):
            b, t_steps, _ = x.shape; h = x.new_zeros(b, self.hidden) if h_in is None else h_in; gi_all = self.w_ih(x) + self.b_ih
            if t_steps == 1: h_next = self._step(gi_all[:, 0, :], h); return h_next.unsqueeze(1), h_next
            outs = []
            for idx in range(t_steps): h = self._step(gi_all[:, idx, :], h); outs.append(h)
            return torch.stack(outs, dim=1), h

    class ShobdoClearNet(nn.Module):
        """Causal streaming complex-ratio-mask STFT enhancer (`<2.5 MB` INT8, `0 ConvInteger`)."""
        def __init__(self, config: ClearConfig = ClearConfig()) -> None:
            super().__init__(); self.config = config; d, h, b, nb = config.d_model, config.gru_hidden, config.n_bins, config.n_erb
            self.register_buffer("erb_fb_t", torch.tensor(build_erb_filterbank(config.sample_rate, config.n_fft, nb), dtype=torch.float32).t().contiguous(), persistent=False)
            self.in_proj, self.in_bias, self.in_norm = nn.Linear(3 * b + nb, d, bias=False), nn.Parameter(torch.zeros(d)), _RMSNorm(d)
            self.blocks = nn.ModuleList([_CausalTCNBlock(config) for _ in range(config.n_blocks)])
            self.gru, self.post_norm = _CausalMatMulGRU(d, h), _RMSNorm(h)
            self.post_fc1, self.post_fc1_bias, self.post_fc2, self.post_fc2_bias, self.head_norm = nn.Linear(h, h, bias=False), nn.Parameter(torch.zeros(h)), nn.Linear(h, d, bias=False), nn.Parameter(torch.zeros(d)), _RMSNorm(d)
            self.crm_head, self.mag_gain_head = nn.Linear(d, 2 * b, bias=True), nn.Linear(d, b, bias=True)
            for head in (self.crm_head, self.mag_gain_head): nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)

        def unpack_cache(self, cache_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            c = self.config
            return cache_in[:, : c.conv_cache_dim].reshape(cache_in.shape[0], c.n_blocks, c.d_model, c.conv_cache_width), cache_in[:, c.conv_cache_dim :]

        def pack_cache(self, next_convs: list[torch.Tensor], h_out: torch.Tensor) -> torch.Tensor:
            return torch.cat((torch.stack(next_convs, dim=1).reshape(h_out.shape[0], -1), h_out), dim=-1)

        def forward(self, spec_ri: torch.Tensor, cache_in: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
            """Enhance `[B, T, 2*n_bins]` complex STFT `[real, imag]` -> `clean_ri` (+ `cache_out`)."""
            nb = self.config.n_bins; xr, xi = spec_ri[..., :nb], spec_ri[..., nb:]
            mag = torch.sqrt(xr * xr + xi * xi + 1e-8)
            feats = torch.cat((torch.log1p(mag), xr / (mag + 1e-4), xi / (mag + 1e-4), torch.log1p(torch.matmul(mag, self.erb_fb_t))), dim=-1)
            x = self.in_norm(self.in_proj(feats) + self.in_bias)
            if cache_in is not None:
                cache_conv, h_in = self.unpack_cache(cache_in); next_convs = []
                for idx, blk in enumerate(self.blocks): x, nc = blk(x, cache_conv[:, idx, :, :]); assert nc is not None; next_convs.append(nc)
                gru_out, h_out = self.gru(x, h_in); cache_out = self.pack_cache(next_convs, h_out)
            else:
                for blk in self.blocks: x, _ = blk(x, None)
                gru_out, _ = self.gru(x, None); cache_out = None
            feat = self.head_norm(self.post_fc2(F.silu(self.post_fc1(self.post_norm(gru_out)) + self.post_fc1_bias)) + self.post_fc2_bias + x)
            crm, g_mag = 1.8 * torch.tanh(self.crm_head(feat).float()), 2.0 * torch.sigmoid(self.mag_gain_head(feat).float())
            mr, mi = crm[..., :nb], crm[..., nb:]
            clean_ri = torch.cat((g_mag * xr + (mr * xr - mi * xi), g_mag * xi + (mr * xi + mi * xr)), dim=-1)
            return (clean_ri, cache_out) if cache_out is not None else (clean_ri,)

    _CLEAR_NET_CLS = ShobdoClearNet
    return _CLEAR_NET_CLS

def build_clear_model(config: ClearConfig | None = None) -> Any: return _get_clear_net_cls()(config or ClearConfig())
def count_parameters(model: Any) -> int: return int(sum(int(p.numel()) for p in model.parameters()))
