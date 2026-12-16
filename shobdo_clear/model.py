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
    if _CLEAR_NET_CLS is not None:
        return _CLEAR_NET_CLS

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
        def __init__(self, cfg: ClearConfig) -> None:
            super().__init__()
            d, k, f = cfg.d_model, cfg.conv_kernel, cfg.d_ff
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

        def forward(self, x: torch.Tensor, cache_conv: torch.Tensor | None = None):
            c_in = F.glu(self.pw1(self.norm1(x)), dim=-1).transpose(1, 2)
            if cache_conv is not None:
                c_cat = torch.cat((cache_conv, c_in), dim=-1)
                next_conv = c_cat[:, :, -(self.k - 1) :]
            else:
                c_cat = F.pad(c_in, (self.k - 1, 0))
                next_conv = None
            c_out = self.pw2(F.silu(self.dw_norm(self.dw_conv(c_cat).transpose(1, 2)))) + self.pw2_bias
            x = x + self.drop(c_out)
            ff_h = F.silu(self.ff1(self.norm2(x)) + self.ff1_bias)
            x = x + self.drop(self.ff2(self.drop(ff_h)) + self.ff2_bias)
            return x, next_conv

    class _CausalMatMulGRU(nn.Module):
        def __init__(self, d_in: int, hidden: int) -> None:
            super().__init__()
            self.hidden = hidden
            self.w_ih = nn.Linear(d_in, 3 * hidden, bias=False)
            self.b_ih = nn.Parameter(torch.zeros(3 * hidden))
            self.w_hh = nn.Linear(hidden, 3 * hidden, bias=False)
            self.b_hh = nn.Parameter(torch.zeros(3 * hidden))

        def forward(self, x: torch.Tensor, h_in: torch.Tensor | None = None):
            b, t_steps, _ = x.shape
            h = x.new_zeros(b, self.hidden) if h_in is None else h_in
            gi_all = self.w_ih(x) + self.b_ih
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

            outs = []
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

    class ShobdoClearNet(nn.Module):
        """Causal streaming complex-ratio-mask STFT enhancer (`<2.5 MB` INT8, `0 ConvInteger`)."""

        def __init__(self, config: ClearConfig = ClearConfig()) -> None:
            super().__init__()
            self.config = config
            d, h, b, nb = config.d_model, config.gru_hidden, config.n_bins, config.n_erb
            erb_fb = torch.tensor(
                build_erb_filterbank(config.sample_rate, config.n_fft, nb),
                dtype=torch.float32,
            )  # [n_erb, n_bins]
            self.register_buffer("erb_fb_t", erb_fb.t().contiguous(), persistent=False)

            in_dim = 3 * b + nb
            self.in_proj = nn.Linear(in_dim, d, bias=False)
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

            # Heads preserved FP32 in selective INT8 quantization for distortion-free CRM & gain.
            self.crm_head = nn.Linear(d, 2 * b, bias=True)
            self.mag_gain_head = nn.Linear(d, b, bias=True)
            nn.init.zeros_(self.crm_head.weight)
            nn.init.zeros_(self.crm_head.bias)
            nn.init.zeros_(self.mag_gain_head.weight)
            nn.init.zeros_(self.mag_gain_head.bias)

        def unpack_cache(self, cache_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            c = self.config
            b = cache_in.shape[0]
            conv_flat = cache_in[:, : c.conv_cache_dim]
            h_in = cache_in[:, c.conv_cache_dim :]
            return conv_flat.reshape(b, c.n_blocks, c.d_model, c.conv_cache_width), h_in

        def pack_cache(self, next_convs: list[torch.Tensor], h_out: torch.Tensor) -> torch.Tensor:
            b = h_out.shape[0]
            conv_stack = torch.stack(next_convs, dim=1).reshape(b, -1)
            return torch.cat((conv_stack, h_out), dim=-1)

        def forward(
            self,
            spec_ri: torch.Tensor,
            cache_in: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, ...]:
            """Enhance `[B, T, 2*n_bins]` complex STFT `[real, imag]` -> `clean_ri` (+ `cache_out`)."""
            nb = self.config.n_bins
            xr = spec_ri[..., :nb]
            xi = spec_ri[..., nb:]
            mag = torch.sqrt(xr * xr + xi * xi + 1e-8)
            log_mag = torch.log1p(mag)
            unit_r = xr / (mag + 1e-4)
            unit_i = xi / (mag + 1e-4)
            erb_feat = torch.log1p(torch.matmul(mag, self.erb_fb_t))
            feats = torch.cat((log_mag, unit_r, unit_i, erb_feat), dim=-1)

            x = self.in_norm(self.in_proj(feats) + self.in_bias)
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
            feat = self.head_norm(self.post_fc2(p) + self.post_fc2_bias + x)

            crm = 1.8 * torch.tanh(self.crm_head(feat).float())
            mr = crm[..., :nb]
            mi = crm[..., nb:]
            g_mag = 2.0 * torch.sigmoid(self.mag_gain_head(feat).float())

            # Identity skip around CRM + magnitude gate preserves clean speech early in training
            yr = g_mag * xr + (mr * xr - mi * xi)
            yi = g_mag * xi + (mr * xi + mi * xr)
            clean_ri = torch.cat((yr, yi), dim=-1)
            if cache_out is not None:
                return clean_ri, cache_out
            return (clean_ri,)

    _CLEAR_NET_CLS = ShobdoClearNet
    return _CLEAR_NET_CLS


def build_clear_model(config: ClearConfig | None = None) -> Any:
    cfg = config or ClearConfig()
    return _get_clear_net_cls()(cfg)


def count_parameters(model: Any) -> int:
    return int(sum(int(p.numel()) for p in model.parameters()))
