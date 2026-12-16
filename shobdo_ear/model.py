"""ShobdoEar-FC22 (22.48M): Pure-PyTorch Cache-Aware Streaming FastConformer with SC-CTC."""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from . import EarConfig

class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)

class _CausalSubsampling8x(nn.Module):
    """8x causal depthwise-separable Conv2d stem (10 ms -> 80 ms / 12.5 Hz) with causal channel RMSNorm."""
    def __init__(self, n_mels: int, d_model: int):
        super().__init__()
        c = d_model // 2
        self.c1, self.n1 = nn.Conv2d(1, c, kernel_size=3, stride=2, padding=(0, 1), bias=True), _RMSNorm(c)
        self.dw2, self.pw2, self.n2 = nn.Conv2d(c, c, kernel_size=3, stride=2, padding=(0, 1), groups=c, bias=True), nn.Conv2d(c, c, kernel_size=1, bias=True), _RMSNorm(c)
        self.dw3, self.pw3, self.n3 = nn.Conv2d(c, c, kernel_size=3, stride=2, padding=(0, 1), groups=c, bias=True), nn.Conv2d(c, d_model, kernel_size=1, bias=True), _RMSNorm(d_model)
        freq_out = math.ceil(math.ceil(math.ceil(n_mels / 2) / 2) / 2)
        self.out_proj, self.out_norm = nn.Linear(d_model * freq_out, d_model, bias=True), _RMSNorm(d_model)

    @staticmethod
    def _norm_bctf(x: torch.Tensor, norm: _RMSNorm) -> torch.Tensor:
        return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, mel: torch.Tensor, cache_s1: torch.Tensor | None = None, cache_s2: torch.Tensor | None = None, cache_s3: torch.Tensor | None = None):
        x, has_c = mel[:, None], (cache_s1 is not None and cache_s2 is not None and cache_s3 is not None)
        ns = []
        for fn, norm, cache in ((self.c1, self.n1, cache_s1), (lambda t: self.pw2(self.dw2(t)), self.n2, cache_s2), (lambda t: self.pw3(self.dw3(t)), self.n3, cache_s3)):
            if has_c:
                ns.append(x[:, :, -2:, :]); x_in = torch.cat((cache, x), dim=2)
            else: x_in = F.pad(x, (0, 0, 2, 0))
            x = F.silu(self._norm_bctf(fn(x_in), norm))
        b, c, t, f = x.shape
        out = self.out_norm(self.out_proj(x.permute(0, 2, 1, 3).reshape(b, t, c * f)))
        return (out, *ns) if has_c else out

class _CausalFastConformerBlock(nn.Module):
    """Pre-Norm Macaron FFN + Causal ALiBi-MHSA + Causal GLU-DW-Conv1d(k=9) with fixed-shape rolling cache."""
    def __init__(self, c: EarConfig):
        super().__init__()
        self.n_heads, self.head_dim, self.left_ctx, self.k = c.num_heads, c.d_model // c.num_heads, c.left_context_frames, c.conv_kernel
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.register_buffer("alibi_slopes", torch.tensor([0.5 ** (i + 1) for i in range(c.num_heads)], dtype=torch.float32)[None, :, None, None], persistent=False)
        self.ff1_n, self.ff1_1, self.ff1_2 = _RMSNorm(c.d_model), nn.Linear(c.d_model, c.d_ff, bias=False), nn.Linear(c.d_ff, c.d_model, bias=False)
        self.attn_n, self.qkv, self.attn_o = _RMSNorm(c.d_model), nn.Linear(c.d_model, 3 * c.d_model, bias=False), nn.Linear(c.d_model, c.d_model, bias=False)
        self.conv_n, self.conv_pw1 = _RMSNorm(c.d_model), nn.Linear(c.d_model, 2 * c.d_model, bias=False)
        self.conv_dw, self.conv_dw_n, self.conv_pw2 = nn.Conv1d(c.d_model, c.d_model, c.conv_kernel, groups=c.d_model, bias=True), _RMSNorm(c.d_model), nn.Linear(c.d_model, c.d_model, bias=False)
        self.ff2_n, self.ff2_1, self.ff2_2, self.drop = _RMSNorm(c.d_model), nn.Linear(c.d_model, c.d_ff, bias=False), nn.Linear(c.d_ff, c.d_model, bias=False), nn.Dropout(c.dropout)
        res_scale = (2.0 * c.num_layers) ** -0.5
        for proj in (self.ff1_2, self.attn_o, self.conv_pw2, self.ff2_2): proj.weight.data.mul_(res_scale)

    def _ff(self, x: torch.Tensor, norm, w1, w2) -> torch.Tensor:
        return self.drop(w2(self.drop(F.silu(w1(norm(x))))))

    def forward(self, x: torch.Tensor, cache_k: torch.Tensor | None = None, cache_v: torch.Tensor | None = None, cache_conv: torch.Tensor | None = None, cache_len: torch.Tensor | None = None):
        b, t, d = x.shape
        x = x + 0.5 * self._ff(x, self.ff1_n, self.ff1_1, self.ff1_2)
        qkv = self.qkv(self.attn_n(x)).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k_new, v_new = qkv[0], qkv[1], qkv[2]
        if cache_k is not None and cache_v is not None:
            k_all, v_all = torch.cat((cache_k, k_new), dim=2), torch.cat((cache_v, v_new), dim=2)
            next_k, next_v = k_all[:, :, -self.left_ctx :, :], v_all[:, :, -self.left_ctx :, :]
        else:
            k_all, v_all, next_k, next_v = k_new, v_new, None, None
        scores, kv_len = torch.matmul(q, k_all.transpose(-2, -1)) * self.scale, k_all.shape[2]
        past_len = kv_len - t
        q_pos = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] + float(past_len)
        k_pos = torch.arange(kv_len, device=x.device, dtype=torch.float32)[None, :]
        scores = scores - self.alibi_slopes.to(scores.dtype) * (q_pos - k_pos).clamp_min(0.0).to(scores.dtype)[None, None, :, :]
        min_k = torch.maximum(float(past_len) - cache_len.to(torch.float32).clamp(0.0, float(self.left_ctx)), q_pos - float(self.left_ctx)) if cache_len is not None else (q_pos - float(self.left_ctx))
        scores = scores.masked_fill((k_pos > q_pos) | (k_pos < min_k), -1e4)
        ctx = torch.matmul(self.drop(torch.softmax(scores, dim=-1)), v_all).transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.attn_o(ctx))
        c_in = F.glu(self.conv_pw1(self.conv_n(x)), dim=-1).transpose(1, 2)
        if cache_conv is not None:
            c_cat = torch.cat((cache_conv, c_in), dim=-1); next_conv = c_cat[:, :, -(self.k - 1) :]
        else: c_cat, next_conv = F.pad(c_in, (self.k - 1, 0)), None
        x = x + self.drop(self.conv_pw2(F.silu(self.conv_dw_n(self.conv_dw(c_cat).transpose(1, 2)))))
        return x + 0.5 * self._ff(x, self.ff2_n, self.ff2_1, self.ff2_2), next_k, next_v, next_conv

class ShobdoEarFC22(nn.Module):
    """22.48M Cache-Aware Streaming FastConformer with Self-Conditioned Intermediate CTC."""
    def __init__(self, config: EarConfig = EarConfig(), sc_ctc_layers: tuple[int, ...] | None = None):
        super().__init__()
        self.config = config
        layers = tuple(int(i) for i in (config.sc_ctc_layers if sc_ctc_layers is None else sc_ctc_layers))
        if any(i < 1 or i >= config.num_layers for i in layers):
            raise ValueError(f"sc_ctc_layers={layers} must satisfy 1 <= layer < {config.num_layers}")
        self.sc_ctc_layers = layers
        self.subsampling = _CausalSubsampling8x(config.n_mels, config.d_model)
        self.blocks = nn.ModuleList([_CausalFastConformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm, self.ctc_head = _RMSNorm(config.d_model), nn.Linear(config.d_model, config.vocab_size, bias=True)
        nn.init.zeros_(self.ctc_head.bias); self.ctc_head.bias.data[0] = -1.0
        self.sc_backproj = nn.Linear(config.vocab_size, config.d_model, bias=False); self.sc_backproj.weight.data.mul_(0.1)

    def forward(
        self, mel: torch.Tensor, cache_k: torch.Tensor | None = None, cache_v: torch.Tensor | None = None,
        cache_conv: torch.Tensor | None = None, cache_len: torch.Tensor | None = None,
        cache_s1: torch.Tensor | None = None, cache_s2: torch.Tensor | None = None,
        cache_s3: torch.Tensor | None = None, return_inter: bool = False,
    ):
        has_stem_cache = cache_s1 is not None and cache_s2 is not None and cache_s3 is not None
        if has_stem_cache: x, ns1, ns2, ns3 = self.subsampling(mel, cache_s1, cache_s2, cache_s3)
        else: x = self.subsampling(mel); ns1 = ns2 = ns3 = None
        nk_list, nv_list, nc_list, inter_logp = [], [], [], []
        for idx, blk in enumerate(self.blocks):
            x, nk, nv, nc = blk(x, cache_k[idx] if cache_k is not None else None, cache_v[idx] if cache_v is not None else None, cache_conv[idx] if cache_conv is not None else None, cache_len)
            if nk is not None: nk_list.append(nk); nv_list.append(nv); nc_list.append(nc)
            if (idx + 1) in self.sc_ctc_layers:
                logits_i = self.ctc_head(self.final_norm(x)).float()
                x = x + self.sc_backproj(torch.softmax(logits_i, dim=-1).to(x.dtype))
                if return_inter: inter_logp.append(F.log_softmax(logits_i, dim=-1))
        log_probs = F.log_softmax(self.ctc_head(self.final_norm(x)).float(), dim=-1)
        if cache_k is not None:
            if has_stem_cache and cache_len is not None:
                return log_probs, torch.stack(nk_list), torch.stack(nv_list), torch.stack(nc_list), (cache_len.to(torch.float32) + float(x.shape[1])).clamp_max(float(self.config.left_context_frames)), ns1, ns2, ns3
            return log_probs, torch.stack(nk_list), torch.stack(nv_list), torch.stack(nc_list)
        return (log_probs, inter_logp) if return_inter else log_probs
