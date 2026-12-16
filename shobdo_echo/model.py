"""ECAPA-TDNN-Lite Speaker Verification & Diarization Backbone (`ShobdoEchoNet`).

License: Apache-2.0
Zero top-level heavy imports (`torch` imported lazily in `_get_echo_net_cls()`).
"""

from __future__ import annotations

from typing import Any

from shobdo_echo.config import EchoConfig

_ECHO_NET_CLS: type | None = None


def _get_echo_net_cls() -> type:
    global _ECHO_NET_CLS
    if _ECHO_NET_CLS is not None:
        return _ECHO_NET_CLS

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

    class _SETDNNBlock(nn.Module):
        def __init__(self, cfg: EchoConfig, dilation: int) -> None:
            super().__init__()
            c, se = cfg.channels, cfg.se_bottleneck
            self.pw1 = nn.Linear(c, c, bias=True)
            self.dw_conv = nn.Conv1d(c, c, kernel_size=3, padding=dilation, dilation=dilation, groups=c, bias=True)
            self.norm_dw = _RMSNorm(c)
            self.pw2 = nn.Linear(c, c, bias=True)
            self.se1 = nn.Linear(c, se, bias=True)
            self.se2 = nn.Linear(se, c, bias=True)
            self.norm_out = _RMSNorm(c)
            self.drop = nn.Dropout(cfg.dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.pw1(x))
            h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
            h = F.silu(self.norm_dw(h))
            h = self.drop(self.pw2(h))
            s = torch.sigmoid(self.se2(F.silu(self.se1(h.mean(dim=1)))))
            return self.norm_out(x + h * s.unsqueeze(1))

    class ShobdoEchoNet(nn.Module):
        """ECAPA-TDNN-Lite extracting Matryoshka L2-normalized speaker embeddings (`64/128/192-d`)."""

        def __init__(self, config: EchoConfig = EchoConfig()) -> None:
            super().__init__()
            self.config = config
            c, se, d = config.channels, config.se_bottleneck, config.d_model
            self.stem_conv = nn.Conv1d(config.n_mels, c, kernel_size=5, padding=2, bias=True)
            self.stem_norm = _RMSNorm(c)
            self.blocks = nn.ModuleList([_SETDNNBlock(config, dil) for dil in config.dilations])
            self.mfa_proj = nn.Linear(config.agg_channels, 2 * d, bias=True)
            self.mfa_norm = _RMSNorm(2 * d)
            self.asp_att1 = nn.Linear(2 * d, 2 * se, bias=True)
            self.asp_att2 = nn.Linear(2 * se, 2 * d, bias=True)
            self.pool_norm = _RMSNorm(4 * d)
            # Protected FP32 head for zero quantization angle drift
            self.emb_proj = nn.Linear(4 * d, d, bias=False)
            self.emb_norm = _RMSNorm(d)

        def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
            """Map `[B, T, n_mels]` normalized log-mel -> `[B, d_model]` L2-normalized embedding."""
            x = F.silu(self.stem_norm(self.stem_conv(log_mel.transpose(1, 2)).transpose(1, 2)))
            feats = []
            for blk in self.blocks:
                x = blk(x)
                feats.append(x)
            mfa = F.silu(self.mfa_norm(self.mfa_proj(torch.cat(feats, dim=-1))))
            att_logits = self.asp_att2(torch.tanh(self.asp_att1(mfa)))
            w = torch.softmax(att_logits, dim=1)
            mu = torch.sum(w * mfa, dim=1)
            var = torch.sum(w * (mfa - mu.unsqueeze(1)).pow(2), dim=1).clamp_min(1e-6)
            std = torch.sqrt(var)
            pooled = self.pool_norm(torch.cat((mu, std), dim=-1))
            emb = self.emb_norm(self.emb_proj(pooled))
            return F.normalize(emb.float(), p=2, dim=-1, eps=1e-6)

    _ECHO_NET_CLS = ShobdoEchoNet
    return _ECHO_NET_CLS


def build_echo_model(config: EchoConfig | None = None) -> Any:
    cfg = config or EchoConfig()
    return _get_echo_net_cls()(cfg)


def count_parameters(model: Any) -> int:
    return int(sum(int(p.numel()) for p in model.parameters()))
