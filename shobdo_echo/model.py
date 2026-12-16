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
    if _ECHO_NET_CLS is not None: return _ECHO_NET_CLS
    import torch
    from torch import nn
    import torch.nn.functional as F

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__(); self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight

    class _SETDNNBlock(nn.Module):
        def __init__(self, cfg: EchoConfig, dilation: int) -> None:
            super().__init__(); c, se = cfg.channels, cfg.se_bottleneck
            self.pw1, self.dw_conv, self.norm_dw, self.pw2 = nn.Linear(c, c), nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation, groups=c), _RMSNorm(c), nn.Linear(c, c)
            self.se1, self.se2, self.norm_out, self.drop = nn.Linear(c, se), nn.Linear(se, c), _RMSNorm(c), nn.Dropout(cfg.dropout)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.drop(self.pw2(F.silu(self.norm_dw(self.dw_conv(F.silu(self.pw1(x)).transpose(1, 2)).transpose(1, 2)))))
            return self.norm_out(x + h * torch.sigmoid(self.se2(F.silu(self.se1(h.mean(dim=1))))).unsqueeze(1))

    class ShobdoEchoNet(nn.Module):
        """ECAPA-TDNN-Lite extracting Matryoshka L2-normalized speaker embeddings (`64/128/192-d`)."""
        def __init__(self, config: EchoConfig = EchoConfig()) -> None:
            super().__init__(); self.config = config; c, se, d = config.channels, config.se_bottleneck, config.d_model
            self.stem_conv, self.stem_norm = nn.Conv1d(config.n_mels, c, 5, padding=2), _RMSNorm(c)
            self.blocks = nn.ModuleList([_SETDNNBlock(config, dil) for dil in config.dilations])
            self.mfa_proj, self.mfa_norm = nn.Linear(config.agg_channels, 2 * d), _RMSNorm(2 * d)
            self.asp_att1, self.asp_att2, self.pool_norm = nn.Linear(2 * d, 2 * se), nn.Linear(2 * se, 2 * d), _RMSNorm(4 * d)
            self.emb_proj, self.emb_norm = nn.Linear(4 * d, d, bias=False), _RMSNorm(d)
        def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
            """Map `[B, T, n_mels]` normalized log-mel -> `[B, d_model]` L2-normalized embedding."""
            x, feats = F.silu(self.stem_norm(self.stem_conv(log_mel.transpose(1, 2)).transpose(1, 2))), []
            for blk in self.blocks: x = blk(x); feats.append(x)
            mfa = F.silu(self.mfa_norm(self.mfa_proj(torch.cat(feats, dim=-1))))
            w = torch.softmax(self.asp_att2(torch.tanh(self.asp_att1(mfa))), dim=1)
            mu = torch.sum(w * mfa, dim=1)
            std = torch.sqrt(torch.sum(w * (mfa - mu.unsqueeze(1)).pow(2), dim=1).clamp_min(1e-6))
            return F.normalize(self.emb_norm(self.emb_proj(self.pool_norm(torch.cat((mu, std), dim=-1)))).float(), p=2, dim=-1, eps=1e-6)

    _ECHO_NET_CLS = ShobdoEchoNet
    return _ECHO_NET_CLS

def build_echo_model(config: EchoConfig | None = None) -> Any: return _get_echo_net_cls()(config or EchoConfig())
def count_parameters(model: Any) -> int: return int(sum(int(p.numel()) for p in model.parameters()))
