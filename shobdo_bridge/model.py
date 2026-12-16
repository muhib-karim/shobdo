"""Tri-Modal Audio + Document/Scene Vision + Text Encoders for Shobdo Bridge v1.0.

License: Apache-2.0
Zero top-level heavy imports (`torch` is imported lazily inside `build_bridge_models()`).
"""

from __future__ import annotations

from typing import Any

from shobdo_bridge.config import BridgeConfig

_BRIDGE_CLSS: tuple[type, type, type] | None = None


def _get_bridge_classes() -> tuple[type, type, type]:
    global _BRIDGE_CLSS
    if _BRIDGE_CLSS is not None:
        return _BRIDGE_CLSS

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

    class _AudioBlock(nn.Module):
        def __init__(self, c: int, se: int, dilation: int, drop: float) -> None:
            super().__init__()
            self.pw1 = nn.Linear(c, c, bias=True)
            self.dw_conv = nn.Conv1d(c, c, kernel_size=3, padding=dilation, dilation=dilation, groups=c, bias=True)
            self.norm_dw = _RMSNorm(c)
            self.pw2 = nn.Linear(c, c, bias=True)
            self.se1 = nn.Linear(c, se, bias=True)
            self.se2 = nn.Linear(se, c, bias=True)
            self.norm_out = _RMSNorm(c)
            self.drop = nn.Dropout(drop)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.pw1(x))
            h = F.silu(self.norm_dw(self.dw_conv(h.transpose(1, 2)).transpose(1, 2)))
            h = self.drop(self.pw2(h))
            s = torch.sigmoid(self.se2(F.silu(self.se1(h.mean(dim=1)))))
            return self.norm_out(x + h * s.unsqueeze(1))

    class BridgeAudioEncoder(nn.Module):
        """Maps `[B, T, 40]` log-mel -> `[B, 384]` L2-normalized Platonic embedding."""

        def __init__(self, cfg: BridgeConfig = BridgeConfig()) -> None:
            super().__init__()
            self.config = cfg
            ca, se, d = cfg.audio_channels, cfg.audio_se_bottleneck, cfg.embed_dim
            self.stem_conv = nn.Conv1d(cfg.n_mels, ca, kernel_size=5, padding=2, bias=True)
            self.stem_norm = _RMSNorm(ca)
            self.blocks = nn.ModuleList([_AudioBlock(ca, se, dil, cfg.dropout) for dil in cfg.audio_dilations])
            self.mfa_proj = nn.Linear(len(cfg.audio_dilations) * ca, 2 * ca, bias=True)
            self.mfa_norm = _RMSNorm(2 * ca)
            self.asp_att1 = nn.Linear(2 * ca, 2 * se, bias=True)
            self.asp_att2 = nn.Linear(2 * se, 2 * ca, bias=True)
            self.pool_norm = _RMSNorm(4 * ca)
            self.emb_proj = nn.Linear(4 * ca, d, bias=False)
            self.emb_norm = _RMSNorm(d)

        def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
            x = F.silu(self.stem_norm(self.stem_conv(log_mel.transpose(1, 2)).transpose(1, 2)))
            feats = []
            for blk in self.blocks:
                x = blk(x)
                feats.append(x)
            mfa = F.silu(self.mfa_norm(self.mfa_proj(torch.cat(feats, dim=-1))))
            w = torch.softmax(self.asp_att2(torch.tanh(self.asp_att1(mfa))), dim=1)
            mu = torch.sum(w * mfa, dim=1)
            std = torch.sqrt(torch.sum(w * (mfa - mu.unsqueeze(1)).pow(2), dim=1).clamp_min(1e-6))
            emb = self.emb_norm(self.emb_proj(self.pool_norm(torch.cat((mu, std), dim=-1))))
            return F.normalize(emb.float(), p=2, dim=-1, eps=1e-6)

    class _VisionBlock(nn.Module):
        def __init__(self, c: int, drop: float) -> None:
            super().__init__()
            self.dw_conv = nn.Conv1d(c, c, kernel_size=5, padding=2, groups=c, bias=True)
            self.norm1 = _RMSNorm(c)
            self.ff1 = nn.Linear(c, 2 * c, bias=True)
            self.ff2 = nn.Linear(2 * c, c, bias=True)
            self.norm2 = _RMSNorm(c)
            self.drop = nn.Dropout(drop)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.dw_conv(x.transpose(1, 2)).transpose(1, 2)
            x = self.norm1(x + self.drop(h))
            ff = self.ff2(self.drop(F.gelu(self.ff1(x))))
            return self.norm2(x + self.drop(ff))

    class BridgeVisionEncoder(nn.Module):
        """Maps `[B, 1, 48, W]` grayscale doc/scene line -> `[B, 384]` L2-normalized Platonic embedding."""

        def __init__(self, cfg: BridgeConfig = BridgeConfig()) -> None:
            super().__init__()
            self.config = cfg
            c1, c2, c3 = cfg.vision_channels
            d = cfg.embed_dim
            self.c1 = nn.Conv2d(1, c1, kernel_size=3, stride=2, padding=1, bias=True)
            self.n1 = _RMSNorm(c1)
            self.c2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=True)
            self.n2 = _RMSNorm(c2)
            self.c3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=True)
            self.n3 = _RMSNorm(c3)
            self.blocks = nn.ModuleList([_VisionBlock(c3, cfg.dropout) for _ in range(cfg.vision_layers)])
            self.att1 = nn.Linear(c3, c3 // 2, bias=True)
            self.att2 = nn.Linear(c3 // 2, c3, bias=True)
            self.pool_norm = _RMSNorm(2 * c3)
            self.emb_proj = nn.Linear(2 * c3, d, bias=False)
            self.emb_norm = _RMSNorm(d)

        def _conv_norm(self, conv: nn.Conv2d, norm: _RMSNorm, x: torch.Tensor) -> torch.Tensor:
            y = conv(x).permute(0, 2, 3, 1)
            return F.gelu(norm(y)).permute(0, 3, 1, 2)

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            h = self._conv_norm(self.c1, self.n1, image)
            h = self._conv_norm(self.c2, self.n2, h)
            h = self._conv_norm(self.c3, self.n3, h)  # [B, c3, 6, W/8]
            seq = h.mean(dim=2).transpose(1, 2)  # [B, W/8, c3]
            for blk in self.blocks:
                seq = blk(seq)
            w = torch.softmax(self.att2(torch.tanh(self.att1(seq))), dim=1)
            mu = torch.sum(w * seq, dim=1)
            mx = seq.max(dim=1).values
            emb = self.emb_norm(self.emb_proj(self.pool_norm(torch.cat((mu, mx), dim=-1))))
            return F.normalize(emb.float(), p=2, dim=-1, eps=1e-6)

    class _TextBlock(nn.Module):
        def __init__(self, dt: int, ft: int, drop: float) -> None:
            super().__init__()
            self.dw_conv = nn.Conv1d(dt, dt, kernel_size=3, padding=1, groups=dt, bias=True)
            self.norm1 = _RMSNorm(dt)
            self.gate = nn.Linear(dt, dt, bias=True)
            self.ff1 = nn.Linear(dt, ft, bias=True)
            self.ff2 = nn.Linear(ft, dt, bias=True)
            self.norm2 = _RMSNorm(dt)
            self.drop = nn.Dropout(drop)

        def forward(self, x: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
            h = self.dw_conv((x * mask_f).transpose(1, 2)).transpose(1, 2)
            x = self.norm1(x + self.drop(h * torch.sigmoid(self.gate(x))))
            ff = self.ff2(self.drop(F.gelu(self.ff1(x))))
            return self.norm2(x + self.drop(ff)) * mask_f

    class BridgeTextEncoder(nn.Module):
        """Maps `(input_ids, ngram_ids, attention_mask)` -> `[B, 384]` L2-normalized Platonic embedding."""

        def __init__(self, cfg: BridgeConfig = BridgeConfig()) -> None:
            super().__init__()
            self.config = cfg
            dt, de, ft, d = cfg.text_d_model, cfg.text_emb_dim, cfg.text_d_ff, cfg.embed_dim
            self.byte_emb = nn.Embedding(cfg.byte_vocab_size, dt)
            self.ng_emb = nn.Embedding(cfg.ngram_buckets, de)
            self.ng_proj = nn.Linear(de, dt, bias=True)
            self.in_norm = _RMSNorm(dt)
            self.blocks = nn.ModuleList([_TextBlock(dt, ft, cfg.dropout) for _ in range(cfg.text_layers)])
            self.att1 = nn.Linear(dt, dt // 2, bias=True)
            self.att2 = nn.Linear(dt // 2, dt, bias=True)
            self.pool_norm = _RMSNorm(2 * dt)
            self.emb_proj = nn.Linear(2 * dt, d, bias=False)
            self.emb_norm = _RMSNorm(d)

        def forward(
            self,
            input_ids: torch.Tensor,
            ngram_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            mask_f = attention_mask.float().unsqueeze(-1)
            x = self.in_norm(self.byte_emb(input_ids) + self.ng_proj(self.ng_emb(ngram_ids))) * mask_f
            for blk in self.blocks:
                x = blk(x, mask_f)
            raw_att = self.att2(torch.tanh(self.att1(x))) + (1.0 - mask_f) * (-1e4)
            w = torch.softmax(raw_att, dim=1)
            att_p = torch.sum(w * x, dim=1)
            mean_p = torch.sum(x, dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            emb = self.emb_norm(self.emb_proj(self.pool_norm(torch.cat((att_p, mean_p), dim=-1))))
            return F.normalize(emb.float(), p=2, dim=-1, eps=1e-6)

    _BRIDGE_CLSS = (BridgeAudioEncoder, BridgeVisionEncoder, BridgeTextEncoder)
    return _BRIDGE_CLSS


def build_bridge_models(config: BridgeConfig | None = None) -> dict[str, Any]:
    cfg = config or BridgeConfig()
    a_cls, v_cls, t_cls = _get_bridge_classes()
    return {"audio": a_cls(cfg), "vision": v_cls(cfg), "text": t_cls(cfg)}


def count_parameters(model: Any) -> int:
    return int(sum(int(p.numel()) for p in model.parameters()))
