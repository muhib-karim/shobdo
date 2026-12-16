"""Shobdo Rank v1.0 Cross-Encoder architecture (lazy PyTorch import, zero top-level heavy deps).

License: Apache-2.0
"""

from __future__ import annotations

import math
from typing import Any

from shobdo_rank.config import RankConfig

_RANK_NET_CLS: type | None = None


def sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid mapping logits to [0.0, 1.0]."""
    xf = float(x)
    if not math.isfinite(xf):
        raise ValueError(f"Non-finite logit passed to sigmoid: {x!r}")
    if xf >= 0.0:
        z = math.exp(-xf)
        return 1.0 / (1.0 + z)
    z = math.exp(xf)
    return z / (1.0 + z)


def get_rank_net_cls() -> type:
    """Lazily construct and cache `ShobdoRankNet(nn.Module)`."""
    global _RANK_NET_CLS
    if _RANK_NET_CLS is not None:
        return _RANK_NET_CLS
    import torch
    from torch import nn
    import torch.nn.functional as F

    class _RankSelfAttention(nn.Module):
        def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.scale = float(self.head_dim) ** -0.5
            self.q_proj = nn.Linear(d_model, d_model, bias=True)
            self.k_proj = nn.Linear(d_model, d_model, bias=True)
            self.v_proj = nn.Linear(d_model, d_model, bias=True)
            self.o_proj = nn.Linear(d_model, d_model, bias=True)
            self.attn_drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
            b, l, d = x.shape
            q = self.q_proj(x).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
            probs = self.attn_drop(torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias, dim=-1))
            ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, l, d)
            return self.o_proj(ctx)

    class _RankEncoderBlock(nn.Module):
        def __init__(self, cfg: RankConfig) -> None:
            super().__init__()
            d = cfg.d_model
            self.attn_norm = nn.LayerNorm(d, eps=cfg.norm_eps)
            self.attn = _RankSelfAttention(d, cfg.n_heads, cfg.dropout)
            self.ffn_norm = nn.LayerNorm(d, eps=cfg.norm_eps)
            self.ff1 = nn.Linear(d, cfg.d_ff, bias=True)
            self.ff2 = nn.Linear(cfg.d_ff, d, bias=True)
            self.drop = nn.Dropout(cfg.dropout)
            rs = (2.0 * cfg.num_layers) ** -0.5
            self.attn.o_proj.weight.data.mul_(rs)
            self.ff2.weight.data.mul_(rs)

        def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
            x = x + self.drop(self.attn(self.attn_norm(x), attn_bias))
            return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.ffn_norm(x))))))

    class ShobdoRankNet(nn.Module):
        """4-layer Pre-LN Transformer Cross-Encoder returning `(score, cls_repr)`."""

        def __init__(self, config: RankConfig = RankConfig()) -> None:
            super().__init__()
            self.config = config
            d = config.d_model
            self.byte_emb = nn.Embedding(config.byte_vocab, d, padding_idx=config.pad_id)
            self.ngram_emb = nn.Embedding(config.ngram_buckets, config.ngram_emb_dim)
            self.ngram_proj = (
                nn.Linear(config.ngram_emb_dim, d, bias=False)
                if config.ngram_emb_dim != d
                else nn.Identity()
            )
            self.seg_emb = nn.Embedding(config.type_vocab, d)
            self.pos_emb = nn.Embedding(config.max_len, d)
            self.emb_norm = nn.LayerNorm(d, eps=config.norm_eps)
            self.emb_drop = nn.Dropout(config.dropout)
            self.layers = nn.ModuleList([_RankEncoderBlock(config) for _ in range(config.num_layers)])
            self.cls_norm = nn.LayerNorm(d, eps=config.norm_eps)
            self.score_head = nn.Sequential(
                nn.Linear(d, config.head_hidden, bias=True),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.head_hidden, 1, bias=True),
            )

        def forward(
            self,
            byte_ids: torch.Tensor,
            ngram_ids: torch.Tensor,
            segment_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if attention_mask is None:
                attention_mask = (byte_ids != self.config.pad_id).long()
            pos_ids = (
                torch.arange(byte_ids.shape[1], device=byte_ids.device, dtype=torch.long)
                .clamp(max=self.config.max_len - 1)
                .unsqueeze(0)
            )
            mf = attention_mask.float()
            x = (
                self.byte_emb(byte_ids)
                + self.ngram_proj(self.ngram_emb(ngram_ids))
                + self.seg_emb(segment_ids)
                + self.pos_emb(pos_ids)
            )
            x = self.emb_drop(self.emb_norm(x)) * mf.unsqueeze(-1)
            attn_bias = ((1.0 - mf) * -10000.0).unsqueeze(1).unsqueeze(1)
            for layer in self.layers:
                x = layer(x, attn_bias)
            cls_repr = self.cls_norm(x[:, 0, :]).float()
            score = self.score_head(cls_repr).squeeze(-1).float()
            return score, cls_repr

    _RANK_NET_CLS = ShobdoRankNet
    return _RANK_NET_CLS


def build_rank_model(config: RankConfig | None = None) -> Any:
    """Instantiate a `ShobdoRankNet` with lazy PyTorch import."""
    return get_rank_net_cls()(config or RankConfig())


def count_parameters(model: Any) -> int:
    """Return exact trainable+non-trainable parameter count of a PyTorch module."""
    return int(sum(int(p.numel()) for p in model.parameters()))


def __getattr__(name: str) -> Any:
    if name == "ShobdoRankNet":
        cls = get_rank_net_cls()
        globals()[name] = cls
        return cls
    raise AttributeError(f"module 'shobdo_rank.model' has no attribute {name!r}")


__all__ = [
    "ShobdoRankNet",
    "build_rank_model",
    "count_parameters",
    "get_rank_net_cls",
    "sigmoid",
]
