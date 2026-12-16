"""Lazy PyTorch ShobdoVibeNet multi-head Transformer (~1.78M params) for Shobdo Vibe v1.0.

License: Apache-2.0.
Zero top-level heavy dependencies (`torch` is imported lazily inside `get_vibe_net_cls()`).
"""

from __future__ import annotations

import math
from typing import Any

from shobdo_vibe.config import VibeConfig

_VIBE_NET_CLS: type | None = None


def get_vibe_net_cls() -> type:
    """Lazily define and cache the PyTorch `ShobdoVibeNet` module."""
    global _VIBE_NET_CLS
    if _VIBE_NET_CLS is not None:
        return _VIBE_NET_CLS

    import torch
    from torch import nn
    import torch.nn.functional as F

    class _VibeSelfAttention(nn.Module):
        """Multi-head scaled dot-product self-attention with explicit linear MatMul projections."""

        def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.n_heads = int(n_heads)
            self.d_head = self.d_model // self.n_heads
            self.scale = 1.0 / math.sqrt(float(self.d_head))
            self.q_proj = nn.Linear(self.d_model, self.d_model, bias=True)
            self.k_proj = nn.Linear(self.d_model, self.d_model, bias=True)
            self.v_proj = nn.Linear(self.d_model, self.d_model, bias=True)
            self.o_proj = nn.Linear(self.d_model, self.d_model, bias=True)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            b, l, _ = x.shape
            q = self.q_proj(x).reshape(b, l, self.n_heads, self.d_head).transpose(1, 2)
            k = self.k_proj(x).reshape(b, l, self.n_heads, self.d_head).transpose(1, 2)
            v = self.v_proj(x).reshape(b, l, self.n_heads, self.d_head).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            scores = scores + (1.0 - attn_mask[:, None, None, :]) * (-1e4)
            probs = self.drop(torch.softmax(scores, dim=-1))
            ctx = torch.matmul(probs, v).transpose(1, 2).reshape(b, l, self.d_model)
            return self.o_proj(ctx)

    class _VibeEncoderLayer(nn.Module):
        """Pre-LN Transformer Encoder block with GELU FFN and residual scaling."""

        def __init__(self, cfg: VibeConfig) -> None:
            super().__init__()
            d = cfg.d_model
            self.norm1 = nn.LayerNorm(d)
            self.attn = _VibeSelfAttention(d, cfg.n_heads, cfg.dropout)
            self.norm2 = nn.LayerNorm(d)
            self.ff1 = nn.Linear(d, cfg.d_ff, bias=True)
            self.ff2 = nn.Linear(cfg.d_ff, d, bias=True)
            self.drop = nn.Dropout(cfg.dropout)
            res_scale = (2.0 * float(cfg.num_layers)) ** -0.5
            self.attn.o_proj.weight.data.mul_(res_scale)
            self.ff2.weight.data.mul_(res_scale)

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            x = x + self.drop(self.attn(self.norm1(x), attn_mask))
            ff_out = self.ff2(self.drop(F.gelu(self.ff1(self.norm2(x)), approximate="tanh")))
            return (x + self.drop(ff_out)) * attn_mask.unsqueeze(-1)

    class ShobdoVibeNet(nn.Module):
        """Compact 4-layer byte+ngram Transformer for BN/Banglish sentiment, emotion, register & urgency."""

        def __init__(self, config: VibeConfig | None = None) -> None:
            super().__init__()
            cfg = config or VibeConfig()
            self.config = cfg
            d = cfg.d_model
            self.byte_emb = nn.Embedding(cfg.byte_vocab, d, padding_idx=0)
            self.ngram_emb = nn.Embedding(cfg.ngram_buckets, cfg.ngram_dim, padding_idx=0)
            self.ngram_proj = nn.Linear(cfg.ngram_dim, d, bias=True)
            self.pos_emb = nn.Parameter(torch.zeros(1, cfg.max_len, d))
            nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
            self.in_norm = nn.LayerNorm(d)
            self.in_drop = nn.Dropout(cfg.dropout)
            self.layers = nn.ModuleList([_VibeEncoderLayer(cfg) for _ in range(cfg.num_layers)])
            self.attn_pool_score = nn.Linear(d, 1, bias=True)
            self.pool_proj = nn.Linear(d, d, bias=True)
            self.out_norm = nn.LayerNorm(d)
            self.sentiment_head = nn.Linear(d, cfg.n_sentiment, bias=True)
            self.emotion_head = nn.Linear(d, cfg.n_emotion, bias=True)
            self.register_head = nn.Linear(d, cfg.n_register, bias=True)
            self.urgency_head = nn.Linear(d, 1, bias=True)

        def forward(
            self,
            byte_ids: torch.Tensor,
            ngram_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            mask = attention_mask.float()
            seq_len = byte_ids.shape[1]
            emb = (
                self.byte_emb(byte_ids)
                + self.ngram_proj(self.ngram_emb(ngram_ids))
                + self.pos_emb[:, :seq_len, :]
            )
            x = self.in_drop(self.in_norm(emb)) * mask.unsqueeze(-1)
            for layer in self.layers:
                x = layer(x, mask)

            pool_logits = self.attn_pool_score(x).squeeze(-1) + (1.0 - mask) * (-1e4)
            pool_weights = torch.softmax(pool_logits, dim=-1)
            attn_pooled = (x * pool_weights.unsqueeze(-1)).sum(dim=1)
            mean_pooled = (x * mask.unsqueeze(-1)).sum(dim=1) / torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
            pooled = self.out_norm(self.pool_proj(0.5 * (attn_pooled + mean_pooled)))

            return (
                self.sentiment_head(pooled).float(),
                self.emotion_head(pooled).float(),
                self.register_head(pooled).float(),
                self.urgency_head(pooled).float(),
                pooled.float(),
            )

    _VIBE_NET_CLS = ShobdoVibeNet
    return _VIBE_NET_CLS


def build_vibe_model(config: VibeConfig | None = None) -> Any:
    """Instantiate `ShobdoVibeNet` on CPU with optional custom `VibeConfig`."""
    return get_vibe_net_cls()(config or VibeConfig())


def count_parameters(model: Any) -> int:
    """Count total parameters of a PyTorch model."""
    return int(sum(int(p.numel()) for p in model.parameters()))


def __getattr__(name: str) -> Any:
    if name == "ShobdoVibeNet":
        cls = get_vibe_net_cls()
        globals()[name] = cls
        return cls
    raise AttributeError(f"module 'shobdo_vibe.model' has no attribute {name!r}")


__all__ = [
    "ShobdoVibeNet",
    "build_vibe_model",
    "count_parameters",
    "get_vibe_net_cls",
]
