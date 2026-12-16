"""Configuration and parameter/size budgets for Shobdo Embed v1.0.

License: Apache-2.0
Zero top-level heavy dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

MAX_EMBED_ONNX_BYTES = 15_000_000

@dataclass(frozen=True)
class EmbedConfig:
    """Immutable architecture and tokenizer configuration for Shobdo Embed v1.0."""
    vocab_size: int = 8192
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 1024
    max_seq_len: int = 256
    mrl_dims: tuple[int, ...] = (64, 128, 256, 384)
    emb_dim: int = 128
    dropout: float = 0.05
    char_ngram_min: int = 2
    char_ngram_max: int = 4
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    reserved_tokens: int = 16
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.vocab_size < 512 or self.d_model < 64 or self.n_layers < 1: raise ValueError("Invalid EmbedConfig core dimensions")
        if self.n_heads < 1 or self.d_model % self.n_heads != 0: raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.d_ff < self.d_model: raise ValueError(f"d_ff ({self.d_ff}) must be >= d_model ({self.d_model})")
        if self.max_seq_len < 16 or not (32 <= self.emb_dim <= self.d_model): raise ValueError("Invalid max_seq_len or emb_dim")
        if not self.mrl_dims: raise ValueError("mrl_dims must be non-empty")
        dims = tuple(int(d) for d in self.mrl_dims)
        if dims != self.mrl_dims: object.__setattr__(self, "mrl_dims", dims)
        if any(d <= 0 or d > self.d_model for d in dims) or len(set(dims)) != len(dims) or list(dims) != sorted(dims):
            raise ValueError(f"Invalid mrl_dims={dims!r} for d_model={self.d_model}")
        if not (0.0 <= float(self.dropout) < 1.0) or self.char_ngram_min < 2 or self.char_ngram_max < self.char_ngram_min or not (4 <= self.reserved_tokens <= 255) or self.norm_eps <= 0.0:
            raise ValueError("Invalid EmbedConfig bounds")

    @property
    def head_dim(self) -> int: return self.d_model // self.n_heads
    def to_dict(self) -> dict[str, Any]: return {**asdict(self), "mrl_dims": list(self.mrl_dims), "head_dim": self.head_dim}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EmbedConfig:
        valid = ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "max_seq_len", "mrl_dims", "emb_dim", "dropout", "char_ngram_min", "char_ngram_max", "pad_id", "bos_id", "eos_id", "unk_id", "reserved_tokens", "norm_eps")
        return cls(**{k: (tuple(int(v) for v in data[k]) if k == "mrl_dims" else data[k]) for k in valid if k in data})

def estimate_embed_param_count(config: EmbedConfig | None = None) -> int:
    """Exact analytical parameter count matching PyTorch ShobdoEmbedNet(config)."""
    c = config or EmbedConfig(); d, e, ff = c.d_model, c.emb_dim, c.d_ff
    stem = (c.vocab_size * e) + ((e * d) if e != d else 0) + (c.max_seq_len * d) + d
    return int(stem + c.n_layers * (4 * d * d + 2 * d * ff + 3 * d + ff) + (d + d * d + d + d + 2 * d * d + d))

def estimate_embed_int8_bytes(config: EmbedConfig | None = None, *, overhead_bytes: int = 240_000) -> int:
    """Conservative dynamic MatMul-INT8 ONNX file size estimate for ShobdoEmbedNet."""
    c = config or EmbedConfig(); d, e, ff = c.d_model, c.emb_dim, c.d_ff
    int8_p = ((e * d) if e != d else 0) + c.n_layers * (4 * d * d + 2 * d * ff) + (d * d)
    fp32_p = (c.vocab_size * e) + (c.max_seq_len * d) + d + c.n_layers * (3 * d + ff) + 3 * d + (2 * d * d + d)
    return int(int8_p + 4 * fp32_p + overhead_bytes)

__all__ = ["EmbedConfig", "MAX_EMBED_ONNX_BYTES", "estimate_embed_int8_bytes", "estimate_embed_param_count"]
