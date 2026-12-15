"""Configuration and parameter/size budgets for Shobdo Embed v1.0.

License: Apache-2.0
Zero top-level heavy dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

MAX_EMBED_ONNX_BYTES = 15_000_000  # Strictly < 15 MB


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
        if self.vocab_size < 512:
            raise ValueError(f"vocab_size must be >= 512, got {self.vocab_size!r}")
        if self.d_model < 64:
            raise ValueError(f"d_model must be >= 64, got {self.d_model!r}")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers!r}")
        if self.n_heads < 1 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.d_ff < self.d_model:
            raise ValueError(f"d_ff ({self.d_ff}) must be >= d_model ({self.d_model})")
        if self.max_seq_len < 16:
            raise ValueError(f"max_seq_len must be >= 16, got {self.max_seq_len!r}")
        if self.emb_dim < 32 or self.emb_dim > self.d_model:
            raise ValueError(f"emb_dim ({self.emb_dim}) must lie in [32, {self.d_model}]")
        if not self.mrl_dims:
            raise ValueError("mrl_dims must be non-empty")
        dims = tuple(int(d) for d in self.mrl_dims)
        if dims != self.mrl_dims:
            object.__setattr__(self, "mrl_dims", dims)
        if any(d <= 0 or d > self.d_model for d in dims):
            raise ValueError(f"All mrl_dims must lie in [1, {self.d_model}], got {dims!r}")
        if len(set(dims)) != len(dims) or list(dims) != sorted(dims):
            raise ValueError(f"mrl_dims must be strictly increasing unique ints, got {dims!r}")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {self.dropout!r}")
        if self.char_ngram_min < 2 or self.char_ngram_max < self.char_ngram_min:
            raise ValueError("Invalid char n-gram bounds")
        if self.reserved_tokens < 4 or self.reserved_tokens >= 256:
            raise ValueError(f"reserved_tokens must lie in [4, 255], got {self.reserved_tokens!r}")
        if self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be positive, got {self.norm_eps!r}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["mrl_dims"] = list(self.mrl_dims)
        out["head_dim"] = self.head_dim
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EmbedConfig:
        valid = {
            "vocab_size",
            "d_model",
            "n_layers",
            "n_heads",
            "d_ff",
            "max_seq_len",
            "mrl_dims",
            "emb_dim",
            "dropout",
            "char_ngram_min",
            "char_ngram_max",
            "pad_id",
            "bos_id",
            "eos_id",
            "unk_id",
            "reserved_tokens",
            "norm_eps",
        }
        kwargs: dict[str, Any] = {}
        for key in valid:
            if key in data:
                kwargs[key] = tuple(int(v) for v in data[key]) if key == "mrl_dims" else data[key]
        return cls(**kwargs)


def estimate_embed_param_count(config: EmbedConfig | None = None) -> int:
    """Exact analytical parameter count matching PyTorch ShobdoEmbedNet(config)."""
    c = config or EmbedConfig()
    d = c.d_model
    e = c.emb_dim
    ff = c.d_ff
    emb_proj = (e * d) if e != d else 0
    stem = (c.vocab_size * e) + emb_proj + (c.max_seq_len * d) + d
    per_layer = (4 * d * d + 2 * d * ff) + (3 * d + ff)
    pool_and_mrl = d + (d * d + d) + d + (2 * d * d + d)
    return int(stem + c.n_layers * per_layer + pool_and_mrl)


def estimate_embed_int8_bytes(config: EmbedConfig | None = None, *, overhead_bytes: int = 240_000) -> int:
    """Conservative dynamic MatMul-INT8 ONNX file size estimate for ShobdoEmbedNet."""
    c = config or EmbedConfig()
    d = c.d_model
    e = c.emb_dim
    ff = c.d_ff
    emb_proj = (e * d) if e != d else 0
    int8_params = emb_proj + c.n_layers * (4 * d * d + 2 * d * ff) + (d * d)
    fp32_params = (
        (c.vocab_size * e)
        + (c.max_seq_len * d)
        + d
        + c.n_layers * (3 * d + ff)
        + d
        + d
        + d
        + (2 * d * d + d)
    )
    return int(int8_params + 4 * fp32_params + overhead_bytes)


__all__ = [
    "EmbedConfig",
    "MAX_EMBED_ONNX_BYTES",
    "estimate_embed_int8_bytes",
    "estimate_embed_param_count",
]
