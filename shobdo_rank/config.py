"""Configuration, deterministic UTF-8 pair encoding, and size budgets for Shobdo Rank v1.0.

License: Apache-2.0
Zero top-level heavy dependencies (pure Python stdlib only).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any
import unicodedata

MAX_RANK_ONNX_BYTES = 6_000_000
MAX_RANK_PARITY_ERR = 1e-4

PAD_ID = 0
CLS_ID = 1
SEP_ID = 2
UNK_ID = 3

FNV1A_OFFSET_BASIS = 2166136261
FNV1A_PRIME = 16777619


@dataclass(frozen=True)
class RankConfig:
    """Immutable architecture and byte+ngram encoder configuration for Shobdo Rank v1.0."""

    max_len: int = 256
    byte_vocab: int = 260
    ngram_buckets: int = 8192
    ngram_emb_dim: int = 48
    type_vocab: int = 2
    d_model: int = 256
    n_heads: int = 4
    num_layers: int = 4
    d_ff: int = 768
    dropout: float = 0.1
    head_hidden: int = 128
    pad_id: int = PAD_ID
    cls_id: int = CLS_ID
    sep_id: int = SEP_ID
    unk_id: int = UNK_ID
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.max_len < 8 or self.byte_vocab < 260 or self.ngram_buckets < 64 or self.type_vocab < 2:
            raise ValueError("Invalid RankConfig vocabulary or sequence bounds")
        if self.d_model < 32 or self.n_heads < 1 or self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be >= 32 and divisible by n_heads ({self.n_heads})")
        if not (16 <= self.ngram_emb_dim <= self.d_model):
            raise ValueError(f"ngram_emb_dim ({self.ngram_emb_dim}) must lie in [16, {self.d_model}]")
        if self.num_layers < 1 or self.d_ff < self.d_model or self.head_hidden < 16:
            raise ValueError("Invalid RankConfig layer or head dimensions")
        if not (0.0 <= float(self.dropout) < 1.0) or self.norm_eps <= 0.0:
            raise ValueError("Invalid RankConfig dropout or norm_eps")
        special = (self.pad_id, self.cls_id, self.sep_id, self.unk_id)
        if any(s < 0 or s >= 4 for s in special) or len(set(special)) != 4:
            raise ValueError(f"Special token IDs must be a permutation of 0..3, got {special!r}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "head_dim": self.head_dim}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RankConfig:
        valid = (
            "max_len",
            "byte_vocab",
            "ngram_buckets",
            "ngram_emb_dim",
            "type_vocab",
            "d_model",
            "n_heads",
            "num_layers",
            "d_ff",
            "dropout",
            "head_hidden",
            "pad_id",
            "cls_id",
            "sep_id",
            "unk_id",
            "norm_eps",
        )
        return cls(**{k: data[k] for k in valid if k in data})


def fnv1a_32_bytes(data: bytes | bytearray | memoryview) -> int:
    """Deterministic unsigned 32-bit FNV-1a hash over raw bytes (exact JS Math.imul parity)."""
    h = FNV1A_OFFSET_BASIS
    for b in data:
        h = ((h ^ b) * FNV1A_PRIME) & 0xFFFFFFFF
    return h


def _encode_segment_ngrams(raw_bytes: bytes, buckets: int) -> list[int]:
    return [
        fnv1a_32_bytes(raw_bytes[max(0, i - 2) : i + 1]) % buckets
        for i in range(len(raw_bytes))
    ]


def encode_rank_pair(
    query: str,
    doc: str,
    cfg: RankConfig | None = None,
    *,
    pad_to_max: bool = True,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Encode a `(query, doc)` pair into bit-exact byte, 3-byte FNV-1a ngram, segment, and mask arrays."""
    c = cfg or RankConfig()
    q_raw = unicodedata.normalize("NFC", "" if query is None else str(query)).encode("utf-8")
    d_raw = unicodedata.normalize("NFC", "" if doc is None else str(doc)).encode("utf-8")

    q_cap = max(0, c.max_len // 2 - 2)
    q_bytes = q_raw[:q_cap]
    d_cap = max(0, (c.max_len - 3) - len(q_bytes))
    d_bytes = d_raw[:d_cap]

    byte_ids = [c.cls_id] + [4 + b for b in q_bytes] + [c.sep_id] + [4 + b for b in d_bytes] + [c.sep_id]
    ngram_ids = (
        [0]
        + _encode_segment_ngrams(q_bytes, c.ngram_buckets)
        + [0]
        + _encode_segment_ngrams(d_bytes, c.ngram_buckets)
        + [0]
    )
    segment_ids = [0] * (len(q_bytes) + 2) + [1] * (len(d_bytes) + 1)
    attention_mask = [1] * len(byte_ids)

    if pad_to_max and (pn := c.max_len - len(byte_ids)) > 0:
        byte_ids.extend([c.pad_id] * pn)
        ngram_ids.extend([0] * pn)
        segment_ids.extend([0] * pn)
        attention_mask.extend([0] * pn)

    return byte_ids, ngram_ids, segment_ids, attention_mask


def encode_rank_batch(
    pairs: Sequence[tuple[str, str]],
    cfg: RankConfig | None = None,
    *,
    pad_to_max: bool = False,
) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]]]:
    """Encode a batch of `(query, doc)` pairs padded to the batch max length (or `cfg.max_len`)."""
    if not pairs:
        return [], [], [], []
    c = cfg or RankConfig()
    rows = [encode_rank_pair(q, d, c, pad_to_max=False) for q, d in pairs]
    tlen = c.max_len if pad_to_max else max(3, min(c.max_len, max(len(r[0]) for r in rows)))
    out_b: list[list[int]] = []
    out_g: list[list[int]] = []
    out_s: list[list[int]] = []
    out_m: list[list[int]] = []
    for b, g, s, m in rows:
        pn = tlen - len(b)
        if pn > 0:
            out_b.append(b + [c.pad_id] * pn)
            out_g.append(g + [0] * pn)
            out_s.append(s + [0] * pn)
            out_m.append(m + [0] * pn)
        else:
            out_b.append(b[:tlen])
            out_g.append(g[:tlen])
            out_s.append(s[:tlen])
            out_m.append(m[:tlen])
    return out_b, out_g, out_s, out_m


def estimate_rank_param_count(config: RankConfig | None = None) -> int:
    """Exact analytical parameter count matching PyTorch `ShobdoRankNet(config)`."""
    c = config or RankConfig()
    d, ne, ff, hh = c.d_model, c.ngram_emb_dim, c.d_ff, c.head_hidden
    stem = (
        c.byte_vocab * d
        + c.ngram_buckets * ne
        + ((ne * d) if ne != d else 0)
        + c.type_vocab * d
        + c.max_len * d
        + 2 * d
    )
    per_layer = 4 * d * d + 2 * d * ff + 9 * d + ff
    head = 2 * d + d * hh + hh + hh + 1
    return int(stem + c.num_layers * per_layer + head)


def estimate_rank_int8_bytes(config: RankConfig | None = None, *, overhead_bytes: int = 200_000) -> int:
    """Conservative dynamic MatMul-INT8 ONNX file size estimate for `ShobdoRankNet`."""
    c = config or RankConfig()
    d, ne, ff = c.d_model, c.ngram_emb_dim, c.d_ff
    int8_p = ((ne * d) if ne != d else 0) + c.num_layers * (4 * d * d + 2 * d * ff)
    fp32_p = estimate_rank_param_count(c) - int8_p
    return int(int8_p + 4 * fp32_p + overhead_bytes)


__all__ = [
    "CLS_ID",
    "FNV1A_OFFSET_BASIS",
    "FNV1A_PRIME",
    "MAX_RANK_ONNX_BYTES",
    "MAX_RANK_PARITY_ERR",
    "PAD_ID",
    "RankConfig",
    "SEP_ID",
    "UNK_ID",
    "encode_rank_batch",
    "encode_rank_pair",
    "estimate_rank_int8_bytes",
    "estimate_rank_param_count",
    "fnv1a_32_bytes",
]
