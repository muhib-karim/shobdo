"""Configuration, deterministic UTF-8 + FNV-1a 3-byte n-gram encoder, and budget helpers for Shobdo Vibe v1.0.

License: Apache-2.0.
Zero top-level heavy dependencies (pure Python 3.12 stdlib only).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any
import unicodedata

SENTIMENT_LABELS: tuple[str, ...] = ("negative", "neutral", "positive")
EMOTION_LABELS: tuple[str, ...] = ("neutral", "joy", "anger", "sadness", "fear", "surprise", "disgust")
REGISTER_LABELS: tuple[str, ...] = ("cholit", "sadhu", "banglish", "regional_dialect")
URGENCY_LABELS: tuple[str, ...] = ("low", "medium", "high")

MAX_VIBE_ONNX_BYTES = 4_000_000
MAX_VIBE_PARITY_ERR = 1e-4
VIBE_ONNX_OPSET = 17

PAD_ID = 0
CLS_ID = 1
SEP_ID = 2
UNK_ID = 3


@dataclass(frozen=True)
class VibeConfig:
    """Immutable architecture and tokenization config for Shobdo Vibe v1.0."""

    max_len: int = 192
    byte_vocab: int = 260
    ngram_buckets: int = 8192
    ngram_dim: int = 32
    d_model: int = 192
    n_heads: int = 4
    num_layers: int = 4
    d_ff: int = 512
    dropout: float = 0.1
    n_sentiment: int = len(SENTIMENT_LABELS)
    n_emotion: int = len(EMOTION_LABELS)
    n_register: int = len(REGISTER_LABELS)

    def __post_init__(self) -> None:
        if self.max_len < 8 or self.byte_vocab < 260 or self.ngram_buckets < 64 or self.ngram_dim < 8:
            raise ValueError("Invalid VibeConfig sequence/vocab/ngram dimensions")
        if self.d_model < 16 or self.d_model % self.n_heads != 0 or self.num_layers < 1 or self.d_ff < 16:
            raise ValueError("Invalid VibeConfig transformer backbone dimensions")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"Invalid dropout={self.dropout!r}; must be in [0.0, 1.0)")
        if (
            self.n_sentiment != len(SENTIMENT_LABELS)
            or self.n_emotion != len(EMOTION_LABELS)
            or self.n_register != len(REGISTER_LABELS)
        ):
            raise ValueError("VibeConfig head class count mismatch")

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "sentiment_labels": list(SENTIMENT_LABELS),
            "emotion_labels": list(EMOTION_LABELS),
            "register_labels": list(REGISTER_LABELS),
            "urgency_labels": list(URGENCY_LABELS),
        }


def fnv1a_32_window(b0: int, b1: int, b2: int) -> int:
    """Compute unsigned 32-bit FNV-1a hash over a 3-element byte-token window."""
    h = 2166136261
    for x in (int(b0) & 0xFFFFFFFF, int(b1) & 0xFFFFFFFF, int(b2) & 0xFFFFFFFF):
        h = ((h ^ x) * 16777619) & 0xFFFFFFFF
    return h


def encode_vibe_text(text: str, cfg: VibeConfig | None = None) -> tuple[list[int], list[int], list[int]]:
    """Deterministically encode UTF-8 text into `(byte_ids, ngram_ids, attention_mask)`.

    NFC-normalizes and strips input text, truncates UTF-8 bytes to `max_len - 2`,
    wraps with `[CLS=1] ... [SEP=2]`, hashes 3-byte sliding windows via FNV-1a,
    and zero-pads to `max_len`. Bit-exact with `web/src/onnx_vibe.js`.
    """
    c = cfg or VibeConfig()
    norm = unicodedata.normalize("NFC", "" if text is None else str(text)).strip()
    raw_bytes = norm.encode("utf-8")[: c.max_len - 2]
    b_ids = [CLS_ID] + [b + 4 for b in raw_bytes] + [SEP_ID]
    ng_ids: list[int] = []
    n_tok = len(b_ids)
    mod_buckets = c.ngram_buckets - 1
    for idx in range(n_tok):
        b0 = b_ids[idx - 1] if idx > 0 else 0
        b1 = b_ids[idx]
        b2 = b_ids[idx + 1] if idx + 1 < n_tok else 0
        ng_ids.append(1 + (fnv1a_32_window(b0, b1, b2) % mod_buckets))
    pad_len = max(0, c.max_len - n_tok)
    pad = [PAD_ID] * pad_len
    attn = [1] * n_tok + pad
    return (b_ids + pad)[: c.max_len], (ng_ids + pad)[: c.max_len], attn[: c.max_len]


def softmax_py(logits: Sequence[float]) -> tuple[float, ...]:
    """Numerically stable finite softmax over a sequence of logits."""
    vals = [float(v) if math.isfinite(float(v)) else 0.0 for v in logits]
    if not vals:
        return ()
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    denom = sum(exps) or 1.0
    return tuple(e / denom for e in exps)


def sigmoid_py(x: float) -> float:
    """Numerically stable finite sigmoid mapping a scalar logit into `(0, 1)`."""
    val = float(x)
    if not math.isfinite(val):
        return 0.5
    val = max(-60.0, min(60.0, val))
    if val >= 0.0:
        return 1.0 / (1.0 + math.exp(-val))
    ex = math.exp(val)
    return ex / (1.0 + ex)


def urgency_to_label(score: float) -> str:
    """Map scalar urgency probability in `[0, 1]` to `low`, `medium`, or `high`."""
    s = float(score) if math.isfinite(float(score)) else 0.0
    if s >= 0.65:
        return "high"
    if s >= 0.35:
        return "medium"
    return "low"


def estimate_vibe_param_count(cfg: VibeConfig | None = None) -> int:
    """Exact trainable parameter count of `ShobdoVibeNet` for a given `VibeConfig`."""
    c = cfg or VibeConfig()
    d, f, ng, l = c.d_model, c.d_ff, c.ngram_dim, c.num_layers
    emb = c.byte_vocab * d + c.ngram_buckets * ng + (ng * d + d) + c.max_len * d + 2 * d
    per_layer = (2 * d) + (4 * (d * d + d)) + (2 * d) + (d * f + f) + (f * d + d)
    pool = (d + 1) + (d * d + d) + (2 * d)
    heads = (d + 1) * (c.n_sentiment + c.n_emotion + c.n_register + 1)
    return int(emb + l * per_layer + pool + heads)


def estimate_vibe_int8_bytes(cfg: VibeConfig | None = None, *, overhead_bytes: int = 90_000) -> int:
    """Conservative selective-INT8 ONNX size estimate (Transformer/Proj MatMuls INT8, Embed/Norm/Heads FP32)."""
    c = cfg or VibeConfig()
    d, f, ng, l = c.d_model, c.d_ff, c.ngram_dim, c.num_layers
    total = estimate_vibe_param_count(c)
    i8_params = (ng * d) + l * (4 * d * d + 2 * d * f) + (d * d)
    fp_params = max(0, total - i8_params)
    return int(i8_params + 4 * fp_params + int(overhead_bytes))


__all__ = [
    "CLS_ID",
    "EMOTION_LABELS",
    "MAX_VIBE_ONNX_BYTES",
    "MAX_VIBE_PARITY_ERR",
    "PAD_ID",
    "REGISTER_LABELS",
    "SENTIMENT_LABELS",
    "SEP_ID",
    "UNK_ID",
    "URGENCY_LABELS",
    "VIBE_ONNX_OPSET",
    "VibeConfig",
    "encode_vibe_text",
    "estimate_vibe_int8_bytes",
    "estimate_vibe_param_count",
    "fnv1a_32_window",
    "sigmoid_py",
    "softmax_py",
    "urgency_to_label",
]
