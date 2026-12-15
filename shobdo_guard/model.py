"""Shobdo Guard v1.0 configuration, pure-Python byte/ngram feature extractor, and lazy PyTorch ShobdoGuardNet.

License: Apache-2.0.
Design goals:
- Zero top-level heavy deps (works in pure Python 3.10+ without torch/numpy/onnx).
- GuardConfig with MAX_GUARD_ONNX_BYTES = 8_000_000 (<8 MB INT8 ONNX budget).
- Pure-Python character-aligned byte/ngram feature extractor matching ONNX inputs.
- Lazy PyTorch ShobdoGuardNet multi-head encoder:
  1. 6-class safety/prompt-injection head
  2. 15-tag BIO PII sequence head
  3. 6-class commercial domain intent head
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

from shobdo_guard.pii import (
    INTENT_LABELS,
    PII_BIO_LABELS,
    SAFETY_LABELS,
    normalize_bengali_digits,
)

MAX_GUARD_ONNX_BYTES = 8_000_000


@dataclass(frozen=True)
class GuardConfig:
    """Immutable architecture and tokenization config for Shobdo Guard v1.0."""

    max_seq_len: int = 160
    byte_vocab_size: int = 384
    ngram_buckets: int = 2048
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    conv_kernel: int = 5
    n_safety_classes: int = len(SAFETY_LABELS)
    n_pii_tags: int = len(PII_BIO_LABELS)
    n_intent_classes: int = len(INTENT_LABELS)
    dropout: float = 0.05

    def __post_init__(self) -> None:
        if self.max_seq_len < 16:
            raise ValueError(f"max_seq_len must be >= 16, got {self.max_seq_len!r}")
        if self.byte_vocab_size < 260:
            raise ValueError(f"byte_vocab_size must be >= 260, got {self.byte_vocab_size!r}")
        if self.ngram_buckets < 64:
            raise ValueError(f"ngram_buckets must be >= 64, got {self.ngram_buckets!r}")
        if self.d_model < 16 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be >= 16 and divisible by n_heads ({self.n_heads})"
            )
        if self.n_layers < 1 or self.conv_kernel < 3 or self.conv_kernel % 2 == 0:
            raise ValueError("Invalid Guard layers or odd conv_kernel required")
        if self.n_safety_classes != len(SAFETY_LABELS):
            raise ValueError(f"Expected {len(SAFETY_LABELS)} safety classes, got {self.n_safety_classes}")
        if self.n_pii_tags != len(PII_BIO_LABELS):
            raise ValueError(f"Expected {len(PII_BIO_LABELS)} BIO PII tags, got {self.n_pii_tags}")
        if self.n_intent_classes != len(INTENT_LABELS):
            raise ValueError(f"Expected {len(INTENT_LABELS)} intent classes, got {self.n_intent_classes}")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["safety_labels"] = list(SAFETY_LABELS)
        out["pii_bio_labels"] = list(PII_BIO_LABELS)
        out["intent_labels"] = list(INTENT_LABELS)
        return out


# ---------------------------------------------------------------------------
# Pure-Python Byte & Rolling N-Gram Feature Extractor (1-to-1 ONNX Inputs)
# ---------------------------------------------------------------------------

_PAD_ID = 0
_BOS_ID = 1


def _char_to_byte_id(ch: str, vocab_size: int) -> int:
    """Map ASCII, Bengali block (U+0980..U+09FF), and other Unicode chars into [2, vocab_size)."""
    cp = ord(ch)
    if 0 <= cp < 128:
        return 2 + cp
    if 0x0980 <= cp <= 0x09FF:
        return 130 + (cp - 0x0980)
    bucket_span = max(1, vocab_size - 258)
    return 258 + (cp % bucket_span)


def _fnv1a_32(text: str) -> int:
    h = 2166136261
    for b in text.encode("utf-8", errors="replace"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _ngram_bucket_id(norm_window: str, n_buckets: int) -> int:
    if not norm_window:
        return 0
    return 1 + (_fnv1a_32(norm_window) % max(1, n_buckets - 1))


def encode_guard_sequence(
    text: str,
    config: GuardConfig | None = None,
    *,
    pad_to_max: bool = False,
) -> dict[str, Any]:
    """Encode text into ONNX-ready `byte_ids`, `ngram_ids`, `attention_mask`, and `char_spans`.

    Positions align 1-to-1 with original characters (index 0 is BOS with span `(-1, -1)`),
    normalizing Bengali digits `০-৯` inside ngram hashing while preserving exact offsets.
    """
    cfg = config or GuardConfig()
    src = str(text or "")
    limit = cfg.max_seq_len - 1
    clipped = src[:limit]
    norm = normalize_bengali_digits(clipped).lower()
    if len(norm) != len(clipped):
        # Safety fallback if exotic Unicode lowercase changed length
        norm = normalize_bengali_digits(clipped)

    byte_ids: list[int] = [_BOS_ID]
    ngram_ids: list[int] = [1]
    attention_mask: list[float] = [1.0]
    char_spans: list[tuple[int, int]] = [(-1, -1)]

    n_chars = len(clipped)
    for idx in range(n_chars):
        ch_norm = norm[idx]
        byte_ids.append(_char_to_byte_id(ch_norm, cfg.byte_vocab_size))
        w_start = max(0, idx - 2)
        w_end = min(n_chars, idx + 1)
        gram = norm[w_start:w_end]
        ngram_ids.append(_ngram_bucket_id(gram, cfg.ngram_buckets))
        attention_mask.append(1.0)
        char_spans.append((idx, idx + 1))

    if pad_to_max:
        pad_n = cfg.max_seq_len - len(byte_ids)
        if pad_n > 0:
            byte_ids.extend([_PAD_ID] * pad_n)
            ngram_ids.extend([_PAD_ID] * pad_n)
            attention_mask.extend([0.0] * pad_n)
            char_spans.extend([(-1, -1)] * pad_n)

    return {
        "byte_ids": byte_ids,
        "ngram_ids": ngram_ids,
        "attention_mask": attention_mask,
        "char_spans": char_spans,
        "text_len": len(clipped),
        "truncated": len(src) > limit,
    }


def extract_guard_features(
    text: str,
    config: GuardConfig | None = None,
    *,
    pad_to_max: bool = True,
) -> tuple[list[int], list[int], list[float], list[tuple[int, int]]]:
    """Return `(byte_ids, ngram_ids, attention_mask, char_spans)` matching ONNX inputs."""
    enc = encode_guard_sequence(text, config=config, pad_to_max=pad_to_max)
    return enc["byte_ids"], enc["ngram_ids"], enc["attention_mask"], enc["char_spans"]


def encode_guard_chunks(
    text: str,
    config: GuardConfig | None = None,
    *,
    stride: int | None = None,
) -> list[dict[str, Any]]:
    """Chunk arbitrarily long documents into overlapping windows for full-coverage scanning."""
    cfg = config or GuardConfig()
    src = str(text or "")
    max_chars = cfg.max_seq_len - 1
    if len(src) <= max_chars:
        enc = encode_guard_sequence(src, config=cfg, pad_to_max=False)
        enc["offset"] = 0
        return [enc]

    step = max(32, int(stride) if stride is not None else max_chars - 32)
    chunks: list[dict[str, Any]] = []
    pos = 0
    while pos < len(src):
        sub = src[pos : pos + max_chars]
        enc = encode_guard_sequence(sub, config=cfg, pad_to_max=False)
        enc["char_spans"] = [
            (s + pos, e + pos) if s >= 0 else (-1, -1) for s, e in enc["char_spans"]
        ]
        enc["offset"] = pos
        chunks.append(enc)
        if pos + max_chars >= len(src):
            break
        pos += step
    return chunks


def estimate_guard_param_count(config: GuardConfig | None = None) -> int:
    """Analytical parameter count matching PyTorch ShobdoGuardNet(config)."""
    c = config or GuardConfig()
    d, f, k, l = c.d_model, c.d_ff, c.conv_kernel, c.n_layers
    emb = (c.byte_vocab_size * d) + (c.ngram_buckets * d) + (c.max_seq_len * d) + (2 * d)
    per_layer = (
        (4 * d * d + 4 * d)
        + (d * k + d)
        + (2 * d * f + d + f)
        + (4 * d)
    )
    pool_and_norm = (2 * d) + (d * d + d)
    heads = (
        (d * c.n_safety_classes + c.n_safety_classes)
        + (d * c.n_pii_tags + c.n_pii_tags)
        + (d * c.n_intent_classes + c.n_intent_classes)
    )
    return int(emb + l * per_layer + pool_and_norm + heads)


def estimate_guard_int8_bytes(config: GuardConfig | None = None, *, overhead_bytes: int = 80_000) -> int:
    """Conservative Selective-INT8 ONNX file size estimate (MatMul INT8, Embeddings/Conv/Heads FP32)."""
    c = config or GuardConfig()
    d, f, k, l = c.d_model, c.d_ff, c.conv_kernel, c.n_layers
    int8_params = l * (4 * d * d + 2 * d * f) + (d * d)
    fp32_params = (
        (c.byte_vocab_size * d)
        + (c.ngram_buckets * d)
        + (c.max_seq_len * d)
        + (2 * d)
        + l * (4 * d + d * k + d + d + f + 4 * d)
        + (3 * d)
        + (d * c.n_safety_classes + c.n_safety_classes)
        + (d * c.n_pii_tags + c.n_pii_tags)
        + (d * c.n_intent_classes + c.n_intent_classes)
    )
    return int(int8_params + 4 * fp32_params + overhead_bytes)


def _softmax(logits: Sequence[float]) -> tuple[float, ...]:
    vals = [float(v) if math.isfinite(float(v)) else 0.0 for v in logits]
    if not vals:
        return ()
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    denom = sum(exps) or 1.0
    return tuple(e / denom for e in exps)


def decode_pii_bio_logits(
    pii_probs_or_logits: Sequence[Sequence[float]],
    char_spans: Sequence[tuple[int, int]],
    text: str,
    *,
    is_logits: bool = True,
    min_prob: float = 0.55,
) -> list[dict[str, Any]]:
    """Decode [T, 15] BIO PII logits/probs aligned to `char_spans` into non-overlapping span dicts."""
    n_steps = min(len(pii_probs_or_logits), len(char_spans))
    spans: list[dict[str, Any]] = []
    cur_type: str | None = None
    cur_start = -1
    cur_end = -1
    cur_scores: list[float] = []

    def flush() -> None:
        nonlocal cur_type, cur_start, cur_end, cur_scores
        if cur_type is not None and 0 <= cur_start < cur_end <= len(text):
            mean_conf = sum(cur_scores) / float(max(len(cur_scores), 1))
            if mean_conf >= min_prob:
                spans.append(
                    {
                        "type": cur_type,
                        "start": cur_start,
                        "end": cur_end,
                        "text": text[cur_start:cur_end],
                        "redacted_tag": f"[REDACTED:{cur_type}]",
                        "confidence": round(mean_conf, 4),
                    }
                )
        cur_type = None
        cur_start = -1
        cur_end = -1
        cur_scores = []

    for t in range(n_steps):
        cs, ce = char_spans[t]
        if cs < 0 or ce <= cs:
            flush()
            continue
        row = pii_probs_or_logits[t]
        probs = _softmax(row) if is_logits else tuple(float(v) for v in row)
        best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
        best_prob = probs[best_idx]
        tag = PII_BIO_LABELS[best_idx]

        if tag == "O" or best_prob < min_prob:
            flush()
            continue
        prefix, ent_type = tag.split("-", 1)
        if prefix == "B" or cur_type != ent_type:
            flush()
            cur_type = ent_type
            cur_start = cs
            cur_end = ce
            cur_scores = [best_prob]
        else:
            cur_end = ce
            cur_scores.append(best_prob)
    flush()
    return spans


# ---------------------------------------------------------------------------
# Lazy PyTorch ShobdoGuardNet (Zero Top-Level Torch Import!)
# ---------------------------------------------------------------------------

_GUARD_NET_CLS: type | None = None


def get_guard_net_cls() -> type:
    """Lazily define and return PyTorch `ShobdoGuardNet` without top-level torch import."""
    global _GUARD_NET_CLS
    if _GUARD_NET_CLS is not None:
        return _GUARD_NET_CLS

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

    class _MatMulSelfAttention(nn.Module):
        """ONNX opset-17 MatMul-only multi-head self-attention (no fused MHA surprises)."""

        def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.scale = 1.0 / math.sqrt(float(self.d_head))
            self.q_proj = nn.Linear(d_model, d_model, bias=True)
            self.k_proj = nn.Linear(d_model, d_model, bias=True)
            self.v_proj = nn.Linear(d_model, d_model, bias=True)
            self.o_proj = nn.Linear(d_model, d_model, bias=True)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, _ = x.shape
            q = self.q_proj(x).reshape(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
            k = self.k_proj(x).reshape(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
            v = self.v_proj(x).reshape(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            mask_bias = (1.0 - attn_mask[:, None, None, :]) * (-1e4)
            probs = torch.softmax(scores + mask_bias, dim=-1)
            probs = self.drop(probs)
            ctx = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
            return self.o_proj(ctx)

    class _GuardEncoderBlock(nn.Module):
        """Pre-norm Self-Attention + Depthwise Conv1d + FFN encoder block."""

        def __init__(self, cfg: GuardConfig) -> None:
            super().__init__()
            d = cfg.d_model
            pad = cfg.conv_kernel // 2
            self.norm1 = _RMSNorm(d)
            self.attn = _MatMulSelfAttention(d, cfg.n_heads, cfg.dropout)
            self.dw_conv = nn.Conv1d(d, d, kernel_size=cfg.conv_kernel, padding=pad, groups=d, bias=True)
            self.norm2 = _RMSNorm(d)
            self.ff1 = nn.Linear(d, cfg.d_ff, bias=True)
            self.ff2 = nn.Linear(cfg.d_ff, d, bias=True)
            self.norm_conv = _RMSNorm(d)
            self.drop = nn.Dropout(cfg.dropout)

            res_scale = (2.0 * cfg.n_layers) ** -0.5
            self.attn.o_proj.weight.data.mul_(res_scale)
            self.ff2.weight.data.mul_(res_scale)

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            x = x + self.drop(self.attn(self.norm1(x), attn_mask))
            c = self.dw_conv(self.norm_conv(x).transpose(1, 2)).transpose(1, 2)
            x = x + self.drop(F.silu(c))
            x = x + self.drop(self.ff2(self.drop(F.silu(self.ff1(self.norm2(x))))))
            return x * attn_mask.unsqueeze(-1)

    class ShobdoGuardNet(nn.Module):
        """Multi-head Bangla/Banglish/English Safety + BIO PII + Intent encoder (<8 MB INT8)."""

        def __init__(self, config: GuardConfig = GuardConfig()) -> None:
            super().__init__()
            self.config = config
            d = config.d_model
            self.byte_emb = nn.Embedding(config.byte_vocab_size, d, padding_idx=0)
            self.ngram_emb = nn.Embedding(config.ngram_buckets, d, padding_idx=0)
            self.pos_emb = nn.Parameter(torch.zeros(1, config.max_seq_len, d))
            nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
            self.in_norm = _RMSNorm(d)
            self.blocks = nn.ModuleList([_GuardEncoderBlock(config) for _ in range(config.n_layers)])
            self.out_norm = _RMSNorm(d)
            self.pool_proj = nn.Linear(d, d, bias=True)

            # Heads kept FP32 during selective INT8 ONNX export
            self.safety_head = nn.Linear(d, config.n_safety_classes, bias=True)
            self.pii_head = nn.Linear(d, config.n_pii_tags, bias=True)
            self.intent_head = nn.Linear(d, config.n_intent_classes, bias=True)

        def forward(
            self,
            byte_ids: torch.Tensor,
            ngram_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Forward pass returning `(safety_logits[B,6], pii_logits[B,T,15], intent_logits[B,6])`."""
            seq_len = byte_ids.shape[1]
            mask = attention_mask.float()
            x = self.byte_emb(byte_ids) + self.ngram_emb(ngram_ids) + self.pos_emb[:, :seq_len, :]
            x = self.in_norm(x) * mask.unsqueeze(-1)
            for blk in self.blocks:
                x = blk(x, mask)
            seq_feat = self.out_norm(x)

            # Attention-masked mean + BOS fusion for utterance-level safety & intent heads
            bos_vec = seq_feat[:, 0, :]
            denom = torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
            mean_vec = (seq_feat * mask.unsqueeze(-1)).sum(dim=1) / denom
            pooled = torch.tanh(self.pool_proj(0.5 * (bos_vec + mean_vec)))

            safety_logits = self.safety_head(pooled).float()
            pii_logits = self.pii_head(seq_feat).float()
            intent_logits = self.intent_head(pooled).float()
            return safety_logits, pii_logits, intent_logits

    _GUARD_NET_CLS = ShobdoGuardNet
    return _GUARD_NET_CLS


def build_guard_model(config: GuardConfig | None = None) -> Any:
    """Instantiate PyTorch ShobdoGuardNet (lazy-imports torch only when called)."""
    cfg = config or GuardConfig()
    cls = get_guard_net_cls()
    return cls(cfg)


def count_parameters(model: Any) -> int:
    """Return total parameter count of a PyTorch model."""
    return int(sum(int(p.numel()) for p in model.parameters()))


def __getattr__(name: str) -> Any:
    if name == "ShobdoGuardNet":
        cls = get_guard_net_cls()
        globals()[name] = cls
        return cls
    raise AttributeError(f"module 'shobdo_guard.model' has no attribute {name!r}")


__all__ = [
    "GuardConfig",
    "MAX_GUARD_ONNX_BYTES",
    "ShobdoGuardNet",
    "build_guard_model",
    "count_parameters",
    "decode_pii_bio_logits",
    "encode_guard_chunks",
    "encode_guard_sequence",
    "estimate_guard_int8_bytes",
    "estimate_guard_param_count",
    "extract_guard_features",
    "get_guard_net_cls",
]
