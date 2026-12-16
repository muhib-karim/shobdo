"""Shobdo Guard v1.0 config, pure-Python byte/ngram feature extractor, and lazy PyTorch ShobdoGuardNet."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

from shobdo_guard.pii import INTENT_LABELS, PII_BIO_LABELS, SAFETY_LABELS, normalize_bengali_digits

MAX_GUARD_ONNX_BYTES = 8_000_000
_PAD_ID, _BOS_ID = 0, 1


@dataclass(frozen=True)
class GuardConfig:
    max_seq_len: int = 160; byte_vocab_size: int = 384; ngram_buckets: int = 2048; d_model: int = 128
    n_layers: int = 4; n_heads: int = 4; d_ff: int = 256; conv_kernel: int = 5
    n_safety_classes: int = len(SAFETY_LABELS); n_pii_tags: int = len(PII_BIO_LABELS)
    n_intent_classes: int = len(INTENT_LABELS); dropout: float = 0.05

    def __post_init__(self) -> None:
        if self.max_seq_len < 16 or self.byte_vocab_size < 260 or self.ngram_buckets < 64:
            raise ValueError("Invalid Guard sequence/vocab bounds")
        if self.d_model < 16 or self.d_model % self.n_heads != 0 or self.n_layers < 1 or self.conv_kernel < 3 or self.conv_kernel % 2 == 0:
            raise ValueError("Invalid Guard backbone dimensions")
        if self.n_safety_classes != len(SAFETY_LABELS) or self.n_pii_tags != len(PII_BIO_LABELS) or self.n_intent_classes != len(INTENT_LABELS):
            raise ValueError("Guard head class count mismatch")

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "safety_labels": list(SAFETY_LABELS), "pii_bio_labels": list(PII_BIO_LABELS), "intent_labels": list(INTENT_LABELS)}


def _char_to_byte_id(ch: str, vocab_size: int) -> int:
    cp = ord(ch)
    if 0 <= cp < 128: return 2 + cp
    if 0x0980 <= cp <= 0x09FF: return 130 + (cp - 0x0980)
    return 258 + (cp % max(1, vocab_size - 258))


def _fnv1a_32(text: str) -> int:
    h = 2166136261
    for b in text.encode("utf-8", errors="replace"): h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def _ngram_bucket_id(norm_window: str, n_buckets: int) -> int:
    return 0 if not norm_window else 1 + (_fnv1a_32(norm_window) % max(1, n_buckets - 1))


def encode_guard_sequence(text: str, config: GuardConfig | None = None, *, pad_to_max: bool = False) -> dict[str, Any]:
    cfg, src = config or GuardConfig(), str(text or "")
    limit = cfg.max_seq_len - 1
    clipped = src[:limit]
    norm = normalize_bengali_digits(clipped).lower()
    if len(norm) != len(clipped): norm = normalize_bengali_digits(clipped)
    bids, ngids, mask, spans, nc = [_BOS_ID], [1], [1.0], [(-1, -1)], len(clipped)
    for idx in range(nc):
        bids.append(_char_to_byte_id(norm[idx], cfg.byte_vocab_size))
        ngids.append(_ngram_bucket_id(norm[max(0, idx - 2) : min(nc, idx + 1)], cfg.ngram_buckets))
        mask.append(1.0); spans.append((idx, idx + 1))
    if pad_to_max and (pn := cfg.max_seq_len - len(bids)) > 0:
        bids.extend([_PAD_ID] * pn); ngids.extend([_PAD_ID] * pn); mask.extend([0.0] * pn); spans.extend([(-1, -1)] * pn)
    return {"byte_ids": bids, "ngram_ids": ngids, "attention_mask": mask, "char_spans": spans, "text_len": nc, "truncated": len(src) > limit}


def extract_guard_features(text: str, config: GuardConfig | None = None, *, pad_to_max: bool = True) -> tuple[list[int], list[int], list[float], list[tuple[int, int]]]:
    enc = encode_guard_sequence(text, config=config, pad_to_max=pad_to_max)
    return enc["byte_ids"], enc["ngram_ids"], enc["attention_mask"], enc["char_spans"]


def encode_guard_chunks(text: str, config: GuardConfig | None = None, *, stride: int | None = None) -> list[dict[str, Any]]:
    cfg, src = config or GuardConfig(), str(text or "")
    mc = cfg.max_seq_len - 1
    if len(src) <= mc:
        return [{**encode_guard_sequence(src, config=cfg, pad_to_max=False), "offset": 0}]
    step, chunks, pos = max(32, int(stride) if stride is not None else mc - 32), [], 0
    while pos < len(src):
        enc = encode_guard_sequence(src[pos : pos + mc], config=cfg, pad_to_max=False)
        enc["char_spans"] = [(s + pos, e + pos) if s >= 0 else (-1, -1) for s, e in enc["char_spans"]]
        enc["offset"] = pos; chunks.append(enc)
        if pos + mc >= len(src): break
        pos += step
    return chunks


def estimate_guard_param_count(config: GuardConfig | None = None) -> int:
    c = config or GuardConfig()
    d, f, k, l = c.d_model, c.d_ff, c.conv_kernel, c.n_layers
    emb = (c.byte_vocab_size + c.ngram_buckets + c.max_seq_len + 2) * d
    per_l = (4 * d * d + 4 * d) + (d * k + d) + (2 * d * f + d + f) + (4 * d)
    heads = (d + 1) * (c.n_safety_classes + c.n_pii_tags + c.n_intent_classes)
    return int(emb + l * per_l + (2 * d + d * d + d) + heads)


def estimate_guard_int8_bytes(config: GuardConfig | None = None, *, overhead_bytes: int = 80_000) -> int:
    c = config or GuardConfig()
    d, f, k, l = c.d_model, c.d_ff, c.conv_kernel, c.n_layers
    i8 = l * (4 * d * d + 2 * d * f) + d * d
    fp = (c.byte_vocab_size + c.ngram_buckets + c.max_seq_len + 5) * d + l * (4 * d + d * k + d + d + f + 4 * d) + (d + 1) * (c.n_safety_classes + c.n_pii_tags + c.n_intent_classes)
    return int(i8 + 4 * fp + overhead_bytes)


def _softmax(logits: Sequence[float]) -> tuple[float, ...]:
    vals = [float(v) if math.isfinite(float(v)) else 0.0 for v in logits]
    if not vals: return ()
    m = max(vals); exps = [math.exp(v - m) for v in vals]; d = sum(exps) or 1.0
    return tuple(e / d for e in exps)


def decode_pii_bio_logits(pii_probs_or_logits: Sequence[Sequence[float]], char_spans: Sequence[tuple[int, int]], text: str, *, is_logits: bool = True, min_prob: float = 0.55) -> list[dict[str, Any]]:
    spans, cur_t, cur_s, cur_e, scores = [], None, -1, -1, []

    def flush() -> None:
        nonlocal cur_t, cur_s, cur_e, scores
        if cur_t is not None and 0 <= cur_s < cur_e <= len(text) and (mc := sum(scores) / float(max(len(scores), 1))) >= min_prob:
            spans.append({"type": cur_t, "start": cur_s, "end": cur_e, "text": text[cur_s:cur_e], "redacted_tag": f"[REDACTED:{cur_t}]", "confidence": round(mc, 4)})
        cur_t, cur_s, cur_e, scores = None, -1, -1, []

    for t in range(min(len(pii_probs_or_logits), len(char_spans))):
        cs, ce = char_spans[t]
        if cs < 0 or ce <= cs: flush(); continue
        probs = _softmax(pii_probs_or_logits[t]) if is_logits else tuple(float(v) for v in pii_probs_or_logits[t])
        bidx = max(range(len(probs)), key=lambda i: probs[i])
        bp, tag = probs[bidx], PII_BIO_LABELS[bidx]
        if tag == "O" or bp < min_prob: flush(); continue
        pfx, et = tag.split("-", 1)
        if pfx == "B" or cur_t != et:
            flush(); cur_t, cur_s, cur_e, scores = et, cs, ce, [bp]
        else:
            cur_e = ce; scores.append(bp)
    flush(); return spans


_GUARD_NET_CLS: type | None = None


def get_guard_net_cls() -> type:
    global _GUARD_NET_CLS
    if _GUARD_NET_CLS is not None: return _GUARD_NET_CLS
    import torch
    from torch import nn
    import torch.nn.functional as F

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__(); self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float(); return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight

    class _MatMulSelfAttention(nn.Module):
        def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
            super().__init__(); self.d_model, self.n_heads, self.d_head, self.scale = d_model, n_heads, d_model // n_heads, 1.0 / math.sqrt(float(d_model // n_heads))
            self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(d_model, d_model, bias=True) for _ in range(4))
            self.drop = nn.Dropout(dropout)
        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            b, l, _ = x.shape
            q, k, v = (p(x).reshape(b, l, self.n_heads, self.d_head).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
            probs = self.drop(torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale + (1.0 - attn_mask[:, None, None, :]) * (-1e4), dim=-1))
            return self.o_proj(torch.matmul(probs, v).transpose(1, 2).reshape(b, l, self.d_model))

    class _GuardEncoderBlock(nn.Module):
        def __init__(self, cfg: GuardConfig) -> None:
            super().__init__(); d = cfg.d_model
            self.norm1, self.attn = _RMSNorm(d), _MatMulSelfAttention(d, cfg.n_heads, cfg.dropout)
            self.dw_conv = nn.Conv1d(d, d, kernel_size=cfg.conv_kernel, padding=cfg.conv_kernel // 2, groups=d, bias=True)
            self.norm2, self.ff1, self.ff2, self.norm_conv, self.drop = _RMSNorm(d), nn.Linear(d, cfg.d_ff, bias=True), nn.Linear(cfg.d_ff, d, bias=True), _RMSNorm(d), nn.Dropout(cfg.dropout)
            rs = (2.0 * cfg.n_layers) ** -0.5; self.attn.o_proj.weight.data.mul_(rs); self.ff2.weight.data.mul_(rs)
        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            x = x + self.drop(self.attn(self.norm1(x), attn_mask))
            x = x + self.drop(F.silu(self.dw_conv(self.norm_conv(x).transpose(1, 2)).transpose(1, 2)))
            return (x + self.drop(self.ff2(self.drop(F.silu(self.ff1(self.norm2(x))))))) * attn_mask.unsqueeze(-1)

    class ShobdoGuardNet(nn.Module):
        def __init__(self, config: GuardConfig = GuardConfig()) -> None:
            super().__init__(); self.config, d = config, config.d_model
            self.byte_emb, self.ngram_emb = nn.Embedding(config.byte_vocab_size, d, padding_idx=0), nn.Embedding(config.ngram_buckets, d, padding_idx=0)
            self.pos_emb = nn.Parameter(torch.zeros(1, config.max_seq_len, d)); nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
            self.in_norm, self.blocks = _RMSNorm(d), nn.ModuleList([_GuardEncoderBlock(config) for _ in range(config.n_layers)])
            self.out_norm, self.pool_proj = _RMSNorm(d), nn.Linear(d, d, bias=True)
            self.safety_head, self.pii_head, self.intent_head = nn.Linear(d, config.n_safety_classes, bias=True), nn.Linear(d, config.n_pii_tags, bias=True), nn.Linear(d, config.n_intent_classes, bias=True)
        def forward(self, byte_ids: torch.Tensor, ngram_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mask = attention_mask.float()
            x = self.in_norm(self.byte_emb(byte_ids) + self.ngram_emb(ngram_ids) + self.pos_emb[:, : byte_ids.shape[1], :]) * mask.unsqueeze(-1)
            for blk in self.blocks: x = blk(x, mask)
            sf = self.out_norm(x)
            mv = (sf * mask.unsqueeze(-1)).sum(dim=1) / torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
            pooled = torch.tanh(self.pool_proj(0.5 * (sf[:, 0, :] + mv)))
            return self.safety_head(pooled).float(), self.pii_head(sf).float(), self.intent_head(pooled).float()

    _GUARD_NET_CLS = ShobdoGuardNet
    return _GUARD_NET_CLS


def build_guard_model(config: GuardConfig | None = None) -> Any: return get_guard_net_cls()(config or GuardConfig())
def count_parameters(model: Any) -> int: return int(sum(int(p.numel()) for p in model.parameters()))
def __getattr__(name: str) -> Any:
    if name == "ShobdoGuardNet": cls = get_guard_net_cls(); globals()[name] = cls; return cls
    raise AttributeError(f"module 'shobdo_guard.model' has no attribute {name!r}")


__all__ = ["GuardConfig", "MAX_GUARD_ONNX_BYTES", "ShobdoGuardNet", "build_guard_model", "count_parameters",
           "decode_pii_bio_logits", "encode_guard_chunks", "encode_guard_sequence", "estimate_guard_int8_bytes",
           "estimate_guard_param_count", "extract_guard_features", "get_guard_net_cls"]
