"""Shobdo Embed v1.0 normalizer, deterministic tokenizer, Matryoshka/binary math, and lazy PyTorch network."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import math
import re
from typing import Any
import unicodedata

from shobdo_embed.config import EmbedConfig

_NUKTA_COMPOSE: tuple[tuple[str, str], ...] = (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df"), ("\u09c7\u09be", "\u09cb"), ("\u09c7\u09d7", "\u09cc"))
_ZERO_WIDTH_STRIP = str.maketrans("", "", "\u200b\ufeff\u00ad")
_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_\u0980-\u09ff]+|[^\s]")
_EXACT_CHAR_LIST = tuple(chr(cp) for cp in range(32, 127)) + tuple(chr(cp) for cp in range(0x0980, 0x0A00)) + ("\u0964", "\u0965")
_EXACT_CHAR_OFFSET, _HASH_BUCKET_OFFSET = 16, 256
_EXACT_CHAR_TO_ID = {ch: _EXACT_CHAR_OFFSET + idx for idx, ch in enumerate(_EXACT_CHAR_LIST)}


def normalize_embed_text(text: str) -> str:
    raw = "" if text is None else str(text)
    if not raw: return ""
    norm = unicodedata.normalize("NFKC", raw).translate(_ZERO_WIDTH_STRIP)
    if not norm.isascii():
        norm = unicodedata.normalize("NFC", norm)
        if "\u09bc" in norm or "\u09c7" in norm:
            for src, dst in _NUKTA_COMPOSE:
                if src in norm: norm = norm.replace(src, dst)
    return " ".join(norm.lower().split())


def _hash_token_id(key: str, vocab_size: int) -> int:
    return _HASH_BUCKET_OFFSET + (int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little") % max(1, int(vocab_size) - _HASH_BUCKET_OFFSET))


def _char_to_id(ch: str, vocab_size: int) -> int:
    cid = _EXACT_CHAR_TO_ID.get(ch)
    return cid if (cid is not None and cid < _HASH_BUCKET_OFFSET) else _hash_token_id(f"c:{ch}", vocab_size)


def _tokenize_word_piece_ids(word: str, cfg: EmbedConfig) -> list[int]:
    v, n = cfg.vocab_size, len(word)
    if n == 1: return [_char_to_id(word, v)]
    ids = [_hash_token_id(f"w:{word}", v)]
    if n == 2: return [*ids, _char_to_id(word[0], v), _char_to_id(word[1], v)]
    bd = f"<{word}>"
    n_min, n_max = max(2, cfg.char_ngram_min), max(max(2, cfg.char_ngram_min), min(cfg.char_ngram_max, len(bd)))
    if n <= 5:
        for sz in range(n_min, min(4, n_max) + 1):
            for st in range(0, len(bd) - sz + 1, 1 if sz == 3 else 2):
                ids.append(_hash_token_id(f"g{sz}:{bd[st : st + sz]}", v))
                if len(ids) >= 6: return ids
    else:
        ids.extend((_hash_token_id(f"gp:{bd[:4]}", v), _hash_token_id(f"gs:{bd[-4:]}", v)))
        for st in range(1, len(bd) - 3, 2):
            ids.append(_hash_token_id(f"g3:{bd[st : st + 3]}", v))
            if len(ids) >= 7: break
    return ids


def encode_text_ids(text: str, config: EmbedConfig | None = None, *, max_seq_len: int | None = None, pad_to_max: bool = True) -> tuple[list[int], list[int]]:
    cfg = config or EmbedConfig()
    eff_max = cfg.max_seq_len if max_seq_len is None else int(max_seq_len)
    if eff_max < 4: raise ValueError(f"max_seq_len must be >= 4, got {eff_max}")
    norm, lim, cids = normalize_embed_text(text), eff_max - 2, []
    if norm:
        for tok in _TOKEN_SPLIT_RE.findall(norm):
            cids.extend(_tokenize_word_piece_ids(tok, cfg))
            if len(cids) >= lim: cids = cids[:lim]; break
    ids, mask = [cfg.bos_id, *cids, cfg.eos_id], [1] * (len(cids) + 2)
    if pad_to_max and (pn := eff_max - len(ids)) > 0:
        ids.extend([cfg.pad_id] * pn); mask.extend([0] * pn)
    return ids, mask


def encode_batch_ids(texts: Sequence[str], config: EmbedConfig | None = None, *, max_seq_len: int | None = None, pad_to_max: bool = False) -> tuple[list[list[int]], list[list[int]]]:
    if not texts: return [], []
    cfg, eff_max = config or EmbedConfig(), (config or EmbedConfig()).max_seq_len if max_seq_len is None else int(max_seq_len)
    pairs = [encode_text_ids(t, cfg, max_seq_len=eff_max, pad_to_max=False) for t in texts]
    tlen = max(2, min(eff_max, eff_max if pad_to_max else max(len(ids) for ids, _ in pairs)))
    return [i + [cfg.pad_id] * (tlen - len(i)) if len(i) < tlen else i[:tlen] for i, _ in pairs], [m + [0] * (tlen - len(m)) if len(m) < tlen else m[:tlen] for _, m in pairs]


def _is_numpy_array(obj: Any) -> bool: return type(obj).__module__.startswith("numpy") and hasattr(obj, "ndim")


def _to_finite_float_list(vec: Any) -> list[float]:
    raw, out = vec.tolist() if hasattr(vec, "tolist") else list(vec), []
    for i, val in enumerate(raw):
        if not math.isfinite(fv := float(val)): raise ValueError(f"Non-finite vector element at index {i}: {val!r}")
        out.append(fv)
    return out


def truncate_and_normalize(vec: Any, dim: int | None = None) -> Any:
    if _is_numpy_array(vec):
        import numpy as np
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim not in (1, 2) or arr.shape[-1] == 0 or not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Invalid/non-finite array shape {arr.shape}")
        w = arr.shape[-1]; ed = w if dim is None else int(dim)
        if not (0 < ed <= w): raise ValueError(f"Requested dim={ed} out of range [1, {w}]")
        sub = arr[:ed] if arr.ndim == 1 else arr[:, :ed]
        if arr.ndim == 1:
            nrm = float(np.linalg.norm(sub))
            return (sub / nrm).astype(np.float32) if nrm > 1e-12 else np.zeros((ed,), dtype=np.float32)
        norms = np.linalg.norm(sub, axis=-1, keepdims=True)
        return np.where(norms > 1e-12, sub / np.maximum(norms, np.float32(1e-12)), np.float32(0.0)).astype(np.float32)
    vals = _to_finite_float_list(vec); w = len(vals)
    if w == 0: raise ValueError("Cannot truncate/normalize an empty vector")
    ed = w if dim is None else int(dim)
    if not (0 < ed <= w): raise ValueError(f"Requested dim={ed} out of range [1, {w}]")
    sub = vals[:ed]; sq = sum(x * x for x in sub)
    return [0.0] * ed if sq <= 1e-24 else [x / math.sqrt(sq) for x in sub]


def cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    if _is_numpy_array(vec_a) and _is_numpy_array(vec_b):
        import numpy as np
        a, b = np.asarray(vec_a, dtype=np.float32).reshape(-1), np.asarray(vec_b, dtype=np.float32).reshape(-1)
        if a.size == 0 or a.size != b.size or not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
            raise ValueError(f"Invalid vector sizes/values: {a.size} vs {b.size}")
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return 0.0 if denom <= 1e-12 else max(-1.0, min(1.0, float(np.dot(a, b)) / denom))
    al, bl = _to_finite_float_list(vec_a), _to_finite_float_list(vec_b)
    if not al or len(al) != len(bl): raise ValueError(f"Vector length mismatch: {len(al)} vs {len(bl)}")
    denom = math.sqrt(sum(x * x for x in al) * sum(y * y for y in bl))
    return 0.0 if denom <= 1e-12 else max(-1.0, min(1.0, sum(x * y for x, y in zip(al, bl)) / denom))


def pack_binary_embedding(vec: Any, dim: int | None = None, *, as_int: bool = False) -> bytes | int:
    vals = _to_finite_float_list(vec); w = len(vals)
    if w == 0: raise ValueError("Cannot pack an empty embedding")
    ed = w if dim is None else int(dim)
    if not (0 < ed <= w): raise ValueError(f"Requested dim={ed} out of range [1, {w}]")
    buf = bytearray((ed + 7) // 8)
    for idx in range(ed):
        if vals[idx] > 0.0: buf[idx >> 3] |= 1 << (7 - (idx & 7))
    packed = bytes(buf)
    return int.from_bytes(packed, "big") if as_int else packed


def _coerce_bits_to_bytes(bits: Any) -> bytes:
    if isinstance(bits, (bytes, bytearray)): return bytes(bits)
    if isinstance(bits, memoryview): return bits.tobytes()
    if hasattr(bits, "tobytes") and _is_numpy_array(bits):
        import numpy as np; return np.asarray(bits, dtype=np.uint8).reshape(-1).tobytes()
    if isinstance(bits, Sequence) and not isinstance(bits, (str, bytes, bytearray)):
        return bytes(int(v) & 0xFF for v in bits)
    raise TypeError(f"Unsupported binary embedding type: {type(bits).__name__}")


def hamming_distance(bits_a: Any, bits_b: Any, *, n_bits: int | None = None) -> int:
    if isinstance(bits_a, int) and isinstance(bits_b, int):
        if bits_a < 0 or bits_b < 0: raise ValueError("Integer bitmasks must be non-negative")
        xv = bits_a ^ bits_b
        if n_bits is not None:
            if n_bits <= 0: raise ValueError(f"n_bits must be positive, got {n_bits}")
            xv &= (1 << int(n_bits)) - 1
        return int(xv.bit_count())
    ba, bb = _coerce_bits_to_bytes(bits_a), _coerce_bits_to_bytes(bits_b)
    if not ba or len(ba) != len(bb): raise ValueError(f"Binary embedding byte-length mismatch: {len(ba)} vs {len(bb)}")
    xv, tot = int.from_bytes(ba, "big") ^ int.from_bytes(bb, "big"), len(ba) * 8
    if n_bits is not None:
        if not (0 < (nb := int(n_bits)) <= tot): raise ValueError(f"n_bits ({nb}) must lie in [1, {tot}]")
        xv >>= (tot - nb)
    return int(xv.bit_count())


def hamming_similarity(bits_a: Any, bits_b: Any, *, n_bits: int | None = None) -> float:
    if isinstance(bits_a, int) and isinstance(bits_b, int):
        eb = int(n_bits) if n_bits is not None else ((max(bits_a.bit_length(), bits_b.bit_length(), 1) + 7) // 8) * 8
    else:
        ba, bb = _coerce_bits_to_bytes(bits_a), _coerce_bits_to_bytes(bits_b)
        if not ba or len(ba) != len(bb): raise ValueError(f"Binary embedding byte-length mismatch: {len(ba)} vs {len(bb)}")
        eb = len(ba) * 8 if n_bits is None else int(n_bits)
        if not (0 < eb <= len(ba) * 8): raise ValueError(f"n_bits ({eb}) out of range for {len(ba)} bytes")
    return max(0.0, min(1.0, 1.0 - float(hamming_distance(bits_a, bits_b, n_bits=eb)) / float(eb)))


_EMBED_NET_CLS: type | None = None


def _get_embed_net_cls() -> type:
    global _EMBED_NET_CLS
    if _EMBED_NET_CLS is not None: return _EMBED_NET_CLS
    import torch
    from torch import nn
    import torch.nn.functional as F

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__(); self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float(); return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight

    class _EmbedTransformerBlock(nn.Module):
        def __init__(self, cfg: EmbedConfig) -> None:
            super().__init__(); d = cfg.d_model
            self.n_heads, self.head_dim, self.scale = cfg.n_heads, cfg.head_dim, float(cfg.head_dim) ** -0.5
            self.attn_norm = _RMSNorm(d, eps=cfg.norm_eps)
            self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(d, d, bias=False) for _ in range(4))
            self.ffn_norm, self.ff1, self.ff1_bias = _RMSNorm(d, eps=cfg.norm_eps), nn.Linear(d, cfg.d_ff, bias=False), nn.Parameter(torch.zeros(cfg.d_ff))
            self.ff2, self.ff2_bias, self.drop = nn.Linear(cfg.d_ff, d, bias=False), nn.Parameter(torch.zeros(d)), nn.Dropout(cfg.dropout)
            rs = (2.0 * cfg.n_layers) ** -0.5; self.o_proj.weight.data.mul_(rs); self.ff2.weight.data.mul_(rs)

        def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
            b, l, d = x.shape; h = self.attn_norm(x)
            q, k, v = (p(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
            ctx = torch.matmul(torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias, dim=-1), v).transpose(1, 2).contiguous().view(b, l, d)
            x = x + self.drop(self.o_proj(ctx))
            return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.ffn_norm(x)) + self.ff1_bias))) + self.ff2_bias)

    class ShobdoEmbedNet(nn.Module):
        def __init__(self, config: EmbedConfig = EmbedConfig()) -> None:
            super().__init__(); self.config, d = config, config.d_model
            self.tok_emb = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=config.pad_id)
            self.emb_proj = nn.Linear(config.emb_dim, d, bias=False) if config.emb_dim != d else nn.Identity()
            self.pos_emb, self.emb_norm, self.emb_drop = nn.Embedding(config.max_seq_len, d), _RMSNorm(d, eps=config.norm_eps), nn.Dropout(config.dropout)
            self.layers = nn.ModuleList([_EmbedTransformerBlock(config) for _ in range(config.n_layers)])
            self.final_norm = _RMSNorm(d, eps=config.norm_eps)
            self.attn_pool_proj, self.attn_pool_score, self.mrl_proj = nn.Linear(d, d, bias=True), nn.Linear(d, 1, bias=False), nn.Linear(2 * d, d, bias=True)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, mrl_dim: int | None = None) -> torch.Tensor:
            if attention_mask is None: attention_mask = (input_ids != self.config.pad_id).long()
            pos_ids = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.long).clamp(max=self.config.max_seq_len - 1).unsqueeze(0)
            x = self.emb_drop(self.emb_norm(self.emb_proj(self.tok_emb(input_ids)) + self.pos_emb(pos_ids)))
            mf = attention_mask.float(); attn_bias = ((1.0 - mf) * -10000.0).unsqueeze(1).unsqueeze(1)
            for layer in self.layers: x = layer(x, attn_bias)
            x = self.final_norm(x); mc = mf.unsqueeze(-1)
            mean_pool = (x * mc).sum(dim=1) / mc.sum(dim=1).clamp(min=1.0)
            pw = torch.softmax(self.attn_pool_score(torch.tanh(self.attn_pool_proj(x))).squeeze(-1) + (1.0 - mf) * -10000.0, dim=-1).unsqueeze(-1)
            emb = self.mrl_proj(torch.cat((mean_pool, (x * pw).sum(dim=1)), dim=-1))
            if mrl_dim is not None: emb = emb[:, : int(mrl_dim)]
            return F.normalize(emb.float(), p=2, dim=-1, eps=1e-12)

        def encode_mrl(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict[int, torch.Tensor]:
            full = self.forward(input_ids, attention_mask)
            return {d: full if d == self.config.d_model else F.normalize(full[:, :d], p=2, dim=-1, eps=1e-12) for d in self.config.mrl_dims}

    _EMBED_NET_CLS = ShobdoEmbedNet
    return _EMBED_NET_CLS


def build_embed_model(config: EmbedConfig | None = None) -> Any: return _get_embed_net_cls()(config or EmbedConfig())
def count_parameters(model: Any) -> int: return int(sum(int(p.numel()) for p in model.parameters()))


__all__ = ["build_embed_model", "cosine_similarity", "count_parameters", "encode_batch_ids", "encode_text_ids",
           "hamming_distance", "hamming_similarity", "normalize_embed_text", "pack_binary_embedding", "truncate_and_normalize"]
