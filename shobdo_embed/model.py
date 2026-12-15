"""Shobdo Embed v1.0 normalizer, deterministic tokenizer, Matryoshka/binary math, and lazy PyTorch network.

License: Apache-2.0
Zero top-level heavy dependencies: works in pure Python 3.10+ with optional NumPy/PyTorch acceleration.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import math
import re
from typing import Any
import unicodedata

from shobdo_embed.config import EmbedConfig

_NUKTA_COMPOSE: tuple[tuple[str, str], ...] = (
    ("\u09a1\u09bc", "\u09dc"),
    ("\u09a2\u09bc", "\u09dd"),
    ("\u09af\u09bc", "\u09df"),
    ("\u09c7\u09be", "\u09cb"),
    ("\u09c7\u09d7", "\u09cc"),
)

_ZERO_WIDTH_STRIP = str.maketrans("", "", "\u200b\ufeff\u00ad")
_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_\u0980-\u09ff]+|[^\s]")

_EXACT_CHAR_LIST: tuple[str, ...] = (
    tuple(chr(cp) for cp in range(32, 127))
    + tuple(chr(cp) for cp in range(0x0980, 0x0A00))
    + ("\u0964", "\u0965")
)
_EXACT_CHAR_OFFSET = 16
_HASH_BUCKET_OFFSET = 256
_EXACT_CHAR_TO_ID: dict[str, int] = {
    ch: _EXACT_CHAR_OFFSET + idx for idx, ch in enumerate(_EXACT_CHAR_LIST)
}


def normalize_embed_text(text: str) -> str:
    """Deterministic Bangla/Banglish NFKC+NFC normalizer with nukta composition and whitespace folding."""
    raw = "" if text is None else str(text)
    if not raw:
        return ""
    norm = unicodedata.normalize("NFKC", raw).translate(_ZERO_WIDTH_STRIP)
    if not norm.isascii():
        norm = unicodedata.normalize("NFC", norm)
        if "\u09bc" in norm or "\u09c7" in norm:
            for src, dst in _NUKTA_COMPOSE:
                if src in norm:
                    norm = norm.replace(src, dst)
    norm = norm.lower()
    return " ".join(norm.split())


def _hash_token_id(key: str, vocab_size: int) -> int:
    span = max(1, int(vocab_size) - _HASH_BUCKET_OFFSET)
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    return _HASH_BUCKET_OFFSET + (val % span)


def _char_to_id(ch: str, vocab_size: int) -> int:
    cid = _EXACT_CHAR_TO_ID.get(ch)
    if cid is not None and cid < _HASH_BUCKET_OFFSET:
        return cid
    return _hash_token_id(f"c:{ch}", vocab_size)


def _tokenize_word_piece_ids(word: str, cfg: EmbedConfig) -> list[int]:
    v = cfg.vocab_size
    n = len(word)
    if n == 1:
        return [_char_to_id(word, v)]
    ids: list[int] = [_hash_token_id(f"w:{word}", v)]
    if n == 2:
        ids.append(_char_to_id(word[0], v))
        ids.append(_char_to_id(word[1], v))
        return ids

    bounded = f"<{word}>"
    n_min = max(2, cfg.char_ngram_min)
    n_max = max(n_min, min(cfg.char_ngram_max, len(bounded)))
    # Emit compact prefix/suffix + strided interior subword n-grams so long docs fit 256 tokens.
    if n <= 5:
        for size in range(n_min, min(4, n_max) + 1):
            step = 1 if size == 3 else 2
            for start in range(0, len(bounded) - size + 1, step):
                ids.append(_hash_token_id(f"g{size}:{bounded[start : start + size]}", v))
                if len(ids) >= 6:
                    return ids
    else:
        ids.append(_hash_token_id(f"gp:{bounded[:4]}", v))
        ids.append(_hash_token_id(f"gs:{bounded[-4:]}", v))
        for start in range(1, len(bounded) - 3, 2):
            ids.append(_hash_token_id(f"g3:{bounded[start : start + 3]}", v))
            if len(ids) >= 7:
                break
    return ids


def encode_text_ids(
    text: str,
    config: EmbedConfig | None = None,
    *,
    max_seq_len: int | None = None,
    pad_to_max: bool = True,
) -> tuple[list[int], list[int]]:
    """Deterministically tokenize normalized text into `(input_ids, attention_mask)`.

    Usable identically in pure-Python fallback, PyTorch training, and ONNX Runtime inference.
    """
    cfg = config or EmbedConfig()
    eff_max = cfg.max_seq_len if max_seq_len is None else int(max_seq_len)
    if eff_max < 4:
        raise ValueError(f"max_seq_len must be >= 4, got {eff_max}")
    norm = normalize_embed_text(text)
    limit = eff_max - 2
    content_ids: list[int] = []
    if norm:
        for tok in _TOKEN_SPLIT_RE.findall(norm):
            content_ids.extend(_tokenize_word_piece_ids(tok, cfg))
            if len(content_ids) >= limit:
                content_ids = content_ids[:limit]
                break
    ids = [cfg.bos_id, *content_ids, cfg.eos_id]
    mask = [1] * len(ids)
    if pad_to_max and len(ids) < eff_max:
        pad_count = eff_max - len(ids)
        ids.extend([cfg.pad_id] * pad_count)
        mask.extend([0] * pad_count)
    return ids, mask


def encode_batch_ids(
    texts: Sequence[str],
    config: EmbedConfig | None = None,
    *,
    max_seq_len: int | None = None,
    pad_to_max: bool = False,
) -> tuple[list[list[int]], list[list[int]]]:
    """Encode a batch of texts into rectangular `(input_ids, attention_mask)` lists."""
    cfg = config or EmbedConfig()
    eff_max = cfg.max_seq_len if max_seq_len is None else int(max_seq_len)
    if not texts:
        return [], []
    raw_pairs = [
        encode_text_ids(t, cfg, max_seq_len=eff_max, pad_to_max=False)
        for t in texts
    ]
    target_len = eff_max if pad_to_max else max(len(ids) for ids, _ in raw_pairs)
    target_len = max(2, min(eff_max, target_len))
    batch_ids: list[list[int]] = []
    batch_mask: list[list[int]] = []
    for ids, mask in raw_pairs:
        if len(ids) < target_len:
            pad_n = target_len - len(ids)
            batch_ids.append(ids + [cfg.pad_id] * pad_n)
            batch_mask.append(mask + [0] * pad_n)
        else:
            batch_ids.append(ids[:target_len])
            batch_mask.append(mask[:target_len])
    return batch_ids, batch_mask


def _is_numpy_array(obj: Any) -> bool:
    return type(obj).__module__.startswith("numpy") and hasattr(obj, "ndim")


def _to_finite_float_list(vec: Any) -> list[float]:
    raw = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    out: list[float] = []
    for i, val in enumerate(raw):
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite vector element at index {i}: {val!r}")
        out.append(fv)
    return out


def truncate_and_normalize(vec: Any, dim: int | None = None) -> Any:
    """Truncate a Matryoshka embedding to `dim` dimensions and apply L2 normalization.

    Works on 1D Python sequences (returns `list[float]`) and 1D/2D NumPy arrays
    (returns `np.ndarray` float32). Zero vectors remain all-zeros safely without NaN.
    """
    if _is_numpy_array(vec):
        import numpy as np

        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim not in (1, 2) or arr.shape[-1] == 0:
            raise ValueError(f"Expected 1D/2D non-empty array, got shape {arr.shape}")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Non-finite float encountered in embedding array")
        width = arr.shape[-1]
        eff_dim = width if dim is None else int(dim)
        if eff_dim <= 0 or eff_dim > width:
            raise ValueError(f"Requested dim={eff_dim} out of range [1, {width}]")
        sub = arr[:eff_dim] if arr.ndim == 1 else arr[:, :eff_dim]
        if arr.ndim == 1:
            norm = float(np.linalg.norm(sub))
            return (sub / norm).astype(np.float32) if norm > 1e-12 else np.zeros((eff_dim,), dtype=np.float32)
        norms = np.linalg.norm(sub, axis=-1, keepdims=True)
        safe = np.where(norms > 1e-12, sub / np.maximum(norms, np.float32(1e-12)), np.float32(0.0))
        return safe.astype(np.float32)

    vals = _to_finite_float_list(vec)
    width = len(vals)
    if width == 0:
        raise ValueError("Cannot truncate/normalize an empty vector")
    eff_dim = width if dim is None else int(dim)
    if eff_dim <= 0 or eff_dim > width:
        raise ValueError(f"Requested dim={eff_dim} out of range [1, {width}]")
    sub_list = vals[:eff_dim]
    sq = sum(x * x for x in sub_list)
    if sq <= 1e-24:
        return [0.0] * eff_dim
    inv = 1.0 / math.sqrt(sq)
    return [x * inv for x in sub_list]


def cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    """Compute cosine similarity between two equal-length 1D vectors in [-1.0, 1.0]."""
    if _is_numpy_array(vec_a) and _is_numpy_array(vec_b):
        import numpy as np

        a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
        b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
        if a.size == 0 or a.size != b.size:
            raise ValueError(f"Vector length mismatch: {a.size} vs {b.size}")
        if not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
            raise ValueError("Non-finite float in cosine_similarity input")
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-12:
            return 0.0
        val = float(np.dot(a, b)) / denom
        return max(-1.0, min(1.0, val))

    a_list = _to_finite_float_list(vec_a)
    b_list = _to_finite_float_list(vec_b)
    if not a_list or len(a_list) != len(b_list):
        raise ValueError(f"Vector length mismatch: {len(a_list)} vs {len(b_list)}")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a_list, b_list):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na * nb)
    if denom <= 1e-12:
        return 0.0
    val = dot / denom
    return max(-1.0, min(1.0, val))


def pack_binary_embedding(
    vec: Any,
    dim: int | None = None,
    *,
    as_int: bool = False,
) -> bytes | int:
    """Pack float embedding signs (> 0.0) into MSB-first uint8 bytes (or Python int bitmask)."""
    vals = _to_finite_float_list(vec)
    width = len(vals)
    if width == 0:
        raise ValueError("Cannot pack an empty embedding")
    eff_dim = width if dim is None else int(dim)
    if eff_dim <= 0 or eff_dim > width:
        raise ValueError(f"Requested dim={eff_dim} out of range [1, {width}]")

    n_bytes = (eff_dim + 7) // 8
    buf = bytearray(n_bytes)
    for idx in range(eff_dim):
        if vals[idx] > 0.0:
            buf[idx >> 3] |= 1 << (7 - (idx & 7))
    packed = bytes(buf)
    if as_int:
        return int.from_bytes(packed, "big")
    return packed


def _coerce_bits_to_bytes(bits: Any) -> bytes:
    if isinstance(bits, (bytes, bytearray)):
        return bytes(bits)
    if isinstance(bits, memoryview):
        return bits.tobytes()
    if hasattr(bits, "tobytes") and _is_numpy_array(bits):
        import numpy as np

        arr = np.asarray(bits, dtype=np.uint8).reshape(-1)
        return arr.tobytes()
    if isinstance(bits, Sequence) and not isinstance(bits, (str, bytes, bytearray)):
        return bytes(int(v) & 0xFF for v in bits)
    raise TypeError(f"Unsupported binary embedding type: {type(bits).__name__}")


def hamming_distance(
    bits_a: Any,
    bits_b: Any,
    *,
    n_bits: int | None = None,
) -> int:
    """Compute exact bitwise Hamming distance between packed uint8 bytes or integer bitmasks."""
    if isinstance(bits_a, int) and isinstance(bits_b, int):
        if bits_a < 0 or bits_b < 0:
            raise ValueError("Integer bitmasks must be non-negative")
        xor_val = bits_a ^ bits_b
        if n_bits is not None:
            if n_bits <= 0:
                raise ValueError(f"n_bits must be positive, got {n_bits}")
            xor_val &= (1 << int(n_bits)) - 1
        return int(xor_val.bit_count())

    ba = _coerce_bits_to_bytes(bits_a)
    bb = _coerce_bits_to_bytes(bits_b)
    if not ba or len(ba) != len(bb):
        raise ValueError(f"Binary embedding byte-length mismatch: {len(ba)} vs {len(bb)}")
    ia = int.from_bytes(ba, "big")
    ib = int.from_bytes(bb, "big")
    xor_val = ia ^ ib
    total_bits = len(ba) * 8
    if n_bits is not None:
        nb = int(n_bits)
        if nb <= 0 or nb > total_bits:
            raise ValueError(f"n_bits ({nb}) must lie in [1, {total_bits}]")
        shift = total_bits - nb
        xor_val >>= shift
    return int(xor_val.bit_count())


def hamming_similarity(
    bits_a: Any,
    bits_b: Any,
    *,
    n_bits: int | None = None,
) -> float:
    """Compute normalized bitwise Hamming similarity in [0.0, 1.0] (1.0 = identical bits)."""
    if isinstance(bits_a, int) and isinstance(bits_b, int):
        if n_bits is not None:
            eff_bits = int(n_bits)
        else:
            max_len = max(bits_a.bit_length(), bits_b.bit_length(), 1)
            eff_bits = ((max_len + 7) // 8) * 8
    else:
        ba = _coerce_bits_to_bytes(bits_a)
        bb = _coerce_bits_to_bytes(bits_b)
        if not ba or len(ba) != len(bb):
            raise ValueError(f"Binary embedding byte-length mismatch: {len(ba)} vs {len(bb)}")
        eff_bits = len(ba) * 8 if n_bits is None else int(n_bits)
        if eff_bits <= 0 or eff_bits > len(ba) * 8:
            raise ValueError(f"n_bits ({eff_bits}) out of range for {len(ba)} bytes")

    dist = hamming_distance(bits_a, bits_b, n_bits=eff_bits)
    sim = 1.0 - (float(dist) / float(eff_bits))
    return max(0.0, min(1.0, sim))


# ---------------------------------------------------------------------------
# Lazy PyTorch ShobdoEmbedNet (Pre-Norm RMSNorm Transformer + Mean/Attn Pool)
# ---------------------------------------------------------------------------

_EMBED_NET_CLS: type | None = None


def _get_embed_net_cls() -> type:
    global _EMBED_NET_CLS
    if _EMBED_NET_CLS is not None:
        return _EMBED_NET_CLS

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

    class _EmbedTransformerBlock(nn.Module):
        """Pre-Norm RMSNorm Bidirectional Transformer Block with MatMul-INT8-friendly Linears."""

        def __init__(self, cfg: EmbedConfig) -> None:
            super().__init__()
            d = cfg.d_model
            self.n_heads = cfg.n_heads
            self.head_dim = cfg.head_dim
            self.scale = float(cfg.head_dim) ** -0.5

            self.attn_norm = _RMSNorm(d, eps=cfg.norm_eps)
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

            self.ffn_norm = _RMSNorm(d, eps=cfg.norm_eps)
            self.ff1 = nn.Linear(d, cfg.d_ff, bias=False)
            self.ff1_bias = nn.Parameter(torch.zeros(cfg.d_ff))
            self.ff2 = nn.Linear(cfg.d_ff, d, bias=False)
            self.ff2_bias = nn.Parameter(torch.zeros(d))
            self.drop = nn.Dropout(cfg.dropout)

            res_scale = (2.0 * cfg.n_layers) ** -0.5
            self.o_proj.weight.data.mul_(res_scale)
            self.ff2.weight.data.mul_(res_scale)

        def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
            # x: [B, L, D], attn_bias: [B, 1, 1, L] (0.0 for valid, -1e4 for pad)
            b, seq_len, d = x.shape
            h = self.attn_norm(x)
            q = self.q_proj(h).view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            scores = scores + attn_bias
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, seq_len, d)
            x = x + self.drop(self.o_proj(ctx))

            ff_h = F.gelu(self.ff1(self.ffn_norm(x)) + self.ff1_bias)
            ff_out = self.ff2(self.drop(ff_h)) + self.ff2_bias
            x = x + self.drop(ff_out)
            return x

    class ShobdoEmbedNet(nn.Module):
        """Matryoshka Sentence Embedder: Pre-Norm RMSNorm Transformer + Mean/Attn Pool + MRL L2 Proj."""

        def __init__(self, config: EmbedConfig = EmbedConfig()) -> None:
            super().__init__()
            self.config = config
            d = config.d_model
            self.tok_emb = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=config.pad_id)
            self.emb_proj = (
                nn.Linear(config.emb_dim, d, bias=False)
                if config.emb_dim != d
                else nn.Identity()
            )
            self.pos_emb = nn.Embedding(config.max_seq_len, d)
            self.emb_norm = _RMSNorm(d, eps=config.norm_eps)
            self.emb_drop = nn.Dropout(config.dropout)

            self.layers = nn.ModuleList(
                [_EmbedTransformerBlock(config) for _ in range(config.n_layers)]
            )
            self.final_norm = _RMSNorm(d, eps=config.norm_eps)

            self.attn_pool_proj = nn.Linear(d, d, bias=True)
            self.attn_pool_score = nn.Linear(d, 1, bias=False)
            self.mrl_proj = nn.Linear(2 * d, d, bias=True)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            *,
            mrl_dim: int | None = None,
        ) -> torch.Tensor:
            """Encode `[B, L]` token IDs into L2-normalized `[B, d_model]` (or `mrl_dim`) embeddings."""
            if attention_mask is None:
                attention_mask = (input_ids != self.config.pad_id).long()
            seq_len = input_ids.shape[1]
            pos_ids = (
                torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
                .clamp(max=self.config.max_seq_len - 1)
                .unsqueeze(0)
            )
            tok_h = self.emb_proj(self.tok_emb(input_ids))
            x = self.emb_drop(self.emb_norm(tok_h + self.pos_emb(pos_ids)))

            mask_f = attention_mask.float()
            attn_bias = ((1.0 - mask_f) * -10000.0).unsqueeze(1).unsqueeze(1)
            for layer in self.layers:
                x = layer(x, attn_bias)
            x = self.final_norm(x)

            mask_col = mask_f.unsqueeze(-1)
            denom = mask_col.sum(dim=1).clamp(min=1.0)
            mean_pool = (x * mask_col).sum(dim=1) / denom

            pool_logits = self.attn_pool_score(torch.tanh(self.attn_pool_proj(x))).squeeze(-1)
            pool_logits = pool_logits + (1.0 - mask_f) * -10000.0
            pool_weights = torch.softmax(pool_logits, dim=-1).unsqueeze(-1)
            attn_pool = (x * pool_weights).sum(dim=1)

            pooled = torch.cat((mean_pool, attn_pool), dim=-1)
            emb = self.mrl_proj(pooled)
            if mrl_dim is not None:
                emb = emb[:, : int(mrl_dim)]
            return F.normalize(emb.float(), p=2, dim=-1, eps=1e-12)

        def encode_mrl(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> dict[int, torch.Tensor]:
            """Return L2-normalized embeddings for every Matryoshka dimension in `config.mrl_dims`."""
            full = self.forward(input_ids, attention_mask)
            out: dict[int, torch.Tensor] = {}
            for dim in self.config.mrl_dims:
                if dim == self.config.d_model:
                    out[dim] = full
                else:
                    out[dim] = F.normalize(full[:, :dim], p=2, dim=-1, eps=1e-12)
            return out

    _EMBED_NET_CLS = ShobdoEmbedNet
    return _EMBED_NET_CLS


def build_embed_model(config: EmbedConfig | None = None) -> Any:
    """Instantiate a PyTorch ShobdoEmbedNet (lazy-imports torch only when called)."""
    cfg = config or EmbedConfig()
    cls = _get_embed_net_cls()
    return cls(cfg)


def count_parameters(model: Any) -> int:
    """Return total trainable + non-trainable parameter count of a PyTorch model."""
    return int(sum(int(p.numel()) for p in model.parameters()))


__all__ = [
    "build_embed_model",
    "cosine_similarity",
    "count_parameters",
    "encode_batch_ids",
    "encode_text_ids",
    "hamming_distance",
    "hamming_similarity",
    "normalize_embed_text",
    "pack_binary_embedding",
    "truncate_and_normalize",
]
