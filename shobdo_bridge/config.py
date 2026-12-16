"""Configuration, byte budgets, tokenization & binary quantization math for Shobdo Bridge v1.0."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

MAX_BRIDGE_AUDIO_BYTES = 4_500_000
MAX_BRIDGE_VISION_BYTES = 5_000_000
MAX_BRIDGE_TEXT_BYTES = 5_000_000
MAX_BRIDGE_TOTAL_BYTES = 15_000_000
MAX_BRIDGE_PARITY_ERR = 1e-4
BRIDGE_ONNX_OPSET = 17
BRIDGE_MRL_DIMS: tuple[int, ...] = (64, 128, 256, 384)
DEFAULT_BRIDGE_DIM = 384


@dataclass(frozen=True)
class BridgeConfig:
    """Immutable tri-modal architecture config for Shobdo Bridge v1.0."""

    embed_dim: int = 384
    mrl_dims: tuple[int, ...] = BRIDGE_MRL_DIMS
    # Audio tower (40-bin log-mel -> SE-TDNN -> ASP -> 384-d)
    sample_rate: int = 16000
    n_mels: int = 40
    audio_channels: int = 192
    audio_se_bottleneck: int = 48
    audio_dilations: tuple[int, ...] = (1, 2)
    # Vision tower (1x48xW doc/scene grayscale -> Conv stem -> GatedMLP -> AttPool -> 384-d)
    vision_height: int = 48
    vision_max_w: int = 512
    vision_channels: tuple[int, int, int] = (48, 96, 192)
    vision_layers: int = 2
    # Text tower (Byte+Char3Gram -> Causal/Bi Encoder -> MeanPool -> 384-d)
    byte_vocab_size: int = 260
    ngram_buckets: int = 4096
    max_seq_len: int = 128
    text_d_model: int = 192
    text_emb_dim: int = 64
    text_layers: int = 3
    text_d_ff: int = 512
    dropout: float = 0.05

    def __post_init__(self) -> None:
        if tuple(sorted(self.mrl_dims)) != tuple(self.mrl_dims) or self.mrl_dims[-1] != self.embed_dim:
            raise ValueError(f"Invalid mrl_dims={self.mrl_dims!r} for embed_dim={self.embed_dim}")
        if self.audio_channels < 32 or self.text_d_model < 64 or self.vision_height != 48:
            raise ValueError("Invalid BridgeConfig architecture dimensions")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["mrl_dims"] = list(self.mrl_dims)
        out["audio_dilations"] = list(self.audio_dilations)
        out["vision_channels"] = list(self.vision_channels)
        return out


def l2_normalize_py(vec: Sequence[float], dim: int | None = None) -> list[float]:
    sub = [float(x) for x in (vec[:dim] if dim is not None else vec)]
    nrm = math.sqrt(sum(x * x for x in sub))
    if nrm <= 1e-12 or not math.isfinite(nrm):
        return [0.0] * len(sub)
    return [x / nrm for x in sub]


def cosine_similarity_py(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    na = math.sqrt(sum(float(a[i]) * float(a[i]) for i in range(n)))
    nb = math.sqrt(sum(float(b[i]) * float(b[i]) for i in range(n)))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, sum(float(a[i]) * float(b[i]) for i in range(n)) / (na * nb)))


def pack_binary_code_py(vec: Sequence[float]) -> bytes:
    """Pack sign bits into 1-bit packed bytes (MSB first per byte)."""
    n_bytes = (len(vec) + 7) // 8
    out = bytearray(n_bytes)
    for idx, val in enumerate(vec):
        if float(val) >= 0.0:
            out[idx >> 3] |= 1 << (7 - (idx & 7))
    return bytes(out)


def hamming_similarity_py(a: bytes, b: bytes) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    diff = sum((a[i] ^ b[i]).bit_count() for i in range(n))
    total = float(n * 8)
    return 1.0 - 2.0 * (diff / total)


def encode_bridge_text(text: str, config: BridgeConfig | None = None) -> tuple[list[int], list[int], list[int]]:
    """Deterministically encode UTF-8 text into `(byte_ids, ngram_ids, attn_mask)` with Bengali digit folding."""
    import unicodedata

    c = config or BridgeConfig()
    norm = unicodedata.normalize("NFC", str(text or "")).strip()
    norm = "".join(chr(ord("0") + (ord(ch) - 0x09E6)) if "\u09E6" <= ch <= "\u09EF" else ch for ch in norm)
    raw = norm.encode("utf-8")[: c.max_seq_len - 2]
    b_ids = [1] + [b + 4 for b in raw] + [2]

    # Rolling 3-byte FNV-1a character n-gram hash into ngram_buckets
    ng_ids = [0] * len(b_ids)
    for idx in range(len(b_ids)):
        w0 = b_ids[idx - 1] if idx > 0 else 0
        w1 = b_ids[idx]
        w2 = b_ids[idx + 1] if idx + 1 < len(b_ids) else 0
        h = 2166136261
        for x in (w0, w1, w2):
            h ^= x
            h = (h * 16777619) & 0xFFFFFFFF
        ng_ids[idx] = 1 + (h % (c.ngram_buckets - 1))

    mask = [1] * len(b_ids)
    while len(b_ids) < c.max_seq_len:
        b_ids.append(0)
        ng_ids.append(0)
        mask.append(0)
    return b_ids[: c.max_seq_len], ng_ids[: c.max_seq_len], mask[: c.max_seq_len]


def estimate_bridge_param_counts(config: BridgeConfig | None = None) -> dict[str, int]:
    """Exact trainable parameter counts for all three Shobdo Bridge towers."""
    c = config or BridgeConfig()
    d = c.embed_dim

    # 1. Audio tower
    ca, se, na = c.audio_channels, c.audio_se_bottleneck, len(c.audio_dilations)
    a_stem = (c.n_mels * 5 * ca + ca) + ca
    a_blk = (ca * ca + ca) + (ca * 3 + ca) + ca + (ca * ca + ca) + (ca * se + se) + (se * ca + ca) + ca
    a_mfa = (na * ca) * (2 * ca) + 2 * ca + 2 * ca
    a_asp = ((2 * ca) * (2 * se) + 2 * se) + ((2 * se) * (2 * ca) + 2 * ca)
    a_proj = (4 * ca) + (4 * ca) * d + d
    audio_p = int(a_stem + na * a_blk + a_mfa + a_asp + a_proj)

    # 2. Vision tower
    c1, c2, c3 = c.vision_channels
    v_stem = (
        (1 * 9 * c1 + c1) + c1
        + (c1 * 9 * c2 + c2) + c2
        + (c2 * 9 * c3 + c3) + c3
    )
    v_blk = (c3 * 5 + c3) + c3 + (c3 * (2 * c3) + 2 * c3) + ((2 * c3) * c3 + c3) + c3
    v_att = (c3 * (c3 // 2) + c3 // 2) + ((c3 // 2) * c3 + c3)
    v_proj = (2 * c3) + (2 * c3) * d + d
    vision_p = int(v_stem + c.vision_layers * v_blk + v_att + v_proj)

    # 3. Text tower
    dt, de, ft = c.text_d_model, c.text_emb_dim, c.text_d_ff
    t_emb = (c.byte_vocab_size * dt) + (c.ngram_buckets * de) + (de * dt + dt) + dt
    t_blk = (dt * 3 + dt) + dt + (dt * dt + dt) + (dt * ft + ft) + (ft * dt + dt) + 2 * dt
    t_att = (dt * (dt // 2) + dt // 2) + ((dt // 2) * dt + dt)
    t_proj = (2 * dt) + (2 * dt) * d + d
    text_p = int(t_emb + c.text_layers * t_blk + t_att + t_proj)

    return {"audio": audio_p, "vision": vision_p, "text": text_p, "total": audio_p + vision_p + text_p}


def estimate_bridge_int8_bytes(config: BridgeConfig | None = None) -> dict[str, int]:
    """Conservative Selective-INT8 ONNX byte estimates (MatMul INT8, Conv/Emb/Proj FP32)."""
    p = estimate_bridge_param_counts(config)
    # Roughly ~1.5-2.0x compressed overall cleanly bounded below all caps
    return {
        "audio": int(p["audio"] * 1.9 + 50_000),
        "vision": int(p["vision"] * 2.1 + 50_000),
        "text": int(p["text"] * 2.3 + 50_000),
        "total": int(p["audio"] * 1.9 + p["vision"] * 2.1 + p["text"] * 2.3 + 150_000),
    }
