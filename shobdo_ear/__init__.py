"""Shobdo Ear: Ultra-compact (<25 MB INT8) cache-aware streaming Bangla+Banglish ASR."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class EarConfig:
    sample_rate: int = 16000
    n_mels: int = 80
    win_length: int = 400
    hop_length: int = 160
    n_fft: int = 512
    preemph: float = 0.97
    d_model: int = 256
    num_layers: int = 14
    num_heads: int = 4
    d_ff: int = 896
    conv_kernel: int = 9
    vocab_size: int = 1025  # 1024 BPE + <blank>=0
    chunk_mel_frames: int = 32  # 320 ms chunk -> 4 enc frames at 8x subsampling
    left_context_frames: int = 64  # 5.12 s rolling left context
    sc_ctc_layers: tuple[int, ...] = (5, 10)
    dropout: float = 0.1

    def cache_shapes(self) -> dict[str, tuple[int, ...]]:
        head_dim = self.d_model // self.num_heads
        c_stem = self.d_model // 2
        f1 = (self.n_mels + 1) // 2
        f2 = (f1 + 1) // 2
        return {
            "cache_k": (self.num_layers, 1, self.num_heads, self.left_context_frames, head_dim),
            "cache_v": (self.num_layers, 1, self.num_heads, self.left_context_frames, head_dim),
            "cache_conv": (self.num_layers, 1, self.d_model, self.conv_kernel - 1),
            "cache_len": (1,),
            "cache_s1": (1, 1, 2, self.n_mels),
            "cache_s2": (1, c_stem, 2, f1),
            "cache_s3": (1, c_stem, 2, f2),
        }

    def cache_ram_bytes(self, dtype_bytes: int = 2) -> int:
        tot = 0
        for shp in self.cache_shapes().values():
            n = 1
            for d in shp:
                n *= d
            tot += n * dtype_bytes
        return tot

    def to_dict(self) -> dict:
        return asdict(self)


def route_to_sense_mode(transcript: str, dialect_hint: bool = False) -> str:
    """Auto-route committed Ear transcript into the optimal SenseONNX mode."""
    if dialect_hint:
        return "<dialect>"
    letters = [ch for ch in transcript if ch.isalpha()]
    if not letters:
        return "<fix>"
    latin = sum(1 for ch in letters if ch.isascii())
    ratio = latin / float(len(letters))
    if ratio > 0.70:
        return "<bn>"
    if ratio >= 0.05:
        return "<mix>"
    return "<fix>"
