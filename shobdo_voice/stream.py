"""Hierarchical chunker, lookahead duration trimming, and 16 ms raised-cosine crossfade for Voice v2 streaming."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from .text import phonemize, split_utterances


@dataclass(frozen=True)
class StreamingChunk:
    index: int
    text: str
    full_text_with_lookahead: str
    lookahead_tokens: int
    is_final: bool


def plan_streaming_chunks(
    text: str,
    *,
    max_tokens: int = 200,
    lookahead_words: int = 2,
    rules: str = "v2",
    normalize: bool = True,
) -> list[StreamingChunk]:
    """Split text into <=max_tokens chunks, appending lookahead words from chunk i+1 for prosodic continuity."""
    base = split_utterances(text, max_tokens=max_tokens, rules=rules, normalize=normalize)
    if not base:
        return []
    out: list[StreamingChunk] = []
    for i, chunk in enumerate(base):
        is_final = i == len(base) - 1
        if is_final or lookahead_words <= 0:
            out.append(StreamingChunk(i, chunk, chunk, 0, is_final))
            continue
        nxt_words = base[i + 1].split()[:lookahead_words]
        la_str = " ".join(nxt_words)
        combined = f"{chunk} {la_str}".strip()
        try:
            n_base = len(phonemize(chunk, rules=rules, normalize=normalize).ids)
            n_comb = len(phonemize(combined, rules=rules, normalize=normalize).ids)
            la_toks = max(0, n_comb - n_base)
        except ValueError:
            la_toks = 0
            combined = chunk
        out.append(StreamingChunk(i, chunk, combined, la_toks, False))
    return out


def trim_lookahead_samples(pcm: Sequence[float], durations: Sequence[int], lookahead_tokens: int, hop: int = 256) -> list[float]:
    """Trim lookahead trailing token frames cleanly using model-predicted per-token durations."""
    buf = list(pcm)
    if lookahead_tokens <= 0 or not durations:
        return buf
    keep_toks = max(1, len(durations) - int(lookahead_tokens))
    keep_samples = int(sum(int(d) for d in durations[:keep_toks])) * int(hop)
    return buf[: min(len(buf), keep_samples)]


def crossfade_chunks(chunks: Sequence[Sequence[float]], sample_rate: int = 24000, crossfade_ms: float = 16.0) -> list[float]:
    """Stitch streaming PCM chunks with raised-cosine equal-sum crossfade (zero boundary clicks)."""
    if not chunks:
        return []
    fade_n = max(0, int(round(sample_rate * crossfade_ms / 1000.0)))
    out = list(chunks[0])
    for nxt_seq in chunks[1:]:
        nxt = list(nxt_seq)
        if not nxt:
            continue
        n_ov = min(fade_n, len(out), len(nxt))
        if n_ov <= 0:
            out.extend(nxt)
            continue
        start = len(out) - n_ov
        for k in range(n_ov):
            w_in = 0.5 * (1.0 - math.cos(math.pi * (k + 0.5) / n_ov))
            out[start + k] = out[start + k] * (1.0 - w_in) + nxt[k] * w_in
        out.extend(nxt[n_ov:])
    return out
