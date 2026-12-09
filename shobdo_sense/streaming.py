"""Unbounded-length Sense v2 streaming with Myers/LCS word-overlap stitching and document-level RegionEMA."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import re

from shobdo_sense.frontend import MODE_DIALECT, encode_source_chunks

REGIONS = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
_REGION_PREFIX_RE = re.compile(r"^\[([A-Za-z]+)\]\s*")


class RegionEMA:
    """Document-level exponential moving average over Loop-2 dialect region logits."""

    def __init__(self, decay: float = 0.65, regions: Sequence[str] = REGIONS):
        self.decay = float(decay)
        self.regions = tuple(regions)
        self.scores: list[float] | None = None

    def update(self, logits: Sequence[float]) -> list[float]:
        vals = [float(x) for x in logits[: len(self.regions)]]
        if self.scores is None:
            self.scores = vals
        else:
            d = self.decay
            self.scores = [d * prev + (1.0 - d) * cur for prev, cur in zip(self.scores, vals)]
        return list(self.scores)

    def top_region(self) -> str | None:
        if not self.scores:
            return None
        best_i = max(range(len(self.scores)), key=self.scores.__getitem__)
        return self.regions[best_i]


def stitch_overlap_words(left: str, right: str, max_overlap_words: int = 16) -> str:
    """Align overlapping chunk boundaries on word tokens (zero dropped or duplicated boundary words)."""
    lw = left.split()
    rw = right.split()
    if not lw:
        return right.strip()
    if not rw:
        return left.strip()
    max_k = min(max_overlap_words, len(lw), len(rw))
    # Exact suffix-prefix match first (longest first)
    for k in range(max_k, 0, -1):
        if lw[-k:] == rw[:k]:
            return " ".join(lw + rw[k:])
    # Fuzzy Myers/LCS fallback allowing 1-token edit within the overlap tail
    best_k, best_score = 0, 0.0
    for k in range(max_k, 1, -1):
        matches = sum(1 for a, b in zip(lw[-k:], rw[:k]) if a == b)
        ratio = matches / float(k)
        if ratio >= 0.67 and ratio > best_score:
            best_score, best_k = ratio, k
    if best_k > 0:
        return " ".join(lw + rw[best_k:])
    return " ".join(lw + rw)


@dataclass(frozen=True)
class StreamResult:
    text: str
    chunks: list[str]
    region: str | None
    region_scores: list[float] | None


def stream_chunks(
    text: str,
    mode: str,
    run_chunk_fn: Callable[[str, str], str | tuple[str, Sequence[float] | None]],
    *,
    chunk_chars: int = 220,
    overlap_chars: int = 36,
    max_len: int = 384,
) -> StreamResult:
    """Stream arbitrary-length text through chunked Sense inference with boundary stitching & RegionEMA."""
    win_len = min(int(chunk_chars) + 2, int(max_len))
    windows = encode_source_chunks(text, mode, max_len=win_len, overlap=overlap_chars)
    ema = RegionEMA()
    chunk_outputs: list[str] = []
    stitched = ""
    fallback_region: str | None = None

    for _, _, chunk_txt in windows:
        res = run_chunk_fn(chunk_txt, mode)
        if isinstance(res, tuple):
            raw_out, reg_logits = res
        else:
            raw_out, reg_logits = res, None
        if reg_logits is not None:
            ema.update(reg_logits)
        body = str(raw_out).strip()
        if mode == MODE_DIALECT:
            m = _REGION_PREFIX_RE.match(body)
            if m:
                if fallback_region is None:
                    fallback_region = m.group(1)
                body = body[m.end() :].strip()
        chunk_outputs.append(body)
        stitched = stitch_overlap_words(stitched, body) if stitched else body

    dom_region = ema.top_region() or fallback_region
    final_text = f"[{dom_region}] {stitched}".strip() if (mode == MODE_DIALECT and dom_region) else stitched
    return StreamResult(
        text=final_text,
        chunks=chunk_outputs,
        region=dom_region,
        region_scores=list(ema.scores) if ema.scores is not None else None,
    )
