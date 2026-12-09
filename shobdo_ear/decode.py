"""Pure-Python CTC decoding re-exports and calibrated confidence scoring for Shobdo Ear/Read."""

from __future__ import annotations

from collections.abc import Sequence
import math

from shobdo_ear.frontend import ctc_greedy_decode, ctc_prefix_beam_decode

_EXP_UNDERFLOW = -700.0


def _to_rows(log_probs: Sequence[Sequence[float]]) -> list[Sequence[float]]:
    if hasattr(log_probs, "detach"):
        return log_probs.detach().cpu().tolist()
    return log_probs.tolist() if hasattr(log_probs, "tolist") else list(log_probs)


def _argmax_id(row: Sequence[float]) -> int:
    max_id, max_val = 0, -math.inf
    for idx, raw_v in enumerate(row):
        val = float(raw_v)
        if math.isfinite(val) and val > max_val:
            max_id, max_val = idx, val
    return max_id


def _frame_softmax_stats(row: Sequence[float], temperature: float) -> tuple[int, float, float]:
    """Compute (argmax_id, peak_prob, normalized_shannon_entropy) for one CTC frame."""
    v_len = len(row)
    if v_len == 0:
        return 0, 0.0, 0.0
    max_id, max_val = 0, -math.inf
    for idx, raw_v in enumerate(row):
        val = float(raw_v)
        if math.isfinite(val) and val > max_val:
            max_id, max_val = idx, val
    if not math.isfinite(max_val):
        return 0, 1.0 / float(v_len), 1.0 if v_len > 1 else 0.0

    inv_t = 1.0 / temperature
    weights: list[float] = []
    w_sum = 0.0
    for raw_v in row:
        val = float(raw_v)
        w = 0.0 if (not math.isfinite(val) or (val - max_val) * inv_t < _EXP_UNDERFLOW) else math.exp((val - max_val) * inv_t)
        weights.append(w)
        w_sum += w
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        return max_id, 1.0 / float(v_len), 1.0 if v_len > 1 else 0.0

    inv_sum = 1.0 / w_sum
    peak_prob = min(1.0, max(0.0, weights[max_id] * inv_sum))
    if v_len <= 1:
        return max_id, peak_prob, 0.0
    ent = -sum((w * inv_sum) * math.log(w * inv_sum) for w in weights if w > 0.0)
    return max_id, peak_prob, min(1.0, max(0.0, ent / math.log(float(v_len))))


def ctc_confidence_metrics(
    log_probs: Sequence[Sequence[float]],
    blank_id: int = 0,
    temperature: float = 1.0,
) -> dict[str, float | int]:
    """Compute pure-Python calibrated CTC confidence metrics for (T, V) log-probs or logits."""
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    if blank_id < 0:
        raise ValueError(f"blank_id must be >= 0, got {blank_id!r}")

    rows = [r for r in _to_rows(log_probs) if r]
    n_frames = len(rows)
    if n_frames == 0:
        return {"mean_nonblank_prob": 0.0, "min_span_prob": 0.0, "mean_frame_entropy": 0.0, "blank_ratio": 1.0, "calibrated_confidence": 0.0, "num_frames": 0, "num_emitted_spans": 0}

    blank_frames = 0
    active_entropies: list[float] = []
    span_peak_probs: list[float] = []
    cur_tok, cur_span_peak = blank_id, 0.0

    for row in rows:
        if _argmax_id(row) == blank_id:
            blank_frames += 1
            if cur_tok != blank_id:
                span_peak_probs.append(cur_span_peak)
                cur_tok, cur_span_peak = blank_id, 0.0
            continue
        tok_id, peak_prob, norm_ent = _frame_softmax_stats(row, temp)
        active_entropies.append(norm_ent)
        if tok_id == cur_tok:
            cur_span_peak = max(cur_span_peak, peak_prob)
        else:
            if cur_tok != blank_id:
                span_peak_probs.append(cur_span_peak)
            cur_tok, cur_span_peak = tok_id, peak_prob
    if cur_tok != blank_id:
        span_peak_probs.append(cur_span_peak)

    blank_ratio = blank_frames / float(n_frames)
    if not span_peak_probs:
        mean_ent = sum(_frame_softmax_stats(r, temp)[2] for r in rows) / float(n_frames)
        return {"mean_nonblank_prob": 0.0, "min_span_prob": 0.0, "mean_frame_entropy": round(mean_ent, 6), "blank_ratio": round(blank_ratio, 6), "calibrated_confidence": 0.0, "num_frames": n_frames, "num_emitted_spans": 0}

    mean_nonblank = sum(span_peak_probs) / float(len(span_peak_probs))
    min_span = min(span_peak_probs)
    mean_ent = sum(active_entropies) / float(len(active_entropies))
    calibrated = min(1.0, max(0.0, 0.50 * mean_nonblank + 0.30 * (1.0 - mean_ent) + 0.20 * min_span))
    return {
        "mean_nonblank_prob": round(mean_nonblank, 6),
        "min_span_prob": round(min_span, 6),
        "mean_frame_entropy": round(mean_ent, 6),
        "blank_ratio": round(blank_ratio, 6),
        "calibrated_confidence": round(calibrated, 6),
        "num_frames": n_frames,
        "num_emitted_spans": len(span_peak_probs),
    }


__all__ = [
    "ctc_confidence_metrics",
    "ctc_greedy_decode",
    "ctc_prefix_beam_decode",
]
