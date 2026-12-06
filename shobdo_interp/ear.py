"""Shobdo Ear FC22 mechanistic interpretability: layerwise phonetic CKA probing & CTC spike alignment."""

from __future__ import annotations

from .common import roy_vetterli_effective_rank


def ear_ctc_spike_summary(log_probs_2d: list[list[float]], blank_id: int = 0) -> dict:
    """Summarize CTC blank dominance and peak spike positions across time frames."""
    if not log_probs_2d:
        return {"frames": 0, "blank_ratio": 1.0, "spike_frames": []}
    spikes = []
    for t, row in enumerate(log_probs_2d):
        best = max(range(len(row)), key=row.__getitem__)
        if best != blank_id:
            spikes.append({"frame": t, "token_id": best})
    blank_ratio = round(1.0 - len(spikes) / float(len(log_probs_2d)), 4)
    return {"frames": len(log_probs_2d), "blank_ratio": blank_ratio, "spike_frames": spikes}
