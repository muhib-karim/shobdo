"""Shobdo Read OCR mechanistic interpretability: visual-left pre-base/split-matra attention rollouts."""

from __future__ import annotations


def summarize_kar_attention_rollout(attn_matrices: list[list[list[float]]]) -> dict:
    """Track left-to-right vs visual-left pre-base kar reordering mass across SVTR Global MHSA layers."""
    if not attn_matrices:
        return {"layers": 0, "left_shift_mass": 0.0}
    left_mass = 0.0
    count = 0
    for mat in attn_matrices:
        for i, row in enumerate(mat):
            left_mass += sum(row[j] for j in range(i))
            count += 1
    return {"layers": len(attn_matrices), "left_shift_mass": round(left_mass / max(count, 1), 4)}
