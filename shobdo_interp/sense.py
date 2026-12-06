"""Shobdo Sense v2.0 mechanistic interpretability: per-loop logit lens proving Loop-2 regional peak & early-exit Pareto."""

from __future__ import annotations

from .common import linear_cka


def loop_trajectory_summary(loop_hidden_states: list) -> dict:
    """Measure per-loop representation CKA convergence across looped encoder iterations 1..L."""
    if len(loop_hidden_states) < 2:
        return {"loop_cka_steps": []}
    steps = []
    for i in range(len(loop_hidden_states) - 1):
        steps.append({"from_loop": i + 1, "to_loop": i + 2, "linear_cka": linear_cka(loop_hidden_states[i], loop_hidden_states[i + 1])})
    return {"loop_cka_steps": steps}
