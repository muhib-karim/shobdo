"""Deterministic statistical evaluation core: CER, WER, paired bootstrap 95% CIs, and permutation p-values."""

from __future__ import annotations

from collections.abc import Sequence
import random


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    dp = list(range(len(hyp) + 1))
    for i, ri in enumerate(ref, 1):
        prev, dp[0] = dp[0], i
        for j, hj in enumerate(hyp, 1):
            dp[j], prev = (prev if ri == hj else 1 + min(prev, dp[j], dp[j - 1])), dp[j]
    return dp[-1]


def cer(ref: str, hyp: str) -> float:
    r, h = list(ref.replace(" ", "")), list(hyp.replace(" ", ""))
    return edit_distance(r, h) / float(max(len(r), 1))


def wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    return edit_distance(r, h) / float(max(len(r), 1))


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261206,
) -> dict:
    """Compute paired mean difference (A - B), percentile 95% CI, and two-sided paired permutation p-value."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("scores_a and scores_b must be nonempty and equal length")
    n = len(scores_a)
    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    obs = sum(diffs) / n
    rng = random.Random(seed)

    boot = []
    for _ in range(n_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot.append(s)
    boot.sort()
    lo_idx = max(0, int(round((alpha / 2.0) * (n_resamples - 1))))
    hi_idx = min(n_resamples - 1, int(round((1.0 - alpha / 2.0) * (n_resamples - 1))))

    extreme = 0
    for _ in range(n_resamples):
        perm = sum(d if rng.random() < 0.5 else -d for d in diffs) / n
        if abs(perm) >= abs(obs) - 1e-12:
            extreme += 1
    p_val = (extreme + 1.0) / (n_resamples + 1.0)
    return {
        "n": n,
        "mean_a": round(sum(scores_a) / n, 4),
        "mean_b": round(sum(scores_b) / n, 4),
        "diff_mean": round(obs, 4),
        "ci_low": round(boot[lo_idx], 4),
        "ci_high": round(boot[hi_idx], 4),
        "p_value": round(p_val, 4),
    }
