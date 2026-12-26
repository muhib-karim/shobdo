"""Pure-Python multi-architecture ASR ROVER/MBR ensemble & LM N-best rescoring."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from shobdo_v3.postprocess import canonicalize_bangla_unicode

_EPS = "<eps>"


def _tokenize_words(text: str) -> list[str]:
    clean = canonicalize_bangla_unicode(text)
    return [w for w in clean.split() if w]


def rover_vote(hypotheses: Sequence[str], weights: Sequence[float] | None = None) -> str:
    """Combine multiple ASR hypotheses via weighted ROVER alignment and word-slot voting."""
    hyps = list(hypotheses or [])
    if not hyps:
        return ""
    if weights is None:
        w_list = [1.0] * len(hyps)
    else:
        w_list = [max(0.01, float(w)) if math.isfinite(float(w)) else 1.0 for w in weights]
        if len(w_list) != len(hyps):
            raise ValueError(f"weights length ({len(w_list)}) must match hypotheses ({len(hyps)})")

    tokenized = [(_tokenize_words(h), w) for h, w in zip(hyps, w_list)]
    non_empty = [(toks, w) for toks, w in tokenized if toks]
    if not non_empty:
        return ""
    if len(non_empty) == 1:
        return canonicalize_bangla_unicode(" ".join(non_empty[0][0]))

    # Sort descending by weight so strongest model initializes the skeleton
    non_empty.sort(key=lambda pair: -pair[1])
    first_toks, first_w = non_empty[0]
    skeleton: list[dict[str, float]] = [{tok: first_w} for tok in first_toks]
    seen_weight = first_w

    for toks, w in non_empty[1:]:
        skeleton = _align_cols(skeleton, toks, w, seen_weight)
        seen_weight += w

    out_words: list[str] = []
    for col in skeleton:
        best_tok, _best_val = max(col.items(), key=lambda kv: (kv[1], 0 if kv[0] == _EPS else 1))
        if best_tok != _EPS:
            out_words.append(best_tok)
    return canonicalize_bangla_unicode(" ".join(out_words))


def _align_cols(
    skel: list[dict[str, float]],
    hyp_words: list[str],
    weight: float,
    prior_weight: float,
) -> list[dict[str, float]]:
    n = len(skel)
    m = len(hyp_words)
    skel_reps = [max(col.items(), key=lambda kv: kv[1])[0] if col else _EPS for col in skel]

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + 1.0
        bp[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + 1.0
        bp[0][j] = 2

    for i in range(1, n + 1):
        s_tok = skel_reps[i - 1]
        for j in range(1, m + 1):
            h_tok = hyp_words[j - 1]
            sub_cost = 0.0 if (h_tok in skel[i - 1] or h_tok == s_tok) else 1.0
            c_diag = dp[i - 1][j - 1] + sub_cost
            c_up = dp[i - 1][j] + 1.0
            c_left = dp[i][j - 1] + 1.0
            if c_diag <= c_up and c_diag <= c_left:
                dp[i][j] = c_diag
                bp[i][j] = 0
            elif c_up <= c_left:
                dp[i][j] = c_up
                bp[i][j] = 1
            else:
                dp[i][j] = c_left
                bp[i][j] = 2

    rev: list[dict[str, float]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = bp[i][j]
        if i > 0 and j > 0 and move == 0:
            col = dict(skel[i - 1])
            w = hyp_words[j - 1]
            col[w] = col.get(w, 0.0) + weight
            rev.append(col)
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            col = dict(skel[i - 1])
            col[_EPS] = col.get(_EPS, 0.0) + weight
            rev.append(col)
            i -= 1
        else:
            rev.append({_EPS: prior_weight, hyp_words[j - 1]: weight})
            j -= 1
    rev.reverse()
    return rev


def rerank_nbest_with_lm(
    candidates: Sequence[tuple[str, float]],
    lm_scorer: Callable[[str], float] | Any | None = None,
    *,
    lm_weight: float = 0.35,
    word_bonus: float = 0.0,
) -> str:
    """Rescore ASR N-best candidates (text, acoustic_logprob) with an external KenLM or callable LM."""
    items = [(canonicalize_bangla_unicode(txt), float(ac)) for txt, ac in (candidates or []) if str(txt or "").strip()]
    if not items:
        return ""
    if lm_scorer is None:
        best_txt, _ = max(items, key=lambda it: it[1] + word_bonus * len(it[0].split()))
        return best_txt

    def _lm_score(s: str) -> float:
        if hasattr(lm_scorer, "score") and callable(lm_scorer.score):
            return float(lm_scorer.score(s))
        return float(lm_scorer(s))

    best_txt = items[0][0]
    best_total = -float("inf")
    for txt, ac in items:
        total = ac + float(lm_weight) * _lm_score(txt) + float(word_bonus) * len(txt.split())
        if math.isfinite(total) and total > best_total:
            best_total = total
            best_txt = txt
    return best_txt


__all__ = ["rerank_nbest_with_lm", "rover_vote"]
