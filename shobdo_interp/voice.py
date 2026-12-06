"""Shobdo Voice v2.0 mechanistic interpretability: n=160 22-point lesions, nasal/flap steering, PCA."""

from __future__ import annotations

from .common import roy_vetterli_effective_rank


def summarize_voice_weights(state_dict: dict) -> dict:
    ranks = {}
    for k, v in state_dict.items():
        if hasattr(v, "ndim") and v.ndim >= 2 and any(t in k for t in ("tokens.weight", "qkv.weight", "expand.weight", "harmonic.weight")):
            pct, er, mr = roy_vetterli_effective_rank(v.detach().cpu().float().numpy())
            ranks[k] = {"rank_pct": pct, "effective_rank": er, "max_rank": mr}
    return {"weight_effective_ranks": ranks}
