"""4-family mechanistic interpretability SVG chart renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .primitives import PALETTE, svg_hbar


def render_interp_chart(telemetry: dict[str, Any], out_dir: Path) -> Path | None:
    inside = telemetry.get("inside") or {}
    lesion = inside.get("lesion_paradox") or {}
    if not lesion:
        return None
    rows = []
    for key, lbl, col in (
        ("full_v02", "Baseline Full Voice", PALETTE["green"]),
        ("mute_all_5_acoustic_attentions", "Mute All 5 Acoustic Attn", PALETTE["ochre"]),
        ("mute_acoustic_1_to_3_conv_ffn", "Mute Acoustic Conv+FFN", PALETTE["red"]),
    ):
        entry = lesion.get(key)
        val = entry.get("per_pct") if isinstance(entry, dict) else entry
        if val is not None:
            rows.append((lbl, float(val), f"{float(val):.2f}% PER", col))
    if not rows:
        return None
    return svg_hbar(out_dir / "v2_interp_lesion.svg", "Voice Sublayer Lesion Paradox", "Acoustic attention is redundant while Conv+FFN carries vocal synthesis", rows, max(r[1] for r in rows) * 1.15)
