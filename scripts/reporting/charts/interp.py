"""4-family mechanistic interpretability SVG chart renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .primitives import PALETTE, svg_hbar


def render_interp_chart(telemetry: dict[str, Any], out_dir: Path) -> Path | None:
    v2_lesion = (telemetry.get("voice_v2") or {}).get("lesion_sweep") or {}
    if isinstance(v2_lesion, dict) and isinstance(v2_lesion.get("baseline"), dict):
        rows: list[tuple[str, float, str, str]] = []
        base_per = v2_lesion["baseline"].get("per_pct")
        if base_per is not None:
            rows.append(("Baseline Voice v2", float(base_per), f"{float(base_per):.2f}% PER", PALETTE["green"]))
        ab_labels = {
            "mute_all_5_acoustic_attentions": ("Mute All 5 Acoustic Attn", PALETTE["ochre"]),
            "mute_encoder_attentions": ("Mute Encoder Attentions", PALETTE["ochre"]),
            "mute_acoustic_1_to_3_conv_ffn": ("Mute Acoustic Conv+FFN", PALETTE["red"]),
        }
        for key, entry in (v2_lesion.get("ablations") or {}).items():
            val = entry.get("per_pct") if isinstance(entry, dict) else entry
            if val is not None:
                lbl, col = ab_labels.get(key, (key.replace("_", " ").title(), PALETTE["blue"]))
                rows.append((lbl, float(val), f"{float(val):.2f}% PER", col))
        if rows:
            n_sent = v2_lesion.get("n_sentences")
            sub = f"Voice v2 sublayer lesion sensitivity on {n_sent} held-out sentences (lower PER is better)" if n_sent else "Voice v2 sublayer lesion sensitivity (lower PER is better)"
            return svg_hbar(out_dir / "v2_interp_lesion.svg", "Voice v2 Sublayer Lesion Sweep", sub, rows, max(r[1] for r in rows) * 1.15)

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
