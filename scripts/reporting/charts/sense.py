"""Sense v1/v2 regional dialect & Rambler SVG chart renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .primitives import PALETTE, svg_hbar


def render_sense_chart(telemetry: dict[str, Any], out_dir: Path) -> Path | None:
    b = (telemetry.get("sense") or {}).get("benchmarks") or {}
    vash = (b.get("vashantor_dialect_bn") or {}).get("by_region") or {}
    rows = []
    for reg in ("Mymensingh", "Barishal", "Sylhet", "Noakhali", "Chittagong"):
        r = vash.get(reg)
        if r and r.get("cer_pct") is not None:
            c = float(r["cer_pct"])
            rows.append((reg, c, f"{c:.2f}% CER", PALETTE["green"] if c < 18.0 else PALETTE["ochre"]))
    if not rows:
        return None
    mx = max(r[1] for r in rows) * 1.15
    return svg_hbar(out_dir / "v2_sense_dialects.svg", "Shobdo Sense 5-Region Dialect CER", "Held-out Vashantor de-leaked test split (lower is better)", rows, mx)
