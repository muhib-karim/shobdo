"""Voice v1/v2 SVG chart renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .primitives import PALETTE, svg_hbar


def render_voice_chart(telemetry: dict[str, Any], out_dir: Path) -> Path | None:
    asr = (telemetry.get("voice") or {}).get("asr_eval") or {}
    items = [
        ("Human IndicTTS", "human_recordings", PALETTE["muted"]),
        ("Step-0 Transplant", "step0_transplant", PALETTE["ochre"]),
        ("Voice Full v0.2 Polish", "shobdo_v02_gan_polish", PALETTE["blue"]),
        ("Voice Lite SE-FiLM", "shobdo_lite_gan_polish", PALETTE["green"]),
    ]
    rows = []
    for lbl, key, col in items:
        ov = (asr.get(key) or {}).get("overall")
        if ov and ov.get("per_pct") is not None:
            per = float(ov["per_pct"])
            rows.append((lbl, per, f"{per:.2f}% PER", col))
    if not rows:
        return None
    mx = max(r[1] for r in rows) * 1.15
    return svg_hbar(out_dir / "v2_voice_per.svg", "Shobdo Voice BanglaASR PER Comparison", "Measured held-out Phoneme Error Rate (lower is better)", rows, mx)
