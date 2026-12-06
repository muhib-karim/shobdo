"""Aggregate chart dispatcher for scripts/reporting/charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .ear import render_ear_chart
from .edge import render_edge_chart
from .interp import render_interp_chart
from .read import render_read_chart
from .sense import render_sense_chart
from .voice import render_voice_chart


def render_all_v2_charts(telemetry: dict[str, Any], out_dir: Path) -> list[Path]:
    written: list[Path] = []
    for fn in (render_voice_chart, render_sense_chart, render_ear_chart, render_read_chart, render_interp_chart, render_edge_chart):
        res = fn(telemetry, out_dir)
        if res is not None:
            written.append(res)
    return written


__all__ = ["render_all_v2_charts"]
