"""Shobdo Read Bangla OCR telemetry chart renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .primitives import PALETTE, svg_hbar


def render_read_chart(telemetry: dict[str, Any], out_dir: Path) -> Path | None:
    read = telemetry.get("read_v1") or {}
    exp = read.get("onnx_export") or {}
    tot_mb = exp.get("total_mb")
    if tot_mb is None:
        return None
    rows = [
        ("Read Det + Rec INT8", float(tot_mb), f"{float(tot_mb):.2f} MB (cap 12 MB)", PALETTE["blue"]),
        ("Target OCR Budget", 12.0, "12.00 MB budget", PALETTE["muted"]),
    ]
    page_ms = read.get("cpu_1t_page_10lines_total_ms")
    sub = f"1-thread CPU 10-line page total: {page_ms} ms" if page_ms is not None else "SGM-stripped DBNet-Lite + SVTR-LCNet"
    return svg_hbar(out_dir / "v2_read_footprint.svg", "Shobdo Read OCR INT8 Footprint", sub, rows, 15.0)
