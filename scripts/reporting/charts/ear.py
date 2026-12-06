"""Shobdo Ear FC22 streaming ASR telemetry chart renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .primitives import PALETTE, svg_hbar


def render_ear_chart(telemetry: dict[str, Any], out_dir: Path) -> Path | None:
    ear = telemetry.get("ear_v1") or {}
    exp = ear.get("onnx_export") or {}
    size_mb = exp.get("size_mb")
    chunk_ms = ear.get("cpu_1t_chunk_320ms_latency_ms")
    if size_mb is None:
        return None
    rows = [
        ("Ear FC22 Selective INT8", float(size_mb), f"{float(size_mb):.2f} MB (cap 25 MB)", PALETTE["green"]),
        ("Edge Single-File Cap", 30.0, "30.00 MB limit", PALETTE["muted"]),
    ]
    sub = f"1-thread CPU 320 ms chunk latency: {chunk_ms} ms" if chunk_ms is not None else "Selective MatMul-only INT8 streaming ASR"
    return svg_hbar(out_dir / "v2_ear_footprint.svg", "Shobdo Ear FC22 Footprint vs Edge Cap", sub, rows, 32.0)
