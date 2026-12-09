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
    rb = read.get("benchmarks_int8") or read.get("benchmarks_fp32") or {}
    tb = read.get("tesseract_ben_baseline") or {}
    rows = []
    for k, lbl in (
        ("ui_screenshots", "Read INT8: UI Screenshots"),
        ("printed_multifont", "Read INT8: Multi-Font Print"),
        ("bengali_ocr_synthetic_test", "Read INT8: Synth Official Test"),
        ("bn_htrd_handwritten", "Read INT8: BN-HTRd Handwritten"),
    ):
        if k in rb and rb[k].get("cer_pct") is not None:
            c = float(rb[k]["cer_pct"])
            rows.append((lbl, c, f"{c:.2f}% CER", PALETTE["green"]))
        if k in tb and tb[k].get("cer_pct") is not None:
            tc = float(tb[k]["cer_pct"])
            rows.append((lbl.replace("Read INT8", "Tesseract 5 ben"), tc, f"{tc:.2f}% CER", PALETTE["muted"]))
    page_ms = read.get("cpu_1t_page_10lines_total_ms")
    if rows:
        mx = max(r[1] for r in rows) * 1.2
        sub = f"Shobdo Read {float(tot_mb):.2f} MB INT8 (0 SGM) · {page_ms} ms / 10-line page (lower CER is better)"
        return svg_hbar(out_dir / "v2_read_footprint.svg", "Shobdo Read Bangla OCR vs Tesseract 5 ben", sub, rows, mx)
    rows = [
        ("Read Det + Rec INT8", float(tot_mb), f"{float(tot_mb):.2f} MB (cap 12 MB)", PALETTE["blue"]),
        ("Target OCR Budget", 12.0, "12.00 MB budget", PALETTE["muted"]),
    ]
    sub = f"1-thread CPU 10-line page total: {page_ms} ms" if page_ms is not None else "SGM-stripped DBNet-Lite + SVTR-LCNet"
    return svg_hbar(out_dir / "v2_read_footprint.svg", "Shobdo Read OCR INT8 Footprint", sub, rows, 15.0)
