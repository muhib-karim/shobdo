"""Axis 5: Bangla Printed, UI Screenshot & Handwritten OCR (Shobdo Read) + Tesseract Baseline."""

from __future__ import annotations

from ._common import _load_telemetry


def run() -> dict:
    d = _load_telemetry("read_v1.json") or {}
    exp = d.get("onnx_export") or {}
    total_mb = exp.get("total_mb")
    page_ms = d.get("cpu_1t_page_10lines_total_ms")
    b_int8 = d.get("benchmarks_int8") or {}
    tess = d.get("tesseract_ben_baseline") or {}
    beats_tess = {
        k: bool(b_int8[k]["cer_pct"] < tess[k]["cer_pct"])
        for k in tess
        if k in b_int8 and "cer_pct" in b_int8[k] and "cer_pct" in tess[k]
    }
    gates = {
        "bundle_under_12mb": bool(total_mb is not None and float(total_mb) <= 12.0),
        "page_10lines_under_500ms": bool(page_ms is not None and float(page_ms) <= 500.0),
        "beats_tesseract_ben": beats_tess,
    }
    return {
        "axis": 5,
        "name": "ocr_bangla_read",
        "status": "ok" if d else "pending_colab_telemetry",
        "gates": gates,
        "metrics": {
            "gpu": d.get("gpu"),
            "training_mode": d.get("training_mode", "canary"),
            "det_params": d.get("det_params"),
            "rec_params_with_sgm": d.get("rec_params_with_sgm"),
            "total_int8_mb": total_mb,
            "cpu_1t_det_512_ms": d.get("cpu_1t_det_512_ms"),
            "cpu_1t_rec_10lines_ms": d.get("cpu_1t_rec_10lines_ms"),
            "cpu_1t_page_10lines_total_ms": page_ms,
            "benchmarks_fp32": d.get("benchmarks_fp32", {}),
            "benchmarks_int8": b_int8,
            "tesseract_ben_baseline": tess,
            "delta_cer_int8_vs_fp32_printed": d.get("delta_cer_int8_vs_fp32_printed"),
        },
    }
