"""Axis 7: End-to-End Image-to-OCR-to-Speech (Read -> Confidence-Gated Sense -> Voice) Chain."""

from __future__ import annotations

from shobdo_read.postprocess import should_route_to_sense_fix, validate_image_limits
from ._common import _load_telemetry


def run() -> dict:
    read = _load_telemetry("read_v1.json") or {}
    voice = _load_telemetry("voice_v2.json") or {}

    # Verify confidence-gate bypass & image security limits deterministically
    bypass_ok = (
        should_route_to_sense_fix("বিজ্ঞান ও শিক্ষা", 0.96) is False
        and should_route_to_sense_fix("বিজ্ঞান ও শিক্ষা", 0.80) is True
        and should_route_to_sense_fix("\u09bfবাংলা", 0.99) is True
    )
    cap_ok = False
    try:
        validate_image_limits(5000, 4000, 1_000_000)
    except ValueError:
        cap_ok = True

    read_mb = float((read.get("onnx_export") or {}).get("total_mb", 0.0))
    voice_mb = float((voice.get("voice_v2_verification") or {}).get("onnx_safe_int8_mb", 0.0))
    page_ms = float(read.get("cpu_1t_page_10lines_total_ms", 0.0))
    wc = _load_telemetry("wave_c_release_eval.json") or {}
    return {
        "axis": 7,
        "name": "image_to_speech_chain",
        "status": "ok" if (bypass_ok and cap_ok and read and voice) else "degraded",
        "metrics": {
            "confidence_gate_verified": bypass_ok,
            "security_16mp_cap_verified": cap_ok,
            "read_10line_page_1t_ms": page_ms,
            "combined_read_voice_mb": round(read_mb + voice_mb, 2),
            "cross_modal_read_to_sense": wc.get("cross_modal_read_to_sense", {}),
        },
    }
