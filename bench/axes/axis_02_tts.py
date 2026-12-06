"""Axis 2: TTS Naturalness, Hard-Phone Contrasts, Dual-ASR & Safe-INT8 Parity."""

from __future__ import annotations

from ._common import _load_telemetry


def run() -> dict:
    v2 = _load_telemetry("voice_v2.json") or {}
    align = v2.get("phonology_v2_alignment_lift") or {}
    lite = v2.get("lite_v2") or {}
    pro = v2.get("pro_a_sf_plus") or {}
    ver = v2.get("voice_v2_verification") or {}
    lite_eval = lite.get("eval") or {}
    pro_eval = pro.get("eval") or {}
    size_mb = lite_eval.get("onnx_safe_int8_mb") or ver.get("onnx_safe_int8_mb")
    rtf = lite_eval.get("cpu_1t_rtf") or ver.get("cpu_1t_rtf")
    gates = {
        "safe_int8_under_10_5mb": bool(size_mb is not None and float(size_mb) <= 10.5),
        "alignment_yield_improved": bool(align.get("v2_accept_pct", 0) > align.get("v1_accept_pct", 0)),
        "dsp_nodes_preserved_fp32": int(ver.get("excluded_dsp_nodes", 0)) >= 4,
    }
    return {
        "axis": 2,
        "name": "tts_quality_and_safe_int8",
        "status": "ok" if v2 else "pending_colab_telemetry",
        "gates": gates,
        "metrics": {
            "gpu": v2.get("gpu"),
            "training_mode": v2.get("training_mode", "canary"),
            "alignment_v1_pct": align.get("v1_accept_pct"),
            "alignment_v2_pct": align.get("v2_accept_pct"),
            "alignment_yield_ci": align.get("yield_lift_pct_ci"),
            "lite_safe_int8_mb": size_mb,
            "lite_cpu_1t_rtf": rtf,
            "lite_bangla_asr_fp32": (lite_eval.get("bangla_asr_fp32") or {}).get("overall"),
            "lite_bangla_asr_safe_int8": lite_eval.get("bangla_asr_safe_int8"),
            "lite_delta_per_int8": lite_eval.get("delta_per_int8_vs_fp32"),
            "lite_acoustics_dtw": lite_eval.get("acoustics_dtw"),
            "pro_bangla_asr_fp32": (pro_eval.get("bangla_asr_fp32") or {}).get("overall"),
            "pro_safe_int8_mb": pro_eval.get("onnx_safe_int8_mb"),
        },
    }
