"""Axis 2: TTS Naturalness, Hard-Phone Contrasts, Dual-ASR & Safe-INT8 Parity."""

from __future__ import annotations

from ._common import _load_telemetry


def run() -> dict:
    v2 = _load_telemetry("voice_v2.json") or {}
    reeval = _load_telemetry("voice_v2_reeval.json") or {}
    reeval_bn = reeval.get("bangla_asr_untruncated") or {}
    align = v2.get("phonology_v2_alignment_lift") or {}
    lite = v2.get("lite_v2") or {}
    pro = v2.get("pro_a_sf_plus") or {}
    ver = v2.get("voice_v2_verification") or {}
    lite_eval = lite.get("eval") or {}
    pro_eval = pro.get("eval") or {}
    size_mb = lite_eval.get("onnx_safe_int8_mb") or ver.get("onnx_safe_int8_mb")
    rtf = lite_eval.get("cpu_1t_rtf") or ver.get("cpu_1t_rtf")
    hum_per = ((reeval_bn.get("human_studio_ref") or {}).get("overall") or {}).get("per_pct")
    pro_untrunc_per = ((reeval_bn.get("pro_a_safe_int8") or {}).get("overall") or {}).get("per_pct")
    gates = {
        "safe_int8_under_10_5mb": bool(size_mb is not None and float(size_mb) <= 10.5),
        "alignment_yield_improved": bool(align.get("v2_accept_pct", 0) > align.get("v1_accept_pct", 0)),
        "dsp_nodes_preserved_fp32": int(ver.get("excluded_dsp_nodes", 0)) >= 4,
    }
    if hum_per is not None and pro_untrunc_per is not None:
        gates["beats_human_multi_locale_per"] = bool(float(pro_untrunc_per) < float(hum_per))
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
            "lite_bangla_asr_safe_int8": (reeval_bn.get("lite_v2_safe_int8") or {}).get("overall") or lite_eval.get("bangla_asr_safe_int8"),
            "lite_delta_per_int8": lite_eval.get("delta_per_int8_vs_fp32"),
            "lite_acoustics_dtw": lite_eval.get("acoustics_dtw"),
            "pro_bangla_asr_fp32": (pro_eval.get("bangla_asr_fp32") or {}).get("overall"),
            "pro_bangla_asr_safe_int8": (reeval_bn.get("pro_a_safe_int8") or {}).get("overall") or pro_eval.get("bangla_asr_safe_int8"),
            "pro_safe_int8_mb": pro_eval.get("onnx_safe_int8_mb"),
            "untruncated_bangla_asr_440tok": {
                "n_sentences": reeval.get("n_sentences"),
                "human_overall_per_pct": hum_per,
                "human_bn_bd_per_pct": ((reeval_bn.get("human_studio_ref") or {}).get("by_locale") or {}).get("bn-BD", {}).get("per_pct"),
                "lite_overall_per_pct": ((reeval_bn.get("lite_v2_safe_int8") or {}).get("overall") or {}).get("per_pct"),
                "lite_bn_in_per_pct": ((reeval_bn.get("lite_v2_safe_int8") or {}).get("by_locale") or {}).get("bn-IN", {}).get("per_pct"),
                "lite_bn_bd_per_pct": ((reeval_bn.get("lite_v2_safe_int8") or {}).get("by_locale") or {}).get("bn-BD", {}).get("per_pct"),
                "pro_overall_per_pct": pro_untrunc_per,
                "pro_bn_in_per_pct": ((reeval_bn.get("pro_a_safe_int8") or {}).get("by_locale") or {}).get("bn-IN", {}).get("per_pct"),
                "pro_bn_bd_per_pct": ((reeval_bn.get("pro_a_safe_int8") or {}).get("by_locale") or {}).get("bn-BD", {}).get("per_pct"),
            } if reeval_bn else None,
        },
    }
