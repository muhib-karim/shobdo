"""Axis 6: End-to-End Speech-to-Dialect/Repair-to-Speech (Ear -> Sense -> Voice) Chain."""

from __future__ import annotations

from shobdo_ear import route_to_sense_mode
from ._common import _load_telemetry

_ROUTING_PROBES = (
    ("আমি আজ সকালে বাড়ি যাব", False, "<fix>"),
    ("kal amar office e meeting ache", False, "<bn>"),
    ("আমার office-এ আজকে meeting আছে", False, "<mix>"),
    ("তোর নাম কিতা?", True, "<dialect>"),
    ("afne kila asoin?", True, "<dialect>"),
)


def run() -> dict:
    ear = _load_telemetry("ear_v1.json") or {}
    sense = _load_telemetry("sense_v2.json") or {}
    voice = _load_telemetry("voice_v2.json") or {}

    route_ok = sum(1 for txt, hint, exp in _ROUTING_PROBES if route_to_sense_mode(txt, dialect_hint=hint) == exp)
    ear_mb = float((ear.get("onnx_export") or {}).get("size_mb", 0.0))
    s_exp = sense.get("export_pure_int8") or {}
    sense_mb = float(s_exp.get("total_mb") or (float(s_exp.get("enc_io_mb", 0.0)) + float(s_exp.get("enc_step_mb", 0.0))))
    voice_mb = float((voice.get("voice_v2_verification") or {}).get("onnx_safe_int8_mb", 0.0))
    ear_ms = float(ear.get("cpu_1t_chunk_320ms_latency_ms", 0.0))
    voice_rtf = float((voice.get("voice_v2_verification") or {}).get("cpu_1t_rtf", 0.0))
    est_voice_ttfa_ms = round(1000.0 / max(voice_rtf, 0.1), 1) if voice_rtf else None

    wc = _load_telemetry("wave_c_release_eval.json") or {}
    return {
        "axis": 6,
        "name": "speech_to_speech_chain",
        "status": "ok" if (route_ok == len(_ROUTING_PROBES) and ear and voice) else "degraded",
        "metrics": {
            "routing_passed": route_ok,
            "routing_total": len(_ROUTING_PROBES),
            "ear_chunk_320ms_ms": ear_ms,
            "est_voice_1s_synth_ms_1t": est_voice_ttfa_ms,
            "combined_3model_int8_mb": round(ear_mb + sense_mb + voice_mb, 2),
            "cross_modal_ear_to_sense": wc.get("cross_modal_ear_to_sense", {}),
        },
    }
