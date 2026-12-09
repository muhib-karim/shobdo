"""Axis 3: Offline Streaming Bangla+Banglish ASR (Shobdo Ear FC22)."""

from __future__ import annotations

from ._common import _load_telemetry


def run() -> dict:
    d = _load_telemetry("ear_v1.json") or {}
    exp = d.get("onnx_export") or {}
    size_mb = exp.get("size_mb")
    rtf = d.get("cpu_1t_rtf")
    cache_mb = d.get("cache_ram_mb")
    gates = {
        "onnx_under_25mb": bool(size_mb is not None and float(size_mb) <= 25.0),
        "cache_ram_under_2_1mb": bool(cache_mb is not None and float(cache_mb) <= 2.1),
        "cpu_1t_rtf_under_0_14": bool(rtf is not None and float(rtf) <= 0.14),
        "zero_leakage": int(d.get("leakage_violations", 0)) == 0,
    }
    return {
        "axis": 3,
        "name": "asr_streaming_ear",
        "status": "ok" if d else "pending_colab_telemetry",
        "gates": gates,
        "metrics": {
            "gpu": d.get("gpu"),
            "training_mode": d.get("training_mode", "canary"),
            "params": d.get("params"),
            "train_hours": d.get("train_hours"),
            "onnx_int8_mb": size_mb,
            "cache_ram_mb": cache_mb,
            "cpu_1t_chunk_320ms_ms": d.get("cpu_1t_chunk_320ms_latency_ms"),
            "cpu_1t_rtf": rtf,
            "benchmarks_fp32": d.get("benchmarks_fp32", {}),
            "benchmarks_streaming_int8": d.get("benchmarks_streaming_int8", {}),
        },
    }
