"""Axis 8: Edge Quantization Parity, Universal Ops, Footprint & Manifest SHA-256 Caps."""

from __future__ import annotations

import json
from ._common import REPO_ROOT, _load_telemetry


def run() -> dict:
    edge = _load_telemetry("edge_quant.json") or {}
    voice = _load_telemetry("voice_v2.json") or {}
    ear = _load_telemetry("ear_v1.json") or {}
    read = _load_telemetry("read_v1.json") or {}
    sense = _load_telemetry("sense_v2.json") or {}

    manifest_p = REPO_ROOT / "web" / "models" / "manifest.v2.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {}
    max_manifest_bytes = 0
    for fam in (manifest.get("families") or {}).values():
        for var in fam.values():
            for f in var.get("files", []):
                max_manifest_bytes = max(max_manifest_bytes, int(f.get("bytes", 0)))

    sizes_mb = {
        "voice_v2_lite_safe_int8_mb": (voice.get("voice_v2_verification") or {}).get("onnx_safe_int8_mb"),
        "sense_v2_enc_or_total_mb": (sense.get("export_pure_int8") or {}).get("total_mb") or edge.get("sense_v2_enc_mb"),
        "ear_fc22_int8_mb": (ear.get("onnx_export") or {}).get("size_mb"),
        "read_total_int8_mb": (read.get("onnx_export") or {}).get("total_mb"),
    }
    all_under_30mb = (max_manifest_bytes < 30_000_000) and all(
        (v is None or float(v) < 30.0) for k, v in sizes_mb.items() if "total" not in k
    )
    return {
        "axis": 8,
        "name": "edge_quant_and_size_caps",
        "status": "ok" if all_under_30mb else "degraded",
        "metrics": {
            "all_shards_under_30mb": all_under_30mb,
            "max_manifest_shard_bytes": max_manifest_bytes,
            **sizes_mb,
            "ear_cpu_1t_rtf": ear.get("cpu_1t_rtf"),
            "read_10line_page_ms": read.get("cpu_1t_page_10lines_total_ms"),
            "voice_1t_rtf": (voice.get("voice_v2_verification") or {}).get("cpu_1t_rtf"),
        },
    }
