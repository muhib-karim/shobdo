"""Merge live results/telemetry/*.json into web/assets/metrics.json and web/assets/inside_data.v2.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def sync_web_metrics_v2(telemetry: dict[str, Any], repo_root: Path, check_only: bool = False) -> list[str]:
    drifts: list[str] = []
    m_path = repo_root / "web" / "assets" / "metrics.json"
    metrics = json.loads(m_path.read_text(encoding="utf-8")) if m_path.is_file() else {}
    changed = False
    for key in ("voice_v2", "sense_v2", "ear_v1", "read_v1", "edge_quant", "wave_c", "rambler_eval"):
        val = telemetry.get(key)
        if val:
            if metrics.get(key) != val:
                metrics[key] = val
                changed = True
    if changed and not check_only:
        m_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif changed and check_only:
        drifts.append(f"Drift detected in {m_path}")

    v2 = telemetry.get("voice_v2") or {}
    s2 = telemetry.get("sense_v2") or {}
    e1 = telemetry.get("ear_v1") or {}
    r1 = telemetry.get("read_v1") or {}
    inside_v2 = {
        "schema_version": 2,
        "voice": (telemetry.get("inside") or {}),
        "voice_v2": v2,
        "sense_v2": s2,
        "ear_v1": e1,
        "read_v1": r1,
        "voice_v2_interp": (v2.get("voice_v2_verification") or {}).get("interpretability") or {},
        "sense_v2_interp": s2.get("interpretability") or {},
        "ear_v1_interp": e1.get("interpretability") or {},
        "read_v1_summary": {
            k: v for k, v in r1.items()
            if k in ("det_params", "rec_params_with_sgm", "onnx_export", "cpu_1t_page_10lines_total_ms", "gpu")
        },
    }
    iv2_path = repo_root / "web" / "assets" / "inside_data.v2.json"
    expected_iv2 = json.dumps(inside_v2, ensure_ascii=False, indent=2) + "\n"
    if check_only:
        actual = iv2_path.read_text(encoding="utf-8") if iv2_path.is_file() else None
        if actual != expected_iv2:
            drifts.append(f"Drift detected in {iv2_path}")
    else:
        iv2_path.write_text(expected_iv2, encoding="utf-8")
    return drifts
