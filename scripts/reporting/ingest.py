"""Load and merge committed metrics.json, inside_data.json, and live results/telemetry/*.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import TelemetryBundle


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def load_unified_telemetry(repo_root: Path) -> dict[str, Any]:
    metrics = _read_json(repo_root / "web" / "assets" / "metrics.json")
    inside = _read_json(repo_root / "web" / "assets" / "inside_data.json")
    tdir = repo_root / "results" / "telemetry"
    bundle = TelemetryBundle(
        voice=metrics.get("voice") or {},
        sense=metrics.get("sense") or {},
        rambler_eval=metrics.get("rambler_eval") or {},
        voice_v2=_read_json(tdir / "voice_v2.json") or (metrics.get("voice_v2") or {}),
        sense_v2=_read_json(tdir / "sense_v2.json") or (metrics.get("sense_v2") or {}),
        ear_v1=_read_json(tdir / "ear_v1.json") or (metrics.get("ear_v1") or {}),
        read_v1=_read_json(tdir / "read_v1.json") or (metrics.get("read_v1") or {}),
        edge_quant=_read_json(tdir / "edge_quant.json") or (metrics.get("edge_quant") or {}),
        inside=inside,
    )
    out = bundle.as_dict()
    out["generated_utc"] = metrics.get("generated_utc", "")
    return out
