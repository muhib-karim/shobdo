"""Axes 2-8 descriptors & local/Colab evaluation dispatchers."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_telemetry(name: str) -> dict | None:
    p = REPO_ROOT / "results" / "telemetry" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def run_axis_telemetry(axis: int, name: str, telemetry_file: str) -> dict:
    data = _load_telemetry(telemetry_file)
    return {
        "axis": axis,
        "name": name,
        "status": "ok" if data is not None else "pending_colab_telemetry",
        "telemetry_file": f"results/telemetry/{telemetry_file}",
        "metrics": data or {},
    }
