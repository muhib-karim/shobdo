"""Axes 2-8 descriptors, shared finite/JSON helpers & telemetry dispatchers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_telemetry(name: str) -> dict | None:
    p = REPO_ROOT / "results" / "telemetry" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def load_json_or_telemetry(override_path: Path | None, default_name: str, *, repo_root: Path = REPO_ROOT) -> dict[str, Any] | None:
    if override_path is not None:
        return json.loads(override_path.read_text(encoding="utf-8")) if override_path.is_file() else None
    p = repo_root / "results" / "telemetry" / default_name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def all_finite(obj: Any) -> bool:
    """Return True iff every numeric leaf in obj is strictly finite (RFC-8259 JSON safe)."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return True
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and all_finite(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(all_finite(v) for v in obj)
    return False


def strict_json_finite(metrics: Any, *raw_blobs: Any) -> bool:
    if not all(all_finite(b) for b in raw_blobs if b is not None) or not all_finite(metrics):
        return False
    try:
        json.dumps(metrics, ensure_ascii=False, allow_nan=False)
        return True
    except (TypeError, ValueError):
        return False


def run_axis_telemetry(axis: int, name: str, telemetry_file: str) -> dict:
    data = _load_telemetry(telemetry_file)
    return {"axis": axis, "name": name, "status": "ok" if data is not None else "pending_colab_telemetry",
            "telemetry_file": f"results/telemetry/{telemetry_file}", "metrics": data or {}}
