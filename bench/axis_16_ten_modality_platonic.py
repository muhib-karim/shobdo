"""Axis 16: Full-Ecosystem Platonic Manifold Geometry & Clean-Room Distillation Parity."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .axis_12_mechanistic_steering import _compute_linear_cka_pure

REPO_ROOT = Path(__file__).resolve().parents[1]

AXIS_ID = 16
AXIS_NAME = "ten_modality_platonic_os"
AXIS_TITLE = "10-Modality Platonic Convergence (CKA / mKNN / Procrustes) & Clean-Room Distillation"

PLATONIC_TELEMETRY_FILE = "platonic_alignment_v1.json"
DISTILL_TELEMETRY_FILE = "distill_v1.json"


def _all_finite(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return True
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and _all_finite(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return False


def _load_json(override_path: Path | None, default_name: str) -> dict[str, Any] | None:
    if override_path is not None:
        return json.loads(override_path.read_text(encoding="utf-8")) if override_path.is_file() else None
    p = REPO_ROOT / "results" / "telemetry" / default_name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _run_pure_probes() -> dict[str, Any]:
    x = [[1.0, 0.2, -0.5], [-0.4, 0.9, 0.1], [0.3, -0.8, 0.7], [-0.9, -0.3, 0.2]]
    scaled = [[3.5 * c for c in row] for row in x]
    cka_scale = _compute_linear_cka_pure(x, scaled)
    return {"ok": abs(cka_scale - 1.0) <= 1e-5, "scale_invariance_cka": round(cka_scale, 6)}


def run(
    *,
    platonic_path: Path | None = None,
    distill_path: Path | None = None,
) -> dict[str, Any]:
    probe = _run_pure_probes()
    pl_tel = _load_json(platonic_path, PLATONIC_TELEMETRY_FILE)
    ds_tel = _load_json(distill_path, DISTILL_TELEMETRY_FILE)

    if pl_tel is None:
        out = {
            "axis": AXIS_ID,
            "name": AXIS_NAME,
            "title": AXIS_TITLE,
            "status": "pending_colab_telemetry",
            "metrics": {"probe": probe, "platonic_live": False, "distill_live": False},
            "gates": {
                "unit_probes_ok": bool(probe["ok"]),
                "platonic_telemetry_present": False,
                "strict_json_finite": True,
            },
        }
        assert _all_finite(out)
        return out

    hl = pl_tel.get("headline", {})
    n_mod = int(hl.get("n_modalities", len(pl_tel.get("modalities", []))))
    mean_cka = float(hl.get("mean_off_diag_cka", 0.0))
    mknn_lift = float(hl.get("mean_mknn_lift_ratio", 0.0))
    ds_counts = (ds_tel or {}).get("counts", {})
    ds_ok = True if ds_tel is None else (
        not bool(ds_tel.get("dry_run", True)) and int(ds_tel.get("leakage_violations", 1)) == 0
    )

    metrics: dict[str, Any] = {
        "platonic_live": not bool(pl_tel.get("dry_run", True)),
        "ten_modality_live": n_mod >= 10,
        "n_modalities": n_mod,
        "modalities": list(pl_tel.get("modalities", [])),
        "mean_off_diag_cka": mean_cka,
        "max_cross_family_cka": float(hl.get("max_cross_family_cka", 0.0)),
        "mean_mknn_lift_ratio": mknn_lift,
        "significant_pairs_p05": int(hl.get("significant_pairs_p05", 0)),
        "total_off_diag_pairs": int(hl.get("total_off_diag_pairs", 0)),
        "sense_loop0_to_loop4_cka_gain": float(hl.get("sense_loop0_to_loop4_cka_gain", 0.0)),
        "distill_live": bool(ds_tel is not None and not ds_tel.get("dry_run", True)),
        "distill_bn_en_parallel": int(ds_counts.get("bn_en_parallel_clean", 0)),
        "distill_dialect_register": int(ds_counts.get("dialect_register_clean", 0)),
        "distill_guard_adversarial": int(ds_counts.get("guard_adversarial_clean", 0)),
        "probe": probe,
    }
    gates: dict[str, bool] = {
        "unit_probes_ok": bool(probe["ok"]),
        "platonic_not_dry_run": not bool(pl_tel.get("dry_run", True)),
        "platonic_above_random_mknn": mknn_lift > 1.25 and mean_cka >= 0.25,
        "platonic_all_pairs_significant": (
            int(hl.get("total_off_diag_pairs", 0)) > 0
            and int(hl.get("significant_pairs_p05", 0)) == int(hl.get("total_off_diag_pairs", 0))
        ),
        "distill_if_present_clean_room": bool(ds_ok),
        "strict_json_finite": _all_finite({"metrics": metrics}),
    }
    status = "ok" if all(gates.values()) else "failed"
    return {
        "axis": AXIS_ID,
        "name": AXIS_NAME,
        "title": AXIS_TITLE,
        "status": status,
        "metrics": metrics,
        "gates": gates,
    }
