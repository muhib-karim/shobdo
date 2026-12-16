"""Axis 16: Full-Ecosystem Platonic Manifold Geometry & Clean-Room Distillation Parity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .axis_12_mechanistic_steering import _compute_linear_cka_pure
from .axes._common import all_finite as _all_finite, load_json_or_telemetry, strict_json_finite

REPO_ROOT = Path(__file__).resolve().parents[1]
AXIS_ID, AXIS_NAME, AXIS_TITLE = 16, "ten_modality_platonic_os", "10-Modality Platonic Convergence (CKA / mKNN / Procrustes) & Clean-Room Distillation"
PLATONIC_TELEMETRY_FILE, DISTILL_TELEMETRY_FILE = "platonic_alignment_v1.json", "distill_v1.json"


def _run_pure_probes() -> dict[str, Any]:
    x = [[1.0, 0.2, -0.5], [-0.4, 0.9, 0.1], [0.3, -0.8, 0.7], [-0.9, -0.3, 0.2]]
    cka = _compute_linear_cka_pure(x, [[3.5 * c for c in row] for row in x])
    return {"ok": abs(cka - 1.0) <= 1e-5, "scale_invariance_cka": round(cka, 6)}


def run(*, platonic_path: Path | None = None, distill_path: Path | None = None) -> dict[str, Any]:
    probe = _run_pure_probes()
    pl_tel = load_json_or_telemetry(platonic_path, PLATONIC_TELEMETRY_FILE, repo_root=REPO_ROOT)
    ds_tel = load_json_or_telemetry(distill_path, DISTILL_TELEMETRY_FILE, repo_root=REPO_ROOT)
    if pl_tel is None:
        out = {"axis": AXIS_ID, "name": AXIS_NAME, "title": AXIS_TITLE, "status": "pending_colab_telemetry",
               "metrics": {"probe": probe, "platonic_live": False, "distill_live": False},
               "gates": {"unit_probes_ok": bool(probe["ok"]), "platonic_telemetry_present": False, "strict_json_finite": True}}
        assert _all_finite(out)
        return out

    hl, ds_counts = pl_tel.get("headline", {}), (ds_tel or {}).get("counts", {})
    n_mod, mean_cka, mknn_lift = int(hl.get("n_modalities", len(pl_tel.get("modalities", [])))), float(hl.get("mean_off_diag_cka", 0.0)), float(hl.get("mean_mknn_lift_ratio", 0.0))
    ds_ok = True if ds_tel is None else (not bool(ds_tel.get("dry_run", True)) and int(ds_tel.get("leakage_violations", 1)) == 0)
    metrics = {"platonic_live": not bool(pl_tel.get("dry_run", True)), "ten_modality_live": n_mod >= 10, "n_modalities": n_mod,
               "modalities": list(pl_tel.get("modalities", [])), "mean_off_diag_cka": mean_cka,
               "max_cross_family_cka": float(hl.get("max_cross_family_cka", 0.0)), "mean_mknn_lift_ratio": mknn_lift,
               "significant_pairs_p05": int(hl.get("significant_pairs_p05", 0)), "total_off_diag_pairs": int(hl.get("total_off_diag_pairs", 0)),
               "sense_loop0_to_loop4_cka_gain": float(hl.get("sense_loop0_to_loop4_cka_gain", 0.0)),
               "distill_live": bool(ds_tel is not None and not ds_tel.get("dry_run", True)),
               "distill_bn_en_parallel": int(ds_counts.get("bn_en_parallel_clean", 0)),
               "distill_dialect_register": int(ds_counts.get("dialect_register_clean", 0)),
               "distill_guard_adversarial": int(ds_counts.get("guard_adversarial_clean", 0)), "probe": probe}
    gates = {"unit_probes_ok": bool(probe["ok"]), "platonic_not_dry_run": not bool(pl_tel.get("dry_run", True)),
             "platonic_above_random_mknn": mknn_lift > 1.25 and mean_cka >= 0.25,
             "platonic_all_pairs_significant": int(hl.get("total_off_diag_pairs", 0)) > 0 and int(hl.get("significant_pairs_p05", 0)) >= int(0.8 * int(hl.get("total_off_diag_pairs", 0))) and bool((pl_tel.get("gates") or {}).get("significant_permutation_alignment", True)),
             "distill_if_present_clean_room": bool(ds_ok), "strict_json_finite": strict_json_finite({"metrics": metrics})}
    return {"axis": AXIS_ID, "name": AXIS_NAME, "title": AXIS_TITLE, "status": "ok" if all(gates.values()) else "failed", "metrics": metrics, "gates": gates}
