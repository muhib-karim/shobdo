"""Axis 12: Mechanistic Circuit Fidelity, ACT Early-Exit Frontier & SAE Causal Steering."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

AXIS_ID = 12
AXIS_NAME = "mechanistic_circuit_and_steering"
AXIS_TITLE = "Mechanistic Circuit Fidelity, ACT Early-Exit Frontier & SAE Causal Steering"

TELEMETRY_FILE = "causal_interp_v2.json"
SAE_TELEMETRY_FILE = "sae_interp_v1.json"

EXPECTED_LOOPS: tuple[str, ...] = ("loop_1", "loop_2", "loop_3", "loop_4")
EXPECTED_FISHER_LAYERS: tuple[str, ...] = (
    "loop_0_embed",
    "loop_1",
    "loop_2",
    "loop_3",
    "loop_4",
    "final_enc_out",
)
MIN_FISHER_CRYSTALLIZE_GAIN_X = 5.0
MIN_ACT_FLOP_SAVINGS_PCT = 10.0


def _all_finite(obj: Any) -> bool:
    """Return True iff every numeric leaf in obj is strictly finite (RFC-8259 JSON safe)."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return True
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and _all_finite(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return False


def _load_json_or_telemetry(override_path: Path | None, default_name: str) -> dict[str, Any] | None:
    if override_path is not None:
        return json.loads(override_path.read_text(encoding="utf-8")) if override_path.is_file() else None
    p = REPO_ROOT / "results" / "telemetry" / default_name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _compute_fisher_ratio_pure(vectors: list[list[float]], labels: list[int]) -> float:
    """Pure-Python trace Fisher discriminant ratio tr(S_B) / tr(S_W)."""
    if not vectors or len(vectors) != len(labels):
        return 0.0
    dim = len(vectors[0])
    n = len(vectors)
    grand = [sum(v[d] for v in vectors) / float(n) for d in range(dim)]
    by_cls: dict[int, list[list[float]]] = {}
    for v, y in zip(vectors, labels):
        by_cls.setdefault(int(y), []).append(v)
    if len(by_cls) < 2:
        return 0.0

    sb_trace = 0.0
    sw_trace = 0.0
    for cls_vecs in by_cls.values():
        nc = len(cls_vecs)
        mean_c = [sum(v[d] for v in cls_vecs) / float(nc) for d in range(dim)]
        sb_trace += float(nc) * sum((mean_c[d] - grand[d]) ** 2 for d in range(dim))
        for v in cls_vecs:
            sw_trace += sum((v[d] - mean_c[d]) ** 2 for d in range(dim))
    if sw_trace <= 1e-12:
        return 0.0
    return sb_trace / sw_trace


def _compute_linear_cka_pure(x_mat: list[list[float]], y_mat: list[list[float]]) -> float:
    """Pure-Python unbiased-centered linear CKA between two [N, D] activation matrices."""
    n = len(x_mat)
    if n == 0 or n != len(y_mat):
        return 0.0
    dx, dy = len(x_mat[0]), len(y_mat[0])
    mx = [sum(r[j] for r in x_mat) / float(n) for j in range(dx)]
    my = [sum(r[j] for r in y_mat) / float(n) for j in range(dy)]
    xc = [[r[j] - mx[j] for j in range(dx)] for r in x_mat]
    yc = [[r[j] - my[j] for j in range(dy)] for r in y_mat]

    # Frobenius norm squared of X^T Y, X^T X, Y^T Y
    def _gram_frob_sq(a: list[list[float]], b: list[list[float]]) -> float:
        da, db = len(a[0]), len(b[0])
        total = 0.0
        for i in range(da):
            for j in range(db):
                s = sum(a[k][i] * b[k][j] for k in range(n))
                total += s * s
        return total

    num = _gram_frob_sq(xc, yc)
    den = math.sqrt(max(_gram_frob_sq(xc, xc) * _gram_frob_sq(yc, yc), 1e-18))
    return num / den


def _compute_mediation_recovery(clean_diff: float, patched_diff: float, source_diff: float) -> float:
    """Normalized causal logit-diff mediation recovery: (patched - clean) / (source - clean)."""
    denom = float(source_diff) - float(clean_diff)
    if abs(denom) < 1e-9:
        return 0.0
    return (float(patched_diff) - float(clean_diff)) / denom


def _run_mechanistic_invariant_probes() -> dict[str, Any]:
    """Run deterministic pure-Python mathematical invariant checks for Fisher, CKA, mediation, and ACT."""
    checks: dict[str, bool] = {}

    # 1. Fisher discriminant ratio separates well-clustered dialect representations vs collapsed ones
    clustered_vecs = [
        [3.0, 0.1], [3.2, -0.1], [2.9, 0.05],
        [-3.0, 0.1], [-2.8, -0.1], [-3.1, 0.0],
    ]
    collapsed_vecs = [
        [0.1, 0.2], [-0.1, -0.1], [0.05, -0.2],
        [-0.05, 0.1], [0.1, -0.15], [-0.1, 0.15],
    ]
    labels = [0, 0, 0, 1, 1, 1]
    f_sep = _compute_fisher_ratio_pure(clustered_vecs, labels)
    f_col = _compute_fisher_ratio_pure(collapsed_vecs, labels)
    checks["fisher_ratio_separates_clusters"] = bool(f_sep > 50.0 and f_sep > 10.0 * max(f_col, 1e-6))

    # 2. Linear CKA self-similarity == 1.0 and isotropic scale invariance
    x_mat = [[1.0, 2.0, -0.5], [0.5, -1.0, 1.5], [-1.5, 0.5, 0.25], [2.0, -0.5, -1.0]]
    x_scaled = [[3.7 * v for v in row] for row in x_mat]
    cka_self = _compute_linear_cka_pure(x_mat, x_mat)
    cka_scale = _compute_linear_cka_pure(x_mat, x_scaled)
    checks["linear_cka_self_and_scale_invariant"] = bool(
        abs(cka_self - 1.0) < 1e-6 and abs(cka_scale - 1.0) < 1e-6
    )

    # 3. Causal logit-diff mediation recovery endpoints (0.0, 0.5, 1.0) and shift invariance
    r0 = _compute_mediation_recovery(-2.0, -2.0, 2.0)
    r_half = _compute_mediation_recovery(-2.0, 0.0, 2.0)
    r1 = _compute_mediation_recovery(-2.0, 2.0, 2.0)
    r_shift = _compute_mediation_recovery(5.0, 7.0, 9.0)
    checks["causal_mediation_formula_exact"] = bool(
        abs(r0 - 0.0) < 1e-9
        and abs(r_half - 0.5) < 1e-9
        and abs(r1 - 1.0) < 1e-9
        and abs(r_shift - 0.5) < 1e-9
    )

    # 4. ACT relative FLOP savings identity (2 modes @ Loop 2, 4 @ Loop 3, 4 @ Loop 4 -> 20.0% saved)
    rel_flops = [0.5, 0.5, 0.75, 0.75, 0.75, 0.75, 1.0, 1.0, 1.0, 1.0]
    mean_rel = sum(rel_flops) / float(len(rel_flops))
    saved_pct = round((1.0 - mean_rel) * 100.0, 4)
    checks["act_flop_savings_identity"] = bool(abs(mean_rel - 0.8) < 1e-9 and abs(saved_pct - 20.0) < 1e-9)

    passed = sum(1 for ok in checks.values() if ok)
    total = len(checks)
    return {
        "passed": passed,
        "total": total,
        "all_passed": passed == total,
        "checks": checks,
    }


def _first_numeric(containers: list[dict[str, Any]], keys: tuple[str, ...]) -> float | None:
    """Return the first numeric (non-bool) value matching any key across candidate dicts."""
    for d in containers:
        if not isinstance(d, dict):
            continue
        for k in keys:
            val = d.get(k)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
    return None


def _extract_sae_steering_summary(sae_data: dict[str, Any] | None) -> dict[str, Any]:
    """Automatically incorporate results/telemetry/sae_interp_v1.json once harvested."""
    if not isinstance(sae_data, dict):
        return {
            "sae_available": False,
            "sae_live": False,
            "dry_run": False,
            "status": "pending_colab_harvest",
            "telemetry_file": f"results/telemetry/{SAE_TELEMETRY_FILE}",
            "explained_variance": None,
            "monosemantic_dialect_f1": None,
            "steering_shift": None,
            "steering_flip_rate_pct": None,
            "l0_sparsity": None,
            "dead_feature_pct": None,
            "dict_size": None,
        }

    is_dry_run = bool(sae_data.get("dry_run", False))
    # Search top-level plus common nested namespaces for schema tolerance
    candidate_dicts: list[dict[str, Any]] = [sae_data]
    for subkey in (
        "summary",
        "sae",
        "sae_metrics",
        "reconstruction",
        "dialect_features",
        "monosemanticity",
        "causal_steering",
        "steering",
        "metrics",
    ):
        sub = sae_data.get(subkey)
        if isinstance(sub, dict):
            candidate_dicts.append(sub)
    layers = sae_data.get("layers")
    if isinstance(layers, dict) and isinstance(layers.get("loop_2"), dict):
        candidate_dicts.append(layers["loop_2"])
    mono = sae_data.get("monosemantic_dialects")
    if isinstance(mono, dict) and isinstance(mono.get("summary"), dict):
        candidate_dicts.append(mono["summary"])
    cs = sae_data.get("causal_steering")
    if isinstance(cs, dict) and isinstance(cs.get("summary"), dict):
        candidate_dicts.append(cs["summary"])

    explained_var = _first_numeric(
        candidate_dicts,
        ("explained_variance", "explained_variance_ratio", "r2", "reconstruction_r2"),
    )
    if explained_var is None:
        ev_pct = _first_numeric(candidate_dicts, ("explained_variance_pct",))
        if ev_pct is not None:
            explained_var = round(ev_pct / 100.0, 6)
    if explained_var is None:
        fvu = _first_numeric(candidate_dicts, ("fvu", "fraction_variance_unexplained"))
        if fvu is not None:
            explained_var = round(1.0 - fvu, 6)

    dialect_f1 = _first_numeric(
        candidate_dicts,
        ("monosemantic_dialect_f1", "dialect_f1", "mean_monosemantic_f1", "macro_f1", "mean_f1", "macro_best_f1"),
    )
    steering_shift = _first_numeric(
        candidate_dicts,
        ("steering_shift", "causal_steering_shift", "mean_logit_shift", "logit_shift", "mean_steering_shift", "positive_boost_logit_shift"),
    )
    steering_flip_rate = _first_numeric(
        candidate_dicts,
        ("steering_flip_rate_pct", "causal_flip_rate_pct", "flip_rate_pct", "positive_boost_flip_rate_pct"),
    )
    l0_sparsity = _first_numeric(candidate_dicts, ("l0_sparsity", "mean_l0", "l0"))
    dead_feature_pct = _first_numeric(candidate_dicts, ("dead_feature_pct", "dead_latents_pct", "dead_latent_pct"))
    dict_size_val = _first_numeric(candidate_dicts, ("dict_size", "n_features", "num_latents", "n_latents"))

    sae_gates = {
        "explained_variance_positive": bool(explained_var is not None and explained_var > 0.0),
        "monosemantic_dialect_f1_positive": bool(dialect_f1 is not None and dialect_f1 > 0.0),
        "steering_shift_positive": bool(steering_shift is not None and steering_shift > 0.0),
        "sae_not_dry_run": bool(not is_dry_run),
    }

    return {
        "sae_available": bool(not is_dry_run),
        "sae_file_present": True,
        "sae_live": bool(not is_dry_run),
        "dry_run": is_dry_run,
        "status": "ok" if all(sae_gates.values()) else ("dry_run" if is_dry_run else "degraded"),
        "experiment_id": sae_data.get("experiment_id", "EXP-SAE-001"),
        "telemetry_file": f"results/telemetry/{SAE_TELEMETRY_FILE}",
        "explained_variance": explained_var,
        "monosemantic_dialect_f1": dialect_f1,
        "steering_shift": steering_shift,
        "steering_flip_rate_pct": steering_flip_rate,
        "l0_sparsity": l0_sparsity,
        "dead_feature_pct": dead_feature_pct,
        "dict_size": int(dict_size_val) if dict_size_val is not None else None,
        "gates": sae_gates,
    }


def run(
    causal_interp_path: Path | None = None,
    sae_interp_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Axis 12: Mechanistic Circuit Fidelity, ACT Early-Exit Frontier & SAE Causal Steering."""
    probes = _run_mechanistic_invariant_probes()
    causal = _load_json_or_telemetry(causal_interp_path, TELEMETRY_FILE)
    sae_data = _load_json_or_telemetry(sae_interp_path, SAE_TELEMETRY_FILE)
    sae_summary = _extract_sae_steering_summary(sae_data)

    if causal is None:
        metrics: dict[str, Any] = {
            "experiment_id": "EXP-INTERP-002",
            "sae_available": bool(sae_summary["sae_available"]),
            "sae_steering": sae_summary,
            "invariant_probes": probes,
        }
        gates = {
            "fisher_crystallize_then_canonicalize": False,
            "causal_mediation_monotonic_loops_1_to_4": False,
            "loop4_valid_flip_rate_100pct": False,
            "act_positive_flop_savings_bounded_cer": False,
            "mechanistic_math_invariants_ok": bool(probes["all_passed"]),
            "strict_json_finite": bool(_all_finite(metrics) and (sae_data is None or _all_finite(sae_data))),
        }
        return {
            "axis": AXIS_ID,
            "name": AXIS_NAME,
            "title": AXIS_TITLE,
            "status": "pending_colab_telemetry",
            "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
            "gates": gates,
            "metrics": metrics,
        }

    exps = causal.get("experiments") or {}
    patching_exp = exps.get("patching") or {}
    act_exp = exps.get("act") or {}
    roofline_exp = exps.get("roofline") or {}

    # 1. Fisher crystallize-then-canonicalize curve across loops 0..4 + final_enc_out
    rep_probe = patching_exp.get("representation_probing") or {}
    per_layer = rep_probe.get("per_layer") or {}
    fisher_by_layer: dict[str, float] = {}
    probe_acc_by_layer: dict[str, float] = {}
    for layer_name in EXPECTED_FISHER_LAYERS:
        row = per_layer.get(layer_name)
        if isinstance(row, dict):
            if "fisher_discriminant_ratio" in row:
                fisher_by_layer[layer_name] = float(row["fisher_discriminant_ratio"])
            if "linear_probe_accuracy_pct" in row:
                probe_acc_by_layer[layer_name] = float(row["linear_probe_accuracy_pct"])

    f_l0 = fisher_by_layer.get("loop_0_embed")
    f_l2 = fisher_by_layer.get("loop_2")
    f_final = fisher_by_layer.get("final_enc_out")
    crystallize_gain_x = round(f_l2 / f_l0, 4) if (f_l0 is not None and f_l2 is not None and f_l0 > 0.0) else None
    canonicalize_decay_x = (
        round(f_l2 / f_final, 4) if (f_final is not None and f_l2 is not None and f_final > 0.0) else None
    )
    fisher_peak_is_loop2 = bool(
        f_l0 is not None
        and f_l2 is not None
        and f_final is not None
        and len(fisher_by_layer) == len(EXPECTED_FISHER_LAYERS)
        and f_l2 > f_l0
        and f_l2 > f_final
        and f_l2 >= max(fisher_by_layer.values()) - 1e-12
        and (crystallize_gain_x is not None and crystallize_gain_x >= MIN_FISHER_CRYSTALLIZE_GAIN_X)
    )

    p_l0 = probe_acc_by_layer.get("loop_0_embed")
    p_l2 = probe_acc_by_layer.get("loop_2")
    p_final = probe_acc_by_layer.get("final_enc_out")
    linear_probe_peak_is_loop2 = bool(
        p_l0 is not None
        and p_l2 is not None
        and p_final is not None
        and p_l2 > p_l0
        and p_l2 > p_final
        and p_l2 >= max(probe_acc_by_layer.values()) - 1e-12
    )

    fisher_summary = {
        "peak_fisher_loop": rep_probe.get("peak_fisher_loop"),
        "peak_linear_probe_loop": rep_probe.get("peak_linear_probe_loop"),
        "fisher_by_layer": fisher_by_layer,
        "linear_probe_accuracy_by_layer_pct": probe_acc_by_layer,
        "crystallize_gain_loop2_over_loop0_x": crystallize_gain_x,
        "canonicalize_decay_loop2_over_final_x": canonicalize_decay_x,
        "fisher_peak_at_loop2_over_loop0_and_final": fisher_peak_is_loop2,
        "linear_probe_peak_at_loop2": linear_probe_peak_is_loop2,
        "adjacent_loop_cka": rep_probe.get("adjacent_loop_cka") or [],
    }

    # 2. ONNX graph-surgery causal patching across loops 1..4
    cp_block = patching_exp.get("causal_patching") or {}
    cp_per_loop = cp_block.get("per_loop") or {}
    mediation_curve: list[float] = []
    flip_valid_curve: list[float] = []
    flip_all_curve: list[float] = []
    patching_loops_out: dict[str, dict[str, Any]] = {}
    for lkey in EXPECTED_LOOPS:
        row = cp_per_loop.get(lkey)
        if not isinstance(row, dict):
            continue
        med = float(row["causal_logit_mediation_mean"])
        fv = float(row["causal_region_flip_rate_valid_pairs_pct"])
        fa = float(row["causal_region_flip_rate_pct"])
        mediation_curve.append(med)
        flip_valid_curve.append(fv)
        flip_all_curve.append(fa)
        patching_loops_out[lkey] = {
            "loop": int(row.get("loop", len(mediation_curve))),
            "causal_logit_mediation_mean": med,
            "causal_logit_mediation_median": row.get("causal_logit_mediation_median"),
            "causal_region_flip_rate_pct": fa,
            "causal_region_flip_rate_valid_pairs_pct": fv,
            "mean_logit_diff_shift": row.get("mean_logit_diff_shift"),
        }

    mediation_monotonic = bool(
        len(mediation_curve) == len(EXPECTED_LOOPS)
        and all(mediation_curve[i] < mediation_curve[i + 1] for i in range(len(mediation_curve) - 1))
    )
    loop4_valid_flip = flip_valid_curve[-1] if len(flip_valid_curve) == len(EXPECTED_LOOPS) else None
    loop1_med = mediation_curve[0] if len(mediation_curve) == len(EXPECTED_LOOPS) else None
    loop4_med = mediation_curve[-1] if len(mediation_curve) == len(EXPECTED_LOOPS) else None

    # Mean-pooled ablation monotonicity cross-check
    mp_per_loop = (patching_exp.get("causal_patching_mean_pooled_ablation") or {}).get("per_loop") or {}
    mp_curve = [
        float(mp_per_loop[k]["causal_logit_mediation_mean"])
        for k in EXPECTED_LOOPS
        if isinstance(mp_per_loop.get(k), dict) and "causal_logit_mediation_mean" in mp_per_loop[k]
    ]
    mp_monotonic = bool(
        len(mp_curve) == len(EXPECTED_LOOPS)
        and all(mp_curve[i] < mp_curve[i + 1] for i in range(len(mp_curve) - 1))
    )

    causal_patching_summary = {
        "n_parallel_groups": patching_exp.get("n_parallel_groups"),
        "n_utterances_probed": patching_exp.get("n_utterances_probed"),
        "n_matched_pairs": patching_exp.get("n_matched_pairs"),
        "valid_both_correct_pairs": patching_exp.get("valid_both_correct_pairs"),
        "peak_causal_mediation_loop": cp_block.get("peak_causal_mediation_loop"),
        "peak_region_flip_loop": cp_block.get("peak_region_flip_loop"),
        "loop1_mediation_mean": loop1_med,
        "loop4_mediation_mean": loop4_med,
        "mediation_gain_loop1_to_loop4": (
            round(loop4_med - loop1_med, 4) if (loop1_med is not None and loop4_med is not None) else None
        ),
        "loop4_valid_flip_rate_pct": loop4_valid_flip,
        "mediation_curve_loops_1_to_4": mediation_curve,
        "mediation_strictly_monotonic": mediation_monotonic,
        "mean_pooled_ablation_curve_loops_1_to_4": mp_curve,
        "mean_pooled_ablation_strictly_monotonic": mp_monotonic,
        "per_loop": patching_loops_out,
    }

    # 3. ACT Early-Exit Frontier
    pareto = act_exp.get("pareto_summary") or {}
    per_mode_opt = pareto.get("per_mode_optimal") or {}
    cer_tol = float(pareto.get("cer_tolerance_pp", 1.0))
    modes_eval = int(pareto.get("modes_evaluated", len(per_mode_opt)))
    flops_saved_pct = float(pareto["mean_encoder_flops_saved_pct"]) if "mean_encoder_flops_saved_pct" in pareto else None
    rel_flops = float(pareto["mean_relative_encoder_flops"]) if "mean_relative_encoder_flops" in pareto else None
    act_speedup = float(pareto["mean_encoder_speedup_vs_loop4"]) if "mean_encoder_speedup_vs_loop4" in pareto else None

    mode_deltas: dict[str, float] = {}
    mode_exits: dict[str, int] = {}
    for mode_name, mrow in per_mode_opt.items():
        if isinstance(mrow, dict) and "delta_cer_vs_loop4_pp" in mrow:
            mode_deltas[mode_name] = float(mrow["delta_cer_vs_loop4_pp"])
            if "optimal_exit_loop" in mrow:
                mode_exits[mode_name] = int(mrow["optimal_exit_loop"])

    max_mode_delta_cer = max(mode_deltas.values()) if mode_deltas else None
    flop_identity_ok = bool(
        flops_saved_pct is not None
        and rel_flops is not None
        and abs(flops_saved_pct - (1.0 - rel_flops) * 100.0) <= 0.15
    )
    act_bounded_cer = bool(
        modes_eval > 0
        and len(mode_deltas) == modes_eval
        and max_mode_delta_cer is not None
        and max_mode_delta_cer <= cer_tol + 1e-9
    )
    act_gate_ok = bool(
        flops_saved_pct is not None
        and flops_saved_pct >= MIN_ACT_FLOP_SAVINGS_PCT
        and act_speedup is not None
        and act_speedup > 1.0
        and flop_identity_ok
        and act_bounded_cer
    )

    act_summary = {
        "modes_evaluated": modes_eval,
        "cer_tolerance_pp": cer_tol,
        "mean_optimal_exit_loop": pareto.get("mean_optimal_exit_loop"),
        "mean_relative_encoder_flops": rel_flops,
        "mean_encoder_flops_saved_pct": flops_saved_pct,
        "mean_encoder_speedup_vs_loop4": act_speedup,
        "max_mode_delta_cer_vs_loop4_pp": max_mode_delta_cer,
        "early_converging_modes": pareto.get("early_converging_modes") or [],
        "deep_reasoning_modes": pareto.get("deep_reasoning_modes") or [],
        "per_mode_exit_loop": mode_exits,
        "per_mode_delta_cer_vs_loop4_pp": mode_deltas,
        "all_modes_within_cer_tolerance": act_bounded_cer,
        "flop_savings_identity_ok": flop_identity_ok,
    }

    # 4. Compact roofline snapshot from causal_interp_v2.json
    roof_engines = roofline_exp.get("engines") or {}
    roofline_snapshot = {
        eid: {
            "recommended_threads": ed.get("recommended_threads"),
            "recommended_p50_ms": ed.get("recommended_p50_ms"),
            "recommended_p99_ms": ed.get("recommended_p99_ms"),
            "best_throughput_qps": ed.get("best_throughput_qps"),
        }
        for eid, ed in roof_engines.items()
        if isinstance(ed, dict) and ed.get("status") == "ok"
    }

    metrics = {
        "experiment_id": causal.get("experiment_id", "EXP-INTERP-002"),
        "dry_run": bool(causal.get("dry_run", False)),
        "elapsed_s": causal.get("elapsed_s"),
        "sae_available": bool(sae_summary["sae_available"]),
        "fisher_curve": fisher_summary,
        "causal_patching": causal_patching_summary,
        "act_frontier": act_summary,
        "sae_steering": sae_summary,
        "roofline_snapshot": roofline_snapshot,
        "invariant_probes": probes,
    }

    raw_finite = _all_finite(causal) and (sae_data is None or _all_finite(sae_data))
    metrics_finite = _all_finite(metrics)
    if metrics_finite:
        try:
            json.dumps(metrics, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            metrics_finite = False

    gates: dict[str, bool] = {
        "causal_interp_not_dry_run": bool(not causal.get("dry_run", False)),
        "fisher_crystallize_then_canonicalize": bool(fisher_peak_is_loop2 and linear_probe_peak_is_loop2),
        "causal_mediation_monotonic_loops_1_to_4": bool(mediation_monotonic),
        "loop4_valid_flip_rate_100pct": bool(loop4_valid_flip is not None and loop4_valid_flip >= 100.0 - 1e-6),
        "act_positive_flop_savings_bounded_cer": bool(act_gate_ok),
        "mechanistic_math_invariants_ok": bool(probes["all_passed"]),
        "strict_json_finite": bool(raw_finite and metrics_finite),
    }

    if sae_data is not None and sae_summary["sae_available"]:
        gates["sae_steering_metrics_valid"] = bool(all((sae_summary.get("gates") or {}).values()))

    status = "ok" if all(gates.values()) else "degraded"
    return {
        "axis": AXIS_ID,
        "name": AXIS_NAME,
        "title": AXIS_TITLE,
        "status": status,
        "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
        "gates": gates,
        "metrics": metrics,
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
