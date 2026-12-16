"""Axis 12: Mechanistic Circuit Fidelity, ACT Early-Exit Frontier & SAE Causal Steering."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .axes._common import all_finite as _all_finite, load_json_or_telemetry as _load_json_or_telemetry, strict_json_finite

REPO_ROOT = Path(__file__).resolve().parents[1]
AXIS_ID, AXIS_NAME, AXIS_TITLE = 12, "mechanistic_circuit_and_steering", "Mechanistic Circuit Fidelity, ACT Early-Exit Frontier & SAE Causal Steering"
TELEMETRY_FILE, SAE_TELEMETRY_FILE = "causal_interp_v2.json", "sae_interp_v1.json"
EXPECTED_LOOPS, EXPECTED_FISHER_LAYERS = ("loop_1", "loop_2", "loop_3", "loop_4"), ("loop_0_embed", "loop_1", "loop_2", "loop_3", "loop_4", "final_enc_out")
MIN_FISHER_CRYSTALLIZE_GAIN_X, MIN_ACT_FLOP_SAVINGS_PCT = 5.0, 10.0


def _compute_fisher_ratio_pure(vectors: list[list[float]], labels: list[int]) -> float:
    if not vectors or len(vectors) != len(labels):
        return 0.0
    dim, n = len(vectors[0]), len(vectors)
    grand = [sum(v[d] for v in vectors) / float(n) for d in range(dim)]
    by_cls: dict[int, list[list[float]]] = {}
    for v, y in zip(vectors, labels):
        by_cls.setdefault(int(y), []).append(v)
    if len(by_cls) < 2:
        return 0.0
    sb, sw = 0.0, 0.0
    for cv in by_cls.values():
        nc = len(cv)
        mc = [sum(v[d] for v in cv) / float(nc) for d in range(dim)]
        sb += float(nc) * sum((mc[d] - grand[d]) ** 2 for d in range(dim))
        sw += sum((v[d] - mc[d]) ** 2 for v in cv for d in range(dim))
    return 0.0 if sw <= 1e-12 else sb / sw


def _compute_linear_cka_pure(x_mat: list[list[float]], y_mat: list[list[float]]) -> float:
    n = len(x_mat)
    if n == 0 or n != len(y_mat):
        return 0.0
    dx, dy = len(x_mat[0]), len(y_mat[0])
    mx, my = [sum(r[j] for r in x_mat) / float(n) for j in range(dx)], [sum(r[j] for r in y_mat) / float(n) for j in range(dy)]
    xc, yc = [[r[j] - mx[j] for j in range(dx)] for r in x_mat], [[r[j] - my[j] for j in range(dy)] for r in y_mat]
    _gf = lambda a, b: sum(sum(a[k][i] * b[k][j] for k in range(n)) ** 2 for i in range(len(a[0])) for j in range(len(b[0])))
    return _gf(xc, yc) / math.sqrt(max(_gf(xc, xc) * _gf(yc, yc), 1e-18))


def _compute_mediation_recovery(clean_diff: float, patched_diff: float, source_diff: float) -> float:
    denom = float(source_diff) - float(clean_diff)
    return 0.0 if abs(denom) < 1e-9 else (float(patched_diff) - float(clean_diff)) / denom


def _run_mechanistic_invariant_probes() -> dict[str, Any]:
    f_sep = _compute_fisher_ratio_pure([[3.0, 0.1], [3.2, -0.1], [2.9, 0.05], [-3.0, 0.1], [-2.8, -0.1], [-3.1, 0.0]], [0, 0, 0, 1, 1, 1])
    f_col = _compute_fisher_ratio_pure([[0.1, 0.2], [-0.1, -0.1], [0.05, -0.2], [-0.05, 0.1], [0.1, -0.15], [-0.1, 0.15]], [0, 0, 0, 1, 1, 1])
    xm = [[1.0, 2.0, -0.5], [0.5, -1.0, 1.5], [-1.5, 0.5, 0.25], [2.0, -0.5, -1.0]]
    m_rel = sum((0.5, 0.5, 0.75, 0.75, 0.75, 0.75, 1.0, 1.0, 1.0, 1.0)) / 10.0
    checks = {
        "fisher_ratio_separates_clusters": bool(f_sep > 50.0 and f_sep > 10.0 * max(f_col, 1e-6)),
        "linear_cka_self_and_scale_invariant": bool(abs(_compute_linear_cka_pure(xm, xm) - 1.0) < 1e-6 and abs(_compute_linear_cka_pure(xm, [[3.7 * v for v in r] for r in xm]) - 1.0) < 1e-6),
        "causal_mediation_formula_exact": bool(abs(_compute_mediation_recovery(-2.0, -2.0, 2.0)) < 1e-9 and abs(_compute_mediation_recovery(-2.0, 0.0, 2.0) - 0.5) < 1e-9 and abs(_compute_mediation_recovery(-2.0, 2.0, 2.0) - 1.0) < 1e-9 and abs(_compute_mediation_recovery(5.0, 7.0, 9.0) - 0.5) < 1e-9),
        "act_flop_savings_identity": bool(abs(m_rel - 0.8) < 1e-9 and abs(round((1.0 - m_rel) * 100.0, 4) - 20.0) < 1e-9),
    }
    passed = sum(1 for ok in checks.values() if ok)
    return {"passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks}


def _first_numeric(containers: list[dict[str, Any]], keys: tuple[str, ...]) -> float | None:
    for d in containers:
        if isinstance(d, dict):
            for k in keys:
                if isinstance((v := d.get(k)), (int, float)) and not isinstance(v, bool):
                    return float(v)
    return None


def _extract_sae_steering_summary(sae_data: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(sae_data, dict):
        return {"sae_available": False, "sae_live": False, "dry_run": False, "status": "pending_colab_harvest", "telemetry_file": f"results/telemetry/{SAE_TELEMETRY_FILE}",
                **{k: None for k in ("explained_variance", "monosemantic_dialect_f1", "steering_shift", "steering_flip_rate_pct", "l0_sparsity", "dead_feature_pct", "dict_size")}}
    is_dry = bool(sae_data.get("dry_run", False))
    cands = [sae_data] + [sub for k in ("summary", "sae", "sae_metrics", "reconstruction", "dialect_features", "monosemanticity", "causal_steering", "steering", "metrics") if isinstance(sub := sae_data.get(k), dict)]
    if isinstance((layers := sae_data.get("layers")), dict) and isinstance(layers.get("loop_2"), dict):
        cands.append(layers["loop_2"])
    for k in ("monosemantic_dialects", "causal_steering"):
        if isinstance((b := sae_data.get(k)), dict) and isinstance(b.get("summary"), dict):
            cands.append(b["summary"])
    ev = _first_numeric(cands, ("explained_variance", "explained_variance_ratio", "r2", "reconstruction_r2"))
    if ev is None and (ep := _first_numeric(cands, ("explained_variance_pct",))) is not None:
        ev = round(ep / 100.0, 6)
    if ev is None and (fvu := _first_numeric(cands, ("fvu", "fraction_variance_unexplained"))) is not None:
        ev = round(1.0 - fvu, 6)
    f1 = _first_numeric(cands, ("monosemantic_dialect_f1", "dialect_f1", "mean_monosemantic_f1", "macro_f1", "mean_f1", "macro_best_f1"))
    shift = _first_numeric(cands, ("steering_shift", "causal_steering_shift", "mean_logit_shift", "logit_shift", "mean_steering_shift", "positive_boost_logit_shift"))
    flip, l0 = _first_numeric(cands, ("steering_flip_rate_pct", "causal_flip_rate_pct", "flip_rate_pct", "positive_boost_flip_rate_pct")), _first_numeric(cands, ("l0_sparsity", "mean_l0", "l0"))
    dead, ds = _first_numeric(cands, ("dead_feature_pct", "dead_latents_pct", "dead_latent_pct")), _first_numeric(cands, ("dict_size", "n_features", "num_latents", "n_latents"))
    sg = {"explained_variance_positive": bool(ev is not None and ev > 0.0), "monosemantic_dialect_f1_positive": bool(f1 is not None and f1 > 0.0), "steering_shift_positive": bool(shift is not None and shift > 0.0), "sae_not_dry_run": not is_dry}
    return {"sae_available": not is_dry, "sae_file_present": True, "sae_live": not is_dry, "dry_run": is_dry, "status": "ok" if all(sg.values()) else ("dry_run" if is_dry else "degraded"),
            "experiment_id": sae_data.get("experiment_id", "EXP-SAE-001"), "telemetry_file": f"results/telemetry/{SAE_TELEMETRY_FILE}", "explained_variance": ev,
            "monosemantic_dialect_f1": f1, "steering_shift": shift, "steering_flip_rate_pct": flip, "l0_sparsity": l0, "dead_feature_pct": dead, "dict_size": int(ds) if ds is not None else None, "gates": sg}


def run(causal_interp_path: Path | None = None, sae_interp_path: Path | None = None) -> dict[str, Any]:
    probes = _run_mechanistic_invariant_probes()
    causal, sae_data = _load_json_or_telemetry(causal_interp_path, TELEMETRY_FILE, repo_root=REPO_ROOT), _load_json_or_telemetry(sae_interp_path, SAE_TELEMETRY_FILE, repo_root=REPO_ROOT)
    sae_sum = _extract_sae_steering_summary(sae_data)
    if causal is None:
        metrics: dict[str, Any] = {"experiment_id": "EXP-INTERP-002", "sae_available": bool(sae_sum["sae_available"]), "sae_steering": sae_sum, "invariant_probes": probes}
        return {"axis": AXIS_ID, "name": AXIS_NAME, "title": AXIS_TITLE, "status": "pending_colab_telemetry", "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
                "gates": {k: False for k in ("fisher_crystallize_then_canonicalize", "causal_mediation_monotonic_loops_1_to_4", "loop4_valid_flip_rate_100pct", "act_positive_flop_savings_bounded_cer")} | {"mechanistic_math_invariants_ok": bool(probes["all_passed"]), "strict_json_finite": bool(_all_finite(metrics) and (sae_data is None or _all_finite(sae_data)))}, "metrics": metrics}

    exps = causal.get("experiments") or {}
    patching_exp, act_exp, roof_exp = exps.get("patching") or {}, exps.get("act") or {}, exps.get("roofline") or {}
    rep_probe = patching_exp.get("representation_probing") or {}
    pl = rep_probe.get("per_layer") or {}
    f_by = {k: float(pl[k]["fisher_discriminant_ratio"]) for k in EXPECTED_FISHER_LAYERS if isinstance(pl.get(k), dict) and "fisher_discriminant_ratio" in pl[k]}
    p_by = {k: float(pl[k]["linear_probe_accuracy_pct"]) for k in EXPECTED_FISHER_LAYERS if isinstance(pl.get(k), dict) and "linear_probe_accuracy_pct" in pl[k]}
    f0, f2, ff, p0, p2, pf = f_by.get("loop_0_embed"), f_by.get("loop_2"), f_by.get("final_enc_out"), p_by.get("loop_0_embed"), p_by.get("loop_2"), p_by.get("final_enc_out")
    cgain, cdecay = (round(f2 / f0, 4) if (f0 and f2 is not None) else None), (round(f2 / ff, 4) if (ff and f2 is not None) else None)
    f_peak = bool(None not in (f0, f2, ff) and len(f_by) == len(EXPECTED_FISHER_LAYERS) and f2 > f0 and f2 > ff and f2 >= max(f_by.values()) - 1e-12 and cgain is not None and cgain >= MIN_FISHER_CRYSTALLIZE_GAIN_X)
    p_peak = bool(None not in (p0, p2, pf) and p2 > p0 and p2 > pf and p2 >= max(p_by.values()) - 1e-12)
    fisher_sum = {"peak_fisher_loop": rep_probe.get("peak_fisher_loop"), "peak_linear_probe_loop": rep_probe.get("peak_linear_probe_loop"), "fisher_by_layer": f_by, "linear_probe_accuracy_by_layer_pct": p_by,
                  "crystallize_gain_loop2_over_loop0_x": cgain, "canonicalize_decay_loop2_over_final_x": cdecay, "fisher_peak_at_loop2_over_loop0_and_final": f_peak, "linear_probe_peak_at_loop2": p_peak, "adjacent_loop_cka": rep_probe.get("adjacent_loop_cka") or []}

    cp = patching_exp.get("causal_patching") or {}
    cp_pl, med_c, fv_c, cp_out = cp.get("per_loop") or {}, [], [], {}
    for lk in EXPECTED_LOOPS:
        if isinstance((row := cp_pl.get(lk)), dict):
            med, fv = float(row["causal_logit_mediation_mean"]), float(row["causal_region_flip_rate_valid_pairs_pct"])
            med_c.append(med); fv_c.append(fv)
            cp_out[lk] = {"loop": int(row.get("loop", len(med_c))), "causal_logit_mediation_mean": med, "causal_logit_mediation_median": row.get("causal_logit_mediation_median"),
                          "causal_region_flip_rate_pct": float(row["causal_region_flip_rate_pct"]), "causal_region_flip_rate_valid_pairs_pct": fv, "mean_logit_diff_shift": row.get("mean_logit_diff_shift")}
    med_mono = bool(len(med_c) == len(EXPECTED_LOOPS) and all(med_c[i] < med_c[i + 1] for i in range(len(med_c) - 1)))
    l4_fv, l1_m, l4_m = (fv_c[-1], med_c[0], med_c[-1]) if len(med_c) == len(EXPECTED_LOOPS) else (None, None, None)
    mp_pl = (patching_exp.get("causal_patching_mean_pooled_ablation") or {}).get("per_loop") or {}
    mp_c = [float(mp_pl[k]["causal_logit_mediation_mean"]) for k in EXPECTED_LOOPS if isinstance(mp_pl.get(k), dict) and "causal_logit_mediation_mean" in mp_pl[k]]
    causal_sum = {**{k: patching_exp.get(k) for k in ("n_parallel_groups", "n_utterances_probed", "n_matched_pairs", "valid_both_correct_pairs")},
                  "peak_causal_mediation_loop": cp.get("peak_causal_mediation_loop"), "peak_region_flip_loop": cp.get("peak_region_flip_loop"),
                  "loop1_mediation_mean": l1_m, "loop4_mediation_mean": l4_m, "mediation_gain_loop1_to_loop4": round(l4_m - l1_m, 4) if (l1_m is not None and l4_m is not None) else None,
                  "loop4_valid_flip_rate_pct": l4_fv, "mediation_curve_loops_1_to_4": med_c, "mediation_strictly_monotonic": med_mono,
                  "mean_pooled_ablation_curve_loops_1_to_4": mp_c, "mean_pooled_ablation_strictly_monotonic": bool(len(mp_c) == len(EXPECTED_LOOPS) and all(mp_c[i] < mp_c[i + 1] for i in range(len(mp_c) - 1))), "per_loop": cp_out}

    pareto = act_exp.get("pareto_summary") or {}
    pmo = pareto.get("per_mode_optimal") or {}
    cer_tol, modes_eval = float(pareto.get("cer_tolerance_pp", 1.0)), int(pareto.get("modes_evaluated", len(pmo)))
    fl_saved, rel_fl, act_spd = (float(pareto[k]) if k in pareto else None for k in ("mean_encoder_flops_saved_pct", "mean_relative_encoder_flops", "mean_encoder_speedup_vs_loop4"))
    m_deltas = {m: float(r["delta_cer_vs_loop4_pp"]) for m, r in pmo.items() if isinstance(r, dict) and "delta_cer_vs_loop4_pp" in r}
    m_exits = {m: int(r["optimal_exit_loop"]) for m, r in pmo.items() if isinstance(r, dict) and "delta_cer_vs_loop4_pp" in r and "optimal_exit_loop" in r}
    max_md = max(m_deltas.values()) if m_deltas else None
    flop_id_ok = bool(fl_saved is not None and rel_fl is not None and abs(fl_saved - (1.0 - rel_fl) * 100.0) <= 0.15)
    act_cer_ok = bool(modes_eval > 0 and len(m_deltas) == modes_eval and max_md is not None and max_md <= cer_tol + 1e-9)
    act_sum = {"modes_evaluated": modes_eval, "cer_tolerance_pp": cer_tol, "mean_optimal_exit_loop": pareto.get("mean_optimal_exit_loop"), "mean_relative_encoder_flops": rel_fl,
               "mean_encoder_flops_saved_pct": fl_saved, "mean_encoder_speedup_vs_loop4": act_spd, "max_mode_delta_cer_vs_loop4_pp": max_md,
               "early_converging_modes": pareto.get("early_converging_modes") or [], "deep_reasoning_modes": pareto.get("deep_reasoning_modes") or [],
               "per_mode_exit_loop": m_exits, "per_mode_delta_cer_vs_loop4_pp": m_deltas, "all_modes_within_cer_tolerance": act_cer_ok, "flop_savings_identity_ok": flop_id_ok}
    roof_snap = {eid: {k: ed.get(k) for k in ("recommended_threads", "recommended_p50_ms", "recommended_p99_ms", "best_throughput_qps")}
                 for eid, ed in (roof_exp.get("engines") or {}).items() if isinstance(ed, dict) and ed.get("status") == "ok"}
    metrics = {"experiment_id": causal.get("experiment_id", "EXP-INTERP-002"), "dry_run": bool(causal.get("dry_run", False)), "elapsed_s": causal.get("elapsed_s"),
               "sae_available": bool(sae_sum["sae_available"]), "fisher_curve": fisher_sum, "causal_patching": causal_sum,
               "act_frontier": act_sum, "sae_steering": sae_sum, "roofline_snapshot": roof_snap, "invariant_probes": probes}
    gates: dict[str, bool] = {"causal_interp_not_dry_run": bool(not causal.get("dry_run", False)), "fisher_crystallize_then_canonicalize": bool(f_peak and p_peak),
                              "causal_mediation_monotonic_loops_1_to_4": med_mono, "loop4_valid_flip_rate_100pct": bool(l4_fv is not None and l4_fv >= 100.0 - 1e-6),
                              "act_positive_flop_savings_bounded_cer": bool(fl_saved is not None and fl_saved >= MIN_ACT_FLOP_SAVINGS_PCT and act_spd is not None and act_spd > 1.0 and flop_id_ok and act_cer_ok),
                              "mechanistic_math_invariants_ok": bool(probes["all_passed"]), "strict_json_finite": strict_json_finite(metrics, causal, sae_data)}
    if sae_data is not None and sae_sum["sae_available"]:
        gates["sae_steering_metrics_valid"] = bool(all((sae_sum.get("gates") or {}).values()))
    return {"axis": AXIS_ID, "name": AXIS_NAME, "title": AXIS_TITLE, "status": "ok" if all(gates.values()) else "degraded",
            "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}", "gates": gates, "metrics": metrics}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
