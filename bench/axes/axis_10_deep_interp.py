"""Axis 10: Deep Mechanistic Interpretability, Thread Scaling & 3-Objective Pareto (EXP-INTERP-001)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._common import all_finite as _all_finite, load_json_or_telemetry as _load_json_or_telemetry, strict_json_finite

AXIS_ID = 10
AXIS_NAME = "deep_mechanistic_and_scaling"
TELEMETRY_FILE = "interp_deep_v1.json"
STAT_AUDIT_FILE = "statistical_audit_v1.json"
EXPECTED_ONNX_COUNT = 7
EDGE_SHARD_CAP_BYTES = 30_000_000
INT8_THEORETICAL_CEILING_DB = 48.16
MIN_MODEL_EFFECTIVE_RANK_PCT = 70.0


def _extract_stat_audit_summary(stat_audit: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(stat_audit, dict) or not stat_audit:
        return {"present": False}
    hl = stat_audit.get("headline_findings") or {}
    pf, rd, ss = hl.get("platform_edge_and_quantization") or {}, hl.get("read_v2_vs_tesseract_dominance") or {}, hl.get("sense_v2_region_id_and_scaling") or {}
    fp = (stat_audit.get("cross_modal_edge_pareto") or {}).get("combined_platform_footprint") or {}
    qs, sc, auto = stat_audit.get("quantization_sensitivity") or {}, stat_audit.get("scaling_laws") or {}, stat_audit.get("autoresearch_trajectory") or {}
    ear_sc = sc.get("ear_streaming_scale_trajectory") or {}
    return {
        "present": True, "telemetry_file": f"results/telemetry/{STAT_AUDIT_FILE}",
        "four_modality_default_lite_mb": fp.get("four_modality_default_lite_mb") or pf.get("four_modality_default_lite_mb"),
        "compression_ratio_4modality_vs_banglat5_alone": fp.get("compression_ratio_4modality_vs_banglat5_alone"),
        "quantization_matched_task_count": qs.get("shipped_v1_matched_task_count"), "quantization_max_abs_drift_pp": qs.get("shipped_v1_max_abs_drift_pp"),
        "quantization_mean_delta_pp": qs.get("shipped_v1_mean_delta_pp"), "quantization_all_within_0_5pp": qs.get("shipped_v1_all_within_0_5pp"),
        "ear_streaming_scale_exponent_beam8": ear_sc.get("two_point_effective_exponent_beam8"),
        "sense_v2_loop_depth_banglatlit_alpha": ss.get("loop_depth_banglatlit_alpha"), "sense_v2_loop_depth_banglatlit_r2": ss.get("loop_depth_banglatlit_r2"),
        "autoresearch_total_experiments": auto.get("total_experiments"), "autoresearch_overall_keep_rate_pct": auto.get("overall_keep_rate_pct"),
        "autoresearch_total_gpu_hours": auto.get("total_gpu_budget_hours"),
        "read_v2_pareto_dominates_tesseract_all_4_splits": rd.get("pareto_dominates_tesseract_all_4_splits"),
    }


def run(interp_path: Path | None = None, stat_audit_path: Path | None = None) -> dict[str, Any]:
    interp = _load_json_or_telemetry(interp_path, TELEMETRY_FILE)
    stat_summary = _extract_stat_audit_summary(_load_json_or_telemetry(stat_audit_path, STAT_AUDIT_FILE))
    if interp is None:
        metrics: dict[str, Any] = {"experiment_id": "EXP-INTERP-001", "audited_onnx_count": 0, "expected_onnx_count": EXPECTED_ONNX_COUNT, "statistical_audit": stat_summary}
        return {"axis": AXIS_ID, "name": AXIS_NAME, "status": "pending_colab_telemetry", "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
                "gates": {"all_7_onnx_audited_under_30mb": False, "zero_conv_integer_all_7": False, "voice_dsp_exceeds_int8_ceiling_48db": False,
                          "all_models_effective_rank_ge_70pct": False, "shobdo_100pct_pareto_frontier": False, "strict_json_finite": bool(_all_finite(metrics))},
                "metrics": metrics}

    audit = interp.get("onnx_graph_and_weight_audit") or {}
    ag, models = audit.get("gates") or {}, audit.get("models") or {}
    expected_count, audited_count = int(audit.get("expected_count", EXPECTED_ONNX_COUNT)), int(audit.get("audited_count", len(models)))
    per_model_audit, model_eranks, voice_drs, voice_contrast, ceiling_db = {}, {}, [], {}, INT8_THEORETICAL_CEILING_DB

    for mk, md in models.items():
        if not isinstance(md, dict):
            continue
        an, wp, wm = md.get("anatomy") or {}, md.get("weight_profile_summary") or {}, md.get("weight_profile_meta") or {}
        if wm.get("int8_theoretical_ceiling_db") is not None:
            ceiling_db = float(wm["int8_theoretical_ceiling_db"])
        er, dr, sb, ci = wp.get("mean_effective_rank_pct"), wp.get("max_dynamic_range_db"), an.get("size_bytes"), an.get("conv_integer_count")
        if er is not None:
            model_eranks[mk] = float(er)
        if md.get("family") == "voice":
            if dr is not None:
                voice_drs.append(float(dr))
            ct = md.get("fp32_vs_quantized_contrast") or {}
            fp, q = ct.get("fp32_retained_layers") or {}, ct.get("quantized_layers") or {}
            voice_contrast[mk] = {"dsp_fp32_node_count": an.get("dsp_fp32_node_count"), "fp32_retained_max_dynamic_range_db": fp.get("max_dynamic_range_db"),
                                  "fp32_retained_mean_dynamic_range_db": fp.get("mean_dynamic_range_db"), "quantized_max_dynamic_range_db": q.get("max_dynamic_range_db"),
                                  "quantized_mean_dynamic_range_db": q.get("mean_dynamic_range_db")}
        per_model_audit[mk] = {
            "family": md.get("family"), "filename": md.get("filename"), "quant_strategy": md.get("quant_strategy"),
            "size_bytes": int(sb) if sb is not None else None, "size_mb": an.get("size_mb"),
            "under_30mb": bool(an.get("under_30mb", False) and sb is not None and int(sb) < EDGE_SHARD_CAP_BYTES),
            "parameter_count": an.get("parameter_count"), "conv_integer_count": int(ci) if ci is not None else None,
            "total_quant_ops": (an.get("quant_op_counts") or {}).get("total_quant_ops"),
            "mean_effective_rank_pct": float(er) if er is not None else None,
            "max_dynamic_range_db": float(dr) if dr is not None else None, "layers_exceeding_int8_ceiling": wp.get("layers_exceeding_int8_ceiling"),
        }

    voice_peak_dr = max(voice_drs) if voice_drs else None
    min_er, max_er = (min(model_eranks.items(), key=lambda kv: kv[1]), max(model_eranks.items(), key=lambda kv: kv[1])) if model_eranks else (None, None)

    probes = interp.get("modality_probes") or {}
    sd = probes.get("sense_decoder") or {}
    kc, vc = sd.get("cross_attention_key_cka") or {}, sd.get("cross_attention_value_cka") or {}
    kp, vp = [float(x) for x in (kc.get("participation_ratios") or [])], [float(x) for x in (vc.get("participation_ratios") or [])]
    k0, kl, v0, vl = (kp[0] if kp else None), (kp[-1] if kp else None), (vp[0] if vp else None), (vp[-1] if vp else None)
    sense_ca = {
        "modes_probed": sd.get("modes_probed"), "total_decoder_steps": sd.get("total_decoder_steps"),
        "overall_mean_entropy_bits": sd.get("overall_mean_entropy_bits"), "overall_perplexity": sd.get("overall_perplexity"),
        "overall_mean_top1_prob": sd.get("overall_mean_top1_prob"), "num_layers": kc.get("num_layers") or vc.get("num_layers"),
        "key_pr_layer0": k0, "key_pr_layer_last": kl, "key_pr_compression_ratio": round(kl / k0, 4) if (k0 and kl is not None) else None,
        "key_pr_delta": round(kl - k0, 4) if (k0 is not None and kl is not None) else None, "key_participation_ratios": kp,
        "key_first_to_last_cka": kc.get("first_to_last_cka"), "key_mean_off_diagonal_cka": kc.get("mean_off_diagonal_cka"),
        "value_pr_layer0": v0, "value_pr_layer_last": vl, "value_pr_expansion_ratio": round(vl / v0, 4) if (v0 and vl is not None) else None,
        "value_pr_delta": round(vl - v0, 4) if (v0 is not None and vl is not None) else None, "value_participation_ratios": vp,
        "value_first_to_last_cka": vc.get("first_to_last_cka"), "value_mean_off_diagonal_cka": vc.get("mean_off_diagonal_cka"),
        "key_compresses_and_value_expands": bool(None not in (k0, kl, v0, vl) and kl < k0 and vl > v0),
    }
    ec, rs = probes.get("ear_ctc") or {}, probes.get("read_svtr") or {}
    rc, re_ = rs.get("confidence_distribution") or {}, rs.get("ctc_entropy_summary") or {}

    ts = interp.get("thread_scaling") or {}
    spots = {}
    for mk, mt in (ts.get("modalities") or {}).items():
        if isinstance(mt, dict):
            sc = mt.get("scaling") or {}
            pt = sc.get("per_thread") or {}
            t1, t2, t4 = pt.get("1") or {}, pt.get("2") or {}, pt.get("4") or {}
            spots[mk] = {"status": mt.get("status"), "latency_1t_ms": t1.get("latency_ms"), "latency_2t_ms": t2.get("latency_ms"), "latency_4t_ms": t4.get("latency_ms"),
                         "speedup_2t": t2.get("speedup"), "speedup_4t": t4.get("speedup"), "efficiency_2t_pct": t2.get("parallel_efficiency_pct"),
                         "efficiency_4t_pct": t4.get("parallel_efficiency_pct"), "fastest_threads": sc.get("fastest_threads"), "fastest_speedup": sc.get("fastest_speedup"),
                         "recommended_edge_threads": sc.get("recommended_edge_threads"), "recommended_efficiency": sc.get("recommended_efficiency"), "recommendation_reason": sc.get("recommendation_reason")}

    par = interp.get("pareto_dominance") or {}
    ptot = par.get("cross_family_totals") or {}
    p_by_mod = {
        fam: {"total_models": fd.get("total_models"), "shobdo_total": (ss := fd.get("shobdo_summary") or {}).get("shobdo_total"),
              "shobdo_on_frontier": ss.get("shobdo_on_frontier"), "shobdo_frontier_rate_pct": ss.get("shobdo_frontier_rate_pct"),
              "baseline_total": ss.get("baseline_total"), "baselines_dominated_by_shobdo_pct": ss.get("baselines_dominated_by_shobdo_pct"),
              "frontier_names": fd.get("frontier_names") or [], "dominated_names": fd.get("dominated_names") or []}
        for fam, fd in (par.get("by_modality") or {}).items() if isinstance(fd, dict)
    }
    s_tot, s_fr, s_rate = int(ptot.get("shobdo_total", 0)), int(ptot.get("shobdo_on_frontier", 0)), float(ptot.get("shobdo_frontier_rate_pct", 0.0))

    metrics = {
        "experiment_id": interp.get("experiment_id", "EXP-INTERP-001"), "mode": interp.get("mode"), "elapsed_s": interp.get("elapsed_s"),
        "expected_onnx_count": expected_count, "audited_onnx_count": audited_count,
        **{k: ag.get(k) for k in ("total_suite_mb", "max_file_mb", "max_file_bytes", "total_parameters", "total_conv_integer", "total_quant_ops")},
        "voice_peak_dsp_dynamic_range_db": voice_peak_dr, "int8_theoretical_ceiling_db": ceiling_db,
        "voice_dsp_margin_over_int8_ceiling_db": round(voice_peak_dr - ceiling_db, 2) if voice_peak_dr is not None else None,
        "voice_dsp_fp32_vs_quantized": voice_contrast,
        "min_model_effective_rank_pct": min_er[1] if min_er else None, "min_model_effective_rank_model": min_er[0] if min_er else None,
        "max_model_effective_rank_pct": max_er[1] if max_er else None, "max_model_effective_rank_model": max_er[0] if max_er else None,
        "per_model_effective_rank_pct": model_eranks, "per_model_audit": per_model_audit, "sense_cross_attention": sense_ca,
        "ear_ctc_probes": {k: ec.get(k) for k in ("status", "probe_count", "overall_mean_entropy_bits", "clean_speech_mean_blank_ratio", "noise_control_blank_ratio")},
        "read_svtr_probes": {"status": rs.get("status"), "line_count": rs.get("line_count"), "nonblank_mean_entropy_bits": re_.get("nonblank_mean_entropy_bits"),
                             "mean_frame_entropy_bits": re_.get("mean_frame_entropy_bits"), "nonblank_mean_top1_prob": re_.get("nonblank_mean_top1_prob"),
                             "mean_blank_ratio": re_.get("mean_blank_ratio"), "mean_confidence": rc.get("mean"), "p10_confidence": rc.get("p10"),
                             "p50_confidence": rc.get("p50"), "p90_confidence": rc.get("p90"), "frac_ge_092_gate": rc.get("frac_ge_092_gate"), "dbnet_probe": rs.get("dbnet_probe") or {}},
        "thread_scaling": {"status": ts.get("status"), "threads_requested": ts.get("threads_requested") or [], "repeats": ts.get("repeats"), "sweet_spots": spots},
        "pareto_3d": {"shobdo_total": s_tot, "shobdo_on_frontier": s_fr, "shobdo_frontier_rate_pct": s_rate, "baselines_total": ptot.get("baselines_total"),
                      "baselines_dominated_by_shobdo": ptot.get("baselines_dominated_by_shobdo"), "baselines_dominated_by_shobdo_pct": ptot.get("baselines_dominated_by_shobdo_pct"), "by_modality": p_by_mod},
        "statistical_audit": stat_summary,
    }
    max_fb = ag.get("max_file_bytes")
    gates = {
        "all_7_onnx_audited_under_30mb": bool(expected_count == EXPECTED_ONNX_COUNT and audited_count == EXPECTED_ONNX_COUNT and len(per_model_audit) == EXPECTED_ONNX_COUNT and ag.get("all_7_present") and ag.get("all_under_30mb") and max_fb is not None and int(max_fb) < EDGE_SHARD_CAP_BYTES and all(m["under_30mb"] for m in per_model_audit.values())),
        "zero_conv_integer_all_7": bool(audited_count == EXPECTED_ONNX_COUNT and len(per_model_audit) == EXPECTED_ONNX_COUNT and ag.get("total_conv_integer") == 0 and ag.get("zero_conv_integer") and all(m["conv_integer_count"] == 0 for m in per_model_audit.values())),
        "voice_dsp_exceeds_int8_ceiling_48db": bool(voice_peak_dr is not None and voice_peak_dr > ceiling_db),
        "all_models_effective_rank_ge_70pct": bool(len(model_eranks) == EXPECTED_ONNX_COUNT and all(v >= MIN_MODEL_EFFECTIVE_RANK_PCT for v in model_eranks.values())),
        "shobdo_100pct_pareto_frontier": bool(s_tot > 0 and s_fr == s_tot and s_rate == 100.0),
        "strict_json_finite": bool(strict_json_finite(metrics)),
    }
    return {"axis": AXIS_ID, "name": AXIS_NAME, "status": "ok" if all(gates.values()) else "degraded",
            "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}", "gates": gates, "metrics": metrics}
