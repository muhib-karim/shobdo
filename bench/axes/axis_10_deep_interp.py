"""Axis 10: Deep Mechanistic Interpretability, Thread Scaling & 3-Objective Pareto (EXP-INTERP-001)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from ._common import _load_telemetry

AXIS_ID = 10
AXIS_NAME = "deep_mechanistic_and_scaling"
TELEMETRY_FILE = "interp_deep_v1.json"
STAT_AUDIT_FILE = "statistical_audit_v1.json"
EXPECTED_ONNX_COUNT = 7
EDGE_SHARD_CAP_BYTES = 30_000_000
INT8_THEORETICAL_CEILING_DB = 48.16
MIN_MODEL_EFFECTIVE_RANK_PCT = 70.0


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
    return _load_telemetry(default_name)


def _extract_stat_audit_summary(stat_audit: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(stat_audit, dict) or not stat_audit:
        return {"present": False}
    headline = stat_audit.get("headline_findings") or {}
    platform = headline.get("platform_edge_and_quantization") or {}
    read_dom = headline.get("read_v2_vs_tesseract_dominance") or {}
    sense_scale = headline.get("sense_v2_region_id_and_scaling") or {}
    footprint = (stat_audit.get("cross_modal_edge_pareto") or {}).get("combined_platform_footprint") or {}
    q_sens = stat_audit.get("quantization_sensitivity") or {}
    scaling = stat_audit.get("scaling_laws") or {}
    ear_scale = scaling.get("ear_streaming_scale_trajectory") or {}
    auto = stat_audit.get("autoresearch_trajectory") or {}
    return {
        "present": True,
        "telemetry_file": f"results/telemetry/{STAT_AUDIT_FILE}",
        "four_modality_default_lite_mb": footprint.get("four_modality_default_lite_mb")
        or platform.get("four_modality_default_lite_mb"),
        "compression_ratio_4modality_vs_banglat5_alone": footprint.get(
            "compression_ratio_4modality_vs_banglat5_alone"
        ),
        "quantization_matched_task_count": q_sens.get("shipped_v1_matched_task_count"),
        "quantization_max_abs_drift_pp": q_sens.get("shipped_v1_max_abs_drift_pp"),
        "quantization_mean_delta_pp": q_sens.get("shipped_v1_mean_delta_pp"),
        "quantization_all_within_0_5pp": q_sens.get("shipped_v1_all_within_0_5pp"),
        "ear_streaming_scale_exponent_beam8": ear_scale.get("two_point_effective_exponent_beam8"),
        "sense_v2_loop_depth_banglatlit_alpha": sense_scale.get("loop_depth_banglatlit_alpha"),
        "sense_v2_loop_depth_banglatlit_r2": sense_scale.get("loop_depth_banglatlit_r2"),
        "autoresearch_total_experiments": auto.get("total_experiments"),
        "autoresearch_overall_keep_rate_pct": auto.get("overall_keep_rate_pct"),
        "autoresearch_total_gpu_hours": auto.get("total_gpu_budget_hours"),
        "read_v2_pareto_dominates_tesseract_all_4_splits": read_dom.get(
            "pareto_dominates_tesseract_all_4_splits"
        ),
    }


def run(
    interp_path: Path | None = None,
    stat_audit_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Axis 10: EXP-INTERP-001 7-model ONNX/rank/DSP/CKA/thread-scaling/Pareto audit."""
    interp = _load_json_or_telemetry(interp_path, TELEMETRY_FILE)
    stat_audit = _load_json_or_telemetry(stat_audit_path, STAT_AUDIT_FILE)
    stat_summary = _extract_stat_audit_summary(stat_audit)

    if interp is None:
        metrics: dict[str, Any] = {
            "experiment_id": "EXP-INTERP-001",
            "audited_onnx_count": 0,
            "expected_onnx_count": EXPECTED_ONNX_COUNT,
            "statistical_audit": stat_summary,
        }
        gates = {
            "all_7_onnx_audited_under_30mb": False,
            "zero_conv_integer_all_7": False,
            "voice_dsp_exceeds_int8_ceiling_48db": False,
            "all_models_effective_rank_ge_70pct": False,
            "shobdo_100pct_pareto_frontier": False,
            "strict_json_finite": bool(_all_finite(metrics)),
        }
        return {
            "axis": AXIS_ID,
            "name": AXIS_NAME,
            "status": "pending_colab_telemetry",
            "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
            "gates": gates,
            "metrics": metrics,
        }

    audit = interp.get("onnx_graph_and_weight_audit") or {}
    audit_gates = audit.get("gates") or {}
    models = audit.get("models") or {}

    expected_count = int(audit.get("expected_count", EXPECTED_ONNX_COUNT))
    audited_count = int(audit.get("audited_count", len(models)))
    total_suite_mb = audit_gates.get("total_suite_mb")
    total_parameters = audit_gates.get("total_parameters")
    total_conv_integer = audit_gates.get("total_conv_integer")
    total_quant_ops = audit_gates.get("total_quant_ops")
    max_file_bytes = audit_gates.get("max_file_bytes")
    max_file_mb = audit_gates.get("max_file_mb")

    per_model_audit: dict[str, dict[str, Any]] = {}
    model_effective_ranks: dict[str, float] = {}
    voice_peak_dr_candidates: list[float] = []
    voice_dsp_contrast: dict[str, dict[str, Any]] = {}
    int8_ceiling_db = INT8_THEORETICAL_CEILING_DB

    for model_key, model_data in models.items():
        if not isinstance(model_data, dict):
            continue
        anatomy = model_data.get("anatomy") or {}
        wp = model_data.get("weight_profile_summary") or {}
        wp_meta = model_data.get("weight_profile_meta") or {}
        qops = anatomy.get("quant_op_counts") or {}

        if wp_meta.get("int8_theoretical_ceiling_db") is not None:
            int8_ceiling_db = float(wp_meta["int8_theoretical_ceiling_db"])

        mean_erank = wp.get("mean_effective_rank_pct")
        if mean_erank is not None:
            model_effective_ranks[model_key] = float(mean_erank)

        max_dr_db = wp.get("max_dynamic_range_db")
        if model_data.get("family") == "voice":
            if max_dr_db is not None:
                voice_peak_dr_candidates.append(float(max_dr_db))
            contrast = model_data.get("fp32_vs_quantized_contrast") or {}
            fp32_c = contrast.get("fp32_retained_layers") or {}
            q_c = contrast.get("quantized_layers") or {}
            voice_dsp_contrast[model_key] = {
                "dsp_fp32_node_count": anatomy.get("dsp_fp32_node_count"),
                "fp32_retained_max_dynamic_range_db": fp32_c.get("max_dynamic_range_db"),
                "fp32_retained_mean_dynamic_range_db": fp32_c.get("mean_dynamic_range_db"),
                "quantized_max_dynamic_range_db": q_c.get("max_dynamic_range_db"),
                "quantized_mean_dynamic_range_db": q_c.get("mean_dynamic_range_db"),
            }

        size_bytes = anatomy.get("size_bytes")
        conv_int = anatomy.get("conv_integer_count")
        per_model_audit[model_key] = {
            "family": model_data.get("family"),
            "filename": model_data.get("filename"),
            "quant_strategy": model_data.get("quant_strategy"),
            "size_bytes": int(size_bytes) if size_bytes is not None else None,
            "size_mb": anatomy.get("size_mb"),
            "under_30mb": bool(
                anatomy.get("under_30mb", False)
                and size_bytes is not None
                and int(size_bytes) < EDGE_SHARD_CAP_BYTES
            ),
            "parameter_count": anatomy.get("parameter_count"),
            "conv_integer_count": int(conv_int) if conv_int is not None else None,
            "total_quant_ops": qops.get("total_quant_ops"),
            "mean_effective_rank_pct": float(mean_erank) if mean_erank is not None else None,
            "max_dynamic_range_db": float(max_dr_db) if max_dr_db is not None else None,
            "layers_exceeding_int8_ceiling": wp.get("layers_exceeding_int8_ceiling"),
        }

    voice_peak_dsp_dynamic_range_db = max(voice_peak_dr_candidates) if voice_peak_dr_candidates else None
    min_erank_item = min(model_effective_ranks.items(), key=lambda kv: kv[1]) if model_effective_ranks else None
    max_erank_item = max(model_effective_ranks.items(), key=lambda kv: kv[1]) if model_effective_ranks else None

    # Modality mechanistic probes
    probes = interp.get("modality_probes") or {}
    sense_dec = probes.get("sense_decoder") or {}
    key_cka = sense_dec.get("cross_attention_key_cka") or {}
    val_cka = sense_dec.get("cross_attention_value_cka") or {}
    key_prs = [float(x) for x in (key_cka.get("participation_ratios") or [])]
    val_prs = [float(x) for x in (val_cka.get("participation_ratios") or [])]

    key_l0 = key_prs[0] if key_prs else None
    key_last = key_prs[-1] if key_prs else None
    val_l0 = val_prs[0] if val_prs else None
    val_last = val_prs[-1] if val_prs else None

    sense_cross_attn_summary = {
        "modes_probed": sense_dec.get("modes_probed"),
        "total_decoder_steps": sense_dec.get("total_decoder_steps"),
        "overall_mean_entropy_bits": sense_dec.get("overall_mean_entropy_bits"),
        "overall_perplexity": sense_dec.get("overall_perplexity"),
        "overall_mean_top1_prob": sense_dec.get("overall_mean_top1_prob"),
        "num_layers": key_cka.get("num_layers") or val_cka.get("num_layers"),
        "key_pr_layer0": key_l0,
        "key_pr_layer_last": key_last,
        "key_pr_compression_ratio": round(key_last / key_l0, 4) if (key_l0 and key_last is not None) else None,
        "key_pr_delta": round(key_last - key_l0, 4) if (key_l0 is not None and key_last is not None) else None,
        "key_participation_ratios": key_prs,
        "key_first_to_last_cka": key_cka.get("first_to_last_cka"),
        "key_mean_off_diagonal_cka": key_cka.get("mean_off_diagonal_cka"),
        "value_pr_layer0": val_l0,
        "value_pr_layer_last": val_last,
        "value_pr_expansion_ratio": round(val_last / val_l0, 4) if (val_l0 and val_last is not None) else None,
        "value_pr_delta": round(val_last - val_l0, 4) if (val_l0 is not None and val_last is not None) else None,
        "value_participation_ratios": val_prs,
        "value_first_to_last_cka": val_cka.get("first_to_last_cka"),
        "value_mean_off_diagonal_cka": val_cka.get("mean_off_diagonal_cka"),
        "key_compresses_and_value_expands": bool(
            key_l0 is not None
            and key_last is not None
            and val_l0 is not None
            and val_last is not None
            and key_last < key_l0
            and val_last > val_l0
        ),
    }

    ear_ctc = probes.get("ear_ctc") or {}
    ear_ctc_summary = {
        "status": ear_ctc.get("status"),
        "probe_count": ear_ctc.get("probe_count"),
        "overall_mean_entropy_bits": ear_ctc.get("overall_mean_entropy_bits"),
        "clean_speech_mean_blank_ratio": ear_ctc.get("clean_speech_mean_blank_ratio"),
        "noise_control_blank_ratio": ear_ctc.get("noise_control_blank_ratio"),
    }

    read_svtr = probes.get("read_svtr") or {}
    read_conf = read_svtr.get("confidence_distribution") or {}
    read_ent = read_svtr.get("ctc_entropy_summary") or {}
    read_svtr_summary = {
        "status": read_svtr.get("status"),
        "line_count": read_svtr.get("line_count"),
        "nonblank_mean_entropy_bits": read_ent.get("nonblank_mean_entropy_bits"),
        "mean_frame_entropy_bits": read_ent.get("mean_frame_entropy_bits"),
        "nonblank_mean_top1_prob": read_ent.get("nonblank_mean_top1_prob"),
        "mean_blank_ratio": read_ent.get("mean_blank_ratio"),
        "mean_confidence": read_conf.get("mean"),
        "p10_confidence": read_conf.get("p10"),
        "p50_confidence": read_conf.get("p50"),
        "p90_confidence": read_conf.get("p90"),
        "frac_ge_092_gate": read_conf.get("frac_ge_092_gate"),
        "dbnet_probe": read_svtr.get("dbnet_probe") or {},
    }

    # 1T / 2T / 4T thread scaling sweet spots
    ts = interp.get("thread_scaling") or {}
    ts_modalities = ts.get("modalities") or {}
    thread_sweet_spots: dict[str, dict[str, Any]] = {}
    for mod_key, mod_ts in ts_modalities.items():
        if not isinstance(mod_ts, dict):
            continue
        sc = mod_ts.get("scaling") or {}
        pt = sc.get("per_thread") or {}
        t1 = pt.get("1") or {}
        t2 = pt.get("2") or {}
        t4 = pt.get("4") or {}
        thread_sweet_spots[mod_key] = {
            "status": mod_ts.get("status"),
            "latency_1t_ms": t1.get("latency_ms"),
            "latency_2t_ms": t2.get("latency_ms"),
            "latency_4t_ms": t4.get("latency_ms"),
            "speedup_2t": t2.get("speedup"),
            "speedup_4t": t4.get("speedup"),
            "efficiency_2t_pct": t2.get("parallel_efficiency_pct"),
            "efficiency_4t_pct": t4.get("parallel_efficiency_pct"),
            "fastest_threads": sc.get("fastest_threads"),
            "fastest_speedup": sc.get("fastest_speedup"),
            "recommended_edge_threads": sc.get("recommended_edge_threads"),
            "recommended_efficiency": sc.get("recommended_efficiency"),
            "recommendation_reason": sc.get("recommendation_reason"),
        }

    # 3-objective Pareto dominance
    pareto = interp.get("pareto_dominance") or {}
    pareto_totals = pareto.get("cross_family_totals") or {}
    pareto_by_mod_raw = pareto.get("by_modality") or {}
    pareto_by_modality: dict[str, dict[str, Any]] = {}
    for fam, fam_data in pareto_by_mod_raw.items():
        if not isinstance(fam_data, dict):
            continue
        ss = fam_data.get("shobdo_summary") or {}
        pareto_by_modality[fam] = {
            "total_models": fam_data.get("total_models"),
            "shobdo_total": ss.get("shobdo_total"),
            "shobdo_on_frontier": ss.get("shobdo_on_frontier"),
            "shobdo_frontier_rate_pct": ss.get("shobdo_frontier_rate_pct"),
            "baseline_total": ss.get("baseline_total"),
            "baselines_dominated_by_shobdo_pct": ss.get("baselines_dominated_by_shobdo_pct"),
            "frontier_names": fam_data.get("frontier_names") or [],
            "dominated_names": fam_data.get("dominated_names") or [],
        }

    shobdo_total = int(pareto_totals.get("shobdo_total", 0))
    shobdo_on_frontier = int(pareto_totals.get("shobdo_on_frontier", 0))
    shobdo_frontier_rate_pct = float(pareto_totals.get("shobdo_frontier_rate_pct", 0.0))

    metrics = {
        "experiment_id": interp.get("experiment_id", "EXP-INTERP-001"),
        "mode": interp.get("mode"),
        "elapsed_s": interp.get("elapsed_s"),
        "expected_onnx_count": expected_count,
        "audited_onnx_count": audited_count,
        "total_suite_mb": total_suite_mb,
        "max_file_mb": max_file_mb,
        "max_file_bytes": max_file_bytes,
        "total_parameters": total_parameters,
        "total_conv_integer": total_conv_integer,
        "total_quant_ops": total_quant_ops,
        "voice_peak_dsp_dynamic_range_db": voice_peak_dsp_dynamic_range_db,
        "int8_theoretical_ceiling_db": int8_ceiling_db,
        "voice_dsp_margin_over_int8_ceiling_db": (
            round(voice_peak_dsp_dynamic_range_db - int8_ceiling_db, 2)
            if voice_peak_dsp_dynamic_range_db is not None
            else None
        ),
        "voice_dsp_fp32_vs_quantized": voice_dsp_contrast,
        "min_model_effective_rank_pct": min_erank_item[1] if min_erank_item else None,
        "min_model_effective_rank_model": min_erank_item[0] if min_erank_item else None,
        "max_model_effective_rank_pct": max_erank_item[1] if max_erank_item else None,
        "max_model_effective_rank_model": max_erank_item[0] if max_erank_item else None,
        "per_model_effective_rank_pct": model_effective_ranks,
        "per_model_audit": per_model_audit,
        "sense_cross_attention": sense_cross_attn_summary,
        "ear_ctc_probes": ear_ctc_summary,
        "read_svtr_probes": read_svtr_summary,
        "thread_scaling": {
            "status": ts.get("status"),
            "threads_requested": ts.get("threads_requested") or [],
            "repeats": ts.get("repeats"),
            "sweet_spots": thread_sweet_spots,
        },
        "pareto_3d": {
            "shobdo_total": shobdo_total,
            "shobdo_on_frontier": shobdo_on_frontier,
            "shobdo_frontier_rate_pct": shobdo_frontier_rate_pct,
            "baselines_total": pareto_totals.get("baselines_total"),
            "baselines_dominated_by_shobdo": pareto_totals.get("baselines_dominated_by_shobdo"),
            "baselines_dominated_by_shobdo_pct": pareto_totals.get("baselines_dominated_by_shobdo_pct"),
            "by_modality": pareto_by_modality,
        },
        "statistical_audit": stat_summary,
    }

    metrics_finite = _all_finite(metrics)
    if metrics_finite:
        try:
            json.dumps(metrics, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            metrics_finite = False

    gates = {
        "all_7_onnx_audited_under_30mb": bool(
            expected_count == EXPECTED_ONNX_COUNT
            and audited_count == EXPECTED_ONNX_COUNT
            and len(per_model_audit) == EXPECTED_ONNX_COUNT
            and bool(audit_gates.get("all_7_present", False))
            and bool(audit_gates.get("all_under_30mb", False))
            and max_file_bytes is not None
            and int(max_file_bytes) < EDGE_SHARD_CAP_BYTES
            and all(bool(m["under_30mb"]) for m in per_model_audit.values())
        ),
        "zero_conv_integer_all_7": bool(
            audited_count == EXPECTED_ONNX_COUNT
            and len(per_model_audit) == EXPECTED_ONNX_COUNT
            and total_conv_integer == 0
            and bool(audit_gates.get("zero_conv_integer", False))
            and all(m["conv_integer_count"] == 0 for m in per_model_audit.values())
        ),
        "voice_dsp_exceeds_int8_ceiling_48db": bool(
            voice_peak_dsp_dynamic_range_db is not None
            and voice_peak_dsp_dynamic_range_db > int8_ceiling_db
        ),
        "all_models_effective_rank_ge_70pct": bool(
            len(model_effective_ranks) == EXPECTED_ONNX_COUNT
            and all(v >= MIN_MODEL_EFFECTIVE_RANK_PCT for v in model_effective_ranks.values())
        ),
        "shobdo_100pct_pareto_frontier": bool(
            shobdo_total > 0
            and shobdo_on_frontier == shobdo_total
            and shobdo_frontier_rate_pct == 100.0
        ),
        "strict_json_finite": bool(metrics_finite),
    }

    return {
        "axis": AXIS_ID,
        "name": AXIS_NAME,
        "status": "ok" if all(gates.values()) else "degraded",
        "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
        "gates": gates,
        "metrics": metrics,
    }
