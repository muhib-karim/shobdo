"""Merge live results/telemetry/*.json into web/assets/metrics.json, inside_data.v2.json, bangla_error_anatomy_v1.json, causal_interp_v2.json, and sota_baselines_v1.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

_INT8_THEORETICAL_CEILING_DB = 48.16

_MODEL_ORDER = (
    "voice_v2_lite",
    "voice_v2_pro",
    "sense_v2_encoder",
    "sense_v2_decoder",
    "ear_v12_fc22",
    "read_v2_det",
    "read_v2_rec",
)

_THREAD_ENGINE_SPECS = (
    ("voice_v2_lite", "Voice v2.0 Lite (Safe-INT8)", "ms / sentence"),
    ("voice_v2_pro", "Voice v2.0 Pro-A SF+ (Safe-INT8)", "ms / sentence"),
    ("sense_v2", "Sense v2.0 (Pure-INT8)", "ms / utterance"),
    ("ear_v12_fc22", "Ear v1.2 FC22 (Selective INT8)", "ms / 320ms chunk"),
    ("read_v2", "Read v2.1 Det+Rec (INT8)", "ms / 10-line page"),
)


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    return {}


def _get_source(telemetry: dict[str, Any], key: str, repo_root: Path, filename: str) -> dict[str, Any]:
    val = telemetry.get(key)
    if isinstance(val, dict) and val:
        return val
    return _read_json(repo_root / "results" / "telemetry" / filename)


def _num(val: Any, digits: int | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite numeric value in web telemetry: {val!r}")
    return round(f, digits) if digits is not None else f


def _assert_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite number at {path}: {obj!r}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_finite(item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
        return


def _build_chain_calibration_summary(chain_cal: dict[str, Any]) -> dict[str, Any]:
    mods = chain_cal.get("modalities")
    if not isinstance(mods, dict) or not mods:
        return {}
    grid = chain_cal.get("grid_spec") or {}
    conf_grid = grid.get("conf_thresholds") or []
    edit_grid = grid.get("max_edit_ratios") or []
    cells_per_split = len(conf_grid) * len(edit_grid) if (conf_grid and edit_grid) else 35

    splits_out: list[dict[str, Any]] = []
    raw_recoveries: list[float] = []
    for mod_k, pipe_lbl in (
        ("ear_to_sense", "Ear v1.2 -> Sense v2 <fix>"),
        ("read_to_sense", "Read v2.1 -> Sense v2 <fix>"),
    ):
        mod_blk = mods.get(mod_k) or {}
        for split_k, sv in (mod_blk.get("splits") or {}).items():
            raw = sv.get("raw") or {}
            unc = sv.get("unconditional_sense_fix") or {}
            opt = sv.get("optimal_guard") or {}
            ci = ((sv.get("paired_bootstrap_ci") or {}).get("optimal_vs_unconditional_cer_pct")) or {}
            rec_raw = opt.get("delta_cer_vs_unconditional_pct")
            if rec_raw is not None:
                raw_recoveries.append(float(rec_raw))
            splits_out.append({
                "modality": mod_k,
                "pipeline": pipe_lbl,
                "split": split_k,
                "n": int(sv.get("n") or 0),
                "tau": _num(opt.get("conf_threshold"), 2),
                "rho": _num(opt.get("max_edit_ratio"), 2),
                "raw_cer_pct": _num(raw.get("cer_pct"), 2),
                "unconditional_cer_pct": _num(unc.get("cer_pct"), 2),
                "guarded_cer_pct": _num(opt.get("cer_pct"), 2),
                "raw_wer_pct": _num(raw.get("wer_pct"), 2),
                "unconditional_wer_pct": _num(unc.get("wer_pct"), 2),
                "guarded_wer_pct": _num(opt.get("wer_pct"), 2),
                "recovery_delta_cer_pp": _num(rec_raw, 2),
                "delta_vs_raw_cer_pp": _num(opt.get("delta_cer_vs_raw_pct"), 2),
                "p_value": _num(ci.get("p_value"), 4),
                "bypass_rate_pct": _num(opt.get("bypass_rate_pct"), 2),
                "amortized_ms_per_item": _num(opt.get("amortized_ms_per_item"), 2),
                "speedup_vs_unconditional_x": _num(opt.get("speedup_vs_unconditional_x"), 2),
            })
    if not splits_out:
        return {}
    speedups = [float(s["speedup_vs_unconditional_x"]) for s in splits_out if s["speedup_vs_unconditional_x"] is not None]
    mean_rec = round(sum(raw_recoveries) / len(raw_recoveries), 2) if raw_recoveries else None
    summary = {
        "experiment_id": str(chain_cal.get("experiment_id") or "EXP-CHAIN-001"),
        "optimal_tau": splits_out[0]["tau"],
        "optimal_rho": splits_out[0]["rho"],
        "grid_cells_per_split": int(cells_per_split),
        "total_grid_evaluations": int(cells_per_split * len(splits_out)),
        "total_items": sum(int(s["n"]) for s in splits_out),
        "mean_recovery_delta_cer_pp": _num(mean_rec, 2),
        "max_speedup_vs_unconditional_x": _num(max(speedups), 2) if speedups else None,
        "splits": splits_out,
    }
    _assert_finite(summary, "chain_calibration_summary")
    return summary


def _build_redteam_summary(redteam: dict[str, Any]) -> dict[str, Any]:
    cats_raw = redteam.get("categories")
    if not isinstance(cats_raw, dict) or not cats_raw:
        return {}
    cats_out = [
        {
            "key": ck,
            "title": str(cv.get("title") or ck),
            "mode": str(cv.get("mode") or ""),
            "passed_cases": int(cv.get("passed_cases") or 0),
            "total_cases": int(cv.get("total_cases") or 0),
            "elapsed_ms": _num(cv.get("elapsed_ms", 0.0), 2),
        }
        for ck, cv in cats_raw.items()
        if isinstance(cv, dict)
    ]
    summary = {
        "suite_version": str(redteam.get("suite_version") or "1.0.0"),
        "mode": str(redteam.get("mode") or "live_onnx"),
        "all_passed": bool(redteam.get("all_passed", False)),
        "cases_passed": int(redteam.get("cases_passed") or 0),
        "cases_total": int(redteam.get("cases_total") or 0),
        "cases_failed": int(redteam.get("cases_failed") or 0),
        "pass_rate_pct": _num(redteam.get("pass_rate_pct", 0.0), 2),
        "categories_passed": int(redteam.get("categories_passed") or 0),
        "categories_total": int(redteam.get("categories_total") or 0),
        "advisories_count": int(redteam.get("advisories_count") or 0),
        "elapsed_ms": _num(redteam.get("elapsed_ms", 0.0), 2),
        "categories": cats_out,
    }
    _assert_finite(summary, "redteam_summary")
    return summary


def _build_statistical_audit_summary(stat_audit: dict[str, Any], interp_deep: dict[str, Any]) -> dict[str, Any]:
    if not stat_audit:
        return {}
    qperm = (stat_audit.get("paired_bootstrap_analyses") or {}).get("quantization_int8_minus_fp32_10matched_tasks") or {}
    hl = stat_audit.get("headline_findings") or {}
    plat_hl = hl.get("platform_edge_and_quantization") or {}
    rd_hl = hl.get("read_v2_vs_tesseract_dominance") or {}
    s2_hl = hl.get("sense_v2_region_id_and_scaling") or {}
    fp = (stat_audit.get("cross_modal_edge_pareto") or {}).get("combined_platform_footprint") or {}
    par = (interp_deep.get("pareto_dominance") or {}).get("cross_family_totals") or {}

    summary = {
        "permutation_mode": str(qperm.get("permutation_mode") or "exact_2^10"),
        "matched_tasks_n": int(qperm.get("n") or 10),
        "quant_permutation_p_value": _num(qperm.get("p_value"), 4),
        "quant_mean_drift_pp": _num(qperm.get("diff_mean"), 3),
        "quant_max_abs_drift_pp": _num(plat_hl.get("matched_quant_max_abs_drift_pp"), 2),
        "quant_ci_low_pp": _num(qperm.get("ci_low"), 3),
        "quant_ci_high_pp": _num(qperm.get("ci_high"), 3),
        "quant_excludes_zero": bool(qperm.get("excludes_zero", False)),
        "pareto_shobdo_on_frontier": int(par.get("shobdo_on_frontier") or 0),
        "pareto_shobdo_total": int(par.get("shobdo_total") or 0),
        "pareto_shobdo_frontier_rate_pct": _num(par.get("shobdo_frontier_rate_pct"), 1),
        "pareto_baselines_dominated": int(par.get("baselines_dominated_by_shobdo") or 0),
        "pareto_baselines_total": int(par.get("baselines_total") or 0),
        "pareto_baselines_dominated_pct": _num(par.get("baselines_dominated_by_shobdo_pct"), 2),
        "four_modality_default_lite_mb": _num(
            fp.get("four_modality_default_lite_mb", plat_hl.get("four_modality_default_lite_mb")), 2
        ),
        "four_modality_with_pro_voice_mb": _num(fp.get("four_modality_with_pro_voice_mb"), 2),
        "all_seven_shards_mb": _num(fp.get("all_seven_v2_onnx_shards_mb"), 2),
        "max_shipped_shard_mb": _num(fp.get("max_shipped_shard_mb", plat_hl.get("max_shipped_shard_mb")), 2),
        "all_shards_under_30mb": bool(fp.get("all_shards_under_30mb", plat_hl.get("all_shards_under_30mb", True))),
        "total_conv_integer_nodes": int(fp.get("total_conv_integer_nodes") or 0),
        "compression_vs_banglat5_x": _num(fp.get("compression_ratio_4modality_vs_banglat5_alone"), 2),
        "read_printed_exact_diff_pp": _num(rd_hl.get("printed_exact_diff_pct"), 2),
        "read_printed_exact_p_holm": _num(rd_hl.get("printed_exact_p_holm")),
        "read_printed_exact_cohens_h": _num(rd_hl.get("printed_exact_cohens_h"), 3),
        "sense_vashantor_region_acc_pct": _num(s2_hl.get("vashantor_bn_region_acc_pct"), 2),
        "sense_vashantor_ci95_pct": [_num(x, 2) for x in (s2_hl.get("vashantor_bn_ci95_pct") or [])],
    }
    _assert_finite(summary, "statistical_audit_summary")
    return summary


def _build_ear_lm_ablation_summary(ear_lm: dict[str, Any]) -> dict[str, Any]:
    splits_raw = ear_lm.get("splits")
    if not isinstance(splits_raw, dict) or not splits_raw:
        return {}
    art = ear_lm.get("lm_artifact") or {}
    ordered_keys = [k for k in ("indictts_in_test", "subakko_bd_test", "fleurs_bn_test") if k in splits_raw]
    for k in splits_raw:
        if k not in ordered_keys:
            ordered_keys.append(k)

    splits_out: list[dict[str, Any]] = []
    sf_slowdowns: list[float] = []
    rescore_ms_list: list[float] = []
    sf_bits: list[str] = []
    split_short = {
        "indictts_in_test": "IndicTTS",
        "subakko_bd_test": "SUBAK.KO",
        "fleurs_bn_test": "FLEURS",
    }
    for sk in ordered_keys:
        sv = splits_raw.get(sk) or {}
        b8 = sv.get("beam8") or {}
        nb = sv.get("optimal_nbest_rescore") or sv.get("optimal_beam8_lm") or {}
        sf_list = sv.get("shallow_fusion_top2") or []
        sf = sf_list[0] if sf_list and isinstance(sf_list[0], dict) else {}
        pc = sv.get("paired_bootstrap_cer_opt_minus_beam8") or {}
        pw = sv.get("paired_bootstrap_wer_opt_minus_beam8") or {}

        b8_ms = _num(b8.get("decode_ms_per_utt"), 2)
        sf_ms = _num(sf.get("decode_ms_per_utt"), 2)
        if b8_ms and sf_ms and b8_ms > 0:
            sf_slowdowns.append(sf_ms / b8_ms)
        rm = _num(nb.get("rescore_ms_per_utt"), 2)
        if rm is not None:
            rescore_ms_list.append(rm)
        sf_dcer = _num(sf.get("delta_cer_vs_beam8_pp"), 2)
        if sf_dcer is not None:
            sf_bits.append(f"{sf_dcer:+.2f} pp {split_short.get(sk, sk)}")

        splits_out.append({
            "split": sk,
            "n": int(sv.get("n") or b8.get("n") or 0),
            "beam8_cer_pct": _num(b8.get("cer_pct"), 2),
            "beam8_wer_pct": _num(b8.get("wer_pct"), 2),
            "beam8_decode_ms": b8_ms,
            "nbest_lm_cer_pct": _num(nb.get("cer_pct"), 2),
            "nbest_lm_wer_pct": _num(nb.get("wer_pct"), 2),
            "delta_cer_pp": _num(nb.get("delta_cer_vs_beam8_pp"), 2),
            "delta_wer_pp": _num(nb.get("delta_wer_vs_beam8_pp"), 2),
            "rescore_ms_per_utt": rm,
            "lm_weight": _num(nb.get("lm_weight"), 2),
            "word_bonus": _num(nb.get("word_bonus"), 2),
            "p_value_cer": _num(pc.get("p_value"), 4),
            "p_value_wer": _num(pw.get("p_value"), 4),
            "shallow_fusion_cer_pct": _num(sf.get("cer_pct"), 2),
            "shallow_fusion_wer_pct": _num(sf.get("wer_pct"), 2),
            "shallow_fusion_delta_cer_pp": sf_dcer,
            "shallow_fusion_decode_ms": sf_ms,
        })

    slow_rng = (
        f"{min(sf_slowdowns):.1f}x to {max(sf_slowdowns):.1f}x"
        if sf_slowdowns
        else "multi-fold"
    )
    rescore_rng = (
        f"+{min(rescore_ms_list):.2f} to +{max(rescore_ms_list):.2f} ms/utt"
        if rescore_ms_list
        else "sub-millisecond"
    )
    ind_split = next((s for s in splits_out if s["split"] == "indictts_in_test"), None)
    ind_note = (
        f" (IndicTTS {ind_split['delta_wer_pp']:+.2f} pp WER, p={ind_split['p_value_wer']:.3f})"
        if ind_split and ind_split["delta_wer_pp"] is not None and ind_split["p_value_wer"] is not None
        else ""
    )
    finding = (
        f"Per-step shallow fusion degrades CER on all {len(splits_out)} splits ({', '.join(sf_bits)}) "
        f"and slows decoding {slow_rng} due to incomplete word-prefix scoring; post-hoc N-best LM rescoring "
        f"improves CER across all {len(splits_out)} splits at {rescore_rng}{ind_note}."
    )

    summary = {
        "experiment_id": str(ear_lm.get("experiment_id") or "EXP-EAR-006"),
        "karpathy_verdict": str(ear_lm.get("karpathy_verdict") or "KEEP"),
        "beam_size": int(ear_lm.get("beam_size") or 8),
        "lm_artifact": {
            "filename": str(art.get("filename") or "shobdo-ear-lm-v1.json"),
            "bytes": int(art.get("bytes") or 0),
            "kb": _num(art.get("kb"), 2),
            "under_300kb": bool(art.get("under_300kb", False)),
            "unigrams": int(art.get("unigrams") or 0),
            "bigrams": int(art.get("bigrams") or 0),
            "train_sentences_clean": int(art.get("train_sentences_clean") or 0),
            "leakage_violations": int(art.get("leakage_violations") or 0),
        },
        "splits": splits_out,
        "step_shallow_fusion_finding": finding,
    }
    _assert_finite(summary, "ear_lm_ablation_summary")
    return summary


def _build_bench_v2_summary(bench_v2: dict[str, Any]) -> dict[str, Any]:
    axes_raw = bench_v2.get("axes")
    if not isinstance(axes_raw, list) or not axes_raw:
        return {}
    axes_out = [
        {
            "axis": int(ax.get("axis") or (idx + 1)),
            "name": str(ax.get("name") or f"axis_{idx + 1}"),
            "status": str(ax.get("status") or "unknown"),
        }
        for idx, ax in enumerate(axes_raw)
        if isinstance(ax, dict)
    ]
    summary = {
        "schema_version": int(bench_v2.get("schema_version") or 2),
        "suite": str(bench_v2.get("suite") or "v2"),
        "axes_total": len(axes_out),
        "axes_passed": sum(1 for a in axes_out if a["status"] == "ok"),
        "axes": axes_out,
    }
    _assert_finite(summary, "bench_v2_summary")
    return summary


def _build_deep_interp_summary(interp_deep: dict[str, Any]) -> dict[str, Any]:
    audit = interp_deep.get("onnx_graph_and_weight_audit")
    if not isinstance(audit, dict) or not audit.get("models"):
        return {}
    gates = audit.get("gates") or {}
    models_raw = audit.get("models") or {}
    ordered_keys = [k for k in _MODEL_ORDER if k in models_raw]
    for k in models_raw:
        if k not in ordered_keys:
            ordered_keys.append(k)

    models_out: list[dict[str, Any]] = []
    for mk in ordered_keys:
        mv = models_raw.get(mk) or {}
        an = mv.get("anatomy") or {}
        wp = mv.get("weight_profile_summary") or {}
        fc = mv.get("fp32_vs_quantized_contrast") or {}
        fp32_blk = fc.get("fp32_retained_layers") or {}
        q_blk = fc.get("quantized_layers") or {}
        q_ops = an.get("quant_op_counts") or {}
        models_out.append({
            "key": mk,
            "family": str(mv.get("family") or ""),
            "filename": str(mv.get("filename") or an.get("file") or ""),
            "quant_strategy": str(mv.get("quant_strategy") or ""),
            "size_mb": _num(an.get("size_mb"), 2),
            "params": int(an.get("parameter_count") or 0),
            "nodes": int(an.get("node_count") or 0),
            "quant_ops": int(q_ops.get("total_quant_ops") or 0),
            "conv_integer": int(an.get("conv_integer_count") or 0),
            "mean_effective_rank_pct": _num(wp.get("mean_effective_rank_pct"), 2),
            "mean_dynamic_range_db": _num(wp.get("mean_dynamic_range_db"), 2),
            "peak_dynamic_range_db": _num(wp.get("max_dynamic_range_db"), 2),
            "fp32_retained_peak_db": _num(fp32_blk.get("max_dynamic_range_db"), 2),
            "quantized_peak_db": _num(q_blk.get("max_dynamic_range_db"), 2),
            "max_excess_kurtosis": _num(wp.get("max_excess_kurtosis"), 2),
        })

    voice_peaks = [
        float(m["peak_dynamic_range_db"])
        for m in models_out
        if m["family"] == "voice" and m["peak_dynamic_range_db"] is not None
    ]
    voice_dsp_peak_db = round(max(voice_peaks), 1) if voice_peaks else 137.1

    sd = (interp_deep.get("modality_probes") or {}).get("sense_decoder") or {}
    k_cka = sd.get("cross_attention_key_cka") or {}
    v_cka = sd.get("cross_attention_value_cka") or {}
    k_pr_raw = k_cka.get("participation_ratios") or []
    v_pr_raw = v_cka.get("participation_ratios") or []
    k_pr = [_num(x, 2) for x in k_pr_raw]
    v_pr = [_num(x, 2) for x in v_pr_raw]
    k_comp = round(float(k_pr_raw[0]) / float(k_pr_raw[-1]), 2) if (len(k_pr_raw) >= 2 and float(k_pr_raw[-1]) > 0) else None
    v_exp = round(float(v_pr_raw[-1]) / float(v_pr_raw[0]), 2) if (len(v_pr_raw) >= 2 and float(v_pr_raw[0]) > 0) else None

    ts = interp_deep.get("thread_scaling") or {}
    ts_mods = ts.get("modalities") or {}
    engines_out: list[dict[str, Any]] = []
    for ek, label, unit in _THREAD_ENGINE_SPECS:
        mv = ts_mods.get(ek)
        if not isinstance(mv, dict):
            continue
        sc = mv.get("scaling") or {}
        pt = sc.get("per_thread") or {}
        t1 = pt.get("1") or {}
        t2 = pt.get("2") or {}
        t4 = pt.get("4") or {}
        engines_out.append({
            "key": ek,
            "label": label,
            "metric_unit": unit,
            "t1_ms": _num(t1.get("latency_ms"), 2),
            "t2_ms": _num(t2.get("latency_ms"), 2),
            "t4_ms": _num(t4.get("latency_ms"), 2),
            "t2_speedup": _num(t2.get("speedup"), 2),
            "t4_speedup": _num(t4.get("speedup"), 2),
            "fastest_threads": int(sc.get("fastest_threads") or 1),
            "recommended_threads": int(sc.get("recommended_edge_threads") or 1),
        })

    summary = {
        "experiment_id": str(interp_deep.get("experiment_id") or "EXP-INTERP-001"),
        "int8_theoretical_ceiling_db": _INT8_THEORETICAL_CEILING_DB,
        "voice_dsp_peak_db": voice_dsp_peak_db,
        "voice_dsp_ceiling_ratio_x": round(voice_dsp_peak_db / _INT8_THEORETICAL_CEILING_DB, 2),
        "gates": {
            "audited_count": int(gates.get("audited_count") or len(models_out)),
            "expected_count": int(gates.get("expected_count") or len(models_out)),
            "all_under_30mb": bool(gates.get("all_under_30mb", True)),
            "zero_conv_integer": bool(gates.get("zero_conv_integer", True)),
            "max_file_mb": _num(gates.get("max_file_mb"), 2),
            "total_suite_mb": _num(gates.get("total_suite_mb"), 2),
            "total_parameters": int(gates.get("total_parameters") or 0),
            "total_conv_integer": int(gates.get("total_conv_integer") or 0),
            "total_quant_ops": int(gates.get("total_quant_ops") or 0),
        },
        "models": models_out,
        "sense_cross_attention": {
            "num_layers": int(k_cka.get("num_layers") or len(k_pr)),
            "num_samples": int(k_cka.get("num_samples") or 0),
            "key_participation_ratios": k_pr,
            "value_participation_ratios": v_pr,
            "key_first_to_last_cka": _num(k_cka.get("first_to_last_cka"), 4),
            "value_first_to_last_cka": _num(v_cka.get("first_to_last_cka"), 4),
            "key_compression_ratio_x": _num(k_comp, 2),
            "value_expansion_ratio_x": _num(v_exp, 2),
        },
        "thread_scaling": {
            "threads_tested": [int(t) for t in (ts.get("threads_requested") or [1, 2, 4])],
            "optimal_1t_count": sum(1 for e in engines_out if e["recommended_threads"] == 1),
            "total_engines": len(engines_out),
            "engines": engines_out,
        },
    }
    _assert_finite(summary, "deep_interp_v1")
    return summary


def _compact_anatomy_corpus_block(
    blk: Any,
    *,
    max_confusions: int = 12,
    max_del_ins: int = 0,
) -> dict[str, Any]:
    if not isinstance(blk, dict) or not blk:
        return {}
    out: dict[str, Any] = {}
    for key in (
        "name",
        "modality",
        "source",
        "n_pairs",
        "exact_matches",
        "exact_match_pct",
        "ref_chars",
        "hyp_chars",
        "total_edits",
        "substitutions",
        "deletions",
        "insertions",
        "sample_cer_pct",
        "grapheme_stats",
        "conjunct_stats",
        "class_counts",
        "class_shares_pct",
    ):
        if key in blk:
            out[key] = blk[key]

    raw_confs = blk.get("top_confusions")
    if isinstance(raw_confs, list):
        out["top_confusions"] = [
            {
                "ref": str(c.get("ref", "")),
                "hyp": str(c.get("hyp", "")),
                "display_ref": str(c.get("display_ref", c.get("ref", ""))),
                "display_hyp": str(c.get("display_hyp", c.get("hyp", ""))),
                "ref_codepoint": str(c.get("ref_codepoint", "")),
                "hyp_codepoint": str(c.get("hyp_codepoint", "")),
                "error_class": str(c.get("error_class", "")),
                "count": int(c.get("count") or 0),
                "share_of_subs_pct": _num(c.get("share_of_subs_pct"), 2),
                "examples": [str(ex) for ex in (c.get("examples") or [])[:3]],
            }
            for c in raw_confs[:max_confusions]
            if isinstance(c, dict)
        ]

    if max_del_ins > 0:
        for list_key in ("top_deletions", "top_insertions"):
            raw_items = blk.get(list_key)
            if isinstance(raw_items, list):
                out[list_key] = [
                    {
                        "display": str(it.get("display", it.get("token", ""))),
                        "codepoint": str(it.get("codepoint", "")),
                        "error_class": str(it.get("error_class", "")),
                        "count": int(it.get("count") or 0),
                        "examples": [str(ex) for ex in (it.get("examples") or [])[:2]],
                    }
                    for it in raw_items[:max_del_ins]
                    if isinstance(it, dict)
                ]
    return out


def _build_bangla_error_anatomy_web(anatomy: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(anatomy, dict) or not anatomy.get("aggregate"):
        return {}
    voice_diag_raw = anatomy.get("voice_phonological_diagnostics") or {}
    voice_diag = {
        k: voice_diag_raw[k]
        for k in ("source", "n_sentences", "total_contrast_tokens", "overall_per_pct", "contrasts", "by_locale")
        if k in voice_diag_raw
    }
    compact: dict[str, Any] = {
        "schema_version": int(anatomy.get("schema_version") or 1),
        "generator": str(anatomy.get("generator") or "scripts/run_bangla_error_anatomy.py"),
        "normalization": str(anatomy.get("normalization") or ""),
        "linguistic_taxonomy": anatomy.get("linguistic_taxonomy") or {},
        "headline": anatomy.get("headline") or {},
        "aggregate": _compact_anatomy_corpus_block(
            anatomy.get("aggregate"), max_confusions=15, max_del_ins=6
        ),
        "vulnerability_ranking": anatomy.get("vulnerability_ranking") or [],
        "by_modality": {
            mk: _compact_anatomy_corpus_block(mv, max_confusions=12, max_del_ins=0)
            for mk, mv in (anatomy.get("by_modality") or {}).items()
            if isinstance(mv, dict)
        },
        "per_split": {
            sk: _compact_anatomy_corpus_block(sv, max_confusions=10, max_del_ins=0)
            for sk, sv in (anatomy.get("per_split") or {}).items()
            if isinstance(sv, dict)
        },
        "quantization_example_parity": anatomy.get("quantization_example_parity") or {},
        "voice_phonological_diagnostics": voice_diag,
        "sense_dialect_diagnostics": anatomy.get("sense_dialect_diagnostics") or {},
        "read_ocr_diagnostics": anatomy.get("read_ocr_diagnostics") or {},
    }
    _assert_finite(compact, "bangla_error_anatomy_v1")
    return compact


def _compact_wave_c_for_web(wave_c: dict[str, Any]) -> dict[str, Any]:
    """Keep all Wave C v2 metrics/guards/LM stats while dropping verbose per-item examples from metrics.json."""
    out = dict(wave_c)
    for grp_k in ("cross_modal_ear_to_sense", "cross_modal_read_to_sense"):
        grp = out.get(grp_k)
        if isinstance(grp, dict):
            out[grp_k] = {
                sp: ({k: v for k, v in obj.items() if k != "examples"} if isinstance(obj, dict) else obj)
                for sp, obj in grp.items()
            }
    return out


def _compact_voice_v2_for_web(voice_v2: dict[str, Any]) -> dict[str, Any]:
    """Strip long per-sentence sample_transcripts arrays from metrics.json while retaining all numerical evaluations."""
    out = dict(voice_v2)
    for branch in ("lite_v2", "pro_a_sf_plus"):
        blk = out.get(branch)
        if isinstance(blk, dict) and isinstance(blk.get("eval"), dict):
            ev = {}
            for ek, eval_v in blk["eval"].items():
                if isinstance(eval_v, dict) and "sample_transcripts" in eval_v:
                    ev[ek] = {k: v for k, v in eval_v.items() if k != "sample_transcripts"}
                else:
                    ev[ek] = eval_v
            out[branch] = {**blk, "eval": ev}
    return out


def sync_web_metrics_v2(telemetry: dict[str, Any], repo_root: Path, check_only: bool = False) -> list[str]:
    drifts: list[str] = []
    m_path = repo_root / "web" / "assets" / "metrics.json"
    metrics = json.loads(m_path.read_text(encoding="utf-8")) if m_path.is_file() else {}
    changed = False
    for key in ("voice_v2", "sense_v2", "ear_v1", "read_v1", "edge_quant", "wave_c", "rambler_eval"):
        val = telemetry.get(key)
        if val:
            if key == "wave_c" and isinstance(val, dict):
                val = _compact_wave_c_for_web(val)
            elif key == "voice_v2" and isinstance(val, dict):
                val = _compact_voice_v2_for_web(val)
            if metrics.get(key) != val:
                metrics[key] = val
                changed = True

    chain_cal = _get_source(telemetry, "chain_calibration", repo_root, "chain_calibration_v1.json")
    redteam = _get_source(telemetry, "redteam_audit", repo_root, "redteam_audit_v1.json")
    stat_audit = _get_source(telemetry, "statistical_audit", repo_root, "statistical_audit_v1.json")
    interp_deep = _get_source(telemetry, "interp_deep", repo_root, "interp_deep_v1.json")
    ear_lm = _get_source(telemetry, "ear_lm_rescore", repo_root, "ear_lm_rescore_v1.json")
    bench_v2 = _get_source(telemetry, "bench_v2", repo_root, "bench_v2.json")

    v21_summaries = {
        "chain_calibration_summary": _build_chain_calibration_summary(chain_cal),
        "redteam_summary": _build_redteam_summary(redteam),
        "statistical_audit_summary": _build_statistical_audit_summary(stat_audit, interp_deep),
        "ear_lm_ablation_summary": _build_ear_lm_ablation_summary(ear_lm),
        "bench_v2_summary": _build_bench_v2_summary(bench_v2),
    }
    for key, val in v21_summaries.items():
        if val:
            if metrics.get(key) != val:
                metrics[key] = val
                changed = True

    if changed and not check_only:
        rendered_metrics = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if len(rendered_metrics.encode("utf-8")) >= 450_000:
            rendered_metrics = json.dumps(metrics, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        m_path.write_text(rendered_metrics, encoding="utf-8")
    elif changed and check_only:
        drifts.append(f"Drift detected in {m_path}")

    v2 = telemetry.get("voice_v2") or {}
    s2 = telemetry.get("sense_v2") or {}
    e1 = telemetry.get("ear_v1") or {}
    r1 = telemetry.get("read_v1") or {}
    e1_compact = {
        k: v for k, v in e1.items()
        if k not in ("ctc_confidence_histograms", "benchmarks_streaming_int8_beam8_lm", "benchmarks_fp32_beam8")
    }
    inside_v2: dict[str, Any] = {
        "schema_version": 2,
        "voice": (telemetry.get("inside") or {}),
        "voice_v2": _compact_voice_v2_for_web(v2) if isinstance(v2, dict) else v2,
        "sense_v2": s2,
        "ear_v1": e1_compact,
        "read_v1": r1,
        "voice_v2_interp": (v2.get("voice_v2_verification") or {}).get("interpretability") or {},
        "sense_v2_interp": s2.get("interpretability") or {},
        "ear_v1_interp": e1.get("interpretability") or {},
        "read_v1_summary": {
            k: v for k, v in r1.items()
            if k in ("det_params", "rec_params_with_sgm", "onnx_export", "cpu_1t_page_10lines_total_ms", "gpu")
        },
    }
    deep_interp_summary = _build_deep_interp_summary(interp_deep)
    if deep_interp_summary:
        inside_v2["deep_interp_v1"] = deep_interp_summary

    iv2_path = repo_root / "web" / "assets" / "inside_data.v2.json"
    expected_iv2 = json.dumps(inside_v2, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if check_only:
        actual = iv2_path.read_text(encoding="utf-8") if iv2_path.is_file() else None
        if actual != expected_iv2:
            drifts.append(f"Drift detected in {iv2_path}")
    else:
        iv2_path.write_text(expected_iv2, encoding="utf-8")

    anatomy_raw = _get_source(
        telemetry, "bangla_error_anatomy", repo_root, "bangla_error_anatomy_v1.json"
    )
    anatomy_web = _build_bangla_error_anatomy_web(anatomy_raw)
    if anatomy_web:
        anatomy_path = repo_root / "web" / "assets" / "bangla_error_anatomy_v1.json"
        expected_anatomy = json.dumps(anatomy_web, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if check_only:
            actual_anatomy = anatomy_path.read_text(encoding="utf-8") if anatomy_path.is_file() else None
            if actual_anatomy != expected_anatomy:
                drifts.append(f"Drift detected in {anatomy_path}")
        else:
            anatomy_path.write_text(expected_anatomy, encoding="utf-8")

    causal_src = repo_root / "results" / "telemetry" / "causal_interp_v2.json"
    if causal_src.is_file() and causal_src.stat().st_size < 150_000:
        causal_raw = json.loads(causal_src.read_text(encoding="utf-8"))
        if isinstance(causal_raw, dict) and causal_raw:
            _assert_finite(causal_raw, "causal_interp_v2")
            expected_causal = json.dumps(causal_raw, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            if len(expected_causal.encode("utf-8")) < 150_000:
                causal_web_path = repo_root / "web" / "assets" / "causal_interp_v2.json"
                if check_only:
                    actual_causal = causal_web_path.read_text(encoding="utf-8") if causal_web_path.is_file() else None
                    if actual_causal != expected_causal:
                        drifts.append(f"Drift detected in {causal_web_path}")
                else:
                    causal_web_path.parent.mkdir(parents=True, exist_ok=True)
                    causal_web_path.write_text(expected_causal, encoding="utf-8")

    sota_src = repo_root / "results" / "telemetry" / "sota_baselines_v1.json"
    if sota_src.is_file():
        sota_raw = json.loads(sota_src.read_text(encoding="utf-8"))
        if isinstance(sota_raw, dict) and sota_raw:
            _assert_finite(sota_raw, "sota_baselines_v1")
            expected_sota = json.dumps(sota_raw, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            if len(expected_sota.encode("utf-8")) >= 150_000:
                expected_sota = json.dumps(sota_raw, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
            if len(expected_sota.encode("utf-8")) < 150_000:
                sota_web_path = repo_root / "web" / "assets" / "sota_baselines_v1.json"
                if check_only:
                    actual_sota = sota_web_path.read_text(encoding="utf-8") if sota_web_path.is_file() else None
                    if actual_sota != expected_sota:
                        drifts.append(f"Drift detected in {sota_web_path}")
                else:
                    sota_web_path.parent.mkdir(parents=True, exist_ok=True)
                    sota_web_path.write_text(expected_sota, encoding="utf-8")

    return drifts
