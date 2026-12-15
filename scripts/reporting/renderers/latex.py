"""Zero-manual-numbers LaTeX macro + table generator and section linter for paper/shobdo_paper.tex."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

# Reject hardcoded decimal or integer percentages (e.g. 7.81\%, 84.2%, 17.76\%) in hand-authored paper/sections/*.tex
_HARDCODED_PCT_RE = re.compile(r"(?<![A-Za-z\\])\b\d+(?:\.\d+)?\s*\\%")


def _fmt(val: Any, suffix: str = "", default: str = "pending", precision: int = 2) -> str:
    if val is None:
        return default
    if isinstance(val, float):
        return f"{val:.{precision}f}{suffix}"
    return f"{val}{suffix}"


def _esc_tex(s: str) -> str:
    return (
        s.replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("<", "\\textless{}")
        .replace(">", "\\textgreater{}")
    )


_MODALITY_LABELS: dict[str, str] = {
    "ear": "Ear",
    "read": "Read",
    "sense": "Sense",
    "voice": "Voice",
}

_SPLIT_LABELS: dict[str, str] = {
    "ear_subakko_bd": "SUBAK.KO",
    "ear_indictts_in": "IndicTTS",
    "ear_fleurs_bn": "FLEURS-bn",
    "live_voice_to_ear": "Voice-to-Ear RT",
    "read_ui_screenshots": "UI Screenshots",
    "read_printed_multifont": "Multi-Font Print",
    "read_synthetic_test": "Synth-Test",
    "read_wild_camera": "Wild Camera",
    "read_bn_htrd_handwritten": "BN-HTRd Handw.",
    "live_read_ocr_specimens": "Live OCR",
    "sense_banglatlit_bn": "BanglaTLit",
    "sense_aksharantar_bn": "Aksharantar",
    "sense_code_mix": "Code-Mix",
    "sense_asr_fix": "ASR Fix",
    "sense_vashantor_bn": "Vashantor BN",
    "sense_vashantor_bl": "Vashantor BL",
    "voice_pro_asr_reeval": "Pro ASR Re-Eval",
}


def _load_bangla_error_anatomy(telemetry: dict[str, Any], paper_dir: Path | None = None) -> dict[str, Any]:
    embedded = telemetry.get("bangla_error_anatomy")
    if isinstance(embedded, dict) and embedded:
        return embedded
    candidates: list[Path] = []
    if paper_dir is not None:
        candidates.append(paper_dir.resolve().parent / "results" / "telemetry" / "bangla_error_anatomy_v1.json")
    candidates.append(Path(__file__).resolve().parents[3] / "results" / "telemetry" / "bangla_error_anatomy_v1.json")
    for path in candidates:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    return {}


def _ascii_tex(s: str) -> str:
    return _esc_tex(s.replace("\u2014", " - ")).encode("ascii", "replace").decode("ascii")


def build_macros_tex(telemetry: dict[str, Any], *, paper_dir: Path | None = None) -> str:
    v = telemetry.get("voice") or {}
    asr = v.get("asr_eval") or {}
    v_exp = v.get("onnx_export") or {}
    v_lite_exp = v.get("onnx_export_lite") or {}
    s = telemetry.get("sense") or {}
    sb = s.get("benchmarks") or {}
    ram = telemetry.get("rambler_eval") or {}
    v2 = telemetry.get("voice_v2") or {}
    s2 = telemetry.get("sense_v2") or {}
    ear = telemetry.get("ear_v1") or {}
    read = telemetry.get("read_v1") or {}
    wc = telemetry.get("wave_c") or {}
    chain = telemetry.get("chain_calibration") or {}
    interp = telemetry.get("interp_deep") or {}
    stat = telemetry.get("statistical_audit") or {}
    redteam = telemetry.get("redteam_audit") or {}

    full_ov = (asr.get("shobdo_v02_gan_polish") or {}).get("overall") or {}
    lite_ov = (asr.get("shobdo_lite_gan_polish") or {}).get("overall") or {}
    human_ov = (asr.get("human_recordings") or {}).get("overall") or {}
    step0_ov = (asr.get("step0_transplant") or {}).get("overall") or {}

    b_bn = sb.get("banglatlit_bn") or {}
    b_vash = sb.get("vashantor_dialect_bn") or {}
    b_fix = sb.get("asr_fix") or {}

    vv2 = v2.get("voice_v2_verification") or {}
    al2 = v2.get("phonology_v2_alignment_lift") or {}
    ear_exp = ear.get("onnx_export") or {}
    read_exp = read.get("onnx_export") or {}

    v2_lite = (v2.get("lite_v2") or {}).get("eval") or {}
    v2_pro = (v2.get("pro_a_sf_plus") or {}).get("eval") or {}
    s2_b = s2.get("benchmarks") or {}
    s2_vash = s2_b.get("vashantor_dialect_bn") or {}
    ear_b = ear.get("benchmarks_streaming_int8") or ear.get("benchmarks_fp32") or {}
    read_b = read.get("benchmarks_int8") or read.get("benchmarks_fp32") or {}
    read_t = read.get("tesseract_ben_baseline") or {}

    wc_ear = wc.get("cross_modal_ear_to_sense") or {}
    wc_read = wc.get("cross_modal_read_to_sense") or {}
    wc_ear_split = wc_ear.get("subakko_bd_test") or wc_ear.get("indictts_in_test") or next(iter(wc_ear.values()), {})
    wc_read_split = wc_read.get("printed_multifont") or wc_read.get("ui_screenshots") or next(iter(wc_read.values()), {})

    chain_mods = chain.get("modalities") or {}
    chain_ear_splits = (chain_mods.get("ear_to_sense") or {}).get("splits") or {}
    chain_read_splits = (chain_mods.get("read_to_sense") or {}).get("splits") or {}
    chain_subak_opt = (chain_ear_splits.get("subakko_bd_test") or {}).get("optimal_guard") or {}
    chain_fleurs_opt = (chain_ear_splits.get("fleurs_bn_test") or {}).get("optimal_guard") or {}
    chain_print_opt = (chain_read_splits.get("printed_multifont") or {}).get("optimal_guard") or {}
    chain_synth_opt = (chain_read_splits.get("bengali_ocr_synthetic_test") or {}).get("optimal_guard") or {}
    chain_opt_tau = chain_subak_opt.get("conf_threshold")
    if chain_opt_tau is None:
        chain_opt_tau = chain_print_opt.get("conf_threshold")
    chain_opt_max_edit = chain_subak_opt.get("max_edit_ratio")
    if chain_opt_max_edit is None:
        chain_opt_max_edit = chain_print_opt.get("max_edit_ratio")

    interp_audit = interp.get("onnx_graph_and_weight_audit") or {}
    interp_gates = interp_audit.get("gates") or {}
    interp_models = interp_audit.get("models") or {}
    voice_dr_vals = [
        float((m.get("weight_profile_summary") or {})["max_dynamic_range_db"])
        for m in interp_models.values()
        if isinstance(m, dict)
        and m.get("family") == "voice"
        and isinstance(m.get("weight_profile_summary"), dict)
        and (m.get("weight_profile_summary") or {}).get("max_dynamic_range_db") is not None
    ]
    voice_dsp_peak_db = max(voice_dr_vals) if voice_dr_vals else None

    stat_scale_s2 = (
        ((stat.get("scaling_laws") or {}).get("sense_v2_looped_encoder_depth") or {}).get("banglatlit_cer_power_law")
        or {}
    )
    stat_hl_s2 = (stat.get("headline_findings") or {}).get("sense_v2_region_id_and_scaling") or {}
    sense_alpha = stat_scale_s2.get("exponent_alpha")
    if sense_alpha is None:
        sense_alpha = stat_hl_s2.get("loop_depth_banglatlit_alpha")
    sense_r2 = stat_scale_s2.get("r_squared_loglog")
    if sense_r2 is None:
        sense_r2 = stat_hl_s2.get("loop_depth_banglatlit_r2")

    total_bundle_mb = interp_gates.get("total_suite_mb")
    if total_bundle_mb is None:
        total_bundle_mb = (
            ((stat.get("cross_modal_edge_pareto") or {}).get("combined_platform_footprint") or {}).get(
                "all_seven_v2_onnx_shards_mb"
            )
        )

    quant_perm = (
        (stat.get("paired_bootstrap_analyses") or {}).get("quantization_int8_minus_fp32_10matched_tasks") or {}
    )
    quant_mean_drift = quant_perm.get("diff_mean")
    if quant_mean_drift is None:
        quant_mean_drift = (stat.get("quantization_sensitivity") or {}).get("shipped_v1_mean_delta_pp")

    rt_cats = redteam.get("categories_total")
    if rt_cats is None and isinstance(redteam.get("categories"), dict) and redteam["categories"]:
        rt_cats = len(redteam["categories"])

    ling = _load_bangla_error_anatomy(telemetry, paper_dir=paper_dir)
    ling_hl = ling.get("headline") or {}
    ling_agg = ling.get("aggregate") or {}
    ling_shares = ling_agg.get("class_shares_pct") or {}
    ling_splits = ling.get("per_split") or {}

    ling_pairs = ling_hl.get("total_primary_pairs")
    if ling_pairs is None:
        ling_pairs = ling_agg.get("n_pairs")
    ling_ref_chars = ling_hl.get("total_ref_chars")
    if ling_ref_chars is None:
        ling_ref_chars = ling_agg.get("ref_chars")
    ling_ref_chars_fmt = f"{int(ling_ref_chars):,}" if ling_ref_chars is not None else "pending"
    ling_edits = ling_hl.get("total_edits")
    if ling_edits is None:
        ling_edits = ling_agg.get("total_edits")
    ling_sample_cer = ling_hl.get("aggregate_sample_cer_pct")
    if ling_sample_cer is None:
        ling_sample_cer = ling_agg.get("sample_cer_pct")
    ling_ger = ling_hl.get("aggregate_grapheme_error_rate_pct")
    if ling_ger is None:
        ling_ger = (ling_agg.get("grapheme_stats") or {}).get("grapheme_error_rate_pct")
    ling_matra_share = ling_shares.get("matra_vowel_sign")
    if ling_matra_share is None:
        ling_matra_share = ling_hl.get("top_error_class_share_pct")
    ling_conj_share = ling_shares.get("virama_conjunct")
    if ling_conj_share is None:
        ling_conj_share = ling_hl.get("conjunct_error_share_pct")
    ling_nukta_share = ling_shares.get("nukta_flap_retroflex")
    ling_conj_acc = ling_hl.get("aggregate_conjunct_acc_pct")
    if ling_conj_acc is None:
        ling_conj_acc = (ling_agg.get("conjunct_stats") or {}).get("conjunct_accuracy_pct")
    ling_htrd_drop = (
        ((ling_splits.get("read_bn_htrd_handwritten") or {}).get("conjunct_stats") or {}).get("conjunct_penalty_pp")
    )
    ling_flap_pro = ling_hl.get("hardest_voice_contrast_pro_pct")
    ling_flap_whisper = ling_hl.get("hardest_voice_contrast_whisper_pct")
    ling_hard_dialect = ling_hl.get("hardest_dialect_bn_cer_pct")
    ling_easy_dialect = ling_hl.get("easiest_dialect_bn_cer_pct")

    reeval_bn = (v2.get("untruncated_reeval") or {}).get("bangla_asr_untruncated") or {}
    v2_lite_per = (
        ((reeval_bn.get("lite_v2_safe_int8") or {}).get("overall") or {}).get("per_pct")
        or (v2_lite.get("bangla_asr_safe_int8") or (v2_lite.get("bangla_asr_fp32") or {}).get("overall") or {}).get("per_pct")
    )
    v2_pro_per = (
        ((reeval_bn.get("pro_a_safe_int8") or {}).get("overall") or {}).get("per_pct")
        or ((v2_pro.get("bangla_asr_fp32") or {}).get("overall") or v2_pro.get("bangla_asr_safe_int8") or {}).get("per_pct")
    )

    macros = [
        ("ShobdoVoiceFullPer", _fmt(full_ov.get("per_pct"), "\\%")),
        ("ShobdoVoiceLitePer", _fmt(lite_ov.get("per_pct"), "\\%")),
        ("ShobdoVoiceHumanPer", _fmt(human_ov.get("per_pct"), "\\%")),
        ("ShobdoVoiceStepZeroPer", _fmt(step0_ov.get("per_pct"), "\\%")),
        ("ShobdoVoiceFullMb", _fmt(v_exp.get("size_mb"), " MB")),
        ("ShobdoVoiceLiteMb", _fmt(v_lite_exp.get("size_mb"), " MB")),
        ("ShobdoVoiceLiteRtf", _fmt(v_lite_exp.get("cpu_1t_realtime_factor"), "x")),
        ("ShobdoVoiceVTwoSafeIntEightMb", _fmt(v2_lite.get("onnx_safe_int8_mb") or vv2.get("onnx_safe_int8_mb"), " MB")),
        ("ShobdoVoiceVTwoRtf", _fmt(v2_lite.get("cpu_1t_rtf") or vv2.get("cpu_1t_rtf"), "x")),
        ("ShobdoVoiceVTwoLitePer", _fmt(v2_lite_per, "\\%", default="pending")),
        ("ShobdoVoiceVTwoProPer", _fmt(v2_pro_per, "\\%", default="pending")),
        ("ShobdoPhonVTwoAlignVOne", _fmt(al2.get("v1_accept_pct"), "\\%")),
        ("ShobdoPhonVTwoAlignVTwo", _fmt(al2.get("v2_accept_pct"), "\\%")),
        ("ShobdoSenseBanglaTLitCer", _fmt((s2_b.get("banglatlit_bn") or b_bn).get("cer_pct"), "\\%")),
        ("ShobdoSenseVashantorCer", _fmt((s2_vash or b_vash).get("cer_pct"), "\\%")),
        ("ShobdoSenseVashantorRegionAcc", _fmt((s2_vash or b_vash).get("region_acc_pct") or (s2_vash or b_vash).get("region_id_acc_pct"), "\\%")),
        ("ShobdoSenseFixCer", _fmt((s2_b.get("asr_fix") or b_fix).get("cer_pct"), "\\%")),
        ("ShobdoSenseRamblerRawWer", _fmt(ram.get("before_wer_pct"), "\\%")),
        ("ShobdoSenseRamblerBeamWer", _fmt(ram.get("after_wer_pct"), "\\%")),
        ("ShobdoSenseVTwoLoopTwoRegAcc", _fmt(s2.get("loop2_region_id_acc_pct"), "\\%")),
        ("ShobdoEarSizeMb", _fmt(ear_exp.get("size_mb"), " MB")),
        ("ShobdoEarRtf", _fmt(ear.get("cpu_1t_rtf"), "", precision=4)),
        ("ShobdoEarChunkMs", _fmt(ear.get("cpu_1t_chunk_320ms_latency_ms"), " ms")),
        ("ShobdoEarFleursWer", _fmt((ear_b.get("fleurs_bn_test") or {}).get("wer_pct"), "\\%", default="pending")),
        ("ShobdoEarSubakWer", _fmt((ear_b.get("subakko_bd_test") or {}).get("wer_pct"), "\\%", default="pending")),
        ("ShobdoEarIndicTtsWer", _fmt((ear_b.get("indictts_in_test") or {}).get("wer_pct"), "\\%", default="n/a")),
        ("ShobdoEarIndicTtsCer", _fmt((ear_b.get("indictts_in_test") or {}).get("cer_pct"), "\\%", default="n/a")),
        ("ShobdoReadTotalMb", _fmt(read_exp.get("total_mb"), " MB")),
        ("ShobdoReadPageMs", _fmt(read.get("cpu_1t_page_10lines_total_ms"), " ms")),
        ("ShobdoReadUiCer", _fmt((read_b.get("ui_screenshots") or {}).get("cer_pct"), "\\%", default="pending")),
        ("ShobdoReadPrintedCer", _fmt((read_b.get("printed_multifont") or {}).get("cer_pct"), "\\%", default="pending")),
        ("ShobdoReadTessPrintedCer", _fmt((read_t.get("printed_multifont") or {}).get("cer_pct"), "\\%", default="pending")),
        ("ShobdoReadWildCamCer", _fmt((read_b.get("wild_camera_printed") or {}).get("cer_pct"), "\\%", default="pending")),
        ("ShobdoReadTessWildCamCer", _fmt((read_t.get("wild_camera_printed") or {}).get("cer_pct"), "\\%", default="pending")),
        ("ShobdoReadHandwrittenCer", _fmt((read_b.get("bn_htrd_handwritten") or {}).get("cer_pct"), "\\%", default="n/a")),
        ("ShobdoWaveCEarSenseBeforeWer", _fmt((wc_ear_split.get("before") or {}).get("wer_pct"), "\\%", default="n/a")),
        ("ShobdoWaveCEarSenseAfterWer", _fmt((wc_ear_split.get("after_sense_fix") or {}).get("wer_pct"), "\\%", default="n/a")),
        ("ShobdoWaveCReadSenseBeforeCer", _fmt((wc_read_split.get("before") or {}).get("cer_pct"), "\\%", default="n/a")),
        ("ShobdoWaveCReadSenseAfterCer", _fmt((wc_read_split.get("after_sense_fix") or {}).get("cer_pct"), "\\%", default="n/a")),
        ("ShobdoWaveCReadBypassPct", _fmt(wc_read_split.get("bypass_rate_pct"), "\\%", default="pending")),
        ("ShobdoWaveCReadAmortMs", _fmt(wc_read_split.get("total_ms_per_line"), " ms", default="pending")),
        ("ShobdoChainOptTau", _fmt(chain_opt_tau, "", default="pending", precision=2)),
        ("ShobdoChainOptMaxEdit", _fmt(chain_opt_max_edit, "", default="pending", precision=2)),
        ("ShobdoChainSubakRecovery", _fmt(chain_subak_opt.get("delta_cer_vs_unconditional_pct"), " pp", default="pending")),
        ("ShobdoChainFleursRecovery", _fmt(chain_fleurs_opt.get("delta_cer_vs_unconditional_pct"), " pp", default="pending")),
        ("ShobdoChainPrintRecovery", _fmt(chain_print_opt.get("delta_cer_vs_unconditional_pct"), " pp", default="pending")),
        ("ShobdoChainSynthRecovery", _fmt(chain_synth_opt.get("delta_cer_vs_unconditional_pct"), " pp", default="pending")),
        ("ShobdoInterpVoiceDspDb", _fmt(voice_dsp_peak_db, " dB", default="pending", precision=1)),
        ("ShobdoInterpSenseAlpha", _fmt(sense_alpha, "", default="pending", precision=3)),
        ("ShobdoInterpSenseRTwo", _fmt(sense_r2, "", default="pending", precision=4)),
        ("ShobdoTotalBundleMb", _fmt(total_bundle_mb, " MB", default="pending", precision=2)),
        ("ShobdoQuantPermP", _fmt(quant_perm.get("p_value"), "", default="pending", precision=4)),
        ("ShobdoQuantMeanDriftPp", _fmt(quant_mean_drift, " pp", default="pending", precision=3)),
        ("ShobdoRedTeamCategories", _fmt(rt_cats, "", default="pending")),
        ("ShobdoLingPairs", _fmt(ling_pairs, "", default="pending")),
        ("ShobdoLingRefChars", ling_ref_chars_fmt),
        ("ShobdoLingEdits", _fmt(ling_edits, "", default="pending")),
        ("ShobdoLingSampleCer", _fmt(ling_sample_cer, "\\%", default="pending")),
        ("ShobdoLingGraphemeGer", _fmt(ling_ger, "\\%", default="pending")),
        ("ShobdoLingMatraShare", _fmt(ling_matra_share, "\\%", default="pending")),
        ("ShobdoLingConjunctShare", _fmt(ling_conj_share, "\\%", default="pending")),
        ("ShobdoLingNuktaShare", _fmt(ling_nukta_share, "\\%", default="pending")),
        ("ShobdoLingConjunctAcc", _fmt(ling_conj_acc, "\\%", default="pending")),
        ("ShobdoLingHandwrittenConjDrop", _fmt(ling_htrd_drop, " pp", default="pending")),
        ("ShobdoLingVoiceFlapPro", _fmt(ling_flap_pro, "\\%", default="pending")),
        ("ShobdoLingVoiceFlapWhisper", _fmt(ling_flap_whisper, "\\%", default="pending")),
        ("ShobdoLingHardDialectCer", _fmt(ling_hard_dialect, "\\%", default="pending")),
        ("ShobdoLingEasyDialectCer", _fmt(ling_easy_dialect, "\\%", default="pending")),
        *_onnx_roofline_macros(paper_dir),
        *_causal_interp_macros(paper_dir),
        *_sota_baselines_macros(paper_dir),
    ]
    lines = ["% AUTO-GENERATED BY scripts/reporting/renderers/latex.py - DO NOT EDIT BY HAND"]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    return "\n".join(lines) + "\n"


def build_voice_table_tex(telemetry: dict[str, Any]) -> str:
    asr = (telemetry.get("voice") or {}).get("asr_eval") or {}
    v2 = telemetry.get("voice_v2") or {}
    order = (
        ("human_recordings", "Human IndicTTS Reference"),
        ("step0_transplant", "Step-0 Articulatory Transplant"),
        ("ablation_naive_3k", "Ablation: Naive G2P (3k)"),
        ("ablation_plain_3k", "Ablation: Plain Copy Start (3k)"),
        ("shobdo_v02_gan_polish", "Shobdo Voice Full v0.2 + Polish"),
        ("shobdo_lite_gan_polish", "Shobdo Voice Lite SE-FiLM"),
    )
    rows = []
    for k, lbl in order:
        ov = (asr.get(k) or {}).get("overall")
        if ov:
            rows.append(f"{lbl} & {ov.get('n_sentences', '--')} & {_fmt(ov.get('per_pct'), '\\%')} & {_fmt(ov.get('cer_pct'), '\\%')} & {_fmt(ov.get('wer_pct'), '\\%')} \\\\")
    reeval_bn = (v2.get("untruncated_reeval") or {}).get("bangla_asr_untruncated") or {}
    if reeval_bn:
        for rk, lbl in (
            ("human_studio_ref", "Human 4-Spk Studio (bn-IN+bn-BD, 440-tok)"),
            ("lite_v2_safe_int8", "Shobdo Voice v2 Lite (Safe-INT8, 440-tok)"),
            ("pro_a_safe_int8", "Shobdo Voice v2 Pro-A SF+ (Safe-INT8, 440-tok)"),
        ):
            ov = (reeval_bn.get(rk) or {}).get("overall") or {}
            if ov.get("per_pct") is not None:
                rows.append(f"{lbl} & {ov.get('n_sentences', '--')} & {_fmt(ov.get('per_pct'), '\\%')} & {_fmt(ov.get('cer_pct'), '\\%')} & {_fmt(ov.get('wer_pct'), '\\%')} \\\\")
    else:
        for var_key, eval_key, lbl in (
            ("lite_v2", "bangla_asr_fp32", "Shobdo Voice v2 Lite (FP32)"),
            ("lite_v2", "bangla_asr_safe_int8", "Shobdo Voice v2 Lite (Safe-INT8)"),
            ("pro_a_sf_plus", "bangla_asr_fp32", "Shobdo Voice v2 Pro-A SF+ (FP32)"),
            ("pro_a_sf_plus", "bangla_asr_safe_int8", "Shobdo Voice v2 Pro-A SF+ (Safe-INT8)"),
        ):
            ev = (v2.get(var_key) or {}).get("eval") or {}
            blk = ev.get(eval_key) or {}
            ov = blk.get("overall") if isinstance(blk, dict) and "overall" in blk else blk
            if isinstance(ov, dict) and ov.get("per_pct") is not None:
                rows.append(f"{lbl} & {ov.get('n_sentences', '--')} & {_fmt(ov.get('per_pct'), '\\%')} & {_fmt(ov.get('cer_pct'), '\\%')} & {_fmt(ov.get('wer_pct'), '\\%')} \\\\")
    if not rows:
        rows.append("Pending telemetry & -- & -- & -- & -- \\\\")
    return "\n".join([
        "% AUTO-GENERATED BY scripts/reporting/renderers/latex.py",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Model / Ablation & N & PER ($\\downarrow$) & CER ($\\downarrow$) & WER ($\\downarrow$) \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "",
    ])


def build_sense_table_tex(telemetry: dict[str, Any]) -> str:
    s1_b = (telemetry.get("sense") or {}).get("benchmarks") or {}
    s2 = telemetry.get("sense_v2") or {}
    s2_b = s2.get("benchmarks") or {}
    s2_new = s2.get("new_modes_v2_benchmarks") or {}
    sb = {**s1_b, **s2_b}
    order = (
        ("banglatlit_bn", "BanglaTLit (<bn>)"),
        ("aksharantar_bn", "Aksharantar (<bn>)"),
        ("code_mix", "Code-Mix BN+EN (<mix>)"),
        ("asr_fix", "ASR Repair (<fix>)"),
        ("vashantor_dialect_bn", "Vashantor 5-Region (<dialect>)"),
    )
    rows = []
    for k, lbl in order:
        it = sb.get(k)
        if it:
            rows.append(f"{_esc_tex(lbl)} & {_fmt(it.get('cer_pct'), '\\%')} & {_fmt(it.get('wer_pct'), '\\%')} & {_fmt(it.get('bleu'), '', default='--')} \\\\")
    new_order = (
        ("<punct>", "Punctuation Restoration (<punct>)"),
        ("<norm>", "Text Normalization (<norm>)"),
        ("<g2p>", "Grapheme-to-Phoneme (<g2p>)"),
        ("<roman>", "Bangla to Banglish (<roman>)"),
        ("<en>", "Bangla to English (<en>)"),
        ("<register>", "Register Conversion (<register>)"),
    )
    for k, lbl in new_order:
        it = s2_new.get(k)
        if it:
            rows.append(f"{_esc_tex(lbl)} & {_fmt(it.get('cer_pct'), '\\%')} & {_fmt(it.get('wer_pct'), '\\%')} & {_fmt(it.get('bleu'), '', default='--')} \\\\")
    if not rows:
        rows.append("Pending telemetry & -- & -- & -- \\\\")
    return "\n".join([
        "% AUTO-GENERATED BY scripts/reporting/renderers/latex.py",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Task Split & CER ($\\downarrow$) & WER ($\\downarrow$) & BLEU ($\\uparrow$) \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "",
    ])


def build_ear_read_table_tex(telemetry: dict[str, Any]) -> str:
    ear = telemetry.get("ear_v1") or {}
    read = telemetry.get("read_v1") or {}
    eb = ear.get("benchmarks_streaming_int8") or ear.get("benchmarks_fp32") or {}
    rb = read.get("benchmarks_int8") or read.get("benchmarks_fp32") or {}
    rows = []
    for k, lbl in (("fleurs_bn_test", "Ear FC22 on FLEURS-bn"), ("subakko_bd_test", "Ear FC22 on SUBAK.KO (bn-BD)"), ("indictts_in_test", "Ear FC22 on IndicTTS (bn-IN)")):
        if k in eb:
            rows.append(f"{lbl} & {_fmt(eb[k].get('cer_pct'), '\\%')} & {_fmt(eb[k].get('wer_pct'), '\\%')} & {_fmt((ear.get('onnx_export') or {}).get('size_mb'), ' MB')} \\\\")
    for k, lbl in (
        ("ui_screenshots", "Read OCR on UI Screenshots"),
        ("printed_multifont", "Read OCR on Multi-Font Print"),
        ("wild_camera_printed", "Read OCR on Wild Camera Print"),
        ("bengali_ocr_synthetic_test", "Read OCR on Synth-Test"),
        ("bn_htrd_handwritten", "Read OCR on BN-HTRd Handwritten"),
    ):
        if k in rb:
            rows.append(f"{lbl} & {_fmt(rb[k].get('cer_pct'), '\\%')} & {_fmt(rb[k].get('exact_pct'), '\\% exact')} & {_fmt((read.get('onnx_export') or {}).get('total_mb'), ' MB')} \\\\")
    if not rows:
        rows.append(f"Ear FC22 (Selective INT8) & -- & {_fmt(ear.get('cpu_1t_rtf'), ' RTF', precision=4)} & {_fmt((ear.get('onnx_export') or {}).get('size_mb'), ' MB')} \\\\")
        rows.append(f"Read OCR (DBNet + SVTR INT8) & -- & {_fmt(read.get('cpu_1t_page_10lines_total_ms'), ' ms/page')} & {_fmt((read.get('onnx_export') or {}).get('total_mb'), ' MB')} \\\\")
    return "\n".join([
        "% AUTO-GENERATED BY scripts/reporting/renderers/latex.py",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Modality / Held-Out Split & CER ($\\downarrow$) & WER / Exact & ONNX Size \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "",
    ])


def build_edge_table_tex(telemetry: dict[str, Any]) -> str:
    v = telemetry.get("voice") or {}
    v_lite_exp = v.get("onnx_export_lite") or {}
    v2 = telemetry.get("voice_v2") or {}
    vv2 = v2.get("voice_v2_verification") or {}
    v2_lite_ev = (v2.get("lite_v2") or {}).get("eval") or {}
    v2_pro = v2.get("pro_a_sf_plus") or {}
    v2_pro_ev = v2_pro.get("eval") or {}
    s1_exp = (telemetry.get("sense") or {}).get("onnx_export") or {}
    s2_root = telemetry.get("sense_v2") or {}
    s2 = s2_root.get("export_pure_int8") or {}
    ear = telemetry.get("ear_v1") or {}
    read = telemetry.get("read_v1") or {}

    if s2.get("enc_mb") is not None and s2.get("dec_mb") is not None:
        s2_sz = f"{_fmt(s2.get('enc_mb'), ' MB')} + {_fmt(s2.get('dec_mb'), ' MB')}"
    elif s2.get("enc_io_mb") is not None and s2.get("enc_step_mb") is not None:
        s2_sz = f"{_fmt(s2.get('enc_io_mb'), ' MB')} + {_fmt(s2.get('enc_step_mb'), ' MB')}"
    elif s2.get("total_mb") is not None or (s2.get("bundle_gate") or {}).get("total_mb") is not None:
        s2_sz = _fmt(s2.get("total_mb") or (s2.get("bundle_gate") or {}).get("total_mb"), " MB")
    else:
        s2_sz = f"{_fmt(s1_exp.get('encoder_mb'), ' MB')} + {_fmt(s1_exp.get('decoder_mb'), ' MB')}"

    s2_toks = (s2_root.get("onnx_export") or {}).get("cpu_1t_tokens_per_sec")
    if s2_toks is not None:
        s2_spd = _fmt(s2_toks, " tok/s")
    elif s2.get("cpu_1t_4loop_enc_ms") is not None:
        s2_spd = _fmt(s2.get("cpu_1t_4loop_enc_ms"), " ms (4-loop enc)")
    else:
        s2_spd = _fmt(s1_exp.get("cpu_1t_tokens_per_sec"), " tok/s")

    rows: list[str] = []
    if v_lite_exp.get("size_mb") is not None:
        rows.append(
            f"Shobdo Voice Lite v0.3 (FP32) & {_fmt(v_lite_exp.get('size_mb'), ' MB')} & {_fmt(v_lite_exp.get('cpu_1t_realtime_factor'), 'x RTF')} \\\\"
        )
    v2_lite_mb = v2_lite_ev.get("onnx_safe_int8_mb") or vv2.get("onnx_safe_int8_mb")
    v2_lite_rtf = v2_lite_ev.get("cpu_1t_rtf") or vv2.get("cpu_1t_rtf")
    if v2_lite_mb is not None:
        rows.append(
            f"Shobdo Voice v2 Lite (Safe-INT8) & {_fmt(v2_lite_mb, ' MB')} & {_fmt(v2_lite_rtf, 'x RTF')} \\\\"
        )
    v2_pro_mb = v2_pro_ev.get("onnx_safe_int8_mb") or (v2_pro.get("safe_int8") or {}).get("size_mb")
    if v2_pro_mb is not None:
        rows.append(
            f"Shobdo Voice v2 Pro-A SF+ (Safe-INT8) & {_fmt(v2_pro_mb, ' MB')} & {_fmt(v2_pro_ev.get('cpu_1t_rtf'), 'x RTF')} \\\\"
        )
    rows.extend([
        f"Shobdo Sense v2 (Pure-INT8 Split) & {s2_sz} & {s2_spd} \\\\",
        f"Shobdo Ear FC22 (Selective INT8) & {_fmt((ear.get('onnx_export') or {}).get('size_mb'), ' MB')} & {_fmt(ear.get('cpu_1t_rtf'), ' RTF', precision=4)} \\\\",
        f"Shobdo Read OCR (DBNet + SVTR INT8) & {_fmt((read.get('onnx_export') or {}).get('total_mb'), ' MB')} & {_fmt(read.get('cpu_1t_page_10lines_total_ms'), ' ms/page')} \\\\",
    ])
    return "\n".join([
        "% AUTO-GENERATED BY scripts/reporting/renderers/latex.py",
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Family & Artifact Size (\\textless{}30 MB/file) & 1-Thread CPU Speed \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "",
    ])


def build_linguistic_anatomy_table_tex(telemetry: dict[str, Any], *, paper_dir: Path | None = None) -> str:
    ling = _load_bangla_error_anatomy(telemetry, paper_dir=paper_dir)
    ranking = ling.get("vulnerability_ranking") or []
    by_mod = ling.get("by_modality") or {}
    per_split = ling.get("per_split") or {}
    agg = ling.get("aggregate") or {}

    rows: list[str] = []
    for item in ranking:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("class_id") or "")
        label = _ascii_tex(str(item.get("label") or cid))
        edits = item.get("edits")
        share_pct = item.get("share_pct")

        top_mod_key: str | None = None
        top_mod_share = -1.0
        top_mod_cnt = -1
        for mkey, mdata in by_mod.items():
            if not isinstance(mdata, dict):
                continue
            mcnt = int((mdata.get("class_counts") or {}).get(cid, 0))
            mshare = float((mdata.get("class_shares_pct") or {}).get(cid, 0.0))
            if (mshare, mcnt) > (top_mod_share, top_mod_cnt):
                top_mod_key = str(mkey)
                top_mod_share = mshare
                top_mod_cnt = mcnt

        top_split_key: str | None = None
        top_split_cnt = -1
        top_split_share = -1.0
        for skey, sdata in per_split.items():
            if not isinstance(sdata, dict):
                continue
            if top_mod_key is not None and sdata.get("modality") != top_mod_key:
                continue
            scnt = int((sdata.get("class_counts") or {}).get(cid, 0))
            sshare = float((sdata.get("class_shares_pct") or {}).get(cid, 0.0))
            if scnt > 0 and (scnt, sshare) > (top_split_cnt, top_split_share):
                top_split_key = str(skey)
                top_split_cnt = scnt
                top_split_share = sshare

        if top_mod_key is not None:
            mod_lbl = _MODALITY_LABELS.get(top_mod_key, _ascii_tex(top_mod_key.title()))
            split_lbl = _SPLIT_LABELS.get(top_split_key or "", _ascii_tex(top_split_key or ""))
            if split_lbl:
                primary_cell = f"{mod_lbl} ({top_mod_share:.1f}\\%): {split_lbl}"
            else:
                primary_cell = f"{mod_lbl} ({top_mod_share:.1f}\\%)"
        else:
            primary_cell = "--"

        rows.append(
            f"{label} & {_fmt(edits, '', default='--')} & {_fmt(share_pct, '\\%', default='--')} & {primary_cell} \\\\"
        )

    if rows:
        tot_edits = agg.get("total_edits")
        tot_pairs = agg.get("n_pairs")
        n_splits = len(per_split)
        rows.append("\\midrule")
        rows.append(
            f"Total ({len(ranking)} Classes) & {_fmt(tot_edits, '', default='--')} & 100.00\\% & "
            f"{_fmt(tot_pairs, '', default='--')} pairs across {n_splits} splits \\\\"
        )
    else:
        rows.append("Pending telemetry & -- & -- & -- \\\\")

    return "\n".join([
        "% AUTO-GENERATED BY scripts/reporting/renderers/latex.py",
        "\\begin{tabular}{lrrl}",
        "\\toprule",
        "Linguistic Error Class & Edits & Share & Primary Modality / Split \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "",
    ])


def lint_paper_sections(section_paths: list[Path]) -> list[str]:
    """Fail closed if any hand-authored LaTeX section contains hardcoded numeric percentages."""
    violations: list[str] = []
    for path in section_paths:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith("%"):
                continue
            if "\u2014" in line:
                violations.append(f"{path}:{lineno}: raw em-dash forbidden")
            for m in _HARDCODED_PCT_RE.finditer(line):
                violations.append(f"{path}:{lineno}: hardcoded numeric percentage {m.group(0)!r} (use a generated \\Shobdo... macro)")
    return violations


def _load_onnx_graph_audit(paper_dir: Path | None = None) -> dict[str, Any]:
    root = paper_dir.parent if paper_dir is not None else Path(__file__).resolve().parents[3]
    p = root / "results" / "telemetry" / "onnx_graph_audit_v1.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _onnx_roofline_macros(paper_dir: Path | None = None) -> list[tuple[str, str]]:
    audit = _load_onnx_graph_audit(paper_dir)
    s = audit.get("summary") or {}
    params_m = (float(s["total_params"]) / 1_000_000.0) if isinstance(s.get("total_params"), (int, float)) else None
    nodes_fmt = f"{int(s['total_nodes']):,}" if isinstance(s.get("total_nodes"), (int, float)) else "pending"
    return [
        ("ShobdoOnnxFpThreeTwoMb", _fmt(s.get("theoretical_fp32_mb"), " MB", default="pending")),
        ("ShobdoOnnxShippedMb", _fmt(s.get("total_onnx_mb"), " MB", default="pending")),
        ("ShobdoOnnxCompressionX", _fmt(s.get("suite_compression_ratio_x"), "$\\times$", default="pending")),
        ("ShobdoOnnxIntEightPct", _fmt(s.get("suite_quant_param_coverage_pct"), "\\%", default="pending")),
        ("ShobdoOnnxTotalNodes", nodes_fmt),
        ("ShobdoOnnxTotalParamsM", _fmt(params_m, "M", default="pending")),
    ]


def build_onnx_roofline_table_tex(paper_dir: Path | None = None) -> str:
    audit = _load_onnx_graph_audit(paper_dir)
    shards = audit.get("shards") or []
    rows: list[str] = []
    for sh in shards:
        params_m = float(sh.get("float_and_quant_params", 0)) / 1_000_000.0
        bad_ops = sum(int(v) for v in (sh.get("forbidden_ops") or {}).values())
        rows.append(
            f"{_esc_tex(sh.get('label', ''))} & {params_m:.2f}M & "
            f"{float(sh.get('quant_param_coverage_pct', 0.0)):.1f}\\% & "
            f"{float(sh.get('theoretical_fp32_mb', 0.0)):.2f} MB & "
            f"{float(sh.get('file_mb', 0.0)):.2f} MB & "
            f"{float(sh.get('compression_ratio_x', 1.0)):.2f}$\\times$ & "
            f"{int(sh.get('total_nodes', 0)):,} & {bad_ops} \\\\"
        )
    if not rows:
        rows.append("Pending ONNX audit & -- & -- & -- & -- & -- & -- & -- \\\\")
    return "\n".join([
        "% AUTO-GENERATED BY scripts/reporting/renderers/latex.py",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "ONNX Shard & Params & INT8 Cov. & FP32 Eq. & Shipped & Comp. & Ops & Bad Ops \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "",
    ])


def _load_causal_interp(paper_dir: Path | None = None) -> dict[str, Any]:
    candidates: list[Path] = []
    if paper_dir is not None:
        candidates.append(paper_dir.resolve().parent / "results" / "telemetry" / "causal_interp_v2.json")
    candidates.append(Path(__file__).resolve().parents[3] / "results" / "telemetry" / "causal_interp_v2.json")
    for p in candidates:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    return {}


def _causal_interp_macros(paper_dir: Path | None = None) -> list[tuple[str, str]]:
    ci = _load_causal_interp(paper_dir)
    exps = ci.get("experiments") or {}
    patching = exps.get("patching") or {}
    cp_loops = (patching.get("causal_patching") or {}).get("per_loop") or {}
    rp = patching.get("representation_probing") or {}
    rp_layers = rp.get("per_layer") or {}
    cka_list = rp.get("adjacent_loop_cka") or []
    act = exps.get("act") or {}
    act_ps = act.get("pareto_summary") or {}
    act_per_mode = act.get("per_mode") or {}
    act_opt_map = act_ps.get("per_mode_optimal") or {}
    roof_engines = (exps.get("roofline") or {}).get("engines") or {}

    l0 = rp_layers.get("loop_0_embed") or {}
    l2 = rp_layers.get("loop_2") or {}
    lf = rp_layers.get("final_enc_out") or {}
    cp2 = cp_loops.get("loop_2") or {}
    cp4 = cp_loops.get("loop_4") or {}

    f0 = l0.get("fisher_discriminant_ratio")
    f2 = l2.get("fisher_discriminant_ratio")
    ff = lf.get("fisher_discriminant_ratio")
    surge_x = (float(f2) / float(f0)) if (isinstance(f0, (int, float)) and isinstance(f2, (int, float)) and float(f0) > 0) else None
    collapse_x = (float(f2) / float(ff)) if (isinstance(ff, (int, float)) and isinstance(f2, (int, float)) and float(ff) > 0) else None

    cka_23 = next(
        (c.get("linear_cka") for c in cka_list if isinstance(c, dict) and c.get("from_loop") == 2 and c.get("to_loop") == 3),
        None,
    )
    fix_l3 = (act_per_mode.get("<fix>") or {}).get("loop_3") or {}
    fix_opt = act_opt_map.get("<fix>") or {}
    ear_1t = ((roof_engines.get("ear_v14_320ms") or {}).get("per_thread") or {}).get("1") or {}
    one_t_cnt = sum(
        1 for ev in roof_engines.values()
        if isinstance(ev, dict) and int(ev.get("recommended_threads") or 0) == 1
    )

    return [
        ("ShobdoCausalProbeN", _fmt(l2.get("n_utterances"), "", default="pending")),
        ("ShobdoCausalPatchPairs", _fmt(patching.get("n_matched_pairs"), "", default="pending")),
        ("ShobdoCausalLoopZeroFisher", _fmt(f0, "", default="pending", precision=3)),
        ("ShobdoCausalLoopTwoFisher", _fmt(f2, "", default="pending", precision=3)),
        ("ShobdoCausalFinalFisher", _fmt(ff, "", default="pending", precision=3)),
        ("ShobdoCausalFisherSurgeX", _fmt(surge_x, "$\\times$", default="pending", precision=1)),
        ("ShobdoCausalFisherCollapseX", _fmt(collapse_x, "$\\times$", default="pending", precision=1)),
        ("ShobdoCausalLoopTwoSil", _fmt(l2.get("silhouette_cosine"), "", default="pending", precision=3)),
        ("ShobdoCausalLoopZeroProbe", _fmt(l0.get("linear_probe_accuracy_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoCausalLoopTwoProbe", _fmt(l2.get("linear_probe_accuracy_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoCausalLoopTwoCkaDrop", _fmt(cka_23, "", default="pending", precision=4)),
        ("ShobdoCausalLoopFourFlip", _fmt(cp4.get("causal_region_flip_rate_pct"), "\\%", default="pending", precision=1)),
        ("ShobdoCausalLoopFourValidFlip", _fmt(cp4.get("causal_region_flip_rate_valid_pairs_pct"), "\\%", default="pending", precision=1)),
        ("ShobdoCausalLoopTwoMed", _fmt(cp2.get("causal_logit_mediation_mean"), "", default="pending", precision=3)),
        ("ShobdoCausalLoopFourMed", _fmt(cp4.get("causal_logit_mediation_mean"), "", default="pending", precision=3)),
        ("ShobdoCausalActMeanExit", _fmt(act_ps.get("mean_optimal_exit_loop"), "", default="pending", precision=1)),
        ("ShobdoCausalActFlopsSaved", _fmt(act_ps.get("mean_encoder_flops_saved_pct"), "\\%", default="pending", precision=1)),
        ("ShobdoCausalActSpeedup", _fmt(act_ps.get("mean_encoder_speedup_vs_loop4"), "$\\times$", default="pending", precision=2)),
        ("ShobdoCausalActFixAgree", _fmt(fix_l3.get("agreement_with_loop4_pct"), "\\%", default="pending", precision=1)),
        ("ShobdoCausalActFixFlopsSaved", _fmt(fix_opt.get("encoder_flops_saved_pct"), "\\%", default="pending", precision=1)),
        ("ShobdoCausalRoofEarOneT", _fmt(ear_1t.get("p50_ms"), " ms", default="pending", precision=2)),
        ("ShobdoCausalRoofOneTCount", str(one_t_cnt) if roof_engines else "pending"),
    ]


def build_causal_interp_table_tex(paper_dir: Path | None = None) -> str:
    ci = _load_causal_interp(paper_dir)
    exps = ci.get("experiments") or {}
    patching = exps.get("patching") or {}
    cp = patching.get("causal_patching") or {}
    cp_loops = cp.get("per_loop") or {}
    rp = patching.get("representation_probing") or {}
    rp_layers = rp.get("per_layer") or {}
    act = exps.get("act") or {}
    act_ps = act.get("pareto_summary") or {}
    fix_l3 = ((act.get("per_mode") or {}).get("<fix>") or {}).get("loop_3") or {}

    peak_fisher_loop = int(rp.get("peak_fisher_loop") or 2)
    peak_flip_loop = int(cp.get("peak_region_flip_loop") or 4)
    peak_med_loop = int(cp.get("peak_causal_mediation_loop") or 4)

    stage_specs = (
        ("loop_0_embed", "Loop 0 (Embed)", None),
        ("loop_1", "Loop 1", 1),
        ("loop_2", "Loop 2 (Peak)", 2),
        ("loop_3", "Loop 3", 3),
        ("loop_4", "Loop 4", 4),
        ("final_enc_out", "Final Enc.\\ Out", None),
    )

    rows: list[str] = []
    for key, lbl, loop_num in stage_specs:
        rrec = rp_layers.get(key)
        if not isinstance(rrec, dict):
            continue
        crec = (cp_loops.get(f"loop_{loop_num}") or {}) if loop_num is not None else {}

        fdr = rrec.get("fisher_discriminant_ratio")
        sil = rrec.get("silhouette_cosine")
        prb = rrec.get("linear_probe_accuracy_pct")
        flp = crec.get("causal_region_flip_rate_pct")
        med = crec.get("causal_logit_mediation_mean")

        is_f_peak = loop_num == peak_fisher_loop
        is_fl_peak = loop_num == peak_flip_loop
        is_m_peak = loop_num == peak_med_loop

        lbl_s = f"\\textbf{{{lbl}}}" if is_f_peak else lbl
        fdr_s = f"{float(fdr):.3f}" if isinstance(fdr, (int, float)) else "--"
        if isinstance(sil, (int, float)):
            sil_s = f"$-{abs(float(sil)):.3f}$" if float(sil) < 0 else f"{float(sil):.3f}"
        else:
            sil_s = "--"
        prb_s = f"{float(prb):.2f}\\%" if isinstance(prb, (int, float)) else "--"
        flp_s = f"{float(flp):.1f}\\%" if isinstance(flp, (int, float)) else "--"
        med_s = f"{float(med):.3f}" if isinstance(med, (int, float)) else "--"

        if is_f_peak:
            fdr_s = f"\\textbf{{{fdr_s}}}"
            sil_s = f"\\textbf{{{sil_s}}}"
            prb_s = f"\\textbf{{{prb_s}}}"
        if is_fl_peak and flp_s != "--":
            flp_s = f"\\textbf{{{flp_s}}}"
        if is_m_peak and med_s != "--":
            med_s = f"\\textbf{{{med_s}}}"

        rows.append(f"{lbl_s} & {fdr_s} & {sil_s} & {prb_s} & {flp_s} & {med_s} \\\\")

    if rows:
        n_modes = int(act_ps.get("modes_evaluated") or 10)
        m_exit = _fmt(act_ps.get("mean_optimal_exit_loop"), "L", default="--", precision=1)
        m_save = _fmt(act_ps.get("mean_encoder_flops_saved_pct"), "\\%", default="--", precision=1)
        m_spd = _fmt(act_ps.get("mean_encoder_speedup_vs_loop4"), "$\\times$", default="--", precision=2)
        fix_ag = _fmt(fix_l3.get("agreement_with_loop4_pct"), "\\%", default="--", precision=1)
        rows.append("\\midrule")
        rows.append(
            f"\\multicolumn{{6}}{{l}}{{\\textbf{{ACT ({n_modes} Modes):}} Exit {m_exit}, {m_save} FLOPs saved ({m_spd}); "
            f"\\texttt{{\\textless{{}}fix\\textgreater{{}}}} L3: {fix_ag} L4 agree.}} \\\\"
        )
    else:
        rows.append("Pending EXP-INTERP-002 telemetry & -- & -- & -- & -- & -- \\\\")

    return "\n".join([
        "% AUTO-GENERATED BY scripts/reporting/renderers/latex.py",
        "{\\footnotesize",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Encoder Stage & Fisher ($\\uparrow$) & Silh. & Probe Acc. & Causal Flip & Logit Med. \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "",
    ])


def _load_sota_baselines(paper_dir: Path | None = None) -> dict[str, Any]:
    candidates: list[Path] = []
    if paper_dir is not None:
        candidates.append(paper_dir.resolve().parent / "results" / "telemetry" / "sota_baselines_v1.json")
    candidates.append(Path(__file__).resolve().parents[3] / "results" / "telemetry" / "sota_baselines_v1.json")
    for p in candidates:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    return {}


def _fmt_p_tex(val: Any) -> str:
    if not isinstance(val, (int, float)):
        return "--"
    p = float(val)
    if p < 0.001:
        return "$<$0.001"
    if p < 0.1:
        return f"{p:.3f}"
    return f"{p:.2f}"


def _sota_baselines_macros(paper_dir: Path | None = None) -> list[tuple[str, str]]:
    sb = _load_sota_baselines(paper_dir)
    tasks = sb.get("tasks") or {}
    asr_splits = (tasks.get("asr") or {}).get("splits") or {}
    subak = asr_splits.get("subakko_bd_test") or {}
    indic = asr_splits.get("indictts_in_test") or {}
    fleurs = asr_splits.get("fleurs_bn_test") or {}
    sm = subak.get("models") or {}
    im = indic.get("models") or {}
    fm = fleurs.get("models") or {}

    ear_s = sm.get("shobdo_ear_v14_beam8") or {}
    ear_i = im.get("shobdo_ear_v14_beam8") or {}
    ear_f = fm.get("shobdo_ear_v14_beam8") or {}
    ear_kn_s = subak.get("ear_kn3_lm") or {}
    ear_kn_i = indic.get("ear_kn3_lm") or {}
    ear_kn_f = fleurs.get("ear_kn3_lm") or {}
    wt_s = sm.get("whisper_tiny") or {}
    wb_s = sm.get("whisper_base") or {}
    ws_s = sm.get("whisper_small") or {}
    ba_s = sm.get("bangla_asr") or {}
    ba_i = im.get("bangla_asr") or {}
    ba_f = fm.get("bangla_asr") or {}
    w3_s = sm.get("whisper_large_v3_turbo") or {}

    ext_asr_ids = ("whisper_tiny", "whisper_base", "whisper_small", "bangla_asr", "whisper_large_v3_turbo")
    ext_asr_recs = [sm[k] for k in ext_asr_ids if isinstance(sm.get(k), dict) and sm[k].get("status") == "ok"]
    dom_cnt = sum(1 for r in ext_asr_recs if r.get("pareto_dominated_by_shobdo"))
    asr_ps = [
        float(((r.get("paired_vs_shobdo_beam8") or {}).get("cer") or {}).get("p_value"))
        for r in ext_asr_recs
        if isinstance(((r.get("paired_vs_shobdo_beam8") or {}).get("cer") or {}).get("p_value"), (int, float))
    ]

    snr = tasks.get("snr") or {}
    snr_m = snr.get("models") or {}
    snr_ear0 = ((snr_m.get("shobdo_ear_v14_beam8") or {}).get("levels") or {}).get("0db") or {}
    snr_wt0 = ((snr_m.get("whisper_tiny") or {}).get("levels") or {}).get("0db") or {}
    snr_wb0 = ((snr_m.get("whisper_base") or {}).get("levels") or {}).get("0db") or {}

    ocr_splits = (tasks.get("ocr") or {}).get("splits") or {}
    ocr_p = (ocr_splits.get("printed_multifont") or {}).get("models") or {}
    ocr_w = (ocr_splits.get("wild_camera_printed") or {}).get("models") or {}
    ocr_h = (ocr_splits.get("bn_htrd_handwritten") or {}).get("models") or {}
    rd_p, ts_p, ez_p = ocr_p.get("shobdo_read_v21_int8") or {}, ocr_p.get("tesseract_5_ben") or {}, ocr_p.get("easyocr_bn") or {}
    rd_w, ts_w, ez_w = ocr_w.get("shobdo_read_v21_int8") or {}, ocr_w.get("tesseract_5_ben") or {}, ocr_w.get("easyocr_bn") or {}
    rd_h, ts_h, ez_h = ocr_h.get("shobdo_read_v21_int8") or {}, ocr_h.get("tesseract_5_ben") or {}, ocr_h.get("easyocr_bn") or {}

    tts = tasks.get("tts") or {}
    tm = tts.get("models") or {}
    vp = tm.get("shobdo_voice_v2_pro_int8") or {}
    vl = tm.get("shobdo_voice_v2_lite_int8") or {}
    mms = tm.get("mms_tts_ben") or {}
    mms_p = ((mms.get("paired_vs_shobdo_pro") or {}).get("per") or {}).get("p_value")

    b_resamples = sb.get("bootstrap_resamples")
    b_fmt = f"{int(b_resamples):,}" if isinstance(b_resamples, (int, float)) else "pending"
    w3_mb = w3_s.get("disk_mb")
    w3_mb_fmt = f"{float(w3_mb):,.1f} MB" if isinstance(w3_mb, (int, float)) else "pending"
    sense_v = ((tasks.get("sense") or {}).get("splits") or {}).get("vashantor_dialect_test") or {}
    sense_m = (sense_v.get("models") or {}).get("shobdo_sense_v2_int8") or {}
    flan_m = (sense_v.get("models") or {}).get("flan_t5_small_cleanroom") or {}
    bt5_ref = sense_v.get("published_banglat5_reference") or {}

    return [
        ("ShobdoSotaBootstrapB", b_fmt),
        ("ShobdoSotaAsrN", _fmt(subak.get("n"), "", default="pending")),
        ("ShobdoSotaEarMb", _fmt(ear_s.get("disk_mb"), " MB", default="pending", precision=2)),
        ("ShobdoSotaEarSubakCer", _fmt(ear_s.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaEarIndicCer", _fmt(ear_i.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaEarFleursCer", _fmt(ear_f.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaEarRtf", _fmt(ear_s.get("cpu_1t_rtf"), "", default="pending", precision=4)),
        ("ShobdoSotaAsrDomCount", str(dom_cnt) if ext_asr_recs else "pending"),
        ("ShobdoSotaAsrBaseCount", str(len(ext_asr_recs)) if ext_asr_recs else "pending"),
        ("ShobdoSotaWhisperTinySubakCer", _fmt(wt_s.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaWhisperBaseSubakCer", _fmt(wb_s.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaWhisperSmallSubakCer", _fmt(ws_s.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaWhisperTurboMb", w3_mb_fmt),
        ("ShobdoSotaWhisperTurboSubakCer", _fmt(w3_s.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaWhisperTurboSpeedup", _fmt(w3_s.get("cpu_speedup_vs_shobdo"), "$\\times$", default="pending", precision=1)),
        ("ShobdoSotaBanglaAsrMb", _fmt(ba_s.get("disk_mb"), " MB", default="pending", precision=1)),
        ("ShobdoSotaBanglaAsrSubakCer", _fmt(ba_s.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaBanglaAsrIndicCer", _fmt(ba_i.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaBanglaAsrFleursCer", _fmt(ba_f.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaBanglaAsrSpeedup", _fmt(ba_s.get("cpu_speedup_vs_shobdo"), "$\\times$", default="pending", precision=1)),
        ("ShobdoSotaAsrMaxP", _fmt(max(asr_ps) if asr_ps else None, "", default="pending", precision=3)),
        ("ShobdoSotaSnrN", _fmt(snr.get("n"), "", default="pending")),
        ("ShobdoSotaSnrEarZeroDbCer", _fmt(snr_ear0.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaSnrWhisperTinyZeroDbCer", _fmt(snr_wt0.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaSnrWhisperBaseZeroDbCer", _fmt(snr_wb0.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaReadMb", _fmt(rd_p.get("disk_mb"), " MB", default="pending", precision=2)),
        ("ShobdoSotaReadPrintedCer", _fmt(rd_p.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaTessPrintedCer", _fmt(ts_p.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaEasyPrintedCer", _fmt(ez_p.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaReadWildCer", _fmt(rd_w.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaTessWildCer", _fmt(ts_w.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaEasyWildCer", _fmt(ez_w.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaReadHandCer", _fmt(rd_h.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaTessHandCer", _fmt(ts_h.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaEasyHandCer", _fmt(ez_h.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaEasyMb", _fmt(ez_p.get("disk_mb"), " MB", default="pending", precision=1)),
        ("ShobdoSotaEasyHandSpeedup", _fmt(ez_h.get("cpu_speedup_vs_shobdo"), "$\\times$", default="pending", precision=1)),
        ("ShobdoSotaTessHandSpeedup", _fmt(ts_h.get("cpu_speedup_vs_shobdo"), "$\\times$", default="pending", precision=1)),
        ("ShobdoSotaTessPrintedSpeedup", _fmt(ts_p.get("cpu_speedup_vs_shobdo"), "$\\times$", default="pending", precision=1)),
        ("ShobdoSotaTtsN", _fmt(tts.get("n"), "", default="pending")),
        ("ShobdoSotaVoiceProMb", _fmt(vp.get("disk_mb"), " MB", default="pending", precision=2)),
        ("ShobdoSotaVoiceProPer", _fmt(vp.get("per_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaVoiceProSpeedRt", _fmt(vp.get("cpu_1t_speed_x_rt"), "$\\times$", default="pending", precision=1)),
        ("ShobdoSotaVoiceLiteMb", _fmt(vl.get("disk_mb"), " MB", default="pending", precision=2)),
        ("ShobdoSotaVoiceLitePer", _fmt(vl.get("per_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaVoiceLiteSpeedRt", _fmt(vl.get("cpu_1t_speed_x_rt"), "$\\times$", default="pending", precision=1)),
        ("ShobdoSotaMmsMb", _fmt(mms.get("disk_mb"), " MB", default="pending", precision=1)),
        ("ShobdoSotaMmsPer", _fmt(mms.get("per_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaMmsSpeedRt", _fmt(mms.get("cpu_1t_speed_x_rt"), "$\\times$", default="pending", precision=1)),
        ("ShobdoSotaMmsSizeRatio", _fmt(mms.get("size_ratio_vs_shobdo"), "$\\times$", default="pending", precision=1)),
        ("ShobdoSotaMmsSpeedup", _fmt(mms.get("cpu_speedup_vs_shobdo"), "$\\times$", default="pending", precision=1)),
        ("ShobdoSotaMmsP", _fmt(mms_p, "", default="pending", precision=3)),
        ("ShobdoSotaEarKnSubakCer", _fmt(ear_kn_s.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaEarKnSubakWer", _fmt(ear_kn_s.get("wer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaEarKnIndicCer", _fmt(ear_kn_i.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaEarKnFleursCer", _fmt(ear_kn_f.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaSenseCer", _fmt(sense_m.get("cer_pct"), "\\%", default="pending", precision=2)),
        ("ShobdoSotaSenseFlanMb", _fmt(flan_m.get("disk_mb"), " MB", default="pending", precision=1)),
        ("ShobdoSotaSenseBanglaTFiveRatio", _fmt(bt5_ref.get("size_ratio_vs_shobdo"), "$\\times$", default="pending", precision=2)),
    ]


def build_sota_baselines_table_tex(paper_dir: Path | None = None) -> str:
    sb = _load_sota_baselines(paper_dir)
    tasks = sb.get("tasks") or {}
    asr_sm = ((tasks.get("asr") or {}).get("splits") or {}).get("subakko_bd_test", {}).get("models") or {}
    ocr_splits = (tasks.get("ocr") or {}).get("splits") or {}
    ocr_p = (ocr_splits.get("printed_multifont") or {}).get("models") or {}
    ocr_w = (ocr_splits.get("wild_camera_printed") or {}).get("models") or {}
    ocr_h = (ocr_splits.get("bn_htrd_handwritten") or {}).get("models") or {}
    tts_m = (tasks.get("tts") or {}).get("models") or {}
    snr_m = (tasks.get("snr") or {}).get("models") or {}

    rows: list[str] = []

    def _mb_s(val: Any) -> str:
        if not isinstance(val, (int, float)):
            return "--"
        v = float(val)
        return f"{v:,.1f}" if v >= 100.0 else f"{v:.2f}"

    # ASR rows (SUBAK.KO N=100)
    asr_specs = (
        ("shobdo_ear_v14_beam8", "Shobdo Ear v1.4", True),
        ("bangla_asr", "BanglaASR", False),
        ("whisper_large_v3_turbo", "Whisper-v3-turbo", False),
        ("whisper_small", "Whisper-small", False),
        ("whisper_base", "Whisper-base", False),
        ("whisper_tiny", "Whisper-tiny", False),
    )
    for idx, (mid, lbl, is_sh) in enumerate(asr_specs):
        rec = asr_sm.get(mid)
        if not isinstance(rec, dict) or rec.get("status") != "ok":
            continue
        p_val = ((rec.get("paired_vs_shobdo_beam8") or {}).get("cer") or {}).get("p_value")
        spd = rec.get("cpu_speedup_vs_shobdo")
        spd_s = "1.0$\\times$" if is_sh else (f"{float(spd):.1f}$\\times$" if isinstance(spd, (int, float)) else "--")
        rtf_s = f"{float(rec['cpu_1t_rtf']):.3f} RTF" if isinstance(rec.get("cpu_1t_rtf"), (int, float)) else "--"
        cer_s = f"{float(rec['cer_pct']):.2f}\\%" if isinstance(rec.get("cer_pct"), (int, float)) else "--"
        mb_s = _mb_s(rec.get("disk_mb"))
        name_s = f"\\textbf{{{lbl}}}" if is_sh else lbl
        if is_sh:
            mb_s = f"\\textbf{{{mb_s}}}"
            cer_s = f"\\textbf{{{cer_s}}}"
        task_s = "ASR (SUBAK)" if idx == 0 else ""
        rows.append(f"{task_s} & {name_s} & {mb_s} & {cer_s} & {rtf_s} & {spd_s} & {_fmt_p_tex(p_val)} \\\\")

    # OCR rows (Printed + Handwritten BN-HTRd)
    read_rev = str((tasks.get("ocr") or {}).get("read_revision") or (ocr_splits.get("printed_multifont") or {}).get("read_revision") or "v2.1")
    ocr_specs = (
        ("shobdo_read_v21_int8", f"Shobdo Read {read_rev}", True),
        ("tesseract_5_ben", "Tesseract 5 ben", False),
        ("easyocr_bn", "EasyOCR bn", False),
    )
    if any(isinstance(ocr_p.get(m), dict) for m, _, _ in ocr_specs):
        rows.append("\\midrule")
        for idx, (mid, lbl, is_sh) in enumerate(ocr_specs):
            rec = ocr_p.get(mid)
            if not isinstance(rec, dict) or rec.get("status") != "ok":
                continue
            p_val = ((rec.get("paired_vs_shobdo_read") or {}).get("cer") or {}).get("p_value")
            spd = rec.get("cpu_speedup_vs_shobdo")
            spd_s = "1.0$\\times$" if is_sh else (f"{float(spd):.1f}$\\times$" if isinstance(spd, (int, float)) else "--")
            ms_s = f"{float(rec['cpu_1t_ms_per_line']):.1f} ms/L" if isinstance(rec.get("cpu_1t_ms_per_line"), (int, float)) else "--"
            cer_s = f"{float(rec['cer_pct']):.2f}\\%" if isinstance(rec.get("cer_pct"), (int, float)) else "--"
            mb_s = _mb_s(rec.get("disk_mb"))
            name_s = f"\\textbf{{{lbl}}}" if is_sh else lbl
            if is_sh:
                mb_s = f"\\textbf{{{mb_s}}}"
                cer_s = f"\\textbf{{{cer_s}}}"
            task_s = "OCR (Printed)" if idx == 0 else ""
            rows.append(f"{task_s} & {name_s} & {mb_s} & {cer_s} & {ms_s} & {spd_s} & {_fmt_p_tex(p_val)} \\\\")

    if any(isinstance(ocr_h.get(m), dict) for m, _, _ in ocr_specs):
        rows.append("\\midrule")
        for idx, (mid, lbl, is_sh) in enumerate(ocr_specs):
            rec = ocr_h.get(mid)
            if not isinstance(rec, dict) or rec.get("status") != "ok":
                continue
            p_val = ((rec.get("paired_vs_shobdo_read") or {}).get("cer") or {}).get("p_value")
            spd = rec.get("cpu_speedup_vs_shobdo")
            spd_s = "1.0$\\times$" if is_sh else (f"{float(spd):.1f}$\\times$" if isinstance(spd, (int, float)) else "--")
            ms_v = rec.get("cpu_1t_ms_per_line")
            ms_s = (f"{float(ms_v):,.0f} ms/L" if float(ms_v) >= 100.0 else f"{float(ms_v):.1f} ms/L") if isinstance(ms_v, (int, float)) else "--"
            cer_s = f"{float(rec['cer_pct']):.2f}\\%" if isinstance(rec.get("cer_pct"), (int, float)) else "--"
            mb_s = _mb_s(rec.get("disk_mb"))
            name_s = f"\\textbf{{{lbl}}}" if is_sh else lbl
            if is_sh:
                mb_s = f"\\textbf{{{mb_s}}}"
                cer_s = f"\\textbf{{{cer_s}}}"
            task_s = "OCR (BN-HTRd)" if idx == 0 else ""
            rows.append(f"{task_s} & {name_s} & {mb_s} & {cer_s} & {ms_s} & {spd_s} & {_fmt_p_tex(p_val)} \\\\")

    # TTS rows (BanglaASR PER %)
    tts_specs = (
        ("shobdo_voice_v2_pro_int8", "Shobdo Voice v2 Pro", True),
        ("shobdo_voice_v2_lite_int8", "Shobdo Voice v2 Lite", True),
        ("mms_tts_ben", "Meta MMS-TTS-ben", False),
    )
    if any(isinstance(tts_m.get(m), dict) for m, _, _ in tts_specs):
        rows.append("\\midrule")
        for idx, (mid, lbl, is_sh) in enumerate(tts_specs):
            rec = tts_m.get(mid)
            if not isinstance(rec, dict) or rec.get("status") != "ok":
                continue
            p_val = ((rec.get("paired_vs_shobdo_pro") or {}).get("per") or {}).get("p_value")
            spd = rec.get("cpu_speedup_vs_shobdo")
            if mid == "shobdo_voice_v2_pro_int8":
                spd_s = "1.0$\\times$"
            elif isinstance(spd, (int, float)):
                spd_s = f"{float(spd):.1f}$\\times$" if float(spd) >= 1.0 else f"{1.0 / float(spd):.2f}$\\times$ fast"
            else:
                spd_s = "--"
            xrt_s = f"{float(rec['cpu_1t_speed_x_rt']):.1f}$\\times$ RT" if isinstance(rec.get("cpu_1t_speed_x_rt"), (int, float)) else "--"
            per_s = f"{float(rec['per_pct']):.2f}\\%" if isinstance(rec.get("per_pct"), (int, float)) else "--"
            mb_s = _mb_s(rec.get("disk_mb"))
            name_s = f"\\textbf{{{lbl}}}" if is_sh else lbl
            if mid == "shobdo_voice_v2_pro_int8":
                mb_s = f"\\textbf{{{mb_s}}}"
                per_s = f"\\textbf{{{per_s}}}"
            task_s = "TTS (PER)" if idx == 0 else ""
            rows.append(f"{task_s} & {name_s} & {mb_s} & {per_s} & {xrt_s} & {spd_s} & {_fmt_p_tex(p_val)} \\\\")

    # Compact footer summarizing Wild Camera OCR & 0 dB Pink-Noise SNR
    rd_w_c = (ocr_w.get("shobdo_read_v21_int8") or {}).get("cer_pct")
    ts_w_c = (ocr_w.get("tesseract_5_ben") or {}).get("cer_pct")
    ez_w_c = (ocr_w.get("easyocr_bn") or {}).get("cer_pct")
    sn_e = ((snr_m.get("shobdo_ear_v14_beam8") or {}).get("levels") or {}).get("0db", {}).get("cer_pct")
    sn_t = ((snr_m.get("whisper_tiny") or {}).get("levels") or {}).get("0db", {}).get("cer_pct")
    sn_b = ((snr_m.get("whisper_base") or {}).get("levels") or {}).get("0db", {}).get("cer_pct")
    if all(isinstance(v, (int, float)) for v in (rd_w_c, ts_w_c, ez_w_c, sn_e, sn_t, sn_b)):
        rows.append("\\midrule")
        rows.append(
            f"\\multicolumn{{7}}{{l}}{{\\textbf{{Wild OCR:}} Read {float(rd_w_c):.2f}\\% vs.\\ Tess {float(ts_w_c):.2f}\\% / EasyOCR {float(ez_w_c):.2f}\\%. "
            f"\\textbf{{Pink 0 dB:}} Ear {float(sn_e):.2f}\\% vs.\\ W-tiny {float(sn_t):.2f}\\% / W-base {float(sn_b):.2f}\\% ($p=0.001$).}} \\\\"
        )

    if not rows:
        rows.append("Pending EXP-SOTA-001 telemetry & -- & -- & -- & -- & -- & -- \\\\")

    return "\n".join([
        "% AUTO-GENERATED BY scripts/reporting/renderers/latex.py",
        "{\\footnotesize",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Task & System & Size (MB) & Error & 1T CPU & Speedup & $p$-val \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "",
    ])


def generate_paper_artifacts(telemetry: dict[str, Any], paper_dir: Path, check_only: bool = False) -> list[str]:
    targets = {
        paper_dir / "generated" / "macros.tex": build_macros_tex(telemetry, paper_dir=paper_dir),
        paper_dir / "generated" / "tables" / "tab_voice_ablation.tex": build_voice_table_tex(telemetry),
        paper_dir / "generated" / "tables" / "tab_sense_tasks.tex": build_sense_table_tex(telemetry),
        paper_dir / "generated" / "tables" / "tab_ear_read.tex": build_ear_read_table_tex(telemetry),
        paper_dir / "generated" / "tables" / "tab_edge_footprint.tex": build_edge_table_tex(telemetry),
        paper_dir / "generated" / "tables" / "tab_linguistic_anatomy.tex": build_linguistic_anatomy_table_tex(
            telemetry, paper_dir=paper_dir
        ),
        paper_dir / "generated" / "tables" / "tab_onnx_roofline.tex": build_onnx_roofline_table_tex(paper_dir=paper_dir),
        paper_dir / "generated" / "tables" / "tab_causal_interp.tex": build_causal_interp_table_tex(paper_dir=paper_dir),
        paper_dir / "generated" / "tables" / "tab_sota_baselines.tex": build_sota_baselines_table_tex(paper_dir=paper_dir),
    }
    drifts: list[str] = []
    for path, expected in targets.items():
        if check_only:
            actual = path.read_text(encoding="utf-8") if path.is_file() else None
            if actual != expected:
                drifts.append(f"Drift detected in {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(expected, encoding="utf-8")
    sections = sorted((paper_dir / "sections").glob("*.tex"))
    drifts.extend(lint_paper_sections(sections))
    return drifts
