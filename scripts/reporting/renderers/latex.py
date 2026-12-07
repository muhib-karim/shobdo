"""Zero-manual-numbers LaTeX macro + table generator and section linter for paper/shobdo_paper.tex."""

from __future__ import annotations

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


def build_macros_tex(telemetry: dict[str, Any]) -> str:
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


def generate_paper_artifacts(telemetry: dict[str, Any], paper_dir: Path, check_only: bool = False) -> list[str]:
    targets = {
        paper_dir / "generated" / "macros.tex": build_macros_tex(telemetry),
        paper_dir / "generated" / "tables" / "tab_voice_ablation.tex": build_voice_table_tex(telemetry),
        paper_dir / "generated" / "tables" / "tab_sense_tasks.tex": build_sense_table_tex(telemetry),
        paper_dir / "generated" / "tables" / "tab_ear_read.tex": build_ear_read_table_tex(telemetry),
        paper_dir / "generated" / "tables" / "tab_edge_footprint.tex": build_edge_table_tex(telemetry),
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
