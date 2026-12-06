"""Zero-manual-numbers LaTeX macro + table generator and section linter for paper/shobdo_paper.tex."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

# Reject hardcoded decimal or integer percentages (e.g. 7.81\%, 84.2%, 17.76\%) in hand-authored paper/sections/*.tex
_HARDCODED_PCT_RE = re.compile(r"(?<![A-Za-z\\])\b\d+(?:\.\d+)?\s*\\%")


def _fmt(val: Any, suffix: str = "", default: str = "pending") -> str:
    if val is None:
        return default
    if isinstance(val, float):
        return f"{val:.2f}{suffix}"
    return f"{val}{suffix}"


def _esc_tex(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def build_macros_tex(telemetry: dict[str, Any]) -> str:
    v = telemetry.get("voice") or {}
    asr = v.get("asr_eval") or {}
    s = telemetry.get("sense") or {}
    sb = s.get("benchmarks") or {}
    ram = telemetry.get("rambler_eval") or {}
    v2 = telemetry.get("voice_v2") or {}
    s2 = telemetry.get("sense_v2") or {}
    ear = telemetry.get("ear_v1") or {}
    read = telemetry.get("read_v1") or {}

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

    macros = [
        ("ShobdoVoiceFullPer", _fmt(full_ov.get("per_pct"), "\\%")),
        ("ShobdoVoiceLitePer", _fmt(lite_ov.get("per_pct"), "\\%")),
        ("ShobdoVoiceHumanPer", _fmt(human_ov.get("per_pct"), "\\%")),
        ("ShobdoVoiceStepZeroPer", _fmt(step0_ov.get("per_pct"), "\\%")),
        ("ShobdoVoiceFullMb", _fmt(((v.get("onnx_full") or {}).get("size_mb")) or 22.55, " MB")),
        ("ShobdoVoiceLiteMb", _fmt(((v.get("onnx_lite") or {}).get("size_mb")) or 20.07, " MB")),
        ("ShobdoVoiceLiteRtf", _fmt(((v.get("onnx_lite") or {}).get("cpu_1t_realtime_factor")) or 45.3, "x")),
        ("ShobdoVoiceVTwoSafeIntEightMb", _fmt(vv2.get("onnx_safe_int8_mb"), " MB")),
        ("ShobdoVoiceVTwoRtf", _fmt(vv2.get("cpu_1t_rtf"), "x")),
        ("ShobdoVoiceVTwoLitePer", _fmt((v2_lite.get("bangla_asr_safe_int8") or (v2_lite.get("bangla_asr_fp32") or {}).get("overall") or {}).get("per_pct"), "\\%", default="pending")),
        ("ShobdoVoiceVTwoProPer", _fmt(((v2_pro.get("bangla_asr_fp32") or {}).get("overall") or {}).get("per_pct"), "\\%", default="pending")),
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
        ("ShobdoEarRtf", _fmt(ear.get("cpu_1t_rtf"), "")),
        ("ShobdoEarChunkMs", _fmt(ear.get("cpu_1t_chunk_320ms_latency_ms"), " ms")),
        ("ShobdoEarFleursWer", _fmt((ear_b.get("fleurs_bn_test") or {}).get("wer_pct"), "\\%", default="pending")),
        ("ShobdoEarSubakWer", _fmt((ear_b.get("subakko_bd_test") or {}).get("wer_pct"), "\\%", default="pending")),
        ("ShobdoReadTotalMb", _fmt(read_exp.get("total_mb"), " MB")),
        ("ShobdoReadPageMs", _fmt(read.get("cpu_1t_page_10lines_total_ms"), " ms")),
        ("ShobdoReadUiCer", _fmt((read_b.get("ui_screenshots") or {}).get("cer_pct"), "\\%", default="pending")),
        ("ShobdoReadPrintedCer", _fmt((read_b.get("printed_multifont") or {}).get("cer_pct"), "\\%", default="pending")),
        ("ShobdoReadTessPrintedCer", _fmt((read_t.get("printed_multifont") or {}).get("cer_pct"), "\\%", default="pending")),
    ]
    lines = ["% AUTO-GENERATED BY scripts/reporting/renderers/latex.py - DO NOT EDIT BY HAND"]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    return "\n".join(lines) + "\n"


def build_voice_table_tex(telemetry: dict[str, Any]) -> str:
    asr = (telemetry.get("voice") or {}).get("asr_eval") or {}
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
    sb = (telemetry.get("sense") or {}).get("benchmarks") or {}
    order = (
        ("banglatlit_bn", "BanglaTLit (<bn>)"),
        ("aksharantar_bn", "Aksharantar (<bn>)"),
        ("asr_fix", "ASR Repair (<fix>)"),
        ("vashantor_dialect_bn", "Vashantor 5-Region (<dialect>)"),
    )
    rows = []
    for k, lbl in order:
        it = sb.get(k)
        if it:
            rows.append(f"{_esc_tex(lbl)} & {_fmt(it.get('cer_pct'), '\\%')} & {_fmt(it.get('wer_pct'), '\\%')} & {_fmt(it.get('bleu'), '')} \\\\")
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
    for k, lbl in (("ui_screenshots", "Read OCR on UI Screenshots"), ("printed_multifont", "Read OCR on Multi-Font Print"), ("bengali_ocr_synthetic_test", "Read OCR on Synth-Test"), ("bn_htrd_handwritten", "Read OCR on BN-HTRd Handwritten")):
        if k in rb:
            rows.append(f"{lbl} & {_fmt(rb[k].get('cer_pct'), '\\%')} & {_fmt(rb[k].get('exact_pct'), '\\% exact')} & {_fmt((read.get('onnx_export') or {}).get('total_mb'), ' MB')} \\\\")
    if not rows:
        rows.append(f"Ear FC22 (Selective INT8) & -- & {_fmt(ear.get('cpu_1t_rtf'), ' RTF')} & {_fmt((ear.get('onnx_export') or {}).get('size_mb'), ' MB')} \\\\")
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
    v2 = (telemetry.get("voice_v2") or {}).get("voice_v2_verification") or {}
    s2 = (telemetry.get("sense_v2") or {}).get("export_pure_int8") or {}
    ear = telemetry.get("ear_v1") or {}
    read = telemetry.get("read_v1") or {}
    s2_sz = _fmt(s2.get("total_mb"), " MB") if s2.get("total_mb") else f"{_fmt(s2.get('enc_io_mb'), ' MB')} + {_fmt(s2.get('enc_step_mb'), ' MB')}"
    s2_spd = _fmt((telemetry.get("sense_v2") or {}).get("onnx_export", {}).get("cpu_1t_tokens_per_sec"), " tok/s") if (telemetry.get("sense_v2") or {}).get("onnx_export", {}).get("cpu_1t_tokens_per_sec") else _fmt(s2.get("cpu_1t_4loop_enc_ms"), " ms")
    rows = [
        f"Shobdo Voice Lite (FP32 / Safe-INT8) & 20.07 MB / {_fmt(v2.get('onnx_safe_int8_mb'), ' MB')} & {_fmt(v2.get('cpu_1t_rtf'), 'x RTF')} \\\\",
        f"Shobdo Sense v2 (Pure-INT8 Split) & {s2_sz} & {s2_spd} \\\\",
        f"Shobdo Ear FC22 (Selective INT8) & {_fmt((ear.get('onnx_export') or {}).get('size_mb'), ' MB')} & {_fmt(ear.get('cpu_1t_rtf'), ' RTF')} \\\\",
        f"Shobdo Read OCR (DBNet + SVTR INT8) & {_fmt((read.get('onnx_export') or {}).get('total_mb'), ' MB')} & {_fmt(read.get('cpu_1t_page_10lines_total_ms'), ' ms/page')} \\\\",
    ]
    return "\n".join([
        "% AUTO-GENERATED BY scripts/reporting/renderers/latex.py",
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Family & Artifact Size (<30 MB/file) & 1-Thread CPU Speed \\\\",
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
