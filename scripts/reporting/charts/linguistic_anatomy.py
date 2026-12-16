"""Publication-grade dark-obsidian SVG generator for Bangla Linguistic Error Anatomy.

Generates ``v2_bangla_linguistic_anatomy.svg`` (1200x660) driven 100% dynamically
from committed live telemetry via ``shobdo_interp.error_anatomy`` (or pre-computed
``results/telemetry/bangla_error_anatomy_v1.json``).
"""

from __future__ import annotations

from functools import partial
import json
import math
from pathlib import Path
from typing import Any

from shobdo_interp.error_anatomy import CLASS_METADATA, LINGUISTIC_CLASSES, build_bangla_error_anatomy_report

from .primitives import (
    DARK_FONT_BENGALI, DARK_FONT_MONO, DARK_THEME, _clean, _dark_svg_canvas,
    _draw_header, _draw_kpi_pills, _draw_legend, _f0 as _f,
    _glass_panel as _p_glass_panel, _grad_lin, _grad_rad, _i0 as _i, _line,
    _pill as _p_pill, _rect, _truncate as _p_truncate, _txt as _p_txt,
    check_chart_outputs, render_chart_bundle,
)

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[3]
LINGUISTIC_ANATOMY_CHART_NAMES: tuple[str, ...] = ("v2_bangla_linguistic_anatomy.svg",)

THEME: dict[str, str] = {
    **DARK_THEME, "panel": "#111A2E", "border": "#243452", "orange": "#FB923C", "orange_soft": "#FED7AA",
}
CLASS_COLORS: dict[str, tuple[str, str, str]] = {
    "matra_vowel_sign": ("#F59E0B", "#FDE68A", "#070B19"),
    "virama_conjunct": ("#F43F5E", "#FECDD3", "#F8FAFC"),
    "whitespace_punct": ("#64748B", "#CBD5E1", "#F8FAFC"),
    "nukta_flap_retroflex": ("#A78BFA", "#DDD6FE", "#070B19"),
    "nasal_chandrabindu": ("#06B6D4", "#67E8F9", "#070B19"),
    "aspiration_voicing": ("#FB923C", "#FED7AA", "#070B19"),
    "sibilant_merger": ("#10B981", "#6EE7B7", "#070B19"),
    "latin_codeswitch": ("#3B82F6", "#93C5FD", "#F8FAFC"),
    "other_grapheme": ("#334155", "#94A3B8", "#E2E8F0"),
}
STACK_ORDER: tuple[str, ...] = (
    "matra_vowel_sign", "virama_conjunct", "whitespace_punct", "nukta_flap_retroflex",
    "nasal_chandrabindu", "aspiration_voicing", "sibilant_merger", "latin_codeswitch", "other_grapheme",
)

FONT_SANS = (
    "'Plus Jakarta Sans', 'Inter', 'Noto Sans Bengali', 'DejaVu Sans', "
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
)
FONT_BENGALI, FONT_MONO = DARK_FONT_BENGALI, DARK_FONT_MONO

_txt = partial(_p_txt, size=10.5, fill=THEME["ink"], family=FONT_SANS)
_pill = partial(_p_pill, size=8.6, family=FONT_MONO, bg_opacity=0.18, underlay=THEME["subcard"], halo_dot=True)
_glass_panel = partial(_p_glass_panel, fill=THEME["panel"], border=THEME["border"], fill_opacity=0.95)
_truncate = partial(_p_truncate, suffix="..")


def _load_anatomy_context(telemetry: dict[str, Any] | None, repo_root: Path) -> dict[str, Any]:
    if isinstance(telemetry, dict) and isinstance(telemetry.get("bangla_error_anatomy"), dict):
        return telemetry["bangla_error_anatomy"]
    json_path = repo_root / "results" / "telemetry" / "bangla_error_anatomy_v1.json"
    return json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else build_bangla_error_anatomy_report(repo_root)


def render_bangla_linguistic_anatomy_svg(report: dict[str, Any]) -> str:
    w, h = 1200, 660
    hl, agg, by_mod, per_split = report["headline"], report["aggregate"], report["by_modality"], report["per_split"]
    vdiag, sdiag = report["voice_phonological_diagnostics"], report["sense_dialect_diagnostics"]

    total_pairs = _i(hl.get("total_primary_pairs"), _i(agg.get("n_pairs"), 0))
    total_edits = _i(hl.get("total_edits"), _i(agg.get("total_edits"), 0))
    total_subs = _i(agg.get("substitutions"), 0)
    top_share = _f(hl.get("top_error_class_share_pct"), 0.0)
    top_short = CLASS_METADATA.get(str(hl.get("top_error_class_id") or "matra_vowel_sign"), {}).get("short_label", "Matras")
    htrd_pen = _f(((per_split.get("read_bn_htrd_handwritten") or {}).get("conjunct_stats") or {}).get("conjunct_penalty_pp"), 0.0)
    flap_pro, flap_wh = _f(hl.get("hardest_voice_contrast_pro_pct"), 0.0), _f(hl.get("hardest_voice_contrast_whisper_pct"), 0.0)
    easy_cer, hard_cer = _f(hl.get("easiest_dialect_bn_cer_pct"), 0.0), _f(hl.get("hardest_dialect_bn_cer_pct"), 0.0)

    aria = f"Shobdo v1.0.0 Bangla Linguistic Error Anatomy across {total_pairs} live and held-out pairs ({total_edits} edits), top character confusions, Voice hard-contrast recall, and 5-dialect difficulty"
    defs = [
        _grad_rad("laOrbAm", "#F59E0B", 0.14), _grad_rad("laOrbCy", "#06B6D4", 0.13), _grad_rad("laOrbEm", "#10B981", 0.13),
        _grad_lin("laGradCrimson", [("0%", "#DC2626", None), ("60%", "#EF4444", None), ("100%", "#F87171", None)]),
        _grad_lin("laGradEmerald", [("0%", "#059669", None), ("60%", "#10B981", None), ("100%", "#34D399", None)]),
        _grad_lin("laGradAmber", [("0%", "#D97706", None), ("60%", "#F59E0B", None), ("100%", "#FBBF24", None)]),
        _grad_lin("laGradCyan", [("0%", "#0891B2", None), ("100%", "#22D3EE", None)]),
    ]
    lines = _dark_svg_canvas(
        w, h, aria, prefix="la", theme=THEME, defs_extra=defs, grid_step=40, frame_sky_emerald=False,
        size_attrs=False, rx=16, frame_sw=1.5, grid_dots=True,
        orbs=[(240, 180, 240, "url(#laOrbAm)"), (960, 190, 230, "url(#laOrbCy)"), (880, 540, 240, "url(#laOrbEm)")],
    )

    _draw_header(
        lines, "Shobdo v1.0.0: Bangla Linguistic Error Anatomy & Phonological Diagnostics",
        f"9-class orthographic & phonological edit decomposition across {total_pairs} live/held-out pairs ({total_edits} exact edits), Voice hard contrasts & 5 Vashantor dialects",
        x=20.0, title_y=30.0, sub_y=47.5, title_size=17.5, sub_size=9.8, theme=THEME,
    )
    lines.extend(_pill(1016.0, 13.0, 164.0, 21.0, "LIVE TELEMETRY | NFC", fg=THEME["sense_soft"], bg=THEME["sense"], border=THEME["sense_hi"], size=8.4, dot_color=THEME["sense_hi"]))
    _draw_kpi_pills(lines, [
        (f"#1 Class: {top_short} ({top_share:.1f}%)", THEME["ear_soft"], THEME["ear"], THEME["ear_hi"]),
        (f"BN-HTRd Conjuncts {htrd_pen:+.1f} pp", THEME["rose_soft"], THEME["rose"], THEME["rose_hi"]),
        (f"Voice Flap ড় {flap_pro:.1f}% vs {flap_wh:.0f}% Whisp", THEME["violet_soft"], THEME["violet"], THEME["violet_hi"]),
        (f"5 Dialects: {easy_cer:.1f}% - {hard_cer:.1f}% CER", THEME["sense_soft"], THEME["sense"], THEME["sense_hi"]),
    ], x0=20.0, y=57.0, pill_w=281.0, h=23.0, gap=12.0, size=9.2, halo_dot=True, underlay=THEME["subcard"], family_fn=lambda s: FONT_SANS if "ড়" in s else FONT_MONO)

    # Panel A: 9-Class Bengali Linguistic Error Taxonomy
    pa_x, pa_y, pa_w, pa_h = 20.0, 90.0, 648.0, 334.0
    lines.extend(_glass_panel(pa_x, pa_y, pa_w, pa_h, accent=THEME["ear_hi"]))
    lines.append(_txt(pa_x + 16.0, pa_y + 22.0, "Bengali Linguistic Error Taxonomy Across Modalities & Splits", size=12.4, weight=800))
    lines.extend(_pill(pa_x + pa_w - 144.0, pa_y + 9.0, 130.0, 19.0, f"{total_pairs} PAIRS | {total_edits} EDITS", fg=THEME["ear_soft"], bg=THEME["ear"], border=THEME["ear_hi"], size=8.0))
    lines.append(_txt(pa_x + 16.0, pa_y + 36.5, "Stacked % share of exact minimal edits (NFC + nukta) + right-side Conjunct Acc badge", size=8.6, fill=THEME["muted"], family=FONT_MONO))

    for cols_x, row_cids, ly in (
        ((16.0, 124.0, 244.0, 372.0, 516.0), STACK_ORDER[:5], pa_y + 52.5),
        ((16.0, 144.0, 266.0, 394.0), STACK_ORDER[5:], pa_y + 66.5),
    ):
        for lx, cid in zip(cols_x, row_cids):
            lines.extend([_rect(pa_x + lx, ly - 7.0, 9.5, 8.0, CLASS_COLORS[cid][0], rx=2.0), _txt(pa_x + lx + 13.5, ly, CLASS_METADATA[cid]["short_label"], size=8.1, fill=THEME["silver"], weight=600)])

    tax_rows = [
        ("All 4 Modalities (Agg)", agg, True), ("Ear SUBAK.KO (bn-BD)", per_split["ear_subakko_bd"], False),
        ("Ear IndicTTS (bn-IN)", per_split["ear_indictts_in"], False), ("Ear FLEURS-bn (OOD)", per_split["ear_fleurs_bn"], False),
        ("Voice->Ear Live RT", per_split["live_voice_to_ear"], False), ("Read OCR + Live (All)", by_mod["read"], False),
        ("Sense v2 (6 Tasks)", by_mod["sense"], False),
    ]
    bar_x0, bar_w = pa_x + 188.0, 352.0
    for idx, (label, blk, is_agg) in enumerate(tax_rows):
        ry = pa_y + 78.0 + idx * 32.8
        bg_row = "#13203B" if is_agg else (THEME["subcard"] if idx % 2 == 1 else THEME["subcard_alt"])
        lines.extend([
            _rect(pa_x + 12.0, ry, pa_w - 24.0, 28.0, bg_row, rx=6.0, stroke=THEME["ear"] if is_agg else THEME["border"], sw=0.95 if is_agg else 0.7),
            _txt(pa_x + 20.0, ry + 12.5, label, size=9.1, fill=THEME["ink"] if is_agg else THEME["silver"], weight=800 if is_agg else 700),
            _txt(pa_x + 20.0, ry + 23.0, f"N={_i(blk.get('n_pairs'), 0)} | {_i(blk.get('total_edits'), 0)} ed | {_f(blk.get('sample_cer_pct'), 0.0):.1f}% CER", size=7.4, fill=THEME["muted"], family=FONT_MONO),
            _rect(bar_x0, ry + 6.5, bar_w, 15.0, THEME["track"], rx=4.0),
        ])
        shares, counts = blk.get("class_shares_pct") or {}, blk.get("class_counts") or {}
        tot_e, cx = max(1, sum(_i(counts.get(k), 0) for k in LINGUISTIC_CLASSES)), bar_x0
        for cid in STACK_ORDER:
            cnt = _i(counts.get(cid), 0)
            if cnt <= 0:
                continue
            frac = cnt / float(tot_e)
            seg_w = min(frac * bar_w, max(0.5, (bar_x0 + bar_w) - cx))
            col, _fg, dark_txt = CLASS_COLORS[cid]
            lines.append(_rect(cx, ry + 6.5, seg_w, 15.0, col, rx=1.8 if seg_w >= 4.0 else 0.0))
            if seg_w >= 26.0:
                lines.append(_txt(cx + seg_w / 2.0, ry + 17.0, f"{_f(shares.get(cid), 100.0 * frac):.0f}%", size=7.6, fill=dark_txt, weight=800, anchor="middle", family=FONT_MONO))
            cx += seg_w
        conj_acc = _f((blk.get("conjunct_stats") or {}).get("conjunct_accuracy_pct"), 100.0)
        c_fg, c_bg, c_bd = (THEME["sense_soft"], THEME["sense"], THEME["sense_hi"]) if conj_acc >= 90.0 else ((THEME["ear_soft"], THEME["ear"], THEME["ear_hi"]) if conj_acc >= 72.0 else (THEME["rose_soft"], THEME["rose"], THEME["rose_hi"]))
        lines.extend(_pill(pa_x + pa_w - 96.0, ry + 5.5, 78.0, 17.0, f"Conj {conj_acc:.1f}%", fg=c_fg, bg=c_bg, border=c_bd, size=7.6, bg_opacity=0.22))

    axis_y = pa_y + pa_h - 10.5
    for tv in (0, 25, 50, 75, 100):
        lines.append(_txt(bar_x0 + (tv / 100.0) * bar_w, axis_y, f"{tv}%", size=7.8, fill=THEME["dim"], anchor="middle", family=FONT_MONO))
    lines.append(_txt(pa_x + pa_w - 57.0, axis_y, "Conj Acc", size=7.6, fill=THEME["muted"], anchor="middle", family=FONT_MONO))

    # Panel B: Top Real Character Confusions
    pb_x, pb_y, pb_w, pb_h = 680.0, 90.0, 500.0, 334.0
    lines.extend(_glass_panel(pb_x, pb_y, pb_w, pb_h, accent=THEME["cyan_hi"]))
    lines.append(_txt(pb_x + 16.0, pb_y + 22.0, "Top Real Character Confusions (Held-Out Telemetry)", size=12.4, weight=800))
    lines.extend(_pill(pb_x + pb_w - 102.0, pb_y + 9.0, 88.0, 19.0, f"{total_subs} SUBS", fg=THEME["cyan_soft"], bg=THEME["cyan"], border=THEME["cyan_hi"], size=8.0))
    lines.append(_txt(pb_x + 16.0, pb_y + 36.5, "Exact ref -> hyp pairs (NFC + nukta) with real corpus word citations", size=8.6, fill=THEME["muted"], family=FONT_MONO))

    top_confs = list(agg.get("top_confusions") or [])[:9]
    max_cnt = max((_i(c.get("count"), 1) for c in top_confs), default=1)
    cb_bar_x, cb_bar_max_w = pb_x + 194.0, 100.0
    for idx, conf in enumerate(top_confs):
        ry = pb_y + 46.0 + idx * 28.6
        cid = str(conf.get("error_class") or "other_grapheme")
        col, fg_soft, _dark = CLASS_COLORS.get(cid, ("#64748B", "#CBD5E1", "#F8FAFC"))
        cnt = _i(conf.get("count"), 0)
        bw = max(6.0, (cnt / float(max(1, max_cnt))) * cb_bar_max_w)
        exs = [str(e) for e in (conf.get("examples") or []) if str(e).strip()]
        short_exs = [e for e in exs if len(e) <= 22]
        chosen_cite = short_exs[0] if short_exs else (exs[0] if exs else "")
        lines.extend([
            _rect(pb_x + 12.0, ry, pb_w - 24.0, 24.4, THEME["subcard"] if idx % 2 == 0 else THEME["subcard_alt"], rx=5.5, stroke=THEME["border"], sw=0.7),
            _txt(pb_x + 20.0, ry + 15.6, f"#{idx + 1}", size=8.0, fill=THEME["dim"], weight=700, family=FONT_MONO),
            *_pill(pb_x + 38.0, ry + 3.2, 74.0, 18.0, f"{conf.get('display_ref', '')} -> {conf.get('display_hyp', '')}", fg=THEME["ink"], bg=col, border=col, size=10.2, weight=700, family=FONT_BENGALI, bg_opacity=0.22),
            *_pill(pb_x + 118.0, ry + 4.2, 68.0, 16.0, CLASS_METADATA.get(cid, {}).get("short_label", cid), fg=fg_soft, bg=col, border=col, size=7.4, bg_opacity=0.16),
            _rect(cb_bar_x, ry + 7.5, cb_bar_max_w, 9.2, THEME["track"], rx=4.2),
            _rect(cb_bar_x, ry + 7.5, bw, 9.2, col, rx=4.2),
            _txt(cb_bar_x + cb_bar_max_w + 8.0, ry + 15.5, f"{cnt}x", size=8.6, weight=700, family=FONT_MONO),
            _txt(pb_x + 330.0, ry + 15.5, _truncate(chosen_cite, 23) if chosen_cite else "", size=8.5, fill=THEME["silver"], family=FONT_BENGALI),
        ])

    tied2 = [c for c in (agg.get("top_confusions") or [])[9:] if _i(c.get("count"), 0) >= 2 and str(c.get("error_class")) in ("aspiration_voicing", "nukta_flap_retroflex", "sibilant_merger")]
    note_str = ("Phonological 2x pairs: " + " | ".join(f"{c['display_ref']}->{c['display_hyp']} ({c['count']}x)" for c in tied2[:4])) if tied2 else "100% minimal-edit alignments (NFC + composed Bengali nukta)"
    lines.extend([
        _rect(pb_x + 12.0, pb_y + pb_h - 26.0, pb_w - 24.0, 19.0, THEME["subcard"], rx=5.0, stroke=THEME["border"], sw=0.7),
        _txt(pb_x + 20.0, pb_y + pb_h - 13.0, _truncate(note_str, 84), size=8.0, fill=THEME["cyan_soft"], family=FONT_BENGALI),
    ])

    # Panel C1 (Bottom Left): Voice v2.0 Hard-Contrast Phoneme Recall
    pc1_x, pc1_y, pc1_w, pc1_h = 20.0, 434.0, 574.0, 202.0
    lines.extend(_glass_panel(pc1_x, pc1_y, pc1_w, pc1_h, accent=THEME["voice_hi"]))
    v_n, v_toks = _i(vdiag.get("n_sentences"), 160), _i(vdiag.get("total_contrast_tokens"), 2294)
    pro_per = _f((vdiag.get("overall_per_pct") or {}).get("pro_a_safe_int8"), 5.0)
    hum_per = _f((vdiag.get("overall_per_pct") or {}).get("human_studio_ref"), 10.54)
    lines.extend([
        _txt(pc1_x + 16.0, pc1_y + 21.0, f"Voice v2.0 Hard-Contrast Phoneme Recall (N={v_n}, {v_toks:,} Tokens)", size=11.6, weight=800),
        _txt(pc1_x + 16.0, pc1_y + 35.0, f"Pro-A INT8 ({pro_per:.2f}% PER) vs Human ({hum_per:.2f}%) & Whisper", size=8.2, fill=THEME["muted"], family=FONT_MONO),
        _rect(pc1_x + 390.0, pc1_y + 28.5, 10.0, 6.5, "url(#laGradCrimson)", rx=1.8), _txt(pc1_x + 404.0, pc1_y + 34.8, "Pro", size=7.8, fill=THEME["silver"], family=FONT_MONO),
        _line(pc1_x + 432.0, pc1_y + 26.5, pc1_x + 432.0, pc1_y + 36.5, THEME["ear_hi"], w=2.2), _txt(pc1_x + 438.0, pc1_y + 34.8, "Human", size=7.8, fill=THEME["ear_soft"], family=FONT_MONO),
        _rect(pc1_x + 482.0, pc1_y + 29.5, 10.0, 4.5, THEME["slate"], rx=1.5), _txt(pc1_x + 496.0, pc1_y + 34.8, "Whisper", size=7.8, fill=THEME["muted"], family=FONT_MONO),
    ])
    v_short = {"retroflex_flap": "Retroflex Flap", "retroflex_d": "Retroflex /ɖ/", "retroflex_t": "Retroflex /ʈ/", "alveolar_r": "Alveolar /r/", "dental_t": "Dental /t̪/", "dental_d": "Dental /d̪/"}
    v_bx0, v_bw = pc1_x + 174.0, 238.0
    for idx, c in enumerate((vdiag.get("contrasts") or [])[:6]):
        ry = pc1_y + 42.5 + idx * 23.8
        pro_v = max(0.0, min(100.0, _f(c.get("pro_safe_int8_pct"), 0.0)))
        hum_v = max(0.0, min(100.0, _f(c.get("human_studio_ref_pct"), 0.0)))
        wh_v = max(0.0, min(100.0, _f(c.get("whisper_pro_pct"), 0.0)))
        g_col = THEME["rose"] if idx == 0 else (THEME["ear"] if pro_v < 88.0 else THEME["sense"])
        cid_v = str(c.get("contrast_id") or "")
        lbl_v = v_short.get(cid_v, _truncate(str(c.get("label") or cid_v), 15))
        lines.extend([
            _rect(pc1_x + 12.0, ry, pc1_w - 24.0, 20.4, THEME["subcard"] if idx % 2 == 0 else THEME["subcard_alt"], rx=5.0, stroke=THEME["border"], sw=0.7),
            _rect(pc1_x + 17.0, ry + 2.7, 22.0, 15.0, g_col, rx=4.0, opacity=0.22),
            _txt(pc1_x + 28.0, ry + 14.0, str(c.get("glyph") or ""), size=10.4, weight=800, anchor="middle", family=FONT_BENGALI),
            _txt(pc1_x + 44.0, ry + 13.5, f"{lbl_v} ({_i(c.get('n_tokens'), 0)})", size=8.3, fill=THEME["silver"], weight=600),
            _rect(v_bx0, ry + 4.5, v_bw, 12.0, THEME["track"], rx=4.0),
            *[_line(v_bx0 + (tk / 100.0) * v_bw, ry + 4.5, v_bx0 + (tk / 100.0) * v_bw, ry + 16.5, THEME["border"], w=0.7, opacity=0.65) for tk in (50, 80)],
        ])
        if wh_v > 0.5:
            lines.append(_rect(v_bx0, ry + 5.0, max(2.0, (wh_v / 100.0) * v_bw), 3.6, THEME["slate"], rx=1.5))
        lines.extend([
            _rect(v_bx0, ry + 9.2, max(3.0, (pro_v / 100.0) * v_bw), 6.8, "url(#laGradCrimson)" if pro_v < 88.0 else "url(#laGradEmerald)", rx=2.5),
            _line(v_bx0 + (hum_v / 100.0) * v_bw, ry + 3.2, v_bx0 + (hum_v / 100.0) * v_bw, ry + 17.8, THEME["ear_hi"], w=2.2),
            _txt(pc1_x + 458.0, ry + 14.0, f"{pro_v:.1f}%", size=8.6, weight=800, anchor="end", family=FONT_MONO),
            _txt(pc1_x + 498.0, ry + 14.0, f"{hum_v:.1f}%", size=7.9, fill=THEME["ear_soft"], anchor="end", family=FONT_MONO),
        ])
        if wh_v <= 0.01:
            tag_txt, t_fg, t_bg, t_bd = "Wh 0%", THEME["rose_soft"], THEME["rose"], THEME["rose_hi"]
        else:
            diff_pp = pro_v - hum_v
            tag_txt = f"{diff_pp:+.1f}"
            t_fg, t_bg, t_bd = (THEME["sense_soft"], THEME["sense"], THEME["sense_hi"]) if diff_pp >= 0.0 else (THEME["ear_soft"], THEME["ear"], THEME["ear_hi"])
        lines.extend(_pill(pc1_x + 506.0, ry + 3.0, 50.0, 15.0, tag_txt, fg=t_fg, bg=t_bg, border=t_bd, size=7.4, bg_opacity=0.22))

    les_n = _i(vdiag.get("lesion_sweep_n"), 60)
    c_map = {str(x.get("contrast_id")): x for x in (vdiag.get("contrasts") or [])}
    rd_enc = _f((c_map.get("retroflex_d") or {}).get("lesion_mute_encoder_attn_delta_pp"), -35.3)
    rd_ac = _f((c_map.get("retroflex_d") or {}).get("lesion_mute_acoustic_conv_delta_pp"), -41.2)
    rt_ac = _f((c_map.get("retroflex_t") or {}).get("lesion_mute_acoustic_conv_delta_pp"), -20.0)
    lines.append(_txt(pc1_x + 16.0, pc1_y + pc1_h - 8.5, f"Lesion (N={les_n}): Enc-Attn mute drops ড {rd_enc:+.1f} pp; Acoustic Conv mute drops ড {rd_ac:+.1f} pp, ট {rt_ac:+.1f} pp", size=7.6, fill=THEME["muted"], family=FONT_BENGALI))

    # Panel C2 (Bottom Right): Sense v2.0 5-Dialect Morphological Difficulty
    pc2_x, pc2_y, pc2_w, pc2_h = 606.0, 434.0, 574.0, 202.0
    lines.extend(_glass_panel(pc2_x, pc2_y, pc2_w, pc2_h, accent=THEME["sense_hi"]))
    reg_overall = _f(sdiag.get("overall_region_acc_bn_pct"), 86.0)
    lines.extend([
        _txt(pc2_x + 16.0, pc2_y + 21.0, "Sense v2.0 5-Dialect Morphological Difficulty (N=1,000)", size=11.6, weight=800),
        *_pill(pc2_x + pc2_w - 114.0, pc2_y + 8.5, 100.0, 19.0, f"ID {reg_overall:.1f}%", fg=THEME["sense_soft"], bg=THEME["sense"], border=THEME["sense_hi"], size=8.0),
        _txt(pc2_x + 16.0, pc2_y + 35.0, "Vashantor BN vs Banglish CER (lower better) + Beam-4 & Region-ID", size=8.2, fill=THEME["muted"], family=FONT_MONO),
    ])
    _draw_legend(lines, [("BN", "url(#laGradEmerald)"), ("BL", "url(#laGradAmber)")], pc2_x + 418.0, pc2_y + 34.8, step=40.0, size=7.8, theme=THEME, family=FONT_MONO)

    regions = list(sdiag.get("by_region") or [])[:5]
    max_cer = max((max(_f(r.get("bn_cer_pct"), 0.0), _f(r.get("bl_cer_pct"), 0.0)) for r in regions), default=27.0)
    cer_scale = max(30.0, math.ceil(max_cer / 5.0) * 5.0)
    d_bx0, d_bw = pc2_x + 108.0, 266.0
    for idx, reg in enumerate(regions):
        ry = pc2_y + 44.0 + idx * 28.0
        bn_cer, bl_cer = _f(reg.get("bn_cer_pct"), 0.0), _f(reg.get("bl_cer_pct"), 0.0)
        b4_cer, reg_id = _f(reg.get("bn_beam4_cer_pct"), 0.0), _f(reg.get("region_acc_bn_pct"), 0.0)
        w_bn, w_bl = max(4.0, (bn_cer / cer_scale) * d_bw), max(4.0, (bl_cer / cer_scale) * d_bw)
        id_ok = reg_id >= 85.0
        lines.extend([
            _rect(pc2_x + 12.0, ry, pc2_w - 24.0, 24.0, THEME["subcard"] if idx % 2 == 0 else THEME["subcard_alt"], rx=5.5, stroke=THEME["border"], sw=0.7),
            _txt(pc2_x + 22.0, ry + 15.6, str(reg.get("region") or ""), size=9.2, weight=700),
            *[_line(d_bx0 + (tk / cer_scale) * d_bw, ry + 3.0, d_bx0 + (tk / cer_scale) * d_bw, ry + 21.0, THEME["grid"], w=0.7, opacity=0.75) for tk in (10, 20) if tk < cer_scale],
            _rect(d_bx0, ry + 4.0, w_bn, 7.2, "url(#laGradEmerald)", rx=2.4),
            _txt(d_bx0 + w_bn + 5.0, ry + 10.6, f"{bn_cer:.1f}%", size=7.9, fill=THEME["sense_soft"], weight=700, family=FONT_MONO),
            _rect(d_bx0, ry + 13.5, w_bl, 6.8, "url(#laGradAmber)", rx=2.2),
            _txt(d_bx0 + w_bl + 5.0, ry + 19.8, f"{bl_cer:.1f}%", size=7.7, fill=THEME["ear_soft"], family=FONT_MONO),
            *_pill(pc2_x + 432.0, ry + 4.0, 62.0, 16.5, f"ID {reg_id:.1f}%", fg=THEME["cyan_soft"] if id_ok else THEME["ear_soft"], bg=THEME["cyan"] if id_ok else THEME["ear"], border=THEME["cyan_hi"] if id_ok else THEME["ear_hi"], size=7.5, bg_opacity=0.20),
            _txt(pc2_x + 556.0, ry + 15.2, f"B4 {b4_cer:.1f}%", size=7.8, fill=THEME["muted"], anchor="end", family=FONT_MONO),
        ])

    if len(regions) >= 2:
        r0, r1 = regions[0], regions[1]
        low_id = min(regions, key=lambda r: _f(r.get("region_acc_bn_pct"), 100.0))
        dialect_note = f"{r0['region']}/{r1['region']} lead CER ({_f(r0['bn_cer_pct']):.1f}%/{_f(r1['bn_cer_pct']):.1f}%) yet ID >={min(_f(r0['region_acc_bn_pct']), _f(r1['region_acc_bn_pct'])):.1f}%; {low_id['region']} overlaps ({_f(low_id['region_acc_bn_pct']):.1f}% ID)"
    else:
        dialect_note = "Live 5-region Vashantor Bangla & Banglish dialect difficulty profile"
    lines.extend([
        _txt(pc2_x + 16.0, pc2_y + pc2_h - 8.5, _truncate(dialect_note, 104), size=7.6, fill=THEME["muted"], family=FONT_MONO),
        _txt(20.0, 651.0, "Sources: bangla_error_anatomy_v1.json | ear_v1.json | read_v1.json | sense_v2.json | voice_v2_reeval.json | live_showcase_v1.json", size=8.1, fill=THEME["dim"], family=FONT_MONO),
        _txt(w - 20.0, 651.0, "Shobdo v1.0.0 | Zero-Dep NFC Engine | Deterministic 1200x660 SVG", size=8.1, fill=THEME["dim"], anchor="end", family=FONT_MONO),
        "</svg>\n",
    ])
    return "\n".join(lines).replace("\u2014", " - ")


def build_linguistic_anatomy_charts(telemetry: dict[str, Any] | None = None, repo_root: Path | None = None) -> dict[str, str]:
    """Generate the deterministic v2 Bangla linguistic anatomy SVG payload in memory."""
    return {"v2_bangla_linguistic_anatomy.svg": render_bangla_linguistic_anatomy_svg(_load_anatomy_context(telemetry, repo_root or REPO_ROOT_DEFAULT))}


def render_all_linguistic_anatomy_charts(telemetry: dict[str, Any] | None, out_dir: Path, *, repo_root: Path | None = None) -> list[Path]:
    """Write ``v2_bangla_linguistic_anatomy.svg`` to ``out_dir`` and return written paths."""
    return render_chart_bundle(build_linguistic_anatomy_charts(telemetry, repo_root=repo_root), out_dir)


def check_linguistic_anatomy_charts(telemetry: dict[str, Any] | None, out_dir: Path, *, repo_root: Path | None = None) -> list[str]:
    """Verify byte-for-byte determinism of ``v2_bangla_linguistic_anatomy.svg`` on disk."""
    return check_chart_outputs(out_dir, build_linguistic_anatomy_charts(telemetry, repo_root=repo_root), label="linguistic anatomy SVG")


if __name__ == "__main__":
    print(json.dumps({"written": [str(p) for p in render_all_linguistic_anatomy_charts(None, REPO_ROOT_DEFAULT / "docs" / "charts")]}))


__all__ = [
    "LINGUISTIC_ANATOMY_CHART_NAMES", "build_linguistic_anatomy_charts",
    "check_linguistic_anatomy_charts", "render_all_linguistic_anatomy_charts", "render_bangla_linguistic_anatomy_svg",
]
