"""Dark-obsidian SVG generator for Shobdo v1.0.0 Pareto & Multimodal Frontier (pure stdlib)."""

from __future__ import annotations

import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[3]
PARETO_ATLAS_CHART_NAMES: tuple[str, ...] = ("v2_pareto_and_multimodal_frontier.svg",)

THEME: dict[str, str] = {
    "bg0": "#070B19", "bg1": "#0B1120", "bg2": "#121C31", "panel": "#111827", "panel_alt": "#111A2E",
    "subcard": "#0C1425", "subcard_alt": "#0F182C", "surface": "#142038", "track": "#17243D", "border": "#1E293B",
    "border_mid": "#243452", "border_hi": "#344A70", "grid": "#1B2942", "ink": "#F8FAFC", "silver": "#CBD5E1",
    "muted": "#94A3B8", "dim": "#64748B", "voice": "#EF4444", "voice_hi": "#F87171", "voice_soft": "#FCA5A5",
    "rose": "#F43F5E", "rose_hi": "#FB7185", "rose_soft": "#FECDD3", "sense": "#10B981", "sense_hi": "#34D399",
    "sense_soft": "#6EE7B7", "ear": "#F59E0B", "ear_hi": "#FBBF24", "ear_soft": "#FDE68A", "read": "#3B82F6",
    "read_hi": "#60A5FA", "read_soft": "#93C5FD", "cyan": "#06B6D4", "cyan_hi": "#22D3EE", "cyan_soft": "#67E8F9",
    "violet": "#8B5CF6", "violet_hi": "#A78BFA", "violet_soft": "#DDD6FE", "slate": "#475569", "slate_hi": "#64748B", "slate_soft": "#94A3B8",
}
FONT_SANS = "'Plus Jakarta Sans', 'Inter', 'Noto Sans Bengali', 'DejaVu Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'DejaVu Sans Mono', ui-monospace, Menlo, monospace"


def _clean(v: Any) -> str:
    return " ".join(str(v).replace("\u2014", " - ").replace("\r", " ").replace("\n", " ").split())


def _esc(v: Any) -> str:
    return escape(_clean(v), quote=True)


def _f(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _i(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _read_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _read_tsv(p: Path) -> list[dict[str, str]]:
    if not p.is_file():
        return []
    with p.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _parse_kv_float(summary: str, key: str) -> float | None:
    m = re.search(rf"(?:^|[;,\s(]){re.escape(key)}=([0-9]+(?:\.[0-9]+)?)", summary)
    return float(m.group(1)) if m else None


def _pick_float(*cands: Any) -> float:
    for v in cands:
        if v is not None and not isinstance(v, bool):
            try:
                f = float(v)
                if math.isfinite(f):
                    return f
            except (TypeError, ValueError):
                pass
    return 0.0


def _short_baseline_label(name: str) -> str:
    c = re.sub(r"\s*\([^)]*\)", "", _clean(name)).strip()
    return {"XTTS-v2 Multilingual": "XTTS-v2", "IndicConformer-600M": "IndicConf-600M"}.get(c, c)


def _log_map(val: float, lo: float, hi: float, x0: float, x1: float) -> float:
    cl = max(lo, min(hi, float(val)))
    return x0 + ((math.log10(cl) - math.log10(lo)) / max(1e-9, math.log10(hi) - math.log10(lo))) * (x1 - x0)


def _txt(x: float, y: float, text: str, *, size: float = 10.5, fill: str = THEME["ink"], weight: int | str | None = None, anchor: str | None = None, family: str = FONT_SANS, letter_spacing: float | None = None, opacity: float | None = None, rotate: float | None = None) -> str:
    rot = f' transform="rotate({rotate:g} {x:.1f} {y:.1f})"' if rotate is not None else ""
    anc, wt = (f' text-anchor="{anchor}"' if anchor else ""), (f' font-weight="{weight}"' if weight is not None else "")
    ls, op = (f' letter-spacing="{letter_spacing:g}"' if letter_spacing is not None else ""), (f' opacity="{opacity:.2f}"' if opacity is not None else "")
    return f'  <text x="{x:.1f}" y="{y:.1f}"{rot}{anc} font-family="{family}" font-size="{size:g}"{wt}{ls}{op} fill="{fill}">{_esc(text)}</text>'


def _rect(x: float, y: float, w: float, h: float, fill: str, *, rx: float = 0.0, stroke: str | None = None, sw: float = 1.0, opacity: float | None = None) -> str:
    rx_s, st = (f' rx="{rx:g}"' if rx > 0 else ""), (f' stroke="{stroke}" stroke-width="{sw:g}"' if stroke else "")
    op = f' opacity="{opacity:.2f}"' if opacity is not None else ""
    return f'  <rect x="{x:.1f}" y="{y:.1f}" width="{max(0.5, float(w)):.1f}" height="{max(0.5, float(h)):.1f}"{rx_s} fill="{fill}"{st}{op}/>'


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, *, w: float = 1.0, dash: str | None = None, opacity: float | None = None, linecap: str | None = None) -> str:
    da, op, lc = (f' stroke-dasharray="{dash}"' if dash else ""), (f' opacity="{opacity:.2f}"' if opacity is not None else ""), (f' stroke-linecap="{linecap}"' if linecap else "")
    return f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w:g}"{da}{op}{lc}/>'


def _polyline(pts: list[tuple[float, float]], stroke: str, *, w: float = 2.0, dash: str | None = None, opacity: float | None = None) -> str:
    da, op = (f' stroke-dasharray="{dash}"' if dash else ""), (f' opacity="{opacity:.2f}"' if opacity is not None else "")
    return f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{stroke}" stroke-width="{w:g}" stroke-linejoin="round" stroke-linecap="round"{da}{op}/>'


def _circle(cx: float, cy: float, r: float, fill: str, *, stroke: str | None = None, sw: float = 1.0, opacity: float | None = None) -> str:
    st, op = (f' stroke="{stroke}" stroke-width="{sw:g}"' if stroke else ""), (f' opacity="{opacity:.2f}"' if opacity is not None else "")
    return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max(0.5, r):.1f}" fill="{fill}"{st}{op}/>'


def _diamond(cx: float, cy: float, r: float, fill: str, *, stroke: str | None = None, sw: float = 1.0) -> str:
    pts = f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
    return f'  <polygon points="{pts}" fill="{fill}"{f" stroke=\"{stroke}\" stroke-width=\"{sw:g}\"" if stroke else ""}/>'


def _cross_mark(cx: float, cy: float, r: float, stroke: str, *, sw: float = 1.8, opacity: float = 0.9) -> list[str]:
    return [_line(cx - r, cy - r, cx + r, cy + r, stroke, w=sw, opacity=opacity, linecap="round"), _line(cx - r, cy + r, cx + r, cy - r, stroke, w=sw, opacity=opacity, linecap="round")]


def _pill(x: float, y: float, w: float, h: float, text: str, *, fg: str, bg: str, border: str, size: float = 8.8, bg_opacity: float = 0.18, dot_color: str | None = None) -> list[str]:
    out = [_rect(x, y, w, h, THEME["subcard"], rx=h / 2.0, opacity=0.96), _rect(x, y, w, h, bg, rx=h / 2.0, opacity=bg_opacity), _rect(x, y, w, h, "none", rx=h / 2.0, stroke=border, sw=0.95, opacity=0.80)]
    tx = x + w / 2.0
    if dot_color:
        out.extend([_circle(x + 12.0, y + h / 2.0, 4.4, dot_color, opacity=0.22), _circle(x + 12.0, y + h / 2.0, 2.4, dot_color)])
        tx += 4.5
    out.append(_txt(tx, y + h * 0.68, text, size=size, fill=fg, weight=700, anchor="middle", family=FONT_MONO))
    return out


def _draw_panel_hdr(lines: list[str], x: float, y: float, w: float, h: float, *, accent: str, title: str, sub: str, badge_x: float, badge_w: float, badge_txt: str, b_fg: str, b_bg: str, b_bd: str) -> None:
    lines.extend([
        _rect(x, y, w, h, THEME["panel"], rx=12.0, stroke=THEME["border_mid"], sw=1.1, opacity=0.95),
        _line(x + 12.0, y + 1.0, x + w - 12.0, y + 1.0, "#FFFFFF", w=0.75, opacity=0.09),
        _rect(x + 16.0, y, min(104.0, w * 0.24), 3.0, accent, rx=1.5, opacity=0.96),
        _txt(x + 16.0, y + 22.0, title, size=12.0, weight=800),
        *_pill(badge_x, y + 9.0, badge_w, 19.0, badge_txt, fg=b_fg, bg=b_bg, border=b_bd, size=7.9),
        _txt(x + 16.0, y + 36.5, sub, size=8.4, fill=THEME["muted"], family=FONT_MONO),
    ])


def _load_pareto_atlas_context(telemetry: dict[str, Any] | None, repo_root: Path) -> dict[str, Any]:
    tel, tdir = (telemetry if isinstance(telemetry, dict) else {}), repo_root / "results" / "telemetry"
    stat_audit = tel.get("statistical_audit") or _read_json(tdir / "statistical_audit_v1.json")
    interp_deep = tel.get("interp_deep") or _read_json(tdir / "interp_deep_v1.json")
    ear_v1, read_v1 = tel.get("ear_v1") or _read_json(tdir / "ear_v1.json"), tel.get("read_v1") or _read_json(tdir / "read_v1.json")
    voice_v2, sense_v2 = tel.get("voice_v2") or _read_json(tdir / "voice_v2.json"), tel.get("sense_v2") or _read_json(tdir / "sense_v2.json")
    voice_reeval = (voice_v2.get("untruncated_reeval") if isinstance(voice_v2, dict) else None) or _read_json(tdir / "voice_v2_reeval.json") or {}
    manifest = _read_json(repo_root / "web" / "models" / "manifest.v2.json")
    ar_rows = tel.get("autoresearch_rows") or _read_tsv(repo_root / "autoresearch" / "results.tsv")
    ar_by_id = {str(r.get("exp_id") or "").strip(): r for r in ar_rows if isinstance(r, dict)}

    audit_models = (interp_deep.get("onnx_graph_and_weight_audit") or {}).get("models") or {}
    first_anat = next(((m or {}).get("anatomy") or {} for m in audit_models.values() if isinstance(m, dict) and isinstance(m.get("anatomy"), dict)), {})
    cap_bytes = _i(manifest.get("max_file_bytes"), _i(first_anat.get("max_edge_bytes"), 0))
    cap_mb = cap_bytes / 1e6 if cap_bytes > 0 else 0.0

    cme = stat_audit.get("cross_modal_edge_pareto") or {}
    plat_fp, shipped_map, pub_refs = cme.get("combined_platform_footprint") or {}, cme.get("shipped_modalities") or {}, cme.get("published_references") or {}
    pd = interp_deep.get("pareto_dominance") or {}
    pd_tot = pd.get("cross_family_totals") or {}

    read_sh, v_untrunc, ear_sh, sense_sh = shipped_map.get("read_v2_0") or {}, voice_reeval.get("bangla_asr_untruncated") or {}, shipped_map.get("ear_v1_2") or {}, shipped_map.get("sense_v2") or {}
    v_lite_sh, v_pro_sh = shipped_map.get("voice_v2_lite") or {}, shipped_map.get("voice_v2_pro") or {}
    ear_b8, ear_si, sense_exp = ear_v1.get("benchmarks_streaming_int8_beam8") or {}, ear_v1.get("benchmarks_streaming_int8") or {}, sense_v2.get("onnx_export") or {}
    ear_rtf = _pick_float(ear_v1.get("cpu_1t_rtf"), ear_sh.get("cpu_1t_inv_rtf"))
    ear_rev, read_rev = str(ear_v1.get("revision") or "v1.3"), str(read_v1.get("revision") or "v2.1")

    shobdo_points = [
        {"id": "read_v2", "label": f"Read {read_rev}", "size_mb": _pick_float((read_v1.get("onnx_export") or {}).get("total_mb"), (read_sh.get("onnx_storage") or {}).get("total_mb")), "error_pct": _pick_float(((read_v1.get("benchmarks_int8") or {}).get("printed_multifont") or {}).get("cer_pct"), (read_sh.get("primary_metric") or {}).get("value")), "speed_str": f"{_pick_float(read_v1.get('cpu_1t_page_10lines_total_ms'), read_sh.get('cpu_1t_page_10lines_ms')):.0f}ms/pg", "color": THEME["read_hi"]},
        {"id": "voice_lite", "label": "Voice Lite", "size_mb": _pick_float(((voice_v2.get("lite_v2") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), (v_lite_sh.get("onnx_storage") or {}).get("total_mb")), "error_pct": _pick_float(((v_untrunc.get("lite_v2_safe_int8") or {}).get("overall") or {}).get("per_pct"), (v_lite_sh.get("primary_metric") or {}).get("value")), "speed_str": f"{_pick_float(((voice_v2.get('lite_v2') or {}).get('eval') or {}).get('cpu_1t_rtf'), v_lite_sh.get('cpu_1t_speed_x_realtime')):.0f}x RT", "color": THEME["rose_hi"]},
        {"id": "voice_pro", "label": "Voice Pro", "size_mb": _pick_float(((voice_v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), (v_pro_sh.get("onnx_storage") or {}).get("total_mb")), "error_pct": _pick_float(((v_untrunc.get("pro_a_safe_int8") or {}).get("overall") or {}).get("per_pct"), (v_pro_sh.get("primary_metric") or {}).get("value")), "speed_str": f"{_pick_float(((voice_v2.get('pro_a_sf_plus') or {}).get('eval') or {}).get('cpu_1t_rtf'), v_pro_sh.get('cpu_1t_speed_x_realtime')):.0f}x RT", "color": THEME["voice_hi"]},
        {"id": "ear_v13", "label": f"Ear {ear_rev}", "size_mb": _pick_float((ear_v1.get("onnx_export") or {}).get("size_mb"), (ear_sh.get("onnx_storage") or {}).get("total_mb")), "error_pct": _pick_float((ear_b8.get("subakko_bd_test") or {}).get("cer_pct"), (ear_si.get("subakko_bd_test") or {}).get("beam8_cer_pct"), (ear_sh.get("primary_metric") or {}).get("value")), "speed_str": f"{(1.0 / ear_rtf) if ear_rtf > 0 else _pick_float(ear_sh.get('cpu_1t_speed_x_realtime')):.0f}x RT", "color": THEME["ear_hi"]},
        {"id": "sense_v2", "label": "Sense v2", "size_mb": _pick_float(sense_exp.get("total_mb"), (sense_sh.get("onnx_storage") or {}).get("total_mb")), "max_shard_mb": _pick_float(max(_f(sense_exp.get("encoder_mb")), _f(sense_exp.get("decoder_mb"))) or None, (sense_sh.get("onnx_storage") or {}).get("max_shard_mb")), "error_pct": _pick_float((((sense_v2.get("advanced_ablations") or {}).get("beam_search_eval") or {}).get("vashantor_dialect_bn_beam4") or {}).get("cer_pct"), (sense_sh.get("primary_metric") or {}).get("value")), "speed_str": f"{_pick_float(sense_exp.get('cpu_1t_tokens_per_sec'), sense_sh.get('cpu_1t_tokens_per_sec')):.0f} t/s", "color": THEME["sense_hi"]},
    ]

    baseline_points, seen_base, pd_by_mod = [], set(), pd.get("by_modality") or {}
    bt5_ref = pub_refs.get("banglat5_247m") or {}
    tess_live, tess_stat = (read_v1.get("tesseract_ben_baseline") or {}).get("printed_multifont") or {}, ((pub_refs.get("tesseract_5_ben") or {}).get("splits") or {}).get("printed_multifont") or {}
    for mod_key in ("read", "voice", "ear", "sense"):
        for bucket in ("pareto_frontier", "dominated_models"):
            for it in (pd_by_mod.get(mod_key) or {}).get(bucket) or []:
                if not isinstance(it, dict) or it.get("is_shobdo", False):
                    continue
                short = _short_baseline_label(str(it.get("name") or ""))
                if not short or short in seen_base:
                    continue
                seen_base.add(short)
                sz, err = _pick_float(it.get("size_mb")), _pick_float(it.get("error_pct"))
                if "Tesseract" in short:
                    err = _pick_float(tess_live.get("cer_pct"), tess_stat.get("cer_pct"), err)
                elif "BanglaT5" in short:
                    sz, err = _pick_float(bt5_ref.get("size_mb"), sz), _pick_float(bt5_ref.get("mean_cer_pct"), err)
                baseline_points.append({"label": short, "size_mb": sz, "error_pct": err, "pareto_optimal": bool(it.get("pareto_optimal", False))})

    ts_root = interp_deep.get("thread_scaling") or {}
    ts_mods, ts_threads = ts_root.get("modalities") or {}, [_i(t, 1) for t in (ts_root.get("threads_requested") or [1, 2, 4])]
    thread_series, rec_1t_count = [], 0
    for key, label, color in (("read_v2", f"Read {read_rev}", THEME["read_hi"]), ("sense_v2", "Sense v2", THEME["sense_hi"]), ("voice_v2_pro", "Voice Pro", THEME["voice_hi"]), ("voice_v2_lite", "Voice Lite", THEME["rose_hi"]), ("ear_v12_fc22", f"Ear {ear_rev}", THEME["ear_hi"])):
        mobj = ts_mods.get(key) or {}
        scaling, meas = mobj.get("scaling") or {}, mobj.get("measurements") or {}
        per_t = scaling.get("per_thread") or {}
        if _i(scaling.get("recommended_edge_threads"), 0) == 1:
            rec_1t_count += 1
        pts_t = [{
            "threads": t, "latency_ms": _pick_float((per_t.get(str(t)) or {}).get("latency_ms"), (meas.get(str(t)) or {}).get("mean_latency_ms"), (meas.get(str(t)) or {}).get("mean_chunk_320ms_ms"), (meas.get(str(t)) or {}).get("mean_page_10lines_ms")),
            "speedup": _pick_float((per_t.get(str(t)) or {}).get("speedup"), 1.0 if t == 1 else 0.0),
            "rt_x": _pick_float((meas.get(str(t)) or {}).get("realtime_factor_x")), "rtf": _pick_float((meas.get(str(t)) or {}).get("rtf"), (meas.get(str(t)) or {}).get("streaming_rtf")),
        } for t in ts_threads]
        thread_series.append({"key": key, "label": label, "color": color, "points": pts_t})

    r001, r005, r006 = ar_by_id.get("EXP-SENSE-001") or {}, ar_by_id.get("EXP-SENSE-005") or {}, ar_by_id.get("EXP-SENSE-006") or {}
    sec001, sec005, sec006 = str(r001.get("secondary_summary") or ""), str(r005.get("secondary_summary") or ""), str(r006.get("secondary_summary") or "")
    s1_b, s1_nm = sense_v2.get("benchmarks") or {}, sense_v2.get("new_modes_v2_benchmarks") or {}
    loop2_001, loop2_005, loop2_006 = _pick_float(sense_v2.get("loop2_region_id_acc_pct"), _parse_kv_float(sec001, "loop2_reg")), _pick_float(_parse_kv_float(sec005, "loop2")), _pick_float(_parse_kv_float(sec006, "loop2"))
    aux_tasks = [
        {"label": "<g2p>", "sub": "Phonemizer CER", "v001": _pick_float((s1_nm.get("<g2p>") or {}).get("cer_pct")), "v005": _pick_float(_parse_kv_float(sec005, "g2p")), "v006": _pick_float(_parse_kv_float(sec006, "g2p"))},
        {"label": "<register>", "sub": "Sadhu/Chalit CER", "v001": _pick_float((s1_nm.get("<register>") or {}).get("cer_pct")), "v005": _pick_float(_parse_kv_float(sec005, "register_cer")), "v006": _pick_float(_parse_kv_float(sec006, "register"))},
        {"label": "<roman>", "sub": "Romanize CER", "v001": _pick_float((s1_nm.get("<roman>") or {}).get("cer_pct")), "v005": _pick_float(_parse_kv_float(sec005, "roman")), "v006": _pick_float(_parse_kv_float(sec006, "roman"))},
    ]
    core_tasks = [
        {"label": "<punct>", "sub": "Punctuation CER", "v001": _pick_float((s1_nm.get("<punct>") or {}).get("cer_pct"), _parse_kv_float(sec001, "punct_cer")), "v005": _pick_float(_parse_kv_float(sec005, "punct")), "v006": _pick_float(_parse_kv_float(sec006, "punct"))},
        {"label": "asr_fix", "sub": "<fix> Repair CER", "v001": _pick_float((s1_b.get("asr_fix") or {}).get("cer_pct"), _parse_kv_float(sec001, "fix_cer")), "v005": _pick_float(_parse_kv_float(sec005, "asr_fix")), "v006": _pick_float(_parse_kv_float(sec006, "asr_fix"))},
        {"label": "code_mix", "sub": "<mix> BN+EN CER", "v001": _pick_float((s1_b.get("code_mix") or {}).get("cer_pct")), "v005": _pick_float(_parse_kv_float(sec005, "code_mix")), "v006": _pick_float(_parse_kv_float(sec006, "code_mix"))},
        {"label": "BanglaTLit", "sub": "<bn> Sent CER", "v001": _pick_float((s1_b.get("banglatlit_bn") or {}).get("cer_pct")), "v005": _pick_float(_parse_kv_float(sec005, "banglatlit")), "v006": _pick_float(_parse_kv_float(sec006, "banglatlit"))},
    ]
    aksh_001, aksh_005, aksh_006 = _pick_float((s1_b.get("aksharantar_bn") or {}).get("cer_pct")), _pick_float(_parse_kv_float(sec005, "aksharantar")), _pick_float(_parse_kv_float(sec006, "aksharantar"))
    sense_006_records = sum(1 for ok in [loop2_006 > max(loop2_001, loop2_005), aksh_006 < min(aksh_001, aksh_005) if aksh_006 > 0 else False, *[t["v006"] < min(t["v001"], t["v005"]) for t in aux_tasks + core_tasks]] if ok)

    return {
        "cap_mb": cap_mb, "total_experiments": len(ar_rows) if ar_rows else _i((stat_audit.get("autoresearch_trajectory") or {}).get("total_experiments"), 0),
        "bundle_mb": _pick_float(plat_fp.get("four_modality_default_lite_mb")),
        "max_shard_mb": _pick_float(plat_fp.get("max_shipped_shard_mb"), ((interp_deep.get("onnx_graph_and_weight_audit") or {}).get("gates") or {}).get("max_file_mb")),
        "shobdo_on_frontier": _i(pd_tot.get("shobdo_on_frontier"), 0), "shobdo_total": _i(pd_tot.get("shobdo_total"), 0),
        "baselines_dom": _i(pd_tot.get("baselines_dominated_by_shobdo"), 0), "baselines_total": _i(pd_tot.get("baselines_total"), 0),
        "shobdo_points": shobdo_points, "baseline_points": baseline_points, "thread_series": thread_series, "ts_threads": ts_threads, "rec_1t_count": rec_1t_count,
        "sense_tradeoff": {
            "status_001": str(r001.get("status") or "KEEP"), "status_005": str(r005.get("status") or "DISCARD"), "status_006": str(r006.get("status") or "DISCARD"),
            "vash_001": _pick_float((s1_b.get("vashantor_dialect_bn") or {}).get("cer_pct"), r001.get("primary_val")), "vash_005": _pick_float(r005.get("primary_val")), "vash_006": _pick_float(r006.get("primary_val")),
            "vash_b4_001": _pick_float((((sense_v2.get("advanced_ablations") or {}).get("beam_search_eval") or {}).get("vashantor_dialect_bn_beam4") or {}).get("cer_pct")), "vash_b4_006": _pick_float(_parse_kv_float(sec006, "beam4")),
            "vash_bleu_006": _pick_float(_parse_kv_float(sec006, "vash_bleu")), "gloss_001": _pick_float((s1_b.get("vashantor_dialect_bn") or {}).get("english_gloss_chrf2")), "gloss_006": _pick_float(_parse_kv_float(sec006, "gloss_chrf2")),
            "en_pres_001": _pick_float((s1_b.get("code_mix") or {}).get("english_preservation_pct")), "en_pres_006": _pick_float(_parse_kv_float(sec006, "en_pres")),
            "loop2_001": loop2_001, "loop2_005": loop2_005, "loop2_006": loop2_006, "aksh_001": aksh_001, "aksh_006": aksh_006,
            "aux_tasks": aux_tasks, "core_tasks": core_tasks, "records_count": sense_006_records,
        },
    }


def _grad_lin(gid: str, stops: list[tuple[str, str, float | None]], *, y1: str = "0%", x2: str = "100%", y2: str = "0%") -> str:
    s = "".join(f'<stop offset="{o}" stop-color="{c}"' + (f' stop-opacity="{op:g}"' if op is not None else "") + "/>" for o, c, op in stops)
    return f'    <linearGradient id="{gid}" x1="0%" y1="{y1}" x2="{x2}" y2="{y2}">{s}</linearGradient>'


def _grad_rad(gid: str, col: str, op: float) -> str:
    return f'    <radialGradient id="{gid}" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="{col}" stop-opacity="{op:g}"/><stop offset="100%" stop-color="{col}" stop-opacity="0"/></radialGradient>'


def _draw_task_cluster_zone(lines: list[str], zx: float, zw: float, zy0: float, zh: float, title: str, title_col: str, tasks: list[dict[str, Any]], gx0: float, y_max: float, y_ticks: tuple[int, ...], bar_w: float, bar_gap: float, pill_w: float, delta_fmt: str, show_sub: bool) -> None:
    gx1, gy0, gy1 = zx + zw - 12.0, zy0 + (49.0 if show_sub else 47.0), zy0 + 152.0
    lines.extend([_rect(zx, zy0, zw, zh, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9), _txt(zx + 12.0, zy0 + 15.5, title, size=8.2, fill=title_col, weight=800, family=FONT_MONO)])
    for tv in y_ticks:
        gy = gy1 - (tv / y_max) * (gy1 - gy0)
        lines.extend([_line(gx0, gy, gx1, gy, THEME["grid"], w=0.75, opacity=0.7), _txt(gx0 - 5.0, gy + 2.8, f"{tv}%", size=7.2, fill=THEME["dim"], anchor="end", family=FONT_MONO)])
    slot_w = (gx1 - gx0) / max(1, len(tasks))
    for idx, task in enumerate(tasks):
        cx = gx0 + (idx + 0.5) * slot_w
        gx = cx - (3 * bar_w + 2 * bar_gap) / 2.0
        lines.extend(_pill(cx - pill_w / 2.0, zy0 + 21.5, pill_w, 16.0, f"{format(task['v006'] - task['v001'], delta_fmt)} pp", fg=THEME["sense_soft"], bg=THEME["sense"], border=THEME["sense_hi"], size=7.4 if show_sub else 7.2, bg_opacity=0.22))
        prev_ly: float | None = None
        for bi, (v, fg_u, lc, vtxt) in enumerate(((task["v001"], "url(#paBar001)", THEME["read_soft"], f"{task['v001']:.1f}"), (task["v005"], "url(#paBar005)", THEME["muted"], f"{task['v005']:.1f}"), (task["v006"], "url(#paBar006)", THEME["sense_soft"], f"{task['v006']:.2f}{'%' if show_sub else ''}"))):
            bx, bh = gx + bi * (bar_w + bar_gap), max(3.0, (min(y_max, v) / y_max) * (gy1 - gy0))
            by = gy1 - bh
            ly = by - 11.5 if (show_sub and prev_ly is not None and abs((by - 3.5) - prev_ly) < 7.5 and bi == 1) else by - 3.5
            prev_ly = ly
            lines.extend([_rect(bx, by, bar_w, bh, fg_u, rx=2.8 if show_sub else 2.6), _txt(bx + bar_w / 2.0, ly, vtxt, size=(6.9 if bi < 2 else 7.4) if show_sub else (6.6 if bi < 2 else 7.1), fill=lc, weight=700 if bi == 2 else 600, anchor="middle", family=FONT_MONO)])
        lines.extend([_txt(cx, gy1 + 13.0, task["label"], size=8.4 if show_sub else 8.0, weight=700, anchor="middle", family=FONT_MONO), _txt(cx, gy1 + 24.0, task["sub"] if show_sub else f"006: {task['v006']:.2f}%", size=7.1, fill=THEME["muted"] if show_sub else THEME["sense_soft"], anchor="middle", family=None if show_sub else FONT_MONO)])


def render_pareto_and_multimodal_frontier_svg(ctx: dict[str, Any]) -> str:
    w, h, cap_mb = 1200, 680, _f(ctx.get("cap_mb"))
    sense_bundle_mb = _f(next((p["size_mb"] for p in ctx["shobdo_points"] if p["id"] == "sense_v2"), 0.0))
    total_exp, bundle_mb, max_shard_mb = _i(ctx.get("total_experiments"), 0), _f(ctx.get("bundle_mb"), 0.0), _f(ctx.get("max_shard_mb"), 0.0)
    shobdo_on_f, shobdo_tot, base_dom, base_tot = _i(ctx.get("shobdo_on_frontier"), 0), _i(ctx.get("shobdo_total"), 0), _i(ctx.get("baselines_dom"), 0), _i(ctx.get("baselines_total"), 0)
    rec_1t_cnt, ts_series, ts_threads, st = _i(ctx.get("rec_1t_count"), 0), ctx["thread_series"], ctx["ts_threads"], ctx["sense_tradeoff"]
    s6_rec = _i(st.get("records_count"), 0)

    aria = f"Shobdo v1.0.0 3-Objective Edge Pareto Frontier ({shobdo_on_f}/{shobdo_tot} on frontier), 1T/2T/4T CPU Thread Scaling ({rec_1t_cnt}/{len(ts_series)} optimal at 1T), and Sense Multi-Task Pareto Trade-Off across EXP-SENSE-001, EXP-SENSE-005, and EXP-SENSE-006"
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{_esc(aria)}">', "  <defs>",
        _grad_lin("paBg", [("0%", THEME["bg0"], None), ("52%", THEME["bg1"], None), ("100%", THEME["bg2"], None)], y2="100%"),
        _grad_lin("paFrame", [("0%", "#334155", 0.92), ("50%", "#1E293B", 0.72), ("100%", "#06B6D4", 0.46)], y2="100%"),
        f'    <pattern id="paGrid" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M 40 0 L 0 0 0 40" fill="none" stroke="{THEME["grid"]}" stroke-width="0.7" opacity="0.44"/><circle cx="0" cy="0" r="0.95" fill="#334155" opacity="0.50"/></pattern>',
        _grad_rad("paOrbCy", "#06B6D4", 0.15), _grad_rad("paOrbVi", "#8B5CF6", 0.14), _grad_rad("paOrbEm", "#10B981", 0.14),
        _grad_lin("paEdgeZone", [("0%", "#10B981", 0.14), ("100%", "#06B6D4", 0.04)], x2="0%", y2="100%"),
        _grad_lin("paSweetZone", [("0%", "#10B981", 0.18), ("100%", "#10B981", 0.03)], x2="0%", y2="100%"),
        _grad_lin("paBar001", [("0%", "#2563EB", None), ("100%", "#60A5FA", None)], y1="100%", x2="0%"),
        _grad_lin("paBar005", [("0%", "#334155", None), ("100%", "#64748B", None)], y1="100%", x2="0%"),
        _grad_lin("paBar006", [("0%", "#059669", None), ("100%", "#34D399", None)], y1="100%", x2="0%"),
        _grad_lin("paBarWarn", [("0%", "#D97706", None), ("100%", "#FBBF24", None)], y1="100%", x2="0%"),
        "  </defs>",
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#paBg)"/><rect width="{w}" height="{h}" rx="16" fill="url(#paGrid)"/>',
        '  <circle cx="220" cy="180" r="240" fill="url(#paOrbCy)"/><circle cx="960" cy="190" r="235" fill="url(#paOrbVi)"/><circle cx="600" cy="560" r="280" fill="url(#paOrbEm)"/>',
        f'  <rect x="1.0" y="1.0" width="{w - 2}" height="{h - 2}" rx="15" fill="none" stroke="url(#paFrame)" stroke-width="1.5"/>',
        _txt(24.0, 31.0, "Shobdo v1.0.0: Edge Pareto Frontier, CPU Thread Scaling & Sense Multi-Task Trade-Off", size=17.5, weight=800),
        *_pill(1004.0, 13.5, 172.0, 21.0, f"{total_exp} EXP | 100% LIVE", fg=THEME["cyan_soft"], bg=THEME["cyan"], border=THEME["cyan_hi"], size=8.6, dot_color=THEME["cyan_hi"]),
        _txt(24.0, 47.0, f"3-objective edge dominance (<{cap_mb:.0f} MB shard cap), 1T/2T/4T ONNX Runtime thread scaling & EXP-SENSE-001 vs -005 vs -006 trade-offs", size=9.6, fill=THEME["muted"]),
    ]
    for idx, (lbl, fg, bg, bd) in enumerate((
        (f"Pareto Frontier: {shobdo_on_f}/{shobdo_tot} Shobdo ({base_dom}/{base_tot} Dom)", THEME["sense_soft"], THEME["sense"], THEME["sense_hi"]),
        (f"4-Mod Bundle: {bundle_mb:.2f} MB (Max {max_shard_mb:.2f} MB)", THEME["cyan_soft"], THEME["cyan"], THEME["cyan_hi"]),
        (f"1T Edge Sweet Spot: {rec_1t_cnt}/{len(ts_series)} Pipelines", THEME["violet_soft"], THEME["violet"], THEME["violet_hi"]),
        (f"EXP-SENSE-006: {s6_rec} Records ({st['status_006']} Gate)", THEME["ear_soft"], THEME["ear"], THEME["ear_hi"]),
    )):
        lines.extend(_pill(24.0 + idx * 291.0, 56.0, 279.0, 22.0, lbl, fg=fg, bg=bg, border=bd, size=8.9, bg_opacity=0.17, dot_color=bd))

    # Panel A
    pa_x, pa_y, pa_w, pa_h = 24.0, 88.0, 594.0, 304.0
    _draw_panel_hdr(lines, pa_x, pa_y, pa_w, pa_h, accent=THEME["cyan_hi"], title="3-Objective Edge Pareto Frontier (Size vs Error vs 1T Speed)", sub=f"Log10 footprint (MB) vs held-out task Error % (lower-left ideal); all 4 shipped modalities <{cap_mb:.0f} MB/shard", badge_x=pa_x + pa_w - 134.0, badge_w=120.0, badge_txt=f"CAP < {cap_mb:.0f} MB/SHARD", b_fg=THEME["sense_soft"], b_bg=THEME["sense"], b_bd=THEME["sense_hi"])
    ax0, ax1, ay0, ay1, mb_lo, mb_hi, err_lo, err_hi = pa_x + 54.0, pa_x + pa_w - 18.0, pa_y + 50.0, pa_y + pa_h - 52.0, 4.5, 3200.0, 0.0, 45.0
    map_ax, map_ay = (lambda mb: _log_map(mb, mb_lo, mb_hi, ax0, ax1)), (lambda err: ay1 - (max(err_lo, min(err_hi, err)) - err_lo) / (err_hi - err_lo) * (ay1 - ay0))
    x_cap = map_ax(cap_mb)
    lines.extend([_rect(ax0, ay0, ax1 - ax0, ay1 - ay0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9), _rect(ax0 + 1.0, ay0 + 1.0, max(2.0, x_cap - ax0 - 1.0), ay1 - ay0 - 2.0, "url(#paEdgeZone)", rx=7.0)])
    for et in (0, 10, 20, 30, 40):
        gy = map_ay(float(et))
        lines.extend([_line(ax0, gy, ax1, gy, THEME["grid"], w=0.8, opacity=0.72), _txt(ax0 - 7.0, gy + 3.0, f"{et}%", size=8.2, fill=THEME["muted"], anchor="end", family=FONT_MONO)])
    for mb_t, mb_lbl in ((5.0, "5"), (10.0, "10"), (cap_mb, f"{cap_mb:.0f} MB"), (100.0, "100"), (500.0, "500"), (2000.0, "2 GB")):
        gx, is_cap = map_ax(mb_t), abs(mb_t - cap_mb) < 0.05
        if not is_cap:
            lines.append(_line(gx, ay0, gx, ay1, THEME["grid"], w=0.8, opacity=0.65))
        lines.append(_txt(gx, ay1 + 13.5, mb_lbl, size=8.3, fill=THEME["sense_hi"] if is_cap else THEME["muted"], weight=700 if is_cap else None, anchor="middle", family=FONT_MONO))
    lines.extend([
        _line(x_cap, ay0, x_cap, ay1, THEME["sense"], w=5.0, opacity=0.14), _line(x_cap, ay0, x_cap, ay1, THEME["sense_hi"], w=1.6, dash="5,3.5", opacity=0.92),
        *_pill(ax0 + 8.0, ay0 + 8.0, 134.0, 17.0, f"EDGE ZONE < {cap_mb:.0f} MB", fg=THEME["sense_soft"], bg=THEME["sense"], border=THEME["sense_hi"], size=7.6, bg_opacity=0.22),
        _txt((ax0 + ax1) / 2.0, ay1 + 27.0, "On-Disk Footprint (MB, Log Scale)", size=8.6, fill=THEME["silver"], weight=600, anchor="middle"),
        _txt(pa_x + 15.0, (ay0 + ay1) / 2.0, "Task Error % (lower better)", size=8.6, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90),
    ])
    sh_by_id = {p["id"]: p for p in ctx["shobdo_points"]}
    lines.append(_polyline([(map_ax(sh_by_id["read_v2"]["size_mb"]), map_ay(sh_by_id["read_v2"]["error_pct"])), (map_ax(sh_by_id["voice_pro"]["size_mb"]), map_ay(sh_by_id["voice_pro"]["error_pct"])), (map_ax(sh_by_id["ear_v13"]["size_mb"]), map_ay(sh_by_id["ear_v13"]["error_pct"])), (map_ax(sh_by_id["sense_v2"]["max_shard_mb"]), map_ay(sh_by_id["sense_v2"]["error_pct"]))], THEME["cyan_hi"], w=2.0, dash="4,3", opacity=0.72))

    base_layout = {
        "Tesseract 5 ben": (4.0, -56.0, "middle", True), "EasyOCR-bn": (10.0, -14.0, "start", True), "MMS-TTS-ben": (8.0, 21.0, "middle", True),
        "Whisper-tiny": (8.0, 3.0, "start", False), "Whisper-small": (-10.0, -12.0, "end", True), "BanglaT5-247M": (-14.0, -14.0, "end", True),
        "XTTS-v2": (-10.0, 21.0, "end", True), "mT5-base-580M": (-9.0, -5.0, "end", False), "IndicConf-600M": (16.0, -28.0, "end", True),
    }
    for bp in ctx["baseline_points"]:
        bx, by, is_opt = map_ax(bp["size_mb"]), map_ay(bp["error_pct"]), bp["pareto_optimal"]
        col = THEME["violet_hi"] if is_opt else THEME["slate_soft"]
        lines.extend([_diamond(bx, by, 5.2, THEME["subcard"], stroke=col, sw=1.5)] if is_opt else _cross_mark(bx, by, 3.8, col, sw=1.6, opacity=0.88))
        dx, dy, anc, leader = base_layout.get(bp["label"], (0.0, -12.0, "middle", True))
        lx, ly = bx + dx, by + dy
        if leader:
            lines.append(_line(bx, by, lx - (4.0 if anc == "end" else (-4.0 if anc == "start" else 0.0)), ly + (12.0 if dy < 0 else -9.0), THEME["slate"], w=0.75, opacity=0.65))
        lines.extend([_txt(lx, ly, bp["label"], size=7.5, fill=THEME["violet_soft"] if is_opt else THEME["silver"], weight=600, anchor=anc), _txt(lx, ly + 9.0, f"{bp['size_mb']:.0f}MB | {bp['error_pct']:.1f}%", size=6.8, fill=THEME["muted"], anchor=anc, family=FONT_MONO)])

    s_pt = sh_by_id["sense_v2"]
    sx_sh, sx_bu, sy = map_ax(s_pt["max_shard_mb"]), map_ax(s_pt["size_mb"]), map_ay(s_pt["error_pct"])
    s_lx, s_ly = sx_bu + 14.0, sy - 50.0
    lines.extend([
        _line(sx_sh, sy, sx_bu, sy, THEME["sense_hi"], w=1.5, dash="3,2", opacity=0.85), _diamond(sx_sh, sy, 5.4, THEME["sense_hi"], stroke=THEME["bg0"], sw=1.2),
        _circle(sx_bu, sy, 8.5, THEME["sense"], opacity=0.22), _circle(sx_bu, sy, 4.8, THEME["sense_hi"], stroke=THEME["bg0"], sw=1.2),
        _line(sx_bu, sy - 5.0, s_lx, s_ly + 12.0, THEME["sense_hi"], w=0.8, opacity=0.72),
        _txt(s_lx, s_ly, f"Sense v2 ({s_pt['max_shard_mb']:.0f}/{s_pt['size_mb']:.0f}MB)", size=7.8, fill=THEME["sense_soft"], weight=700, anchor="middle"),
        _txt(s_lx, s_ly + 9.2, f"{s_pt['error_pct']:.1f}% | {s_pt['speed_str']}", size=7.0, fill=THEME["sense_hi"], anchor="middle", family=FONT_MONO),
    ])
    for pid, (lx, ly, anc) in {"voice_lite": (ax0 + 10.0, map_ay(32.8), "start"), "read_v2": (ax0 + 10.0, map_ay(18.0), "start"), "ear_v13": (x_cap + 8.0, map_ay(11.6), "start"), "voice_pro": (x_cap + 8.0, map_ay(3.8), "start")}.items():
        pt = sh_by_id[pid]
        px, py, rad = map_ax(pt["size_mb"]), map_ay(pt["error_pct"]), 4.4 if pid == "voice_lite" else 5.2
        lines.extend([
            _circle(px, py, rad + 4.2, pt["color"], opacity=0.20), _circle(px, py, rad, pt["color"], stroke=THEME["bg0"], sw=1.2),
            _line(px, py, lx + 14.0 if ly < py - 24.0 else lx - 4.0, ly + 12.0 if ly < py - 24.0 else ly + 2.0, pt["color"], w=0.8, opacity=0.72),
            _txt(lx, ly, f"{pt['label']} ({pt['size_mb']:.1f}MB)", size=7.7, weight=700, anchor=anc),
            _txt(lx, ly + 9.2, f"{pt['error_pct']:.2f}% | {pt['speed_str']}", size=6.9, fill=pt["color"], anchor=anc, family=FONT_MONO),
        ])
    leg_a_y = pa_y + pa_h - 11.0
    lines.extend([
        _circle(pa_x + 22.0, leg_a_y - 3.2, 3.6, THEME["cyan_hi"]), _txt(pa_x + 30.0, leg_a_y, f"Shobdo Frontier ({shobdo_on_f}/{shobdo_tot})", size=7.8, fill=THEME["silver"], family=FONT_MONO),
        _diamond(pa_x + 178.0, leg_a_y - 3.2, 3.8, THEME["sense_hi"]), _txt(pa_x + 186.0, leg_a_y, f"Max Shard <{cap_mb:.0f}MB", size=7.8, fill=THEME["sense_soft"], family=FONT_MONO),
        *_cross_mark(pa_x + 304.0, leg_a_y - 3.2, 3.2, THEME["slate_soft"], sw=1.5), _txt(pa_x + 312.0, leg_a_y, f"Dominated Ref ({base_dom}/{base_tot})", size=7.8, fill=THEME["muted"], family=FONT_MONO),
        _diamond(pa_x + 458.0, leg_a_y - 3.2, 3.8, THEME["subcard"], stroke=THEME["violet_hi"], sw=1.3), _txt(pa_x + 466.0, leg_a_y, "Server Frontier Ref", size=7.8, fill=THEME["violet_soft"], family=FONT_MONO),
    ])

    # Panel B: CPU Thread Scaling
    pb_x, pb_y, pb_w, pb_h = 632.0, 88.0, 544.0, 304.0
    _draw_panel_hdr(lines, pb_x, pb_y, pb_w, pb_h, accent=THEME["violet_hi"], title="1T / 2T / 4T CPU Thread Scaling Curves (ONNX Runtime)", sub="Live latency (ms, log10) & RTF across 1, 2, 4 CPU threads (interp_deep_v1.json)", badge_x=pb_x + pb_w - 122.0, badge_w=108.0, badge_txt="1T SWEET SPOT", b_fg=THEME["violet_soft"], b_bg=THEME["violet"], b_bd=THEME["violet_hi"])
    bx0, bx1, by0, by1 = pb_x + 54.0, pb_x + 312.0, pb_y + 50.0, pb_y + 236.0
    map_by = lambda ms: by1 - ((math.log10(max(8.0, min(1050.0, float(ms)))) - math.log10(8.0)) / (math.log10(1050.0) - math.log10(8.0))) * (by1 - by0)
    t_xs = {1: bx0 + 28.0, 2: (bx0 + bx1) / 2.0, 4: bx1 - 36.0}
    lines.extend([_rect(bx0, by0, bx1 - bx0, by1 - by0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9), _rect(t_xs[1] - 22.0, by0 + 1.0, 44.0, by1 - by0 - 2.0, "url(#paSweetZone)", rx=5.0)])
    for lt in (10.0, 30.0, 100.0, 300.0, 1000.0):
        gy = map_by(lt)
        lines.extend([_line(bx0, gy, bx1, gy, THEME["grid"], w=0.8, opacity=0.72), _txt(bx0 - 6.0, gy + 3.0, f"{lt:.0f}", size=8.0, fill=THEME["muted"], anchor="end", family=FONT_MONO)])
    for t in ts_threads:
        tx = t_xs.get(t, bx0)
        lines.extend([_line(tx, by0, tx, by1, THEME["sense"] if t == 1 else THEME["grid"], w=1.0 if t == 1 else 0.8, dash="3,3" if t == 1 else None, opacity=0.7), _txt(tx, by1 + 14.0, f"{t}T{' (Best)' if t == 1 else ''}", size=8.3, fill=THEME["sense_hi"] if t == 1 else THEME["muted"], weight=700 if t == 1 else None, anchor="middle", family=FONT_MONO)])
    lines.append(_txt(pb_x + 15.0, (by0 + by1) / 2.0, "Latency ms (log10, lower better)", size=8.3, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90))

    for ser in ts_series:
        pts_xy = [(t_xs[p["threads"]], map_by(p["latency_ms"])) for p in ser["points"]]
        lines.extend([_polyline(pts_xy, ser["color"], w=2.2, opacity=0.95), *(_circle(px, py, 3.6, ser["color"], stroke=THEME["bg0"], sw=1.1) for px, py in pts_xy), _txt(pts_xy[-1][0] + 6.5, pts_xy[-1][1] + 3.0, f"{ser['points'][-1]['latency_ms']:.0f}", size=7.4, fill=ser["color"], weight=700, family=FONT_MONO)])
    ear_ser = next((s for s in ts_series if s["key"] == "ear_v12_fc22"), None)
    if ear_ser and len(ear_ser["points"]) >= 2:
        e2 = ear_ser["points"][1]
        lines.append(_txt(t_xs[2] - 16.0, map_by(e2["latency_ms"]) - 14.0, f"Ear 2T: {e2['latency_ms']:.1f}ms ({e2['speedup']:.2f}x)", size=7.3, fill=THEME["ear_soft"], weight=700, anchor="middle", family=FONT_MONO))

    rc_x, rc_w, rc_y0, rc_h = pb_x + 322.0, pb_w - 336.0, pb_y + 50.0, 34.0
    for idx, ser in enumerate(ts_series):
        ry, (p1, p2, p4) = rc_y0 + idx * 38.0, (ser["points"][0], ser["points"][1], ser["points"][2])
        rt_tag = f"1T {p1['rt_x']:.1f}x RT" if p1["rt_x"] > 0 else (f"RTF {p1['rtf']:.3f}" if p1["rtf"] > 0 else f"1T {p1['latency_ms']:.0f}ms")
        lat_s = f"{p1['latency_ms']:.1f}ms" if p1["latency_ms"] < 50.0 else f"{p1['latency_ms']:.0f}ms"
        lines.extend([
            _rect(rc_x, ry, rc_w, rc_h, THEME["subcard"] if idx % 2 == 0 else THEME["subcard_alt"], rx=6.0, stroke=THEME["border_mid"], sw=0.8),
            _rect(rc_x, ry + 4.0, 3.2, rc_h - 8.0, ser["color"], rx=1.5), _txt(rc_x + 10.0, ry + 13.5, ser["label"], size=8.6, weight=700),
            _txt(rc_x + rc_w - 8.0, ry + 13.5, rt_tag, size=7.8, fill=ser["color"], weight=700, anchor="end", family=FONT_MONO),
            _txt(rc_x + 10.0, ry + 26.5, f"1T {lat_s} | 2T {p2['speedup']:.2f}x | 4T {p4['speedup']:.2f}x", size=7.3, fill=THEME["muted"], family=FONT_MONO),
        ])
    vl_ser, vp_ser = next((s for s in ts_series if s["key"] == "voice_v2_lite"), None), next((s for s in ts_series if s["key"] == "voice_v2_pro"), None)
    bi_y = pb_y + pb_h - 38.0
    lines.extend([
        _rect(pb_x + 14.0, bi_y, pb_w - 28.0, 26.0, THEME["subcard"], rx=6.5, stroke=THEME["border_hi"], sw=0.85),
        _txt(pb_x + pb_w / 2.0, bi_y + 16.2, f"Voice 1T sweet spot ({vl_ser['points'][0]['rt_x'] if vl_ser else 0.0:.1f}x Lite / {vp_ser['points'][0]['rt_x'] if vp_ser else 0.0:.1f}x Pro; Pro 2T {vp_ser['points'][1]['speedup'] if vp_ser else 0.0:.2f}x) | Only Ear 2T {ear_ser['points'][1]['speedup'] if ear_ser else 0.0:.2f}x before 4T stall", size=7.4, fill=THEME["silver"], anchor="middle", family=FONT_MONO),
    ])

    # Panel C: Sense Multi-Task Trade-Off
    pc_x, pc_y, pc_w, pc_h, vash_delta = 24.0, 404.0, 1152.0, 250.0, st["vash_006"] - st["vash_001"]
    lines.extend([
        _rect(pc_x, pc_y, pc_w, pc_h, THEME["panel"], rx=12.0, stroke=THEME["border_mid"], sw=1.1, opacity=0.95),
        _line(pc_x + 12.0, pc_y + 1.0, pc_x + pc_w - 12.0, pc_y + 1.0, "#FFFFFF", w=0.75, opacity=0.09),
        _rect(pc_x + 16.0, pc_y, min(104.0, pc_w * 0.24), 3.0, THEME["sense_hi"], rx=1.5, opacity=0.96),
        _txt(pc_x + 16.0, pc_y + 22.0, "Sense Multi-Task Pareto Trade-Off: EXP-SENSE-001 vs EXP-SENSE-005 vs EXP-SENSE-006", size=12.2, weight=800),
        *_pill(pc_x + 676.0, pc_y + 9.0, 152.0, 19.0, f"001: {st['status_001']} (SHIPPED)", fg=THEME["read_soft"], bg=THEME["read"], border=THEME["read_hi"], size=7.7, dot_color=THEME["read_hi"]),
        *_pill(pc_x + 836.0, pc_y + 9.0, 144.0, 19.0, f"005: T4 {st['status_005']}", fg=THEME["silver"], bg=THEME["slate"], border=THEME["slate_hi"], size=7.7, dot_color=THEME["slate_soft"]),
        *_pill(pc_x + 988.0, pc_y + 9.0, 150.0, 19.0, f"006: L4 ({s6_rec} REC)", fg=THEME["sense_soft"], bg=THEME["sense"], border=THEME["sense_hi"], size=7.7, dot_color=THEME["sense_hi"]),
        _txt(pc_x + 16.0, pc_y + 36.5, f"Why Karpathy marked EXP-SENSE-006 {st['status_006']} on Primary Vashantor CER ({vash_delta:+.2f}pp) despite {s6_rec} all-time mode records ({sense_bundle_mb:.2f} MB Pure-INT8, 0 leakage)", size=8.4, fill=THEME["muted"], family=FONT_MONO),
    ])

    zy0, zh, c1_x, c1_w = pc_y + 46.0, 192.0, pc_x + 14.0, 212.0
    g1_y0, g1_y1, g1_max = zy0 + 54.0, zy0 + 146.0, 26.0
    lines.extend([_rect(c1_x, zy0, c1_w, zh, THEME["subcard"], rx=8.0, stroke=THEME["ear"], sw=1.0, opacity=0.95), _txt(c1_x + 10.0, zy0 + 15.5, "PRIMARY KARPATHY GATE", size=8.4, fill=THEME["ear_hi"], weight=800, family=FONT_MONO), *_pill(c1_x + 10.0, zy0 + 21.5, c1_w - 20.0, 17.0, f"006 vs 001: {vash_delta:+.2f} pp -> {st['status_006']}", fg=THEME["ear_soft"], bg=THEME["ear"], border=THEME["ear_hi"], size=7.6, bg_opacity=0.20)])
    for tv in (0, 10, 20):
        gy = g1_y1 - (tv / g1_max) * (g1_y1 - g1_y0)
        lines.extend([_line(c1_x + 30.0, gy, c1_x + c1_w - 12.0, gy, THEME["grid"], w=0.75, opacity=0.7), _txt(c1_x + 26.0, gy + 2.8, f"{tv}%", size=7.2, fill=THEME["dim"], anchor="end", family=FONT_MONO)])
    lines.append(_line(c1_x + 30.0, g1_y1 - (min(g1_max, st["vash_001"]) / g1_max) * (g1_y1 - g1_y0), c1_x + c1_w - 12.0, g1_y1 - (min(g1_max, st["vash_001"]) / g1_max) * (g1_y1 - g1_y0), THEME["read_hi"], w=1.0, dash="3,2.5", opacity=0.85))
    for i, (rtag, val, fill_g, lbl_c) in enumerate((("001", st["vash_001"], "url(#paBar001)", THEME["read_soft"]), ("005", st["vash_005"], "url(#paBar005)", THEME["silver"]), ("006", st["vash_006"], "url(#paBarWarn)", THEME["ear_soft"]))):
        bx, bh = c1_x + 42.0 + i * 52.0, max(3.0, (min(g1_max, val) / g1_max) * (g1_y1 - g1_y0))
        lines.extend([_rect(bx, g1_y1 - bh, 38.0, bh, fill_g, rx=3.5), _txt(bx + 19.0, g1_y1 - bh - 4.0, f"{val:.2f}%", size=7.8, fill=lbl_c, weight=700, anchor="middle", family=FONT_MONO), _txt(bx + 19.0, g1_y1 + 11.5, rtag, size=7.6, fill=THEME["muted"], weight=700, anchor="middle", family=FONT_MONO)])
    lines.extend([_txt(c1_x + c1_w / 2.0, zy0 + 170.5, "Vashantor Greedy CER (lower better)", size=7.6, fill=THEME["silver"], weight=600, anchor="middle"), _txt(c1_x + c1_w / 2.0, zy0 + 183.0, f"Beam-4: {st['vash_b4_001']:.2f}% vs {st['vash_b4_006']:.2f}% | BLEU {st['vash_bleu_006']:.2f}", size=7.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO)])

    c2_x, c2_w = c1_x + c1_w + 10.0, 352.0
    _draw_task_cluster_zone(lines, c2_x, c2_w, zy0, zh, "AUXILIARY MODE COLLAPSE-TO-RECORD (CER %, 0-125%)", THEME["sense_hi"], st["aux_tasks"], c2_x + 36.0, 136.0, (0, 40, 80, 120), 22.0, 4.0, 84.0, "+.1f", True)
    c3_x, c3_w = c2_x + c2_w + 10.0, 390.0
    _draw_task_cluster_zone(lines, c3_x, c3_w, zy0, zh, "CORE BENCHMARK RECORDS (CER %, 0-26% SCALE)", THEME["cyan_hi"], st["core_tasks"], c3_x + 34.0, 27.5, (0, 8, 16, 24), 19.0, 3.5, 70.0, "+.2f", False)

    c4_x, c4_w = c3_x + c3_w + 10.0, (pc_x + pc_w - 14.0) - (c3_x + c3_w + 10.0)
    lines.extend([
        _rect(c4_x, zy0, c4_w, zh, THEME["subcard"], rx=8.0, stroke=THEME["sense"], sw=0.95),
        _txt(c4_x + 10.0, zy0 + 15.5, "LOOP-2 ID & WINS", size=8.1, fill=THEME["sense_hi"], weight=800, family=FONT_MONO),
        *_pill(c4_x + 10.0, zy0 + 21.5, c4_w - 20.0, 16.0, f"Loop-2: {st['loop2_006']:.2f}% ({st['loop2_006'] - st['loop2_001']:+.2f})", fg=THEME["sense_soft"], bg=THEME["sense"], border=THEME["sense_hi"], size=7.0, bg_opacity=0.22),
    ])
    hb_x, hb_w = c4_x + 34.0, c4_w - 82.0
    for idx, (rtag, val, col) in enumerate((("001", st["loop2_001"], THEME["read_hi"]), ("005", st["loop2_005"], THEME["slate_soft"]), ("006", st["loop2_006"], THEME["sense_hi"]))):
        ry = zy0 + 47.0 + idx * 20.5
        lines.extend([_txt(c4_x + 10.0, ry + 8.5, rtag, size=7.5, fill=THEME["silver"], weight=700, family=FONT_MONO), _rect(hb_x, ry + 1.5, hb_w, 8.5, THEME["track"], rx=3.5), _rect(hb_x, ry + 1.5, max(0.08, min(1.0, (val - 80.0) / 10.0)) * hb_w, 8.5, col, rx=3.5), _txt(c4_x + c4_w - 8.0, ry + 8.8, f"{val:.2f}%", size=7.3, fill=col, weight=700, anchor="end", family=FONT_MONO)])
    lines.extend([_line(c4_x + 10.0, zy0 + 111.0, c4_x + c4_w - 10.0, zy0 + 111.0, THEME["border_mid"], w=0.85), _txt(c4_x + 10.0, zy0 + 124.0, "MORE 006 RECORDS:", size=7.3, fill=THEME["muted"], weight=700, family=FONT_MONO)])
    for idx, (ek, ev) in enumerate((("Aksharantar", f"{st['aksh_001']:.1f}->{st['aksh_006']:.2f}%"), ("Gloss chrF", f"{st['gloss_001']:.1f}->{st['gloss_006']:.2f}"), ("EN-Preserv", f"{st['en_pres_001']:.1f}->{st['en_pres_006']:.2f}%"))):
        ey = zy0 + 139.0 + idx * 17.5
        lines.extend([_txt(c4_x + 10.0, ey, ek, size=7.2, fill=THEME["silver"], weight=600), _txt(c4_x + c4_w - 8.0, ey, ev, size=7.1, fill=THEME["sense_soft"], weight=700, anchor="end", family=FONT_MONO)])

    lines.extend([
        _txt(24.0, 669.0, "Sources: statistical_audit_v1.json | interp_deep_v1.json | ear_v1.json | voice_v2.json | sense_v2.json | read_v1.json | autoresearch/results.tsv", size=8.1, fill=THEME["dim"], family=FONT_MONO),
        _txt(w - 24.0, 669.0, "Shobdo v1.0.0 | Pure-Stdlib Live Telemetry | Deterministic 1200x680 SVG", size=8.1, fill=THEME["dim"], anchor="end", family=FONT_MONO),
        "</svg>\n",
    ])
    rendered = "\n".join(lines)
    return rendered.replace("\u2014", " - ") if "\u2014" in rendered else rendered


def build_pareto_atlas_charts(telemetry: dict[str, Any] | None = None, repo_root: Path | None = None) -> dict[str, str]:
    root = repo_root if repo_root is not None else REPO_ROOT_DEFAULT
    return {"v2_pareto_and_multimodal_frontier.svg": render_pareto_and_multimodal_frontier_svg(_load_pareto_atlas_context(telemetry, root))}


def render_all_pareto_atlas_charts(telemetry: dict[str, Any] | None = None, out_dir: Path | None = None, *, repo_root: Path | None = None) -> list[Path]:
    root = repo_root if repo_root is not None else REPO_ROOT_DEFAULT
    dest_dir = out_dir if out_dir is not None else (root / "docs" / "charts")
    dest_dir.mkdir(parents=True, exist_ok=True)
    rendered = build_pareto_atlas_charts(telemetry, repo_root=root)
    written: list[Path] = []
    for n in PARETO_ATLAS_CHART_NAMES:
        dest = dest_dir / n
        dest.write_text(rendered[n], encoding="utf-8")
        written.append(dest)
    return written


def check_pareto_atlas_charts(telemetry: dict[str, Any] | None = None, out_dir: Path | None = None, *, repo_root: Path | None = None) -> list[str]:
    root = repo_root if repo_root is not None else REPO_ROOT_DEFAULT
    dest_dir, expected_map, drifts = (out_dir if out_dir is not None else (root / "docs" / "charts")), build_pareto_atlas_charts(telemetry, repo_root=root), []
    for n in PARETO_ATLAS_CHART_NAMES:
        dest = dest_dir / n
        if not dest.is_file():
            drifts.append(f"Missing Pareto atlas SVG: {dest}")
        elif dest.read_text(encoding="utf-8") != expected_map[n]:
            drifts.append(f"Drift detected in Pareto atlas SVG: {dest}")
    return drifts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Render or check Shobdo v1.0.0 v2_pareto_and_multimodal_frontier.svg")
    p.add_argument("--check", action="store_true")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT)
    args = p.parse_args(argv)
    out_dir = args.out_dir if args.out_dir is not None else (args.repo_root / "docs" / "charts")
    if args.check:
        drifts = check_pareto_atlas_charts(None, out_dir, repo_root=args.repo_root)
        for d in drifts:
            print(d, file=sys.stderr)
        if not drifts:
            print(json.dumps({"ok": True, "checked": [str(out_dir / n) for n in PARETO_ATLAS_CHART_NAMES]}))
        return 1 if drifts else 0
    written = render_all_pareto_atlas_charts(None, out_dir, repo_root=args.repo_root)
    print(json.dumps({"ok": True, "written": [str(p) for p in written]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["PARETO_ATLAS_CHART_NAMES", "build_pareto_atlas_charts", "check_pareto_atlas_charts", "render_all_pareto_atlas_charts", "render_pareto_and_multimodal_frontier_svg"]
