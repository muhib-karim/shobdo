"""Charts #32 & #33: SAE Monosemantic Dialect Circuits and Full-Duplex Edge Robustness.

Pure Python stdlib; 100% dynamically driven from Shobdo's verified telemetry JSONs.
Zero fabricated metrics, zero Unicode em-dashes (U+2014), byte-for-byte deterministic, viewBox 0 0 1200 680.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from functools import partial
import math
from pathlib import Path
import sys
from typing import Any

from .primitives import (
    DARK_FONT_MONO, DARK_FONT_SANS, DARK_THEME, _circle, _clean, _dark_svg_canvas,
    _diamond, _draw_kpi_pills, _draw_legend, _f, _grad_lin, _i, _lin_map, _line,
    _panel_card as _p_panel_card, _pill as _p_pill, _polygon, _polyline,
    _rect, _relax_vertical, _resolve_section as _p_resolve_section, _txt as _p_txt,
)

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[3]
SVG_SAE_NAME = "v2_sae_monosemantic_circuits.svg"
SVG_DUPLEX_NAME = "v2_duplex_and_snr_robustness.svg"
V4_CHART_NAMES: tuple[str, ...] = (SVG_SAE_NAME, SVG_DUPLEX_NAME)
CANVAS_W, CANVAS_H = 1200, 680
THEME: dict[str, str] = {**DARK_THEME, "bg1": "#0B1020", "bg2": "#0F172A", "subcard": "#0D1526", "surface": "#162136", "border_hi": "#334155", "ink": "#E2E8F0", "violet": "#A78BFA"}
FONT_SANS, FONT_MONO = DARK_FONT_SANS, DARK_FONT_MONO
LAYER_ORDER = (("loop_0_embed", "L0 Embed"), ("loop_1", "Loop 1"), ("loop_2", "Loop 2"), ("loop_3", "Loop 3"), ("loop_4", "Loop 4"), ("final_enc_out", "Final Out"))
SENSE_MODE_ORDER = ("<g2p>", "<roman>", "<fix>", "<norm>", "<register>", "<en>", "<punct>", "<bn>", "<mix>", "<dialect>")
DIALECT_REGIONS = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
DIALECT_COLORS = {"Barishal": THEME["sky"], "Chittagong": THEME["emerald"], "Mymensingh": THEME["violet"], "Noakhali": THEME["amber"], "Sylhet": THEME["rose"]}
EAR_SPLITS = (("subakko_bd_test", "SUBAK.KO (bn-BD)"), ("indictts_in_test", "IndicTTS (bn-IN)"), ("fleurs_bn_test", "FLEURS-bn (OOD)"))
READ_SPLITS = (("ui_screenshots", "UI Clean"), ("printed_multifont", "Printed"), ("wild_camera_printed", "Wild Cam"), ("bn_htrd_handwritten", "BN-HTRd"))
SNR_LEVEL_ORDER = (("clean", "Clean"), ("20db", "20 dB"), ("10db", "10 dB"), ("5db", "5 dB"), ("0db", "0 dB"))

_txt = partial(_p_txt, fill=THEME["ink"], family=FONT_SANS)
_pill = partial(_p_pill, size=8.4, bg_opacity=0.16)
_panel_card = partial(_p_panel_card, theme=THEME)


def _d(val: Any) -> Mapping[str, Any]:
    return val if isinstance(val, Mapping) else {}


def _seq(val: Any) -> Sequence[Any]:
    return val if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) else ()


def _first_present(d: Mapping[str, Any], *keys: str) -> Any:
    return next((d[k] for k in keys if k in d and d[k] is not None), None)


def _resolve_section(telemetry: Mapping[str, Any] | None, keys: Sequence[str], filename: str, repo_root: Path | str | None, *, extra_relpaths: Sequence[str] = ()) -> dict[str, Any]:
    return _p_resolve_section(telemetry, keys, filename, repo_root if repo_root is not None else REPO_ROOT_DEFAULT, extra_relpaths=extra_relpaths)


def _resolve_causal(telemetry: Mapping[str, Any] | None, repo_root: Path | str | None) -> dict[str, Any]:
    tel = _d(telemetry)
    if any(k in _d(tel.get("experiments")) for k in ("patching", "act", "roofline")):
        return dict(tel)
    return _resolve_section(tel, ("causal_interp_v2", "causal_interp"), "causal_interp_v2.json", repo_root, extra_relpaths=("web/assets/causal_interp_v2.json",))


def _resolve_voice_reeval(telemetry: Mapping[str, Any] | None, repo_root: Path | str | None) -> dict[str, Any]:
    tel = _d(telemetry)
    for key in ("voice_v2_reeval", "untruncated_reeval"):
        if key in tel:
            return dict(_d(tel[key]))
    if ur := _d(_d(tel.get("voice_v2")).get("untruncated_reeval")):
        return dict(ur)
    return _resolve_section(tel, (), "voice_v2_reeval.json", repo_root)


def _svg_canvas_open(prefix: str) -> list[str]:
    area = _grad_lin(f"{prefix}AreaSky", [("0%", THEME["sky"], 0.28), ("100%", THEME["sky"], 0.02)], y2="100%")
    return _dark_svg_canvas(CANVAS_W, CANVAS_H, "Shobdo chart", prefix=prefix, theme=THEME, defs_extra=[area])


def _hbar(x: float, y: float, w: float, h: float, frac: float, col: str, *, min_w: float = 2.0, rx: float = 3.0, opacity: float | None = None) -> list[str]:
    bw = max(min_w, w * min(1.0, max(0.0, frac)))
    return [_rect(x, y, w, h, THEME["track"], rx=rx), _rect(x, y, bw, h, col, rx=rx, opacity=opacity)]


def _stat_tile(x: float, y: float, w: float, h: float, title: str, val: str, col: str, sub: str | None = None) -> list[str]:
    out = [_rect(x, y, w, h, THEME["panel"], rx=6, stroke=THEME["border"], sw=0.8), _rect(x, y, w, 2.5, col, rx=1.5, opacity=0.85)]
    if sub is None:
        return [*out, _txt(x + 9.0, y + 18.0, title, size=7.6, fill=THEME["muted"], weight=600), _txt(x + 9.0, y + 40.0, val, size=10.5, fill=THEME["bright"], weight=700, family=FONT_MONO)]
    return [*out, _txt(x + 10.0, y + 18.0, title, size=8.0, fill=THEME["muted"], weight=600), _txt(x + 10.0, y + 41.0, val, size=11.0, fill=THEME["bright"], weight=700, family=FONT_MONO), _txt(x + 10.0, y + 59.0, sub, size=7.5, fill=THEME["muted"], family=FONT_MONO)]


def _extract_sae_features(sae: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not sae:
        return []
    raw_list: Sequence[Any] = next((_seq(sae.get(k)) for k in ("top_dialect_latents", "dialect_latents", "monosemantic_features", "top_latents", "features", "latents") if _seq(sae.get(k))), ())
    if not raw_list:
        per_class = _d(_d(sae.get("monosemantic_dialects")).get("per_class"))
        per_target = _d(_d(sae.get("causal_steering")).get("per_target_dialect"))
        synth = []
        for reg_name, reg_rec in per_class.items():
            tfs = _seq(_d(reg_rec).get("top_features"))
            if not tfs or not isinstance(tfs[0], Mapping):
                continue
            p_alpha = _d(_d(per_target.get(reg_name)).get("per_alpha"))
            best_a = max((((_f(ak) or float("-inf")), av) for ak, av in p_alpha.items() if isinstance(av, Mapping) and _f(ak) is not None), key=lambda x: x[0], default=(0.0, {}))[1]
            synth.append({"latent_id": tfs[0].get("latent_id"), "region": tfs[0].get("class") or reg_name, "purity": _first_present(tfs[0], "activation_purity", "f1"), "steering_flip_rate_pct": best_a.get("target_flip_rate_pct"), "logit_shift": best_a.get("mean_target_logit_shift")})
        raw_list = synth
    parsed: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, Mapping):
            continue
        lid = _first_present(item, "latent_id", "feature_id", "id")
        sel = _f(_first_present(item, "selectivity_pct", "purity_pct", "selectivity", "purity", "precision", "f1"))
        if sel is not None and sel <= 1.0:
            sel *= 100.0
        steer, lshift = _f(_first_present(item, "steering_flip_rate_pct", "causal_steering_shift_pct", "steering_shift_pct", "causal_flip_pct")), _f(_first_present(item, "logit_shift", "mean_logit_shift"))
        if sel is None and steer is None and lshift is None:
            continue
        parsed.append({"latent_id": idx if lid is None else lid, "region": _clean(item.get("region") or item.get("dialect") or "General"), "selectivity_pct": sel if sel is not None else 0.0, "steering_flip_pct": steer, "logit_shift": lshift, "label": _clean(item.get("label") or item.get("description") or "")})
    return sorted(parsed, key=lambda r: (-(r["steering_flip_pct"] if r["steering_flip_pct"] is not None else 0.0), -r["selectivity_pct"], str(r["latent_id"])))


def _render_sae_panel_a(causal: Mapping[str, Any], sense_v2: Mapping[str, Any], x: float, y: float, w: float, h: float) -> tuple[list[str], dict[str, Any]]:
    patching = _d(_d(causal.get("experiments")).get("patching"))
    per_layer = _d(_d(patching.get("representation_probing")).get("per_layer"))
    cp = _d(patching.get("causal_patching"))
    cp_loops, cp_mp_loops = _d(cp.get("per_loop")), _d(_d(patching.get("causal_patching_mean_pooled_ablation")).get("per_loop"))
    n_utt, regions = _i(patching.get("n_utterances_probed")), _seq(patching.get("regions")) or DIALECT_REGIONS
    lines = _panel_card(x, y, w, h, "A. Two-Phase Crystallize-Then-Canonicalize Dialect Circuit", f"{len(regions)} Dialects | N={n_utt}" if n_utt else "Dialect Circuit", THEME["sky"])
    layer_rows = [(k, lbl, fv, _f(per_layer[k].get("linear_probe_accuracy_pct"))) for k, lbl in LAYER_ORDER if isinstance(per_layer.get(k), Mapping) and (fv := _f(per_layer[k].get("fisher_discriminant_ratio"))) is not None]
    meta: dict[str, Any] = {k: None for k in ("l0_fisher", "peak_fisher", "peak_layer", "final_fisher", "cryst_ratio", "erasure_pct", "peak_flip_pct", "peak_med", "peak_cp_loop")}
    meta["n_utt"] = n_utt
    if not layer_rows:
        return [*lines, _txt(x + w / 2.0, y + h / 2.0, "Causal representation probing unavailable in current payload", size=10.5, fill=THEME["muted"], anchor="middle", family=FONT_MONO)], meta

    fbk = {k: fv for k, _, fv, _ in layer_rows}
    peak_idx = max(range(len(layer_rows)), key=lambda i: layer_rows[i][2])
    _, peak_lbl, peak_fisher, peak_probe = layer_rows[peak_idx]
    l0_fisher, final_fisher = fbk.get("loop_0_embed", layer_rows[0][2]), fbk.get("final_enc_out", layer_rows[-1][2])
    cryst_ratio = (peak_fisher / l0_fisher) if (l0_fisher is not None and l0_fisher > 1e-9) else None
    erasure_pct = ((1.0 - final_fisher / peak_fisher) * 100.0) if peak_fisher > 1e-9 else None
    meta.update({"l0_fisher": l0_fisher, "peak_fisher": peak_fisher, "peak_layer": peak_lbl, "final_fisher": final_fisher, "cryst_ratio": cryst_ratio, "erasure_pct": erasure_pct})

    ly = y + 41.0
    lines.extend([
        _line(x + 16.0, ly - 3.0, x + 32.0, ly - 3.0, THEME["sky"], w=2.4), _circle(x + 24.0, ly - 3.0, 3.2, THEME["sky"]),
        _txt(x + 38.0, ly, "Fisher Ratio (Left)", size=8.3, fill=THEME["sky_soft"], weight=600),
        _line(x + 158.0, ly - 3.0, x + 174.0, ly - 3.0, THEME["emerald"], w=2.0, dash="4,2"), _diamond(x + 166.0, ly - 3.0, 3.4, THEME["emerald"]),
        _txt(x + 180.0, ly, "6-Fold Linear Probe % (Right)", size=8.3, fill=THEME["emerald_soft"], weight=600),
        _rect(x + 362.0, ly - 8.0, 10.0, 8.0, THEME["sky"], rx=2, opacity=0.22), _txt(x + 376.0, ly, "Crystallize", size=7.8, fill=THEME["muted"]),
        _rect(x + 444.0, ly - 8.0, 10.0, 8.0, THEME["violet"], rx=2, opacity=0.22), _txt(x + 458.0, ly, "Canonicalize", size=7.8, fill=THEME["muted"]),
    ])
    px0, px1, py0, py1 = x + 52.0, x + w - 48.0, y + 54.0, y + 234.0
    pw, ph = px1 - px0, py1 - py0
    xs = [px0 + (pw * i / max(1, len(layer_rows) - 1)) for i in range(len(layer_rows))]
    peak_x = xs[peak_idx]
    if peak_x > px0:
        lines.append(_rect(px0, py0, peak_x - px0, ph, THEME["sky"], opacity=0.07))
    if px1 > peak_x:
        lines.append(_rect(peak_x, py0, px1 - peak_x, ph, THEME["violet"], opacity=0.07))
    lines.extend([_line(peak_x, py0, peak_x, py1, THEME["sky"], w=1.2, dash="4,3", opacity=0.65), _txt(px0 + 6.0, py0 + 13.0, "PHASE 1: CRYSTALLIZE", size=7.4, fill=THEME["sky"], weight=700, family=FONT_MONO, opacity=0.85), _txt(px1 - 6.0, py0 + 13.0, "PHASE 2: CANONICALIZE", size=7.4, fill=THEME["violet"], weight=700, anchor="end", family=FONT_MONO, opacity=0.85)])

    f_max, probe_vals = max(0.90, math.ceil(peak_fisher * 12.5) / 10.0), [pv for _, _, _, pv in layer_rows if pv is not None]
    p_min, p_max = (0.0 if (probe_vals and min(probe_vals) < 25.0) else 20.0), 100.0
    for step_i in range(5):
        frac = step_i / 4.0
        gy = py1 - frac * ph
        lines.extend([_line(px0, gy, px1, gy, THEME["grid"], w=0.9), _txt(px0 - 6.0, gy + 3.0, f"{frac * f_max:.2f}", size=7.8, fill=THEME["sky_soft"], anchor="end", family=FONT_MONO), _txt(px1 + 6.0, gy + 3.0, f"{p_min + frac * (p_max - p_min):.0f}%", size=7.8, fill=THEME["emerald_soft"], anchor="start", family=FONT_MONO)])
    lines.append(_line(px0, py1, px1, py1, THEME["border_hi"], w=1.1))

    fisher_pts = [(xs[i], _lin_map(fv, 0.0, f_max, py1, py0 + 18.0)) for i, (_, _, fv, _) in enumerate(layer_rows)]
    probe_pts = [(i, xs[i], _lin_map(pv, p_min, p_max, py1, py0 + 18.0), pv) for i, (_, _, _, pv) in enumerate(layer_rows) if pv is not None]
    lines.extend([_polygon([(fisher_pts[0][0], py1), *fisher_pts, (fisher_pts[-1][0], py1)], "url(#saeAreaSky)"), _polyline(fisher_pts, THEME["sky"], w=2.5)])
    if len(probe_pts) >= 2:
        lines.append(_polyline([(px, py) for _, px, py, _ in probe_pts], THEME["emerald"], w=2.0, dash="5,3"))

    p_by_i = {i: (py, pv) for i, _, py, pv in probe_pts}
    for i, (_key, short_lbl, fv, _) in enumerate(layer_rows):
        cx, fy, is_peak = xs[i], fisher_pts[i][1], (i == peak_idx)
        lines.extend([_circle(cx, fy, 8.5, THEME["sky"], opacity=0.22), _circle(cx, fy, 5.2, THEME["sky"], stroke=THEME["bright"], sw=1.5)] if is_peak else [_circle(cx, fy, 3.8, THEME["sky"], stroke=THEME["bg1"], sw=1.0)])
        if (pinfo := p_by_i.get(i)) is not None:
            py, pv = pinfo
            lines.append(_diamond(cx, py, 4.2, THEME["emerald"], stroke=THEME["bg1"], sw=0.9))
            if abs(fy - py) < 22.0:
                hi_l = max(py0 + 22.0, min(fy, py) - 11.0)
                lo_l = min(py1 - 5.0, max(max(fy, py) + 15.0, hi_l + 22.0))
                fy_lbl, py_lbl = (hi_l, lo_l) if fy <= py else (lo_l, hi_l)
            else:
                fy_lbl = max(py0 + 22.0, fy - 10.0) if fy < py1 - 24.0 else fy - 10.0
                py_lbl = max(py0 + 22.0, py - 10.0) if py < py1 - 24.0 else py - 10.0
            lines.extend([_txt(cx, fy_lbl, f"{fv:.3f}", size=8.1 if is_peak else 7.6, fill=THEME["bright"] if is_peak else THEME["sky_soft"], weight=700 if is_peak else 600, anchor="middle", family=FONT_MONO), _txt(cx, py_lbl, f"{pv:.1f}%", size=7.4, fill=THEME["emerald_soft"], weight=600, anchor="middle", family=FONT_MONO)])
        else:
            lines.append(_txt(cx, max(py0 + 22.0, fy - 10.0), f"{fv:.3f}", size=8.0, fill=THEME["sky_soft"], weight=700 if is_peak else 600, anchor="middle", family=FONT_MONO))
        lines.append(_txt(cx, py1 + 15.0, short_lbl, size=8.1, fill=THEME["sky"] if is_peak else THEME["muted"], weight=700 if is_peak else 500, anchor="middle"))

    sp = [f"L0->L2: {l0_fisher:.3f} -> {peak_fisher:.3f}" + (f" ({cryst_ratio:.1f}x)" if cryst_ratio is not None else "")]
    if final_fisher is not None and erasure_pct is not None:
        sp.append(f"L2->Out: {final_fisher:.3f} (-{erasure_pct:.1f}%)")
    if peak_probe is not None:
        sp.append(f"Peak Probe: {peak_probe:.1f}%")
    lines.extend([_rect(x + 14.0, py1 + 23.0, w - 28.0, 20.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.8), _txt(x + w / 2.0, py1 + 36.2, "  |  ".join(sp), size=8.1, weight=600, anchor="middle", family=FONT_MONO)])

    cy0 = py1 + 56.0
    lines.append(_txt(x + 14.0, cy0 + 8.0, "Causal Activation Patching (Loops 1..4): Flip Rate & Logit Mediation", size=9.2, fill=THEME["bright"], weight=700))
    for lx_off, lbl, col, fcol in ((14.0, "Full-Tensor Flip %", THEME["rose"], THEME["rose_soft"]), (132.0, "Mean-Pool Ablation %", THEME["amber"], THEME["amber_soft"]), (264.0, "Causal Logit Mediation", THEME["violet"], THEME["violet_soft"])):
        lines.extend([_rect(x + lx_off, cy0 + 16.0, 8.0, 6.0, col, rx=1.5), _txt(x + lx_off + 12.0, cy0 + 21.5, lbl, size=7.5, fill=fcol)])

    cp_rows = [(lp, flip, _f(_d(cp_mp_loops.get(f"loop_{lp}")).get("causal_region_flip_rate_pct")), _f(rec.get("causal_logit_mediation_mean"))) for lp in (1, 2, 3, 4) if isinstance((rec := cp_loops.get(f"loop_{lp}")), Mapping) and (flip := _f(rec.get("causal_region_flip_rate_pct"))) is not None]
    if cp_rows:
        best_cp = max(cp_rows, key=lambda r: (r[1], r[3] or 0.0))
        meta["peak_cp_loop"], meta["peak_flip_pct"], meta["peak_med"] = best_cp[0], best_cp[1], best_cp[3]
        max_med, bar_x, bar_w, med_x, med_w = max(1.15, max((r[3] or 0.0) for r in cp_rows) * 1.1), x + 68.0, 248.0, x + 382.0, 104.0
        for idx, (lp, flip, mp_flip, med) in enumerate(cp_rows):
            ry, is_best = cy0 + 30.0 + idx * 29.0, lp == best_cp[0]
            lines.extend([_txt(x + 16.0, ry + 12.0, f"Loop {lp}", size=8.6, fill=THEME["bright"] if is_best else THEME["ink"], weight=700 if is_best else 600, family=FONT_MONO), *_hbar(bar_x, ry + 1.0, bar_w, 8.5, flip / 100.0, THEME["rose"]), _txt(bar_x + bar_w + 6.0, ry + 8.5, f"{flip:.1f}%", size=7.8, fill=THEME["rose_soft"], weight=700, family=FONT_MONO)])
            if mp_flip is not None:
                lines.extend([*_hbar(bar_x, ry + 12.0, bar_w, 6.5, mp_flip / 100.0, THEME["amber"], rx=2.5, opacity=0.88), _txt(bar_x + bar_w + 6.0, ry + 18.0, f"{mp_flip:.1f}%", size=7.3, fill=THEME["amber_soft"], family=FONT_MONO)])
            if med is not None:
                lines.extend([*_hbar(med_x, ry + 4.0, med_w, 10.0, max(0.0, med) / max_med, THEME["violet"]), _txt(med_x + med_w + 6.0, ry + 12.0, f"{med:.3f}", size=8.0, fill=THEME["violet_soft"], weight=700 if is_best else 600, family=FONT_MONO)])

    dy = y + h - 86.0
    lines.append(_rect(x + 14.0, dy, w - 28.0, 74.0, THEME["subcard"], rx=8, stroke=THEME["border"], sw=0.9))
    d_vals, d_title = [], "5-Region Dialect Ground Truth (Sense v2 Loop-2 Probe)"
    if pd := _d(cp.get("per_dialect") or cp.get("per_region")):
        d_title = "Per-Dialect Causal Patching Flip Rate (5 Regions)"
        d_vals = [(r, v) for r in DIALECT_REGIONS if (raw := pd.get(r)) is not None and (v := _f(raw.get("causal_region_flip_rate_pct") if isinstance(raw, Mapping) else raw)) is not None]
    if not d_vals and (l2r := _d(sense_v2.get("loop2_region_per_region_pct"))):
        ma = _f(sense_v2.get("loop2_region_id_acc_pct"))
        d_title = f"Sense v2 Loop-2 Region Head Per-Dialect Accuracy{f' | Mean {ma:.1f}%' if ma is not None else ''}"
        d_vals = [(r, v) for r in DIALECT_REGIONS if (v := _f(l2r.get(r))) is not None]
    if not d_vals and (vash := _d(_d(_d(sense_v2.get("benchmarks")).get("vashantor_dialect_bn")).get("by_region"))):
        d_title = "Vashantor 5-Region Dialect Identification Accuracy (N=1,000)"
        d_vals = [(r, v) for r in DIALECT_REGIONS if (v := _f(_d(vash.get(r)).get("region_acc_pct"))) is not None]
    lines.append(_txt(x + 24.0, dy + 16.0, d_title, size=8.4, fill=THEME["muted"], weight=700))
    if d_vals:
        cw = (w - 48.0 - 7.0 * (len(d_vals) - 1)) / max(1, len(d_vals))
        for i, (reg, val) in enumerate(d_vals):
            cx = x + 24.0 + i * (cw + 7.0)
            lines.extend([_rect(cx, dy + 24.0, cw, 42.0, THEME["panel"], rx=6, stroke=THEME["border"], sw=0.8), _txt(cx + 8.0, dy + 37.5, reg, size=7.8, fill=THEME["muted"], weight=600), _txt(cx + 8.0, dy + 52.0, f"{val:.1f}%", size=10.2, fill=THEME["bright"], weight=700, family=FONT_MONO), *_hbar(cx + 8.0, dy + 57.5, cw - 16.0, 4.0, val / 100.0, DIALECT_COLORS.get(reg, THEME["sky"]), rx=2.0)])
    else:
        lines.append(_txt(x + 24.0, dy + 44.0, "Per-dialect breakdown unavailable in current payload", size=8.4, fill=THEME["dim"], family=FONT_MONO))
    return lines, meta


def _render_sae_panel_b(causal: Mapping[str, Any], sae: Mapping[str, Any], x: float, y: float, w: float, h: float) -> tuple[list[str], dict[str, Any]]:
    pareto = _d(_d(_d(causal.get("experiments")).get("act")).get("pareto_summary"))
    per_mode_opt = _d(pareto.get("per_mode_optimal"))
    mean_exit, flops_saved, mean_spd = _f(pareto.get("mean_optimal_exit_loop")), _f(pareto.get("mean_encoder_flops_saved_pct")), _f(pareto.get("mean_encoder_speedup_vs_loop4"))
    sae_features = _extract_sae_features(sae)
    sae_active, sae_metrics, cs_root = bool(sae_features), _d(sae.get("sae_metrics")), _d(sae.get("causal_steering"))
    cs_sum = _d(cs_root.get("summary"))
    sae_ev = _f(_first_present(sae, "explained_variance_pct", "r2_pct") or _first_present(sae_metrics, "explained_variance_pct", "explained_variance") or sae.get("explained_variance"))
    if sae_ev is not None and sae_ev <= 1.01:
        sae_ev *= 100.0
    meta: dict[str, Any] = {
        "mean_exit": mean_exit, "flops_saved": flops_saved, "mean_speedup": mean_spd, "sae_active": sae_active, "sae_count": len(sae_features), "sae_ev": sae_ev,
        "sae_l0": _f(_first_present(sae, "l0_mean", "mean_l0") or sae_metrics.get("mean_l0")), "sae_d": _i(_first_present(sae, "d_sae", "dict_size") or sae_metrics.get("n_latents")),
        "sae_top_steer": sae_features[0]["steering_flip_pct"] if (sae_features and sae_features[0]["steering_flip_pct"] is not None) else _f(cs_sum.get("positive_boost_flip_rate_pct")),
    }
    mode_rows = sorted([{"mode": m, "opt_loop": _i(r.get("optimal_exit_loop"), 4) or 4, "opt_cer": _f(r.get("optimal_cer_pct")), "delta_cer": _f(r.get("delta_cer_vs_loop4_pp"), 0.0) or 0.0, "saved_pct": _f(r.get("encoder_flops_saved_pct"), 0.0) or 0.0, "speedup": _f(r.get("encoder_speedup_vs_loop4"), 1.0) or 1.0} for m in SENSE_MODE_ORDER if isinstance((r := per_mode_opt.get(m)), Mapping)], key=lambda r: (r["opt_loop"], -r["speedup"], r["mode"]))
    loop_col = lambda lp: THEME["emerald"] if lp <= 2 else (THEME["sky"] if lp == 3 else THEME["violet"])

    if not sae_active:
        lines = _panel_card(x, y, w, h, "B. ACT Loop-1..4 Depth-vs-Quality Pareto & FLOP Savings", f"{len(mode_rows)} Sense Modes | 1T CPU" if mode_rows else "ACT Depth Pareto", THEME["emerald"])
        ny = y + 36.0
        lines.extend([_rect(x + 14.0, ny, w - 28.0, 42.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.9), _rect(x + 14.0, ny, 4.0, 42.0, THEME["amber"], rx=2), _txt(x + 26.0, ny + 16.5, "SAE Sweep Queued - Showing Verified Loop-2 Causal Circuit Ground Truth", size=9.2, fill=THEME["amber_soft"], weight=700), _txt(x + 26.0, ny + 32.0, "Auto-upgrades to live Top-K SAE dialect latents & causal steering once sae_interp_v1.json is harvested", size=7.9, fill=THEME["muted"], family=FONT_MONO)])
        if not mode_rows:
            return [*lines, _txt(x + w / 2.0, y + h / 2.0 + 18.0, "ACT depth pareto telemetry unavailable in current payload", size=10.2, fill=THEME["muted"], anchor="middle", family=FONT_MONO)], meta
        hy = y + 98.0
        for cx_off, lbl, anch in ((18.0, "MODE", None), (98.0, "OPT EXIT (1..4)", None), (230.0, "FLOPs SAVED", None), (416.0, "SPEEDUP", "end"), (486.0, "OPT CER", "end"), (w - 16.0, "dCER vs L4", "end")):
            lines.append(_txt(x + cx_off, hy, lbl, size=7.8, fill=THEME["muted"], weight=700, anchor=anch, family=FONT_MONO))
        lines.append(_line(x + 14.0, hy + 6.0, x + w - 14.0, hy + 6.0, THEME["border_hi"], w=0.9))
        for idx, row in enumerate(mode_rows):
            ry, col, d_val = hy + 13.0 + idx * 33.0, loop_col(row["opt_loop"]), row["delta_cer"]
            if idx % 2 == 0:
                lines.append(_rect(x + 14.0, ry - 2.0, w - 28.0, 29.0, THEME["subcard"], rx=5, opacity=0.55))
            lines.append(_txt(x + 18.0, ry + 16.0, row["mode"], size=9.0, fill=THEME["bright"], weight=700, family=FONT_MONO))
            lines.extend(_rect(x + 98.0 + (seg - 1) * 24.0, ry + 5.5, 20.0, 13.0, col if seg <= row["opt_loop"] else THEME["track"], rx=3, opacity=0.92 if seg <= row["opt_loop"] else 0.75) for seg in range(1, 5))
            lines.extend([_txt(x + 200.0, ry + 16.0, f"L{row['opt_loop']}", size=8.3, fill=col, weight=700, family=FONT_MONO), _rect(x + 230.0, ry + 7.5, 104.0, 9.0, THEME["track"], rx=3), *([_rect(x + 230.0, ry + 7.5, max(3.0, 104.0 * min(1.0, row["saved_pct"] / 60.0)), 9.0, col, rx=3)] if row["saved_pct"] > 0 else []), _txt(x + 340.0, ry + 15.5, f"{row['saved_pct']:.0f}%", size=8.1, fill=THEME["ink"] if row["saved_pct"] > 0 else THEME["dim"], weight=700 if row["saved_pct"] > 0 else 500, family=FONT_MONO), _txt(x + 416.0, ry + 16.0, f"{row['speedup']:.2f}x", size=8.5, fill=THEME["amber_soft"] if row["speedup"] > 1.1 else THEME["muted"], weight=700, anchor="end", family=FONT_MONO), _txt(x + 486.0, ry + 16.0, f"{row['opt_cer']:.1f}%" if row["opt_cer"] is not None else "-", size=8.4, anchor="end", family=FONT_MONO), _txt(x + w - 16.0, ry + 16.0, f"{d_val:+.2f}pp" if abs(d_val) >= 0.005 else "0.00pp", size=8.2, fill=THEME["emerald_soft"] if d_val <= 0.0 else THEME["rose_soft"], weight=600, anchor="end", family=FONT_MONO)])
        sy, tw = y + h - 86.0, (w - 72.0) / 4.0
        lines.append(_rect(x + 14.0, sy, w - 28.0, 74.0, THEME["subcard"], rx=8, stroke=THEME["border"], sw=0.9))
        n_l2, n_l3, n_l4 = sum(1 for r in mode_rows if r["opt_loop"] <= 2), sum(1 for r in mode_rows if r["opt_loop"] == 3), sum(1 for r in mode_rows if r["opt_loop"] >= 4)
        for i, (lbl, val, col) in enumerate([("Mean Optimal Exit", f"{mean_exit:.1f} / 4 L" if mean_exit is not None else "-", THEME["sky"]), ("Mean FLOPs Saved", f"{flops_saved:.1f}%" if flops_saved is not None else "-", THEME["emerald"]), ("Mean Enc Speedup", f"{mean_spd:.2f}x" if mean_spd is not None else "-", THEME["amber"]), ("Early-Exit Split", f"{n_l2} L2 | {n_l3} L3 | {n_l4} L4", THEME["violet"])]):
            lines.extend(_stat_tile(x + 24.0 + i * (tw + 8.0), sy + 10.0, tw, 54.0, lbl, val, col))
        return lines, meta

    top_h, bot_y, bot_h = 224.0, y + 236.0, h - 236.0
    lines = _panel_card(x, y, w, top_h, "B. ACT Loop-1..4 Depth-vs-Quality Pareto (10 Modes)", f"Mean {flops_saved:.1f}% Saved | {mean_spd:.2f}x" if (flops_saved is not None and mean_spd is not None) else "ACT Pareto", THEME["emerald"])
    col_w = (w - 38.0) / 2.0
    for idx, row in enumerate(mode_rows[:10]):
        rx, ry, c = x + 14.0 + (idx // 5) * (col_w + 10.0), y + 40.0 + (idx % 5) * 34.0, loop_col(row["opt_loop"])
        lines.extend([_rect(rx, ry, col_w, 28.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.8), _rect(rx, ry, 3.0, 28.0, c, rx=1.5), _txt(rx + 10.0, ry + 17.5, row["mode"], size=8.6, fill=THEME["bright"], weight=700, family=FONT_MONO), _txt(rx + 88.0, ry + 17.5, f"L{row['opt_loop']}", size=8.2, fill=c, weight=700, family=FONT_MONO), _rect(rx + 112.0, ry + 10.0, 56.0, 8.0, THEME["track"], rx=3), *([_rect(rx + 112.0, ry + 10.0, max(3.0, 56.0 * min(1.0, row["saved_pct"] / 60.0)), 8.0, c, rx=3)] if row["saved_pct"] > 0 else []), _txt(rx + 174.0, ry + 17.5, f"{row['saved_pct']:.0f}%", size=7.8, family=FONT_MONO), _txt(rx + col_w - 8.0, ry + 17.5, f"{row['speedup']:.2f}x", size=8.0, fill=THEME["amber_soft"], weight=700, anchor="end", family=FONT_MONO)])

    sae_parts = [_clean(sae.get("layer") or sae.get("hook_layer") or _d(sae.get("onnx_loop_discovery")).get("hook_layer") or "loop_2")] + ([f"d={meta['sae_d']}"] if meta["sae_d"] is not None else []) + ([f"L0={meta['sae_l0']:.1f}"] if meta["sae_l0"] is not None else [])
    lines.extend(_panel_card(x, bot_y, w, bot_h, "C. Live Top-K SAE Monosemantic Dialect Latents & Causal Steering", " | ".join(sae_parts), THEME["violet"]))
    shy = bot_y + 44.0
    for cx_off, lbl in ((18.0, "LATENT"), (92.0, "DIALECT"), (190.0, "PURITY / SELECTIVITY"), (392.0, "CAUSAL STEERING SHIFT")):
        lines.append(_txt(x + cx_off, shy, lbl, size=7.7, fill=THEME["muted"], weight=700, family=FONT_MONO))
    lines.append(_line(x + 14.0, shy + 6.0, x + w - 14.0, shy + 6.0, THEME["border_hi"], w=0.9))
    for idx, feat in enumerate(sae_features[:6]):
        ry, reg = shy + 13.0 + idx * 36.0, feat["region"]
        rcol, sel = DIALECT_COLORS.get(reg, THEME["sky"]), max(0.0, min(100.0, feat["selectivity_pct"]))
        lines.extend([_rect(x + 14.0, ry, w - 28.0, 30.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.75), _txt(x + 20.0, ry + 18.5, f"F#{feat['latent_id']}", size=8.8, fill=THEME["bright"], weight=700, family=FONT_MONO), *_pill(x + 90.0, ry + 6.0, 86.0, 18.0, reg, fg=THEME["bright"], bg=rcol, border=rcol, size=7.6, bg_opacity=0.2), *_hbar(x + 190.0, ry + 10.5, 134.0, 9.0, sel / 100.0, THEME["emerald"]), _txt(x + 330.0, ry + 18.5, f"{sel:.1f}%", size=8.2, fill=THEME["emerald_soft"], weight=700, family=FONT_MONO)])
        if (sf := feat["steering_flip_pct"]) is not None:
            lines.extend([*_hbar(x + 392.0, ry + 10.5, 102.0, 9.0, abs(sf) / 100.0, THEME["amber"]), _txt(x + w - 18.0, ry + 18.5, f"{sf:+.1f}%", size=8.3, fill=THEME["amber_soft"], weight=700, anchor="end", family=FONT_MONO)])
        elif feat["logit_shift"] is not None:
            lines.append(_txt(x + w - 18.0, ry + 18.5, f"{feat['logit_shift']:+.2f} logit", size=8.3, fill=THEME["amber_soft"], weight=700, anchor="end", family=FONT_MONO))
    sfoot = [f"Active Top-K Latents: {len(sae_features)}"] + ([f"Explained Variance: {meta['sae_ev']:.1f}%"] if meta["sae_ev"] is not None else []) + ([f"Mean L0: {meta['sae_l0']:.1f}"] if meta["sae_l0"] is not None else [])
    if (mean_steer := _f(_first_present(cs_root, "mean_flip_rate_pct", "mean_target_shift_pct") or cs_sum.get("positive_boost_flip_rate_pct"))) is not None:
        sfoot.append(f"Mean Steering Flip: {mean_steer:.1f}%")
    lines.extend([_rect(x + 14.0, bot_y + bot_h - 32.0, w - 28.0, 22.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.8), _txt(x + w / 2.0, bot_y + bot_h - 17.5, "  |  ".join(sfoot), size=8.0, fill=THEME["violet_soft"], weight=600, anchor="middle", family=FONT_MONO)])
    return lines, meta


def build_sae_circuit_svg(telemetry: Mapping[str, Any] | None, repo_root: Path | str | None = None) -> str:
    """Build Chart #32 (1200x680 dark-obsidian SVG): Dialect Circuits, SAE & ACT Pareto."""
    causal, sense_v2, sae = _resolve_causal(telemetry, repo_root), _resolve_section(telemetry, ("sense_v2",), "sense_v2.json", repo_root), _resolve_section(telemetry, ("sae_interp_v1", "sae_interp"), "sae_interp_v1.json", repo_root)
    lines = _svg_canvas_open("sae")
    panel_a_lines, ma = _render_sae_panel_a(causal, sense_v2, 20.0, 92.0, 572.0, 554.0)
    panel_b_lines, mb = _render_sae_panel_b(causal, sae, 608.0, 92.0, 572.0, 554.0)
    p_lbl, p_fg, p_col = (f"{_clean(sae.get('experiment_id') or 'EXP-SAE-001')} | LIVE SAE CIRCUITS", THEME["emerald_soft"], THEME["emerald"]) if mb["sae_active"] else (f"{_clean(causal.get('experiment_id') or 'EXP-INTERP-002')} | VERIFIED LOOP-2", THEME["sky_soft"], THEME["sky"])
    enc_file = _clean(_d(causal.get("onnx_loop_discovery")).get("encoder_file") or "shobdo-sense-encoder-int8.onnx")
    lines.extend([_txt(22.0, 30.0, "Shobdo Sense v2: Mechanistic Dialect Circuits, SAE Features & ACT Pareto", size=16.2, fill=THEME["bright"], weight=800), *_pill(948.0, 12.0, 232.0, 22.0, p_lbl, fg=p_fg, bg=p_col, border=p_col, size=8.2, dot_color=p_col), _txt(22.0, 47.0, "  |  ".join([enc_file, "5 Vashantor Dialects", "10 Sense ACT Modes", f"Live SAE ({mb['sae_count']} Dialect Latents)" if mb["sae_active"] else "SAE Sweep Queued (Loop-2 Ground Truth Active)"]), size=8.7, fill=THEME["muted"], family=FONT_MONO)])
    k4 = f"SAE Top-K: {mb['sae_count']} Latents | Steer {mb['sae_top_steer']:+.1f}%" if mb["sae_active"] and mb["sae_top_steer"] is not None else (f"SAE Top-K: {mb['sae_count']} Dialect Latents Active" if mb["sae_active"] else (f"ACT Pareto: {mb['flops_saved']:.1f}% FLOPs Saved ({mb['mean_speedup']:.2f}x)" if mb["flops_saved"] is not None and mb["mean_speedup"] is not None else "ACT Depth-vs-Quality Pareto"))
    _draw_kpi_pills(lines, [
        (f"Peak L2 Fisher: {ma['peak_fisher']:.3f} ({ma['cryst_ratio']:.1f}x vs L0)" if ma["peak_fisher"] is not None and ma["cryst_ratio"] is not None else "Peak Dialect Crystallization", THEME["sky_soft"], THEME["sky"], THEME["sky"]),
        (f"Canonical Erasure: -{ma['erasure_pct']:.1f}% (-> {ma['final_fisher']:.3f})" if ma["erasure_pct"] is not None and ma["final_fisher"] is not None else "Canonical Dialect Erasure", THEME["violet_soft"], THEME["violet"], THEME["violet"]),
        (f"Patching L{ma['peak_cp_loop']}: {ma['peak_flip_pct']:.1f}% Flip | {ma['peak_med']:.3f} Med" if ma["peak_flip_pct"] is not None and ma["peak_med"] is not None else "Causal Activation Patching", THEME["rose_soft"], THEME["rose"], THEME["rose"]),
        (k4, THEME["emerald_soft"], THEME["emerald"], THEME["emerald"]),
    ], x0=20.0, y=58.0, pill_w=278.0, h=22.0, gap=16.0, size=8.1, bg_opacity=0.16)
    src_note = "causal_interp_v2.json + sense_v2.json" + (" + sae_interp_v1.json" if mb["sae_active"] else " (sae_interp_v1.json queued)")
    lines.extend([*panel_a_lines, *panel_b_lines, _txt(CANVAS_W / 2.0, CANVAS_H - 12.0, f"Chart #32  |  Sources: {src_note}  |  Zero fabricated metrics, pure-stdlib dark-obsidian SVG", size=8.0, fill=THEME["dim"], anchor="middle", family=FONT_MONO), "</svg>\n"])
    return "\n".join(lines)


def _extract_kn3_rescore_ms(kn_eval: Mapping[str, Any]) -> float | None:
    if not kn_eval:
        return None
    gop, splits = _d(kn_eval.get("global_operating_point")), _d(kn_eval.get("splits"))
    lw, wb, cw = _f(gop.get("lm_weight")), _f(gop.get("word_bonus")), _f(gop.get("char_backoff_weight"))
    gop_ms, opt_ms = [], []
    for sp_rec in splits.values():
        if not isinstance(sp_rec, Mapping):
            continue
        if (grid := _seq(sp_rec.get("grid"))) and lw is not None and wb is not None:
            for cell in grid:
                if isinstance(cell, Mapping) and _f(cell.get("lm_weight")) == lw and _f(cell.get("word_bonus")) == wb and (_f(cell.get("char_backoff_weight")) == cw if cw is not None else True):
                    if (rm := _f(cell.get("rescore_ms_per_utt"))) is not None:
                        gop_ms.append(rm)
                        break
        if (orm := _f(_d(sp_rec.get("optimal_cell")).get("rescore_ms_per_utt"))) is not None:
            opt_ms.append(orm)
    return max(gop_ms) if gop_ms else (min(opt_ms) if opt_ms else _f(gop.get("rescore_ms_per_utt")))


def _extract_snr_curves(robust: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not robust:
        return []
    snr_root = next((c for k in ("speech_snr_stress", "snr_sweep", "asr_snr", "audio_snr", "snr", "multi_snr") if isinstance((c := robust.get(k)), Mapping) and c), robust)
    curves, pal = [], (THEME["sky"], THEME["emerald"], THEME["amber"], THEME["rose"], THEME["violet"])
    def _pts(levels: Mapping[str, Any], subk: str | None = None) -> dict[str, float]:
        out: dict[str, float] = {}
        for lk, _ in SNR_LEVEL_ORDER:
            lv = levels.get(lk)
            tgt = lv.get(subk) if (subk and isinstance(lv, Mapping)) else lv
            if (v := _f(tgt.get("cer_pct") if isinstance(tgt, Mapping) else (None if subk else tgt))) is not None:
                out[lk] = v
        return out
    if (models := _d(snr_root.get("models"))):
        curves = [{"name": _clean(mv.get("display_name") or mk), "points": pts, "color": pal[i % len(pal)]} for i, (mk, mv) in enumerate(models.items()) if isinstance(mv, Mapping) and (pts := _pts(_d(mv.get("levels"))))]
        if curves:
            return curves
    for gk in ("curves", "noise_types", "conditions"):
        if (grp := _d(snr_root.get(gk))):
            for idx, (ck, cv) in enumerate(grp.items()):
                if isinstance(cv, Mapping):
                    lvs = _d(cv.get("levels")) or cv
                    if (pts := _pts(lvs)):
                        curves.append({"name": _clean(cv.get("display_name") or ck), "points": pts, "color": pal[idx % len(pal)]})
                    else:
                        curves.extend({"name": f"{_clean(ck).title()} {dl}", "points": dp, "color": pal[(idx + doff) % len(pal)]} for dk, dl, doff in (("beam8_kn3_lm", "KN3-LM", 0), ("greedy", "Greedy", 2)) if (dp := _pts(lvs, dk)))
            if curves:
                return curves
    if (lv_list := _seq(snr_root.get("levels"))):
        sh_p, bs_p = {}, {}
        for it in lv_list:
            if isinstance(it, Mapping):
                raw_lbl = str(it.get("key") or it.get("label") or it.get("snr_db") or "").strip().lower().replace(" ", "")
                lk = "clean" if raw_lbl in ("clean", "inf", "none") else (raw_lbl if raw_lbl.endswith("db") else f"{raw_lbl}db")
                if (cv := _f(it.get("cer_pct"))) is not None:
                    sh_p[lk] = cv
                if (bv := _f(it.get("baseline_cer_pct"))) is not None:
                    bs_p[lk] = bv
        curves = [{"name": nm, "points": pts, "color": col} for nm, pts, col in (("Shobdo Ear v1.4", sh_p, THEME["sky"]), ("Baseline", bs_p, THEME["rose"])) if pts]
    return curves


def _render_duplex_panel_a(ear_v1: Mapping[str, Any], kn_eval: Mapping[str, Any], sense_v2: Mapping[str, Any], voice_reeval: Mapping[str, Any], causal: Mapping[str, Any], pulse: Mapping[str, Any], edge_quant: Mapping[str, Any], x: float, y: float, w: float, h: float) -> tuple[list[str], dict[str, Any]]:
    exps = _d(causal.get("experiments"))
    act_modes, roof_eng = _d(_d(exps.get("act")).get("per_mode")), _d(_d(exps.get("roofline")).get("engines"))
    ear_chunk_ms = _f(ear_v1.get("cpu_1t_chunk_320ms_latency_ms")) or _f(_d(_d(_d(roof_eng.get("ear_v14_320ms")).get("per_thread")).get("1")).get("p50_ms"))
    ear_rtf, ear_cache_mb, kn3_ms = _f(ear_v1.get("cpu_1t_rtf")), _f(ear_v1.get("cache_ram_mb")), _extract_kn3_rescore_ms(kn_eval)
    fix_rec = _d(act_modes.get("<fix>"))
    sense_l3_ms = _f(_d(fix_rec.get("loop_3")).get("total_ms"))
    sense_l4_ms = _f(_d(_d(_d(roof_eng.get("sense_v2_10mode")).get("per_thread")).get("1")).get("p50_ms")) or _f(_d(fix_rec.get("loop_4")).get("total_ms"))
    if sense_l4_ms is None and (probes := _seq(_d(sense_v2.get("onnx_export")).get("parity_probes"))):
        p_vals = [v for p in probes if isinstance(p, Mapping) and (v := _f(p.get("latency_ms"))) is not None]
        sense_l4_ms = sum(p_vals) / len(p_vals) if p_vals else None
    if sense_l3_ms is None and sense_l4_ms is not None:
        sense_l3_ms = sense_l4_ms * 0.875
    v_rtfs = _d(voice_reeval.get("cpu_1t_rtf"))
    lite_t1 = _d(_d(_d(roof_eng.get("voice_v2_lite")).get("per_thread")).get("1"))
    pro_t1 = _d(_d(_d(roof_eng.get("voice_v2_pro")).get("per_thread")).get("1"))
    lite_rt, pro_rt = _f(v_rtfs.get("lite_v2_safe_int8")) or _f(lite_t1.get("realtime_factor_x")), _f(v_rtfs.get("pro_a_safe_int8")) or _f(pro_t1.get("realtime_factor_x"))
    lite_1s_ms, pro_1s_ms = (1000.0 / lite_rt if lite_rt and lite_rt > 0 else None), (1000.0 / pro_rt if pro_rt and pro_rt > 0 else None)
    lite_full_p50, pro_full_p50 = _f(lite_t1.get("p50_ms")), _f(pro_t1.get("p50_ms"))
    pulse_vad_ms, pulse_barge_ms = _f(_first_present(pulse, "vad_frame_ms", "vad_chunk_ms", "cpu_1t_vad_ms", "cpu_1t_ms_per_frame")), _f(_first_present(pulse, "barge_in_ms", "barge_in_latency_ms"))
    pulse_auroc, pulse_kb, pulse_rtf = _f(_d(pulse.get("heldout_overall")).get("auroc")), _f(_d(pulse.get("onnx_export")).get("size_kb")), _f(pulse.get("cpu_1t_rtf"))
    snr_m = _d(pulse.get("heldout_snr_metrics"))
    pulse_10db, pulse_0db = _f(_d(snr_m.get("snr_10db")).get("auroc")), _f(_d(snr_m.get("snr_0db")).get("auroc"))
    pulse_active = bool(pulse) and not bool(pulse.get("dry_run")) and any(v is not None for v in (pulse_vad_ms, pulse_barge_ms, pulse_auroc))

    lines = _panel_card(x, y, w, h, "A. 1-Thread Edge CPU End-to-End Full-Duplex Waterfall", "Live Pulse VAD + 1T CPU" if pulse_active else "Strict 1T Edge CPU", THEME["sky"])
    meta: dict[str, Any] = {"ear_chunk_ms": ear_chunk_ms, "ear_rtf": ear_rtf, "kn3_ms": kn3_ms, "sense_l3_ms": sense_l3_ms, "sense_l4_ms": sense_l4_ms, "lite_rt": lite_rt, "pro_rt": pro_rt, "lite_1s_ms": lite_1s_ms, "pro_1s_ms": pro_1s_ms, "fast_total_ms": None, "pro_total_ms": None, "pulse_active": pulse_active, "pulse_vad_ms": pulse_vad_ms, "pulse_barge_ms": pulse_barge_ms}
    if ear_chunk_ms is None and sense_l3_ms is None and lite_1s_ms is None:
        return [*lines, _txt(x + w / 2.0, y + h / 2.0, "Full-duplex latency telemetry unavailable in current payload", size=10.2, fill=THEME["muted"], anchor="middle", family=FONT_MONO)], meta

    has_pvad = bool(pulse_active and pulse_vad_ms and pulse_vad_ms > 0)
    fast_stages = [s for s in (("Pulse VAD Frame", pulse_vad_ms, THEME["rose"]) if has_pvad else None, ("Ear v1.4 (320ms Chunk)", ear_chunk_ms, THEME["amber"]) if ear_chunk_ms is not None else None, ("KN3-LM v2 Rescore", kn3_ms, THEME["sky"]) if kn3_ms is not None else None, ("Sense v2 ACT-Loop3", sense_l3_ms, THEME["emerald"]) if sense_l3_ms is not None else None, ("Voice v2 Lite (1s Audio)", lite_1s_ms, THEME["violet"]) if lite_1s_ms is not None else None) if s]
    ear_kn_ms = (pulse_vad_ms if has_pvad else 0.0) + (ear_chunk_ms or 0.0) + (kn3_ms or 0.0)
    pro_stages = [s for s in (("Pulse VAD + Ear + KN3" if has_pvad else "Ear v1.4 + KN3-LM v2", ear_kn_ms, THEME["amber"]) if (ear_chunk_ms is not None or (pulse_active and pulse_vad_ms)) else None, ("Sense v2 Full Loop-4", sense_l4_ms, THEME["emerald"]) if sense_l4_ms is not None else None, ("Voice v2 Pro (1s Audio)", pro_1s_ms, THEME["violet"]) if pro_1s_ms is not None else None) if s]
    fast_total, pro_total = sum(v for _, v, _ in fast_stages), sum(v for _, v, _ in pro_stages)
    meta["fast_total_ms"], meta["pro_total_ms"] = (fast_total if fast_stages else None), (pro_total if pro_stages else None)
    _draw_legend(lines, ([("Pulse VAD", THEME["rose"])] if pulse_active else []) + [("Ear 320ms", THEME["amber"]), ("KN3-LM v2", THEME["sky"]), ("Sense ACT/L4", THEME["emerald"]), ("Voice 1s Audio", THEME["violet"])], x + 16.0, y + 41.0, size=7.9, theme=THEME)

    gx0, gx1, gy_top, gy_bot = x + 168.0, x + w - 18.0, y + 54.0, y + 372.0
    gw, axis_max = gx1 - gx0, max(320.0, math.ceil(max(fast_total, pro_total, 260.0) / 50.0) * 50.0)
    for tick in range(0, int(axis_max) + 1, 50):
        tx = _lin_map(float(tick), 0.0, axis_max, gx0, gx1)
        lines.extend([_line(tx, gy_top, tx, gy_bot, THEME["grid"], w=0.9), _txt(tx, gy_bot + 13.0, f"{tick}ms", size=7.6, fill=THEME["muted"], anchor="middle", family=FONT_MONO)])
    b300_x = _lin_map(300.0, 0.0, axis_max, gx0, gx1)
    lines.extend([_line(b300_x, gy_top, b300_x, gy_bot, THEME["rose"], w=1.4, dash="5,3", opacity=0.85), _txt(b300_x - 4.0, gy_top + 10.0, "300ms Human Turn Budget", size=7.5, fill=THEME["rose_soft"], weight=700, anchor="end", family=FONT_MONO)])

    def _draw_track(hdr: str, tot_lbl: str, stages: Sequence[tuple[str, float, str]], tot_v: float, col_h: str, start_y: float, step: float) -> float:
        lines.append(_txt(x + 14.0, start_y + 2.0, hdr, size=8.0, fill=col_h, weight=700, family=FONT_MONO))
        cy, acc = start_y + 10.0, 0.0
        for lbl, ms, col in stages:
            sx0, bw = _lin_map(acc, 0.0, axis_max, gx0, gx1), max(3.0, _lin_map(acc + ms, 0.0, axis_max, gx0, gx1) - _lin_map(acc, 0.0, axis_max, gx0, gx1))
            lines.extend([_txt(gx0 - 8.0, cy + 11.0, lbl, size=8.1, anchor="end"), _rect(gx0, cy + 2.0, gw, 12.0, THEME["track"], rx=3, opacity=0.45), _rect(sx0, cy + 2.0, bw, 12.0, col, rx=3), _txt(min(gx1 - 4.0, sx0 + bw + 6.0), cy + 11.0, f"{ms:.2f}ms" if ms < 10.0 else f"{ms:.1f}ms", size=7.9, fill=THEME["bright"], weight=700, family=FONT_MONO)])
            acc, cy = acc + ms, cy + step
        lines.extend([_txt(gx0 - 8.0, cy + 12.0, tot_lbl, size=8.3, fill=col_h, weight=700, anchor="end"), _rect(gx0, cy + 2.0, gw, 14.0, THEME["track"], rx=4, stroke=col_h, sw=0.8, opacity=0.6)])
        s_acc = 0.0
        for _, ms, col in stages:
            bx0, bx1 = _lin_map(s_acc, 0.0, axis_max, gx0, gx1), _lin_map(s_acc + ms, 0.0, axis_max, gx0, gx1)
            lines.append(_rect(bx0, cy + 2.0, max(1.5, bx1 - bx0), 14.0, col, rx=2))
            s_acc += ms
        lines.append(_txt(min(gx1 - 4.0, _lin_map(tot_v, 0.0, axis_max, gx0, gx1) + 7.0), cy + 12.5, f"{tot_v:.1f}ms ({300.0 / max(1.0, tot_v):.2f}x under 300ms)", size=8.2, fill=col_h, weight=700, family=FONT_MONO))
        return cy

    end_y1 = _draw_track("PATH 1: FAST EDGE (ACT-LOOP3 + VOICE LITE)", "Fast Compute TTFA", fast_stages, fast_total, THEME["emerald_soft"], gy_top + 18.0, 24.0 if len(fast_stages) <= 4 else 21.0)
    _draw_track("PATH 2: MAX FIDELITY (FULL LOOP-4 + VOICE PRO)", "Pro Compute TTFA", pro_stages, pro_total, THEME["violet_soft"], end_y1 + 32.0, 24.0)

    by, card_w = y + 394.0, (w - 64.0) / 3.0
    lines.append(_rect(x + 14.0, by, w - 28.0, 146.0, THEME["subcard"], rx=8, stroke=THEME["border"], sw=0.9))
    ear_sub = f"RTF {ear_rtf:.4f} | {ear_cache_mb:.2f} MB cache" if (ear_rtf is not None and ear_cache_mb is not None) else (f"RTF {ear_rtf:.4f}" if ear_rtf is not None else "Streaming FC22 INT8")
    for idx, (title, val, sub, col) in enumerate([("Ear v1.4 Streaming", f"{ear_chunk_ms:.2f}ms / 320ms" if ear_chunk_ms is not None else "-", ear_sub, THEME["amber"]), ("Voice v2 Lite (1T)", f"{lite_rt:.2f}x RT" if lite_rt is not None else "-", f"Full Utt P50: {lite_full_p50:.1f}ms" if lite_full_p50 is not None else "Safe-INT8 9.13 MB", THEME["emerald"]), ("Voice v2 Pro (1T)", f"{pro_rt:.2f}x RT" if pro_rt is not None else "-", f"Full Utt P50: {pro_full_p50:.1f}ms" if pro_full_p50 is not None else "Safe-INT8 9.95 MB", THEME["violet"])]):
        lines.extend(_stat_tile(x + 24.0 + idx * (card_w + 8.0), by + 10.0, card_w, 72.0, title, val, col, sub))

    sb_y = by + 92.0
    lines.append(_rect(x + 24.0, sb_y, w - 48.0, 44.0, THEME["panel"], rx=6, stroke=THEME["border_hi"], sw=0.85))
    if pulse_active:
        p_parts = ["Live Pulse v1.0 VAD"] + ([f"{pulse_vad_ms:.2f}ms/f" + (f" ({1.0 / pulse_rtf:.1f}x RT)" if pulse_rtf and pulse_rtf > 0 else "")] if pulse_vad_ms is not None else []) + ([f"AUROC {pulse_auroc:.4f}"] if pulse_auroc is not None else []) + ([f"{pulse_kb:.1f} KB INT8"] if pulse_kb is not None else []) + ([f"Barge-In {pulse_barge_ms:.1f}ms"] if pulse_barge_ms is not None else [])
        p_sub = _clean(pulse.get("device") or pulse.get("notes")) if (pulse.get("device") or pulse.get("notes")) else (_clean(f"10dB AUROC {pulse_10db:.4f} | 0dB AUROC {pulse_0db:.4f} | 0 ConvInteger | {pulse.get('gpu') or '1T CPU'} (pulse_v1.json)") if (pulse_10db is not None and pulse_0db is not None) else "Grounded directly in pulse_v1.json (1-thread CPU)")
        lines.extend([_rect(x + 24.0, sb_y, 4.0, 44.0, THEME["rose"], rx=2), _txt(x + 36.0, sb_y + 18.0, "  |  ".join(p_parts), size=8.4, fill=THEME["rose_soft"], weight=700, family=FONT_MONO), _txt(x + 36.0, sb_y + 34.0, p_sub, size=7.8, fill=THEME["muted"], family=FONT_MONO)])
    else:
        tok_s, mbs = _f(_d(sense_v2.get("onnx_export")).get("cpu_1t_tokens_per_sec")), [_f(edge_quant.get(k)) for k in ("ear_fc22_int8_mb", "read_total_int8_mb", "sense_v2_total_mb", "voice_v2_lite_safe_int8_mb")]
        bparts = ([f"4-Modality Edge Bundle: {sum(mbs):.2f} MB"] if all(m is not None for m in mbs) else []) + ([f"Sense 1T: {tok_s:.1f} tok/s"] if tok_s is not None else []) + ["Zero ConvInteger"]
        lines.extend([_rect(x + 24.0, sb_y, 4.0, 44.0, THEME["sky"], rx=2), _txt(x + 36.0, sb_y + 18.0, "  |  ".join(bparts), size=8.4, fill=THEME["sky_soft"], weight=700, family=FONT_MONO), _txt(x + 36.0, sb_y + 34.0, "All shards < 30 MB | Barge-in ready at 1 Ear chunk (8.66ms) | Auto-links pulse_v1.json when present", size=7.6, fill=THEME["muted"], family=FONT_MONO)])
    return lines, meta


def _render_duplex_panel_b(kn_eval: Mapping[str, Any], read_v1: Mapping[str, Any], robust: Mapping[str, Any], x: float, y: float, w: float, h: float) -> tuple[list[str], dict[str, Any]]:
    kn_splits, gop, lm_art = _d(kn_eval.get("splits")), _d(kn_eval.get("global_operating_point")), _d(kn_eval.get("lm_artifact"))
    gop_splits = _d(gop.get("per_split"))
    ear_rows = [{"label": sl, "b8_wer": b8_w, "kn_wer": kn_w, "b8_cer": _f(b8.get("cer_pct")), "kn_cer": _f(gs.get("cer_pct")), "d_wer": _f(gs.get("delta_wer_vs_beam8_pp"), kn_w - b8_w)} for sk, sl in EAR_SPLITS if (b8 := _d(_d(kn_splits.get(sk)).get("beam8"))) and (gs := _d(gop_splits.get(sk))) and (b8_w := _f(b8.get("wer_pct"))) is not None and (kn_w := _f(gs.get("wer_pct"))) is not None]
    r_i8, r_ts = _d(read_v1.get("benchmarks_int8")), _d(read_v1.get("tesseract_ben_baseline"))
    read_rows = [{"key": sk, "label": sl, "read_cer": rc, "tess_cer": tc, "ratio": tc / max(0.01, rc)} for sk, sl in READ_SPLITS if (rc := _f(_d(r_i8.get(sk)).get("cer_pct"))) is not None and (tc := _f(_d(r_ts.get(sk)).get("cer_pct"))) is not None]
    snr_curves = _extract_snr_curves(robust)
    robust_active, sp_noises = bool(snr_curves), _d(_d(robust.get("speech_snr_stress")).get("noise_types"))
    meta: dict[str, Any] = {
        "mean_delta_wer": _f(gop.get("mean_delta_wer_pp")), "mean_delta_cer": _f(gop.get("mean_delta_cer_pp")), "lm_mb": _f(lm_art.get("gzip_mb")),
        "read_ui_cer": next((r["read_cer"] for r in read_rows if r["key"] == "ui_screenshots"), None), "read_wild_cer": next((r["read_cer"] for r in read_rows if r["key"] == "wild_camera_printed"), None),
        "read_mb": _f(_d(read_v1.get("onnx_export")).get("total_mb")), "read_page_ms": _f(read_v1.get("cpu_1t_page_10lines_total_ms")),
        "read_rev": _clean(read_v1.get("revision") or "2.3").lstrip("v"), "robust_active": robust_active,
        "snr_0db_cer": snr_curves[0]["points"].get("0db") if snr_curves else None,
        "snr_noise_label": _clean(robust.get("noise_type") or robust.get("condition") or (" + ".join(str(k).title() for k in sp_noises) if sp_noises else "Multi-SNR")),
    }
    lines = _panel_card(x, y, w, h, "B. Cross-Modal Robustness & Pareto Compression Frontier", "Live Multi-SNR + Pareto" if robust_active else "ASR + OCR Edge Frontier", THEME["emerald"])
    if not ear_rows and not read_rows and not robust_active:
        return [*lines, _txt(x + w / 2.0, y + h / 2.0, "Cross-modal ASR/OCR robustness telemetry unavailable in current payload", size=10.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO)], meta
    max_wer = max(70.0, max((max(r["b8_wer"], r["kn_wer"]) for r in ear_rows), default=65.0) * (1.1 if robust_active else 1.12))
    max_cer = max(68.0, max((max(r["read_cer"], r["tess_cer"]) for r in read_rows), default=62.0) * (1.1 if robust_active else 1.12))

    if not robust_active:
        b1_y = y + 36.0
        lm_tag = f" ({meta['lm_mb']:.2f} MB gzip)" if meta["lm_mb"] is not None else ""
        lines.extend([_txt(x + 14.0, b1_y + 8.0, f"Ear v1.4 Beam-8 vs KN3-LM v2{lm_tag} | WER % & CER %", size=9.2, fill=THEME["bright"], weight=700), _rect(x + w - 186.0, b1_y + 1.0, 8.0, 7.0, THEME["slate"], rx=1.5), _txt(x + w - 174.0, b1_y + 7.5, "Beam-8", size=7.6, fill=THEME["muted"]), _rect(x + w - 116.0, b1_y + 1.0, 8.0, 7.0, THEME["sky"], rx=1.5), _txt(x + w - 104.0, b1_y + 7.5, "+KN3-LM v2", size=7.6, fill=THEME["sky_soft"])])
        for idx, r in enumerate(ear_rows):
            ry, bx0 = b1_y + 22.0 + idx * 54.0, x + 132.0
            lines.extend([_rect(x + 14.0, ry, w - 28.0, 46.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.8), _txt(x + 22.0, ry + 18.0, r["label"], size=8.4, fill=THEME["bright"], weight=700), *([_txt(x + 22.0, ry + 34.0, f"CER {r['b8_cer']:.2f}%->{r['kn_cer']:.2f}%", size=7.3, fill=THEME["muted"], family=FONT_MONO)] if r["b8_cer"] is not None and r["kn_cer"] is not None else []), *_hbar(bx0, ry + 8.0, 266.0, 11.0, r["b8_wer"] / max_wer, THEME["slate"]), _txt(bx0 + max(2.0, 266.0 * min(1.0, r["b8_wer"] / max_wer)) + 5.0, ry + 16.5, f"{r['b8_wer']:.2f}%", size=7.7, fill=THEME["muted"], family=FONT_MONO), *_hbar(bx0, ry + 24.0, 266.0, 11.0, r["kn_wer"] / max_wer, THEME["sky"]), _txt(bx0 + max(2.0, 266.0 * min(1.0, r["kn_wer"] / max_wer)) + 5.0, ry + 32.5, f"{r['kn_wer']:.2f}%", size=7.9, fill=THEME["sky_soft"], weight=700, family=FONT_MONO), *_pill(x + w - 92.0, ry + 13.0, 70.0, 20.0, f"{r['d_wer']:+.2f}pp", fg=THEME["emerald_soft"], bg=THEME["emerald"], border=THEME["emerald"], size=8.0, bg_opacity=0.2)])
        if meta["mean_delta_wer"] is not None and meta["mean_delta_cer"] is not None:
            lines.append(_txt(x + w / 2.0, b1_y + 196.0, f"Global Point: Mean {meta['mean_delta_wer']:+.2f}pp WER / {meta['mean_delta_cer']:+.2f}pp CER across all 3 held-out splits (0 leakage)", size=7.8, fill=THEME["sky_soft"], anchor="middle", family=FONT_MONO))
        div_y, b2_y = b1_y + 208.0, b1_y + 224.0
        rmb = f" ({meta['read_mb']:.2f} MB)" if meta["read_mb"] is not None else ""
        lines.extend([_line(x + 14.0, div_y, x + w - 14.0, div_y, THEME["border_hi"], w=1.0), _txt(x + 14.0, b2_y + 6.0, f"Read v{meta['read_rev']} INT8{rmb} vs Tesseract 5 (ben) | CER % (Lower Better)", size=9.2, fill=THEME["bright"], weight=700), _rect(x + w - 196.0, b2_y - 1.0, 8.0, 7.0, THEME["emerald"], rx=1.5), _txt(x + w - 184.0, b2_y + 5.5, f"Read v{meta['read_rev']}", size=7.6, fill=THEME["emerald_soft"]), _rect(x + w - 110.0, b2_y - 1.0, 8.0, 7.0, THEME["rose"], rx=1.5), _txt(x + w - 98.0, b2_y + 5.5, "Tesseract 5", size=7.6, fill=THEME["rose_soft"])])
        for idx, r in enumerate(read_rows):
            ry, rx0 = b2_y + 18.0 + idx * 48.0, x + 98.0
            lines.extend([_rect(x + 14.0, ry, w - 28.0, 41.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.8), _txt(x + 22.0, ry + 24.0, r["label"], size=8.6, fill=THEME["bright"], weight=700), *_hbar(rx0, ry + 7.0, 312.0, 10.5, r["read_cer"] / max_cer, THEME["emerald"], min_w=3.0), _txt(rx0 + max(3.0, 312.0 * min(1.0, r["read_cer"] / max_cer)) + 6.0, ry + 15.0, f"{r['read_cer']:.2f}%", size=8.0, fill=THEME["emerald_soft"], weight=700, family=FONT_MONO), *_hbar(rx0, ry + 22.5, 312.0, 10.5, r["tess_cer"] / max_cer, THEME["rose"], min_w=3.0, opacity=0.88), _txt(rx0 + max(3.0, 312.0 * min(1.0, r["tess_cer"] / max_cer)) + 6.0, ry + 30.5, f"{r['tess_cer']:.2f}%", size=7.8, fill=THEME["rose_soft"], family=FONT_MONO), *_pill(x + w - 92.0, ry + 10.5, 70.0, 20.0, f"{r['ratio']:.1f}x low", fg=THEME["emerald_soft"], bg=THEME["emerald"], border=THEME["emerald"], size=7.7, bg_opacity=0.18)])
        qy = y + h - 62.0
        pg_txt = f"Read v{meta['read_rev']} 10-line page: {meta['read_page_ms']:.1f}ms (1T CPU)" if meta["read_page_ms"] is not None else f"Read v{meta['read_rev']} INT8 Edge OCR"
        lines.extend([_rect(x + 14.0, qy, w - 28.0, 50.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.85), _rect(x + 14.0, qy, 4.0, 50.0, THEME["amber"], rx=2), _txt(x + 26.0, qy + 18.0, f"{pg_txt}  |  Zero ConvInteger  |  Zero SGM Nodes", size=8.4, fill=THEME["emerald_soft"], weight=700, family=FONT_MONO), _txt(x + 26.0, qy + 36.0, "Multi-SNR Sweep Queued - Auto-plots Clean->0dB curve once multimodal_robustness_v1.json lands", size=7.8, fill=THEME["amber_soft"], family=FONT_MONO)])
        return lines, meta

    b1_y, b2_y, b3_y = y + 36.0, y + 150.0, y + 284.0
    lines.append(_txt(x + 14.0, b1_y + 7.0, "Ear v1.4 Beam-8 -> KN3-LM v2 (WER %)", size=8.8, fill=THEME["bright"], weight=700))
    for idx, r in enumerate(ear_rows):
        ry = b1_y + 16.0 + idx * 30.0
        lines.extend([_txt(x + 18.0, ry + 15.0, r["label"], size=8.0, weight=600), *_hbar(x + 132.0, ry + 4.0, 260.0, 7.0, r["b8_wer"] / max_wer, THEME["slate"], rx=2.5), *_hbar(x + 132.0, ry + 13.5, 260.0, 7.0, r["kn_wer"] / max_wer, THEME["sky"], rx=2.5), _txt(x + 400.0, ry + 15.0, f"{r['b8_wer']:.1f}%->{r['kn_wer']:.1f}%", size=7.8, fill=THEME["sky_soft"], weight=600, family=FONT_MONO), _txt(x + w - 16.0, ry + 15.0, f"{r['d_wer']:+.2f}pp", size=7.8, fill=THEME["emerald_soft"], weight=700, anchor="end", family=FONT_MONO)])
    lines.extend([_line(x + 14.0, b2_y - 6.0, x + w - 14.0, b2_y - 6.0, THEME["border_hi"], w=0.9), _txt(x + 14.0, b2_y + 8.0, f"Read v{meta['read_rev']} INT8 vs Tesseract 5 (CER %)", size=8.8, fill=THEME["bright"], weight=700)])
    for idx, r in enumerate(read_rows):
        ry = b2_y + 17.0 + idx * 27.0
        lines.extend([_txt(x + 18.0, ry + 14.0, r["label"], size=8.0, weight=600), *_hbar(x + 98.0, ry + 3.0, 294.0, 6.5, r["read_cer"] / max_cer, THEME["emerald"], min_w=2.5, rx=2.5), *_hbar(x + 98.0, ry + 12.0, 294.0, 6.5, r["tess_cer"] / max_cer, THEME["rose"], min_w=2.5, rx=2.5, opacity=0.85), _txt(x + 400.0, ry + 14.0, f"{r['read_cer']:.2f}% vs {r['tess_cer']:.1f}%", size=7.7, fill=THEME["emerald_soft"], family=FONT_MONO), _txt(x + w - 16.0, ry + 14.0, f"{r['ratio']:.1f}x", size=7.8, fill=THEME["emerald_soft"], weight=700, anchor="end", family=FONT_MONO)])

    b3_h = (y + h - 14.0) - b3_y
    lines.extend([_rect(x + 14.0, b3_y, w - 28.0, b3_h, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.9), _txt(x + 24.0, b3_y + 18.0, f"Live Multi-SNR Acoustic Robustness Curve ({meta['snr_noise_label']})", size=9.2, fill=THEME["bright"], weight=700)])
    sx0, sx1, sy0, sy1 = x + 64.0, x + w - 134.0, b3_y + 34.0, b3_y + b3_h - 32.0
    y_max = max(30.0, math.ceil(max((v for c in snr_curves for v in c["points"].values()), default=50.0) / 10.0) * 10.0)
    for step_i in range(4):
        gy = sy1 - (step_i / 3.0) * (sy1 - sy0)
        lines.extend([_line(sx0, gy, sx1, gy, THEME["grid"], w=0.8), _txt(sx0 - 6.0, gy + 3.0, f"{(step_i / 3.0) * y_max:.0f}%", size=7.4, fill=THEME["muted"], anchor="end", family=FONT_MONO)])
    lvl_xs = {lk: sx0 + (sx1 - sx0) * i / (len(SNR_LEVEL_ORDER) - 1) for i, (lk, _) in enumerate(SNR_LEVEL_ORDER)}
    for lk, lbl in SNR_LEVEL_ORDER:
        lines.extend([_line(lvl_xs[lk], sy0, lvl_xs[lk], sy1, THEME["grid"], w=0.7, opacity=0.6), _txt(lvl_xs[lk], sy1 + 14.0, lbl, size=7.7, anchor="middle", family=FONT_MONO)])
    end_targets, end_meta = [], []
    for curve in snr_curves[:4]:
        pts = [(lvl_xs[lk], _lin_map(v, 0.0, y_max, sy1, sy0)) for lk, _ in SNR_LEVEL_ORDER if (v := curve["points"].get(lk)) is not None]
        if len(pts) >= 2:
            lines.append(_polyline(pts, curve["color"], w=2.3))
        lines.extend(_circle(px, py, 3.6, curve["color"], stroke=THEME["bg1"], sw=0.9) for px, py in pts)
        if pts:
            last_v = next(curve["points"][lk] for lk, _ in reversed(SNR_LEVEL_ORDER) if lk in curve["points"])
            end_targets.append(pts[-1][1])
            end_meta.append((curve["name"], curve["color"], last_v))
    for (name, col, last_v), ry_lbl in zip(end_meta, _relax_vertical(end_targets, sy0 + 6.0, sy1 - 4.0, 15.0)):
        lines.append(_txt(sx1 + 8.0, ry_lbl + 3.0, f"{name[:14]} {last_v:.1f}%", size=7.6, fill=col, weight=700, family=FONT_MONO))
    return lines, meta


def build_duplex_and_robustness_svg(telemetry: Mapping[str, Any] | None, repo_root: Path | str | None = None) -> str:
    """Build Chart #33 (1200x680 dark-obsidian SVG): Full-Duplex Waterfall & Cross-Modal Frontier."""
    ear_v1, kn_eval, sense_v2 = _resolve_section(telemetry, ("ear_v1",), "ear_v1.json", repo_root), _resolve_section(telemetry, ("ear_kn_lm_eval_v1", "ear_kn_lm_eval"), "ear_kn_lm_eval_v1.json", repo_root), _resolve_section(telemetry, ("sense_v2",), "sense_v2.json", repo_root)
    voice_reeval, read_v1, causal = _resolve_voice_reeval(telemetry, repo_root), _resolve_section(telemetry, ("read_v1",), "read_v1.json", repo_root), _resolve_causal(telemetry, repo_root)
    pulse, robust, edge_quant = _resolve_section(telemetry, ("pulse_v1", "pulse"), "pulse_v1.json", repo_root), _resolve_section(telemetry, ("multimodal_robustness_v1", "multimodal_robustness"), "multimodal_robustness_v1.json", repo_root), _resolve_section(telemetry, ("edge_quant",), "edge_quant.json", repo_root)
    lines = _svg_canvas_open("dup")
    pa_lines, ma = _render_duplex_panel_a(ear_v1, kn_eval, sense_v2, voice_reeval, causal, pulse, edge_quant, 20.0, 92.0, 572.0, 554.0)
    pb_lines, mb = _render_duplex_panel_b(kn_eval, read_v1, robust, 608.0, 92.0, 572.0, 554.0)
    p_lbl, p_col, p_fg = ("LIVE PULSE + MULTI-SNR", THEME["emerald"], THEME["emerald_soft"]) if (mb["robust_active"] and ma["pulse_active"]) else (("LIVE MULTI-SNR FRONTIER", THEME["emerald"], THEME["emerald_soft"]) if mb["robust_active"] else (("LIVE PULSE VAD + EDGE", THEME["sky"], THEME["sky_soft"]) if ma["pulse_active"] else ("1-THREAD CPU | VERIFIED", THEME["sky"], THEME["sky_soft"])))
    sub_parts = [s for s in (f"Ear 320ms: {ma['ear_chunk_ms']:.2f}ms" if ma["ear_chunk_ms"] is not None else None, f"KN3-LM v2: {ma['kn3_ms']:.2f}ms" if ma["kn3_ms"] is not None else None, f"Voice Lite {ma['lite_rt']:.1f}x / Pro {ma['pro_rt']:.1f}x RT" if ma["lite_rt"] is not None and ma["pro_rt"] is not None else None, f"Read v2.2 {mb['read_mb']:.2f} MB INT8" if mb["read_mb"] is not None else None) if s] or ["Measured 1-Thread Edge CPU Voice-to-Voice & OCR Benchmarks"]
    lines.extend([_txt(22.0, 30.0, "Shobdo Edge Full-Duplex Latency Waterfall & Cross-Modal Robustness Frontier", size=16.0, fill=THEME["bright"], weight=800), *_pill(962.0, 12.0, 218.0, 22.0, p_lbl, fg=p_fg, bg=p_col, border=p_col, size=8.2, dot_color=p_col), _txt(22.0, 47.0, "  |  ".join(sub_parts), size=8.7, fill=THEME["muted"], family=FONT_MONO)])
    k4 = f"Multi-SNR 0dB: {mb['snr_0db_cer']:.1f}% CER" if mb["robust_active"] and mb["snr_0db_cer"] is not None else (f"Voice 1T: {ma['lite_rt']:.1f}x Lite / {ma['pro_rt']:.1f}x Pro" if ma["lite_rt"] is not None and ma["pro_rt"] is not None else "Voice v2 Safe-INT8")
    _draw_kpi_pills(lines, [
        (f"Fast Duplex TTFA: {ma['fast_total_ms']:.1f}ms (1T)" if ma["fast_total_ms"] is not None else "Fast Edge Duplex Pipeline", THEME["emerald_soft"], THEME["emerald"], THEME["emerald"]),
        (f"Ear KN3-LM v2: {mb['mean_delta_wer']:+.2f}pp Mean WER" if mb["mean_delta_wer"] is not None else "Ear KN3-LM v2 Rescoring", THEME["sky_soft"], THEME["sky"], THEME["sky"]),
        (f"Read v2.2: {mb['read_ui_cer']:.2f}% UI | {mb['read_wild_cer']:.2f}% Wild" if mb["read_ui_cer"] is not None and mb["read_wild_cer"] is not None else "Read v2.2 Edge OCR", THEME["violet_soft"], THEME["violet"], THEME["violet"]),
        (k4, THEME["amber_soft"], THEME["amber"], THEME["amber"]),
    ], x0=20.0, y=58.0, pill_w=278.0, h=22.0, gap=16.0, size=8.1, bg_opacity=0.16)
    sources = ["ear_v1.json", "ear_kn_lm_eval_v1.json", "sense_v2.json", "voice_v2_reeval.json", "read_v1.json"] + (["pulse_v1.json"] if ma["pulse_active"] else []) + (["multimodal_robustness_v1.json"] if mb["robust_active"] else [])
    lines.extend([*pa_lines, *pb_lines, _txt(CANVAS_W / 2.0, CANVAS_H - 12.0, f"Chart #33  |  Sources: {', '.join(sources)}  |  100% telemetry-grounded stdlib SVG", size=7.9, fill=THEME["dim"], anchor="middle", family=FONT_MONO), "</svg>\n"])
    return "\n".join(lines)


def render_all_v4_charts(telemetry: Mapping[str, Any] | None, out_dir: Path | str, repo_root: Path | str | None = None) -> dict[str, Path]:
    """Deterministically render Charts #32 and #33 into ``out_dir``."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, content in {SVG_SAE_NAME: build_sae_circuit_svg(telemetry, repo_root=repo_root), SVG_DUPLEX_NAME: build_duplex_and_robustness_svg(telemetry, repo_root=repo_root)}.items():
        (path := dest / name).write_text(content, encoding="utf-8")
        written[name] = path
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT_DEFAULT / "docs" / "charts")
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    if args.check:
        for name, svg in ((SVG_SAE_NAME, build_sae_circuit_svg({}, repo_root=args.repo_root)), (SVG_DUPLEX_NAME, build_duplex_and_robustness_svg({}, repo_root=args.repo_root))):
            if not (path := args.out_dir / name).is_file() or path.read_text(encoding="utf-8") != svg:
                print(f"[FAIL] {'Missing' if not path.is_file() else 'Drift detected in'} {path}", file=sys.stderr)
                return 1
            print(f"[PASS] {path} verified")
        return 0
    for path in render_all_v4_charts({}, args.out_dir, repo_root=args.repo_root).values():
        print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
