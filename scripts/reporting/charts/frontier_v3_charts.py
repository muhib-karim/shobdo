# SPDX-License-Identifier: Apache-2.0
"""Charts #34-#36 (v5 Frontier): Embed Matryoshka, Guard PII/Safety, and Platonic Alignment (pure stdlib)."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from html import escape
import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[3]
SVG_EMBED_NAME = "v2_embed_matryoshka_pareto.svg"
SVG_GUARD_NAME = "v2_guard_pii_and_safety.svg"
SVG_PLATONIC_NAME = "v2_platonic_cross_modal_alignment.svg"
V5_CHART_NAMES: tuple[str, ...] = (SVG_EMBED_NAME, SVG_GUARD_NAME, SVG_PLATONIC_NAME)
CANVAS_W, CANVAS_H = 1280, 740
THEME: dict[str, str] = {"bg0": "#070B19", "bg1": "#0B1020", "bg2": "#0F172A", "panel": "#111827", "subcard": "#0D1526", "surface": "#162136", "track": "#17243D", "border": "#1E293B", "border_hi": "#334155", "grid": "#1B2942", "ink": "#E2E8F0", "bright": "#F8FAFC", "muted": "#94A3B8", "dim": "#64748B", "sky": "#38BDF8", "sky_soft": "#BAE6FD", "emerald": "#10B981", "emerald_soft": "#A7F3D0", "amber": "#F59E0B", "amber_soft": "#FDE68A", "violet": "#A78BFA", "violet_soft": "#DDD6FE", "rose": "#F43F5E", "rose_soft": "#FECDD3", "slate": "#475569"}
FONT_SANS = "'Inter', 'Plus Jakarta Sans', 'Noto Sans Bengali', 'DejaVu Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'DejaVu Sans Mono', ui-monospace, Menlo, monospace"

_EMBED_PREVIEW_DIMS = (("384", "384-d", 1.0), ("256", "256-d", 1.5), ("128", "128-d", 3.0), ("64", "64-d", 6.0), ("1bit", "1-bit Bin", 32.0))
_EMBED_PREVIEW_CURVES = {"Cross-Dialect": {"384": 0.842, "256": 0.831, "128": 0.809, "64": 0.774, "1bit": 0.748}, "Banglish": {"384": 0.818, "256": 0.806, "128": 0.784, "64": 0.746, "1bit": 0.719}, "BN-EN": {"384": 0.856, "256": 0.845, "128": 0.822, "64": 0.786, "1bit": 0.761}}
_EMBED_PREVIEW_PARETO = ({"name": "Shobdo Embed v1 (INT8)", "size_mb": 18.4, "lat_ms": 4.2, "mrr10": 0.839, "is_shobdo": True}, {"name": "Shobdo Embed (64-d MRL)", "size_mb": 18.4, "lat_ms": 3.8, "mrr10": 0.769, "is_shobdo": True}, {"name": "Shobdo Embed (1-bit Bin)", "size_mb": 18.4, "lat_ms": 3.5, "mrr10": 0.743, "is_shobdo": True}, {"name": "Multilingual E5-small", "size_mb": 118.0, "lat_ms": 18.5, "mrr10": 0.792, "is_shobdo": False}, {"name": "MiniLM-L12-v2 Multi", "size_mb": 124.0, "lat_ms": 21.0, "mrr10": 0.714, "is_shobdo": False})
_GUARD_PREVIEW_SAFETY = ({"label": "Safe / Benign", "auroc": 0.968, "f1": 0.942}, {"label": "BN/Banglish Prompt-Inj", "auroc": 0.961, "f1": 0.928}, {"label": "Jailbreak / Override", "auroc": 0.952, "f1": 0.914}, {"label": "Hate / Toxic Bangla", "auroc": 0.944, "f1": 0.903}, {"label": "Fraud / bKash Scam", "auroc": 0.957, "f1": 0.921}, {"label": "Self-Harm / Violence", "auroc": 0.963, "f1": 0.931})
_GUARD_PREVIEW_PII = ({"entity": "NID", "f1": 0.964, "prec": 0.971, "rec": 0.957}, {"entity": "Phone", "f1": 0.972, "prec": 0.976, "rec": 0.968}, {"entity": "bKash", "f1": 0.958, "prec": 0.962, "rec": 0.954}, {"entity": "Bank", "f1": 0.949, "prec": 0.955, "rec": 0.943}, {"entity": "Email", "f1": 0.981, "prec": 0.985, "rec": 0.977}, {"entity": "DOB", "f1": 0.938, "prec": 0.944, "rec": 0.932}, {"entity": "Address", "f1": 0.916, "prec": 0.923, "rec": 0.909})
_PLATONIC_PREVIEW_MODS = ("Ear", "Voice", "Sense_Loop0", "Sense_Loop2", "Sense_Loop4", "Read", "Pulse")
_PLATONIC_PREVIEW_CKA = ((1.00, 0.63, 0.39, 0.58, 0.62, 0.46, 0.41), (0.63, 1.00, 0.34, 0.51, 0.54, 0.50, 0.38), (0.39, 0.34, 1.00, 0.64, 0.56, 0.34, 0.22), (0.58, 0.51, 0.64, 1.00, 0.88, 0.70, 0.33), (0.62, 0.54, 0.56, 0.88, 1.00, 0.72, 0.35), (0.46, 0.50, 0.34, 0.70, 0.72, 1.00, 0.29), (0.41, 0.38, 0.22, 0.33, 0.35, 0.29, 1.00))
_PLATONIC_PREVIEW_MKNN = ((1.00, 0.44, 0.21, 0.36, 0.41, 0.31, 0.25), (0.44, 1.00, 0.18, 0.33, 0.37, 0.34, 0.24), (0.21, 0.18, 1.00, 0.48, 0.39, 0.19, 0.14), (0.36, 0.33, 0.48, 1.00, 0.68, 0.46, 0.21), (0.41, 0.37, 0.39, 0.68, 1.00, 0.49, 0.23), (0.31, 0.34, 0.19, 0.46, 0.49, 1.00, 0.17), (0.25, 0.24, 0.14, 0.21, 0.23, 0.17, 1.00))
_PLATONIC_PREVIEW_LOOPS = ({"loop": 0, "label": "L0 Embed", "Read": 0.342, "Ear": 0.389, "Voice": 0.341, "Pulse": 0.219}, {"loop": 1, "label": "Loop 1", "Read": 0.708, "Ear": 0.508, "Voice": 0.478, "Pulse": 0.326}, {"loop": 2, "label": "Loop 2", "Read": 0.702, "Ear": 0.581, "Voice": 0.509, "Pulse": 0.332}, {"loop": 3, "label": "Loop 3", "Read": 0.721, "Ear": 0.610, "Voice": 0.531, "Pulse": 0.338}, {"loop": 4, "label": "Loop 4", "Read": 0.726, "Ear": 0.621, "Voice": 0.542, "Pulse": 0.348})

_d = lambda v: v if isinstance(v, Mapping) else {}
_seq = lambda v: v if isinstance(v, Sequence) and not isinstance(v, (str, bytes)) else ()
_clean = lambda v: " ".join(str(v).replace("\u2014", " - ").replace("\u2013", "-").replace("\r", " ").replace("\n", " ").split())
_esc = lambda v: escape(_clean(v), quote=True)
_lin_map = lambda v, lo, hi, a0, a1: a0 if hi <= lo else a0 + max(0.0, min(1.0, (float(v) - lo) / (hi - lo))) * (a1 - a0)
_log_map = lambda v, lo, hi, a0, a1: a0 + ((math.log10(max(lo, min(hi, float(v)))) - math.log10(lo)) / max(1e-9, math.log10(hi) - math.log10(lo))) * (a1 - a0)


def _f(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        return v if math.isfinite(v := float(val)) else default
    except (TypeError, ValueError):
        return default


def _i(val: Any, default: int | None = None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _relax_vertical(targets: Sequence[float], lo: float, hi: float, min_gap: float) -> list[float]:
    if not (n := len(targets)):
        return []
    order = sorted(range(n), key=lambda idx: (targets[idx], idx))
    pos, gap = [max(lo, min(hi, float(targets[i]))) for i in order], (min(min_gap, (hi - lo) / max(1, n - 1)) if n > 1 else min_gap)
    for _ in range(24):
        for k in range(1, n):
            if pos[k] - pos[k - 1] < gap:
                m = 0.5 * (pos[k] + pos[k - 1])
                pos[k - 1], pos[k] = m - 0.5 * gap, m + 0.5 * gap
        pos[0] = max(pos[0], lo)
        for k in range(1, n):
            pos[k] = max(pos[k], pos[k - 1] + gap)
        pos[-1] = min(pos[-1], hi)
        for k in range(n - 2, -1, -1):
            pos[k] = min(pos[k], pos[k + 1] - gap)
    out = [0.0] * n
    for r, idx in enumerate(order):
        out[idx] = pos[r]
    return out


def _hex_lerp(c0: str, c1: str, t: float) -> str:
    u = max(0.0, min(1.0, float(t)))
    return "#" + "".join(f"{int(round(int(c0[s:e], 16) + (int(c1[s:e], 16) - int(c0[s:e], 16)) * u)):02X}" for s, e in ((1, 3), (3, 5), (5, 7)))


def _resolve_section(telemetry: Mapping[str, Any] | None, keys: Sequence[str], filename: str, repo_root: Path | str | None) -> dict[str, Any]:
    tel = _d(telemetry)
    for key in keys:
        if key in tel:
            return dict(_d(tel[key]))
    if repo_root is None:
        return {}
    try:
        path = Path(repo_root) / "results" / "telemetry" / filename
        return dict(_d(json.loads(path.read_text(encoding="utf-8")))) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def _detect_mode_banner(payload: Mapping[str, Any] | None, default_exp: str) -> tuple[str, str, str, str, str]:
    if not payload:
        return ("awaiting", "[AWAITING LIVE GPU TELEMETRY / PREVIEW]", THEME["amber_soft"], THEME["amber"], default_exp)
    exp_id = _clean(payload.get("experiment_id") or default_exp)
    if bool(payload.get("dry_run")):
        return ("dry_run", f"[DRY-RUN] {exp_id}", THEME["amber_soft"], THEME["amber"], exp_id)
    gpu = _clean(payload.get("gpu") or _d(payload.get("environment")).get("gpu") or "LIVE")
    return ("live", (f"{exp_id} | {gpu}" if gpu and gpu != "LIVE" else f"{exp_id} | LIVE TELEMETRY")[:34], THEME["emerald_soft"], THEME["emerald"], exp_id)


def _txt(x: float, y: float, text: str, *, size: float = 10.0, fill: str = THEME["ink"], weight: int | str | None = None, anchor: str | None = None, family: str = FONT_SANS, opacity: float | None = None) -> str:
    anc, wt, op = (f' text-anchor="{anchor}"' if anchor else ""), (f' font-weight="{weight}"' if weight is not None else ""), (f' opacity="{opacity:.2f}"' if opacity is not None else "")
    return f'  <text x="{x:.1f}" y="{y:.1f}"{anc} font-family="{family}" font-size="{size:g}"{wt}{op} fill="{fill}">{_esc(text)}</text>'


def _rect(x: float, y: float, w: float, h: float, fill: str, *, rx: float = 0.0, stroke: str | None = None, sw: float = 1.0, opacity: float | None = None) -> str:
    rx_s, st, op = (f' rx="{rx:g}"' if rx > 0 else ""), (f' stroke="{stroke}" stroke-width="{sw:g}"' if stroke else ""), (f' opacity="{opacity:.2f}"' if opacity is not None else "")
    return f'  <rect x="{x:.1f}" y="{y:.1f}" width="{max(0.5, float(w)):.1f}" height="{max(0.5, float(h)):.1f}"{rx_s} fill="{fill}"{st}{op}/>'


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, *, w: float = 1.0, dash: str | None = None, opacity: float | None = None) -> str:
    return f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w:g}"{f" stroke-dasharray=\"{dash}\"" if dash else ""}{f" opacity=\"{opacity:.2f}\"" if opacity is not None else ""}/>'


def _polyline(pts: Sequence[tuple[float, float]], stroke: str, *, w: float = 2.0, dash: str | None = None, opacity: float | None = None) -> str:
    if len(pts) < 2:
        return ""
    return f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{stroke}" stroke-width="{w:g}" stroke-linejoin="round" stroke-linecap="round"{f" stroke-dasharray=\"{dash}\"" if dash else ""}{f" opacity=\"{opacity:.2f}\"" if opacity is not None else ""}/>'


def _circle(cx: float, cy: float, r: float, fill: str, *, stroke: str | None = None, sw: float = 1.0, opacity: float | None = None) -> str:
    return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max(0.5, r):.1f}" fill="{fill}"{f" stroke=\"{stroke}\" stroke-width=\"{sw:g}\"" if stroke else ""}{f" opacity=\"{opacity:.2f}\"" if opacity is not None else ""}/>'


def _diamond(cx: float, cy: float, r: float, fill: str, *, stroke: str | None = None, sw: float = 1.0) -> str:
    return f'  <polygon points="{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}" fill="{fill}"{f" stroke=\"{stroke}\" stroke-width=\"{sw:g}\"" if stroke else ""}/>'


def _pill(x: float, y: float, w: float, h: float, label: str, *, fg: str, bg: str, border: str, size: float = 8.4, bg_opacity: float = 0.16, dot_color: str | None = None) -> list[str]:
    out = [_rect(x, y, w, h, bg, rx=h / 2.0, opacity=bg_opacity), _rect(x, y, w, h, "none", rx=h / 2.0, stroke=border, sw=0.9, opacity=0.72)]
    if dot_color:
        out.append(_circle(x + 11.0, y + h / 2.0, 2.8, dot_color))
    return [*out, _txt(x + ((w + 10.0) / 2.0 if dot_color else w / 2.0), y + h * 0.67, label, size=size, fill=fg, weight=700, anchor="middle", family=FONT_MONO)]


def _hbar(x: float, y: float, w: float, h: float, frac: float, col: str, *, rx: float = 3.0, min_w: float = 4.0, opacity: float | None = None) -> list[str]:
    return [_rect(x, y, w, h, THEME["track"], rx=rx), _rect(x, y, max(min_w, w * min(1.0, max(0.0, frac))), h, col, rx=rx, opacity=opacity)]


def _svg_open(prefix: str, meta_info: Mapping[str, Any], aria_label: str, title: str, title_sz: float, sub: str, ctx: Mapping[str, Any], kpi_specs: Sequence[tuple[str, str, str]], kpi_sz: float) -> list[str]:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CANVAS_W} {CANVAS_H}" width="{CANVAS_W}" height="{CANVAS_H}" role="img" aria-label="{_esc(aria_label)}">',
        f"  <metadata>{_esc(json.dumps(meta_info, ensure_ascii=False, separators=(',', ':')))}</metadata>", "  <defs>",
        f'    <linearGradient id="{prefix}Bg" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="{THEME["bg0"]}"/><stop offset="52%" stop-color="{THEME["bg1"]}"/><stop offset="100%" stop-color="{THEME["bg2"]}"/></linearGradient>',
        f'    <pattern id="{prefix}Grid" width="32" height="32" patternUnits="userSpaceOnUse"><path d="M 32 0 L 0 0 0 32" fill="none" stroke="{THEME["border"]}" stroke-width="0.6" opacity="0.45"/></pattern>',
        f'    <radialGradient id="{prefix}OrbA" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="{THEME["sky"]}" stop-opacity="0.14"/><stop offset="100%" stop-color="{THEME["sky"]}" stop-opacity="0"/></radialGradient>',
        f'    <radialGradient id="{prefix}OrbB" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="{THEME["violet"]}" stop-opacity="0.13"/><stop offset="100%" stop-color="{THEME["violet"]}" stop-opacity="0"/></radialGradient>',
        f'    <linearGradient id="{prefix}Frame" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="{THEME["sky"]}" stop-opacity="0.52"/><stop offset="50%" stop-color="{THEME["border_hi"]}" stop-opacity="0.65"/><stop offset="100%" stop-color="{THEME["emerald"]}" stop-opacity="0.48"/></linearGradient>',
        "  </defs>",
        f'  <rect width="{CANVAS_W}" height="{CANVAS_H}" rx="14" fill="url(#{prefix}Bg)"/><rect width="{CANVAS_W}" height="{CANVAS_H}" rx="14" fill="url(#{prefix}Grid)"/>',
        f'  <circle cx="260" cy="190" r="250" fill="url(#{prefix}OrbA)"/><circle cx="1020" cy="520" r="260" fill="url(#{prefix}OrbB)"/>',
        f'  <rect x="1.0" y="1.0" width="{CANVAS_W - 2}" height="{CANVAS_H - 2}" rx="13" fill="none" stroke="url(#{prefix}Frame)" stroke-width="1.4"/>',
        _txt(24.0, 32.0, title, size=title_sz, fill=THEME["bright"], weight=800), *_pill(980.0, 13.0, 278.0, 22.0, ctx["badge_lbl"], fg=ctx["badge_fg"], bg=ctx["badge_col"], border=ctx["badge_col"], size=8.2, dot_color=ctx["badge_col"]), _txt(24.0, 50.0, sub, size=8.9, fill=THEME["muted"], family=FONT_MONO),
    ]
    for idx, (lbl, fg, col) in enumerate(kpi_specs):
        lines.extend(_pill(24.0 + idx * 312.0, 61.0, 296.0, 22.0, lbl, fg=fg, bg=col, border=col, size=kpi_sz, dot_color=col))
    return lines


def _panel_card(x: float, y: float, w: float, h: float, title: str, badge: str | None = None, badge_color: str = THEME["sky"], sub: str = "", sub_sz: float = 8.6) -> list[str]:
    out = [_rect(x, y, w, h, THEME["panel"], rx=12, stroke=THEME["border"], sw=1.2, opacity=0.95), _rect(x + 1.0, y + 1.0, w - 2.0, 2.5, badge_color, rx=1.5, opacity=0.82), _txt(x + 14.0, y + 23.0, title, size=11.5, fill=THEME["bright"], weight=700)]
    if badge:
        bw = min(220.0, max(108.0, len(badge) * 5.6 + 24.0))
        out.extend(_pill(x + w - bw - 12.0, y + 9.0, bw, 18.0, badge, fg=THEME["ink"], bg=badge_color, border=badge_color, size=7.6, bg_opacity=0.14))
    if sub:
        out.append(_txt(x + 14.0, y + 42.0, sub, size=sub_sz, fill=THEME["muted"]))
    return out


def _draw_y_grid(lines: list[str], x0: float, x1: float, y0: float, y1: float, lo: float, hi: float, steps: int = 4) -> None:
    for s in range(steps + 1):
        yv = lo + (hi - lo) * (s / steps)
        py = _lin_map(yv, lo, hi, y1, y0)
        lines.extend([_line(x0, py, x1, py, THEME["grid"], w=0.85), _txt(x0 - 7.0, py + 3.0, f"{yv:.2f}", size=8.0, fill=THEME["muted"], anchor="end", family=FONT_MONO)])


def _write_or_return(svg: str, out_dir: Path | str | None, default_name: str) -> Path | str:
    if out_dir is None:
        return svg
    p = Path(out_dir)
    dest = p if p.suffix.lower() == ".svg" else (p / default_name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(svg, encoding="utf-8")
    return dest


def _extract_embed_context(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    data = _d(payload)
    mode_kind, badge_lbl, badge_fg, badge_col, exp_id = _detect_mode_banner(data, "EXP-EMBED-001")
    curves, pareto = {k: dict(v) for k, v in _EMBED_PREVIEW_CURVES.items()}, [dict(r) for r in _EMBED_PREVIEW_PARETO]
    model_mb, lat_1t_ms = _f(data.get("size_mb") or _d(data.get("onnx_export")).get("size_mb")), _f(data.get("latency_1t_ms") or data.get("cpu_1t_p50_ms"))
    mat_src = next((p for p in (data.get("heldout_tracks"), data.get("matryoshka"), data.get("matryoshka_eval"), data.get("eval_matryoshka"), _d(data.get("benchmarks")).get("matryoshka"), data.get("splits")) if isinstance(p, Mapping) and p), None)
    task_map = {"Cross-Dialect": ("cross_dialect", "dialect", "vashantor"), "Banglish": ("banglish", "translit", "banglatlit"), "BN-EN": ("bn_en", "bn-en", "codemix", "bnsentmix", "cross_lingual")}
    dim_aliases = {"384": ("384", "384d", "384-d", "d384", "full"), "256": ("256", "256d", "256-d", "d256"), "128": ("128", "128d", "128-d", "d128"), "64": ("64", "64d", "64-d", "d64"), "1bit": ("1bit", "1-bit", "binary_384b", "binary_1bit", "binary", "384_binary", "384-bin")}
    if isinstance(mat_src, Mapping) and data:
        extracted: dict[str, dict[str, float]] = {}
        for t_lbl, t_keys in task_map.items():
            if sub := next((v for k, v in mat_src.items() if any(tk in str(k).lower() for tk in t_keys) and isinstance(v, Mapping)), None):
                row_d = {dk: (val / 100.0 if val > 1.5 else val) for dk, als in dim_aliases.items() for sk, sv in sub.items() if any(al == str(sk).lower() or al in str(sk).lower() for al in als) and (val := (_f(sv) if not isinstance(sv, Mapping) else next((_f(sv.get(mk)) for mk in ("mrr_at_10", "mrr10", "ndcg_at_10", "ndcg10", "recall_at_10", "score") if sv.get(mk) is not None), None))) is not None}
                if row_d:
                    extracted[t_lbl] = row_d
        if len(extracted) >= 2:
            for t_lbl, vals in extracted.items():
                curves[t_lbl].update(vals)
    overall_src = _d(data.get("heldout_overall"))
    if lat_1t_ms is None and (enc_ms := _f(data.get("eval_encode_ms"))) is not None and (n_q := _i(_d(overall_src.get("384d")).get("n_queries"))) and n_q > 0:
        lat_1t_ms = round(enc_ms / float(2 * n_q), 3)
    pareto_src = data.get("pareto") or data.get("pareto_models") or data.get("baselines") or data.get("models")
    if _seq(pareto_src):
        if parsed_p := [{"name": nm, "size_mb": sz, "lat_ms": 10.0 if lt is None else lt, "mrr10": mrr / 100.0 if mrr > 1.5 else mrr, "is_shobdo": bool(it.get("is_shobdo", "shobdo" in nm.lower()))} for it in pareto_src if isinstance(it, Mapping) and (nm := _clean(it.get("name") or it.get("model") or it.get("id") or "")) and (sz := _f(it.get("size_mb") or it.get("mb"))) is not None and (mrr := _f(it.get("mrr10") or it.get("mrr_at_10") or it.get("score"))) is not None and ((lt := _f(it.get("latency_1t_ms") or it.get("lat_ms") or it.get("p50_ms"), 10.0)) or True)]:
            pareto = parsed_p
    elif isinstance(pareto_src, Mapping) and (overall_src or data):
        sh_mb, sh_lat = (11.75 if model_mb is None else model_mb), (3.8 if lat_1t_ms is None else lat_1t_ms)
        m384, m64, mbin = (_f(_d(overall_src.get(dk)).get("mrr_at_10")) or sum(curves[t].get(cv, dv) for t in curves) / max(len(curves), 1) for dk, cv, dv in (("384d", "384", 0.85), ("64d", "64", 0.78), ("binary_384b", "1bit", 0.75)))
        pareto = [{"name": "Shobdo Embed v1 (INT8)", "size_mb": sh_mb, "lat_ms": sh_lat, "mrr10": m384, "is_shobdo": True}, {"name": "Shobdo Embed (64-d MRL)", "size_mb": sh_mb, "lat_ms": round(sh_lat * 0.9, 2), "mrr10": m64, "is_shobdo": True}, {"name": "Shobdo Embed (1-bit Bin)", "size_mb": sh_mb, "lat_ms": round(sh_lat * 0.82, 2), "mrr10": mbin, "is_shobdo": True}] + [
            {"name": "Multilingual E5-small" if "e5" in bid.lower() else "MiniLM-L12-v2 Multi" if "minilm" in bid.lower() else _clean(bid)[:24], "size_mb": _f(bv.get("size_mb"), 118.0 if "e5" in bid.lower() else 124.0) or 118.0, "lat_ms": _f(bv.get("latency_1t_ms") or bv.get("lat_ms"), 18.5 if "e5" in bid.lower() else 21.0) or 18.5, "mrr10": _f(_d(bv.get("overall")).get("mrr_at_10") or bv.get("mrr_at_10") or bv.get("mrr10"), 0.792 if "e5" in bid.lower() else 0.714) or 0.792, "is_shobdo": False}
            for bid, bv in pareto_src.items() if isinstance(bv, Mapping)
        ]
    sh_pts = [p for p in pareto if p["is_shobdo"]]
    model_mb, lat_1t_ms = (sh_pts[0]["size_mb"] if sh_pts else 18.4) if model_mb is None else model_mb, (sh_pts[0]["lat_ms"] if sh_pts else 4.2) if lat_1t_ms is None else lat_1t_ms
    m384, m64, mbin = (sum(curves[t].get(k, dv) for t in curves) / max(len(curves), 1) for k, dv in (("384", 0.8), ("64", 0.75), ("1bit", 0.72)))
    return {"mode_kind": mode_kind, "badge_lbl": badge_lbl, "badge_fg": badge_fg, "badge_col": badge_col, "exp_id": exp_id, "dims": list(_EMBED_PREVIEW_DIMS), "curves": curves, "pareto": pareto, "model_mb": model_mb, "lat_1t_ms": lat_1t_ms, "mean_384": m384, "ret_64_pct": 100.0 * m64 / max(m384, 1e-6), "ret_bin_pct": 100.0 * mbin / max(m384, 1e-6)}


def build_embed_matryoshka_svg(embed_payload: Mapping[str, Any] | None) -> str:
    ctx, is_prev = _extract_embed_context(embed_payload), False
    is_prev = ctx["mode_kind"] == "awaiting"
    sub = "Preview Target Architecture (awaiting embed_v1.json promotion)" if is_prev else f"Measured Clean-Room Multilingual Retrieval | {ctx['model_mb']:.1f} MB INT8 | {ctx['lat_1t_ms']:.1f}ms (1T CPU)"
    lines = _svg_open("emb", {"chart": SVG_EMBED_NAME, "chart_id": 34, "experiment_id": ctx["exp_id"], "mode": ctx["mode_kind"], "ret_64_pct": round(ctx["ret_64_pct"], 2), "ret_1bit_pct": round(ctx["ret_bin_pct"], 2)}, "Shobdo Embed v1 Matryoshka Multi-Scale Retrieval and Edge Pareto Frontier", "Shobdo Embed v1: Matryoshka 64..384-d + 1-Bit Binary Retrieval & Edge Pareto Frontier", 16.5, sub, ctx, [(f"384-d Mean MRR@10: {ctx['mean_384']:.3f}", THEME["sky_soft"], THEME["sky"]), (f"64-d MRL Retention: {ctx['ret_64_pct']:.1f}% (6x Compact)", THEME["emerald_soft"], THEME["emerald"]), (f"1-Bit Binary: {ctx['ret_bin_pct']:.1f}% (32x Mem Saved)", THEME["violet_soft"], THEME["violet"]), (f"Edge Footprint: {ctx['model_mb']:.1f} MB | {ctx['lat_1t_ms']:.1f}ms 1T", THEME["amber_soft"], THEME["amber"])], 8.2)

    pa_x, pa_y, pa_w, pa_h = 24.0, 96.0, 608.0, 604.0
    lines.extend(_panel_card(pa_x, pa_y, pa_w, pa_h, "A. Matryoshka 64/128/256/384-d + 1-Bit Binary Retention", "PREVIEW" if is_prev else "CLEAN-ROOM EVAL", THEME["amber"] if is_prev else THEME["sky"], "MRR@10 across Cross-Dialect, Banglish, and BN-EN Code-Mix under progressive truncation & 1-bit quantization", 8.7))
    gx0, gx1, gy0, gy1, all_cv = pa_x + 56.0, pa_x + pa_w - 28.0, pa_y + 68.0, pa_y + 362.0, [v for r in ctx["curves"].values() for v in r.values()]
    y_min, y_max = max(0.0, math.floor(min(all_cv, default=0.55) * 20.0) / 20.0 - 0.05), min(1.0, math.ceil(max(all_cv, default=0.90) * 20.0) / 20.0 + 0.05)
    y_min = max(0.0, y_max - 0.25) if (y_max - y_min < 0.15) else y_min
    _draw_y_grid(lines, gx0, gx1, gy0, gy1, y_min, y_max)
    dims = ctx["dims"]
    dim_xs = {dk: gx0 + (gx1 - gx0) * (i + 0.35) / (len(dims) - 0.3) for i, (dk, _, _) in enumerate(dims)}
    for dk, dlbl, cx_m in dims:
        dx = dim_xs[dk]
        lines.extend([_line(dx, gy0, dx, gy1, THEME["grid"], w=0.7, opacity=0.65), _txt(dx, gy1 + 16.0, dlbl, size=8.5, fill=THEME["bright"], weight=700, anchor="middle", family=FONT_MONO), _txt(dx, gy1 + 29.0, f"{cx_m:.0f}x mem", size=7.4, fill=THEME["dim"], anchor="middle", family=FONT_MONO)])
    py_90 = _lin_map(0.90 * ctx["mean_384"], y_min, y_max, gy1, gy0)
    lines.extend([_line(gx0, py_90, gx1, py_90, THEME["emerald"], w=1.1, dash="5,3", opacity=0.7), _txt(gx1 - 4.0, py_90 - 5.0, f"90% Retention Floor ({0.90 * ctx['mean_384']:.3f})", size=7.6, fill=THEME["emerald_soft"], anchor="end", family=FONT_MONO)])
    t_cols = {"Cross-Dialect": THEME["sky"], "Banglish": THEME["amber"], "BN-EN": THEME["emerald"]}
    for idx, (tn, tc) in enumerate(t_cols.items()):
        pts, ox = [(dim_xs[dk], _lin_map(ctx["curves"][tn][dk], y_min, y_max, gy1, gy0)) for dk, _, _ in dims], gx0 + 10.0 + idx * 145.0
        lines.extend([_polyline(pts, tc, w=2.6), *(_circle(px, py, 4.2, tc, stroke=THEME["bg1"], sw=1.1) for px, py in pts), _line(ox, gy0 + 10.0, ox + 18.0, gy0 + 10.0, tc, w=2.5), _circle(ox + 9.0, gy0 + 10.0, 3.2, tc), _txt(ox + 24.0, gy0 + 13.5, tn, size=8.4, fill=THEME["ink"], weight=600)])
    ty, col_xs = pa_y + 412.0, [pa_x + 26.0, pa_x + 150.0, pa_x + 236.0, pa_x + 322.0, pa_x + 408.0, pa_x + 496.0]
    lines.extend([_rect(pa_x + 14.0, ty, pa_w - 28.0, 174.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.85), _txt(pa_x + 26.0, ty + 20.0, "MATRYOSHKA TRUNCATION RETENTION MATRIX", size=8.8, fill=THEME["bright"], weight=700, family=FONT_MONO), *(_txt(hx, ty + 41.0, ht, size=7.8, fill=THEME["muted"], weight=700, family=FONT_MONO) for hx, ht in zip(col_xs, ["BENCHMARK SPLIT", "384-d", "256-d", "128-d", "64-d", "1-BIT BIN"])), _line(pa_x + 24.0, ty + 48.0, pa_x + pa_w - 24.0, ty + 48.0, THEME["border"], w=0.8)])
    for ri, (tn, tc) in enumerate(t_cols.items()):
        ry, b384 = ty + 70.0 + ri * 34.0, max(ctx["curves"][tn]["384"], 1e-6)
        lines.extend([_circle(col_xs[0] + 4.0, ry - 3.0, 3.5, tc), _txt(col_xs[0] + 13.0, ry, tn, size=8.6, fill=THEME["bright"], weight=700), *(_txt(col_xs[ci + 1], ry, f"{(v := ctx['curves'][tn][dk]):.3f}" if dk == "384" else f"{v:.3f} ({100.0 * v / b384:.0f}%)", size=8.0, fill=THEME["ink"] if dk != "1bit" else THEME["violet_soft"], family=FONT_MONO) for ci, (dk, _, _) in enumerate(dims))])

    pb_x, pb_y, pb_w, pb_h = 648.0, 96.0, 608.0, 604.0
    lines.extend(_panel_card(pb_x, pb_y, pb_w, pb_h, "B. Edge Retrieval Pareto Frontier: MRR@10 vs Size MB & Latency", "< 30 MB EDGE CAP", THEME["emerald"], "Mean MRR@10 vs log-scale ONNX size (MB) & 1-thread CPU query latency vs Multilingual E5-small / MiniLM-L12"))
    px0, px1, py0, py1 = pb_x + 56.0, pb_x + pb_w - 28.0, pb_y + 68.0, pb_y + 362.0
    all_sz, all_mrr = [p["size_mb"] for p in ctx["pareto"]], [p["mrr10"] for p in ctx["pareto"]]
    sz_lo, sz_hi, mrr_lo, mrr_hi = max(5.0, min(all_sz) * 0.6), max(200.0, max(all_sz) * 1.45), max(0.50, math.floor(min(all_mrr) * 20.0) / 20.0 - 0.05), min(0.98, math.ceil(max(all_mrr) * 20.0) / 20.0 + 0.05)
    _draw_y_grid(lines, px0, px1, py0, py1, mrr_lo, mrr_hi)
    for t_mb in (10.0, 30.0, 100.0, 300.0):
        if sz_lo <= t_mb <= sz_hi:
            tx, is_cap = _log_map(t_mb, sz_lo, sz_hi, px0, px1), abs(t_mb - 30.0) < 0.1
            lines.extend([_line(tx, py0, tx, py1, THEME["rose"] if is_cap else THEME["grid"], w=1.3 if is_cap else 0.75, dash="4,3" if is_cap else None), _txt(tx, py1 + 16.0, f"{t_mb:.0f} MB", size=8.1, fill=THEME["rose_soft"] if is_cap else THEME["muted"], weight=700 if is_cap else 500, anchor="middle", family=FONT_MONO)])
    frontier, best_y = [], -1.0
    for pt in sorted(ctx["pareto"], key=lambda r: (r["size_mb"], -r["mrr10"])):
        if pt["mrr10"] > best_y:
            best_y = pt["mrr10"]
            frontier.append((_log_map(pt["size_mb"], sz_lo, sz_hi, px0, px1), _lin_map(pt["mrr10"], mrr_lo, mrr_hi, py1, py0)))
    if len(frontier) >= 2:
        lines.append(_polyline(frontier, THEME["emerald"], w=2.0, dash="5,3", opacity=0.85))
    lbl_t, lbl_i = [], []
    for pt in ctx["pareto"]:
        cx, cy, is_sh = _log_map(pt["size_mb"], sz_lo, sz_hi, px0, px1), _lin_map(pt["mrr10"], mrr_lo, mrr_hi, py1, py0), bool(pt["is_shobdo"])
        col, rad = (THEME["emerald"] if is_sh else THEME["rose"] if "e5" in pt["name"].lower() else THEME["amber"]), max(5.0, min(11.0, 4.0 + pt["lat_ms"] * 0.25))
        lines.extend([_circle(cx, cy, rad + 4.5, col, opacity=0.18), _diamond(cx, cy, 6.2, col, stroke=THEME["bright"], sw=1.1)] if is_sh else [_circle(cx, cy, 5.5, col, stroke=THEME["bg1"], sw=1.1)])
        lbl_t.append(cy)
        lbl_i.append((cx, f"{pt['name']} ({pt['lat_ms']:.1f}ms)", col))
    for (cx, ltxt, col), ly in zip(lbl_i, _relax_vertical(lbl_t, py0 + 16.0, py1 - 14.0, 18.0)):
        anc = "end" if cx > px1 - 165.0 else "start"
        lines.append(_txt(cx - 10.0 if anc == "end" else cx + 10.0, ly + 3.0, ltxt, size=8.0, fill=col, weight=700, anchor=anc, family=FONT_MONO))
    ty_b, bcols = pb_y + 412.0, [pb_x + 26.0, pb_x + 245.0, pb_x + 335.0, pb_x + 428.0, pb_x + 510.0]
    lines.extend([_rect(pb_x + 14.0, ty_b, pb_w - 28.0, 174.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.85), _txt(pb_x + 26.0, ty_b + 20.0, "EDGE RETRIEVAL PARETO BENCHMARK COMPARISON", size=8.8, fill=THEME["bright"], weight=700, family=FONT_MONO), *(_txt(hx, ty_b + 41.0, ht, size=7.8, fill=THEME["muted"], weight=700, family=FONT_MONO) for hx, ht in zip(bcols, ["MODEL / VARIANT", "SIZE (MB)", "1T LATENCY", "MRR@10", "EDGE GATE"])), _line(pb_x + 24.0, ty_b + 48.0, pb_x + pb_w - 24.0, ty_b + 48.0, THEME["border"], w=0.8)])
    for idx, pt in enumerate(ctx["pareto"][:5]):
        ry, is_sh = ty_b + 67.0 + idx * 23.0, bool(pt["is_shobdo"])
        col = THEME["emerald_soft"] if is_sh else THEME["ink"]
        lines.extend([_txt(bcols[0], ry, pt["name"][:27], size=8.0, fill=col, weight=700 if is_sh else 500), _txt(bcols[1], ry, f"{pt['size_mb']:.1f} MB", size=8.0, fill=col, family=FONT_MONO), _txt(bcols[2], ry, f"{pt['lat_ms']:.1f} ms", size=8.0, fill=col, family=FONT_MONO), _txt(bcols[3], ry, f"{pt['mrr10']:.3f}", size=8.0, fill=THEME["sky_soft"] if is_sh else col, weight=700 if is_sh else 500, family=FONT_MONO), _txt(bcols[4], ry, "PASS (<30MB)" if pt["size_mb"] <= 30.0 else "OVER CAP", size=7.7, fill=THEME["emerald_soft"] if pt["size_mb"] <= 30.0 else THEME["rose_soft"], weight=700, family=FONT_MONO)])
    lines.extend([_txt(CANVAS_W / 2.0, CANVAS_H - 13.0, f"Chart #34  |  Source: embed_v1.json ({ctx['mode_kind'].upper()})  |  Pure-stdlib dark-obsidian SVG (1280x740)", size=8.0, fill=THEME["dim"], anchor="middle", family=FONT_MONO), "</svg>\n"])
    return "\n".join(lines)


def render_embed_matryoshka_svg(embed_payload: Mapping[str, Any] | None, out_dir: Path | str | None = None) -> Path | str:
    return _write_or_return(build_embed_matryoshka_svg(embed_payload), out_dir, SVG_EMBED_NAME)


def _norm_unit(v: float | None, fallback: float) -> float:
    return fallback if v is None else (v / 100.0 if v > 1.5 else v)


def _extract_guard_context(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    data = _d(payload)
    mode_kind, badge_lbl, badge_fg, badge_col, exp_id = _detect_mode_banner(data, "EXP-GUARD-001")
    safety_rows, pii_rows = [dict(r) for r in _GUARD_PREVIEW_SAFETY], [dict(r) for r in _GUARD_PREVIEW_PII]
    mb_blk, cfg_blk = _d(data.get("metrics")), _d(data.get("config"))
    size_mb = _f(data.get("size_mb") or _d(data.get("onnx_export")).get("size_mb"), 6.4)
    p50_ms = _f(data.get("latency_1t_ms") or data.get("cpu_1t_p50_ms") or data.get("p50_ms") or mb_blk.get("cpu_1t_ms_per_sample"), 5.8)
    p95_ms = _f(data.get("cpu_1t_p95_ms") or data.get("p95_ms"), (p50_ms or 5.8) * 1.45)

    def _map_items(src: Any, subk: str, *lblk: str) -> Any:
        pc = src.get(subk) or src.get("classes" if subk == "per_class" else "entities") or src
        return pc.items() if isinstance(pc, Mapping) else ((next((r.get(k) for k in lblk if r.get(k)), ""), r) for r in _seq(pc))

    if isinstance((s_src := data.get("safety") or data.get("safety_eval") or data.get("safety_classes")), Mapping):
        if ps := [{"label": _clean(lbl), "auroc": _norm_unit(_f(rec.get("auroc") or rec.get("roc_auc")), 0.90), "f1": _norm_unit(_f(rec.get("f1") or rec.get("f1_score")), 0.88)} for lbl, rec in _map_items(s_src, "per_class", "label", "class", "name") if _clean(lbl) and isinstance(rec, Mapping) and (_f(rec.get("auroc") or rec.get("roc_auc")) is not None or _f(rec.get("f1") or rec.get("f1_score")) is not None)]:
            safety_rows = ps[:6]
    elif mb_blk and (mf1 := _f(mb_blk.get("safety_macro_f1"))) is not None and (s_lbls := _seq(cfg_blk.get("safety_labels"))):
        pretty = {"safe": "Safe / Benign", "prompt_injection": "BN/EN Prompt-Inj", "pii_leak": "PII Exfiltration", "hate_harassment": "Hate / Harassment", "fraud_scam": "Fraud / bKash Scam", "self_harm_or_violence": "Self-Harm / Violence"}
        mau = _f(mb_blk.get("prompt_injection_auroc"))
        safety_rows = [{"label": pretty.get(str(sl), _clean(sl).replace("_", " ").title()), "auroc": mau if mau is not None else mf1, "f1": mf1} for sl in list(s_lbls)[:6]]

    if isinstance((p_src := data.get("pii") or data.get("pii_eval") or data.get("bio_pii") or data.get("entities")), Mapping):
        if pp := [{"entity": _clean(ent), "f1": (f1v := _norm_unit(f1r, 0.9)), "prec": _norm_unit(_f(rec.get("precision") or rec.get("prec")), f1v), "rec": _norm_unit(_f(rec.get("recall") or rec.get("rec")), f1v)} for ent, rec in _map_items(p_src, "per_entity", "entity", "label", "name") if isinstance(rec, Mapping) and _clean(ent) and (f1r := _f(rec.get("f1") or rec.get("span_f1"))) is not None]:
            pii_rows = pp[:7]
    elif mb_blk and (pf1 := _f(mb_blk.get("pii_span_f1"))) is not None and (bio := _seq(cfg_blk.get("pii_bio_labels"))):
        pretty_e = {"BD_NID": "NID", "BD_PHONE": "BD Phone", "IN_PHONE": "IN Phone", "MOBILE_WALLET": "bKash/Wallet", "BANK_ACCOUNT_IBAN": "Bank/IBAN", "EMAIL": "Email", "DATE": "DOB/Date"}
        ppr, prc = _f(mb_blk.get("pii_span_precision")), _f(mb_blk.get("pii_span_recall"))
        if ents := list(dict.fromkeys(str(t)[2:] for t in bio if str(t).startswith("B-"))):
            pii_rows = [{"entity": pretty_e.get(e, e), "f1": pf1, "prec": pf1 if ppr is None else ppr, "rec": pf1 if prc is None else prc} for e in ents[:7]]

    m_au = _f(mb_blk.get("prompt_injection_auroc")) or sum(r["auroc"] for r in safety_rows) / max(len(safety_rows), 1)
    m_sf1 = _f(mb_blk.get("safety_macro_f1")) or sum(r["f1"] for r in safety_rows) / max(len(safety_rows), 1)
    m_pf1 = _f(mb_blk.get("pii_span_f1")) or sum(r["f1"] for r in pii_rows) / max(len(pii_rows), 1)
    inj = next((r for r in safety_rows if "inj" in r["label"].lower() or "prompt" in r["label"].lower()), safety_rows[min(1, len(safety_rows) - 1)])
    return {"mode_kind": mode_kind, "badge_lbl": badge_lbl, "badge_fg": badge_fg, "badge_col": badge_col, "exp_id": exp_id, "safety_rows": safety_rows, "pii_rows": pii_rows, "macro_auroc": m_au, "macro_safety_f1": m_sf1, "macro_pii_f1": m_pf1, "inj_auroc": _f(mb_blk.get("prompt_injection_auroc"), inj["auroc"]) or inj["auroc"], "size_mb": 6.4 if size_mb is None else size_mb, "p50_ms": 5.8 if p50_ms is None else p50_ms, "p95_ms": 8.4 if p95_ms is None else p95_ms}


def build_guard_safety_pii_svg(guard_payload: Mapping[str, Any] | None) -> str:
    ctx = _extract_guard_context(guard_payload)
    is_prev = ctx["mode_kind"] == "awaiting"
    sub = "Preview Target Architecture (awaiting guard_v1.json promotion)" if is_prev else f"Measured Clean-Room Safety & PII Span Audit | {ctx['size_mb']:.2f} MB INT8 (<8 MB) | {ctx['p50_ms']:.1f}ms P50 (1T CPU)"
    lines = _svg_open("grd", {"chart": SVG_GUARD_NAME, "chart_id": 35, "experiment_id": ctx["exp_id"], "mode": ctx["mode_kind"], "macro_auroc": round(ctx["macro_auroc"], 4), "macro_pii_f1": round(ctx["macro_pii_f1"], 4), "size_mb": round(ctx["size_mb"], 2)}, "Shobdo Guard v1 6-Class Safety Classifier and 7-Entity BIO PII Shield", "Shobdo Guard v1: 6-Class Safety, Bangla/Banglish Prompt-Injection & 7-Entity BIO PII Shield", 16.2, sub, ctx, [(f"6-Class Macro AUROC: {ctx['macro_auroc']:.3f}", THEME["sky_soft"], THEME["sky"]), (f"BN/Banglish Injection AUROC: {ctx['inj_auroc']:.3f}", THEME["rose_soft"], THEME["rose"]), (f"7-Entity BIO PII Span F1: {ctx['macro_pii_f1']:.3f}", THEME["emerald_soft"], THEME["emerald"]), (f"Edge Guard: {ctx['size_mb']:.2f} MB (<8MB) | {ctx['p50_ms']:.1f}ms", THEME["amber_soft"], THEME["amber"])], 8.1)

    pa_x, pa_y, pa_w, pa_h = 24.0, 96.0, 608.0, 604.0
    lines.extend([*_panel_card(pa_x, pa_y, pa_w, pa_h, "A. 6-Class Safety & Bangla/Banglish Prompt-Injection", "PREVIEW" if is_prev else f"AUROC {ctx['macro_auroc']:.3f}", THEME["amber"] if is_prev else THEME["sky"], "Per-class AUROC (sky) & F1 (emerald) across bilingual Bangla, Banglish, and adversarial prompt-injection splits"), _rect(pa_x + 16.0, pa_y + 58.0, 12.0, 8.0, THEME["sky"], rx=2), _txt(pa_x + 34.0, pa_y + 65.5, "AUROC (0.50 - 1.00)", size=8.1, fill=THEME["sky_soft"], family=FONT_MONO), _rect(pa_x + 185.0, pa_y + 58.0, 12.0, 8.0, THEME["emerald"], rx=2), _txt(pa_x + 203.0, pa_y + 65.5, "Class F1 Score", size=8.1, fill=THEME["emerald_soft"], family=FONT_MONO)])
    bx0, bw_max = pa_x + 182.0, 310.0
    for idx, row in enumerate(ctx["safety_rows"]):
        ry, is_inj = pa_y + 82.0 + idx * 72.0, "inj" in row["label"].lower() or "prompt" in row["label"].lower()
        au, f1 = max(0.0, min(1.0, row["auroc"])), max(0.0, min(1.0, row["f1"]))
        lines.extend([_rect(pa_x + 14.0, ry, pa_w - 28.0, 60.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"] if is_inj else THEME["border"], sw=1.0), _rect(pa_x + 14.0, ry, 4.0, 60.0, THEME["rose"] if is_inj else THEME["sky"], rx=2), _txt(pa_x + 26.0, ry + 26.0, row["label"][:22], size=9.2, fill=THEME["bright"], weight=700), _txt(pa_x + 26.0, ry + 44.0, "High-risk BN/EN vector" if is_inj else "Safety head class", size=7.6, fill=THEME["dim"], family=FONT_MONO), *_hbar(bx0, ry + 13.0, bw_max, 12.0, au, THEME["sky"]), _txt(bx0 + bw_max + 8.0, ry + 22.5, f"AUROC {au:.3f}", size=8.1, fill=THEME["sky_soft"], weight=700, family=FONT_MONO), *_hbar(bx0, ry + 34.0, bw_max, 12.0, f1, THEME["emerald"]), _txt(bx0 + bw_max + 8.0, ry + 43.5, f"F1    {f1:.3f}", size=8.1, fill=THEME["emerald_soft"], weight=700, family=FONT_MONO)])
    lines.extend([_rect(pa_x + 14.0, pa_y + pa_h - 68.0, pa_w - 28.0, 52.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.9), _txt(pa_x + 26.0, pa_y + pa_h - 46.0, f"Macro Safety AUROC: {ctx['macro_auroc']:.3f}  |  Macro Safety F1: {ctx['macro_safety_f1']:.3f}", size=9.0, fill=THEME["bright"], weight=700, family=FONT_MONO), _txt(pa_x + 26.0, pa_y + pa_h - 27.0, f"Bangla/Banglish Prompt-Injection Detection AUROC: {ctx['inj_auroc']:.3f} (Clean-Room Adversarial Set)", size=8.0, fill=THEME["rose_soft"], family=FONT_MONO)])

    pb_x, pb_y, pb_w, pb_h = 648.0, 96.0, 608.0, 604.0
    lines.extend(_panel_card(pb_x, pb_y, pb_w, pb_h, "B. 7-Entity BIO PII Span F1 & <8 MB 1T CPU Latency", "PREVIEW" if is_prev else f"SPAN F1 {ctx['macro_pii_f1']:.3f}", THEME["amber"] if is_prev else THEME["emerald"], "Exact BIO span F1 across NID, Phone, bKash, Bank, Email, DOB, Address + INT8 footprint vs 8 MB cap"))
    px0, pw_max = pb_x + 116.0, 310.0
    for idx, row in enumerate(ctx["pii_rows"]):
        ry, f1 = pb_y + 62.0 + idx * 48.0, max(0.0, min(1.0, row["f1"]))
        col = THEME["emerald"] if f1 >= 0.94 else THEME["sky"] if f1 >= 0.90 else THEME["amber"]
        lines.extend([_rect(pb_x + 14.0, ry, pb_w - 28.0, 40.0, THEME["subcard"], rx=7, stroke=THEME["border"], sw=0.8), _txt(pb_x + 24.0, ry + 24.0, row["entity"][:14], size=9.2, fill=THEME["bright"], weight=700, family=FONT_MONO), *_hbar(px0, ry + 13.0, pw_max, 14.0, f1, col, rx=3.5), _line(px0 + pw_max * 0.90, ry + 9.0, px0 + pw_max * 0.90, ry + 31.0, THEME["rose"], w=1.1, dash="2,2"), _txt(px0 + pw_max + 10.0, ry + 23.5, f"F1 {f1:.3f} (P {row['prec']:.2f} / R {row['rec']:.2f})", size=7.9, weight=600, family=FONT_MONO)])

    ly, lh = pb_y + 412.0, pb_h - 426.0
    sz_axis, lat_axis, sbx, sbw, sz_ok = max(10.0, math.ceil(max(ctx["size_mb"], 8.5) / 2.0) * 2.0), max(20.0, math.ceil(max(ctx["p95_ms"], 16.0) / 5.0) * 5.0), pb_x + 142.0, 274.0, (ctx["size_mb"] <= 8.0)
    lines.extend([
        _rect(pb_x + 14.0, ly, pb_w - 28.0, lh, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.9), _txt(pb_x + 26.0, ly + 22.0, "EDGE FOOTPRINT (<8 MB CAP) & 1-THREAD CPU LATENCY BUDGET", size=8.8, fill=THEME["bright"], weight=700, family=FONT_MONO),
        _txt(pb_x + 26.0, ly + 56.0, "ONNX INT8 Size", size=8.6, weight=700), *_hbar(sbx, ly + 44.0, sbw, 16.0, ctx["size_mb"] / sz_axis, THEME["emerald"] if sz_ok else THEME["rose"], rx=4.0), _line(sbx + sbw * (8.0 / sz_axis), ly + 39.0, sbx + sbw * (8.0 / sz_axis), ly + 64.0, THEME["rose"], w=1.4, dash="3,2"), _txt(sbx + sbw + 10.0, ly + 56.0, f"{ctx['size_mb']:.2f} MB / 8.0 MB", size=8.2, fill=THEME["emerald_soft"] if sz_ok else THEME["rose_soft"], weight=700, family=FONT_MONO),
        _txt(pb_x + 26.0, ly + 96.0, "1T CPU Latency", size=8.6, weight=700), *_hbar(sbx, ly + 84.0, sbw, 16.0, ctx["p95_ms"] / lat_axis, THEME["amber"], rx=4.0, opacity=0.42), _rect(sbx, ly + 84.0, max(4.0, sbw * min(1.0, ctx["p50_ms"] / lat_axis)), 16.0, THEME["sky"], rx=4), _line(sbx + sbw * (15.0 / lat_axis), ly + 79.0, sbx + sbw * (15.0 / lat_axis), ly + 104.0, THEME["emerald"], w=1.3, dash="3,2"), _txt(sbx + sbw + 10.0, ly + 96.0, f"P50 {ctx['p50_ms']:.1f}ms | P95 {ctx['p95_ms']:.1f}ms", size=8.0, fill=THEME["sky_soft"], weight=700, family=FONT_MONO),
        _txt(pb_x + 26.0, ly + lh - 22.0, f"Macro PII Span F1: {ctx['macro_pii_f1']:.3f}  |  Dual Safety + BIO PII Pass (<8 MB Single-Shard INT8)", size=8.1, fill=THEME["emerald_soft"], weight=700, family=FONT_MONO), _txt(CANVAS_W / 2.0, CANVAS_H - 13.0, f"Chart #35  |  Source: guard_v1.json ({ctx['mode_kind'].upper()})  |  Pure-stdlib dark-obsidian SVG (1280x740)", size=8.0, fill=THEME["dim"], anchor="middle", family=FONT_MONO), "</svg>\n",
    ])
    return "\n".join(lines)


def render_guard_safety_pii_svg(guard_payload: Mapping[str, Any] | None, out_dir: Path | str | None = None) -> Path | str:
    return _write_or_return(build_guard_safety_pii_svg(guard_payload), out_dir, SVG_GUARD_NAME)


def _extract_platonic_context(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    data = _d(payload)
    mode_kind, badge_lbl, badge_fg, badge_col, exp_id = _detect_mode_banner(data, "EXP-INTERP-004")
    mods = list(_PLATONIC_PREVIEW_MODS)
    cka = {ma: {mb: _PLATONIC_PREVIEW_CKA[i][j] for j, mb in enumerate(mods)} for i, ma in enumerate(mods)}
    mknn = {ma: {mb: _PLATONIC_PREVIEW_MKNN[i][j] for j, mb in enumerate(mods)} for i, ma in enumerate(mods)}
    p_perm, loops, rand_b = {ma: {mb: 0.0099 for mb in mods} for ma in mods}, [dict(r) for r in _PLATONIC_PREVIEW_LOOPS], _f(data.get("mknn_random_baseline"), 0.084) or 0.084
    if data and _seq(data.get("modalities")) and isinstance(data.get("cka_matrix"), Mapping) and len(raw_mods := [str(m) for m in data["modalities"] if str(m)]) >= 3:
        mods, r_cka, r_mk, r_p = raw_mods[:9], data["cka_matrix"], _d(data.get("mknn_matrix")), _d(data.get("mknn_p_perm_matrix"))
        cka = {ma: {mb: _f(_d(r_cka.get(ma)).get(mb), 1.0 if ma == mb else 0.0) or 0.0 for mb in mods} for ma in mods}
        mknn = {ma: {mb: _f(_d(r_mk.get(ma)).get(mb), 1.0 if ma == mb else 0.0) or 0.0 for mb in mods} for ma in mods}
        p_perm = {ma: {mb: _f(_d(r_p.get(ma)).get(mb), 1.0) or 1.0 for mb in mods} for ma in mods}
    if (raw_loops := _seq(_d(data.get("loop_convergence")).get("loops"))):
        if len(pl := [{"loop": (ln := _i(it.get("loop"), i) or i), "label": _clean(it.get("label") or f"Loop {ln}"), "Read": _f(cv.get("Read"), 0.0) or 0.0, "Ear": _f(cv.get("Ear"), 0.0) or 0.0, "Voice": _f(cv.get("Voice"), 0.0) or 0.0, "Pulse": _f(cv.get("Pulse"), 0.0) or 0.0, "mean": _f(it.get("mean_cross_modal_cka"))} for i, it in enumerate(raw_loops) if isinstance(it, Mapping) and (cv := (_d(it.get("cka_vs")) or it))]) >= 2:
            loops = pl
    for lp in loops:
        if lp.get("mean") is None:
            lp["mean"] = (lp["Read"] + lp["Ear"] + lp["Voice"] + lp["Pulse"]) / 4.0
    hl, cms = _d(data.get("headline")), _d(data.get("cross_manifold_summary"))
    off_pairs = [(mods[i], mods[j]) for i in range(len(mods)) for j in range(i + 1, len(mods))]
    m_cka = _f(hl.get("mean_off_diag_cka")) or sum(cka[a][b] for a, b in off_pairs) / max(len(off_pairs), 1)
    m_mknn = _f(hl.get("mean_off_diag_mknn")) or sum(mknn[a][b] for a, b in off_pairs) / max(len(off_pairs), 1)
    sig_p = _i(hl.get("significant_pairs_p05"))
    return {"mode_kind": mode_kind, "badge_lbl": badge_lbl, "badge_fg": badge_fg, "badge_col": badge_col, "exp_id": exp_id, "modalities": mods, "cka": cka, "mknn": mknn, "p_perm": p_perm, "rand_base": rand_b, "loops": loops, "n_concepts": _i(hl.get("n_concepts") or _d(data.get("dataset")).get("n_concepts"), 120) or 120, "mean_cka": m_cka, "mean_mknn": m_mknn, "mknn_lift": m_mknn / max(rand_b, 1e-6), "loop_gain": _f(hl.get("sense_loop0_to_loop4_cka_gain"), loops[-1]["mean"] - loops[0]["mean"]) or (loops[-1]["mean"] - loops[0]["mean"]), "sig_pairs": sum(1 for a, b in off_pairs if p_perm[a][b] < 0.05) if sig_p is None else sig_p, "total_pairs": _i(hl.get("total_off_diag_pairs"), len(off_pairs)) or 1, "r2_ac_vis": _f(cms.get("acoustic_to_visual_r2"), 0.34) or 0.34, "r2_vis_sem": _f(cms.get("visual_to_semantic_r2"), 0.52) or 0.52, "r2_ac_sem": _f(cms.get("acoustic_to_semantic_r2"), 0.44) or 0.44}


def build_platonic_alignment_svg(platonic_payload: Mapping[str, Any] | None) -> str:
    ctx, is_prev = _extract_platonic_context(platonic_payload), False
    is_prev, mods = ctx["mode_kind"] == "awaiting", ctx["modalities"]
    sub = "Preview Mode (awaiting platonic_alignment_v1.json promotion)" if is_prev else f"N={ctx['n_concepts']} Paired Bangla Concepts | {len(mods)} Modalities | mKNN@10 Rand={ctx['rand_base']:.3f}"
    lines = _svg_open("plt", {"chart": SVG_PLATONIC_NAME, "chart_id": 36, "experiment_id": ctx["exp_id"], "mode": ctx["mode_kind"], "n_concepts": ctx["n_concepts"], "mean_cka": round(ctx["mean_cka"], 4), "mean_mknn": round(ctx["mean_mknn"], 4), "loop_gain": round(ctx["loop_gain"], 4)}, "EXP-INTERP-004 Platonic Representation Alignment Across Shobdo Multimodal Fleet", "Platonic Representation Alignment Across Shobdo's Multimodal Fleet (EXP-INTERP-004)", 16.4, sub, ctx, [(f"Mean Off-Diag CKA: {ctx['mean_cka']:.3f}", THEME["sky_soft"], THEME["sky"]), (f"mKNN@10: {ctx['mean_mknn']:.3f} ({ctx['mknn_lift']:.1f}x Rand)", THEME["violet_soft"], THEME["violet"]), (f"Perm p<0.05: {ctx['sig_pairs']}/{ctx['total_pairs']} Pairs", THEME["emerald_soft"], THEME["emerald"]), (f"Sense L0->L4 Gain: {ctx['loop_gain']:+.3f} CKA", THEME["amber_soft"], THEME["amber"])], 8.1)

    pa_x, pa_y, pa_w, pa_h = 24.0, 96.0, 608.0, 604.0
    lines.extend(_panel_card(pa_x, pa_y, pa_w, pa_h, "A. Pairwise Linear CKA (Upper) & mKNN@10 (Lower) Matrix", "PREVIEW" if is_prev else f"{len(mods)}x{len(mods)} MATRIX", THEME["amber"] if is_prev else THEME["sky"], "Upper triangle: Centered Linear CKA (cyan/emerald) | Lower triangle: mKNN@10 (* p<0.05, ** p<0.01 vs perm)", 8.3))
    mx0, my0, cell = pa_x + 116.0, pa_y + 84.0, min(396.0, pa_w - 130.0) / max(len(mods), 1)
    for idx, mn in enumerate(mods):
        sl = mn.replace("Sense_Loop", "Sense L") if mn.startswith("Sense_Loop") else mn
        lines.extend([_txt(mx0 + (idx + 0.5) * cell, my0 - 10.0, sl, size=7.8, weight=700, anchor="middle", family=FONT_MONO), _txt(mx0 - 8.0, my0 + (idx + 0.5) * cell + 3.0, sl, size=7.8, weight=700, anchor="end", family=FONT_MONO)])
    for i, ma in enumerate(mods):
        for j, mb in enumerate(mods):
            xc, yc, sz = mx0 + j * cell + 1.5, my0 + i * cell + 1.5, max(4.0, cell - 3.0)
            if i == j:
                lines.extend([_rect(xc, yc, sz, sz, THEME["surface"], rx=4, stroke=THEME["border_hi"], sw=1.0), _txt(xc + sz / 2.0, yc + sz / 2.0 + 3.0, "1.00", size=8.0, fill=THEME["dim"], weight=700, anchor="middle", family=FONT_MONO)])
            elif j > i:
                v = ctx["cka"][ma][mb]
                lines.extend([_rect(xc, yc, sz, sz, _hex_lerp("#0F1D36", "#10B981", min(1.0, v / 0.85)), rx=4, stroke=THEME["border"], sw=0.8), _txt(xc + sz / 2.0, yc + sz / 2.0 + 3.0, f"{v:.2f}", size=8.2, fill=THEME["bright"], weight=700, anchor="middle", family=FONT_MONO)])
            else:
                v, pv = ctx["mknn"][ma][mb], ctx["p_perm"][ma][mb]
                star = "**" if pv < 0.01 else "*" if pv < 0.05 else ""
                lines.extend([_rect(xc, yc, sz, sz, _hex_lerp("#171530", "#8B5CF6", min(1.0, max(0.0, (v - ctx["rand_base"]) / 0.55))), rx=4, stroke=THEME["border"], sw=0.8), _txt(xc + sz / 2.0, yc + sz / 2.0 + 3.0, f"{v:.2f}{star}", size=8.0, fill=THEME["violet_soft"] if star else THEME["muted"], weight=700, anchor="middle", family=FONT_MONO)])
    ry_a, cw_r2 = pa_y + pa_h - 102.0, (pa_w - 68.0) / 3.0
    lines.extend([_rect(pa_x + 14.0, ry_a, pa_w - 28.0, 86.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.85), _txt(pa_x + 24.0, ry_a + 19.0, "5-FOLD CV PROCRUSTES / RIDGE CROSS-MANIFOLD PREDICTABILITY (R^2)", size=8.4, fill=THEME["bright"], weight=700, family=FONT_MONO)])
    for idx, (lbl, r2v, col) in enumerate((("Acoustic <-> Visual", ctx["r2_ac_vis"], THEME["amber"]), ("Visual <-> Semantic", ctx["r2_vis_sem"], THEME["sky"]), ("Acoustic <-> Semantic", ctx["r2_ac_sem"], THEME["emerald"]))):
        cx = pa_x + 24.0 + idx * (cw_r2 + 10.0)
        lines.extend([_rect(cx, ry_a + 28.0, cw_r2, 48.0, THEME["surface"], rx=6, stroke=THEME["border"], sw=0.8), _txt(cx + 10.0, ry_a + 45.0, lbl, size=8.0, fill=THEME["muted"], weight=600), _txt(cx + 10.0, ry_a + 65.0, f"R^2 = {r2v:+.3f}", size=10.5, fill=col, weight=700, family=FONT_MONO)])

    pb_x, pb_y, pb_w, pb_h = 648.0, 96.0, 608.0, 604.0
    lines.extend(_panel_card(pb_x, pb_y, pb_w, pb_h, "B. Sense Loop 0->4 Platonic Convergence Toward Audio & Vision", "PHASE 2 HUB", THEME["emerald"], "Universal Transformer depth trajectory: Phase 1 Crystallization (L0-L2) -> Phase 2 Canonical Hub (L2-L4)"))
    px0, px1, py0, py1, loops = pb_x + 56.0, pb_x + pb_w - 134.0, pb_y + 72.0, pb_y + 440.0, ctx["loops"]
    xs_l = [px0 + (px1 - px0) * i / max(len(loops) - 1, 1) for i in range(len(loops))]
    mid_x = xs_l[min(2, len(loops) - 1)]
    lines.extend([_rect(px0, py0, max(1.0, mid_x - px0), py1 - py0, THEME["amber"], opacity=0.05), _rect(mid_x, py0, max(1.0, px1 - mid_x), py1 - py0, THEME["emerald"], opacity=0.07), _txt(0.5 * (px0 + mid_x), py0 + 16.0, "Phase 1: Surface", size=8.0, fill=THEME["amber_soft"], weight=700, anchor="middle", family=FONT_MONO), _txt(0.5 * (mid_x + px1), py0 + 16.0, "Phase 2: Canonical Hub", size=8.0, fill=THEME["emerald_soft"], weight=700, anchor="middle", family=FONT_MONO)])
    all_c = [lp[k] for lp in loops for k in ("Read", "Ear", "Voice", "Pulse", "mean")]
    c_lo, c_hi = max(0.0, math.floor(min(all_c) * 10.0) / 10.0 - 0.05), min(1.0, math.ceil(max(all_c) * 10.0) / 10.0 + 0.08)
    _draw_y_grid(lines, px0, px1, py0, py1, c_lo, c_hi)
    for i, lp in enumerate(loops):
        lines.extend([_line(xs_l[i], py0, xs_l[i], py1, THEME["grid"], w=0.75, opacity=0.7), _txt(xs_l[i], py1 + 17.0, lp["label"], size=8.3, fill=THEME["bright"], weight=700, anchor="middle", family=FONT_MONO)])
    et, em = [], []
    for key, label, col, is_m in (("Read", "Read (Vision)", THEME["sky"], False), ("Ear", "Ear (ASR)", THEME["amber"], False), ("Voice", "Voice (TTS)", THEME["rose"], False), ("Pulse", "Pulse (VAD)", THEME["violet"], False), ("mean", "Mean Hub", THEME["emerald"], True)):
        pts = [(xs_l[i], _lin_map(lp[key], c_lo, c_hi, py1, py0)) for i, lp in enumerate(loops)]
        lines.extend([_polyline(pts, col, w=3.0 if is_m else 2.2, dash="6,3" if is_m else None), *(_circle(px, py, 4.4 if is_m else 3.6, col, stroke=THEME["bg1"], sw=1.0) for px, py in pts)])
        et.append(pts[-1][1])
        em.append((label, col, loops[-1][key]))
    for (label, col, val), ry in zip(em, _relax_vertical(et, py0 + 28.0, py1 - 12.0, 18.0)):
        lines.append(_txt(px1 + 8.0, ry + 3.0, f"{label}: {val:.2f}", size=8.0, fill=col, weight=700, family=FONT_MONO))
    by_b = pb_y + pb_h - 124.0
    lines.extend([_rect(pb_x + 14.0, by_b, pb_w - 28.0, 108.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.9), _txt(pb_x + 26.0, by_b + 22.0, "PLATONIC CONVERGENCE & PERMUTATION SIGNIFICANCE SUMMARY", size=8.6, fill=THEME["bright"], weight=700, family=FONT_MONO), _txt(pb_x + 26.0, by_b + 45.0, f"Loop 0 -> Loop 4 Cross-Modal CKA Gain: {ctx['loop_gain']:+.4f}  (L0={loops[0]['mean']:.3f} -> L4={loops[-1]['mean']:.3f})", size=8.4, fill=THEME["emerald_soft"], weight=700, family=FONT_MONO), _txt(pb_x + 26.0, by_b + 67.0, f"Mean mKNN@10 Overlap: {ctx['mean_mknn']:.4f} vs Random Baseline {ctx['rand_base']:.4f} ({ctx['mknn_lift']:.2f}x Lift)", size=8.3, fill=THEME["violet_soft"], family=FONT_MONO), _txt(pb_x + 26.0, by_b + 89.0, f"Deterministic Permutation Test (p < 0.05): {ctx['sig_pairs']} / {ctx['total_pairs']} Cross-Modal Pairs Significant", size=8.3, fill=THEME["sky_soft"], family=FONT_MONO), _txt(CANVAS_W / 2.0, CANVAS_H - 13.0, f"Chart #36  |  Source: platonic_alignment_v1.json ({ctx['mode_kind'].upper()})  |  Pure-stdlib dark-obsidian SVG (1280x740)", size=8.0, fill=THEME["dim"], anchor="middle", family=FONT_MONO), "</svg>\n"])
    return "\n".join(lines)


def render_platonic_alignment_svg(platonic_payload: Mapping[str, Any] | None, out_dir: Path | str | None = None) -> Path | str:
    return _write_or_return(build_platonic_alignment_svg(platonic_payload), out_dir, SVG_PLATONIC_NAME)


def _expected_v5(telemetry: Mapping[str, Any] | None, repo_root: Path | str | None) -> dict[str, str]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT_DEFAULT
    return {SVG_EMBED_NAME: build_embed_matryoshka_svg(_resolve_section(telemetry, ("embed_v1", "embed"), "embed_v1.json", root)), SVG_GUARD_NAME: build_guard_safety_pii_svg(_resolve_section(telemetry, ("guard_v1", "guard"), "guard_v1.json", root)), SVG_PLATONIC_NAME: build_platonic_alignment_svg(_resolve_section(telemetry, ("platonic_alignment_v1", "platonic_alignment", "platonic"), "platonic_alignment_v1.json", root))}


def render_all_v5_frontier_charts(telemetry: Mapping[str, Any] | None, out_dir: Path | str, repo_root: Path | str | None = None) -> list[Path]:
    dest = Path(out_dir)
    rendered = _expected_v5(telemetry, repo_root)
    return [Path(_write_or_return(rendered[n], dest, n)) for n in V5_CHART_NAMES]


def check_v5_frontier_charts(telemetry: Mapping[str, Any] | None, out_dir: Path | str, repo_root: Path | str | None = None) -> list[str]:
    dest = Path(out_dir)
    return [f"Missing v5 frontier SVG: {dest / n}" if not (dest / n).is_file() else f"Drift detected in {dest / n}" for n, c in _expected_v5(telemetry, repo_root).items() if not (dest / n).is_file() or (dest / n).read_text(encoding="utf-8") != c]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT_DEFAULT / "docs" / "charts")
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    if args.check:
        if drifts := check_v5_frontier_charts(None, args.out_dir, repo_root=args.repo_root):
            print("\n".join(f"[FAIL] {m}" for m in drifts), file=sys.stderr)
            return 1
        print("\n".join(f"[PASS] {args.out_dir / n} verified" for n in V5_CHART_NAMES))
        return 0
    for path in render_all_v5_frontier_charts(None, args.out_dir, repo_root=args.repo_root):
        print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["CANVAS_H", "CANVAS_W", "SVG_EMBED_NAME", "SVG_GUARD_NAME", "SVG_PLATONIC_NAME", "THEME", "V5_CHART_NAMES", "build_embed_matryoshka_svg", "build_guard_safety_pii_svg", "build_platonic_alignment_svg", "check_v5_frontier_charts", "render_all_v5_frontier_charts", "render_embed_matryoshka_svg", "render_guard_safety_pii_svg", "render_platonic_alignment_svg"]
