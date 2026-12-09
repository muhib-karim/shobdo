"""30th dark-obsidian flagship SVG: Mechanistic Interpretability, ACT & Systems Roofline.

Pure Python stdlib; 100% dynamically driven from the JSON schema emitted by
``scripts/colab_exp_causal_interp.py`` (``causal_interp_v2.json``). Zero hardcoded
metric literals, zero Unicode em-dashes (U+2014), byte-for-byte deterministic.

Panels (viewBox 0 0 1280 780):
  - Panel A (Top-Left): Universal Transformer ACT Loop-1..4 Early-Exit CER vs Encoder FLOPs (10 Sense Modes)
  - Panel B (Top-Right): Causal Activation Patching Mediation & Layerwise Dialect Probing (Loops 1..4)
  - Panel C (Bottom-Left): Production Multi-Thread Roofline (1T/2T/4T/8T) with P50/P95/P99 Tail Whiskers
  - Panel D (Bottom-Right): Layerwise PTQ Weight SQNR (dB) & Safe Selective-INT8 FP32 Retention (7 Shards)
"""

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
SVG_NAME = "v2_causal_patching_and_act_frontier.svg"
CAUSAL_INTERP_CHART_NAMES: tuple[str, ...] = (SVG_NAME,)

THEME: dict[str, str] = {
    "bg0": "#070B19",
    "bg1": "#0B1120",
    "bg2": "#121C31",
    "panel": "#111827",
    "subcard": "#0C1425",
    "surface": "#142038",
    "track": "#17243D",
    "border": "#1E293B",
    "border_mid": "#243452",
    "border_hi": "#344A70",
    "grid": "#1B2942",
    "ink": "#F8FAFC",
    "silver": "#CBD5E1",
    "muted": "#94A3B8",
    "dim": "#64748B",
    "cyan": "#06B6D4",
    "cyan_hi": "#22D3EE",
    "cyan_soft": "#67E8F9",
    "sense": "#10B981",
    "sense_hi": "#34D399",
    "sense_soft": "#6EE7B7",
    "ear": "#F59E0B",
    "ear_hi": "#FBBF24",
    "ear_soft": "#FDE68A",
    "read": "#3B82F6",
    "read_hi": "#60A5FA",
    "read_soft": "#93C5FD",
    "voice": "#EF4444",
    "voice_hi": "#F87171",
    "voice_soft": "#FCA5A5",
    "rose": "#F43F5E",
    "rose_hi": "#FB7185",
    "rose_soft": "#FECDD3",
    "violet": "#8B5CF6",
    "violet_hi": "#A78BFA",
    "violet_soft": "#DDD6FE",
    "slate": "#475569",
    "slate_hi": "#64748B",
    "slate_soft": "#94A3B8",
}

FONT_SANS = (
    "'Plus Jakarta Sans', 'Inter', 'Noto Sans Bengali', 'DejaVu Sans', "
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
)
FONT_MONO = "'JetBrains Mono', 'DejaVu Sans Mono', ui-monospace, Menlo, monospace"

_ACTIVE_STATUSES = frozenset({"ok", "dry_run_synthetic", "dry_run_header_only"})


# ---------------------------------------------------------------------------
# Sanitization, Formatting & Geometry Helpers
# ---------------------------------------------------------------------------


def _clean(value: Any) -> str:
    text = str(value).replace("\u2014", " - ").replace("\r", " ").replace("\n", " ")
    return " ".join(text.split())


def _esc(value: Any) -> str:
    return escape(_clean(value), quote=True)


def _f(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _i(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _is_active(rec: Any) -> bool:
    if not isinstance(rec, Mapping):
        return False
    status = str(rec.get("status") or "").strip().lower()
    return (status in _ACTIVE_STATUSES) or (not status and len(rec) > 0)


def _lin_map(val: float, lo: float, hi: float, a0: float, a1: float) -> float:
    if hi <= lo:
        return a0
    t = max(0.0, min(1.0, (float(val) - lo) / (hi - lo)))
    return a0 + t * (a1 - a0)


def _log_map(val: float, lo: float, hi: float, a0: float, a1: float) -> float:
    cl = max(lo, min(hi, float(val)))
    t = (math.log10(cl) - math.log10(lo)) / max(1e-9, math.log10(hi) - math.log10(lo))
    return a0 + t * (a1 - a0)


def _relax_vertical_positions(
    targets: list[float],
    lo: float,
    hi: float,
    min_gap: float,
) -> list[float]:
    n = len(targets)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda idx: (targets[idx], idx))
    pos = [max(lo, min(hi, targets[i])) for i in order]
    eff_gap = min(min_gap, (hi - lo) / max(1, n - 1)) if n > 1 else min_gap
    for _ in range(22):
        for k in range(1, n):
            if pos[k] - pos[k - 1] < eff_gap:
                mid = 0.5 * (pos[k] + pos[k - 1])
                pos[k - 1] = mid - 0.5 * eff_gap
                pos[k] = mid + 0.5 * eff_gap
        if pos[0] < lo:
            pos[0] = lo
        for k in range(1, n):
            if pos[k] < pos[k - 1] + eff_gap:
                pos[k] = pos[k - 1] + eff_gap
        if pos[-1] > hi:
            pos[-1] = hi
        for k in range(n - 2, -1, -1):
            if pos[k] > pos[k + 1] - eff_gap:
                pos[k] = pos[k + 1] - eff_gap
    out = [0.0] * n
    for rank, orig_idx in enumerate(order):
        out[orig_idx] = pos[rank]
    return out


# ---------------------------------------------------------------------------
# Pure-Stdlib Dark-Obsidian SVG Primitives
# ---------------------------------------------------------------------------


def _txt(
    x: float,
    y: float,
    text: str,
    *,
    size: float = 10.0,
    fill: str = THEME["ink"],
    weight: int | str | None = None,
    anchor: str | None = None,
    family: str = FONT_SANS,
    opacity: float | None = None,
    rotate: float | None = None,
) -> str:
    parts = [f'<text x="{x:.1f}" y="{y:.1f}"']
    if rotate is not None:
        parts.append(f' transform="rotate({rotate:g} {x:.1f} {y:.1f})"')
    if anchor:
        parts.append(f' text-anchor="{anchor}"')
    parts.append(f' font-family="{family}" font-size="{size:g}"')
    if weight is not None:
        parts.append(f' font-weight="{weight}"')
    if opacity is not None:
        parts.append(f' opacity="{opacity:.2f}"')
    parts.append(f' fill="{fill}">{_esc(text)}</text>')
    return "  " + "".join(parts)


def _rect(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    *,
    rx: float = 0.0,
    stroke: str | None = None,
    sw: float = 1.0,
    opacity: float | None = None,
    dash: str | None = None,
) -> str:
    w_pos = max(0.5, float(w))
    h_pos = max(0.5, float(h))
    parts = [f'<rect x="{x:.1f}" y="{y:.1f}" width="{w_pos:.1f}" height="{h_pos:.1f}"']
    if rx > 0:
        parts.append(f' rx="{rx:g}"')
    parts.append(f' fill="{fill}"')
    if stroke:
        parts.append(f' stroke="{stroke}" stroke-width="{sw:g}"')
    if dash:
        parts.append(f' stroke-dasharray="{dash}"')
    if opacity is not None:
        parts.append(f' opacity="{opacity:.2f}"')
    parts.append("/>")
    return "  " + "".join(parts)


def _line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str,
    *,
    w: float = 1.0,
    dash: str | None = None,
    opacity: float | None = None,
    linecap: str | None = None,
) -> str:
    parts = [
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{w:g}"'
    ]
    if dash:
        parts.append(f' stroke-dasharray="{dash}"')
    if opacity is not None:
        parts.append(f' opacity="{opacity:.2f}"')
    if linecap:
        parts.append(f' stroke-linecap="{linecap}"')
    parts.append("/>")
    return "  " + "".join(parts)


def _polyline(
    pts: Sequence[tuple[float, float]],
    stroke: str,
    *,
    w: float = 2.0,
    dash: str | None = None,
    opacity: float | None = None,
) -> str:
    if len(pts) < 2:
        return ""
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    parts = [
        f'<polyline points="{pstr}" fill="none" stroke="{stroke}" '
        f'stroke-width="{w:g}" stroke-linejoin="round" stroke-linecap="round"'
    ]
    if dash:
        parts.append(f' stroke-dasharray="{dash}"')
    if opacity is not None:
        parts.append(f' opacity="{opacity:.2f}"')
    parts.append("/>")
    return "  " + "".join(parts)


def _polygon(
    pts: Sequence[tuple[float, float]],
    fill: str,
    *,
    opacity: float | None = None,
) -> str:
    if len(pts) < 3:
        return ""
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    parts = [f'<polygon points="{pstr}" fill="{fill}"']
    if opacity is not None:
        parts.append(f' opacity="{opacity:.2f}"')
    parts.append("/>")
    return "  " + "".join(parts)


def _circle(
    cx: float,
    cy: float,
    r: float,
    fill: str,
    *,
    stroke: str | None = None,
    sw: float = 1.0,
    opacity: float | None = None,
) -> str:
    parts = [f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max(0.5, r):.1f}" fill="{fill}"']
    if stroke:
        parts.append(f' stroke="{stroke}" stroke-width="{sw:g}"')
    if opacity is not None:
        parts.append(f' opacity="{opacity:.2f}"')
    parts.append("/>")
    return "  " + "".join(parts)


def _diamond(
    cx: float,
    cy: float,
    r: float,
    fill: str,
    *,
    stroke: str | None = None,
    sw: float = 1.0,
    opacity: float | None = None,
) -> str:
    pts = (
        f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} "
        f"{cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
    )
    parts = [f'<polygon points="{pts}" fill="{fill}"']
    if stroke:
        parts.append(f' stroke="{stroke}" stroke-width="{sw:g}"')
    if opacity is not None:
        parts.append(f' opacity="{opacity:.2f}"')
    parts.append("/>")
    return "  " + "".join(parts)


def _square(
    cx: float,
    cy: float,
    half: float,
    fill: str,
    *,
    stroke: str | None = None,
    sw: float = 1.0,
) -> str:
    return _rect(cx - half, cy - half, 2.0 * half, 2.0 * half, fill, rx=1.2, stroke=stroke, sw=sw)


def _pill(
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fg: str,
    bg: str,
    border: str,
    size: float = 8.4,
    weight: int = 700,
    mono: bool = True,
    bg_opacity: float = 0.18,
    dot_color: str | None = None,
) -> list[str]:
    out = [
        _rect(x, y, w, h, THEME["subcard"], rx=h / 2.0, opacity=0.96),
        _rect(x, y, w, h, bg, rx=h / 2.0, opacity=bg_opacity),
        _rect(x, y, w, h, "none", rx=h / 2.0, stroke=border, sw=0.95, opacity=0.82),
    ]
    if dot_color:
        dx = x + 11.5
        dy = y + h / 2.0
        out.append(_circle(dx, dy, 4.2, dot_color, opacity=0.22))
        out.append(_circle(dx, dy, 2.3, dot_color))
        tx = x + w / 2.0 + 4.5
    else:
        tx = x + w / 2.0
    out.append(
        _txt(
            tx,
            y + h * 0.69,
            text,
            size=size,
            fill=fg,
            weight=weight,
            anchor="middle",
            family=FONT_MONO if mono else FONT_SANS,
        )
    )
    return out


def _glass_panel(x: float, y: float, w: float, h: float, *, accent: str, rx: float = 12.0) -> list[str]:
    return [
        _rect(x, y, w, h, THEME["panel"], rx=rx, stroke=THEME["border_mid"], sw=1.1, opacity=0.96),
        _line(x + rx, y + 1.0, x + w - rx, y + 1.0, "#FFFFFF", w=0.75, opacity=0.09),
        _rect(x + 16.0, y, min(116.0, w * 0.24), 3.0, accent, rx=1.5, opacity=0.96),
    ]


# ---------------------------------------------------------------------------
# Panel A: Universal Transformer ACT Early-Exit CER vs Encoder FLOPs (10 Modes)
# ---------------------------------------------------------------------------


_ACT_MODE_STYLES: dict[str, tuple[str, bool]] = {
    # Deep compositional modes (warm amber / rose / violet)
    "<dialect>": (THEME["rose_hi"], True),
    "<en>": (THEME["ear_hi"], True),
    "<mix>": (THEME["violet_hi"], True),
    "<register>": ("#F472B6", False),
    "<bn>": ("#FDBA74", False),
    # Fast-converging modes (cool cyan / emerald / sky)
    "<fix>": (THEME["read_hi"], True),
    "<norm>": ("#38BDF8", False),
    "<roman>": ("#2DD4BF", False),
    "<punct>": (THEME["cyan_hi"], True),
    "<g2p>": (THEME["sense_hi"], True),
}


def _render_panel_a_act(
    lines: list[str],
    payload: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> dict[str, Any]:
    lines.extend(_glass_panel(x, y, w, h, accent=THEME["cyan_hi"]))
    exps = payload.get("experiments") or {}
    act = exps.get("act") or {}
    per_mode = act.get("per_mode") or {}
    ps = act.get("pareto_summary") or {}
    opt_map = ps.get("per_mode_optimal") or {}

    mean_exit = _f(ps.get("mean_optimal_exit_loop"))
    flops_saved = _f(ps.get("mean_encoder_flops_saved_pct"))
    tol_pp = _f(ps.get("cer_tolerance_pp"), 1.0) or 1.0

    pill_txt = (
        f"EXIT {mean_exit:.1f}L | -{flops_saved:.1f}% FLOPs"
        if (mean_exit is not None and flops_saved is not None)
        else "ACT 10-MODE EXIT"
    )
    lines.append(
        _txt(x + 16.0, y + 23.0, "A. Universal Transformer ACT: Early-Exit CER vs FLOPs", size=12.1, fill=THEME["ink"], weight=800)
    )
    lines.extend(_pill(x + w - 174.0, y + 9.5, 160.0, 19.5, pill_txt, fg=THEME["cyan_soft"], bg=THEME["cyan"], border=THEME["cyan_hi"], size=7.7))
    lines.append(
        _txt(
            x + 16.0,
            y + 38.5,
            f"10 Sense modes across Loops 1..4 (25% -> 100% FLOPs); diamond marks optimal exit (<={tol_pp:.1f}pp vs L4)",
            size=8.1,
            fill=THEME["muted"],
            family=FONT_MONO,
        )
    )

    if not _is_active(act) or not isinstance(per_mode, Mapping) or not per_mode:
        lines.append(_rect(x + 18, y + 54, w - 36, h - 72, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"]))
        lines.append(_txt(x + w / 2.0, y + h / 2.0, "ACT early-exit experiment omitted in this payload", size=11.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO))
        return {"mean_exit": None, "flops_saved": None, "modes": 0}

    # Parse mode trajectories across loops 1..4
    mode_rows: list[dict[str, Any]] = []
    loop_flops_pct: dict[int, float] = {1: 25.0, 2: 50.0, 3: 75.0, 4: 100.0}
    for mode_name, ldict in per_mode.items():
        if not isinstance(ldict, Mapping):
            continue
        pts: list[tuple[int, float]] = []
        for lnum in (1, 2, 3, 4):
            lrec = ldict.get(f"loop_{lnum}")
            if isinstance(lrec, Mapping):
                cer = _f(lrec.get("cer_pct"))
                if cer is not None:
                    pts.append((lnum, max(0.0, cer)))
                rf = _f(lrec.get("relative_encoder_flops"))
                if rf is not None:
                    loop_flops_pct[lnum] = rf * 100.0
        if not pts:
            continue
        opt_info = opt_map.get(mode_name) or {}
        opt_loop = _i(opt_info.get("optimal_exit_loop"), pts[-1][0])
        regime = str(opt_info.get("regime") or ("early_converging" if opt_loop <= 2 else "deep_reasoning"))
        col, is_hi = _ACT_MODE_STYLES.get(mode_name, (THEME["silver"], False))
        mode_rows.append({
            "mode": str(mode_name),
            "pts": pts,
            "opt_loop": opt_loop,
            "regime": regime,
            "color": col,
            "highlight": is_hi,
            "l4_cer": pts[-1][1],
        })

    if not mode_rows:
        lines.append(_rect(x + 18, y + 54, w - 36, h - 72, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"]))
        lines.append(_txt(x + w / 2.0, y + h / 2.0, "No valid ACT loop records found", size=11.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO))
        return {"mean_exit": None, "flops_saved": None, "modes": 0}

    # Plot rect leaves generous right margin (126px) for 10 zero-overlap mode endpoint tags
    ax0, ax1 = x + 50.0, x + w - 134.0
    ay0, ay1 = y + 52.0, y + h - 54.0

    max_cer = max(c for r in mode_rows for _, c in r["pts"])
    cer_top = max(36.0, max_cer * 1.12)

    # Smooth log1p compressed Y scale with dedicated 20px top margin for band badge
    def _t_cer(cer: float) -> float:
        return math.log1p(max(0.0, cer) / 1.2)

    t_max = _t_cer(cer_top)
    ay_data_top = ay0 + 20.0

    def map_y(cer: float) -> float:
        return ay1 - (_t_cer(cer) / max(1e-9, t_max)) * (ay1 - ay_data_top)

    x_pad = 22.0
    x_loop = {
        lnum: ax0 + x_pad + ((lnum - 1) / 3.0) * (ax1 - ax0 - 2.0 * x_pad)
        for lnum in (1, 2, 3, 4)
    }

    lines.append(_rect(ax0, ay0, ax1 - ax0, ay1 - ay0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))

    # Subtle shaded fast-exit band spanning Loop 1 -> Loop 2
    lines.append(_rect(ax0 + 1.0, ay0 + 1.0, (x_loop[2] + 16.0) - ax0 - 1.0, ay1 - ay0 - 2.0, "url(#ciEarlyZone)", rx=7.0))
    lines.append(_txt(ax0 + 8.0, ay0 + 13.0, "FAST EXIT (<=50% FLOPs)", size=7.0, fill=THEME["sense_soft"], weight=700, family=FONT_MONO))

    # Horizontal gridlines on compressed scale
    candidate_ticks = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 50.0, 100.0, 200.0]
    ticks = [t for t in candidate_ticks if t <= cer_top * 0.99]
    for tick in ticks:
        gy = map_y(tick)
        lines.append(_line(ax0, gy, ax1, gy, THEME["grid"], w=0.8, opacity=0.72))
        lines.append(_txt(ax0 - 6.0, gy + 3.0, f"{tick:.0f}%", size=7.9, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    # Vertical loop gridlines + FLOPs labels
    for lnum in (1, 2, 3, 4):
        gx = x_loop[lnum]
        lines.append(_line(gx, ay0, gx, ay1, THEME["grid"], w=0.85, dash="3,3" if lnum < 4 else None, opacity=0.70))
        lines.append(_txt(gx, ay1 + 13.0, f"Loop {lnum}", size=8.1, fill=THEME["ink"] if lnum in (2, 4) else THEME["silver"], weight=700 if lnum in (2, 4) else 500, anchor="middle", family=FONT_MONO))
        lines.append(_txt(gx, ay1 + 24.0, f"{loop_flops_pct[lnum]:.0f}% FLOPs", size=7.1, fill=THEME["cyan_soft"] if lnum <= 2 else THEME["muted"], anchor="middle", family=FONT_MONO))

    lines.append(_txt(x + 14.0, (ay0 + ay1) / 2.0, "CER % (log-compressed, lower better)", size=8.1, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90))

    # Plot secondary modes first, then highlighted modes on top
    ordered_draw = sorted(mode_rows, key=lambda r: (r["highlight"], r["l4_cer"]))
    for r in ordered_draw:
        xy = [(x_loop[lnum], map_y(cer)) for lnum, cer in r["pts"]]
        sw = 2.25 if r["highlight"] else 1.35
        op = 0.96 if r["highlight"] else 0.72
        if r["highlight"]:
            lines.append(_polyline(xy, r["color"], w=4.8, opacity=0.14))
        lines.append(_polyline(xy, r["color"], w=sw, opacity=op))
        for lnum, cer in r["pts"]:
            px, py = x_loop[lnum], map_y(cer)
            if lnum == r["opt_loop"]:
                lines.append(_diamond(px, py, 5.4 if r["highlight"] else 4.4, r["color"], stroke=THEME["ink"], sw=1.25))
            else:
                lines.append(_circle(px, py, 3.0 if r["highlight"] else 2.4, r["color"], stroke=THEME["bg0"], sw=0.9))

    # Zero-overlap right-hand endpoint label column for all 10 modes
    lbl_targets = [map_y(r["l4_cer"]) for r in mode_rows]
    relaxed_ys = _relax_vertical_positions(lbl_targets, ay0 + 9.0, ay1 - 5.0, min_gap=20.0)
    lbl_x = ax1 + 14.0
    for r, ny in zip(mode_rows, relaxed_ys):
        end_x, end_y = x_loop[r["pts"][-1][0]], map_y(r["l4_cer"])
        # Elbow connector from Loop 4 dot to aligned right label
        mid_x = ax1 + 6.0
        lines.append(_polyline([(end_x + 4.0, end_y), (mid_x, end_y), (lbl_x - 3.0, ny)], r["color"], w=0.85, opacity=0.65))
        tag = f"{r['mode']} L{r['opt_loop']} {r['l4_cer']:.1f}%"
        lines.append(
            _txt(
                lbl_x,
                ny + 3.0,
                tag,
                size=7.4 if r["highlight"] else 7.0,
                fill=r["color"] if r["highlight"] else THEME["silver"],
                weight=700 if r["highlight"] else 500,
                family=FONT_MONO,
            )
        )

    # Bottom compact legend inside Panel A
    leg_y = y + h - 10.5
    lines.append(_line(x + 18.0, leg_y - 3.0, x + 32.0, leg_y - 3.0, THEME["cyan_hi"], w=2.2))
    lines.append(_txt(x + 37.0, leg_y, "Fast (<punct>/<g2p>/<fix>)", size=7.4, fill=THEME["cyan_soft"], family=FONT_MONO))
    lines.append(_line(x + 216.0, leg_y - 3.0, x + 230.0, leg_y - 3.0, THEME["rose_hi"], w=2.2))
    lines.append(_txt(x + 235.0, leg_y, "Deep (<dialect>/<mix>/<en>)", size=7.4, fill=THEME["rose_soft"], family=FONT_MONO))
    lines.append(_diamond(x + 426.0, leg_y - 3.0, 4.0, THEME["ear_hi"], stroke=THEME["ink"], sw=1.0))
    lines.append(_txt(x + 435.0, leg_y, "Optimal ACT Exit", size=7.4, fill=THEME["silver"], family=FONT_MONO))

    return {
        "mean_exit": mean_exit,
        "flops_saved": flops_saved,
        "modes": len(mode_rows),
    }


# ---------------------------------------------------------------------------
# Panel B: Causal Activation Patching Mediation & Layerwise Dialect Probing
# ---------------------------------------------------------------------------


def _render_panel_b_patching(
    lines: list[str],
    payload: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> dict[str, Any]:
    lines.extend(_glass_panel(x, y, w, h, accent=THEME["violet_hi"]))
    exps = payload.get("experiments") or {}
    patching = exps.get("patching") or {}
    cp = patching.get("causal_patching") or {}
    rp = patching.get("representation_probing") or {}
    cp_loops = cp.get("per_loop") or {}
    rp_layers = rp.get("per_layer") or {}
    cka_list = rp.get("adjacent_loop_cka") or []

    peak_loop = _i(cp.get("peak_causal_mediation_loop"), 2)
    n_pairs = _i(patching.get("n_matched_pairs"), 0)
    n_regions = len(patching.get("regions") or []) or 5

    lines.append(
        _txt(x + 16.0, y + 23.0, "B. Causal Loop Patching & 5-Region Dialect Probing", size=12.1, fill=THEME["ink"], weight=800)
    )
    lines.extend(
        _pill(
            x + w - 166.0,
            y + 9.5,
            152.0,
            19.5,
            f"CAUSAL PEAK: LOOP {peak_loop}",
            fg=THEME["violet_soft"],
            bg=THEME["violet"],
            border=THEME["violet_hi"],
            size=7.8,
        )
    )
    lines.append(
        _txt(
            x + 16.0,
            y + 38.5,
            f"Counterfactual loop patching (N={n_pairs} pairs, {n_regions} regions): Flip Rate, Logit Recovery & Probe Acc",
            size=8.0,
            fill=THEME["muted"],
            family=FONT_MONO,
        )
    )

    loop_nums = [1, 2, 3, 4]
    flip_pts: list[tuple[int, float]] = []
    med_pts: list[tuple[int, float]] = []
    probe_pts: list[tuple[int, float]] = []
    fdr_by_loop: dict[int, float] = {}

    for lnum in loop_nums:
        lk = f"loop_{lnum}"
        crec = cp_loops.get(lk) or {}
        rrec = rp_layers.get(lk) or {}
        fl = _f(crec.get("causal_region_flip_rate_pct"))
        if fl is not None:
            flip_pts.append((lnum, fl))
        md = _f(crec.get("causal_logit_mediation_mean"))
        if md is not None:
            med_pts.append((lnum, md * 100.0))
        pr = _f(rrec.get("linear_probe_accuracy_pct"))
        if pr is not None:
            probe_pts.append((lnum, pr))
        fdr = _f(rrec.get("fisher_discriminant_ratio"))
        if fdr is not None:
            fdr_by_loop[lnum] = fdr

    if not _is_active(patching) or (not flip_pts and not med_pts and not probe_pts):
        lines.append(_rect(x + 18, y + 54, w - 36, h - 72, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"]))
        lines.append(_txt(x + w / 2.0, y + h / 2.0, "Causal patching experiment omitted in this payload", size=11.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO))
        return {"peak_loop": None, "peak_flip": None, "peak_med": None, "n_pairs": 0}

    bx0, bx1 = x + 50.0, x + w - 20.0
    by0, by1 = y + 54.0, y + h - 74.0

    all_vals = [v for _, v in flip_pts + med_pts + probe_pts]
    y_lo = min(0.0, math.floor(min(all_vals) / 10.0) * 10.0)
    y_hi = max(124.0, math.ceil((max(all_vals) + 22.0) / 10.0) * 10.0)

    def map_y(val: float) -> float:
        return by1 - _lin_map(val, y_lo, y_hi, 0.0, by1 - by0)

    x_pad = 44.0
    x_loop = {
        lnum: bx0 + x_pad + ((lnum - 1) / 3.0) * (bx1 - bx0 - 2.0 * x_pad)
        for lnum in loop_nums
    }

    lines.append(_rect(bx0, by0, bx1 - bx0, by1 - by0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))

    # Highlight peak causal mediation loop with vertical spotlight column
    if peak_loop in x_loop:
        px_pk = x_loop[peak_loop]
        lines.append(_rect(px_pk - 34.0, by0 + 1.0, 68.0, by1 - by0 - 2.0, "url(#ciPeakBand)", rx=5.0))
        peak_fdr = fdr_by_loop.get(peak_loop)
        pk_lbl = f"PEAK L{peak_loop} (FDR {peak_fdr:.2f})" if peak_fdr is not None else f"PEAK MEDIATION L{peak_loop}"
        pk_x = max(bx0 + 6.0, min(bx1 - 122.0, px_pk - 58.0))
        lines.extend(_pill(pk_x, by0 + 6.0, 116.0, 16.5, pk_lbl, fg=THEME["violet_soft"], bg=THEME["violet"], border=THEME["violet_hi"], size=7.0, bg_opacity=0.22))

    # Horizontal gridlines (0, 25, 50, 75, 100%)
    for tick in (0, 25, 50, 75, 100):
        if tick < y_lo or tick > y_hi:
            continue
        gy = map_y(float(tick))
        lines.append(_line(bx0, gy, bx1, gy, THEME["grid"], w=0.8, opacity=0.72))
        lines.append(_txt(bx0 - 6.0, gy + 3.0, f"{tick}%", size=7.9, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    # Vertical gridlines & Loop ticks
    for lnum in loop_nums:
        gx = x_loop[lnum]
        is_pk = lnum == peak_loop
        lines.append(_line(gx, by0, gx, by1, THEME["violet_hi"] if is_pk else THEME["grid"], w=1.0 if is_pk else 0.8, dash="3,3" if is_pk else None, opacity=0.72))
        lines.append(_txt(gx, by1 + 14.0, f"Loop {lnum}", size=8.3, fill=THEME["violet_soft"] if is_pk else THEME["silver"], weight=700 if is_pk else 500, anchor="middle", family=FONT_MONO))

    lines.append(_txt(x + 14.0, (by0 + by1) / 2.0, "Mediation / Flip / Probe (%)", size=8.2, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90))

    # Area fill under Causal Flip Rate
    if len(flip_pts) >= 2:
        f_xy = [(x_loop[l], map_y(v)) for l, v in flip_pts]
        poly = list(f_xy) + [(f_xy[-1][0], by1), (f_xy[0][0], by1)]
        lines.append(_polygon(poly, "url(#ciFlipArea)", opacity=0.90))

    # Draw 3 mechanistic series
    if len(probe_pts) >= 2:
        p_xy = [(x_loop[l], map_y(v)) for l, v in probe_pts]
        lines.append(_polyline(p_xy, THEME["sense_hi"], w=2.0, dash="5,3", opacity=0.92))
        for px, py in p_xy:
            lines.append(_square(px, py, 3.6, THEME["bg0"], stroke=THEME["sense_hi"], sw=1.5))

    if len(med_pts) >= 2:
        m_xy = [(x_loop[l], map_y(v)) for l, v in med_pts]
        lines.append(_polyline(m_xy, THEME["cyan_hi"], w=2.3, opacity=0.96))
        for px, py in m_xy:
            lines.append(_diamond(px, py, 4.6, THEME["cyan_hi"], stroke=THEME["bg0"], sw=1.15))

    if len(flip_pts) >= 2:
        f_xy = [(x_loop[l], map_y(v)) for l, v in flip_pts]
        lines.append(_polyline(f_xy, THEME["violet_hi"], w=5.6, opacity=0.16))
        lines.append(_polyline(f_xy, THEME["violet_hi"], w=2.6, opacity=0.98))
        for px, py in f_xy:
            lines.append(_circle(px, py, 4.6, THEME["violet_hi"], stroke=THEME["bg0"], sw=1.25))

    # Collision-free per-loop value badges (3 values cleanly separated even when close!)
    flip_map = dict(flip_pts)
    med_map = dict(med_pts)
    probe_map = dict(probe_pts)
    for lnum in loop_nums:
        col_items: list[tuple[float, str, str, str]] = []
        if lnum in probe_map:
            col_items.append((map_y(probe_map[lnum]) - 11.0, f"{probe_map[lnum]:.1f}%", THEME["sense_hi"], THEME["sense_soft"]))
        if lnum in flip_map:
            col_items.append((map_y(flip_map[lnum]) - 1.0, f"{flip_map[lnum]:.1f}%", THEME["violet_hi"], THEME["violet_soft"]))
        if lnum in med_map:
            col_items.append((map_y(med_map[lnum]) + 11.0, f"{med_map[lnum]:.1f}%", THEME["cyan_hi"], THEME["cyan_soft"]))
        if not col_items:
            continue
        top_bound = by0 + (32.0 if lnum == peak_loop else 12.0)
        ys = _relax_vertical_positions([it[0] for it in col_items], top_bound, by1 - 9.0, min_gap=16.5)
        gx = x_loop[lnum]
        # Offset badge slightly right of the marker stem so markers stay visible too
        bx_off = 22.0 if lnum < 4 else -24.0
        for (_, val_txt, stroke_c, fg_c), ny in zip(col_items, ys):
            bw = 38.0
            bh = 13.5
            cx_b = gx + bx_off
            lines.append(_rect(cx_b - bw / 2.0, ny - bh / 2.0, bw, bh, THEME["bg0"], rx=4.0, stroke=stroke_c, sw=0.85, opacity=0.92))
            lines.append(_txt(cx_b, ny + 2.8, val_txt, size=7.2, fill=fg_c, weight=700, anchor="middle", family=FONT_MONO))

    # Adjacent-Loop Linear CKA transition strip below X-axis
    if cka_list:
        cka_bits = [
            f"L{_i(c.get('from_loop'))}->L{_i(c.get('to_loop'))}: {_f(c.get('linear_cka'), 0.0):.2f}"
            for c in cka_list
            if isinstance(c, Mapping) and _f(c.get("linear_cka")) is not None
        ]
        if cka_bits:
            lines.append(_txt((bx0 + bx1) / 2.0, by1 + 29.0, "Adjacent Loop Linear CKA: " + " | ".join(cka_bits), size=7.6, fill=THEME["muted"], anchor="middle", family=FONT_MONO))

    # Bottom 3-series legend inside Panel B
    leg_y = y + h - 11.5
    lines.append(_circle(x + 22.0, leg_y - 3.0, 3.8, THEME["violet_hi"]))
    lines.append(_txt(x + 30.0, leg_y, "Causal Flip Rate (%)", size=7.5, fill=THEME["violet_soft"], weight=700, family=FONT_MONO))
    lines.append(_diamond(x + 194.0, leg_y - 3.0, 4.0, THEME["cyan_hi"]))
    lines.append(_txt(x + 202.0, leg_y, "Logit Recovery (%)", size=7.5, fill=THEME["cyan_soft"], weight=700, family=FONT_MONO))
    lines.append(_square(x + 362.0, leg_y - 3.0, 3.2, THEME["bg0"], stroke=THEME["sense_hi"], sw=1.4))
    lines.append(_txt(x + 370.0, leg_y, "5-Region Probe Acc (%)", size=7.5, fill=THEME["sense_soft"], weight=700, family=FONT_MONO))

    return {
        "peak_loop": peak_loop,
        "peak_flip": flip_map.get(peak_loop),
        "peak_med": med_map.get(peak_loop),
        "n_pairs": n_pairs,
    }


# ---------------------------------------------------------------------------
# Panel C: Multi-Thread Roofline (1T/2T/4T/8T) with P50 / P95 / P99 Whiskers
# ---------------------------------------------------------------------------


_ENGINE_SPECS: tuple[tuple[str, str, str, float], ...] = (
    ("read_v21_page", "Read v2.1", THEME["read_hi"], -6.0),
    ("sense_v2_10mode", "Sense v2", THEME["sense_hi"], -3.0),
    ("voice_v2_pro", "Voice Pro", THEME["rose_hi"], 0.0),
    ("voice_v2_lite", "Voice Lite", THEME["violet_hi"], 3.0),
    ("ear_v14_320ms", "Ear v1.4", THEME["ear_hi"], 6.0),
)


def _render_panel_c_roofline(
    lines: list[str],
    payload: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> dict[str, Any]:
    lines.extend(_glass_panel(x, y, w, h, accent=THEME["sense_hi"]))
    exps = payload.get("experiments") or {}
    roof = exps.get("roofline") or {}
    engines = roof.get("engines") or {}
    threads = [_i(t, 1) for t in (roof.get("threads_requested") or payload.get("threads_requested") or [1, 2, 4, 8])]
    threads = sorted(set(t for t in threads if t > 0)) or [1, 2, 4, 8]
    repeats = _i(roof.get("repeats"), _i(payload.get("repeats"), 25))

    rows: list[dict[str, Any]] = []
    for eid, label, col, jitter in _ENGINE_SPECS:
        eobj = engines.get(eid)
        if not _is_active(eobj):
            continue
        pt_map = eobj.get("per_thread") or {}
        pts: list[dict[str, Any]] = []
        for t in threads:
            trec = pt_map.get(str(t)) or {}
            p50 = _f(trec.get("p50_ms"))
            p95 = _f(trec.get("p95_ms"), p50)
            p99 = _f(trec.get("p99_ms"), p95)
            if p50 is not None and p50 > 0:
                pts.append({
                    "t": t,
                    "p50": p50,
                    "p95": max(p50, p95 or p50),
                    "p99": max(p50, p99 or p50),
                    "speedup": _f(trec.get("speedup_vs_1t"), 1.0) or 1.0,
                    "eff": _f(trec.get("amdahl_efficiency_pct"), 100.0) or 100.0,
                })
        if not pts:
            continue
        p1 = next((p for p in pts if p["t"] == 1), pts[0])
        rec_t = _i(eobj.get("recommended_threads"), 1)
        tail_r = _f(eobj.get("tail_amplification_p99_to_p50"))
        if tail_r is None and p1["p50"] > 0:
            tail_r = p1["p99"] / p1["p50"]
        rows.append({
            "id": eid,
            "label": label,
            "color": col,
            "jitter": jitter,
            "pts": pts,
            "p1_p50": p1["p50"],
            "p1_p99": p1["p99"],
            "rec_t": rec_t,
            "tail_r": tail_r or 1.0,
            "amdahl_p": _f(eobj.get("amdahl_parallel_fraction"), 0.0) or 0.0,
            "p_last_speedup": pts[-1]["speedup"],
        })

    lines.append(
        _txt(x + 16.0, y + 23.0, "C. Multi-Thread Roofline: 1T/2T/4T/8T & P50/P95/P99", size=12.1, fill=THEME["ink"], weight=800)
    )
    lines.extend(
        _pill(
            x + w - 166.0,
            y + 9.5,
            152.0,
            19.5,
            f"{len(rows)} ENGINES | 1T EDGE",
            fg=THEME["sense_soft"],
            bg=THEME["sense"],
            border=THEME["sense_hi"],
            size=7.7,
        )
    )
    lines.append(
        _txt(
            x + 16.0,
            y + 38.5,
            f"Log10 latency (ms, {repeats} repeats) with P50 dot + P95 tick + P99 whisker; 1T=100% Amdahl efficiency",
            size=8.0,
            fill=THEME["muted"],
            family=FONT_MONO,
        )
    )

    if not _is_active(roof) or not rows:
        lines.append(_rect(x + 18, y + 54, w - 36, h - 72, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"]))
        lines.append(_txt(x + w / 2.0, y + h / 2.0, "Systems roofline experiment omitted in this payload", size=11.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO))
        return {"ear_1t_p50": None, "ear_tail": None, "n_engines": 0}

    # Left sub-plot (log10 ms curves + whiskers): x+48 .. x+362 (w=314)
    cx0, cx1 = x + 48.0, x + 362.0
    cy0, cy1 = y + 52.0, y + h - 54.0

    all_ms = [v for r in rows for p in r["pts"] for v in (p["p50"], p["p99"])]
    ms_lo = max(1.0, min(all_ms) * 0.68)
    ms_hi = max(250.0, max(all_ms) * 1.42)
    cy_data_top = cy0 + 20.0

    def map_y(ms: float) -> float:
        return cy1 - _log_map(ms, ms_lo, ms_hi, 0.0, cy1 - cy_data_top)

    tx_pad = 30.0
    t_x = {
        t: cx0 + tx_pad + (i / max(1, len(threads) - 1)) * (cx1 - cx0 - 2.0 * tx_pad)
        for i, t in enumerate(threads)
    }

    lines.append(_rect(cx0, cy0, cx1 - cx0, cy1 - cy0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))

    # Highlight 1T edge sweet-spot band
    if 1 in t_x:
        lines.append(_rect(t_x[1] - 21.0, cy0 + 1.0, 42.0, cy1 - cy0 - 2.0, "url(#ciSweet1T)", rx=5.0))
        lines.append(_txt(t_x[1], cy0 + 11.5, "1T EDGE", size=6.9, fill=THEME["sense_hi"], weight=800, anchor="middle", family=FONT_MONO))

    # Log10 horizontal ticks
    for lt in (5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0):
        if lt < ms_lo * 0.96 or lt > ms_hi * 1.02:
            continue
        gy = map_y(lt)
        lines.append(_line(cx0, gy, cx1, gy, THEME["grid"], w=0.8, opacity=0.72))
        lines.append(_txt(cx0 - 6.0, gy + 3.0, f"{lt:.0f}", size=7.8, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    for t in threads:
        gx = t_x[t]
        is_1t = t == 1
        lines.append(_line(gx, cy0, gx, cy1, THEME["sense"] if is_1t else THEME["grid"], w=1.0 if is_1t else 0.8, dash="3,3" if is_1t else None, opacity=0.72))
        lines.append(_txt(gx, cy1 + 13.5, f"{t}T", size=8.2, fill=THEME["sense_hi"] if is_1t else THEME["silver"], weight=700 if is_1t else 500, anchor="middle", family=FONT_MONO))

    lines.append(_txt(x + 14.0, (cy0 + cy1) / 2.0, "Latency ms (log10)", size=8.1, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90))
    lines.append(_txt((cx0 + cx1) / 2.0, cy1 + 26.5, "ONNX Runtime Intra-Op Threads (P50 + P95/P99 Tail)", size=7.8, fill=THEME["silver"], weight=600, anchor="middle"))

    # Plot P50 curves + jittered P50->P95->P99 upper tail whiskers
    for r in rows:
        p50_xy = [(t_x[p["t"]], map_y(p["p50"])) for p in r["pts"]]
        lines.append(_polyline(p50_xy, r["color"], w=2.15, opacity=0.95))
        for p in r["pts"]:
            px = t_x[p["t"]]
            wx = px + r["jitter"]
            y50 = map_y(p["p50"])
            y95 = map_y(p["p95"])
            y99 = map_y(p["p99"])
            # Upper tail whisker (ensure visible stub even when tail is tight!)
            y99_vis = min(y99, y50 - 3.5)
            y95_vis = min(y95, y50 - 1.8)
            lines.append(_line(wx, y50, wx, y99_vis, r["color"], w=1.25, opacity=0.82))
            lines.append(_line(wx - 2.6, y95_vis, wx + 2.6, y95_vis, r["color"], w=1.1, opacity=0.88))
            lines.append(_line(wx - 3.2, y99_vis, wx + 3.2, y99_vis, THEME["ink"], w=1.1, opacity=0.85))
            # P50 marker (ringed at recommended_threads)
            if p["t"] == r["rec_t"]:
                lines.append(_circle(px, y50, 5.8, r["color"], opacity=0.22))
                lines.append(_circle(px, y50, 3.8, r["color"], stroke=THEME["ink"], sw=1.25))
            else:
                lines.append(_circle(px, y50, 3.3, r["color"], stroke=THEME["bg0"], sw=1.0))

    # Right summary table inside Panel C: x+374 .. x+w-16 (w=246)
    tx0, ty0, tw, th = x + 374.0, y + 52.0, w - 390.0, cy1 - cy0
    lines.append(_rect(tx0, ty0, tw, th, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))
    hdr_y = ty0 + 16.5
    lines.append(_txt(tx0 + 10.0, hdr_y, "ENGINE", size=7.3, fill=THEME["cyan_hi"], weight=800, family=FONT_MONO))
    lines.append(_txt(tx0 + 130.0, hdr_y, "1T P50", size=7.3, fill=THEME["sense_soft"], weight=800, anchor="end", family=FONT_MONO))
    lines.append(_txt(tx0 + 184.0, hdr_y, "P99/50", size=7.3, fill=THEME["muted"], weight=800, anchor="end", family=FONT_MONO))
    lines.append(_txt(tx0 + tw - 8.0, hdr_y, "REC", size=7.3, fill=THEME["ear_soft"], weight=800, anchor="end", family=FONT_MONO))
    lines.append(_line(tx0 + 8.0, hdr_y + 6.0, tx0 + tw - 8.0, hdr_y + 6.0, THEME["border_mid"], w=0.85))

    row_top = hdr_y + 23.0
    row_h = min(32.0, (th - 30.0) / max(1, len(rows)))
    for idx, r in enumerate(rows):
        ry = row_top + idx * row_h
        is_1t_rec = r["rec_t"] == 1
        if is_1t_rec:
            lines.append(_rect(tx0 + 6.0, ry - 12.5, tw - 12.0, row_h - 4.0, THEME["sense"], rx=4.0, opacity=0.14))
        elif idx % 2 == 1:
            lines.append(_rect(tx0 + 6.0, ry - 12.5, tw - 12.0, row_h - 4.0, THEME["surface"], rx=4.0, opacity=0.50))

        lines.append(_circle(tx0 + 14.0, ry - 2.5, 3.4, r["color"]))
        lines.append(_txt(tx0 + 23.0, ry + 0.5, r["label"], size=8.0, fill=THEME["ink"], weight=700, family=FONT_MONO))
        lines.append(_txt(tx0 + 130.0, ry + 0.5, f"{r['p1_p50']:.1f}ms", size=7.8, fill=THEME["silver"], anchor="end", family=FONT_MONO))
        lines.append(_txt(tx0 + 184.0, ry + 0.5, f"{r['tail_r']:.2f}x", size=7.8, fill=THEME["cyan_soft"], anchor="end", family=FONT_MONO))
        rec_lbl = "1T OPT" if is_1t_rec else f"{r['rec_t']}T"
        lines.append(_txt(tx0 + tw - 8.0, ry + 0.5, rec_lbl, size=7.8, fill=THEME["sense_hi"] if is_1t_rec else THEME["ear_soft"], weight=800, anchor="end", family=FONT_MONO))

    # Bottom edge-optimality takeaway strip inside Panel C
    ear_r = next((r for r in rows if r["id"] == "ear_v14_320ms"), None)
    if ear_r is not None:
        note = (
            f"1T Edge Optimality: 100% Amdahl efficiency & zero contention | "
            f"Ear v1.4 {ear_r['p1_p50']:.1f}ms @ 1T (8T={ear_r['p_last_speedup']:.2f}x)"
        )
    else:
        note = "1T Edge Optimality: 100% Amdahl parallel efficiency with tight P99/P50 tail stability"
    lines.append(_txt(x + 18.0, y + h - 10.5, note, size=7.4, fill=THEME["sense_soft"], family=FONT_MONO))

    return {
        "ear_1t_p50": ear_r["p1_p50"] if ear_r else None,
        "ear_tail": ear_r["tail_r"] if ear_r else None,
        "n_engines": len(rows),
    }


# ---------------------------------------------------------------------------
# Panel D: Layerwise PTQ Weight SQNR (dB) & FP32 Retention across 7 ONNX Shards
# ---------------------------------------------------------------------------


def _render_panel_d_ptq(
    lines: list[str],
    payload: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> dict[str, Any]:
    lines.extend(_glass_panel(x, y, w, h, accent=THEME["ear_hi"]))
    exps = payload.get("experiments") or {}
    ptq = exps.get("ptq") or {}
    mod_map = ptq.get("suite_module_anatomy") or {}
    shards_map = ptq.get("shards") or {}
    n_shards = len([v for v in shards_map.values() if _is_active(v)]) or _i(ptq.get("shards_expected"), 7)

    rows: list[dict[str, Any]] = []
    if isinstance(mod_map, Mapping):
        for mname, mobj in mod_map.items():
            if not isinstance(mobj, Mapping):
                continue
            sqnr = _f(mobj.get("weight_sqnr_db"))
            if sqnr is None:
                continue
            rows.append({
                "module": str(mname),
                "rank": _i(mobj.get("quantization_sensitivity_rank"), 99),
                "sqnr_db": sqnr,
                "dyn_db": _f(mobj.get("dynamic_range_db"), 0.0) or 0.0,
                "kurt": _f(mobj.get("excess_kurtosis"), 0.0) or 0.0,
                "int8_pct": _f(mobj.get("int8_param_share_pct"), 0.0) or 0.0,
                "fp32_pct": _f(mobj.get("fp32_param_share_pct"), 0.0) or 0.0,
                "score": _f(mobj.get("quantization_sensitivity_score"), 0.0) or 0.0,
            })
    rows.sort(key=lambda r: (r["rank"], -r["score"], r["module"]))

    top_mod = rows[0] if rows else None
    pill_txt = f"#1: {top_mod['module'].upper()}" if top_mod else "SAFE SELECTIVE-INT8"

    lines.append(
        _txt(x + 16.0, y + 23.0, "D. Layerwise PTQ Weight SQNR (dB) & FP32 Retention", size=12.1, fill=THEME["ink"], weight=800)
    )
    lines.extend(_pill(x + w - 166.0, y + 9.5, 152.0, 19.5, pill_txt, fg=THEME["ear_soft"], bg=THEME["ear"], border=THEME["ear_hi"], size=7.8))
    lines.append(
        _txt(
            x + 16.0,
            y + 38.5,
            f"All {n_shards} shipped ONNX shards: Weight SQNR (dB) + INT8/FP32 split justifying Safe Selective-INT8",
            size=8.0,
            fill=THEME["muted"],
            family=FONT_MONO,
        )
    )

    if not _is_active(ptq) or not rows:
        lines.append(_rect(x + 18, y + 54, w - 36, h - 72, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"]))
        lines.append(_txt(x + w / 2.0, y + h / 2.0, "Layerwise PTQ audit omitted in this payload", size=11.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO))
        return {"top_module": None, "top_dr": None, "top_fp32": None}

    tx0, ty0, tw, th = x + 16.0, y + 50.0, w - 32.0, 210.0
    lines.append(_rect(tx0, ty0, tw, th, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))

    # Column geometry inside tx0..tx0+tw (tw = 552)
    col_mod_x = tx0 + 10.0
    sq_x0, sq_w = tx0 + 128.0, 148.0
    sq_val_x = sq_x0 + sq_w + 6.0
    ret_x0, ret_w = tx0 + 340.0, 108.0
    ann_x = tx0 + tw - 8.0

    hdr_y = ty0 + 16.5
    lines.append(_txt(col_mod_x, hdr_y, "RANK & MODULE", size=7.3, fill=THEME["muted"], weight=800, family=FONT_MONO))
    lines.append(_txt(sq_x0, hdr_y, "WEIGHT SQNR (dB)", size=7.3, fill=THEME["cyan_soft"], weight=800, family=FONT_MONO))
    lines.append(_txt(ret_x0, hdr_y, "INT8 vs FP32 SHARE", size=7.3, fill=THEME["ear_soft"], weight=800, family=FONT_MONO))
    lines.append(_txt(ann_x, hdr_y, "STATUS / DR", size=7.3, fill=THEME["muted"], weight=800, anchor="end", family=FONT_MONO))
    lines.append(_line(tx0 + 8.0, hdr_y + 6.0, tx0 + tw - 8.0, hdr_y + 6.0, THEME["border_mid"], w=0.85))

    sq_min = min(30.0, min(r["sqnr_db"] for r in rows) - 5.0)
    sq_max = max(65.0, max(r["sqnr_db"] for r in rows) + 3.0)

    row_top = hdr_y + 15.0
    row_h = min(25.0, (th - 28.0) / max(1, len(rows)))

    for idx, r in enumerate(rows):
        ry = row_top + idx * row_h
        is_top = r["rank"] == 1
        if is_top:
            lines.append(_rect(tx0 + 6.0, ry, tw - 12.0, row_h - 2.0, THEME["ear"], rx=4.0, opacity=0.14))
            lines.append(_rect(tx0 + 6.0, ry, tw - 12.0, row_h - 2.0, "none", rx=4.0, stroke=THEME["ear_hi"], sw=0.85, opacity=0.65))
        elif idx % 2 == 1:
            lines.append(_rect(tx0 + 6.0, ry, tw - 12.0, row_h - 2.0, THEME["surface"], rx=4.0, opacity=0.45))

        cy_txt = ry + row_h * 0.62
        bar_y = ry + (row_h - 11.0) / 2.0 - 0.5

        # Rank & module name
        lines.append(
            _txt(
                col_mod_x,
                cy_txt,
                f"#{r['rank']} {r['module']}",
                size=7.9,
                fill=THEME["ear_soft"] if is_top else THEME["ink"],
                weight=800 if is_top else 600,
                family=FONT_MONO,
            )
        )

        # SQNR horizontal bar
        lines.append(_rect(sq_x0, bar_y, sq_w, 10.5, THEME["track"], rx=3.0))
        bw_sq = max(6.0, _lin_map(r["sqnr_db"], sq_min, sq_max, 0.0, sq_w))
        sq_fill = "url(#ciBarRose)" if is_top else ("url(#ciBarCyan)" if r["int8_pct"] > 50.0 else "url(#ciBarBlue)")
        lines.append(_rect(sq_x0, bar_y, bw_sq, 10.5, sq_fill, rx=3.0))
        lines.append(_txt(sq_val_x, cy_txt, f"{r['sqnr_db']:.1f}dB", size=7.6, fill=THEME["ear_soft"] if is_top else THEME["silver"], weight=700, family=FONT_MONO))

        # Stacked INT8 (cyan) + FP32 (amber) retention bar
        lines.append(_rect(ret_x0, bar_y, ret_w, 10.5, THEME["track"], rx=3.0))
        w_i8 = (max(0.0, min(100.0, r["int8_pct"])) / 100.0) * ret_w
        w_f32 = ret_w - w_i8
        if w_i8 >= 1.0:
            lines.append(_rect(ret_x0, bar_y, w_i8, 10.5, "url(#ciBarCyan)", rx=2.5))
        if w_f32 >= 1.0:
            lines.append(_rect(ret_x0 + w_i8, bar_y, w_f32, 10.5, "url(#ciBarAmber)", rx=2.5))

        # Right status annotation
        if is_top:
            prec_tag = "FP32" if r["fp32_pct"] >= 50.0 else "INT8"
            ann_s = f"{prec_tag} | DR {r['dyn_db']:.0f}dB"
            ann_c = THEME["ear_hi"]
        elif r["fp32_pct"] >= 99.0:
            ann_s = "100% FP32"
            ann_c = THEME["ear_soft"]
        else:
            ann_s = f"{r['int8_pct']:.1f}% INT8"
            ann_c = THEME["cyan_soft"]
        lines.append(_txt(ann_x, cy_txt, ann_s, size=7.5, fill=ann_c, weight=700, anchor="end", family=FONT_MONO))

    # Bottom justification strip + legend inside Panel D
    bot_y = y + h - 32.0
    if top_mod:
        if top_mod["fp32_pct"] >= 50.0:
            just = (
                f"Safe Selective-INT8: {top_mod['module']} ranks #1 sensitivity "
                f"(kurtosis {top_mod['kurt']:.1f}, DR {top_mod['dyn_db']:.1f} dB) -> {top_mod['fp32_pct']:.0f}% FP32"
            )
        else:
            dsp_row = next((r for r in rows if r["module"] == "dsp_vocoder"), None)
            dsp_note = f"; dsp_vocoder {dsp_row['fp32_pct']:.0f}% FP32" if dsp_row is not None else ""
            just = (
                f"Safe Selective-INT8: {top_mod['module']} #1 sensitivity "
                f"(kurt {top_mod['kurt']:.1f}, DR {top_mod['dyn_db']:.1f} dB, {top_mod['int8_pct']:.0f}% INT8){dsp_note}"
            )
        lines.append(_txt(x + 18.0, bot_y + 4.0, just, size=7.4, fill=THEME["ear_soft"], weight=600, family=FONT_MONO))

    leg_y = y + h - 10.5
    lines.append(_rect(x + 18.0, leg_y - 7.5, 10.0, 7.5, "url(#ciBarCyan)", rx=2.0))
    lines.append(_txt(x + 32.0, leg_y, "INT8 Quantized %", size=7.4, fill=THEME["cyan_soft"], family=FONT_MONO))
    lines.append(_rect(x + 162.0, leg_y - 7.5, 10.0, 7.5, "url(#ciBarAmber)", rx=2.0))
    lines.append(_txt(x + 176.0, leg_y, "FP32 Retained %", size=7.4, fill=THEME["ear_soft"], family=FONT_MONO))
    lines.append(_rect(x + 306.0, leg_y - 7.5, 10.0, 7.5, "url(#ciBarRose)", rx=2.0))
    top_leg = "#1 Sensitivity (Protected FP32)" if (top_mod and top_mod["fp32_pct"] >= 50.0) else "#1 Sensitivity (Peak DR/Kurt)"
    lines.append(_txt(x + 320.0, leg_y, top_leg, size=7.4, fill=THEME["rose_soft"], family=FONT_MONO))

    return {
        "top_module": top_mod["module"] if top_mod else None,
        "top_dr": top_mod["dyn_db"] if top_mod else None,
        "top_fp32": top_mod["fp32_pct"] if top_mod else None,
        "top_int8": top_mod["int8_pct"] if top_mod else None,
    }


# ---------------------------------------------------------------------------
# Master Renderer: 1280x780 Dark-Obsidian 4-Panel Mechanistic Interp SVG
# ---------------------------------------------------------------------------


def render_causal_patching_and_act_svg(payload: Mapping[str, Any]) -> str:
    """Render 1280x780 ICLR-Spotlight mechanistic interpretability & roofline SVG."""
    w, h = 1280, 780
    dry_run = bool(payload.get("dry_run", False))
    exp_id = _clean(payload.get("experiment_id") or "EXP-INTERP-002")
    seed = _i(payload.get("seed"), 0)
    repeats = _i(payload.get("repeats"), 25)
    threads = [_i(t, 1) for t in (payload.get("threads_requested") or [1, 2, 4, 8])]
    thr_str = "/".join(f"{t}T" for t in threads)

    disc = payload.get("onnx_loop_discovery") or {}
    num_loops = _i(disc.get("num_loops"), 4)
    total_nodes = _i(disc.get("total_nodes"), 0)
    enc_file = _clean(disc.get("encoder_file") or "shobdo-sense-encoder-int8.onnx")
    env = payload.get("environment") or {}
    platform_s = _clean(env.get("platform") or f"CPU ({_i(env.get('cpu_count'), 1)}T)")

    panel_lines: list[str] = []
    meta_a = _render_panel_a_act(panel_lines, payload, 22.0, 98.0, 636.0, 338.0)
    meta_b = _render_panel_b_patching(panel_lines, payload, 674.0, 98.0, 584.0, 338.0)
    meta_c = _render_panel_c_roofline(panel_lines, payload, 22.0, 450.0, 636.0, 304.0)
    meta_d = _render_panel_d_ptq(panel_lines, payload, 674.0, 450.0, 584.0, 304.0)

    dry_prefix = "[DRY-RUN PREVIEW] " if dry_run else ""
    nodes_part = f" ({total_nodes:,} ONNX ops)" if total_nodes > 0 else ""
    subtitle = (
        f"{dry_prefix}{num_loops}-Loop Universal Transformer{nodes_part} | "
        f"Causal N={meta_b['n_pairs']} pairs | Roofline {thr_str} ({repeats}x) | {platform_s}"
    )

    aria = (
        f"Mechanistic Interpretability: Causal Loop Patching, Adaptive Compute (ACT) and Systems Roofline "
        f"({subtitle})"
    )

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{_esc(aria)}">',
        "  <defs>",
        '    <linearGradient id="ciBg" x1="0%" y1="0%" x2="100%" y2="100%">',
        f'      <stop offset="0%" stop-color="{THEME["bg0"]}"/>',
        f'      <stop offset="52%" stop-color="{THEME["bg1"]}"/>',
        f'      <stop offset="100%" stop-color="{THEME["bg2"]}"/>',
        "    </linearGradient>",
        '    <linearGradient id="ciFrame" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#334155" stop-opacity="0.92"/>',
        '      <stop offset="50%" stop-color="#1E293B" stop-opacity="0.72"/>',
        '      <stop offset="100%" stop-color="#8B5CF6" stop-opacity="0.50"/>',
        "    </linearGradient>",
        '    <pattern id="ciGrid" width="40" height="40" patternUnits="userSpaceOnUse">',
        f'      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="{THEME["grid"]}" stroke-width="0.7" opacity="0.42"/>',
        '      <circle cx="0" cy="0" r="0.9" fill="#334155" opacity="0.48"/>',
        "    </pattern>",
        '    <radialGradient id="ciOrbCy" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#06B6D4" stop-opacity="0.13"/>',
        '      <stop offset="100%" stop-color="#06B6D4" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <radialGradient id="ciOrbVi" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#8B5CF6" stop-opacity="0.13"/>',
        '      <stop offset="100%" stop-color="#8B5CF6" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <radialGradient id="ciOrbEm" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#10B981" stop-opacity="0.11"/>',
        '      <stop offset="100%" stop-color="#10B981" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <linearGradient id="ciEarlyZone" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#10B981" stop-opacity="0.14"/>',
        '      <stop offset="100%" stop-color="#06B6D4" stop-opacity="0.03"/>',
        "    </linearGradient>",
        '    <linearGradient id="ciPeakBand" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#8B5CF6" stop-opacity="0.22"/>',
        '      <stop offset="100%" stop-color="#8B5CF6" stop-opacity="0.04"/>',
        "    </linearGradient>",
        '    <linearGradient id="ciFlipArea" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#A78BFA" stop-opacity="0.20"/>',
        '      <stop offset="100%" stop-color="#A78BFA" stop-opacity="0.01"/>',
        "    </linearGradient>",
        '    <linearGradient id="ciSweet1T" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#10B981" stop-opacity="0.18"/>',
        '      <stop offset="100%" stop-color="#10B981" stop-opacity="0.03"/>',
        "    </linearGradient>",
        '    <linearGradient id="ciBarCyan" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#0891B2"/>',
        '      <stop offset="100%" stop-color="#22D3EE"/>',
        "    </linearGradient>",
        '    <linearGradient id="ciBarAmber" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#D97706"/>',
        '      <stop offset="100%" stop-color="#FBBF24"/>',
        "    </linearGradient>",
        '    <linearGradient id="ciBarRose" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#BE123C"/>',
        '      <stop offset="100%" stop-color="#FB7185"/>',
        "    </linearGradient>",
        '    <linearGradient id="ciBarBlue" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#2563EB"/>',
        '      <stop offset="100%" stop-color="#60A5FA"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#ciBg)"/>',
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#ciGrid)"/>',
        '  <circle cx="240" cy="210" r="260" fill="url(#ciOrbCy)"/>',
        '  <circle cx="1020" cy="210" r="245" fill="url(#ciOrbVi)"/>',
        '  <circle cx="480" cy="640" r="280" fill="url(#ciOrbEm)"/>',
        f'  <rect x="1.0" y="1.0" width="{w - 2}" height="{h - 2}" rx="15" fill="none" stroke="url(#ciFrame)" stroke-width="1.5"/>',
    ]

    # Header
    lines.append(
        _txt(
            24.0,
            34.0,
            "Mechanistic Interpretability: Causal Loop Patching, Adaptive Compute (ACT) & Systems Roofline",
            size=16.8,
            fill=THEME["ink"],
            weight=800,
        )
    )
    if dry_run:
        lines.extend(
            _pill(
                1046.0,
                16.0,
                212.0,
                22.0,
                "[DRY-RUN PREVIEW]",
                fg=THEME["ear_soft"],
                bg=THEME["ear"],
                border=THEME["ear_hi"],
                size=8.6,
                dot_color=THEME["ear_hi"],
            )
        )
    else:
        lines.extend(
            _pill(
                1046.0,
                16.0,
                212.0,
                22.0,
                f"{exp_id} | LIVE SUITE",
                fg=THEME["cyan_soft"],
                bg=THEME["cyan"],
                border=THEME["cyan_hi"],
                size=8.6,
                dot_color=THEME["cyan_hi"],
            )
        )

    lines.append(_txt(24.0, 52.0, subtitle, size=9.2, fill=THEME["muted"], family=FONT_MONO))

    # 4 Header KPI Pills
    kpi_specs = [
        (
            f"ACT Mean Exit: {meta_a['mean_exit']:.1f}L ({meta_a['flops_saved']:.1f}% FLOPs Saved)"
            if meta_a.get("mean_exit") is not None and meta_a.get("flops_saved") is not None
            else "ACT Adaptive Compute",
            THEME["cyan_soft"],
            THEME["cyan"],
            THEME["cyan_hi"],
        ),
        (
            f"Peak L{meta_b['peak_loop']}: {meta_b['peak_flip']:.1f}% Flip | {meta_b['peak_med']:.1f}% Med"
            if meta_b.get("peak_flip") is not None and meta_b.get("peak_med") is not None
            else "Causal Loop Mediation",
            THEME["violet_soft"],
            THEME["violet"],
            THEME["violet_hi"],
        ),
        (
            f"Ear v1.4 1T: {meta_c['ear_1t_p50']:.1f}ms P50 ({meta_c['ear_tail']:.2f}x P99/50)"
            if meta_c.get("ear_1t_p50") is not None and meta_c.get("ear_tail") is not None
            else f"Roofline: {meta_c['n_engines']} ONNX Engines",
            THEME["sense_soft"],
            THEME["sense"],
            THEME["sense_hi"],
        ),
        (
            (
                f"PTQ #1: {meta_d['top_module']} ({meta_d['top_fp32']:.0f}% FP32 | {meta_d['top_dr']:.0f}dB)"
                if (meta_d.get("top_fp32") or 0.0) >= 50.0
                else f"PTQ #1: {meta_d['top_module']} ({meta_d['top_int8']:.0f}% INT8 | {meta_d['top_dr']:.0f}dB)"
            )
            if meta_d.get("top_module") is not None
            else "PTQ Safe Selective-INT8",
            THEME["ear_soft"],
            THEME["ear"],
            THEME["ear_hi"],
        ),
    ]
    kpi_w = 297.0
    kpi_gap = 16.0
    for idx, (lbl, fg, bg, border) in enumerate(kpi_specs):
        kx = 22.0 + idx * (kpi_w + kpi_gap)
        lines.extend(
            _pill(
                kx,
                63.5,
                kpi_w,
                22.0,
                lbl,
                fg=fg,
                bg=bg,
                border=border,
                size=8.4,
                bg_opacity=0.17,
                dot_color=border,
            )
        )

    lines.extend(panel_lines)

    # Footer
    mode_tag = "DRY-RUN SYNTHETIC PREVIEW" if dry_run else "LIVE MECHANISTIC PAYLOAD"
    footer = (
        f"Source: causal_interp_v2.json ({exp_id} | {mode_tag} | {enc_file} | "
        f"seed={seed} | 100% dynamic stdlib SVG)"
    )
    lines.append(_txt(w / 2.0, h - 10.0, footer, size=8.1, fill=THEME["dim"], anchor="middle", family=FONT_MONO))
    lines.append("</svg>\n")
    return "\n".join(lines)


def write_causal_interp_svg(json_path: Path, svg_path: Path) -> Path:
    """Read ``causal_interp_v2.json`` and write the rendered dark-obsidian SVG."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    svg = render_causal_patching_and_act_svg(payload)
    out = Path(svg_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        type=Path,
        default=REPO_ROOT_DEFAULT / "results" / "telemetry" / "causal_interp_v2.json",
        help="Path to causal_interp_v2.json payload",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT_DEFAULT / "docs" / "charts" / SVG_NAME,
        help="Destination SVG output path",
    )
    parser.add_argument("--check", action="store_true", help="Verify destination SVG matches deterministic render")
    args = parser.parse_args(argv)

    if not args.json.is_file():
        print(f"[FAIL] Missing input JSON: {args.json}", file=sys.stderr)
        return 1

    payload = json.loads(args.json.read_text(encoding="utf-8"))
    expected = render_causal_patching_and_act_svg(payload)
    if args.check:
        if not args.out.is_file():
            print(f"[FAIL] Missing SVG: {args.out}", file=sys.stderr)
            return 1
        if args.out.read_text(encoding="utf-8") != expected:
            print(f"[FAIL] Drift detected in {args.out}", file=sys.stderr)
            return 1
        print(f"[PASS] {args.out} verified")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(expected, encoding="utf-8")
    print(f"Wrote {args.out} ({len(expected):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
