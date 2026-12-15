"""31st dark-obsidian flagship SVG: Live Head-to-Head SOTA Baselines & Edge Pareto Frontier.

Pure Python stdlib; 100% dynamically driven from the JSON schema emitted by
``scripts/colab_exp_sota_baselines.py`` (``sota_baselines_v1.json``). Zero hardcoded
metric literals, zero Unicode em-dashes (U+2014), byte-for-byte deterministic.

Panels (viewBox 0 0 1280 780):
  - Panel A (Top-Left): ASR Log-Scale Size (MB) vs CER (%) Pareto Scatter (SUBAK.KO & FLEURS-bn)
  - Panel B (Top-Right): Pink-Noise SNR Robustness Sweep (Clean -> 20 -> 10 -> 5 -> 0 dB)
  - Panel C (Bottom-Left): OCR Head-to-Head Grouped Bars (Printed, Wild Camera, Handwritten BN-HTRd)
  - Panel D (Bottom-Right): TTS Head-to-Head (BanglaASR PER %, 1T CPU RT Speedup & Size Ratio)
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
SVG_NAME = "v2_sota_pareto_head_to_head.svg"
SOTA_PARETO_CHART_NAMES: tuple[str, ...] = (SVG_NAME,)

# Dark-obsidian Google-Research / ICLR-Spotlight palette matching pareto_atlas.py & graph_roofline.py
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

_ACTIVE_STATUSES = frozenset({"ok", "dry_run_synthetic"})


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
    if status in _ACTIVE_STATUSES:
        return True
    # Also accept minimal custom payloads without explicit status if metric exists
    return not status and (
        _f(rec.get("cer_pct")) is not None or _f(rec.get("per_pct")) is not None
    )


def _fmt_p(p_val: float | None) -> str:
    if p_val is None or not math.isfinite(p_val):
        return ""
    if p_val < 0.001:
        return "p<0.001"
    if p_val < 0.01:
        return f"p={p_val:.3f}"
    if p_val < 0.1:
        return f"p={p_val:.3f}"
    return f"p={p_val:.2f}"


def _fmt_mb(mb: float) -> str:
    if mb >= 1000.0:
        return f"{mb:.0f}MB"
    if mb >= 100.0:
        return f"{mb:.0f}MB"
    return f"{mb:.1f}MB"


def _nice_ceil(val: float, *, min_top: float = 10.0) -> float:
    target = max(min_top, float(val))
    for step in (1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0):
        cand = math.ceil(target / step) * step
        if cand <= step * 8.0:
            return float(cand)
    return float(math.ceil(target / 20.0) * 20.0)


def _linear_ticks(hi: float, count: int = 4) -> list[float]:
    if hi <= 0:
        return [0.0]
    raw_step = hi / max(1, count)
    nice_steps = (0.5, 1.0, 2.0, 2.5, 4.0, 5.0, 10.0, 15.0, 20.0, 25.0, 50.0)
    step = nice_steps[-1]
    for s in nice_steps:
        if s >= raw_step - 1e-9:
            step = s
            break
    ticks: list[float] = []
    cur = 0.0
    while cur <= hi + 1e-6:
        ticks.append(round(cur, 4))
        cur += step
    if ticks and ticks[-1] < hi * 0.85:
        ticks.append(round(hi, 4))
    return ticks


def _log_map(val: float, lo: float, hi: float, x0: float, x1: float) -> float:
    cl = max(lo, min(hi, float(val)))
    t = (math.log10(cl) - math.log10(lo)) / max(1e-9, math.log10(hi) - math.log10(lo))
    return x0 + t * (x1 - x0)


def _lin_map(val: float, lo: float, hi: float, a0: float, a1: float) -> float:
    if hi <= lo:
        return a0
    t = max(0.0, min(1.0, (float(val) - lo) / (hi - lo)))
    return a0 + t * (a1 - a0)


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


def _box_overlap_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad: float = 3.0,
) -> float:
    ax0, ay0, ax1, ay1 = a[0] - pad, a[1] - pad, a[2] + pad, a[3] + pad
    bx0, by0, bx1, by1 = b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad
    ox = min(ax1, bx1) - max(ax0, bx0)
    oy = min(ay1, by1) - max(ay0, by0)
    return max(0.0, ox) * max(0.0, oy)


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    def _ccw(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])

    d1, d2 = _ccw(a, c, d), _ccw(b, c, d)
    d3, d4 = _ccw(a, b, c), _ccw(a, b, d)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _segment_hits_box(
    a: tuple[float, float],
    b: tuple[float, float],
    box: tuple[float, float, float, float],
) -> bool:
    x0, y0, x1, y1 = box
    edges = (
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    )
    return any(_segments_intersect(a, b, e0, e1) for e0, e1 in edges)


def _relax_vertical_positions(
    targets: list[float],
    lo: float,
    hi: float,
    min_gap: float,
) -> list[float]:
    """Deterministically spread sorted-order Y positions so adjacent labels never overlap."""
    n = len(targets)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda idx: (targets[idx], idx))
    pos = [max(lo, min(hi, targets[i])) for i in order]
    eff_gap = min(min_gap, (hi - lo) / max(1, n - 1)) if n > 1 else min_gap
    for _ in range(18):
        for k in range(1, n):
            if pos[k] - pos[k - 1] < eff_gap:
                mid = 0.5 * (pos[k] + pos[k - 1])
                pos[k - 1] = mid - 0.5 * eff_gap
                pos[k] = mid + 0.5 * eff_gap
        # Clamp within [lo, hi] with forward/backward sweep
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
# Panel Renderers
# ---------------------------------------------------------------------------


_ASR_MODEL_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    ("shobdo_ear_v14_beam8", "Shobdo Ear v1.4", THEME["ear_hi"], True),
    ("whisper_tiny", "Whisper-tiny", THEME["rose_hi"], False),
    ("whisper_base", "Whisper-base", THEME["cyan_hi"], False),
    ("whisper_small", "Whisper-small", THEME["read_hi"], False),
    ("bangla_asr", "BanglaASR", THEME["sense_hi"], False),
    ("whisper_large_v3_turbo", "Whisper-v3-turbo", THEME["violet_hi"], False),
)


def _compute_2d_pareto_indices(points: list[tuple[float, float]]) -> list[int]:
    """Return indices of 2D Pareto-optimal points minimizing (x, y), sorted by x asc."""
    n = len(points)
    opt: list[int] = []
    for i in range(n):
        xi, yi = points[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            xj, yj = points[j]
            if xj <= xi and yj <= yi and (xj < xi or yj < yi):
                dominated = True
                break
        if not dominated:
            opt.append(i)
    opt.sort(key=lambda idx: (points[idx][0], points[idx][1]))
    return opt


def _render_panel_a_asr(
    lines: list[str],
    payload: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> dict[str, Any]:
    lines.extend(_glass_panel(x, y, w, h, accent=THEME["ear_hi"]))
    tasks = payload.get("tasks") or {}
    asr = tasks.get("asr") or {}
    splits = asr.get("splits") or {}

    pri_key = "subakko_bd_test" if "subakko_bd_test" in splits else (next(iter(splits), ""))
    sec_key = "fleurs_bn_test" if "fleurs_bn_test" in splits else ""
    if sec_key == pri_key:
        sec_key = ""

    pri_split = splits.get(pri_key) or {}
    sec_split = splits.get(sec_key) or {} if sec_key else {}
    pri_models = pri_split.get("models") or {}
    sec_models = sec_split.get("models") or {}

    split_badge = "SUBAK.KO + FLEURS-bn" if (pri_key == "subakko_bd_test" and sec_key == "fleurs_bn_test") else (
        _clean(pri_key or "ASR SPLIT").upper()
    )

    lines.append(
        _txt(x + 16.0, y + 23.0, "A. ASR Edge Pareto Frontier: Size (MB) vs CER (%)", size=12.2, fill=THEME["ink"], weight=800)
    )
    lines.extend(
        _pill(
            x + w - 166.0,
            y + 9.5,
            152.0,
            19.5,
            split_badge,
            fg=THEME["ear_soft"],
            bg=THEME["ear"],
            border=THEME["ear_hi"],
            size=7.8,
        )
    )
    lines.append(
        _txt(
            x + 16.0,
            y + 38.5,
            "Log10 footprint (MB) vs CER % (lower-left ideal); solid=SUBAK.KO, hollow=FLEURS-bn, step=Pareto frontier",
            size=8.3,
            fill=THEME["muted"],
            family=FONT_MONO,
        )
    )

    # Collect active models
    rows: list[dict[str, Any]] = []
    for mid, label, color, is_shobdo in _ASR_MODEL_SPECS:
        rec = pri_models.get(mid)
        if not _is_active(rec):
            continue
        disk_mb = _f(rec.get("disk_mb"))
        cer = _f(rec.get("cer_pct"))
        if disk_mb is None or cer is None or disk_mb <= 0:
            continue
        sec_rec = sec_models.get(mid)
        sec_cer = _f(sec_rec.get("cer_pct")) if _is_active(sec_rec) else None
        rtf = _f(rec.get("cpu_1t_rtf"))
        speedup = _f(rec.get("cpu_speedup_vs_shobdo"))
        paired = rec.get("paired_vs_shobdo_beam8")
        p_cer = _f(((paired or {}).get("cer") or {}).get("p_value")) if isinstance(paired, Mapping) else None
        rows.append({
            "id": mid,
            "label": label,
            "color": color,
            "is_shobdo": is_shobdo,
            "disk_mb": disk_mb,
            "cer": cer,
            "sec_cer": sec_cer,
            "rtf": rtf,
            "speedup": speedup,
            "p_cer": p_cer,
            "is_streaming": bool(rec.get("is_streaming", False)),
            "dominated": bool(rec.get("pareto_dominated_by_shobdo", False)),
        })

    if not rows:
        lines.append(_rect(x + 18, y + 54, w - 36, h - 72, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"]))
        lines.append(_txt(x + w / 2.0, y + h / 2.0, "ASR benchmark task omitted in this payload", size=11.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO))
        return {"dom_count": 0, "base_count": 0, "min_p": None, "n": 0, "shobdo_mb": None}

    ax0, ax1 = x + 52.0, x + w - 18.0
    ay0, ay1 = y + 52.0, y + h - 50.0

    all_mbs = [r["disk_mb"] for r in rows]
    all_cers = [r["cer"] for r in rows] + [r["sec_cer"] for r in rows if r["sec_cer"] is not None]
    mb_lo = min(10.0, min(all_mbs) * 0.55)
    mb_hi = max(2400.0, max(all_mbs) * 1.48)
    cer_max = _nice_ceil(max(all_cers) * 1.42, min_top=14.0)

    def map_x(mb: float) -> float:
        return _log_map(mb, mb_lo, mb_hi, ax0, ax1)

    def map_y(cer: float) -> float:
        return ay1 - _lin_map(cer, 0.0, cer_max, 0.0, ay1 - ay0)

    # Plot backdrop & <30 MB Edge Zone
    lines.append(_rect(ax0, ay0, ax1 - ax0, ay1 - ay0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))
    x_cap = map_x(30.0)
    lines.append(_rect(ax0 + 1.0, ay0 + 1.0, max(2.0, x_cap - ax0 - 1.0), ay1 - ay0 - 2.0, "url(#spEdgeZone)", rx=7.0))

    # Horizontal gridlines
    for tick in _linear_ticks(cer_max, count=4):
        gy = map_y(tick)
        lines.append(_line(ax0, gy, ax1, gy, THEME["grid"], w=0.8, opacity=0.72))
        lbl = f"{tick:.0f}%" if abs(tick - round(tick)) < 1e-6 else f"{tick:.1f}%"
        lines.append(_txt(ax0 - 6.0, gy + 3.0, lbl, size=8.0, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    # Vertical log10 gridlines
    for mb_tick, mb_lbl in (
        (10.0, "10"),
        (30.0, "30 MB"),
        (100.0, "100"),
        (300.0, "300"),
        (1000.0, "1 GB"),
        (2000.0, "2 GB"),
    ):
        if mb_tick < mb_lo * 0.95 or mb_tick > mb_hi * 1.05:
            continue
        gx = map_x(mb_tick)
        is_cap = abs(mb_tick - 30.0) < 0.05
        if not is_cap:
            lines.append(_line(gx, ay0, gx, ay1, THEME["grid"], w=0.8, opacity=0.65))
        lines.append(
            _txt(
                gx,
                ay1 + 13.5,
                mb_lbl,
                size=8.1,
                fill=THEME["sense_hi"] if is_cap else THEME["muted"],
                weight=700 if is_cap else None,
                anchor="middle",
                family=FONT_MONO,
            )
        )

    # 30 MB edge cap barrier
    lines.append(_line(x_cap, ay0, x_cap, ay1, THEME["sense"], w=4.5, opacity=0.14))
    lines.append(_line(x_cap, ay0, x_cap, ay1, THEME["sense_hi"], w=1.5, dash="5,3.5", opacity=0.92))
    edge_badge_box = (ax0 + 6.0, ay0 + 6.0, ax0 + 114.0, ay0 + 23.0)
    lines.extend(
        _pill(
            edge_badge_box[0],
            edge_badge_box[1],
            edge_badge_box[2] - edge_badge_box[0],
            edge_badge_box[3] - edge_badge_box[1],
            "EDGE CAP <30MB",
            fg=THEME["sense_soft"],
            bg=THEME["sense"],
            border=THEME["sense_hi"],
            size=7.3,
            bg_opacity=0.22,
        )
    )

    # Axis titles
    lines.append(_txt((ax0 + ax1) / 2.0, ay1 + 26.5, "On-Disk Model Footprint (MB, Log10 Scale)", size=8.4, fill=THEME["silver"], weight=600, anchor="middle"))
    lines.append(_txt(x + 14.5, (ay0 + ay1) / 2.0, "ASR CER % (lower better)", size=8.4, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90))

    # Disambiguate nearly identical disk_mb values (e.g., whisper_small & bangla_asr both 967 MB)
    px_map: dict[str, float] = {}
    for idx, r in enumerate(rows):
        base_px = map_x(r["disk_mb"])
        # Check siblings with identical MB
        same_mb = [j for j, o in enumerate(rows) if abs(o["disk_mb"] - r["disk_mb"]) / max(r["disk_mb"], 1.0) < 0.015]
        if len(same_mb) > 1:
            slot = same_mb.index(idx)
            offset = (slot - 0.5 * (len(same_mb) - 1)) * 7.0
        else:
            offset = 0.0
        px_map[r["id"]] = base_px + offset

    # 2D Pareto frontier step-line (minimizing disk_mb and primary CER)
    pareto_idxs = _compute_2d_pareto_indices([(r["disk_mb"], r["cer"]) for r in rows])
    if pareto_idxs:
        step_pts: list[tuple[float, float]] = []
        first_r = rows[pareto_idxs[0]]
        fx0, fy0 = px_map[first_r["id"]], map_y(first_r["cer"])
        # Drop vertically from slightly above first frontier point, then orthogonal staircase
        step_pts.append((fx0, max(ay0 + 26.0, fy0 - 18.0)))
        step_pts.append((fx0, fy0))
        prev_y = fy0
        for p_idx in pareto_idxs[1:]:
            pr = rows[p_idx]
            nx, ny = px_map[pr["id"]], map_y(pr["cer"])
            step_pts.append((nx, prev_y))
            step_pts.append((nx, ny))
            prev_y = ny
        step_pts.append((ax1 - 6.0, prev_y))
        lines.append(_polyline(step_pts, THEME["cyan_hi"], w=4.5, opacity=0.14))
        lines.append(_polyline(step_pts, THEME["cyan_hi"], w=1.75, dash="5,3", opacity=0.92))

    # Plot secondary split (FLEURS-bn) dumbbells + primary split (SUBAK.KO) dots
    marker_boxes: list[tuple[float, float, float, float]] = [edge_badge_box]
    dumbbell_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for r in rows:
        px = px_map[r["id"]]
        py = map_y(r["cer"])
        marker_boxes.append((px - 7.5, py - 7.5, px + 7.5, py + 7.5))
        if r["sec_cer"] is not None:
            sy = map_y(r["sec_cer"])
            marker_boxes.append((px - 6.0, sy - 6.0, px + 6.0, sy + 6.0))
            if abs(py - sy) > 4.0:
                dumbbell_segs.append(((px, py), (px, sy)))
            lines.append(_line(px, py, px, sy, r["color"], w=1.2, dash="2,2", opacity=0.70))
            lines.append(_diamond(px, sy, 4.0, THEME["subcard"], stroke=r["color"], sw=1.45))
        if r["is_shobdo"]:
            lines.append(_circle(px, py, 10.5, r["color"], opacity=0.22))
            lines.append(_circle(px, py, 5.8, r["color"], stroke=THEME["bg0"], sw=1.4))
        else:
            lines.append(_circle(px, py, 7.2, r["color"], opacity=0.16))
            lines.append(_circle(px, py, 4.4, r["color"], stroke=THEME["bg0"], sw=1.15))

    # Build explicit non-overlapping, non-crossing label callouts (Size MB, CER %, 1T RTF/speedup, p-value)
    placed_boxes: list[tuple[float, float, float, float]] = []
    placed_leaders: list[tuple[tuple[float, float], tuple[float, float]]] = []
    callout_draw: list[tuple[dict[str, Any], tuple[float, float, float, float], tuple[tuple[float, float], tuple[float, float]], str, str]] = []
    # Preferred local search directions per model (dx, dy from marker center to box center)
    pref_offsets: dict[str, list[tuple[float, float]]] = {
        "shobdo_ear_v14_beam8": [(118.0, -48.0), (118.0, -64.0), (112.0, -34.0), (96.0, -76.0)],
        "whisper_tiny": [(-86.0, -48.0), (-72.0, -48.0), (-42.0, -46.0), (-96.0, -24.0)],
        "whisper_base": [(26.0, -82.0), (42.0, -80.0), (54.0, -72.0), (-96.0, -34.0)],
        "whisper_small": [(16.0, -56.0), (24.0, -62.0), (-96.0, 26.0), (-112.0, 12.0)],
        "bangla_asr": [(-106.0, -18.0), (-118.0, -24.0), (-124.0, -10.0), (-118.0, -34.0)],
        "whisper_large_v3_turbo": [(-48.0, -42.0), (-58.0, -50.0), (-36.0, -56.0), (-116.0, -18.0)],
    }
    fallback_ring = [
        (0.0, -38.0), (94.0, -32.0), (-94.0, -32.0), (94.0, 26.0), (-94.0, 26.0),
        (0.0, 34.0), (118.0, -52.0), (-118.0, -52.0), (118.0, 42.0), (-118.0, 42.0),
        (-136.0, -16.0), (136.0, -16.0), (-136.0, 14.0), (136.0, 14.0),
    ]

    pareto_y_floor = map_y(min(r["cer"] for r in rows))
    for r in rows:
        px = px_map[r["id"]]
        py = map_y(r["cer"])
        if r["is_shobdo"]:
            rt_x = (1.0 / r["rtf"]) if (r["rtf"] and r["rtf"] > 0) else 0.0
            stream_tag = "Stream" if r["is_streaming"] else "Batch"
            l1 = f"{r['label']} ({_fmt_mb(r['disk_mb'])}, {stream_tag})"
            flr_s = f" | FLR {r['sec_cer']:.2f}%" if r["sec_cer"] is not None else ""
            l2 = f"CER {r['cer']:.2f}%{flr_s} | {rt_x:.0f}x RT"
        else:
            l1 = f"{r['label']} ({_fmt_mb(r['disk_mb'])})"
            spd_s = f"{r['speedup']:.1f}x slow" if (r["speedup"] and r["speedup"] > 1.05) else (
                f"RTF {r['rtf']:.2f}" if r["rtf"] is not None else ""
            )
            p_s = _fmt_p(r["p_cer"])
            bits = [f"CER {r['cer']:.2f}%"]
            if spd_s:
                bits.append(spd_s)
            if p_s:
                bits.append(p_s)
            l2 = " | ".join(bits)

        bw = max(124.0, min(184.0, max(len(l1) * 5.0, len(l2) * 4.5) + 14.0))
        bh = 26.5

        cands = list(pref_offsets.get(r["id"], [])) + fallback_ring
        for gx_frac in (0.24, 0.44, 0.64, 0.82):
            for gy_frac in (0.14, 0.34, 0.56, 0.78):
                cx_g = ax0 + gx_frac * (ax1 - ax0)
                cy_g = ay0 + gy_frac * (ay1 - ay0)
                cands.append((cx_g - px, cy_g - py))

        best_box = (ax0 + 4.0, ay0 + 26.0, ax0 + 4.0 + bw, ay0 + 26.0 + bh)
        best_leader = ((px, py), (ax0 + 4.0, ay0 + 26.0))
        best_cost = 1e18
        for dx, dy in cands:
            cx = px + dx
            cy = py + dy
            bx0 = max(ax0 + 4.0, min(ax1 - 4.0 - bw, cx - bw / 2.0))
            by0 = max(ay0 + 4.0, min(ay1 - 4.0 - bh, cy - bh / 2.0))
            cand_box = (bx0, by0, bx0 + bw, by0 + bh)
            lx_t = max(bx0 + 6.0, min(bx0 + bw - 6.0, px))
            ly_t = (by0 + bh) if py > (by0 + bh) else (by0 if py < by0 else (by0 + bh / 2.0))
            cand_seg = ((px, py), (lx_t, ly_t))

            ov_lbl = sum(_box_overlap_area(cand_box, pb, pad=5.0) for pb in placed_boxes)
            ov_mrk = sum(_box_overlap_area(cand_box, mb, pad=4.0) for mb in marker_boxes)
            cross_l = sum(1 for seg in placed_leaders if _segments_intersect(cand_seg[0], cand_seg[1], seg[0], seg[1]))
            cross_db = sum(
                1 for dseg in dumbbell_segs
                if abs(dseg[0][0] - px) > 1.0 and (
                    _segments_intersect(cand_seg[0], cand_seg[1], dseg[0], dseg[1])
                    or _segment_hits_box(dseg[0], dseg[1], (cand_box[0] - 2.0, cand_box[1] - 2.0, cand_box[2] + 2.0, cand_box[3] + 2.0))
                )
            )
            hit_pb = sum(1 for pb in placed_boxes if _segment_hits_box(cand_seg[0], cand_seg[1], (pb[0] - 2.0, pb[1] - 2.0, pb[2] + 2.0, pb[3] + 2.0)))
            hit_old = sum(1 for seg in placed_leaders if _segment_hits_box(seg[0], seg[1], (cand_box[0] - 2.0, cand_box[1] - 2.0, cand_box[2] + 2.0, cand_box[3] + 2.0)))
            hit_cap = 1 if (cand_box[0] < x_cap + 3.0 < cand_box[2]) else 0
            hit_pareto = 1 if (cand_box[3] > pareto_y_floor - 4.0 and cand_box[2] > px_map.get("shobdo_ear_v14_beam8", ax0)) else 0
            dist = math.hypot((bx0 + bw / 2.0) - px, (by0 + bh / 2.0) - py)
            cost = (
                ov_lbl * 6000.0
                + ov_mrk * 1600.0
                + cross_l * 14000.0
                + cross_db * 9000.0
                + (hit_pb + hit_old) * 14000.0
                + hit_cap * 1800.0
                + hit_pareto * 1400.0
                + dist * 4.0
            )
            if cost < best_cost:
                best_cost = cost
                best_box = cand_box
                best_leader = cand_seg
                if (
                    ov_lbl == 0.0
                    and ov_mrk == 0.0
                    and cross_l == 0
                    and cross_db == 0
                    and hit_pb == 0
                    and hit_old == 0
                    and hit_cap == 0
                    and hit_pareto == 0
                    and dist < 135.0
                ):
                    break

        placed_boxes.append(best_box)
        placed_leaders.append(best_leader)
        callout_draw.append((r, best_box, best_leader, l1, l2))

    # Draw all leaders first, then all callout cards on top for clean z-order
    for r, _, best_leader, _, _ in callout_draw:
        lines.append(_line(best_leader[0][0], best_leader[0][1], best_leader[1][0], best_leader[1][1], r["color"], w=0.85, opacity=0.72))
    for r, (bx0, by0, bx1, by1), _, l1, l2 in callout_draw:
        bw_c = bx1 - bx0
        bh_c = by1 - by0
        lines.append(
            _rect(
                bx0,
                by0,
                bw_c,
                bh_c,
                THEME["bg1"],
                rx=5.0,
                stroke=r["color"] if r["is_shobdo"] else THEME["border_hi"],
                sw=1.1 if r["is_shobdo"] else 0.8,
                opacity=0.95,
            )
        )
        lines.append(_txt(bx0 + 6.0, by0 + 11.0, l1, size=7.6, fill=THEME["ear_soft"] if r["is_shobdo"] else THEME["ink"], weight=700))
        lines.append(_txt(bx0 + 6.0, by0 + 21.6, l2, size=6.9, fill=r["color"] if r["is_shobdo"] else THEME["silver"], family=FONT_MONO))

    # Bottom compact legend inside Panel A
    leg_y = y + h - 10.5
    lines.append(_circle(x + 22.0, leg_y - 3.0, 4.0, THEME["ear_hi"]))
    lines.append(_txt(x + 30.0, leg_y, "SUBAK.KO (solid)", size=7.6, fill=THEME["silver"], family=FONT_MONO))
    lines.append(_diamond(x + 150.0, leg_y - 3.0, 3.8, THEME["subcard"], stroke=THEME["cyan_hi"], sw=1.3))
    lines.append(_txt(x + 158.0, leg_y, "FLEURS-bn (hollow)", size=7.6, fill=THEME["silver"], family=FONT_MONO))
    lines.append(_line(x + 292.0, leg_y - 3.0, x + 312.0, leg_y - 3.0, THEME["cyan_hi"], w=1.7, dash="4,2.5"))
    lines.append(_txt(x + 318.0, leg_y, "2D Pareto Step", size=7.6, fill=THEME["cyan_soft"], family=FONT_MONO))
    lines.append(_line(x + 432.0, leg_y - 3.0, x + 450.0, leg_y - 3.0, THEME["sense_hi"], w=1.5, dash="3,2"))
    lines.append(_txt(x + 456.0, leg_y, "30 MB Edge Cap", size=7.6, fill=THEME["sense_soft"], family=FONT_MONO))

    baselines = [r for r in rows if not r["is_shobdo"]]
    dom_cnt = sum(1 for r in baselines if r["dominated"])
    p_vals = [r["p_cer"] for r in baselines if r["p_cer"] is not None]
    shobdo_r = next((r for r in rows if r["is_shobdo"]), None)
    return {
        "dom_count": dom_cnt,
        "base_count": len(baselines),
        "min_p": min(p_vals) if p_vals else None,
        "n": _i(pri_split.get("n"), 0),
        "shobdo_mb": shobdo_r["disk_mb"] if shobdo_r else None,
        "shobdo_cer": shobdo_r["cer"] if shobdo_r else None,
    }


def _render_panel_b_snr(
    lines: list[str],
    payload: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> dict[str, Any]:
    lines.extend(_glass_panel(x, y, w, h, accent=THEME["cyan_hi"]))
    tasks = payload.get("tasks") or {}
    snr = tasks.get("snr") or {}
    snr_models = snr.get("models") or {}

    noise_type = str(snr.get("noise_type") or "pink").upper()
    snr_n = _i(snr.get("n"), 0)
    snr_split = str(snr.get("split") or "subakko_bd_test").replace("_bd_test", "").upper()

    lines.append(
        _txt(x + 16.0, y + 23.0, "B. Pink-Noise SNR Robustness Sweep (CER %)", size=12.2, fill=THEME["ink"], weight=800)
    )
    lines.extend(
        _pill(
            x + w - 154.0,
            y + 9.5,
            140.0,
            19.5,
            f"{snr_split} | {noise_type} N={snr_n}",
            fg=THEME["cyan_soft"],
            bg=THEME["cyan"],
            border=THEME["cyan_hi"],
            size=7.7,
        )
    )
    lines.append(
        _txt(
            x + 16.0,
            y + 38.5,
            "CER trajectory from Clean speech to 0 dB pink noise (lower is more noise-resilient)",
            size=8.3,
            fill=THEME["muted"],
            family=FONT_MONO,
        )
    )

    raw_levels = snr.get("snr_levels") or ["clean", 20, 10, 5, 0]
    level_keys: list[tuple[str, str]] = []
    for lv in raw_levels:
        if str(lv).lower() == "clean":
            level_keys.append(("clean", "Clean"))
        else:
            iv = _i(lv, 0)
            level_keys.append((f"{iv}db", f"{iv} dB"))

    series_specs = (
        ("shobdo_ear_v14_beam8", "Shobdo Ear v1.4", THEME["ear_hi"], 2.6, True),
        ("whisper_base", "Whisper-base", THEME["cyan_hi"], 2.0, False),
        ("whisper_tiny", "Whisper-tiny", THEME["rose_hi"], 2.0, False),
    )

    series: list[dict[str, Any]] = []
    for mid, label, color, sw, is_shobdo in series_specs:
        mobj = snr_models.get(mid)
        if not isinstance(mobj, Mapping):
            continue
        lvls = mobj.get("levels") or {}
        pts: list[tuple[int, float]] = []
        for l_idx, (lk, _) in enumerate(level_keys):
            lrec = lvls.get(lk)
            if _is_active(lrec):
                cer = _f(lrec.get("cer_pct"))
                if cer is not None:
                    pts.append((l_idx, cer))
        if not pts:
            continue
        deg_pp = _f(mobj.get("cer_degradation_clean_to_0db_pp"))
        if deg_pp is None and len(pts) >= 2:
            deg_pp = pts[-1][1] - pts[0][1]
        series.append({
            "id": mid,
            "label": label,
            "color": color,
            "sw": sw,
            "is_shobdo": is_shobdo,
            "pts": pts,
            "deg_pp": deg_pp,
            "cer_0db": pts[-1][1],
        })

    if not series:
        lines.append(_rect(x + 18, y + 54, w - 36, h - 72, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"]))
        lines.append(_txt(x + w / 2.0, y + h / 2.0, "SNR noise sweep omitted in this payload", size=11.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO))
        return {"shobdo_0db_cer": None, "shobdo_deg_pp": None, "min_p": None}

    bx0, bx1 = x + 52.0, x + w - 20.0
    by0, by1 = y + 54.0, y + h - 66.0
    all_cers = [c for s in series for _, c in s["pts"]]
    cer_max = _nice_ceil(max(all_cers) * 1.24, min_top=12.0)

    n_lvls = max(1, len(level_keys))
    x_pad = 34.0
    x_positions = [
        bx0 + x_pad + (i / max(1, n_lvls - 1)) * (bx1 - bx0 - 2.0 * x_pad)
        for i in range(n_lvls)
    ]

    def map_y(cer: float) -> float:
        return by1 - _lin_map(cer, 0.0, cer_max, 0.0, by1 - by0)

    lines.append(_rect(bx0, by0, bx1 - bx0, by1 - by0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))

    # Subtle hazard gradient shading on severe 5dB -> 0dB zone
    if n_lvls >= 2:
        x_hi_noise = 0.5 * (x_positions[-2] + x_positions[-1])
        lines.append(_rect(x_hi_noise, by0 + 1.0, bx1 - x_hi_noise - 1.0, by1 - by0 - 2.0, "url(#spNoiseZone)", rx=6.0))

    # Horizontal gridlines
    for tick in _linear_ticks(cer_max, count=4):
        gy = map_y(tick)
        lines.append(_line(bx0, gy, bx1, gy, THEME["grid"], w=0.8, opacity=0.72))
        lbl = f"{tick:.0f}%" if abs(tick - round(tick)) < 1e-6 else f"{tick:.1f}%"
        lines.append(_txt(bx0 - 6.0, gy + 3.0, lbl, size=8.0, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    # Vertical gridlines & SNR labels
    for i, (_, lbl) in enumerate(level_keys):
        gx = x_positions[i]
        is_zero = i == n_lvls - 1
        lines.append(_line(gx, by0, gx, by1, THEME["rose"] if is_zero else THEME["grid"], w=0.9, dash="3,3" if is_zero else None, opacity=0.65))
        lines.append(
            _txt(
                gx,
                by1 + 14.0,
                lbl,
                size=8.3,
                fill=THEME["rose_soft"] if is_zero else THEME["silver"],
                weight=700 if is_zero or i == 0 else 500,
                anchor="middle",
                family=FONT_MONO,
            )
        )

    lines.append(_txt(x + 14.5, (by0 + by1) / 2.0, "ASR CER % (lower better)", size=8.4, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90))
    lines.append(_txt((bx0 + bx1) / 2.0, by1 + 27.5, "Signal-to-Noise Ratio (Pink Noise Sweep)", size=8.3, fill=THEME["silver"], weight=600, anchor="middle"))

    # Draw Shobdo subtle area fill first, then lines & markers
    for s in series:
        xy = [(x_positions[idx], map_y(cer)) for idx, cer in s["pts"]]
        if s["is_shobdo"] and len(xy) >= 2:
            poly = list(xy) + [(xy[-1][0], by1), (xy[0][0], by1)]
            lines.append(_polygon(poly, "url(#spEarArea)", opacity=0.85))

    for s in series:
        xy = [(x_positions[idx], map_y(cer)) for idx, cer in s["pts"]]
        if s["is_shobdo"]:
            lines.append(_polyline(xy, s["color"], w=5.8, opacity=0.16))
        lines.append(_polyline(xy, s["color"], w=s["sw"], opacity=0.96))
        for px, py in xy:
            r_dot = 4.6 if s["is_shobdo"] else 3.8
            lines.append(_circle(px, py, r_dot, s["color"], stroke=THEME["bg0"], sw=1.2))

    # Collision-free per-column value badges
    for l_idx in range(n_lvls):
        col_items: list[tuple[float, str, str, bool]] = []
        for s in series:
            match = next((cer for idx, cer in s["pts"] if idx == l_idx), None)
            if match is not None:
                # Default badge cleanly above the point
                col_items.append((map_y(match) - 13.5, f"{match:.1f}%", s["color"], s["is_shobdo"]))
        if not col_items:
            continue
        ys = _relax_vertical_positions([it[0] for it in col_items], by0 + 10.5, by1 - 9.0, min_gap=16.5)
        gx = x_positions[l_idx]
        for (orig_y, val_txt, col, is_sh), ny in zip(col_items, ys):
            bw = 34.0
            bh = 13.5
            lines.append(
                _rect(
                    gx - bw / 2.0,
                    ny - bh / 2.0,
                    bw,
                    bh,
                    THEME["bg0"],
                    rx=4.0,
                    stroke=col,
                    sw=0.9 if is_sh else 0.7,
                    opacity=0.92,
                )
            )
            lines.append(
                _txt(
                    gx,
                    ny + 2.8,
                    val_txt,
                    size=7.3,
                    fill=THEME["ear_soft"] if is_sh else col,
                    weight=700 if is_sh else 600,
                    anchor="middle",
                    family=FONT_MONO,
                )
            )

    # Bottom legend strip with Clean -> 0 dB delta badges
    leg_y = y + h - 12.0
    col_w = (w - 32.0) / max(1, len(series))
    for i, s in enumerate(series):
        lx = x + 18.0 + i * col_w
        lines.append(_line(lx, leg_y - 3.2, lx + 14.0, leg_y - 3.2, s["color"], w=2.4))
        lines.append(_circle(lx + 7.0, leg_y - 3.2, 2.8, s["color"]))
        deg_txt = f" ({s['deg_pp']:+.1f}pp)" if s["deg_pp"] is not None else ""
        lines.append(_txt(lx + 19.0, leg_y, f"{s['label']}{deg_txt}", size=7.6, fill=THEME["ink"] if s["is_shobdo"] else THEME["silver"], weight=700 if s["is_shobdo"] else 500, family=FONT_MONO))

    # Extract min p-value across SNR baselines
    snr_ps: list[float] = []
    for mid, mobj in snr_models.items():
        if mid == "shobdo_ear_v14_beam8" or not isinstance(mobj, Mapping):
            continue
        for lrec in (mobj.get("levels") or {}).values():
            if isinstance(lrec, Mapping):
                p = _f((((lrec.get("paired_vs_shobdo_beam8") or {}).get("cer") or {}).get("p_value")))
                if p is not None:
                    snr_ps.append(p)

    sh_s = next((s for s in series if s["is_shobdo"]), None)
    return {
        "shobdo_0db_cer": sh_s["cer_0db"] if sh_s else None,
        "shobdo_deg_pp": sh_s["deg_pp"] if sh_s else None,
        "min_p": min(snr_ps) if snr_ps else None,
    }


def _render_panel_c_ocr(
    lines: list[str],
    payload: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> dict[str, Any]:
    lines.extend(_glass_panel(x, y, w, h, accent=THEME["read_hi"]))
    tasks = payload.get("tasks") or {}
    ocr = tasks.get("ocr") or {}
    splits = ocr.get("splits") or {}

    split_specs = (
        ("printed_multifont", "Printed Multi-Font"),
        ("wild_camera_printed", "Wild Camera"),
        ("bn_htrd_handwritten", "Handwritten BN-HTRd"),
    )
    active_splits = [(sk, slbl, splits[sk]) for sk, slbl in split_specs if isinstance(splits.get(sk), Mapping)]
    if not active_splits:
        for sk, sobj in splits.items():
            if isinstance(sobj, Mapping):
                active_splits.append((sk, sk.replace("_", " ").title(), sobj))

    read_rev = str(
        ocr.get("read_revision")
        or (active_splits[0][2].get("read_revision") if active_splits else None)
        or "v2.1"
    )
    # Determine which models are active across splits (gracefully handle skipped/missing EasyOCR!)
    model_defs = (
        ("shobdo_read_v21_int8", f"Shobdo Read {read_rev}", "url(#spBarRead)", THEME["read_hi"], True),
        ("tesseract_5_ben", "Tesseract 5 ben", "url(#spBarEar)", THEME["ear_hi"], False),
        ("easyocr_bn", "EasyOCR bn", "url(#spBarViolet)", THEME["violet_hi"], False),
    )

    active_model_defs = []
    skipped_names: list[str] = []
    for mdef in model_defs:
        mid = mdef[0]
        has_any = any(_is_active((sobj.get("models") or {}).get(mid)) for _, _, sobj in active_splits)
        if has_any:
            active_model_defs.append(mdef)
        else:
            skipped_names.append(mdef[1])

    # Extract Shobdo Read footprint for right pill
    read_mb: float | None = None
    tess_speedup: float | None = None
    for _, _, sobj in active_splits:
        rm = (sobj.get("models") or {}).get("shobdo_read_v21_int8")
        if _is_active(rm) and read_mb is None:
            read_mb = _f(rm.get("disk_mb"))
        tm = (sobj.get("models") or {}).get("tesseract_5_ben")
        if _is_active(tm) and tess_speedup is None:
            tess_speedup = _f(tm.get("cpu_speedup_vs_shobdo"))

    pill_txt = f"READ {read_rev}: {read_mb:.2f} MB" if read_mb is not None else "OCR HEAD-TO-HEAD"
    lines.append(_txt(x + 16.0, y + 23.0, "C. OCR Head-to-Head Across 3 Bengali Domains (CER %)", size=12.2, fill=THEME["ink"], weight=800))
    lines.extend(_pill(x + w - 156.0, y + 9.5, 142.0, 19.5, pill_txt, fg=THEME["read_soft"], bg=THEME["read"], border=THEME["read_hi"], size=7.8))
    lines.append(
        _txt(
            x + 16.0,
            y + 38.5,
            "Grouped CER % across Printed, Wild Camera & Handwritten BN-HTRd (lower better; 1T CPU speedup & paired p)",
            size=8.2,
            fill=THEME["muted"],
            family=FONT_MONO,
        )
    )

    if not active_splits or not active_model_defs:
        lines.append(_rect(x + 18, y + 54, w - 36, h - 72, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"]))
        lines.append(_txt(x + w / 2.0, y + h / 2.0, "OCR benchmark task omitted in this payload", size=11.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO))
        return {"read_mb": None, "tess_speedup": None, "min_p": None}

    cx0, cx1 = x + 52.0, x + w - 18.0
    cy0, cy1 = y + 52.0, y + h - 74.0

    all_cers: list[float] = []
    ocr_ps: list[float] = []
    for _, _, sobj in active_splits:
        m_map = sobj.get("models") or {}
        for mid, *_ in active_model_defs:
            rec = m_map.get(mid)
            if _is_active(rec):
                c = _f(rec.get("cer_pct"))
                if c is not None:
                    all_cers.append(c)
                p = _f((((rec.get("paired_vs_shobdo_read") or {}).get("cer") or {}).get("p_value")))
                if p is not None:
                    ocr_ps.append(p)

    cer_max = _nice_ceil(max(all_cers or [10.0]) * 1.28, min_top=10.0)

    def map_y(cer: float) -> float:
        return cy1 - _lin_map(cer, 0.0, cer_max, 0.0, cy1 - cy0)

    lines.append(_rect(cx0, cy0, cx1 - cx0, cy1 - cy0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))

    for tick in _linear_ticks(cer_max, count=4):
        gy = map_y(tick)
        lines.append(_line(cx0, gy, cx1, gy, THEME["grid"], w=0.8, opacity=0.72))
        lbl = f"{tick:.0f}%" if abs(tick - round(tick)) < 1e-6 else f"{tick:.1f}%"
        lines.append(_txt(cx0 - 6.0, gy + 3.0, lbl, size=8.0, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    lines.append(_txt(x + 14.5, (cy0 + cy1) / 2.0, "OCR CER % (lower better)", size=8.4, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90))

    n_groups = len(active_splits)
    n_bars = len(active_model_defs)
    group_w = (cx1 - cx0) / max(1, n_groups)
    bar_gap = 8.0
    bar_w = min(44.0, (group_w - 44.0 - (n_bars - 1) * bar_gap) / max(1, n_bars))

    for g_idx, (sk, slbl, sobj) in enumerate(active_splits):
        gx_center = cx0 + (g_idx + 0.5) * group_w
        if g_idx > 0:
            lines.append(_line(cx0 + g_idx * group_w, cy0 + 8.0, cx0 + g_idx * group_w, cy1 - 4.0, THEME["grid"], w=0.8, dash="3,3", opacity=0.55))

        tot_bw = n_bars * bar_w + (n_bars - 1) * bar_gap
        start_x = gx_center - tot_bw / 2.0
        m_map = sobj.get("models") or {}

        for b_idx, (mid, _, grad, col, is_shobdo) in enumerate(active_model_defs):
            rec = m_map.get(mid)
            bx = start_x + b_idx * (bar_w + bar_gap)
            if not _is_active(rec):
                lines.append(_txt(bx + bar_w / 2.0, cy1 - 6.0, "SKIP", size=7.0, fill=THEME["dim"], anchor="middle", family=FONT_MONO))
                continue
            cer = _f(rec.get("cer_pct"), 0.0) or 0.0
            by = map_y(cer)
            bh = max(3.0, cy1 - by)
            bar_top = cy1 - bh
            lines.append(_rect(bx, bar_top, bar_w, bh, grad, rx=3.5, stroke=THEME["read_soft"] if is_shobdo else None, sw=0.75 if is_shobdo else 0.0))
            val_s = f"{cer:.2f}%" if cer < 10.0 else f"{cer:.1f}%"
            lines.append(_txt(bx + bar_w / 2.0, bar_top - 4.5, val_s, size=7.7, fill=THEME["ink"] if is_shobdo else col, weight=700, anchor="middle", family=FONT_MONO))

        # Split title + paired speedup / p-value micro-badge below group
        lines.append(_txt(gx_center, cy1 + 14.5, slbl, size=8.6, fill=THEME["ink"], weight=700, anchor="middle"))
        # Show comparison vs Tesseract (primary external baseline), or EasyOCR if Tesseract skipped
        comp_id = "tesseract_5_ben" if _is_active(m_map.get("tesseract_5_ben")) else (
            "easyocr_bn" if _is_active(m_map.get("easyocr_bn")) else ""
        )
        if comp_id:
            crec = m_map[comp_id]
            spd = _f(crec.get("cpu_speedup_vs_shobdo"))
            pv = _f((((crec.get("paired_vs_shobdo_read") or {}).get("cer") or {}).get("p_value")))
            cname = "Tess" if comp_id == "tesseract_5_ben" else "EasyOCR"
            bits = [f"vs {cname}:"]
            if spd is not None and spd > 0:
                bits.append(f"{spd:.1f}x fast")
            ps = _fmt_p(pv)
            if ps:
                bits.append(ps)
            lines.append(_txt(gx_center, cy1 + 27.5, " ".join(bits), size=7.4, fill=THEME["sense_soft"], weight=600, anchor="middle", family=FONT_MONO))

    # Bottom legend strip inside Panel C (with Disk MB & ms/line + skipped EasyOCR notice if applicable)
    leg_y = y + h - 12.5
    cur_x = x + 18.0
    first_models = (active_splits[0][2].get("models") or {}) if active_splits else {}
    for mid, mlbl, _, col, is_shobdo in active_model_defs:
        rec = first_models.get(mid) or {}
        d_mb = _f(rec.get("disk_mb"))
        ms_l = _f(rec.get("cpu_1t_ms_per_line"))
        meta_parts = []
        if d_mb is not None:
            meta_parts.append(f"{d_mb:.1f}MB" if d_mb < 20.0 else f"{d_mb:.0f}MB")
        if ms_l is not None:
            meta_parts.append(f"{ms_l:.0f}ms/L")
        meta = f" ({', '.join(meta_parts)})" if meta_parts else ""
        tag = f"{mlbl}{meta}"
        lines.append(_rect(cur_x, leg_y - 7.5, 9.0, 8.0, col, rx=2.0))
        lines.append(_txt(cur_x + 13.0, leg_y, tag, size=7.5, fill=THEME["ink"] if is_shobdo else THEME["silver"], weight=700 if is_shobdo else 500, family=FONT_MONO))
        cur_x += 22.0 + len(tag) * 4.75 + 10.0

    if skipped_names:
        skip_txt = f"{', '.join(skipped_names)}: skipped"
        lines.append(_txt(x + w - 18.0, leg_y, skip_txt, size=7.4, fill=THEME["dim"], anchor="end", family=FONT_MONO))

    return {
        "read_mb": read_mb,
        "read_rev": read_rev,
        "tess_speedup": tess_speedup,
        "min_p": min(ocr_ps) if ocr_ps else None,
    }


def _render_panel_d_tts(
    lines: list[str],
    payload: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> dict[str, Any]:
    lines.extend(_glass_panel(x, y, w, h, accent=THEME["voice_hi"]))
    tasks = payload.get("tasks") or {}
    tts = tasks.get("tts") or {}
    models = tts.get("models") or {}

    tts_specs = (
        ("shobdo_voice_v2_pro_int8", "Voice v2 Pro", "url(#spBarSense)", "url(#spBarCyan)", THEME["sense_hi"], True),
        ("shobdo_voice_v2_lite_int8", "Voice v2 Lite", "url(#spBarRead)", "url(#spBarCyan)", THEME["read_hi"], True),
        ("mms_tts_ben", "Meta MMS-TTS", "url(#spBarRose)", "url(#spBarSlate)", THEME["rose_hi"], False),
    )

    rows: list[dict[str, Any]] = []
    for mid, label, per_grad, rt_grad, col, is_shobdo in tts_specs:
        rec = models.get(mid)
        if not _is_active(rec):
            continue
        per = _f(rec.get("per_pct"))
        if per is None:
            per = _f(rec.get("cer_pct"))
        if per is None:
            continue
        rtf = _f(rec.get("cpu_1t_rtf"))
        speed_rt = _f(rec.get("cpu_1t_speed_x_rt"))
        if speed_rt is None and rtf is not None and rtf > 0:
            speed_rt = 1.0 / rtf
        disk_mb = _f(rec.get("disk_mb"), 0.0) or 0.0
        sr_khz = _i(rec.get("sample_rate_hz"), 24000) // 1000
        paired = rec.get("paired_vs_shobdo_pro")
        p_per = _f((((paired or {}).get("per") or {}).get("p_value"))) if isinstance(paired, Mapping) else None
        rows.append({
            "id": mid,
            "label": label,
            "per_grad": per_grad,
            "rt_grad": rt_grad,
            "color": col,
            "is_shobdo": is_shobdo,
            "per": per,
            "speed_rt": speed_rt or 0.0,
            "disk_mb": disk_mb,
            "sr_khz": sr_khz,
            "size_ratio": _f(rec.get("size_ratio_vs_shobdo")),
            "cpu_speedup": _f(rec.get("cpu_speedup_vs_shobdo")),
            "p_per": p_per,
        })

    pro_r = next((r for r in rows if r["id"] == "shobdo_voice_v2_pro_int8"), None)
    mms_r = next((r for r in rows if r["id"] == "mms_tts_ben"), None)
    size_ratio = None
    if mms_r and pro_r and pro_r["disk_mb"] > 0:
        size_ratio = mms_r["size_ratio"] or (mms_r["disk_mb"] / pro_r["disk_mb"])
    speed_ratio = None
    if mms_r and pro_r and mms_r["speed_rt"] > 0:
        speed_ratio = mms_r["cpu_speedup"] or (pro_r["speed_rt"] / mms_r["speed_rt"])

    pill_txt = f"{size_ratio:.1f}x SMALLER vs MMS" if size_ratio is not None else "TTS HEAD-TO-HEAD"
    lines.append(_txt(x + 16.0, y + 23.0, "D. TTS Head-to-Head: BanglaASR PER & 1T Speed", size=12.2, fill=THEME["ink"], weight=800))
    lines.extend(_pill(x + w - 160.0, y + 9.5, 146.0, 19.5, pill_txt, fg=THEME["rose_soft"], bg=THEME["rose"], border=THEME["rose_hi"], size=7.8))
    lines.append(
        _txt(
            x + 16.0,
            y + 38.5,
            "Side-by-side intelligibility (BanglaASR PER %, lower better) & 1T CPU RT speedup (higher better)",
            size=8.2,
            fill=THEME["muted"],
            family=FONT_MONO,
        )
    )

    if not rows:
        lines.append(_rect(x + 18, y + 54, w - 36, h - 72, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"]))
        lines.append(_txt(x + w / 2.0, y + h / 2.0, "TTS benchmark task omitted in this payload", size=11.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO))
        return {"pro_per": None, "size_ratio": None, "min_p": None}

    # Backdrop subcard for the side-by-side horizontal bar table
    tx0, ty0, tw, th = x + 16.0, y + 50.0, w - 32.0, 182.0
    lines.append(_rect(tx0, ty0, tw, th, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))

    # Column geometry inside tx0..tx0+tw (tw = 528)
    col_lbl_x = tx0 + 12.0
    per_x0, per_w = tx0 + 136.0, 148.0
    rt_x0, rt_w = tx0 + 344.0, 126.0

    # Column headers
    hdr_y = ty0 + 18.0
    lines.append(_txt(col_lbl_x, hdr_y, "MODEL & SIZE", size=7.6, fill=THEME["muted"], weight=700, family=FONT_MONO))
    lines.append(_txt(per_x0, hdr_y, "BANGLAASRs PER % (LOWER)".replace("BANGLAASRs", "BANGLAASR"), size=7.6, fill=THEME["sense_soft"], weight=700, family=FONT_MONO))
    lines.append(_txt(rt_x0, hdr_y, "1T CPU SPEED (HIGHER)", size=7.6, fill=THEME["cyan_soft"], weight=700, family=FONT_MONO))
    lines.append(_line(tx0 + 10.0, hdr_y + 7.0, tx0 + tw - 10.0, hdr_y + 7.0, THEME["border_mid"], w=0.85))

    max_per = _nice_ceil(max(r["per"] for r in rows) * 1.15, min_top=10.0)
    max_rt = _nice_ceil(max([r["speed_rt"] for r in rows] + [20.0]) * 1.12, min_top=20.0)

    row_start_y = ty0 + 36.0
    row_h = 46.0
    for idx, r in enumerate(rows):
        ry = row_start_y + idx * row_h
        if idx > 0:
            lines.append(_line(tx0 + 10.0, ry - 6.0, tx0 + tw - 10.0, ry - 6.0, THEME["grid"], w=0.75, opacity=0.75))

        # Model title + disk size / sample rate
        lines.append(_txt(col_lbl_x, ry + 13.0, r["label"], size=9.2, fill=THEME["ink"] if r["is_shobdo"] else THEME["silver"], weight=700))
        lines.append(
            _txt(
                col_lbl_x,
                ry + 26.5,
                f"{r['disk_mb']:.2f} MB | {r['sr_khz']}kHz" if r["disk_mb"] < 50.0 else f"{r['disk_mb']:.0f} MB | {r['sr_khz']}kHz",
                size=7.4,
                fill=r["color"] if r["is_shobdo"] else THEME["muted"],
                family=FONT_MONO,
            )
        )

        # Left Horizontal Bar: BanglaASR PER (%)
        lines.append(_rect(per_x0, ry + 6.0, per_w, 16.0, THEME["track"], rx=4.0))
        bw_per = max(5.0, (r["per"] / max_per) * per_w)
        lines.append(_rect(per_x0, ry + 6.0, bw_per, 16.0, r["per_grad"], rx=4.0))
        per_txt = f"{r['per']:.2f}%"
        lines.append(_txt(per_x0 + per_w + 6.0, ry + 17.5, per_txt, size=8.4, fill=THEME["ink"] if r["is_shobdo"] else THEME["rose_soft"], weight=700, family=FONT_MONO))
        if r["p_per"] is not None:
            lines.append(_txt(per_x0, ry + 32.5, f"vs Pro: {_fmt_p(r['p_per'])}", size=7.1, fill=THEME["muted"], family=FONT_MONO))
        elif r["id"] == "shobdo_voice_v2_pro_int8":
            lines.append(_txt(per_x0, ry + 32.5, "Anchor (Pareto #1)", size=7.1, fill=THEME["sense_soft"], family=FONT_MONO))

        # Right Horizontal Bar: 1T CPU RT Speedup
        lines.append(_rect(rt_x0, ry + 6.0, rt_w, 16.0, THEME["track"], rx=4.0))
        bw_rt = max(5.0, (r["speed_rt"] / max_rt) * rt_w)
        lines.append(_rect(rt_x0, ry + 6.0, bw_rt, 16.0, r["rt_grad"], rx=4.0))
        lines.append(_txt(rt_x0 + rt_w + 6.0, ry + 17.5, f"{r['speed_rt']:.1f}x", size=8.4, fill=THEME["cyan_soft"] if r["is_shobdo"] else THEME["silver"], weight=700, family=FONT_MONO))
        if r["id"] == "mms_tts_ben" and size_ratio is not None:
            lines.append(_txt(rt_x0, ry + 32.5, f"{size_ratio:.1f}x larger disk", size=7.1, fill=THEME["rose_soft"], family=FONT_MONO))
        elif r["is_shobdo"]:
            lines.append(_txt(rt_x0, ry + 32.5, "RT on 1T CPU", size=7.1, fill=THEME["muted"], family=FONT_MONO))

    # Bottom 3-metric comparison highlight bar inside Panel D
    sy0, sh = y + 242.0, 46.0
    lines.append(_rect(tx0, sy0, tw, sh, THEME["surface"], rx=8.0, stroke=THEME["border_hi"], sw=0.9))

    seg_w = tw / 3.0
    per_delta = (pro_r["per"] - mms_r["per"]) if (pro_r and mms_r) else None
    p_mms = mms_r["p_per"] if mms_r else None
    highlights = [
        (
            "DISK FOOTPRINT",
            f"{size_ratio:.1f}x smaller" if size_ratio is not None else "Edge <10 MB",
            f"{pro_r['disk_mb']:.2f} vs {mms_r['disk_mb']:.0f} MB" if (pro_r and mms_r) else "Safe Selective-INT8",
            THEME["sense_hi"],
        ),
        (
            "1T CPU SPEEDUP",
            f"{speed_ratio:.1f}x faster" if speed_ratio is not None else "Realtime 1T",
            f"{pro_r['speed_rt']:.1f}x vs {mms_r['speed_rt']:.1f}x RT" if (pro_r and mms_r) else "24 kHz ISTFTNet",
            THEME["cyan_hi"],
        ),
        (
            "PAIRED PER GAIN",
            f"{per_delta:+.2f}pp PER" if per_delta is not None else "BanglaASR Judge",
            (_fmt_p(p_mms) + " vs MMS-TTS") if p_mms is not None else "Matched Bengali test",
            THEME["ear_hi"],
        ),
    ]
    for i, (k_lbl, v_lbl, sub_lbl, col) in enumerate(highlights):
        sx = tx0 + i * seg_w
        if i > 0:
            lines.append(_line(sx, sy0 + 7.0, sx, sy0 + sh - 7.0, THEME["border_mid"], w=0.9))
        cx_s = sx + seg_w / 2.0
        lines.append(_txt(cx_s, sy0 + 13.5, k_lbl, size=7.0, fill=THEME["muted"], weight=700, anchor="middle", family=FONT_MONO))
        lines.append(_txt(cx_s, sy0 + 27.5, v_lbl, size=9.6, fill=col, weight=800, anchor="middle", family=FONT_MONO))
        lines.append(_txt(cx_s, sy0 + 39.5, sub_lbl, size=7.1, fill=THEME["silver"], anchor="middle", family=FONT_MONO))

    tts_ps = [r["p_per"] for r in rows if r["p_per"] is not None]
    return {
        "pro_per": pro_r["per"] if pro_r else None,
        "size_ratio": size_ratio,
        "min_p": min(tts_ps) if tts_ps else None,
    }


# ---------------------------------------------------------------------------
# Master Renderer: 1280x780 Dark-Obsidian 4-Panel SOTA Head-to-Head SVG
# ---------------------------------------------------------------------------


def render_sota_pareto_head_to_head_svg(payload: Mapping[str, Any]) -> str:
    """Render 1280x780 publication-grade SOTA head-to-head edge Pareto SVG from live JSON payload."""
    w, h = 1280, 780
    dry_run = bool(payload.get("dry_run", False))
    env = payload.get("environment") or {}
    gpu = env.get("gpu")
    cpu_cnt = _i(env.get("cpu_count"), 1)
    hw_str = _clean(gpu) if gpu else f"CPU ({cpu_cnt}T)"
    b_resamples = _i(payload.get("bootstrap_resamples"), 1000)
    seed = _i(payload.get("seed"), 0)
    exp_id = _clean(payload.get("experiment_id") or "EXP-SOTA-001")
    prov_cnt = _i((payload.get("provenance") or {}).get("verified_count"), 0)

    # Render 4 panels into temporary buffer first so header pills/subtitle reflect live aggregates
    panel_lines: list[str] = []
    meta_a = _render_panel_a_asr(panel_lines, payload, 22.0, 98.0, 660.0, 340.0)
    meta_b = _render_panel_b_snr(panel_lines, payload, 698.0, 98.0, 560.0, 340.0)
    meta_c = _render_panel_c_ocr(panel_lines, payload, 22.0, 452.0, 660.0, 302.0)
    meta_d = _render_panel_d_tts(panel_lines, payload, 698.0, 452.0, 560.0, 302.0)

    all_ps = [p for p in (meta_a.get("min_p"), meta_b.get("min_p"), meta_c.get("min_p"), meta_d.get("min_p")) if p is not None]
    min_p_str = _fmt_p(min(all_ps)) if all_ps else "paired bootstrap"
    asr_n = meta_a.get("n") or 0
    tasks_req = [str(t).upper() for t in (payload.get("tasks_requested") or list((payload.get("tasks") or {}).keys()))]
    tasks_str = "+".join(tasks_req) if tasks_req else "ASR+SNR+OCR+TTS"

    dry_prefix = "[DRY-RUN PREVIEW] " if dry_run else ""
    subtitle = (
        f"{dry_prefix}Tasks: {tasks_str} | Splits N={asr_n} | Hardware: {hw_str} | "
        f"Paired bootstrap B={b_resamples:,} (min {min_p_str})"
    )

    aria = (
        f"Shobdo v1.0 vs External SOTA Baselines: Live Head-to-Head Edge Pareto Frontier "
        f"({subtitle})"
    )

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{_esc(aria)}">',
        "  <defs>",
        '    <linearGradient id="spBg" x1="0%" y1="0%" x2="100%" y2="100%">',
        f'      <stop offset="0%" stop-color="{THEME["bg0"]}"/>',
        f'      <stop offset="52%" stop-color="{THEME["bg1"]}"/>',
        f'      <stop offset="100%" stop-color="{THEME["bg2"]}"/>',
        "    </linearGradient>",
        '    <linearGradient id="spFrame" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#334155" stop-opacity="0.92"/>',
        '      <stop offset="50%" stop-color="#1E293B" stop-opacity="0.72"/>',
        '      <stop offset="100%" stop-color="#06B6D4" stop-opacity="0.48"/>',
        "    </linearGradient>",
        '    <pattern id="spGrid" width="40" height="40" patternUnits="userSpaceOnUse">',
        f'      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="{THEME["grid"]}" stroke-width="0.7" opacity="0.42"/>',
        '      <circle cx="0" cy="0" r="0.9" fill="#334155" opacity="0.48"/>',
        "    </pattern>",
        '    <radialGradient id="spOrbEar" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#F59E0B" stop-opacity="0.12"/>',
        '      <stop offset="100%" stop-color="#F59E0B" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <radialGradient id="spOrbCy" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#06B6D4" stop-opacity="0.13"/>',
        '      <stop offset="100%" stop-color="#06B6D4" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <radialGradient id="spOrbBl" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#3B82F6" stop-opacity="0.11"/>',
        '      <stop offset="100%" stop-color="#3B82F6" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <linearGradient id="spEdgeZone" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#10B981" stop-opacity="0.15"/>',
        '      <stop offset="100%" stop-color="#06B6D4" stop-opacity="0.04"/>',
        "    </linearGradient>",
        '    <linearGradient id="spNoiseZone" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#F43F5E" stop-opacity="0.03"/>',
        '      <stop offset="100%" stop-color="#F43F5E" stop-opacity="0.14"/>',
        "    </linearGradient>",
        '    <linearGradient id="spEarArea" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#F59E0B" stop-opacity="0.18"/>',
        '      <stop offset="100%" stop-color="#F59E0B" stop-opacity="0.01"/>',
        "    </linearGradient>",
        '    <linearGradient id="spBarRead" x1="0%" y1="100%" x2="0%" y2="0%">',
        '      <stop offset="0%" stop-color="#2563EB"/>',
        '      <stop offset="100%" stop-color="#60A5FA"/>',
        "    </linearGradient>",
        '    <linearGradient id="spBarEar" x1="0%" y1="100%" x2="0%" y2="0%">',
        '      <stop offset="0%" stop-color="#D97706"/>',
        '      <stop offset="100%" stop-color="#FBBF24"/>',
        "    </linearGradient>",
        '    <linearGradient id="spBarViolet" x1="0%" y1="100%" x2="0%" y2="0%">',
        '      <stop offset="0%" stop-color="#7C3AED"/>',
        '      <stop offset="100%" stop-color="#A78BFA"/>',
        "    </linearGradient>",
        '    <linearGradient id="spBarSense" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#059669"/>',
        '      <stop offset="100%" stop-color="#34D399"/>',
        "    </linearGradient>",
        '    <linearGradient id="spBarCyan" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#0891B2"/>',
        '      <stop offset="100%" stop-color="#22D3EE"/>',
        "    </linearGradient>",
        '    <linearGradient id="spBarRose" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#BE123C"/>',
        '      <stop offset="100%" stop-color="#FB7185"/>',
        "    </linearGradient>",
        '    <linearGradient id="spBarSlate" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#334155"/>',
        '      <stop offset="100%" stop-color="#64748B"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#spBg)"/>',
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#spGrid)"/>',
        '  <circle cx="240" cy="210" r="260" fill="url(#spOrbEar)"/>',
        '  <circle cx="1020" cy="210" r="245" fill="url(#spOrbCy)"/>',
        '  <circle cx="520" cy="640" r="280" fill="url(#spOrbBl)"/>',
        f'  <rect x="1.0" y="1.0" width="{w - 2}" height="{h - 2}" rx="15" fill="none" stroke="url(#spFrame)" stroke-width="1.5"/>',
    ]

    # Header Title + Mode Pill + Dynamic Subtitle
    lines.append(
        _txt(
            24.0,
            34.0,
            "Shobdo v1.0 vs External SOTA Baselines: Live Head-to-Head Edge Pareto Frontier",
            size=17.5,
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
                f"{exp_id} | LIVE PARETO",
                fg=THEME["sense_soft"],
                bg=THEME["sense"],
                border=THEME["sense_hi"],
                size=8.6,
                dot_color=THEME["sense_hi"],
            )
        )

    lines.append(_txt(24.0, 52.0, subtitle, size=9.4, fill=THEME["muted"], family=FONT_MONO))

    # 4 Header KPI Pills
    kpi_specs = [
        (
            f"ASR Pareto: {meta_a['dom_count']}/{meta_a['base_count']} Baselines Dominated"
            if meta_a["base_count"] > 0
            else "ASR Pareto: Edge Streaming",
            THEME["ear_soft"],
            THEME["ear"],
            THEME["ear_hi"],
        ),
        (
            f"Pink 0dB CER: {meta_b['shobdo_0db_cer']:.2f}% ({meta_b['shobdo_deg_pp']:+.2f}pp)"
            if meta_b.get("shobdo_0db_cer") is not None and meta_b.get("shobdo_deg_pp") is not None
            else "SNR Sweep: Pink Noise",
            THEME["cyan_soft"],
            THEME["cyan"],
            THEME["cyan_hi"],
        ),
        (
            f"Read {meta_c.get('read_rev', 'v2.1')}: {meta_c['read_mb']:.2f}MB | {meta_c['tess_speedup']:.1f}x vs Tess"
            if meta_c.get("read_mb") is not None and meta_c.get("tess_speedup") is not None
            else (
                f"Read {meta_c.get('read_rev', 'v2.1')}: {meta_c['read_mb']:.2f} MB Edge OCR"
                if meta_c.get("read_mb") is not None
                else "OCR Head-to-Head"
            ),
            THEME["read_soft"],
            THEME["read"],
            THEME["read_hi"],
        ),
        (
            f"Voice Pro: {meta_d['pro_per']:.2f}% PER | {meta_d['size_ratio']:.1f}x Smaller"
            if meta_d.get("pro_per") is not None and meta_d.get("size_ratio") is not None
            else "TTS Head-to-Head",
            THEME["rose_soft"],
            THEME["rose"],
            THEME["rose_hi"],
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
                size=8.6,
                bg_opacity=0.17,
                dot_color=border,
            )
        )

    lines.extend(panel_lines)

    # Footer
    mode_tag = "DRY-RUN SYNTHETIC PREVIEW" if dry_run else "LIVE BENCHMARK PAYLOAD"
    footer = (
        f"Source: sota_baselines_v1.json ({exp_id} | {mode_tag} | seed={seed} | "
        f"{prov_cnt} verified provenance entries | 100% dynamic stdlib SVG)"
    )
    lines.append(_txt(w / 2.0, h - 10.0, footer, size=8.1, fill=THEME["dim"], anchor="middle", family=FONT_MONO))
    lines.append("</svg>\n")
    return "\n".join(lines)


def write_sota_pareto_svg(json_path: Path, svg_path: Path) -> Path:
    """Read ``sota_baselines_v1.json`` and write the rendered dark-obsidian SVG."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    svg = render_sota_pareto_head_to_head_svg(payload)
    out = Path(svg_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        type=Path,
        default=REPO_ROOT_DEFAULT / "results" / "telemetry" / "sota_baselines_v1.json",
        help="Path to sota_baselines_v1.json payload",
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
    expected = render_sota_pareto_head_to_head_svg(payload)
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
