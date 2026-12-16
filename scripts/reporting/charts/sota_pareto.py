"""31st dark-obsidian flagship SVG: Live Head-to-Head SOTA Baselines & Edge Pareto Frontier (pure stdlib)."""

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

THEME: dict[str, str] = {
    "bg0": "#070B19", "bg1": "#0B1120", "bg2": "#121C31", "panel": "#111827", "subcard": "#0C1425",
    "surface": "#142038", "track": "#17243D", "border": "#1E293B", "border_mid": "#243452",
    "border_hi": "#344A70", "grid": "#1B2942", "ink": "#F8FAFC", "silver": "#CBD5E1", "muted": "#94A3B8",
    "dim": "#64748B", "cyan": "#06B6D4", "cyan_hi": "#22D3EE", "cyan_soft": "#67E8F9", "sense": "#10B981",
    "sense_hi": "#34D399", "sense_soft": "#6EE7B7", "ear": "#F59E0B", "ear_hi": "#FBBF24", "ear_soft": "#FDE68A",
    "read": "#3B82F6", "read_hi": "#60A5FA", "read_soft": "#93C5FD", "voice": "#EF4444", "voice_hi": "#F87171",
    "voice_soft": "#FCA5A5", "rose": "#F43F5E", "rose_hi": "#FB7185", "rose_soft": "#FECDD3",
    "violet": "#8B5CF6", "violet_hi": "#A78BFA", "violet_soft": "#DDD6FE", "slate": "#475569", "slate_hi": "#64748B", "slate_soft": "#94A3B8",
}
FONT_SANS = "'Plus Jakarta Sans', 'Inter', 'Noto Sans Bengali', 'DejaVu Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'DejaVu Sans Mono', ui-monospace, Menlo, monospace"
_ACTIVE_STATUSES = frozenset({"ok", "dry_run_synthetic"})
_ASR_MODEL_SPECS = (
    ("shobdo_ear_v14_beam8", "Shobdo Ear v1.4", THEME["ear_hi"], True), ("whisper_tiny", "Whisper-tiny", THEME["rose_hi"], False),
    ("whisper_base", "Whisper-base", THEME["cyan_hi"], False), ("whisper_small", "Whisper-small", THEME["read_hi"], False),
    ("bangla_asr", "BanglaASR", THEME["sense_hi"], False), ("whisper_large_v3_turbo", "Whisper-v3-turbo", THEME["violet_hi"], False),
)


def _clean(v: Any) -> str:
    return " ".join(str(v).replace("\u2014", " - ").replace("\r", " ").replace("\n", " ").split())


def _esc(v: Any) -> str:
    return escape(_clean(v), quote=True)


def _f(v: Any, default: float | None = None) -> float | None:
    if v is None or isinstance(v, bool):
        return default
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _i(v: Any, default: int = 0) -> int:
    if v is None or isinstance(v, bool):
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _is_active(rec: Any) -> bool:
    if not isinstance(rec, Mapping):
        return False
    status = str(rec.get("status") or "").strip().lower()
    return (status in _ACTIVE_STATUSES) or (not status and (_f(rec.get("cer_pct")) is not None or _f(rec.get("per_pct")) is not None))


def _fmt_p(p_val: float | None) -> str:
    if p_val is None or not math.isfinite(p_val):
        return ""
    return "p<0.001" if p_val < 0.001 else (f"p={p_val:.3f}" if p_val < 0.1 else f"p={p_val:.2f}")


def _fmt_mb(mb: float) -> str:
    return f"{mb:.0f}MB" if mb >= 100.0 else f"{mb:.1f}MB"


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
    step = next((s for s in (0.5, 1.0, 2.0, 2.5, 4.0, 5.0, 10.0, 15.0, 20.0, 25.0, 50.0) if s >= raw_step - 1e-9), 50.0)
    ticks, cur = [], 0.0
    while cur <= hi + 1e-6:
        ticks.append(round(cur, 4))
        cur += step
    if ticks and ticks[-1] < hi * 0.85:
        ticks.append(round(hi, 4))
    return ticks


def _log_map(val: float, lo: float, hi: float, x0: float, x1: float) -> float:
    cl = max(lo, min(hi, float(val)))
    return x0 + ((math.log10(cl) - math.log10(lo)) / max(1e-9, math.log10(hi) - math.log10(lo))) * (x1 - x0)


def _lin_map(val: float, lo: float, hi: float, a0: float, a1: float) -> float:
    return a0 if hi <= lo else a0 + max(0.0, min(1.0, (float(val) - lo) / (hi - lo))) * (a1 - a0)


def _txt(x: float, y: float, text: str, *, size: float = 10.0, fill: str = THEME["ink"], weight: int | str | None = None, anchor: str | None = None, family: str = FONT_SANS, opacity: float | None = None, rotate: float | None = None) -> str:
    rot = f' transform="rotate({rotate:g} {x:.1f} {y:.1f})"' if rotate is not None else ""
    anc, wt, op = (f' text-anchor="{anchor}"' if anchor else ""), (f' font-weight="{weight}"' if weight is not None else ""), (f' opacity="{opacity:.2f}"' if opacity is not None else "")
    return f'  <text x="{x:.1f}" y="{y:.1f}"{rot}{anc} font-family="{family}" font-size="{size:g}"{wt}{op} fill="{fill}">{_esc(text)}</text>'


def _rect(x: float, y: float, w: float, h: float, fill: str, *, rx: float = 0.0, stroke: str | None = None, sw: float = 1.0, opacity: float | None = None) -> str:
    rx_s, st, op = (f' rx="{rx:g}"' if rx > 0 else ""), (f' stroke="{stroke}" stroke-width="{sw:g}"' if stroke else ""), (f' opacity="{opacity:.2f}"' if opacity is not None else "")
    return f'  <rect x="{x:.1f}" y="{y:.1f}" width="{max(0.5, float(w)):.1f}" height="{max(0.5, float(h)):.1f}"{rx_s} fill="{fill}"{st}{op}/>'


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, *, w: float = 1.0, dash: str | None = None, opacity: float | None = None) -> str:
    da, op = (f' stroke-dasharray="{dash}"' if dash else ""), (f' opacity="{opacity:.2f}"' if opacity is not None else "")
    return f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w:g}"{da}{op}/>'


def _polyline(pts: Sequence[tuple[float, float]], stroke: str, *, w: float = 2.0, dash: str | None = None, opacity: float | None = None) -> str:
    if len(pts) < 2:
        return ""
    da, op = (f' stroke-dasharray="{dash}"' if dash else ""), (f' opacity="{opacity:.2f}"' if opacity is not None else "")
    return f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{stroke}" stroke-width="{w:g}" stroke-linejoin="round" stroke-linecap="round"{da}{op}/>'


def _polygon(pts: Sequence[tuple[float, float]], fill: str, *, opacity: float | None = None) -> str:
    if len(pts) < 3:
        return ""
    op = f' opacity="{opacity:.2f}"' if opacity is not None else ""
    return f'  <polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="{fill}"{op}/>'


def _circle(cx: float, cy: float, r: float, fill: str, *, stroke: str | None = None, sw: float = 1.0, opacity: float | None = None) -> str:
    st, op = (f' stroke="{stroke}" stroke-width="{sw:g}"' if stroke else ""), (f' opacity="{opacity:.2f}"' if opacity is not None else "")
    return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max(0.5, r):.1f}" fill="{fill}"{st}{op}/>'


def _diamond(cx: float, cy: float, r: float, fill: str, *, stroke: str | None = None, sw: float = 1.0) -> str:
    pts = f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
    return f'  <polygon points="{pts}" fill="{fill}"{f" stroke=\"{stroke}\" stroke-width=\"{sw:g}\"" if stroke else ""}/>'


def _pill(x: float, y: float, w: float, h: float, text: str, *, fg: str, bg: str, border: str, size: float = 8.4, bg_opacity: float = 0.18, dot_color: str | None = None) -> list[str]:
    out = [_rect(x, y, w, h, THEME["subcard"], rx=h / 2.0, opacity=0.96), _rect(x, y, w, h, bg, rx=h / 2.0, opacity=bg_opacity), _rect(x, y, w, h, "none", rx=h / 2.0, stroke=border, sw=0.95, opacity=0.82)]
    tx = x + w / 2.0
    if dot_color:
        out.extend([_circle(x + 11.5, y + h / 2.0, 4.2, dot_color, opacity=0.22), _circle(x + 11.5, y + h / 2.0, 2.3, dot_color)])
        tx += 4.5
    out.append(_txt(tx, y + h * 0.69, text, size=size, fill=fg, weight=700, anchor="middle", family=FONT_MONO))
    return out


def _draw_panel_hdr(lines: list[str], x: float, y: float, w: float, h: float, *, accent: str, title: str, sub: str, badge_w: float, badge_txt: str, b_fg: str, b_bg: str, b_bd: str) -> None:
    lines.extend([
        _rect(x, y, w, h, THEME["panel"], rx=12.0, stroke=THEME["border_mid"], sw=1.1, opacity=0.96),
        _line(x + 12.0, y + 1.0, x + w - 12.0, y + 1.0, "#FFFFFF", w=0.75, opacity=0.09),
        _rect(x + 16.0, y, min(116.0, w * 0.24), 3.0, accent, rx=1.5, opacity=0.96),
        _txt(x + 16.0, y + 23.0, title, size=12.2, weight=800),
        *_pill(x + w - badge_w - 14.0, y + 9.5, badge_w, 19.5, badge_txt, fg=b_fg, bg=b_bg, border=b_bd, size=7.8),
        _txt(x + 16.0, y + 38.5, sub, size=8.2, fill=THEME["muted"], family=FONT_MONO),
    ])


def _omitted_box(lines: list[str], x: float, y: float, w: float, h: float, msg: str) -> None:
    lines.append(_rect(x + 18, y + 54, w - 36, h - 72, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"]))
    lines.append(_txt(x + w / 2.0, y + h / 2.0, msg, size=11.0, fill=THEME["muted"], anchor="middle", family=FONT_MONO))


def _draw_cer_ticks(lines: list[str], x0: float, x1: float, map_y: Any, cer_max: float) -> None:
    for tick in _linear_ticks(cer_max, count=4):
        gy = map_y(tick)
        lines.extend([_line(x0, gy, x1, gy, THEME["grid"], w=0.8, opacity=0.72), _txt(x0 - 6.0, gy + 3.0, f"{tick:.0f}%" if abs(tick - round(tick)) < 1e-6 else f"{tick:.1f}%", size=8.0, fill=THEME["muted"], anchor="end", family=FONT_MONO)])


def _box_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 3.0) -> float:
    return max(0.0, min(a[2] + pad, b[2] + pad) - max(a[0] - pad, b[0] - pad)) * max(0.0, min(a[3] + pad, b[3] + pad) - max(a[1] - pad, b[1] - pad))


def _segments_intersect(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> bool:
    ccw = lambda p, q, r: (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
    d1, d2, d3, d4 = ccw(a, c, d), ccw(b, c, d), ccw(a, b, c), ccw(a, b, d)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _segment_hits_box(a: tuple[float, float], b: tuple[float, float], box: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = box
    return any(_segments_intersect(a, b, e0, e1) for e0, e1 in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))))


def _relax_vertical_positions(targets: list[float], lo: float, hi: float, min_gap: float) -> list[float]:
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
                pos[k - 1], pos[k] = mid - 0.5 * eff_gap, mid + 0.5 * eff_gap
        pos[0] = max(pos[0], lo)
        for k in range(1, n):
            pos[k] = max(pos[k], pos[k - 1] + eff_gap)
        pos[-1] = min(pos[-1], hi)
        for k in range(n - 2, -1, -1):
            pos[k] = min(pos[k], pos[k + 1] - eff_gap)
    out = [0.0] * n
    for rank, orig in enumerate(order):
        out[orig] = pos[rank]
    return out


def _compute_2d_pareto_indices(points: list[tuple[float, float]]) -> list[int]:
    opt = [i for i, (xi, yi) in enumerate(points) if not any(i != j and xj <= xi and yj <= yi and (xj < xi or yj < yi) for j, (xj, yj) in enumerate(points))]
    return sorted(opt, key=lambda idx: (points[idx][0], points[idx][1]))


def _render_panel_a_asr(lines: list[str], payload: Mapping[str, Any], x: float, y: float, w: float, h: float) -> dict[str, Any]:
    splits = ((payload.get("tasks") or {}).get("asr") or {}).get("splits") or {}
    pri_key = "subakko_bd_test" if "subakko_bd_test" in splits else next(iter(splits), "")
    sec_key = "fleurs_bn_test" if ("fleurs_bn_test" in splits and pri_key != "fleurs_bn_test") else ""
    pri_split, sec_split = splits.get(pri_key) or {}, splits.get(sec_key) or {} if sec_key else {}
    pri_models, sec_models = pri_split.get("models") or {}, sec_split.get("models") or {}
    badge = "SUBAK.KO + FLEURS-bn" if (pri_key == "subakko_bd_test" and sec_key == "fleurs_bn_test") else _clean(pri_key or "ASR SPLIT").upper()
    _draw_panel_hdr(lines, x, y, w, h, accent=THEME["ear_hi"], title="A. ASR Edge Pareto Frontier: Size (MB) vs CER (%)", sub="Log10 footprint (MB) vs CER % (lower-left ideal); solid=SUBAK.KO, hollow=FLEURS-bn, step=Pareto frontier", badge_w=152.0, badge_txt=badge, b_fg=THEME["ear_soft"], b_bg=THEME["ear"], b_bd=THEME["ear_hi"])

    rows = []
    for mid, label, color, is_sh in _ASR_MODEL_SPECS:
        rec = pri_models.get(mid)
        if not _is_active(rec):
            continue
        disk_mb, cer = _f(rec.get("disk_mb")), _f(rec.get("cer_pct"))
        if disk_mb is None or cer is None or disk_mb <= 0:
            continue
        sec_rec = sec_models.get(mid)
        paired = rec.get("paired_vs_shobdo_beam8")
        rows.append({
            "id": mid, "label": label, "color": color, "is_shobdo": is_sh, "disk_mb": disk_mb, "cer": cer,
            "sec_cer": _f(sec_rec.get("cer_pct")) if _is_active(sec_rec) else None, "rtf": _f(rec.get("cpu_1t_rtf")),
            "speedup": _f(rec.get("cpu_speedup_vs_shobdo")), "p_cer": _f(((paired or {}).get("cer") or {}).get("p_value")) if isinstance(paired, Mapping) else None,
            "is_streaming": bool(rec.get("is_streaming", False)), "dominated": bool(rec.get("pareto_dominated_by_shobdo", False)),
        })
    if not rows:
        _omitted_box(lines, x, y, w, h, "ASR benchmark task omitted in this payload")
        return {"dom_count": 0, "base_count": 0, "min_p": None, "n": 0, "shobdo_mb": None}

    ax0, ax1, ay0, ay1 = x + 52.0, x + w - 18.0, y + 52.0, y + h - 50.0
    mb_lo, mb_hi = min(10.0, min(r["disk_mb"] for r in rows) * 0.55), max(2400.0, max(r["disk_mb"] for r in rows) * 1.48)
    cer_max = _nice_ceil(max([r["cer"] for r in rows] + [r["sec_cer"] for r in rows if r["sec_cer"] is not None]) * 1.42, min_top=14.0)
    map_x, map_y = (lambda mb: _log_map(mb, mb_lo, mb_hi, ax0, ax1)), (lambda cer: ay1 - _lin_map(cer, 0.0, cer_max, 0.0, ay1 - ay0))
    x_cap = map_x(30.0)
    lines.extend([_rect(ax0, ay0, ax1 - ax0, ay1 - ay0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9), _rect(ax0 + 1.0, ay0 + 1.0, max(2.0, x_cap - ax0 - 1.0), ay1 - ay0 - 2.0, "url(#spEdgeZone)", rx=7.0)])
    _draw_cer_ticks(lines, ax0, ax1, map_y, cer_max)
    for mb_t, mb_lbl in ((10.0, "10"), (30.0, "30 MB"), (100.0, "100"), (300.0, "300"), (1000.0, "1 GB"), (2000.0, "2 GB")):
        if mb_lo * 0.95 <= mb_t <= mb_hi * 1.05:
            gx, is_cap = map_x(mb_t), abs(mb_t - 30.0) < 0.05
            if not is_cap:
                lines.append(_line(gx, ay0, gx, ay1, THEME["grid"], w=0.8, opacity=0.65))
            lines.append(_txt(gx, ay1 + 13.5, mb_lbl, size=8.1, fill=THEME["sense_hi"] if is_cap else THEME["muted"], weight=700 if is_cap else None, anchor="middle", family=FONT_MONO))
    edge_box = (ax0 + 6.0, ay0 + 6.0, ax0 + 114.0, ay0 + 23.0)
    lines.extend([
        _line(x_cap, ay0, x_cap, ay1, THEME["sense"], w=4.5, opacity=0.14), _line(x_cap, ay0, x_cap, ay1, THEME["sense_hi"], w=1.5, dash="5,3.5", opacity=0.92),
        *_pill(edge_box[0], edge_box[1], 108.0, 17.0, "EDGE CAP <30MB", fg=THEME["sense_soft"], bg=THEME["sense"], border=THEME["sense_hi"], size=7.3, bg_opacity=0.22),
        _txt((ax0 + ax1) / 2.0, ay1 + 26.5, "On-Disk Model Footprint (MB, Log10 Scale)", size=8.4, fill=THEME["silver"], weight=600, anchor="middle"),
        _txt(x + 14.5, (ay0 + ay1) / 2.0, "ASR CER % (lower better)", size=8.4, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90),
    ])

    px_map = {}
    for idx, r in enumerate(rows):
        same = [j for j, o in enumerate(rows) if abs(o["disk_mb"] - r["disk_mb"]) / max(r["disk_mb"], 1.0) < 0.015]
        px_map[r["id"]] = map_x(r["disk_mb"]) + ((same.index(idx) - 0.5 * (len(same) - 1)) * 7.0 if len(same) > 1 else 0.0)
    pareto_idxs = _compute_2d_pareto_indices([(r["disk_mb"], r["cer"]) for r in rows])
    if pareto_idxs:
        r0 = rows[pareto_idxs[0]]
        fx0, prev_y = px_map[r0["id"]], map_y(r0["cer"])
        step_pts = [(fx0, max(ay0 + 26.0, prev_y - 18.0)), (fx0, prev_y)]
        for pi in pareto_idxs[1:]:
            nx, ny = px_map[rows[pi]["id"]], map_y(rows[pi]["cer"])
            step_pts.extend([(nx, prev_y), (nx, ny)])
            prev_y = ny
        step_pts.append((ax1 - 6.0, prev_y))
        lines.extend([_polyline(step_pts, THEME["cyan_hi"], w=4.5, opacity=0.14), _polyline(step_pts, THEME["cyan_hi"], w=1.75, dash="5,3", opacity=0.92)])

    marker_boxes, dumbbell_segs = [edge_box], []
    for r in rows:
        px, py = px_map[r["id"]], map_y(r["cer"])
        marker_boxes.append((px - 7.5, py - 7.5, px + 7.5, py + 7.5))
        if r["sec_cer"] is not None:
            sy = map_y(r["sec_cer"])
            marker_boxes.append((px - 6.0, sy - 6.0, px + 6.0, sy + 6.0))
            if abs(py - sy) > 4.0:
                dumbbell_segs.append(((px, py), (px, sy)))
            lines.extend([_line(px, py, px, sy, r["color"], w=1.2, dash="2,2", opacity=0.70), _diamond(px, sy, 4.0, THEME["subcard"], stroke=r["color"], sw=1.45)])
        lines.extend([_circle(px, py, 10.5 if r["is_shobdo"] else 7.2, r["color"], opacity=0.22 if r["is_shobdo"] else 0.16), _circle(px, py, 5.8 if r["is_shobdo"] else 4.4, r["color"], stroke=THEME["bg0"], sw=1.4 if r["is_shobdo"] else 1.15)])

    placed_boxes, placed_leaders, callout_draw = [], [], []
    pref_offsets = {
        "shobdo_ear_v14_beam8": [(118.0, -48.0), (118.0, -64.0), (112.0, -34.0), (96.0, -76.0)],
        "whisper_tiny": [(-86.0, -48.0), (-72.0, -48.0), (-42.0, -46.0), (-96.0, -24.0)],
        "whisper_base": [(26.0, -82.0), (42.0, -80.0), (54.0, -72.0), (-96.0, -34.0)],
        "whisper_small": [(16.0, -56.0), (24.0, -62.0), (-96.0, 26.0), (-112.0, 12.0)],
        "bangla_asr": [(-106.0, -18.0), (-118.0, -24.0), (-124.0, -10.0), (-118.0, -34.0)],
        "whisper_large_v3_turbo": [(-48.0, -42.0), (-58.0, -50.0), (-36.0, -56.0), (-116.0, -18.0)],
    }
    ring = [(0.0, -38.0), (94.0, -32.0), (-94.0, -32.0), (94.0, 26.0), (-94.0, 26.0), (0.0, 34.0), (118.0, -52.0), (-118.0, -52.0), (118.0, 42.0), (-118.0, 42.0), (-136.0, -16.0), (136.0, -16.0), (-136.0, 14.0), (136.0, 14.0)]
    grid_cands = [(gxf, gyf) for gxf in (0.24, 0.44, 0.64, 0.82) for gyf in (0.14, 0.34, 0.56, 0.78)]
    pareto_y_floor = map_y(min(r["cer"] for r in rows))

    for r in rows:
        px, py = px_map[r["id"]], map_y(r["cer"])
        if r["is_shobdo"]:
            rt_x = (1.0 / r["rtf"]) if (r["rtf"] and r["rtf"] > 0) else 0.0
            l1 = f"{r['label']} ({_fmt_mb(r['disk_mb'])}, {'Stream' if r['is_streaming'] else 'Batch'})"
            flr_note = f" | FLR {r['sec_cer']:.2f}%" if r["sec_cer"] is not None else ""
            l2 = f"CER {r['cer']:.2f}%{flr_note} | {rt_x:.0f}x RT"
        else:
            l1 = f"{r['label']} ({_fmt_mb(r['disk_mb'])})"
            spd_s = f"{r['speedup']:.1f}x slow" if (r["speedup"] and r["speedup"] > 1.05) else (f"RTF {r['rtf']:.2f}" if r["rtf"] is not None else "")
            l2 = " | ".join(b for b in (f"CER {r['cer']:.2f}%", spd_s, _fmt_p(r["p_cer"])) if b)
        bw, bh = max(124.0, min(184.0, max(len(l1) * 5.0, len(l2) * 4.5) + 14.0)), 26.5
        cands = list(pref_offsets.get(r["id"], [])) + ring + [(ax0 + gxf * (ax1 - ax0) - px, ay0 + gyf * (ay1 - ay0) - py) for gxf, gyf in grid_cands]
        best_box, best_leader, best_cost = (ax0 + 4.0, ay0 + 26.0, ax0 + 4.0 + bw, ay0 + 26.0 + bh), ((px, py), (ax0 + 4.0, ay0 + 26.0)), 1e18
        for dx, dy in cands:
            bx0, by0 = max(ax0 + 4.0, min(ax1 - 4.0 - bw, (px + dx) - bw / 2.0)), max(ay0 + 4.0, min(ay1 - 4.0 - bh, (py + dy) - bh / 2.0))
            cbox = (bx0, by0, bx0 + bw, by0 + bh)
            cseg = ((px, py), (max(bx0 + 6.0, min(bx0 + bw - 6.0, px)), (by0 + bh) if py > by0 + bh else (by0 if py < by0 else by0 + bh / 2.0)))
            pbox = (cbox[0] - 2.0, cbox[1] - 2.0, cbox[2] + 2.0, cbox[3] + 2.0)
            ov_l, ov_m = sum(_box_overlap_area(cbox, pb, 5.0) for pb in placed_boxes), sum(_box_overlap_area(cbox, mb, 4.0) for mb in marker_boxes)
            cr_l = sum(1 for seg in placed_leaders if _segments_intersect(cseg[0], cseg[1], seg[0], seg[1]))
            cr_d = sum(1 for dseg in dumbbell_segs if abs(dseg[0][0] - px) > 1.0 and (_segments_intersect(cseg[0], cseg[1], dseg[0], dseg[1]) or _segment_hits_box(dseg[0], dseg[1], pbox)))
            h_pb = sum(1 for pb in placed_boxes if _segment_hits_box(cseg[0], cseg[1], (pb[0] - 2.0, pb[1] - 2.0, pb[2] + 2.0, pb[3] + 2.0)))
            h_old = sum(1 for seg in placed_leaders if _segment_hits_box(seg[0], seg[1], pbox))
            h_cap = 1 if (cbox[0] < x_cap + 3.0 < cbox[2]) else 0
            h_par = 1 if (cbox[3] > pareto_y_floor - 4.0 and cbox[2] > px_map.get("shobdo_ear_v14_beam8", ax0)) else 0
            dist = math.hypot((bx0 + bw / 2.0) - px, (by0 + bh / 2.0) - py)
            cost = ov_l * 6000.0 + ov_m * 1600.0 + cr_l * 14000.0 + cr_d * 9000.0 + (h_pb + h_old) * 14000.0 + h_cap * 1800.0 + h_par * 1400.0 + dist * 4.0
            if cost < best_cost:
                best_cost, best_box, best_leader = cost, cbox, cseg
                if ov_l == 0.0 and ov_m == 0.0 and cr_l == cr_d == h_pb == h_old == h_cap == h_par == 0 and dist < 135.0:
                    break
        placed_boxes.append(best_box)
        placed_leaders.append(best_leader)
        callout_draw.append((r, best_box, best_leader, l1, l2))

    for r, _, seg, _, _ in callout_draw:
        lines.append(_line(seg[0][0], seg[0][1], seg[1][0], seg[1][1], r["color"], w=0.85, opacity=0.72))
    for r, (bx0, by0, bx1, by1), _, l1, l2 in callout_draw:
        lines.extend([_rect(bx0, by0, bx1 - bx0, by1 - by0, THEME["bg1"], rx=5.0, stroke=r["color"] if r["is_shobdo"] else THEME["border_hi"], sw=1.1 if r["is_shobdo"] else 0.8, opacity=0.95), _txt(bx0 + 6.0, by0 + 11.0, l1, size=7.6, fill=THEME["ear_soft"] if r["is_shobdo"] else THEME["ink"], weight=700), _txt(bx0 + 6.0, by0 + 21.6, l2, size=6.9, fill=r["color"] if r["is_shobdo"] else THEME["silver"], family=FONT_MONO)])

    leg_y = y + h - 10.5
    lines.extend([
        _circle(x + 22.0, leg_y - 3.0, 4.0, THEME["ear_hi"]), _txt(x + 30.0, leg_y, "SUBAK.KO (solid)", size=7.6, fill=THEME["silver"], family=FONT_MONO),
        _diamond(x + 150.0, leg_y - 3.0, 3.8, THEME["subcard"], stroke=THEME["cyan_hi"], sw=1.3), _txt(x + 158.0, leg_y, "FLEURS-bn (hollow)", size=7.6, fill=THEME["silver"], family=FONT_MONO),
        _line(x + 292.0, leg_y - 3.0, x + 312.0, leg_y - 3.0, THEME["cyan_hi"], w=1.7, dash="4,2.5"), _txt(x + 318.0, leg_y, "2D Pareto Step", size=7.6, fill=THEME["cyan_soft"], family=FONT_MONO),
        _line(x + 432.0, leg_y - 3.0, x + 450.0, leg_y - 3.0, THEME["sense_hi"], w=1.5, dash="3,2"), _txt(x + 456.0, leg_y, "30 MB Edge Cap", size=7.6, fill=THEME["sense_soft"], family=FONT_MONO),
    ])
    bases, p_vals, sh_r = [r for r in rows if not r["is_shobdo"]], [r["p_cer"] for r in rows if not r["is_shobdo"] and r["p_cer"] is not None], next((r for r in rows if r["is_shobdo"]), None)
    return {"dom_count": sum(1 for r in bases if r["dominated"]), "base_count": len(bases), "min_p": min(p_vals) if p_vals else None, "n": _i(pri_split.get("n"), 0), "shobdo_mb": sh_r["disk_mb"] if sh_r else None}


def _render_panel_b_snr(lines: list[str], payload: Mapping[str, Any], x: float, y: float, w: float, h: float) -> dict[str, Any]:
    snr = (payload.get("tasks") or {}).get("snr") or {}
    snr_models = snr.get("models") or {}
    snr_split = str(snr.get("split") or "subakko_bd_test").replace("_bd_test", "").upper()
    _draw_panel_hdr(lines, x, y, w, h, accent=THEME["cyan_hi"], title="B. Pink-Noise SNR Robustness Sweep (CER %)", sub="CER trajectory from Clean speech to 0 dB pink noise (lower is more noise-resilient)", badge_w=140.0, badge_txt=f"{snr_split} | {str(snr.get('noise_type') or 'pink').upper()} N={_i(snr.get('n'), 0)}", b_fg=THEME["cyan_soft"], b_bg=THEME["cyan"], b_bd=THEME["cyan_hi"])

    level_keys = [("clean", "Clean") if str(lv).lower() == "clean" else (f"{_i(lv, 0)}db", f"{_i(lv, 0)} dB") for lv in (snr.get("snr_levels") or ["clean", 20, 10, 5, 0])]
    series = []
    for mid, label, color, sw, is_sh in (("shobdo_ear_v14_beam8", "Shobdo Ear v1.4", THEME["ear_hi"], 2.6, True), ("whisper_base", "Whisper-base", THEME["cyan_hi"], 2.0, False), ("whisper_tiny", "Whisper-tiny", THEME["rose_hi"], 2.0, False)):
        mobj = snr_models.get(mid)
        if not isinstance(mobj, Mapping):
            continue
        lvls = mobj.get("levels") or {}
        pts = [(li, c) for li, (lk, _) in enumerate(level_keys) if _is_active(lvls.get(lk)) and (c := _f(lvls[lk].get("cer_pct"))) is not None]
        if pts:
            deg_pp = _f(mobj.get("cer_degradation_clean_to_0db_pp"))
            series.append({"label": label, "color": color, "sw": sw, "is_shobdo": is_sh, "pts": pts, "deg_pp": (pts[-1][1] - pts[0][1]) if (deg_pp is None and len(pts) >= 2) else deg_pp, "cer_0db": pts[-1][1]})
    if not series:
        _omitted_box(lines, x, y, w, h, "SNR noise sweep omitted in this payload")
        return {"shobdo_0db_cer": None, "shobdo_deg_pp": None, "min_p": None}

    bx0, bx1, by0, by1 = x + 52.0, x + w - 20.0, y + 54.0, y + h - 66.0
    cer_max = _nice_ceil(max(c for s in series for _, c in s["pts"]) * 1.24, min_top=12.0)
    n_lvls = max(1, len(level_keys))
    x_pos = [bx0 + 34.0 + (i / max(1, n_lvls - 1)) * (bx1 - bx0 - 68.0) for i in range(n_lvls)]
    map_y = lambda cer: by1 - _lin_map(cer, 0.0, cer_max, 0.0, by1 - by0)
    lines.append(_rect(bx0, by0, bx1 - bx0, by1 - by0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))
    if n_lvls >= 2:
        xhn = 0.5 * (x_pos[-2] + x_pos[-1])
        lines.append(_rect(xhn, by0 + 1.0, bx1 - xhn - 1.0, by1 - by0 - 2.0, "url(#spNoiseZone)", rx=6.0))
    _draw_cer_ticks(lines, bx0, bx1, map_y, cer_max)
    for i, (_, lbl) in enumerate(level_keys):
        gx, is_z = x_pos[i], i == n_lvls - 1
        lines.extend([_line(gx, by0, gx, by1, THEME["rose"] if is_z else THEME["grid"], w=0.9, dash="3,3" if is_z else None, opacity=0.65), _txt(gx, by1 + 14.0, lbl, size=8.3, fill=THEME["rose_soft"] if is_z else THEME["silver"], weight=700 if is_z or i == 0 else 500, anchor="middle", family=FONT_MONO)])
    lines.extend([_txt(x + 14.5, (by0 + by1) / 2.0, "ASR CER % (lower better)", size=8.4, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90), _txt((bx0 + bx1) / 2.0, by1 + 27.5, "Signal-to-Noise Ratio (Pink Noise Sweep)", size=8.3, fill=THEME["silver"], weight=600, anchor="middle")])

    for s in series:
        xy = [(x_pos[idx], map_y(cer)) for idx, cer in s["pts"]]
        if s["is_shobdo"] and len(xy) >= 2:
            lines.append(_polygon([*xy, (xy[-1][0], by1), (xy[0][0], by1)], "url(#spEarArea)", opacity=0.85))
    for s in series:
        xy = [(x_pos[idx], map_y(cer)) for idx, cer in s["pts"]]
        if s["is_shobdo"]:
            lines.append(_polyline(xy, s["color"], w=5.8, opacity=0.16))
        lines.extend([_polyline(xy, s["color"], w=s["sw"], opacity=0.96), *(_circle(px, py, 4.6 if s["is_shobdo"] else 3.8, s["color"], stroke=THEME["bg0"], sw=1.2) for px, py in xy)])

    for l_idx in range(n_lvls):
        items = [(map_y(m) - 13.5, f"{m:.1f}%", s["color"], s["is_shobdo"]) for s in series if (m := next((c for idx, c in s["pts"] if idx == l_idx), None)) is not None]
        if items:
            for (_, vtxt, col, is_sh), ny in zip(items, _relax_vertical_positions([it[0] for it in items], by0 + 10.5, by1 - 9.0, 16.5)):
                lines.extend([_rect(x_pos[l_idx] - 17.0, ny - 6.75, 34.0, 13.5, THEME["bg0"], rx=4.0, stroke=col, sw=0.9 if is_sh else 0.7, opacity=0.92), _txt(x_pos[l_idx], ny + 2.8, vtxt, size=7.3, fill=THEME["ear_soft"] if is_sh else col, weight=700 if is_sh else 600, anchor="middle", family=FONT_MONO)])

    leg_y, col_w = y + h - 12.0, (w - 32.0) / max(1, len(series))
    for i, s in enumerate(series):
        lx = x + 18.0 + i * col_w
        deg_s = f" ({s['deg_pp']:+.1f}pp)" if s["deg_pp"] is not None else ""
        lines.extend([_line(lx, leg_y - 3.2, lx + 14.0, leg_y - 3.2, s["color"], w=2.4), _circle(lx + 7.0, leg_y - 3.2, 2.8, s["color"]), _txt(lx + 19.0, leg_y, f"{s['label']}{deg_s}", size=7.6, fill=THEME["ink"] if s["is_shobdo"] else THEME["silver"], weight=700 if s["is_shobdo"] else 500, family=FONT_MONO)])

    snr_ps = [p for mid, mobj in snr_models.items() if mid != "shobdo_ear_v14_beam8" and isinstance(mobj, Mapping) for lr in (mobj.get("levels") or {}).values() if isinstance(lr, Mapping) and (p := _f(((lr.get("paired_vs_shobdo_beam8") or {}).get("cer") or {}).get("p_value"))) is not None]
    sh_s = next((s for s in series if s["is_shobdo"]), None)
    return {"shobdo_0db_cer": sh_s["cer_0db"] if sh_s else None, "shobdo_deg_pp": sh_s["deg_pp"] if sh_s else None, "min_p": min(snr_ps) if snr_ps else None}


def _render_panel_c_ocr(lines: list[str], payload: Mapping[str, Any], x: float, y: float, w: float, h: float) -> dict[str, Any]:
    ocr = (payload.get("tasks") or {}).get("ocr") or {}
    splits = ocr.get("splits") or {}
    active_splits = [(sk, sl, splits[sk]) for sk, sl in (("printed_multifont", "Printed Multi-Font"), ("wild_camera_printed", "Wild Camera"), ("bn_htrd_handwritten", "Handwritten BN-HTRd")) if isinstance(splits.get(sk), Mapping)]
    if not active_splits:
        active_splits = [(sk, sk.replace("_", " ").title(), so) for sk, so in splits.items() if isinstance(so, Mapping)]
    read_rev = str(ocr.get("read_revision") or (active_splits[0][2].get("read_revision") if active_splits else None) or "v2.1")
    model_defs = (("shobdo_read_v21_int8", f"Shobdo Read {read_rev}", "url(#spBarRead)", THEME["read_hi"], True), ("tesseract_5_ben", "Tesseract 5 ben", "url(#spBarEar)", THEME["ear_hi"], False), ("easyocr_bn", "EasyOCR bn", "url(#spBarViolet)", THEME["violet_hi"], False))
    active_models = [md for md in model_defs if any(_is_active((so.get("models") or {}).get(md[0])) for _, _, so in active_splits)]
    skipped = [md[1] for md in model_defs if md not in active_models]
    read_mb = next((_f(((so.get("models") or {}).get("shobdo_read_v21_int8") or {}).get("disk_mb")) for _, _, so in active_splits if _is_active((so.get("models") or {}).get("shobdo_read_v21_int8"))), None)
    tess_sp = next((_f(((so.get("models") or {}).get("tesseract_5_ben") or {}).get("cpu_speedup_vs_shobdo")) for _, _, so in active_splits if _is_active((so.get("models") or {}).get("tesseract_5_ben"))), None)

    _draw_panel_hdr(lines, x, y, w, h, accent=THEME["read_hi"], title="C. OCR Head-to-Head Across 3 Bengali Domains (CER %)", sub="Grouped CER % across Printed, Wild Camera & Handwritten BN-HTRd (lower better; 1T CPU speedup & paired p)", badge_w=142.0, badge_txt=f"READ {read_rev}: {read_mb:.2f} MB" if read_mb is not None else "OCR HEAD-TO-HEAD", b_fg=THEME["read_soft"], b_bg=THEME["read"], b_bd=THEME["read_hi"])
    if not active_splits or not active_models:
        _omitted_box(lines, x, y, w, h, "OCR benchmark task omitted in this payload")
        return {"read_mb": None, "tess_speedup": None, "min_p": None}

    cx0, cx1, cy0, cy1 = x + 52.0, x + w - 18.0, y + 52.0, y + h - 74.0
    all_cers, ocr_ps = [], []
    for _, _, so in active_splits:
        mm = so.get("models") or {}
        for mid, *_ in active_models:
            rec = mm.get(mid)
            if _is_active(rec):
                if (c := _f(rec.get("cer_pct"))) is not None:
                    all_cers.append(c)
                if (p := _f(((rec.get("paired_vs_shobdo_read") or {}).get("cer") or {}).get("p_value"))) is not None:
                    ocr_ps.append(p)
    cer_max = _nice_ceil(max(all_cers or [10.0]) * 1.28, min_top=10.0)
    map_y = lambda cer: cy1 - _lin_map(cer, 0.0, cer_max, 0.0, cy1 - cy0)
    lines.append(_rect(cx0, cy0, cx1 - cx0, cy1 - cy0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))
    _draw_cer_ticks(lines, cx0, cx1, map_y, cer_max)
    lines.append(_txt(x + 14.5, (cy0 + cy1) / 2.0, "OCR CER % (lower better)", size=8.4, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90))

    group_w, bar_gap = (cx1 - cx0) / max(1, len(active_splits)), 8.0
    bar_w = min(44.0, (group_w - 44.0 - (len(active_models) - 1) * bar_gap) / max(1, len(active_models)))
    for g_idx, (_, slbl, so) in enumerate(active_splits):
        gx_c = cx0 + (g_idx + 0.5) * group_w
        if g_idx > 0:
            lines.append(_line(cx0 + g_idx * group_w, cy0 + 8.0, cx0 + g_idx * group_w, cy1 - 4.0, THEME["grid"], w=0.8, dash="3,3", opacity=0.55))
        start_x, mm = gx_c - (len(active_models) * bar_w + (len(active_models) - 1) * bar_gap) / 2.0, so.get("models") or {}
        for b_idx, (mid, _, grad, col, is_sh) in enumerate(active_models):
            rec, bx = mm.get(mid), start_x + b_idx * (bar_w + bar_gap)
            if not _is_active(rec):
                lines.append(_txt(bx + bar_w / 2.0, cy1 - 6.0, "SKIP", size=7.0, fill=THEME["dim"], anchor="middle", family=FONT_MONO))
                continue
            cer = _f(rec.get("cer_pct"), 0.0) or 0.0
            bh = max(3.0, cy1 - map_y(cer))
            lines.extend([_rect(bx, cy1 - bh, bar_w, bh, grad, rx=3.5, stroke=THEME["read_soft"] if is_sh else None, sw=0.75 if is_sh else 0.0), _txt(bx + bar_w / 2.0, cy1 - bh - 4.5, f"{cer:.2f}%" if cer < 10.0 else f"{cer:.1f}%", size=7.7, fill=THEME["ink"] if is_sh else col, weight=700, anchor="middle", family=FONT_MONO)])
        lines.append(_txt(gx_c, cy1 + 14.5, slbl, size=8.6, weight=700, anchor="middle"))
        comp_id = "tesseract_5_ben" if _is_active(mm.get("tesseract_5_ben")) else ("easyocr_bn" if _is_active(mm.get("easyocr_bn")) else "")
        if comp_id:
            crec = mm[comp_id]
            spd, pv = _f(crec.get("cpu_speedup_vs_shobdo")), _f(((crec.get("paired_vs_shobdo_read") or {}).get("cer") or {}).get("p_value"))
            bits = [f"vs {'Tess' if comp_id == 'tesseract_5_ben' else 'EasyOCR'}:", *( [f"{spd:.1f}x fast"] if spd is not None and spd > 0 else [] ), *( [_fmt_p(pv)] if _fmt_p(pv) else [] )]
            lines.append(_txt(gx_c, cy1 + 27.5, " ".join(bits), size=7.4, fill=THEME["sense_soft"], weight=600, anchor="middle", family=FONT_MONO))

    leg_y, cur_x, first_models = y + h - 12.5, x + 18.0, (active_splits[0][2].get("models") or {})
    for mid, mlbl, _, col, is_sh in active_models:
        rec = first_models.get(mid) or {}
        d_mb, ms_l = _f(rec.get("disk_mb")), _f(rec.get("cpu_1t_ms_per_line"))
        parts = [*([f"{d_mb:.1f}MB" if d_mb < 20.0 else f"{d_mb:.0f}MB"] if d_mb is not None else []), *([f"{ms_l:.0f}ms/L"] if ms_l is not None else [])]
        tag = f"{mlbl}{f' ({', '.join(parts)})' if parts else ''}"
        lines.extend([_rect(cur_x, leg_y - 7.5, 9.0, 8.0, col, rx=2.0), _txt(cur_x + 13.0, leg_y, tag, size=7.5, fill=THEME["ink"] if is_sh else THEME["silver"], weight=700 if is_sh else 500, family=FONT_MONO)])
        cur_x += 32.0 + len(tag) * 4.75
    if skipped:
        lines.append(_txt(x + w - 18.0, leg_y, f"{', '.join(skipped)}: skipped", size=7.4, fill=THEME["dim"], anchor="end", family=FONT_MONO))
    return {"read_mb": read_mb, "read_rev": read_rev, "tess_speedup": tess_sp, "min_p": min(ocr_ps) if ocr_ps else None}


def _render_panel_d_tts(lines: list[str], payload: Mapping[str, Any], x: float, y: float, w: float, h: float) -> dict[str, Any]:
    models = ((payload.get("tasks") or {}).get("tts") or {}).get("models") or {}
    rows = []
    for mid, label, per_g, rt_g, col, is_sh in (("shobdo_voice_v2_pro_int8", "Voice v2 Pro", "url(#spBarSense)", "url(#spBarCyan)", THEME["sense_hi"], True), ("shobdo_voice_v2_lite_int8", "Voice v2 Lite", "url(#spBarRead)", "url(#spBarCyan)", THEME["read_hi"], True), ("mms_tts_ben", "Meta MMS-TTS", "url(#spBarRose)", "url(#spBarSlate)", THEME["rose_hi"], False)):
        rec = models.get(mid)
        if not _is_active(rec) or (per := _f(rec.get("per_pct")) if _f(rec.get("per_pct")) is not None else _f(rec.get("cer_pct"))) is None:
            continue
        rtf, sp_rt = _f(rec.get("cpu_1t_rtf")), _f(rec.get("cpu_1t_speed_x_rt"))
        if sp_rt is None and rtf is not None and rtf > 0:
            sp_rt = 1.0 / rtf
        paired = rec.get("paired_vs_shobdo_pro")
        rows.append({"id": mid, "label": label, "per_grad": per_g, "rt_grad": rt_g, "color": col, "is_shobdo": is_sh, "per": per, "speed_rt": sp_rt or 0.0, "disk_mb": _f(rec.get("disk_mb"), 0.0) or 0.0, "sr_khz": _i(rec.get("sample_rate_hz"), 24000) // 1000, "size_ratio": _f(rec.get("size_ratio_vs_shobdo")), "cpu_speedup": _f(rec.get("cpu_speedup_vs_shobdo")), "p_per": _f(((paired or {}).get("per") or {}).get("p_value")) if isinstance(paired, Mapping) else None})

    pro_r, mms_r = next((r for r in rows if r["id"] == "shobdo_voice_v2_pro_int8"), None), next((r for r in rows if r["id"] == "mms_tts_ben"), None)
    size_ratio = (mms_r["size_ratio"] or (mms_r["disk_mb"] / pro_r["disk_mb"])) if (mms_r and pro_r and pro_r["disk_mb"] > 0) else None
    speed_ratio = (mms_r["cpu_speedup"] or (pro_r["speed_rt"] / mms_r["speed_rt"])) if (mms_r and pro_r and mms_r["speed_rt"] > 0) else None
    _draw_panel_hdr(lines, x, y, w, h, accent=THEME["voice_hi"], title="D. TTS Head-to-Head: BanglaASR PER & 1T Speed", sub="Side-by-side intelligibility (BanglaASR PER %, lower better) & 1T CPU RT speedup (higher better)", badge_w=146.0, badge_txt=f"{size_ratio:.1f}x SMALLER vs MMS" if size_ratio is not None else "TTS HEAD-TO-HEAD", b_fg=THEME["rose_soft"], b_bg=THEME["rose"], b_bd=THEME["rose_hi"])
    if not rows:
        _omitted_box(lines, x, y, w, h, "TTS benchmark task omitted in this payload")
        return {"pro_per": None, "size_ratio": None, "min_p": None}

    tx0, ty0, tw, th, col_lbl_x, per_x0, per_w, rt_x0, rt_w, hdr_y = x + 16.0, y + 50.0, w - 32.0, 182.0, x + 28.0, x + 152.0, 148.0, x + 360.0, 126.0, y + 68.0
    lines.extend([
        _rect(tx0, ty0, tw, th, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9),
        _txt(col_lbl_x, hdr_y, "MODEL & SIZE", size=7.6, fill=THEME["muted"], weight=700, family=FONT_MONO),
        _txt(per_x0, hdr_y, "BANGLAASR PER % (LOWER)", size=7.6, fill=THEME["sense_soft"], weight=700, family=FONT_MONO),
        _txt(rt_x0, hdr_y, "1T CPU SPEED (HIGHER)", size=7.6, fill=THEME["cyan_soft"], weight=700, family=FONT_MONO),
        _line(tx0 + 10.0, hdr_y + 7.0, tx0 + tw - 10.0, hdr_y + 7.0, THEME["border_mid"], w=0.85),
    ])
    max_per, max_rt = _nice_ceil(max(r["per"] for r in rows) * 1.15, min_top=10.0), _nice_ceil(max([r["speed_rt"] for r in rows] + [20.0]) * 1.12, min_top=20.0)
    for idx, r in enumerate(rows):
        ry = ty0 + 36.0 + idx * 46.0
        if idx > 0:
            lines.append(_line(tx0 + 10.0, ry - 6.0, tx0 + tw - 10.0, ry - 6.0, THEME["grid"], w=0.75, opacity=0.75))
        lines.extend([
            _txt(col_lbl_x, ry + 13.0, r["label"], size=9.2, fill=THEME["ink"] if r["is_shobdo"] else THEME["silver"], weight=700),
            _txt(col_lbl_x, ry + 26.5, f"{r['disk_mb']:.2f} MB | {r['sr_khz']}kHz" if r["disk_mb"] < 50.0 else f"{r['disk_mb']:.0f} MB | {r['sr_khz']}kHz", size=7.4, fill=r["color"] if r["is_shobdo"] else THEME["muted"], family=FONT_MONO),
            _rect(per_x0, ry + 6.0, per_w, 16.0, THEME["track"], rx=4.0), _rect(per_x0, ry + 6.0, max(5.0, (r["per"] / max_per) * per_w), 16.0, r["per_grad"], rx=4.0),
            _txt(per_x0 + per_w + 6.0, ry + 17.5, f"{r['per']:.2f}%", size=8.4, fill=THEME["ink"] if r["is_shobdo"] else THEME["rose_soft"], weight=700, family=FONT_MONO),
            _rect(rt_x0, ry + 6.0, rt_w, 16.0, THEME["track"], rx=4.0), _rect(rt_x0, ry + 6.0, max(5.0, (r["speed_rt"] / max_rt) * rt_w), 16.0, r["rt_grad"], rx=4.0),
            _txt(rt_x0 + rt_w + 6.0, ry + 17.5, f"{r['speed_rt']:.1f}x", size=8.4, fill=THEME["cyan_soft"] if r["is_shobdo"] else THEME["silver"], weight=700, family=FONT_MONO),
        ])
        if r["p_per"] is not None:
            lines.append(_txt(per_x0, ry + 32.5, f"vs Pro: {_fmt_p(r['p_per'])}", size=7.1, fill=THEME["muted"], family=FONT_MONO))
        elif r["id"] == "shobdo_voice_v2_pro_int8":
            lines.append(_txt(per_x0, ry + 32.5, "Anchor (Pareto #1)", size=7.1, fill=THEME["sense_soft"], family=FONT_MONO))
        if r["id"] == "mms_tts_ben" and size_ratio is not None:
            lines.append(_txt(rt_x0, ry + 32.5, f"{size_ratio:.1f}x larger disk", size=7.1, fill=THEME["rose_soft"], family=FONT_MONO))
        elif r["is_shobdo"]:
            lines.append(_txt(rt_x0, ry + 32.5, "RT on 1T CPU", size=7.1, fill=THEME["muted"], family=FONT_MONO))

    sy0, sh, seg_w = y + 242.0, 46.0, tw / 3.0
    lines.append(_rect(tx0, sy0, tw, sh, THEME["surface"], rx=8.0, stroke=THEME["border_hi"], sw=0.9))
    per_delta, p_mms = ((pro_r["per"] - mms_r["per"]) if (pro_r and mms_r) else None), (mms_r["p_per"] if mms_r else None)
    for i, (k_l, v_l, s_l, col) in enumerate((
        ("DISK FOOTPRINT", f"{size_ratio:.1f}x smaller" if size_ratio is not None else "Edge <10 MB", f"{pro_r['disk_mb']:.2f} vs {mms_r['disk_mb']:.0f} MB" if (pro_r and mms_r) else "Safe Selective-INT8", THEME["sense_hi"]),
        ("1T CPU SPEEDUP", f"{speed_ratio:.1f}x faster" if speed_ratio is not None else "Realtime 1T", f"{pro_r['speed_rt']:.1f}x vs {mms_r['speed_rt']:.1f}x RT" if (pro_r and mms_r) else "24 kHz ISTFTNet", THEME["cyan_hi"]),
        ("PAIRED PER GAIN", f"{per_delta:+.2f}pp PER" if per_delta is not None else "BanglaASR Judge", (_fmt_p(p_mms) + " vs MMS-TTS") if p_mms is not None else "Matched Bengali test", THEME["ear_hi"]),
    )):
        sx = tx0 + i * seg_w
        if i > 0:
            lines.append(_line(sx, sy0 + 7.0, sx, sy0 + sh - 7.0, THEME["border_mid"], w=0.9))
        lines.extend([_txt(sx + seg_w / 2.0, sy0 + 13.5, k_l, size=7.0, fill=THEME["muted"], weight=700, anchor="middle", family=FONT_MONO), _txt(sx + seg_w / 2.0, sy0 + 27.5, v_l, size=9.6, fill=col, weight=800, anchor="middle", family=FONT_MONO), _txt(sx + seg_w / 2.0, sy0 + 39.5, s_l, size=7.1, fill=THEME["silver"], anchor="middle", family=FONT_MONO)])

    tts_ps = [r["p_per"] for r in rows if r["p_per"] is not None]
    return {"pro_per": pro_r["per"] if pro_r else None, "size_ratio": size_ratio, "min_p": min(tts_ps) if tts_ps else None}


def _grad_lin(gid: str, stops: Sequence[tuple[str, str, float | None]], *, y1: str = "0%", x2: str = "100%", y2: str = "0%") -> str:
    s = "".join(f'<stop offset="{o}" stop-color="{c}"' + (f' stop-opacity="{op:g}"' if op is not None else "") + "/>" for o, c, op in stops)
    return f'    <linearGradient id="{gid}" x1="0%" y1="{y1}" x2="{x2}" y2="{y2}">{s}</linearGradient>'


def _grad_rad(gid: str, col: str, op: float) -> str:
    return f'    <radialGradient id="{gid}" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="{col}" stop-opacity="{op:g}"/><stop offset="100%" stop-color="{col}" stop-opacity="0"/></radialGradient>'


def render_sota_pareto_head_to_head_svg(payload: Mapping[str, Any]) -> str:
    w, h, dry_run = 1280, 780, bool(payload.get("dry_run", False))
    env = payload.get("environment") or {}
    hw_str = _clean(env.get("gpu")) if env.get("gpu") else f"CPU ({_i(env.get('cpu_count'), 1)}T)"
    b_resamples, seed, exp_id, prov_cnt = _i(payload.get("bootstrap_resamples"), 1000), _i(payload.get("seed"), 0), _clean(payload.get("experiment_id") or "EXP-SOTA-001"), _i((payload.get("provenance") or {}).get("verified_count"), 0)

    panel_lines: list[str] = []
    meta_a = _render_panel_a_asr(panel_lines, payload, 22.0, 98.0, 660.0, 340.0)
    meta_b = _render_panel_b_snr(panel_lines, payload, 698.0, 98.0, 560.0, 340.0)
    meta_c = _render_panel_c_ocr(panel_lines, payload, 22.0, 452.0, 660.0, 302.0)
    meta_d = _render_panel_d_tts(panel_lines, payload, 698.0, 452.0, 560.0, 302.0)

    all_ps = [p for p in (meta_a.get("min_p"), meta_b.get("min_p"), meta_c.get("min_p"), meta_d.get("min_p")) if p is not None]
    tasks_str = "+".join(str(t).upper() for t in (payload.get("tasks_requested") or list((payload.get("tasks") or {}).keys()))) or "ASR+SNR+OCR+TTS"
    subtitle = f"{'[DRY-RUN PREVIEW] ' if dry_run else ''}Tasks: {tasks_str} | Splits N={meta_a.get('n') or 0} | Hardware: {hw_str} | Paired bootstrap B={b_resamples:,} (min {_fmt_p(min(all_ps)) if all_ps else 'paired bootstrap'})"
    aria = f"Shobdo v1.0 vs External SOTA Baselines: Live Head-to-Head Edge Pareto Frontier ({subtitle})"

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{_esc(aria)}">', "  <defs>",
        _grad_lin("spBg", [("0%", THEME["bg0"], None), ("52%", THEME["bg1"], None), ("100%", THEME["bg2"], None)], y2="100%"),
        _grad_lin("spFrame", [("0%", "#334155", 0.92), ("50%", "#1E293B", 0.72), ("100%", "#06B6D4", 0.48)], y2="100%"),
        f'    <pattern id="spGrid" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M 40 0 L 0 0 0 40" fill="none" stroke="{THEME["grid"]}" stroke-width="0.7" opacity="0.42"/><circle cx="0" cy="0" r="0.9" fill="#334155" opacity="0.48"/></pattern>',
        _grad_rad("spOrbEar", "#F59E0B", 0.12), _grad_rad("spOrbCy", "#06B6D4", 0.13), _grad_rad("spOrbBl", "#3B82F6", 0.11),
        _grad_lin("spEdgeZone", [("0%", "#10B981", 0.15), ("100%", "#06B6D4", 0.04)], x2="0%", y2="100%"),
        _grad_lin("spNoiseZone", [("0%", "#F43F5E", 0.03), ("100%", "#F43F5E", 0.14)]),
        _grad_lin("spEarArea", [("0%", "#F59E0B", 0.18), ("100%", "#F59E0B", 0.01)], x2="0%", y2="100%"),
        _grad_lin("spBarRead", [("0%", "#2563EB", None), ("100%", "#60A5FA", None)], y1="100%", x2="0%"),
        _grad_lin("spBarEar", [("0%", "#D97706", None), ("100%", "#FBBF24", None)], y1="100%", x2="0%"),
        _grad_lin("spBarViolet", [("0%", "#7C3AED", None), ("100%", "#A78BFA", None)], y1="100%", x2="0%"),
        _grad_lin("spBarSense", [("0%", "#059669", None), ("100%", "#34D399", None)]),
        _grad_lin("spBarCyan", [("0%", "#0891B2", None), ("100%", "#22D3EE", None)]),
        _grad_lin("spBarRose", [("0%", "#BE123C", None), ("100%", "#FB7185", None)]),
        _grad_lin("spBarSlate", [("0%", "#334155", None), ("100%", "#64748B", None)]),
        "  </defs>",
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#spBg)"/><rect width="{w}" height="{h}" rx="16" fill="url(#spGrid)"/>',
        '  <circle cx="240" cy="210" r="260" fill="url(#spOrbEar)"/><circle cx="1020" cy="210" r="245" fill="url(#spOrbCy)"/><circle cx="520" cy="640" r="280" fill="url(#spOrbBl)"/>',
        f'  <rect x="1.0" y="1.0" width="{w - 2}" height="{h - 2}" rx="15" fill="none" stroke="url(#spFrame)" stroke-width="1.5"/>',
        _txt(24.0, 34.0, "Shobdo v1.0 vs External SOTA Baselines: Live Head-to-Head Edge Pareto Frontier", size=17.5, weight=800),
        *_pill(1046.0, 16.0, 212.0, 22.0, "[DRY-RUN PREVIEW]" if dry_run else f"{exp_id} | LIVE PARETO", fg=THEME["ear_soft"] if dry_run else THEME["sense_soft"], bg=THEME["ear"] if dry_run else THEME["sense"], border=THEME["ear_hi"] if dry_run else THEME["sense_hi"], size=8.6, dot_color=THEME["ear_hi"] if dry_run else THEME["sense_hi"]),
        _txt(24.0, 52.0, subtitle, size=9.4, fill=THEME["muted"], family=FONT_MONO),
    ]

    ocr_kpi = f"Read {meta_c.get('read_rev', 'v2.1')}: {meta_c['read_mb']:.2f}MB | {meta_c['tess_speedup']:.1f}x vs Tess" if (meta_c.get("read_mb") is not None and meta_c.get("tess_speedup") is not None) else (f"Read {meta_c.get('read_rev', 'v2.1')}: {meta_c['read_mb']:.2f} MB Edge OCR" if meta_c.get("read_mb") is not None else "OCR Head-to-Head")
    for idx, (lbl, fg, bg, bd) in enumerate((
        (f"ASR Pareto: {meta_a['dom_count']}/{meta_a['base_count']} Baselines Dominated" if meta_a["base_count"] > 0 else "ASR Pareto: Edge Streaming", THEME["ear_soft"], THEME["ear"], THEME["ear_hi"]),
        (f"Pink 0dB CER: {meta_b['shobdo_0db_cer']:.2f}% ({meta_b['shobdo_deg_pp']:+.2f}pp)" if (meta_b.get("shobdo_0db_cer") is not None and meta_b.get("shobdo_deg_pp") is not None) else "SNR Sweep: Pink Noise", THEME["cyan_soft"], THEME["cyan"], THEME["cyan_hi"]),
        (ocr_kpi, THEME["read_soft"], THEME["read"], THEME["read_hi"]),
        (f"Voice Pro: {meta_d['pro_per']:.2f}% PER | {meta_d['size_ratio']:.1f}x Smaller" if (meta_d.get("pro_per") is not None and meta_d.get("size_ratio") is not None) else "TTS Head-to-Head", THEME["rose_soft"], THEME["rose"], THEME["rose_hi"]),
    )):
        lines.extend(_pill(22.0 + idx * 313.0, 63.5, 297.0, 22.0, lbl, fg=fg, bg=bg, border=bd, size=8.6, bg_opacity=0.17, dot_color=bd))

    lines.extend(panel_lines)
    lines.append(_txt(w / 2.0, h - 10.0, f"Source: sota_baselines_v1.json ({exp_id} | {'DRY-RUN SYNTHETIC PREVIEW' if dry_run else 'LIVE BENCHMARK PAYLOAD'} | seed={seed} | {prov_cnt} verified provenance entries | 100% dynamic stdlib SVG)", size=8.1, fill=THEME["dim"], anchor="middle", family=FONT_MONO))
    lines.append("</svg>\n")
    return "\n".join(lines)


def write_sota_pareto_svg(json_path: Path, svg_path: Path) -> Path:
    svg = render_sota_pareto_head_to_head_svg(json.loads(Path(json_path).read_text(encoding="utf-8")))
    out = Path(svg_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=REPO_ROOT_DEFAULT / "results" / "telemetry" / "sota_baselines_v1.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT_DEFAULT / "docs" / "charts" / SVG_NAME)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not args.json.is_file():
        print(f"[FAIL] Missing input JSON: {args.json}", file=sys.stderr)
        return 1
    expected = render_sota_pareto_head_to_head_svg(json.loads(args.json.read_text(encoding="utf-8")))
    if args.check:
        if not args.out.is_file() or args.out.read_text(encoding="utf-8") != expected:
            print(f"[FAIL] {'Missing SVG' if not args.out.is_file() else 'Drift detected in'}: {args.out}", file=sys.stderr)
            return 1
        print(f"[PASS] {args.out} verified")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(expected, encoding="utf-8")
    print(f"Wrote {args.out} ({len(expected):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
