"""Pure-stdlib light & dark-obsidian SVG drawing primitives for Shobdo charts."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import csv
from html import escape
import json
import math
from pathlib import Path
import sys
from typing import Any

PALETTE = {
    "bg": "#F8F9FA", "surface": "#FFFFFF", "border": "#DCE2EA", "grid": "#E2E8F0",
    "ink": "#0B132B", "muted": "#475569", "red": "#C81D25", "green": "#0E6B50",
    "ochre": "#9A5B13", "blue": "#1D4ED8",
}
FONT_SANS = "Plus Jakarta Sans, Inter, sans-serif"
FONT_MONO = "ui-monospace, Menlo, monospace"

DARK_FONT_SANS = (
    "'Inter', 'Plus Jakarta Sans', 'Noto Sans Bengali', 'DejaVu Sans', "
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
)
DARK_FONT_MONO = "'JetBrains Mono', 'DejaVu Sans Mono', ui-monospace, Menlo, monospace"
DARK_FONT_BENGALI = "'Noto Sans Bengali', 'Hind Siliguri', 'Kohinoor Bangla', 'DejaVu Sans', sans-serif"

DARK_THEME: dict[str, str] = {
    "bg0": "#070B19", "bg1": "#0B1120", "bg2": "#121C31", "bg": "#0B1120",
    "panel": "#111827", "panel_alt": "#111A2E", "card": "#111827", "card_hi": "#131F38",
    "subcard": "#0C1425", "subcard_alt": "#0F182C", "surface": "#142038", "track": "#17243D",
    "border": "#1E293B", "border_mid": "#243452", "border_hi": "#344A70", "grid": "#1B2942",
    "ink": "#F8FAFC", "bright": "#F8FAFC", "silver": "#CBD5E1", "muted": "#94A3B8", "dim": "#64748B",
    "voice": "#EF4444", "voice_hi": "#F87171", "voice_soft": "#FCA5A5",
    "sense": "#10B981", "sense_hi": "#34D399", "sense_soft": "#6EE7B7",
    "ear": "#F59E0B", "ear_hi": "#FBBF24", "ear_soft": "#FDE68A",
    "read": "#3B82F6", "read_hi": "#60A5FA", "read_soft": "#93C5FD",
    "cyan": "#06B6D4", "cyan_hi": "#22D3EE", "cyan_soft": "#67E8F9",
    "sky": "#38BDF8", "sky_soft": "#BAE6FD",
    "emerald": "#10B981", "emerald_soft": "#A7F3D0",
    "amber": "#F59E0B", "amber_soft": "#FDE68A", "cap_amber": "#FB923C",
    "orange": "#FB923C", "orange_soft": "#FED7AA",
    "violet": "#8B5CF6", "violet_deep": "#8B5CF6", "violet_hi": "#A78BFA", "violet_soft": "#DDD6FE",
    "crimson": "#E11D48", "rose": "#F43F5E", "rose_hi": "#FB7185", "rose_soft": "#FECDD3",
    "discard": "#F43F5E", "cap_red": "#F87171", "slate": "#475569",
    "slate_hi": "#64748B", "slate_soft": "#94A3B8", "indigo_dark": "#334155",
}


def svg_open(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">',
        f'  <rect width="{w}" height="{h}" rx="10" fill="{PALETTE["bg"]}" stroke="{PALETTE["border"]}" stroke-width="1.2"/>',
        f'  <text x="24" y="34" font-family="{FONT_SANS}" font-size="16" font-weight="800" fill="{PALETTE["ink"]}">{escape(title)}</text>',
        f'  <text x="24" y="54" font-family="{FONT_SANS}" font-size="12" fill="{PALETTE["muted"]}">{escape(subtitle)}</text>',
    ]


def svg_hbar(path: Path, title: str, subtitle: str, rows: list[tuple[str, float, str, str]], x_max: float) -> Path:
    max_lbl = max((len(r[0]) for r in rows), default=20)
    max_val = max((len(r[2]) for r in rows), default=12)
    left, right = max(210, min(300, max_lbl * 7 + 34)), max(110, min(220, max_val * 7 + 28))
    w, top, rh = max(760, left + 430 + right), 82, 34
    h, cw, span = top + max(len(rows), 1) * rh + 32, 0, max(float(x_max), 1e-6)
    cw = w - left - right
    lines = svg_open(w, h, title, subtitle)
    for i, (label, val, val_lbl, color) in enumerate(rows):
        y = top + i * rh
        bw = max(2.0, min(cw, (float(val) / span) * cw))
        lines.append(f'  <text x="{left - 12}" y="{y + 16}" text-anchor="end" font-family="{FONT_SANS}" font-size="12" fill="{PALETTE["ink"]}">{escape(label)}</text>')
        lines.append(f'  <rect x="{left}" y="{y + 4}" width="{bw:.1f}" height="18" rx="4" fill="{color}"/>')
        lines.append(f'  <text x="{left + bw + 8:.1f}" y="{y + 17}" font-family="{FONT_MONO}" font-size="11.5" fill="{PALETTE["muted"]}">{escape(val_lbl)}</text>')
    lines.append("</svg>\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _clean(value: Any) -> str:
    return " ".join(str(value).replace("\u2014", " - ").replace("\u2013", "-").replace("\r", " ").replace("\n", " ").split())


def _esc(value: Any) -> str:
    return escape(_clean(value), quote=True)


def _truncate(text: str, max_chars: int, *, suffix: str = "...", bengali_safe: bool = False) -> str:
    c = _clean(text)
    if len(c) <= max_chars:
        return c
    cut = c[: max(4 if bengali_safe else 1, max_chars - len(suffix))]
    if bengali_safe:
        sp = cut.rfind(" ")
        if sp >= int(max_chars * 0.40):
            cut = cut[:sp]
        else:
            while cut and cut[-1] in "\u09cd\u09bc\u200c\u200d":
                cut = cut[:-1]
    return cut.rstrip(" ,.;:-\u09cd") + suffix


def _f(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _f0(val: Any, default: float = 0.0) -> float:
    res = _f(val, default)
    return float(default if res is None else res)


def _i(val: Any, default: int | None = None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _i0(val: Any, default: int = 0) -> int:
    res = _i(val, default)
    return int(default if res is None else res)


def _metric_num(payload: Mapping[str, Any] | None, path: Sequence[str], default: float) -> float:
    cur: Any = payload
    for k in path:
        if not isinstance(cur, Mapping) or k not in cur:
            return default
        cur = cur[k]
    val = _f(cur, default)
    return default if val is None else val


def _lin_map(val: float, lo: float, hi: float, a0: float, a1: float) -> float:
    return a0 if hi <= lo else a0 + max(0.0, min(1.0, (float(val) - lo) / (hi - lo))) * (a1 - a0)


def _log_map(val: float, lo: float, hi: float, a0: float, a1: float) -> float:
    cl = max(lo, min(hi, float(val)))
    return a0 + ((math.log10(cl) - math.log10(lo)) / max(1e-9, math.log10(hi) - math.log10(lo))) * (a1 - a0)


def _relax_vertical(targets: Sequence[float], lo: float, hi: float, min_gap: float) -> list[float]:
    n = len(targets)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda idx: (targets[idx], idx))
    pos = [max(lo, min(hi, float(targets[i]))) for i in order]
    gap = min(min_gap, (hi - lo) / max(1, n - 1)) if n > 1 else min_gap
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
    for r, orig in enumerate(order):
        out[orig] = pos[r]
    return out


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    return f"#{max(0, min(255, int(round(r)))):02X}{max(0, min(255, int(round(g)))):02X}{max(0, min(255, int(round(b)))):02X}"


def _hex_lerp(c0: str, c1: str, t: float) -> str:
    u = max(0.0, min(1.0, float(t)))
    r0, g0, b0 = _hex_to_rgb(c0)
    r1, g1, b1 = _hex_to_rgb(c1)
    return _rgb_to_hex(r0 + (r1 - r0) * u, g0 + (g1 - g0) * u, b0 + (b1 - b0) * u)


def _ramp(t: float, stops: Sequence[tuple[float, str]]) -> str:
    u = max(0.0, min(1.0, float(t)))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if u <= t1 or i == len(stops) - 2:
            f = 0.0 if t1 <= t0 else (u - t0) / (t1 - t0)
            return _hex_lerp(c0, c1, f)
    return stops[-1][1]


def _polyline_d(pts: Sequence[tuple[float, float]]) -> str:
    return " ".join(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}' for i, (x, y) in enumerate(pts))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, Mapping):
                return dict(data)
    except (OSError, ValueError):
        pass
    return {}


def _read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _resolve_section(
    telemetry: Mapping[str, Any] | None,
    keys: Sequence[str],
    filename: str,
    repo_root: Path | str | None,
    *,
    extra_relpaths: Sequence[str] = (),
) -> dict[str, Any]:
    tel = telemetry if isinstance(telemetry, Mapping) else {}
    for key in keys:
        if key in tel:
            val = tel[key]
            return dict(val) if isinstance(val, Mapping) else {}
    if repo_root is None:
        return {}
    root = Path(repo_root)
    for rel in (f"results/telemetry/{filename}", *extra_relpaths):
        cand = _read_json(root / rel)
        if cand:
            return cand
    return {}


def _detect_mode_banner(payload: Mapping[str, Any] | None, default_exp: str, theme: Mapping[str, str] = DARK_THEME) -> tuple[str, str, str, str, str]:
    if not payload:
        return ("awaiting", "[AWAITING LIVE GPU TELEMETRY / PREVIEW]", theme["amber_soft"], theme["amber"], default_exp)
    exp_id = _clean(payload.get("experiment_id") or default_exp)
    if bool(payload.get("dry_run")):
        return ("dry_run", f"[DRY-RUN] {exp_id}", theme["amber_soft"], theme["amber"], exp_id)
    env = payload.get("environment") if isinstance(payload.get("environment"), Mapping) else {}
    gpu = _clean(payload.get("gpu") or env.get("gpu") or "LIVE")
    tag = f"{exp_id} | {gpu}" if gpu and gpu != "LIVE" else f"{exp_id} | LIVE TELEMETRY"
    return ("live", tag[:34], theme["emerald_soft"], theme["emerald"], exp_id)


def _txt(
    x: float, y: float, text: Any, *, size: float = 10.0, fill: str = DARK_THEME["ink"],
    weight: int | str | None = None, anchor: str | None = None, family: str = DARK_FONT_SANS,
    letter_spacing: str | float | None = None, opacity: float | None = None, rotate: str | float | None = None,
) -> str:
    p = [f'<text x="{x:.1f}" y="{y:.1f}"']
    if rotate is not None:
        rot = rotate if isinstance(rotate, str) else f"{rotate:g} {x:.1f} {y:.1f}"
        p.append(f' transform="rotate({rot})"')
    if anchor:
        p.append(f' text-anchor="{anchor}"')
    p.append(f' font-family="{family}" font-size="{size:g}"')
    if weight is not None:
        p.append(f' font-weight="{weight}"')
    if letter_spacing is not None:
        ls = letter_spacing if isinstance(letter_spacing, str) else f"{letter_spacing:g}"
        p.append(f' letter-spacing="{ls}"')
    if opacity is not None:
        p.append(f' opacity="{opacity:.2f}"')
    p.append(f' fill="{fill}">{_esc(text)}</text>')
    return "  " + "".join(p)


def _rect(
    x: float, y: float, w: float, h: float, fill: str, *, rx: float = 0.0,
    stroke: str | None = None, sw: float = 1.0, opacity: float | None = None, dash: str | None = None,
) -> str:
    p = [f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0.5, float(w)):.1f}" height="{max(0.5, float(h)):.1f}"']
    if rx > 0:
        p.append(f' rx="{rx:g}"')
    p.append(f' fill="{fill}"')
    if stroke:
        p.append(f' stroke="{stroke}" stroke-width="{sw:g}"')
    if dash:
        p.append(f' stroke-dasharray="{dash}"')
    if opacity is not None:
        p.append(f' opacity="{opacity:.2f}"')
    p.append("/>")
    return "  " + "".join(p)


def _line(
    x1: float, y1: float, x2: float, y2: float, stroke: str, *,
    w: float = 1.0, dash: str | None = None, opacity: float | None = None, linecap: str | None = None,
) -> str:
    p = [f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w:g}"']
    if dash:
        p.append(f' stroke-dasharray="{dash}"')
    if linecap:
        p.append(f' stroke-linecap="{linecap}"')
    if opacity is not None:
        p.append(f' opacity="{opacity:.2f}"')
    p.append("/>")
    return "  " + "".join(p)


def _polyline(pts: Sequence[tuple[float, float]], stroke: str, *, w: float = 2.0, dash: str | None = None, opacity: float | None = None) -> str:
    if len(pts) < 2:
        return ""
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    op = f' opacity="{opacity:.2f}"' if opacity is not None else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <polyline points="{pstr}" fill="none" stroke="{stroke}" stroke-width="{w:g}" stroke-linejoin="round" stroke-linecap="round"{da}{op}/>'


def _polygon(pts: Sequence[tuple[float, float]], fill: str, *, opacity: float | None = None) -> str:
    if len(pts) < 3:
        return ""
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    op = f' opacity="{opacity:.2f}"' if opacity is not None else ""
    return f'  <polygon points="{pstr}" fill="{fill}"{op}/>'


def _circle(cx: float, cy: float, r: float, fill: str, *, stroke: str | None = None, sw: float = 1.0, opacity: float | None = None) -> str:
    st = f' stroke="{stroke}" stroke-width="{sw:g}"' if stroke else ""
    op = f' opacity="{opacity:.2f}"' if opacity is not None else ""
    return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max(0.5, r):.1f}" fill="{fill}"{st}{op}/>'


def _diamond(cx: float, cy: float, r: float, fill: str, *, stroke: str | None = None, sw: float = 1.0, opacity: float | None = None) -> str:
    pts = f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
    st = f' stroke="{stroke}" stroke-width="{sw:g}"' if stroke else ""
    op = f' opacity="{opacity:.2f}"' if opacity is not None else ""
    return f'  <polygon points="{pts}" fill="{fill}"{st}{op}/>'


def _cross_mark(cx: float, cy: float, r: float, stroke: str, *, sw: float = 1.8, opacity: float | None = 0.9) -> list[str]:
    return [
        _line(cx - r, cy - r, cx + r, cy + r, stroke, w=sw, opacity=opacity),
        _line(cx - r, cy + r, cx + r, cy - r, stroke, w=sw, opacity=opacity),
    ]


def _arrow_h(x1: float, x2: float, y: float, stroke: str, *, w: float = 2.0, head: float = 6.0) -> list[str]:
    return [
        _line(x1, y, x2 - head, y, stroke, w=w),
        f'  <polygon points="{x2:.1f},{y:.1f} {x2 - head:.1f},{y - head * 0.65:.1f} {x2 - head:.1f},{y + head * 0.65:.1f}" fill="{stroke}"/>',
    ]


def _pill(
    x: float, y: float, w: float, h: float, text: str, *, fg: str, bg: str, border: str,
    size: float = 9.0, weight: int = 700, mono: bool | None = True, family: str | None = None,
    bg_opacity: float = 0.18, solid_bg: str | None = None, underlay: str | None = None,
    dot_color: str | None = None, halo_dot: bool = False,
) -> list[str]:
    out: list[str] = []
    if underlay:
        out.append(_rect(x, y, w, h, underlay, rx=h / 2.0, opacity=0.95))
    elif solid_bg:
        out.append(_rect(x, y, w, h, solid_bg, rx=h / 2.0, opacity=0.96))
    out.append(_rect(x, y, w, h, bg, rx=h / 2.0, opacity=bg_opacity))
    out.append(_rect(x, y, w, h, "none", rx=h / 2.0, stroke=border, sw=0.95, opacity=0.80))
    tx = x + w / 2.0
    if dot_color:
        dx, dy = (x + 13.0, y + h / 2.0) if halo_dot else (x + 11.0, y + h / 2.0)
        if halo_dot:
            out.append(_circle(dx, dy, 4.8, dot_color, opacity=0.22))
        out.append(_circle(dx, dy, 2.6 if halo_dot else 2.8, dot_color))
        tx = x + w / 2.0 + (4.5 if halo_dot else 5.0)
    fam = family or (DARK_FONT_MONO if mono else DARK_FONT_SANS)
    out.append(_txt(tx, y + h * 0.68, text, size=size, fill=fg, weight=weight, anchor="middle", family=fam))
    return out


def _x_marker(cx: float, cy: float, r: float, stroke: str, sw: float = 2.2, card_fill: str = DARK_THEME["card"]) -> list[str]:
    d = r * 0.65
    return [
        _circle(cx, cy, r + 4.5, stroke, opacity=0.18),
        _circle(cx, cy, r + 2.0, card_fill, stroke=stroke, sw=1.2),
        _line(cx - d, cy - d, cx + d, cy + d, stroke, w=sw, linecap="round"),
        _line(cx - d, cy + d, cx + d, cy - d, stroke, w=sw, linecap="round"),
    ]


def _glow_dot(cx: float, cy: float, r: float, color: str, ring_fill: str = DARK_THEME["bg0"]) -> list[str]:
    return [
        _circle(cx, cy, r * 2.5, color, opacity=0.16),
        _circle(cx, cy, r * 1.6, color, opacity=0.30),
        _circle(cx, cy, r, color, stroke=ring_fill, sw=1.4),
    ]


def _glass_panel(
    x: float, y: float, w: float, h: float, *, accent: str | None = None, rx: float = 12.0,
    fill: str = DARK_THEME["card"], border: str = DARK_THEME["border"], fill_opacity: float = 0.90,
) -> list[str]:
    out = [
        _rect(x, y, w, h, fill, rx=rx, stroke=border, sw=1.1, opacity=fill_opacity),
        _line(x + rx, y + 1.0, x + w - rx, y + 1.0, "#FFFFFF", w=0.8, opacity=0.10),
    ]
    if accent:
        out.append(_rect(x + 14.0, y, min(92.0, w * 0.34), 3.0, accent, rx=1.5, opacity=0.95))
    return out


def _panel_card(
    x: float, y: float, w: float, h: float, title: str, badge: str | None = None,
    badge_color: str | None = None, theme: Mapping[str, str] = DARK_THEME,
) -> list[str]:
    col = badge_color or theme["sky"]
    out = [
        _rect(x, y, w, h, theme["panel"], rx=12, stroke=theme["border"], sw=1.2, opacity=0.95),
        _rect(x + 1.0, y + 1.0, w - 2.0, 2.5, col, rx=1.5, opacity=0.82),
        _txt(x + 14.0, y + 23.0, title, size=11.5, fill=theme["bright"], weight=700),
    ]
    if badge:
        bw = min(220.0, max(108.0, len(badge) * 5.6 + 24.0))
        out.extend(_pill(x + w - bw - 12.0, y + 9.0, bw, 18.0, badge, fg=theme["ink"], bg=col, border=col, size=7.6, bg_opacity=0.14))
    return out


def _grad_lin(gid: str, stops: Sequence[tuple[str, str, float | None]], *, x1: str = "0%", y1: str = "0%", x2: str = "100%", y2: str = "0%") -> str:
    s = "".join(
        f'<stop offset="{off}" stop-color="{col}"' + (f' stop-opacity="{op:g}"' if op is not None else "") + "/>"
        for off, col, op in stops
    )
    return f'    <linearGradient id="{gid}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}">{s}</linearGradient>'


def _grad_rad(gid: str, color: str, op: float = 0.18) -> str:
    return (
        f'    <radialGradient id="{gid}" cx="50%" cy="50%" r="50%">'
        f'<stop offset="0%" stop-color="{color}" stop-opacity="{op:g}"/>'
        f'<stop offset="100%" stop-color="{color}" stop-opacity="0"/></radialGradient>'
    )


def _dark_svg_canvas(
    w: int, h: int, aria: str, *, prefix: str = "shobdo", theme: Mapping[str, str] = DARK_THEME,
    meta_info: Mapping[str, Any] | None = None, defs_extra: Sequence[str] | None = None,
    grid_step: int = 32, frame_sky_emerald: bool = True, size_attrs: bool = True,
    rx: int = 14, frame_sw: float = 1.4, grid_dots: bool = False,
    orbs: Sequence[tuple[int, int, int, str]] | None = None,
) -> list[str]:
    meta = [f"  <metadata>{_esc(json.dumps(meta_info, ensure_ascii=False, separators=(',', ':')))}</metadata>"] if meta_info is not None else []
    g_id, f_id, p_id = f"{prefix}Bg", f"{prefix}Frame", f"{prefix}Grid"
    f0_c, f1_c, f2_c = (theme["sky"], theme["border_hi"], theme["emerald"]) if frame_sky_emerald else ("#334155", "#1E293B", "#38BDF8")
    f0_op, f1_op, f2_op = (0.52, 0.65, 0.48) if frame_sky_emerald else (0.85, 0.70, 0.35)
    dim_attrs = f' width="{w}" height="{h}"' if size_attrs else ""
    dot = '<circle cx="0" cy="0" r="1.0" fill="#334155" opacity="0.52"/>' if grid_dots else ""
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"{dim_attrs} role="img" aria-label="{_esc(aria)}">',
        *meta,
        "  <defs>",
        _grad_lin(g_id, [("0%", theme["bg0"], None), ("52%", theme["bg1"], None), ("100%", theme["bg2"], None)], y2="100%"),
        _grad_lin(f_id, [("0%", f0_c, f0_op), ("50%", f1_c, f1_op), ("100%", f2_c, f2_op)], y2="100%"),
        f'    <pattern id="{p_id}" width="{grid_step}" height="{grid_step}" patternUnits="userSpaceOnUse"><path d="M {grid_step} 0 L 0 0 0 {grid_step}" fill="none" stroke="{theme["grid"]}" stroke-width="0.65" opacity="0.46"/>{dot}</pattern>',
        _grad_rad(f"{prefix}OrbA", theme["sky"], 0.14),
        _grad_rad(f"{prefix}OrbB", theme["violet_hi"], 0.13),
        *(defs_extra or ()),
        "  </defs>",
        f'  <rect width="{w}" height="{h}" rx="{rx}" fill="url(#{g_id})"/>',
        f'  <rect width="{w}" height="{h}" rx="{rx}" fill="url(#{p_id})"/>',
    ]
    orb_list = [(260, 190, 250, f"url(#{prefix}OrbA)"), (max(320, w - 260), max(220, h - 220), 250, f"url(#{prefix}OrbB)")] if orbs is None else orbs
    for cx, cy, r, fill in orb_list:
        lines.append(f'  <circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>')
    lines.append(f'  <rect x="1.0" y="1.0" width="{w - 2}" height="{h - 2}" rx="{max(1, rx - 1)}" fill="none" stroke="url(#{f_id})" stroke-width="{frame_sw:g}"/>')
    return lines


def _draw_header(
    lines: list[str], title: str, subtitle: str, *, x: float = 24.0, title_y: float = 32.0,
    sub_y: float = 52.0, title_size: float = 17.0, sub_size: float = 10.5,
    theme: Mapping[str, str] = DARK_THEME, sub_family: str = DARK_FONT_SANS,
    pill_spec: tuple[float, float, float, float, str, str, str] | None = None,
) -> None:
    lines.append(_txt(x, title_y, title, size=title_size, fill=theme["bright"], weight=800))
    if pill_spec:
        px, py, pw, ph, ptxt, pfg, pcol = pill_spec
        lines.extend(_pill(px, py, pw, ph, ptxt, fg=pfg, bg=pcol, border=pcol, size=8.2, dot_color=pcol))
    lines.append(_txt(x, sub_y, subtitle, size=sub_size, fill=theme["muted"], family=sub_family))


def _draw_kpi_cards(
    lines: list[str], cards: Sequence[tuple[str, str, str, str]], *,
    x0: float = 32.0, y: float = 82.0, card_w: float = 294.0, h: float = 72.0, gap: float = 14.0,
    sub_x: float = 165.0, theme: Mapping[str, str] = DARK_THEME, mono: str = DARK_FONT_MONO,
) -> None:
    for idx, (lbl, val, sub, col) in enumerate(cards):
        cx = x0 + idx * (card_w + gap)
        lines.append(_rect(cx, y, card_w, h, theme["subcard"], rx=10, stroke=theme["border_hi"]))
        lines.append(_txt(cx + 16, y + 22, lbl, size=11, fill=theme["muted"], weight="600"))
        lines.append(_txt(cx + 16, y + 52, val, size=21, fill=col, weight="700", family=mono))
        lines.append(_txt(cx + sub_x, y + 52, sub, size=11, fill=theme["dim"]))


def _draw_kpi_pills(
    lines: list[str], specs: Sequence[tuple[str, str, str, str]], *,
    x0: float = 20.0, y: float = 57.0, pill_w: float = 281.0, h: float = 23.0, gap: float = 12.0,
    size: float = 8.4, bg_opacity: float = 0.17, halo_dot: bool = False, underlay: str | None = None,
    family_fn: Callable[[str], str] | None = None,
) -> None:
    for idx, (lbl, fg, bg, border) in enumerate(specs):
        kx = x0 + idx * (pill_w + gap)
        fam = family_fn(lbl) if family_fn else DARK_FONT_MONO
        lines.extend(_pill(
            kx, y, pill_w, h, lbl, fg=fg, bg=bg, border=border, size=size,
            family=fam, bg_opacity=bg_opacity, underlay=underlay, dot_color=border, halo_dot=halo_dot,
        ))


def _draw_legend(
    lines: list[str], items: Sequence[tuple[str, str]], x0: float, y: float, *,
    step: float | None = None, size: float = 8.0, theme: Mapping[str, str] = DARK_THEME,
    family: str = DARK_FONT_SANS,
) -> None:
    lx = x0
    for lbl, col in items:
        lines.append(_rect(lx, y - 7.5, 9.0, 7.5, col, rx=2))
        lines.append(_txt(lx + 13.0, y, lbl, size=size, fill=theme["silver"], weight=600, family=family))
        lx += step if step is not None else (26.0 + len(lbl) * 5.6)


def _write_or_return(svg: str, out_dir: Path | str | None, default_name: str) -> Path | str:
    if out_dir is None:
        return svg
    p = Path(out_dir)
    dest = p if p.suffix.lower() == ".svg" else (p / default_name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(svg, encoding="utf-8")
    return dest


def render_chart_bundle(rendered: Mapping[str, str], out_dir: Path | str) -> list[Path]:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, content in rendered.items():
        p = dest / name
        p.write_text(content, encoding="utf-8")
        written.append(p)
    return written


def check_chart_outputs(
    charts_dir: Path | str, rendered: Mapping[str, str], *,
    hint_cmd: str = "python3 -m scripts.reporting.cli --target charts", label: str = "SVG chart",
) -> list[str]:
    base, drifts = Path(charts_dir), []
    for name, expected in rendered.items():
        dest = base / name
        if not dest.is_file():
            drifts.append(f"Missing {label}: {dest}")
        elif dest.read_text(encoding="utf-8") != expected:
            drifts.append(f"Drift detected in {dest}; run {hint_cmd}")
    return drifts


def run_chart_cli(
    render_fn: Callable[[Any, Path], list[Path]], check_fn: Callable[[Any, Path], list[str]],
    default_repo_root: Path, argv: list[str] | None = None,
) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=default_repo_root)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    out_dir = args.out_dir or (args.repo_root / "docs" / "charts")
    if args.check:
        drifts = check_fn(None, out_dir, repo_root=args.repo_root)
        for d in drifts:
            print(f"[FAIL] {d}", file=sys.stderr)
        return 1 if drifts else 0
    written = render_fn(None, out_dir, repo_root=args.repo_root)
    print(f"Wrote {', '.join(str(x) for x in written)}")
    return 0
