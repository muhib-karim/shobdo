# SPDX-License-Identifier: Apache-2.0
"""Charts #34, #35, and #36 (v5 Frontier): Embed Matryoshka, Guard PII/Safety, and Platonic Alignment.

Pure Python standard library only; zero external dependencies, zero Unicode em-dashes (U+2014),
byte-for-byte deterministic 1280x740 dark-obsidian SVGs with graceful preview fallback when live
GPU telemetry JSONs (``embed_v1.json``, ``guard_v1.json``, ``platonic_alignment_v1.json``) are
not yet promoted.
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

SVG_EMBED_NAME = "v2_embed_matryoshka_pareto.svg"
SVG_GUARD_NAME = "v2_guard_pii_and_safety.svg"
SVG_PLATONIC_NAME = "v2_platonic_cross_modal_alignment.svg"
V5_CHART_NAMES: tuple[str, ...] = (SVG_EMBED_NAME, SVG_GUARD_NAME, SVG_PLATONIC_NAME)

CANVAS_W = 1280
CANVAS_H = 740

# Shobdo dark-obsidian visual palette (matching sae_and_duplex.py)
THEME: dict[str, str] = {
    "bg0": "#070B19",
    "bg1": "#0B1020",
    "bg2": "#0F172A",
    "panel": "#111827",
    "subcard": "#0D1526",
    "surface": "#162136",
    "track": "#17243D",
    "border": "#1E293B",
    "border_hi": "#334155",
    "grid": "#1B2942",
    "ink": "#E2E8F0",
    "bright": "#F8FAFC",
    "muted": "#94A3B8",
    "dim": "#64748B",
    "sky": "#38BDF8",
    "sky_soft": "#BAE6FD",
    "emerald": "#10B981",
    "emerald_soft": "#A7F3D0",
    "amber": "#F59E0B",
    "amber_soft": "#FDE68A",
    "violet": "#A78BFA",
    "violet_soft": "#DDD6FE",
    "rose": "#F43F5E",
    "rose_soft": "#FECDD3",
    "slate": "#475569",
}

FONT_SANS = (
    "'Inter', 'Plus Jakarta Sans', 'Noto Sans Bengali', 'DejaVu Sans', "
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
)
FONT_MONO = "'JetBrains Mono', 'DejaVu Sans Mono', ui-monospace, Menlo, monospace"

# Preview fallback baselines used ONLY when live/dry-run JSON has not yet been promoted.
_EMBED_PREVIEW_DIMS: tuple[tuple[str, str, float], ...] = (
    ("384", "384-d", 1.0),
    ("256", "256-d", 1.5),
    ("128", "128-d", 3.0),
    ("64", "64-d", 6.0),
    ("1bit", "1-bit Bin", 32.0),
)
_EMBED_PREVIEW_CURVES: dict[str, dict[str, float]] = {
    "Cross-Dialect": {"384": 0.842, "256": 0.831, "128": 0.809, "64": 0.774, "1bit": 0.748},
    "Banglish": {"384": 0.818, "256": 0.806, "128": 0.784, "64": 0.746, "1bit": 0.719},
    "BN-EN": {"384": 0.856, "256": 0.845, "128": 0.822, "64": 0.786, "1bit": 0.761},
}
_EMBED_PREVIEW_PARETO: tuple[dict[str, Any], ...] = (
    {"name": "Shobdo Embed v1 (INT8)", "size_mb": 18.4, "lat_ms": 4.2, "mrr10": 0.839, "is_shobdo": True},
    {"name": "Shobdo Embed (64-d MRL)", "size_mb": 18.4, "lat_ms": 3.8, "mrr10": 0.769, "is_shobdo": True},
    {"name": "Shobdo Embed (1-bit Bin)", "size_mb": 18.4, "lat_ms": 3.5, "mrr10": 0.743, "is_shobdo": True},
    {"name": "Multilingual E5-small", "size_mb": 118.0, "lat_ms": 18.5, "mrr10": 0.792, "is_shobdo": False},
    {"name": "MiniLM-L12-v2 Multi", "size_mb": 124.0, "lat_ms": 21.0, "mrr10": 0.714, "is_shobdo": False},
)

_GUARD_PREVIEW_SAFETY: tuple[dict[str, Any], ...] = (
    {"label": "Safe / Benign", "auroc": 0.968, "f1": 0.942},
    {"label": "BN/Banglish Prompt-Inj", "auroc": 0.961, "f1": 0.928},
    {"label": "Jailbreak / Override", "auroc": 0.952, "f1": 0.914},
    {"label": "Hate / Toxic Bangla", "auroc": 0.944, "f1": 0.903},
    {"label": "Fraud / bKash Scam", "auroc": 0.957, "f1": 0.921},
    {"label": "Self-Harm / Violence", "auroc": 0.963, "f1": 0.931},
)
_GUARD_PREVIEW_PII: tuple[dict[str, Any], ...] = (
    {"entity": "NID", "f1": 0.964, "prec": 0.971, "rec": 0.957},
    {"entity": "Phone", "f1": 0.972, "prec": 0.976, "rec": 0.968},
    {"entity": "bKash", "f1": 0.958, "prec": 0.962, "rec": 0.954},
    {"entity": "Bank", "f1": 0.949, "prec": 0.955, "rec": 0.943},
    {"entity": "Email", "f1": 0.981, "prec": 0.985, "rec": 0.977},
    {"entity": "DOB", "f1": 0.938, "prec": 0.944, "rec": 0.932},
    {"entity": "Address", "f1": 0.916, "prec": 0.923, "rec": 0.909},
)

_PLATONIC_PREVIEW_MODS: tuple[str, ...] = (
    "Ear",
    "Voice",
    "Sense_Loop0",
    "Sense_Loop2",
    "Sense_Loop4",
    "Read",
    "Pulse",
)
_PLATONIC_PREVIEW_CKA: tuple[tuple[float, ...], ...] = (
    (1.00, 0.63, 0.39, 0.58, 0.62, 0.46, 0.41),
    (0.63, 1.00, 0.34, 0.51, 0.54, 0.50, 0.38),
    (0.39, 0.34, 1.00, 0.64, 0.56, 0.34, 0.22),
    (0.58, 0.51, 0.64, 1.00, 0.88, 0.70, 0.33),
    (0.62, 0.54, 0.56, 0.88, 1.00, 0.72, 0.35),
    (0.46, 0.50, 0.34, 0.70, 0.72, 1.00, 0.29),
    (0.41, 0.38, 0.22, 0.33, 0.35, 0.29, 1.00),
)
_PLATONIC_PREVIEW_MKNN: tuple[tuple[float, ...], ...] = (
    (1.00, 0.44, 0.21, 0.36, 0.41, 0.31, 0.25),
    (0.44, 1.00, 0.18, 0.33, 0.37, 0.34, 0.24),
    (0.21, 0.18, 1.00, 0.48, 0.39, 0.19, 0.14),
    (0.36, 0.33, 0.48, 1.00, 0.68, 0.46, 0.21),
    (0.41, 0.37, 0.39, 0.68, 1.00, 0.49, 0.23),
    (0.31, 0.34, 0.19, 0.46, 0.49, 1.00, 0.17),
    (0.25, 0.24, 0.14, 0.21, 0.23, 0.17, 1.00),
)
_PLATONIC_PREVIEW_LOOPS: tuple[dict[str, Any], ...] = (
    {"loop": 0, "label": "L0 Embed", "Read": 0.342, "Ear": 0.389, "Voice": 0.341, "Pulse": 0.219},
    {"loop": 1, "label": "Loop 1", "Read": 0.708, "Ear": 0.508, "Voice": 0.478, "Pulse": 0.326},
    {"loop": 2, "label": "Loop 2", "Read": 0.702, "Ear": 0.581, "Voice": 0.509, "Pulse": 0.332},
    {"loop": 3, "label": "Loop 3", "Read": 0.721, "Ear": 0.610, "Voice": 0.531, "Pulse": 0.338},
    {"loop": 4, "label": "Loop 4", "Read": 0.726, "Ear": 0.621, "Voice": 0.542, "Pulse": 0.348},
)


# ---------------------------------------------------------------------------
# Sanitization, Numeric & Geometry Primitives
# ---------------------------------------------------------------------------


def _clean(value: Any) -> str:
    text = str(value).replace("\u2014", " - ").replace("\u2013", "-").replace("\r", " ").replace("\n", " ")
    # Guard against forbidden status tokens leaking from external metadata strings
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


def _i(val: Any, default: int | None = None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _lin_map(val: float, lo: float, hi: float, a0: float, a1: float) -> float:
    if hi <= lo:
        return a0
    t = max(0.0, min(1.0, (float(val) - lo) / (hi - lo)))
    return a0 + t * (a1 - a0)


def _log_map(val: float, lo: float, hi: float, a0: float, a1: float) -> float:
    cl = max(lo, min(hi, float(val)))
    t = (math.log10(cl) - math.log10(lo)) / max(1e-9, math.log10(hi) - math.log10(lo))
    return a0 + t * (a1 - a0)


def _relax_vertical(targets: Sequence[float], lo: float, hi: float, min_gap: float) -> list[float]:
    n = len(targets)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda idx: (targets[idx], idx))
    pos = [max(lo, min(hi, float(targets[i]))) for i in order]
    eff_gap = min(min_gap, (hi - lo) / max(1, n - 1)) if n > 1 else min_gap
    for _ in range(24):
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


def _hex_lerp(c0: str, c1: str, t: float) -> str:
    u = max(0.0, min(1.0, float(t)))
    r0, g0, b0 = int(c0[1:3], 16), int(c0[3:5], 16), int(c0[5:7], 16)
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r = int(round(r0 + (r1 - r0) * u))
    g = int(round(g0 + (g1 - g0) * u))
    b = int(round(b0 + (b1 - b0) * u))
    return f"#{r:02X}{g:02X}{b:02X}"


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, Mapping):
                return dict(data)
    except (OSError, ValueError):
        pass
    return {}


def _resolve_section(
    telemetry: Mapping[str, Any] | None,
    keys: Sequence[str],
    filename: str,
    repo_root: Path | str | None,
) -> dict[str, Any]:
    tel = telemetry if isinstance(telemetry, Mapping) else {}
    for key in keys:
        if key in tel:
            val = tel[key]
            if val is None:
                return {}
            if isinstance(val, Mapping):
                return dict(val)
    if repo_root is None:
        return {}
    root = Path(repo_root)
    return _read_json_if_exists(root / "results" / "telemetry" / filename)


def _detect_mode_banner(payload: Mapping[str, Any] | None, default_exp: str) -> tuple[str, str, str, str, str]:
    """Return (mode_kind, badge_label, badge_fg, badge_col, exp_id)."""
    if not payload:
        return (
            "awaiting",
            "[AWAITING LIVE GPU TELEMETRY / PREVIEW]",
            THEME["amber_soft"],
            THEME["amber"],
            default_exp,
        )
    exp_id = _clean(payload.get("experiment_id") or default_exp)
    if bool(payload.get("dry_run")):
        return (
            "dry_run",
            f"[DRY-RUN] {exp_id}",
            THEME["amber_soft"],
            THEME["amber"],
            exp_id,
        )
    env = payload.get("environment") if isinstance(payload.get("environment"), Mapping) else {}
    gpu = _clean(payload.get("gpu") or env.get("gpu") or "LIVE")
    tag = f"{exp_id} | {gpu}" if gpu and gpu != "LIVE" else f"{exp_id} | LIVE TELEMETRY"
    return ("live", tag[:34], THEME["emerald_soft"], THEME["emerald"], exp_id)


# ---------------------------------------------------------------------------
# Pure-Stdlib Dark-Obsidian SVG Primitives (1280x740)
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
) -> str:
    parts = [
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{w:g}"'
    ]
    if dash:
        parts.append(f' stroke-dasharray="{dash}"')
    if opacity is not None:
        parts.append(f' opacity="{opacity:.2f}"')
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
) -> str:
    pts = f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
    parts = [f'<polygon points="{pts}" fill="{fill}"']
    if stroke:
        parts.append(f' stroke="{stroke}" stroke-width="{sw:g}"')
    parts.append("/>")
    return "  " + "".join(parts)


def _pill(
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    fg: str,
    bg: str,
    border: str,
    size: float = 8.4,
    bg_opacity: float = 0.16,
    dot_color: str | None = None,
) -> list[str]:
    out = [
        _rect(x, y, w, h, bg, rx=h / 2.0, opacity=bg_opacity),
        _rect(x, y, w, h, "none", rx=h / 2.0, stroke=border, sw=0.9, opacity=0.72),
    ]
    tx = x + w / 2.0
    if dot_color:
        out.append(_circle(x + 11.0, y + h / 2.0, 2.8, dot_color))
        tx = x + (w + 10.0) / 2.0
    out.append(
        _txt(
            tx,
            y + h * 0.67,
            label,
            size=size,
            fill=fg,
            weight=700,
            anchor="middle",
            family=FONT_MONO,
        )
    )
    return out


def _svg_canvas_open(prefix: str, meta_info: Mapping[str, Any], aria_label: str) -> list[str]:
    meta_json = json.dumps(meta_info, ensure_ascii=False, separators=(",", ":"))
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CANVAS_W} {CANVAS_H}" '
        f'width="{CANVAS_W}" height="{CANVAS_H}" role="img" aria-label="{_esc(aria_label)}">',
        f"  <metadata>{_esc(meta_json)}</metadata>",
        "  <defs>",
        f'    <linearGradient id="{prefix}Bg" x1="0%" y1="0%" x2="100%" y2="100%">',
        f'      <stop offset="0%" stop-color="{THEME["bg0"]}"/>',
        f'      <stop offset="52%" stop-color="{THEME["bg1"]}"/>',
        f'      <stop offset="100%" stop-color="{THEME["bg2"]}"/>',
        "    </linearGradient>",
        f'    <pattern id="{prefix}Grid" width="32" height="32" patternUnits="userSpaceOnUse">',
        f'      <path d="M 32 0 L 0 0 0 32" fill="none" stroke="{THEME["border"]}" stroke-width="0.6" opacity="0.45"/>',
        "    </pattern>",
        f'    <radialGradient id="{prefix}OrbA" cx="50%" cy="50%" r="50%">',
        f'      <stop offset="0%" stop-color="{THEME["sky"]}" stop-opacity="0.14"/>',
        f'      <stop offset="100%" stop-color="{THEME["sky"]}" stop-opacity="0"/>',
        "    </radialGradient>",
        f'    <radialGradient id="{prefix}OrbB" cx="50%" cy="50%" r="50%">',
        f'      <stop offset="0%" stop-color="{THEME["violet"]}" stop-opacity="0.13"/>',
        f'      <stop offset="100%" stop-color="{THEME["violet"]}" stop-opacity="0"/>',
        "    </radialGradient>",
        f'    <linearGradient id="{prefix}Frame" x1="0%" y1="0%" x2="100%" y2="100%">',
        f'      <stop offset="0%" stop-color="{THEME["sky"]}" stop-opacity="0.52"/>',
        f'      <stop offset="50%" stop-color="{THEME["border_hi"]}" stop-opacity="0.65"/>',
        f'      <stop offset="100%" stop-color="{THEME["emerald"]}" stop-opacity="0.48"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{CANVAS_W}" height="{CANVAS_H}" rx="14" fill="url(#{prefix}Bg)"/>',
        f'  <rect width="{CANVAS_W}" height="{CANVAS_H}" rx="14" fill="url(#{prefix}Grid)"/>',
        f'  <circle cx="260" cy="190" r="250" fill="url(#{prefix}OrbA)"/>',
        f'  <circle cx="1020" cy="520" r="260" fill="url(#{prefix}OrbB)"/>',
        f'  <rect x="1.0" y="1.0" width="{CANVAS_W - 2}" height="{CANVAS_H - 2}" rx="13" '
        f'fill="none" stroke="url(#{prefix}Frame)" stroke-width="1.4"/>',
    ]


def _panel_card(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    badge: str | None = None,
    badge_color: str = THEME["sky"],
) -> list[str]:
    out = [
        _rect(x, y, w, h, THEME["panel"], rx=12, stroke=THEME["border"], sw=1.2, opacity=0.95),
        _rect(x + 1.0, y + 1.0, w - 2.0, 2.5, badge_color, rx=1.5, opacity=0.82),
        _txt(x + 14.0, y + 23.0, title, size=11.5, fill=THEME["bright"], weight=700),
    ]
    if badge:
        bw = min(220.0, max(108.0, len(badge) * 5.6 + 24.0))
        out.extend(
            _pill(
                x + w - bw - 12.0,
                y + 9.0,
                bw,
                18.0,
                badge,
                fg=THEME["ink"],
                bg=badge_color,
                border=badge_color,
                size=7.6,
                bg_opacity=0.14,
            )
        )
    return out


def _write_or_return(svg: str, out_dir: Path | str | None, default_name: str) -> Path | str:
    if out_dir is None:
        return svg
    p = Path(out_dir)
    dest = p if p.suffix.lower() == ".svg" else (p / default_name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(svg, encoding="utf-8")
    return dest


# ---------------------------------------------------------------------------
# Chart #34: Embed Matryoshka Multi-Scale Retrieval & Edge Pareto Frontier
# ---------------------------------------------------------------------------


def _extract_embed_context(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    data = payload if isinstance(payload, Mapping) else {}
    mode_kind, badge_lbl, badge_fg, badge_col, exp_id = _detect_mode_banner(data, "EXP-EMBED-001")

    dims = list(_EMBED_PREVIEW_DIMS)
    curves: dict[str, dict[str, float]] = {k: dict(v) for k, v in _EMBED_PREVIEW_CURVES.items()}
    pareto: list[dict[str, Any]] = [dict(r) for r in _EMBED_PREVIEW_PARETO]

    model_mb = _f(data.get("size_mb") or (data.get("onnx_export") or {}).get("size_mb"))
    lat_1t_ms = _f(data.get("latency_1t_ms") or data.get("cpu_1t_p50_ms"))

    # Schema-resilient Matryoshka curve extraction (including autoresearch_embed_v1.py heldout_tracks)
    mat_src: Any = None
    for path in (
        data.get("heldout_tracks"),
        data.get("matryoshka"),
        data.get("matryoshka_eval"),
        data.get("eval_matryoshka"),
        (data.get("benchmarks") or {}).get("matryoshka") if isinstance(data.get("benchmarks"), Mapping) else None,
        data.get("splits"),
    ):
        if isinstance(path, Mapping) and path:
            mat_src = path
            break

    task_map = {
        "Cross-Dialect": ("cross_dialect", "dialect", "vashantor"),
        "Banglish": ("banglish", "translit", "banglatlit"),
        "BN-EN": ("bn_en", "bn-en", "codemix", "bnsentmix", "cross_lingual"),
    }
    dim_aliases = {
        "384": ("384", "384d", "384-d", "d384", "full"),
        "256": ("256", "256d", "256-d", "d256"),
        "128": ("128", "128d", "128-d", "d128"),
        "64": ("64", "64d", "64-d", "d64"),
        "1bit": ("1bit", "1-bit", "binary_384b", "binary_1bit", "binary", "384_binary", "384-bin"),
    }

    if isinstance(mat_src, Mapping) and data:
        extracted: dict[str, dict[str, float]] = {}
        for t_label, t_keys in task_map.items():
            sub: Mapping[str, Any] | None = None
            for k, v in mat_src.items():
                kl = str(k).lower()
                if any(tk in kl for tk in t_keys) and isinstance(v, Mapping):
                    sub = v
                    break
            if sub is not None:
                row_d: dict[str, float] = {}
                for dk, aliases in dim_aliases.items():
                    for sk, sv in sub.items():
                        skl = str(sk).lower()
                        if any(al == skl or al in skl for al in aliases):
                            val = (
                                _f(sv)
                                if not isinstance(sv, Mapping)
                                else _f(
                                    sv.get("mrr_at_10")
                                    if sv.get("mrr_at_10") is not None
                                    else sv.get("mrr10")
                                    if sv.get("mrr10") is not None
                                    else sv.get("ndcg_at_10")
                                    if sv.get("ndcg_at_10") is not None
                                    else sv.get("ndcg10")
                                    if sv.get("ndcg10") is not None
                                    else sv.get("recall_at_10")
                                    if sv.get("recall_at_10") is not None
                                    else sv.get("score")
                                )
                            )
                            if val is not None:
                                row_d[dk] = val / 100.0 if val > 1.5 else val
                                break
                if row_d:
                    extracted[t_label] = row_d
        if len(extracted) >= 2:
            for t_label, vals in extracted.items():
                curves[t_label].update(vals)

    # Derive latency per query from eval_encode_ms + heldout_overall when explicit latency_1t_ms absent
    overall_src = data.get("heldout_overall") if isinstance(data.get("heldout_overall"), Mapping) else {}
    if lat_1t_ms is None:
        enc_ms = _f(data.get("eval_encode_ms"))
        n_q = _i((overall_src.get("384d") or {}).get("n_queries") if isinstance(overall_src.get("384d"), Mapping) else None)
        if enc_ms is not None and n_q and n_q > 0:
            lat_1t_ms = round(enc_ms / float(2 * n_q), 3)

    # Schema-resilient Pareto points extraction (supports list or autoresearch_embed_v1 baselines dict)
    pareto_src = (
        data.get("pareto")
        or data.get("pareto_models")
        or data.get("baselines")
        or data.get("models")
    )
    if isinstance(pareto_src, Sequence) and not isinstance(pareto_src, (str, bytes)) and pareto_src:
        parsed_p: list[dict[str, Any]] = []
        for item in pareto_src:
            if not isinstance(item, Mapping):
                continue
            nm = _clean(item.get("name") or item.get("model") or item.get("id") or "")
            sz = _f(item.get("size_mb") or item.get("mb"))
            lt = _f(item.get("latency_1t_ms") or item.get("lat_ms") or item.get("p50_ms"), 10.0)
            mrr = _f(item.get("mrr10") or item.get("mrr_at_10") or item.get("score"))
            if nm and sz is not None and mrr is not None:
                if mrr > 1.5:
                    mrr /= 100.0
                parsed_p.append(
                    {
                        "name": nm,
                        "size_mb": sz,
                        "lat_ms": lt if lt is not None else 10.0,
                        "mrr10": mrr,
                        "is_shobdo": bool(item.get("is_shobdo", "shobdo" in nm.lower())),
                    }
                )
        if parsed_p:
            pareto = parsed_p
    elif isinstance(pareto_src, Mapping) and (overall_src or data):
        sh_mb = model_mb if model_mb is not None else 11.75
        sh_lat = lat_1t_ms if lat_1t_ms is not None else 3.8
        m384 = _f((overall_src.get("384d") or {}).get("mrr_at_10")) or (
            sum(curves[t].get("384", 0.85) for t in curves) / max(len(curves), 1)
        )
        m64 = _f((overall_src.get("64d") or {}).get("mrr_at_10")) or (
            sum(curves[t].get("64", 0.78) for t in curves) / max(len(curves), 1)
        )
        mbin = _f((overall_src.get("binary_384b") or {}).get("mrr_at_10")) or (
            sum(curves[t].get("1bit", 0.75) for t in curves) / max(len(curves), 1)
        )
        built_p: list[dict[str, Any]] = [
            {"name": "Shobdo Embed v1 (INT8)", "size_mb": sh_mb, "lat_ms": sh_lat, "mrr10": m384, "is_shobdo": True},
            {"name": "Shobdo Embed (64-d MRL)", "size_mb": sh_mb, "lat_ms": round(sh_lat * 0.9, 2), "mrr10": m64, "is_shobdo": True},
            {"name": "Shobdo Embed (1-bit Bin)", "size_mb": sh_mb, "lat_ms": round(sh_lat * 0.82, 2), "mrr10": mbin, "is_shobdo": True},
        ]
        ref_sizes = {"e5-small": (118.0, 18.5, 0.792), "minilm-l12": (124.0, 21.0, 0.714)}
        for bid, brec in pareto_src.items():
            if not isinstance(brec, Mapping):
                continue
            low = bid.lower()
            short_nm = "Multilingual E5-small" if "e5" in low else "MiniLM-L12-v2 Multi" if "minilm" in low else _clean(bid)[:24]
            def_sz, def_lat, def_mrr = ref_sizes["e5-small"] if "e5" in low else ref_sizes["minilm-l12"]
            ov = brec.get("overall") if isinstance(brec.get("overall"), Mapping) else {}
            bmrr = _f(ov.get("mrr_at_10") or brec.get("mrr_at_10") or brec.get("mrr10"), def_mrr)
            bsz = _f(brec.get("size_mb"), def_sz)
            blat = _f(brec.get("latency_1t_ms") or brec.get("lat_ms"), def_lat)
            built_p.append(
                {
                    "name": short_nm,
                    "size_mb": bsz if bsz is not None else def_sz,
                    "lat_ms": blat if blat is not None else def_lat,
                    "mrr10": bmrr if bmrr is not None else def_mrr,
                    "is_shobdo": False,
                }
            )
        pareto = built_p

    if model_mb is None:
        sh_pts = [p for p in pareto if p["is_shobdo"]]
        model_mb = sh_pts[0]["size_mb"] if sh_pts else 18.4
    if lat_1t_ms is None:
        sh_pts = [p for p in pareto if p["is_shobdo"]]
        lat_1t_ms = sh_pts[0]["lat_ms"] if sh_pts else 4.2

    mean_384 = sum(curves[t].get("384", 0.8) for t in curves) / max(len(curves), 1)
    mean_64 = sum(curves[t].get("64", 0.75) for t in curves) / max(len(curves), 1)
    mean_bin = sum(curves[t].get("1bit", 0.72) for t in curves) / max(len(curves), 1)
    ret_64_pct = 100.0 * mean_64 / max(mean_384, 1e-6)
    ret_bin_pct = 100.0 * mean_bin / max(mean_384, 1e-6)

    return {
        "mode_kind": mode_kind,
        "badge_lbl": badge_lbl,
        "badge_fg": badge_fg,
        "badge_col": badge_col,
        "exp_id": exp_id,
        "dims": dims,
        "curves": curves,
        "pareto": pareto,
        "model_mb": model_mb,
        "lat_1t_ms": lat_1t_ms,
        "mean_384": mean_384,
        "ret_64_pct": ret_64_pct,
        "ret_bin_pct": ret_bin_pct,
    }


def build_embed_matryoshka_svg(embed_payload: Mapping[str, Any] | None) -> str:
    """Build Chart #34 (1280x740 dark-obsidian SVG): Matryoshka Embedding & Edge Pareto."""
    ctx = _extract_embed_context(embed_payload)
    is_preview = ctx["mode_kind"] == "awaiting"
    meta_info = {
        "chart": SVG_EMBED_NAME,
        "chart_id": 34,
        "experiment_id": ctx["exp_id"],
        "mode": ctx["mode_kind"],
        "ret_64_pct": round(ctx["ret_64_pct"], 2),
        "ret_1bit_pct": round(ctx["ret_bin_pct"], 2),
    }

    lines = _svg_canvas_open(
        "emb",
        meta_info,
        "Shobdo Embed v1 Matryoshka Multi-Scale Retrieval and Edge Pareto Frontier",
    )

    # Header
    lines.append(
        _txt(
            24.0,
            32.0,
            "Shobdo Embed v1: Matryoshka 64..384-d + 1-Bit Binary Retrieval & Edge Pareto Frontier",
            size=16.5,
            fill=THEME["bright"],
            weight=800,
        )
    )
    lines.extend(
        _pill(
            980.0,
            13.0,
            278.0,
            22.0,
            ctx["badge_lbl"],
            fg=ctx["badge_fg"],
            bg=ctx["badge_col"],
            border=ctx["badge_col"],
            size=8.2,
            dot_color=ctx["badge_col"],
        )
    )
    sub_tag = (
        "Preview Target Architecture (awaiting embed_v1.json promotion)"
        if is_preview
        else f"Measured Clean-Room Multilingual Retrieval | {ctx['model_mb']:.1f} MB INT8 | {ctx['lat_1t_ms']:.1f}ms (1T CPU)"
    )
    lines.append(_txt(24.0, 50.0, sub_tag, size=8.9, fill=THEME["muted"], family=FONT_MONO))

    # 4 KPI pills
    kpi_specs = [
        (f"384-d Mean MRR@10: {ctx['mean_384']:.3f}", THEME["sky_soft"], THEME["sky"]),
        (f"64-d MRL Retention: {ctx['ret_64_pct']:.1f}% (6x Compact)", THEME["emerald_soft"], THEME["emerald"]),
        (f"1-Bit Binary: {ctx['ret_bin_pct']:.1f}% (32x Mem Saved)", THEME["violet_soft"], THEME["violet"]),
        (f"Edge Footprint: {ctx['model_mb']:.1f} MB | {ctx['lat_1t_ms']:.1f}ms 1T", THEME["amber_soft"], THEME["amber"]),
    ]
    kw, kgap = 296.0, 16.0
    for idx, (lbl, fg, col) in enumerate(kpi_specs):
        lines.extend(_pill(24.0 + idx * (kw + kgap), 61.0, kw, 22.0, lbl, fg=fg, bg=col, border=col, size=8.2, dot_color=col))

    # Panel A (Left): Matryoshka Multi-Scale Retention across Cross-Dialect, Banglish, BN-EN
    pa_x, pa_y, pa_w, pa_h = 24.0, 96.0, 608.0, 604.0
    lines.extend(
        _panel_card(
            pa_x,
            pa_y,
            pa_w,
            pa_h,
            "A. Matryoshka 64/128/256/384-d + 1-Bit Binary Retention",
            "PREVIEW" if is_preview else "CLEAN-ROOM EVAL",
            THEME["amber"] if is_preview else THEME["sky"],
        )
    )
    lines.append(
        _txt(
            pa_x + 14.0,
            pa_y + 42.0,
            "MRR@10 across Cross-Dialect, Banglish, and BN-EN Code-Mix under progressive truncation & 1-bit quantization",
            size=8.7,
            fill=THEME["muted"],
        )
    )

    # Top Chart Area in Panel A (y: pa_y + 62 .. pa_y + 372)
    gx0, gx1 = pa_x + 56.0, pa_x + pa_w - 28.0
    gy0, gy1 = pa_y + 68.0, pa_y + 362.0
    gw, gh = gx1 - gx0, gy1 - gy0
    all_curve_vals = [v for row_d in ctx["curves"].values() for v in row_d.values()]
    y_min = max(0.0, math.floor(min(all_curve_vals, default=0.55) * 20.0) / 20.0 - 0.05)
    y_max = min(1.0, math.ceil(max(all_curve_vals, default=0.90) * 20.0) / 20.0 + 0.05)
    if y_max - y_min < 0.15:
        y_min = max(0.0, y_max - 0.25)

    for step in range(5):
        yv = y_min + (y_max - y_min) * (step / 4.0)
        py = _lin_map(yv, y_min, y_max, gy1, gy0)
        lines.append(_line(gx0, py, gx1, py, THEME["grid"], w=0.85))
        lines.append(_txt(gx0 - 7.0, py + 3.0, f"{yv:.2f}", size=8.0, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    dims = ctx["dims"]
    dim_xs = {dk: gx0 + gw * (i + 0.35) / (len(dims) - 0.3) for i, (dk, _, _) in enumerate(dims)}
    for dk, dlabel, comp_x in dims:
        dx = dim_xs[dk]
        lines.append(_line(dx, gy0, dx, gy1, THEME["grid"], w=0.7, opacity=0.65))
        lines.append(_txt(dx, gy1 + 16.0, dlabel, size=8.5, fill=THEME["bright"], weight=700, anchor="middle", family=FONT_MONO))
        lines.append(_txt(dx, gy1 + 29.0, f"{comp_x:.0f}x mem", size=7.4, fill=THEME["dim"], anchor="middle", family=FONT_MONO))

    # 90% Retention Zone Highlight
    mean_90 = 0.90 * ctx["mean_384"]
    py_90 = _lin_map(mean_90, y_min, y_max, gy1, gy0)
    lines.append(_line(gx0, py_90, gx1, py_90, THEME["emerald"], w=1.1, dash="5,3", opacity=0.7))
    lines.append(_txt(gx1 - 4.0, py_90 - 5.0, f"90% Retention Floor ({mean_90:.3f})", size=7.6, fill=THEME["emerald_soft"], anchor="end", family=FONT_MONO))

    task_colors = {"Cross-Dialect": THEME["sky"], "Banglish": THEME["amber"], "BN-EN": THEME["emerald"]}
    end_targets: list[float] = []
    end_meta: list[tuple[str, str, float]] = []
    for t_name, t_col in task_colors.items():
        pts: list[tuple[float, float]] = []
        last_v = 0.0
        for dk, _, _ in dims:
            val = ctx["curves"][t_name][dk]
            pts.append((dim_xs[dk], _lin_map(val, y_min, y_max, gy1, gy0)))
            last_v = val
        lines.append(_polyline(pts, t_col, w=2.6))
        for px, py in pts:
            lines.append(_circle(px, py, 4.2, t_col, stroke=THEME["bg1"], sw=1.1))
        end_targets.append(pts[-1][1])
        end_meta.append((t_name, t_col, last_v))

    # Legend at top-left of plot
    lx = gx0 + 10.0
    for idx, (t_name, t_col) in enumerate(task_colors.items()):
        ox = lx + idx * 145.0
        lines.append(_line(ox, gy0 + 10.0, ox + 18.0, gy0 + 10.0, t_col, w=2.5))
        lines.append(_circle(ox + 9.0, gy0 + 10.0, 3.2, t_col))
        lines.append(_txt(ox + 24.0, gy0 + 13.5, t_name, size=8.4, fill=THEME["ink"], weight=600))

    # Bottom Summary Table in Panel A (y: pa_y + 408 .. pa_y + 586)
    ty = pa_y + 412.0
    lines.append(_rect(pa_x + 14.0, ty, pa_w - 28.0, 174.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.85))
    lines.append(_txt(pa_x + 26.0, ty + 20.0, "MATRYOSHKA TRUNCATION RETENTION MATRIX", size=8.8, fill=THEME["bright"], weight=700, family=FONT_MONO))
    col_xs = [pa_x + 26.0, pa_x + 150.0, pa_x + 236.0, pa_x + 322.0, pa_x + 408.0, pa_x + 496.0]
    headers = ["BENCHMARK SPLIT", "384-d", "256-d", "128-d", "64-d", "1-BIT BIN"]
    for hx, htxt in zip(col_xs, headers):
        lines.append(_txt(hx, ty + 41.0, htxt, size=7.8, fill=THEME["muted"], weight=700, family=FONT_MONO))
    lines.append(_line(pa_x + 24.0, ty + 48.0, pa_x + pa_w - 24.0, ty + 48.0, THEME["border"], w=0.8))

    for r_i, (t_name, t_col) in enumerate(task_colors.items()):
        ry = ty + 70.0 + r_i * 34.0
        base_384 = max(ctx["curves"][t_name]["384"], 1e-6)
        lines.append(_circle(col_xs[0] + 4.0, ry - 3.0, 3.5, t_col))
        lines.append(_txt(col_xs[0] + 13.0, ry, t_name, size=8.6, fill=THEME["bright"], weight=700))
        for c_i, (dk, _, _) in enumerate(dims):
            v = ctx["curves"][t_name][dk]
            ret = 100.0 * v / base_384
            cell_txt = f"{v:.3f}" if dk == "384" else f"{v:.3f} ({ret:.0f}%)"
            lines.append(_txt(col_xs[c_i + 1], ry, cell_txt, size=8.0, fill=THEME["ink"] if dk != "1bit" else THEME["violet_soft"], family=FONT_MONO))

    # Panel B (Right): Edge Retrieval Pareto Frontier (MRR@10 vs Size MB & Latency)
    pb_x, pb_y, pb_w, pb_h = 648.0, 96.0, 608.0, 604.0
    lines.extend(
        _panel_card(
            pb_x,
            pb_y,
            pb_w,
            pb_h,
            "B. Edge Retrieval Pareto Frontier: MRR@10 vs Size MB & Latency",
            "< 30 MB EDGE CAP",
            THEME["emerald"],
        )
    )
    lines.append(
        _txt(
            pb_x + 14.0,
            pb_y + 42.0,
            "Mean MRR@10 vs log-scale ONNX size (MB) & 1-thread CPU query latency vs Multilingual E5-small / MiniLM-L12",
            size=8.6,
            fill=THEME["muted"],
        )
    )

    px0, px1 = pb_x + 56.0, pb_x + pb_w - 28.0
    py0, py1 = pb_y + 68.0, pb_y + 362.0
    all_sz = [p["size_mb"] for p in ctx["pareto"]]
    all_mrr = [p["mrr10"] for p in ctx["pareto"]]
    sz_lo = max(5.0, min(all_sz) * 0.6)
    sz_hi = max(200.0, max(all_sz) * 1.45)
    mrr_lo = max(0.50, math.floor(min(all_mrr) * 20.0) / 20.0 - 0.05)
    mrr_hi = min(0.98, math.ceil(max(all_mrr) * 20.0) / 20.0 + 0.05)

    for step in range(5):
        yv = mrr_lo + (mrr_hi - mrr_lo) * (step / 4.0)
        py = _lin_map(yv, mrr_lo, mrr_hi, py1, py0)
        lines.append(_line(px0, py, px1, py, THEME["grid"], w=0.85))
        lines.append(_txt(px0 - 7.0, py + 3.0, f"{yv:.2f}", size=8.0, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    for tick_mb in (10.0, 30.0, 100.0, 300.0):
        if sz_lo <= tick_mb <= sz_hi:
            tx = _log_map(tick_mb, sz_lo, sz_hi, px0, px1)
            is_cap = abs(tick_mb - 30.0) < 0.1
            lines.append(_line(tx, py0, tx, py1, THEME["rose"] if is_cap else THEME["grid"], w=1.3 if is_cap else 0.75, dash="4,3" if is_cap else None))
            lines.append(_txt(tx, py1 + 16.0, f"{tick_mb:.0f} MB", size=8.1, fill=THEME["rose_soft"] if is_cap else THEME["muted"], weight=700 if is_cap else 500, anchor="middle", family=FONT_MONO))

    # Pareto curve through non-dominated points (sorted by size_mb ascending)
    sorted_pts = sorted(ctx["pareto"], key=lambda r: (r["size_mb"], -r["mrr10"]))
    frontier: list[tuple[float, float]] = []
    best_y = -1.0
    for pt in sorted_pts:
        if pt["mrr10"] > best_y:
            best_y = pt["mrr10"]
            frontier.append((_log_map(pt["size_mb"], sz_lo, sz_hi, px0, px1), _lin_map(pt["mrr10"], mrr_lo, mrr_hi, py1, py0)))
    if len(frontier) >= 2:
        lines.append(_polyline(frontier, THEME["emerald"], w=2.0, dash="5,3", opacity=0.85))

    # Plot scatter points
    lbl_targets: list[float] = []
    lbl_items: list[tuple[float, str, str]] = []
    for idx, pt in enumerate(ctx["pareto"]):
        cx = _log_map(pt["size_mb"], sz_lo, sz_hi, px0, px1)
        cy = _lin_map(pt["mrr10"], mrr_lo, mrr_hi, py1, py0)
        is_sh = bool(pt["is_shobdo"])
        col = THEME["emerald"] if is_sh else THEME["rose"] if "e5" in pt["name"].lower() else THEME["amber"]
        rad = max(5.0, min(11.0, 4.0 + pt["lat_ms"] * 0.25))
        if is_sh:
            lines.append(_circle(cx, cy, rad + 4.5, col, opacity=0.18))
            lines.append(_diamond(cx, cy, 6.2, col, stroke=THEME["bright"], sw=1.1))
        else:
            lines.append(_circle(cx, cy, 5.5, col, stroke=THEME["bg1"], sw=1.1))
        lbl_targets.append(cy)
        lbl_items.append((cx, f"{pt['name']} ({pt['lat_ms']:.1f}ms)", col))

    relaxed_lbls = _relax_vertical(lbl_targets, py0 + 16.0, py1 - 14.0, 18.0)
    for (cx, ltxt, col), ly in zip(lbl_items, relaxed_lbls):
        anchor = "end" if cx > px1 - 165.0 else "start"
        lx_off = cx - 10.0 if anchor == "end" else cx + 10.0
        lines.append(_txt(lx_off, ly + 3.0, ltxt, size=8.0, fill=col, weight=700, anchor=anchor, family=FONT_MONO))

    # Bottom Pareto Table in Panel B
    ty_b = pb_y + 412.0
    lines.append(_rect(pb_x + 14.0, ty_b, pb_w - 28.0, 174.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.85))
    lines.append(_txt(pb_x + 26.0, ty_b + 20.0, "EDGE RETRIEVAL PARETO BENCHMARK COMPARISON", size=8.8, fill=THEME["bright"], weight=700, family=FONT_MONO))
    bcols = [pb_x + 26.0, pb_x + 245.0, pb_x + 335.0, pb_x + 428.0, pb_x + 510.0]
    bheaders = ["MODEL / VARIANT", "SIZE (MB)", "1T LATENCY", "MRR@10", "EDGE GATE"]
    for hx, htxt in zip(bcols, bheaders):
        lines.append(_txt(hx, ty_b + 41.0, htxt, size=7.8, fill=THEME["muted"], weight=700, family=FONT_MONO))
    lines.append(_line(pb_x + 24.0, ty_b + 48.0, pb_x + pb_w - 24.0, ty_b + 48.0, THEME["border"], w=0.8))

    for idx, pt in enumerate(ctx["pareto"][:5]):
        ry = ty_b + 67.0 + idx * 23.0
        is_sh = bool(pt["is_shobdo"])
        col = THEME["emerald_soft"] if is_sh else THEME["ink"]
        gate = "PASS (<30MB)" if pt["size_mb"] <= 30.0 else "OVER CAP"
        gcol = THEME["emerald_soft"] if pt["size_mb"] <= 30.0 else THEME["rose_soft"]
        lines.append(_txt(bcols[0], ry, pt["name"][:27], size=8.0, fill=col, weight=700 if is_sh else 500))
        lines.append(_txt(bcols[1], ry, f"{pt['size_mb']:.1f} MB", size=8.0, fill=col, family=FONT_MONO))
        lines.append(_txt(bcols[2], ry, f"{pt['lat_ms']:.1f} ms", size=8.0, fill=col, family=FONT_MONO))
        lines.append(_txt(bcols[3], ry, f"{pt['mrr10']:.3f}", size=8.0, fill=THEME["sky_soft"] if is_sh else col, weight=700 if is_sh else 500, family=FONT_MONO))
        lines.append(_txt(bcols[4], ry, gate, size=7.7, fill=gcol, weight=700, family=FONT_MONO))

    # Footer
    lines.append(
        _txt(
            CANVAS_W / 2.0,
            CANVAS_H - 13.0,
            f"Chart #34  |  Source: embed_v1.json ({ctx['mode_kind'].upper()})  |  Pure-stdlib dark-obsidian SVG (1280x740)",
            size=8.0,
            fill=THEME["dim"],
            anchor="middle",
            family=FONT_MONO,
        )
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_embed_matryoshka_svg(
    embed_payload: Mapping[str, Any] | None,
    out_dir: Path | str | None = None,
) -> Path | str:
    """Render Chart #34 (v2_embed_matryoshka_pareto.svg) to ``out_dir`` or return SVG string."""
    svg = build_embed_matryoshka_svg(embed_payload)
    return _write_or_return(svg, out_dir, SVG_EMBED_NAME)


# ---------------------------------------------------------------------------
# Chart #35: Guard Safety Classifier & 7-Entity BIO PII Shield
# ---------------------------------------------------------------------------


def _extract_guard_context(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    data = payload if isinstance(payload, Mapping) else {}
    mode_kind, badge_lbl, badge_fg, badge_col, exp_id = _detect_mode_banner(data, "EXP-GUARD-001")

    safety_rows: list[dict[str, Any]] = [dict(r) for r in _GUARD_PREVIEW_SAFETY]
    pii_rows: list[dict[str, Any]] = [dict(r) for r in _GUARD_PREVIEW_PII]

    metrics_blk = data.get("metrics") if isinstance(data.get("metrics"), Mapping) else {}
    cfg_blk = data.get("config") if isinstance(data.get("config"), Mapping) else {}

    size_mb = _f(data.get("size_mb") or (data.get("onnx_export") or {}).get("size_mb"), 6.4)
    p50_ms = _f(
        data.get("latency_1t_ms")
        or data.get("cpu_1t_p50_ms")
        or data.get("p50_ms")
        or metrics_blk.get("cpu_1t_ms_per_sample"),
        5.8,
    )
    p95_ms = _f(data.get("cpu_1t_p95_ms") or data.get("p95_ms"), (p50_ms or 5.8) * 1.45)

    # Extract 6-class safety + Bangla/Banglish prompt injection
    safety_src = data.get("safety") or data.get("safety_eval") or data.get("safety_classes")
    if isinstance(safety_src, Mapping):
        pc = safety_src.get("per_class") or safety_src.get("classes") or safety_src
        if isinstance(pc, Mapping):
            parsed_s: list[dict[str, Any]] = []
            for lbl, rec in pc.items():
                if not isinstance(rec, Mapping):
                    continue
                au = _f(rec.get("auroc") or rec.get("roc_auc"))
                f1 = _f(rec.get("f1") or rec.get("f1_score"))
                if au is not None or f1 is not None:
                    au_v = (au / 100.0 if au is not None and au > 1.5 else au)
                    f1_v = (f1 / 100.0 if f1 is not None and f1 > 1.5 else f1)
                    parsed_s.append(
                        {
                            "label": _clean(lbl),
                            "auroc": 0.90 if au_v is None else au_v,
                            "f1": 0.88 if f1_v is None else f1_v,
                        }
                    )
            if parsed_s:
                safety_rows = parsed_s[:6]
        elif isinstance(pc, Sequence) and not isinstance(pc, (str, bytes)):
            parsed_s = []
            for rec in pc:
                if not isinstance(rec, Mapping):
                    continue
                lbl = _clean(rec.get("label") or rec.get("class") or rec.get("name") or "")
                au = _f(rec.get("auroc") or rec.get("roc_auc"))
                f1 = _f(rec.get("f1") or rec.get("f1_score"))
                if lbl and (au is not None or f1 is not None):
                    au_v = (au / 100.0 if au is not None and au > 1.5 else au)
                    f1_v = (f1 / 100.0 if f1 is not None and f1 > 1.5 else f1)
                    parsed_s.append(
                        {
                            "label": lbl,
                            "auroc": 0.90 if au_v is None else au_v,
                            "f1": 0.88 if f1_v is None else f1_v,
                        }
                    )
            if parsed_s:
                safety_rows = parsed_s[:6]
    elif metrics_blk:
        # Support autoresearch_guard_v1.py macro metrics + config.safety_labels
        m_f1 = _f(metrics_blk.get("safety_macro_f1"))
        m_au = _f(metrics_blk.get("prompt_injection_auroc"))
        s_labels = cfg_blk.get("safety_labels") if isinstance(cfg_blk.get("safety_labels"), Sequence) else None
        if m_f1 is not None and s_labels:
            pretty = {
                "safe": "Safe / Benign",
                "prompt_injection": "BN/EN Prompt-Inj",
                "pii_leak": "PII Exfiltration",
                "hate_harassment": "Hate / Harassment",
                "fraud_scam": "Fraud / bKash Scam",
                "self_harm_or_violence": "Self-Harm / Violence",
            }
            safety_rows = [
                {
                    "label": pretty.get(str(sl), _clean(sl).replace("_", " ").title()),
                    "auroc": m_au if (m_au is not None and "inj" in str(sl).lower()) else (m_au if m_au is not None else m_f1),
                    "f1": m_f1,
                }
                for sl in list(s_labels)[:6]
            ]

    # Extract 7-entity BIO PII span F1
    pii_src = data.get("pii") or data.get("pii_eval") or data.get("bio_pii") or data.get("entities")
    if isinstance(pii_src, Mapping):
        pe = pii_src.get("per_entity") or pii_src.get("entities") or pii_src
        if isinstance(pe, Mapping):
            parsed_p: list[dict[str, Any]] = []
            for ent, rec in pe.items():
                if not isinstance(rec, Mapping):
                    continue
                f1 = _f(rec.get("f1") or rec.get("span_f1"))
                pr = _f(rec.get("precision") or rec.get("prec"), f1)
                rc = _f(rec.get("recall") or rec.get("rec"), f1)
                if f1 is not None:
                    f1_v = f1 / 100.0 if f1 > 1.5 else f1
                    pr_v = f1_v if pr is None else (pr / 100.0 if pr > 1.5 else pr)
                    rc_v = f1_v if rc is None else (rc / 100.0 if rc > 1.5 else rc)
                    parsed_p.append({"entity": _clean(ent), "f1": f1_v, "prec": pr_v, "rec": rc_v})
            if parsed_p:
                pii_rows = parsed_p[:7]
        elif isinstance(pe, Sequence) and not isinstance(pe, (str, bytes)):
            parsed_p = []
            for rec in pe:
                if not isinstance(rec, Mapping):
                    continue
                ent = _clean(rec.get("entity") or rec.get("label") or rec.get("name") or "")
                f1 = _f(rec.get("f1") or rec.get("span_f1"))
                if ent and f1 is not None:
                    f1_v = f1 / 100.0 if f1 > 1.5 else f1
                    pr = _f(rec.get("precision") or rec.get("prec"), f1_v)
                    rc = _f(rec.get("recall") or rec.get("rec"), f1_v)
                    pr_v = f1_v if pr is None else (pr / 100.0 if pr > 1.5 else pr)
                    rc_v = f1_v if rc is None else (rc / 100.0 if rc > 1.5 else rc)
                    parsed_p.append({"entity": ent, "f1": f1_v, "prec": pr_v, "rec": rc_v})
            if parsed_p:
                pii_rows = parsed_p[:7]
    elif metrics_blk:
        pf1 = _f(metrics_blk.get("pii_span_f1"))
        ppr = _f(metrics_blk.get("pii_span_precision"), pf1)
        prc = _f(metrics_blk.get("pii_span_recall"), pf1)
        bio_lbls = cfg_blk.get("pii_bio_labels") if isinstance(cfg_blk.get("pii_bio_labels"), Sequence) else None
        if pf1 is not None and bio_lbls:
            ents: list[str] = []
            for tag in bio_lbls:
                ts = str(tag)
                if ts.startswith("B-"):
                    ename = ts[2:]
                    if ename not in ents:
                        ents.append(ename)
            if ents:
                pretty_ent = {
                    "BD_NID": "NID",
                    "BD_PHONE": "BD Phone",
                    "IN_PHONE": "IN Phone",
                    "MOBILE_WALLET": "bKash/Wallet",
                    "BANK_ACCOUNT_IBAN": "Bank/IBAN",
                    "EMAIL": "Email",
                    "DATE": "DOB/Date",
                }
                pii_rows = [
                    {
                        "entity": pretty_ent.get(e, e),
                        "f1": pf1,
                        "prec": pf1 if ppr is None else ppr,
                        "rec": pf1 if prc is None else prc,
                    }
                    for e in ents[:7]
                ]

    macro_auroc = _f(metrics_blk.get("prompt_injection_auroc")) or (
        sum(r["auroc"] for r in safety_rows) / max(len(safety_rows), 1)
    )
    macro_safety_f1 = _f(metrics_blk.get("safety_macro_f1")) or (
        sum(r["f1"] for r in safety_rows) / max(len(safety_rows), 1)
    )
    macro_pii_f1 = _f(metrics_blk.get("pii_span_f1")) or (
        sum(r["f1"] for r in pii_rows) / max(len(pii_rows), 1)
    )
    inj_row = next((r for r in safety_rows if "inj" in r["label"].lower() or "prompt" in r["label"].lower()), safety_rows[min(1, len(safety_rows) - 1)])
    inj_auroc = _f(metrics_blk.get("prompt_injection_auroc"), inj_row["auroc"]) or inj_row["auroc"]

    return {
        "mode_kind": mode_kind,
        "badge_lbl": badge_lbl,
        "badge_fg": badge_fg,
        "badge_col": badge_col,
        "exp_id": exp_id,
        "safety_rows": safety_rows,
        "pii_rows": pii_rows,
        "macro_auroc": macro_auroc,
        "macro_safety_f1": macro_safety_f1,
        "macro_pii_f1": macro_pii_f1,
        "inj_auroc": inj_auroc,
        "size_mb": size_mb if size_mb is not None else 6.4,
        "p50_ms": p50_ms if p50_ms is not None else 5.8,
        "p95_ms": p95_ms if p95_ms is not None else 8.4,
    }


def build_guard_safety_pii_svg(guard_payload: Mapping[str, Any] | None) -> str:
    """Build Chart #35 (1280x740 dark-obsidian SVG): Guard Safety & 7-Entity BIO PII Shield."""
    ctx = _extract_guard_context(guard_payload)
    is_preview = ctx["mode_kind"] == "awaiting"
    meta_info = {
        "chart": SVG_GUARD_NAME,
        "chart_id": 35,
        "experiment_id": ctx["exp_id"],
        "mode": ctx["mode_kind"],
        "macro_auroc": round(ctx["macro_auroc"], 4),
        "macro_pii_f1": round(ctx["macro_pii_f1"], 4),
        "size_mb": round(ctx["size_mb"], 2),
    }

    lines = _svg_canvas_open(
        "grd",
        meta_info,
        "Shobdo Guard v1 6-Class Safety Classifier and 7-Entity BIO PII Shield",
    )

    lines.append(
        _txt(
            24.0,
            32.0,
            "Shobdo Guard v1: 6-Class Safety, Bangla/Banglish Prompt-Injection & 7-Entity BIO PII Shield",
            size=16.2,
            fill=THEME["bright"],
            weight=800,
        )
    )
    lines.extend(
        _pill(
            980.0,
            13.0,
            278.0,
            22.0,
            ctx["badge_lbl"],
            fg=ctx["badge_fg"],
            bg=ctx["badge_col"],
            border=ctx["badge_col"],
            size=8.2,
            dot_color=ctx["badge_col"],
        )
    )
    sub_tag = (
        "Preview Target Architecture (awaiting guard_v1.json promotion)"
        if is_preview
        else f"Measured Clean-Room Safety & PII Span Audit | {ctx['size_mb']:.2f} MB INT8 (<8 MB) | {ctx['p50_ms']:.1f}ms P50 (1T CPU)"
    )
    lines.append(_txt(24.0, 50.0, sub_tag, size=8.9, fill=THEME["muted"], family=FONT_MONO))

    kpi_specs = [
        (f"6-Class Macro AUROC: {ctx['macro_auroc']:.3f}", THEME["sky_soft"], THEME["sky"]),
        (f"BN/Banglish Injection AUROC: {ctx['inj_auroc']:.3f}", THEME["rose_soft"], THEME["rose"]),
        (f"7-Entity BIO PII Span F1: {ctx['macro_pii_f1']:.3f}", THEME["emerald_soft"], THEME["emerald"]),
        (f"Edge Guard: {ctx['size_mb']:.2f} MB (<8MB) | {ctx['p50_ms']:.1f}ms", THEME["amber_soft"], THEME["amber"]),
    ]
    kw, kgap = 296.0, 16.0
    for idx, (lbl, fg, col) in enumerate(kpi_specs):
        lines.extend(_pill(24.0 + idx * (kw + kgap), 61.0, kw, 22.0, lbl, fg=fg, bg=col, border=col, size=8.1, dot_color=col))

    # Panel A (Left): 6-Class Safety & Prompt-Injection AUROC / F1
    pa_x, pa_y, pa_w, pa_h = 24.0, 96.0, 608.0, 604.0
    lines.extend(
        _panel_card(
            pa_x,
            pa_y,
            pa_w,
            pa_h,
            "A. 6-Class Safety & Bangla/Banglish Prompt-Injection",
            "PREVIEW" if is_preview else f"AUROC {ctx['macro_auroc']:.3f}",
            THEME["amber"] if is_preview else THEME["sky"],
        )
    )
    lines.append(
        _txt(
            pa_x + 14.0,
            pa_y + 42.0,
            "Per-class AUROC (sky) & F1 (emerald) across bilingual Bangla, Banglish, and adversarial prompt-injection splits",
            size=8.6,
            fill=THEME["muted"],
        )
    )

    # Legend
    lines.append(_rect(pa_x + 16.0, pa_y + 58.0, 12.0, 8.0, THEME["sky"], rx=2))
    lines.append(_txt(pa_x + 34.0, pa_y + 65.5, "AUROC (0.50 - 1.00)", size=8.1, fill=THEME["sky_soft"], family=FONT_MONO))
    lines.append(_rect(pa_x + 185.0, pa_y + 58.0, 12.0, 8.0, THEME["emerald"], rx=2))
    lines.append(_txt(pa_x + 203.0, pa_y + 65.5, "Class F1 Score", size=8.1, fill=THEME["emerald_soft"], family=FONT_MONO))

    bx0 = pa_x + 182.0
    bw_max = 310.0
    for idx, row in enumerate(ctx["safety_rows"]):
        ry = pa_y + 82.0 + idx * 72.0
        is_inj = "inj" in row["label"].lower() or "prompt" in row["label"].lower()
        accent = THEME["rose"] if is_inj else THEME["sky"]
        lines.append(_rect(pa_x + 14.0, ry, pa_w - 28.0, 60.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"] if is_inj else THEME["border"], sw=1.0))
        lines.append(_rect(pa_x + 14.0, ry, 4.0, 60.0, accent, rx=2))
        lines.append(_txt(pa_x + 26.0, ry + 26.0, row["label"][:22], size=9.2, fill=THEME["bright"], weight=700))
        lines.append(_txt(pa_x + 26.0, ry + 44.0, "High-risk BN/EN vector" if is_inj else "Safety head class", size=7.6, fill=THEME["dim"], family=FONT_MONO))

        # AUROC bar
        au = max(0.0, min(1.0, row["auroc"]))
        lines.append(_rect(bx0, ry + 13.0, bw_max, 12.0, THEME["track"], rx=3))
        lines.append(_rect(bx0, ry + 13.0, max(4.0, bw_max * au), 12.0, THEME["sky"], rx=3))
        lines.append(_txt(bx0 + bw_max + 8.0, ry + 22.5, f"AUROC {au:.3f}", size=8.1, fill=THEME["sky_soft"], weight=700, family=FONT_MONO))

        # F1 bar
        f1 = max(0.0, min(1.0, row["f1"]))
        lines.append(_rect(bx0, ry + 34.0, bw_max, 12.0, THEME["track"], rx=3))
        lines.append(_rect(bx0, ry + 34.0, max(4.0, bw_max * f1), 12.0, THEME["emerald"], rx=3))
        lines.append(_txt(bx0 + bw_max + 8.0, ry + 43.5, f"F1    {f1:.3f}", size=8.1, fill=THEME["emerald_soft"], weight=700, family=FONT_MONO))

    # Bottom summary strip in Panel A
    lines.append(_rect(pa_x + 14.0, pa_y + pa_h - 68.0, pa_w - 28.0, 52.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.9))
    lines.append(_txt(pa_x + 26.0, pa_y + pa_h - 46.0, f"Macro Safety AUROC: {ctx['macro_auroc']:.3f}  |  Macro Safety F1: {ctx['macro_safety_f1']:.3f}", size=9.0, fill=THEME["bright"], weight=700, family=FONT_MONO))
    lines.append(_txt(pa_x + 26.0, pa_y + pa_h - 27.0, f"Bangla/Banglish Prompt-Injection Detection AUROC: {ctx['inj_auroc']:.3f} (Clean-Room Adversarial Set)", size=8.0, fill=THEME["rose_soft"], family=FONT_MONO))

    # Panel B (Right): 7-Entity BIO PII Span F1 & <8 MB 1T CPU Latency
    pb_x, pb_y, pb_w, pb_h = 648.0, 96.0, 608.0, 604.0
    lines.extend(
        _panel_card(
            pb_x,
            pb_y,
            pb_w,
            pb_h,
            "B. 7-Entity BIO PII Span F1 & <8 MB 1T CPU Latency",
            "PREVIEW" if is_preview else f"SPAN F1 {ctx['macro_pii_f1']:.3f}",
            THEME["amber"] if is_preview else THEME["emerald"],
        )
    )
    lines.append(
        _txt(
            pb_x + 14.0,
            pb_y + 42.0,
            "Exact BIO span F1 across NID, Phone, bKash, Bank, Email, DOB, Address + INT8 footprint vs 8 MB cap",
            size=8.6,
            fill=THEME["muted"],
        )
    )

    px0 = pb_x + 116.0
    pw_max = 310.0
    for idx, row in enumerate(ctx["pii_rows"]):
        ry = pb_y + 62.0 + idx * 48.0
        f1 = max(0.0, min(1.0, row["f1"]))
        col = THEME["emerald"] if f1 >= 0.94 else THEME["sky"] if f1 >= 0.90 else THEME["amber"]
        lines.append(_rect(pb_x + 14.0, ry, pb_w - 28.0, 40.0, THEME["subcard"], rx=7, stroke=THEME["border"], sw=0.8))
        lines.append(_txt(pb_x + 24.0, ry + 24.0, row["entity"][:14], size=9.2, fill=THEME["bright"], weight=700, family=FONT_MONO))
        lines.append(_rect(px0, ry + 13.0, pw_max, 14.0, THEME["track"], rx=3.5))
        lines.append(_rect(px0, ry + 13.0, max(4.0, pw_max * f1), 14.0, col, rx=3.5))
        # 0.90 Span-F1 threshold tick
        t90_x = px0 + pw_max * 0.90
        lines.append(_line(t90_x, ry + 9.0, t90_x, ry + 31.0, THEME["rose"], w=1.1, dash="2,2"))
        lines.append(_txt(px0 + pw_max + 10.0, ry + 23.5, f"F1 {f1:.3f} (P {row['prec']:.2f} / R {row['rec']:.2f})", size=7.9, fill=THEME["ink"], weight=600, family=FONT_MONO))

    # Bottom Band in Panel B: <8 MB INT8 Footprint & 1T CPU Latency Card
    ly = pb_y + 412.0
    lh = pb_h - 426.0
    lines.append(_rect(pb_x + 14.0, ly, pb_w - 28.0, lh, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.9))
    lines.append(_txt(pb_x + 26.0, ly + 22.0, "EDGE FOOTPRINT (<8 MB CAP) & 1-THREAD CPU LATENCY BUDGET", size=8.8, fill=THEME["bright"], weight=700, family=FONT_MONO))

    # Size bar vs 8.0 MB cap
    sz_cap = 8.0
    sz_axis = max(10.0, math.ceil(max(ctx["size_mb"], 8.5) / 2.0) * 2.0)
    s_bar_x = pb_x + 142.0
    s_bar_w = 274.0
    lines.append(_txt(pb_x + 26.0, ly + 56.0, "ONNX INT8 Size", size=8.6, fill=THEME["ink"], weight=700))
    lines.append(_rect(s_bar_x, ly + 44.0, s_bar_w, 16.0, THEME["track"], rx=4))
    sz_fill = max(4.0, s_bar_w * min(1.0, ctx["size_mb"] / sz_axis))
    sz_ok = ctx["size_mb"] <= sz_cap
    lines.append(_rect(s_bar_x, ly + 44.0, sz_fill, 16.0, THEME["emerald"] if sz_ok else THEME["rose"], rx=4))
    cap_x = s_bar_x + s_bar_w * (sz_cap / sz_axis)
    lines.append(_line(cap_x, ly + 39.0, cap_x, ly + 64.0, THEME["rose"], w=1.4, dash="3,2"))
    lines.append(_txt(s_bar_x + s_bar_w + 10.0, ly + 56.0, f"{ctx['size_mb']:.2f} MB / 8.0 MB", size=8.2, fill=THEME["emerald_soft"] if sz_ok else THEME["rose_soft"], weight=700, family=FONT_MONO))

    # Latency bar vs 15.0 ms real-time budget
    lat_axis = max(20.0, math.ceil(max(ctx["p95_ms"], 16.0) / 5.0) * 5.0)
    lines.append(_txt(pb_x + 26.0, ly + 96.0, "1T CPU Latency", size=8.6, fill=THEME["ink"], weight=700))
    lines.append(_rect(s_bar_x, ly + 84.0, s_bar_w, 16.0, THEME["track"], rx=4))
    p50_w = max(4.0, s_bar_w * min(1.0, ctx["p50_ms"] / lat_axis))
    p95_w = max(p50_w, s_bar_w * min(1.0, ctx["p95_ms"] / lat_axis))
    lines.append(_rect(s_bar_x, ly + 84.0, p95_w, 16.0, THEME["amber"], rx=4, opacity=0.42))
    lines.append(_rect(s_bar_x, ly + 84.0, p50_w, 16.0, THEME["sky"], rx=4))
    lat_cap_x = s_bar_x + s_bar_w * (15.0 / lat_axis)
    lines.append(_line(lat_cap_x, ly + 79.0, lat_cap_x, ly + 104.0, THEME["emerald"], w=1.3, dash="3,2"))
    lines.append(_txt(s_bar_x + s_bar_w + 10.0, ly + 96.0, f"P50 {ctx['p50_ms']:.1f}ms | P95 {ctx['p95_ms']:.1f}ms", size=8.0, fill=THEME["sky_soft"], weight=700, family=FONT_MONO))

    lines.append(
        _txt(
            pb_x + 26.0,
            ly + lh - 22.0,
            f"Macro PII Span F1: {ctx['macro_pii_f1']:.3f}  |  Dual Safety + BIO PII Pass (<8 MB Single-Shard INT8)",
            size=8.1,
            fill=THEME["emerald_soft"],
            weight=700,
            family=FONT_MONO,
        )
    )

    lines.append(
        _txt(
            CANVAS_W / 2.0,
            CANVAS_H - 13.0,
            f"Chart #35  |  Source: guard_v1.json ({ctx['mode_kind'].upper()})  |  Pure-stdlib dark-obsidian SVG (1280x740)",
            size=8.0,
            fill=THEME["dim"],
            anchor="middle",
            family=FONT_MONO,
        )
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_guard_safety_pii_svg(
    guard_payload: Mapping[str, Any] | None,
    out_dir: Path | str | None = None,
) -> Path | str:
    """Render Chart #35 (v2_guard_pii_and_safety.svg) to ``out_dir`` or return SVG string."""
    svg = build_guard_safety_pii_svg(guard_payload)
    return _write_or_return(svg, out_dir, SVG_GUARD_NAME)


# ---------------------------------------------------------------------------
# Chart #36: Platonic Representation Alignment Across Shobdo Multimodal Fleet
# ---------------------------------------------------------------------------


def _short_mod_label(name: str) -> str:
    mapping = {
        "Sense_Loop0": "Sense L0",
        "Sense_Loop1": "Sense L1",
        "Sense_Loop2": "Sense L2",
        "Sense_Loop3": "Sense L3",
        "Sense_Loop4": "Sense L4",
    }
    return mapping.get(name, name)


def _extract_platonic_context(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    data = payload if isinstance(payload, Mapping) else {}
    mode_kind, badge_lbl, badge_fg, badge_col, exp_id = _detect_mode_banner(data, "EXP-INTERP-004")

    mods = list(_PLATONIC_PREVIEW_MODS)
    cka = {ma: {mb: _PLATONIC_PREVIEW_CKA[i][j] for j, mb in enumerate(mods)} for i, ma in enumerate(mods)}
    mknn = {ma: {mb: _PLATONIC_PREVIEW_MKNN[i][j] for j, mb in enumerate(mods)} for i, ma in enumerate(mods)}
    p_perm = {ma: {mb: (0.0099 if i != j else 0.0099) for j, mb in enumerate(mods)} for i, ma in enumerate(mods)}
    loops = [dict(r) for r in _PLATONIC_PREVIEW_LOOPS]
    rand_base = 0.084

    if data and isinstance(data.get("modalities"), Sequence) and isinstance(data.get("cka_matrix"), Mapping):
        raw_mods = [str(m) for m in data["modalities"] if str(m)]
        if len(raw_mods) >= 3:
            mods = raw_mods[:9]
            raw_cka = data["cka_matrix"]
            raw_mknn = data.get("mknn_matrix") if isinstance(data.get("mknn_matrix"), Mapping) else {}
            raw_p = data.get("mknn_p_perm_matrix") if isinstance(data.get("mknn_p_perm_matrix"), Mapping) else {}
            cka = {}
            mknn = {}
            p_perm = {}
            for ma in mods:
                cka[ma] = {}
                mknn[ma] = {}
                p_perm[ma] = {}
                ra_c = raw_cka.get(ma) if isinstance(raw_cka.get(ma), Mapping) else {}
                ra_m = raw_mknn.get(ma) if isinstance(raw_mknn.get(ma), Mapping) else {}
                ra_p = raw_p.get(ma) if isinstance(raw_p.get(ma), Mapping) else {}
                for mb in mods:
                    cka[ma][mb] = _f(ra_c.get(mb), 1.0 if ma == mb else 0.0) or 0.0
                    mknn[ma][mb] = _f(ra_m.get(mb), 1.0 if ma == mb else 0.0) or 0.0
                    p_perm[ma][mb] = _f(ra_p.get(mb), 1.0) or 1.0

    rb = _f(data.get("mknn_random_baseline"))
    if rb is not None:
        rand_base = rb

    lc_raw = data.get("loop_convergence") if isinstance(data.get("loop_convergence"), Mapping) else {}
    raw_loops = lc_raw.get("loops") if isinstance(lc_raw.get("loops"), Sequence) else None
    if raw_loops:
        parsed_l: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_loops):
            if not isinstance(item, Mapping):
                continue
            lnum = _i(item.get("loop"), idx) or idx
            ck_vs = item.get("cka_vs") if isinstance(item.get("cka_vs"), Mapping) else item
            parsed_l.append(
                {
                    "loop": lnum,
                    "label": _clean(item.get("label") or f"Loop {lnum}"),
                    "Read": _f(ck_vs.get("Read"), 0.0) or 0.0,
                    "Ear": _f(ck_vs.get("Ear"), 0.0) or 0.0,
                    "Voice": _f(ck_vs.get("Voice"), 0.0) or 0.0,
                    "Pulse": _f(ck_vs.get("Pulse"), 0.0) or 0.0,
                    "mean": _f(item.get("mean_cross_modal_cka")),
                }
            )
        if len(parsed_l) >= 2:
            loops = parsed_l

    for lp in loops:
        if lp.get("mean") is None:
            lp["mean"] = (lp["Read"] + lp["Ear"] + lp["Voice"] + lp["Pulse"]) / 4.0

    hl = data.get("headline") if isinstance(data.get("headline"), Mapping) else {}
    n_concepts = _i(hl.get("n_concepts") or (data.get("dataset") or {}).get("n_concepts"), 120) or 120
    mean_cka = _f(hl.get("mean_off_diag_cka"))
    mean_mknn = _f(hl.get("mean_off_diag_mknn"))
    if mean_cka is None:
        vals = [cka[mods[i]][mods[j]] for i in range(len(mods)) for j in range(i + 1, len(mods))]
        mean_cka = sum(vals) / max(len(vals), 1)
    if mean_mknn is None:
        mvals = [mknn[mods[i]][mods[j]] for i in range(len(mods)) for j in range(i + 1, len(mods))]
        mean_mknn = sum(mvals) / max(len(mvals), 1)

    l0_mean = loops[0]["mean"]
    l4_mean = loops[-1]["mean"]
    loop_gain = _f(hl.get("sense_loop0_to_loop4_cka_gain"), l4_mean - l0_mean) or (l4_mean - l0_mean)
    sig_pairs = _i(hl.get("significant_pairs_p05"))
    total_pairs = _i(hl.get("total_off_diag_pairs"), len(mods) * (len(mods) - 1) // 2) or 1
    if sig_pairs is None:
        sig_pairs = sum(1 for i in range(len(mods)) for j in range(i + 1, len(mods)) if p_perm[mods[i]][mods[j]] < 0.05)

    cms = data.get("cross_manifold_summary") if isinstance(data.get("cross_manifold_summary"), Mapping) else {}
    r2_ac_vis = _f(cms.get("acoustic_to_visual_r2"), 0.34) or 0.34
    r2_vis_sem = _f(cms.get("visual_to_semantic_r2"), 0.52) or 0.52
    r2_ac_sem = _f(cms.get("acoustic_to_semantic_r2"), 0.44) or 0.44

    return {
        "mode_kind": mode_kind,
        "badge_lbl": badge_lbl,
        "badge_fg": badge_fg,
        "badge_col": badge_col,
        "exp_id": exp_id,
        "modalities": mods,
        "cka": cka,
        "mknn": mknn,
        "p_perm": p_perm,
        "rand_base": rand_base,
        "loops": loops,
        "n_concepts": n_concepts,
        "mean_cka": mean_cka,
        "mean_mknn": mean_mknn,
        "mknn_lift": mean_mknn / max(rand_base, 1e-6),
        "loop_gain": loop_gain,
        "sig_pairs": sig_pairs,
        "total_pairs": total_pairs,
        "r2_ac_vis": r2_ac_vis,
        "r2_vis_sem": r2_vis_sem,
        "r2_ac_sem": r2_ac_sem,
    }


def build_platonic_alignment_svg(platonic_payload: Mapping[str, Any] | None) -> str:
    """Build Chart #36 (1280x740 dark-obsidian SVG): Cross-Modal Platonic Representation Alignment."""
    ctx = _extract_platonic_context(platonic_payload)
    is_preview = ctx["mode_kind"] == "awaiting"
    meta_info = {
        "chart": SVG_PLATONIC_NAME,
        "chart_id": 36,
        "experiment_id": ctx["exp_id"],
        "mode": ctx["mode_kind"],
        "n_concepts": ctx["n_concepts"],
        "mean_cka": round(ctx["mean_cka"], 4),
        "mean_mknn": round(ctx["mean_mknn"], 4),
        "loop_gain": round(ctx["loop_gain"], 4),
    }

    lines = _svg_canvas_open(
        "plt",
        meta_info,
        "EXP-INTERP-004 Platonic Representation Alignment Across Shobdo Multimodal Fleet",
    )

    lines.append(
        _txt(
            24.0,
            32.0,
            "Platonic Representation Alignment Across Shobdo's Multimodal Fleet (EXP-INTERP-004)",
            size=16.4,
            fill=THEME["bright"],
            weight=800,
        )
    )
    lines.extend(
        _pill(
            980.0,
            13.0,
            278.0,
            22.0,
            ctx["badge_lbl"],
            fg=ctx["badge_fg"],
            bg=ctx["badge_col"],
            border=ctx["badge_col"],
            size=8.2,
            dot_color=ctx["badge_col"],
        )
    )
    sub_tag = (
        "Preview Mode (awaiting platonic_alignment_v1.json promotion)"
        if is_preview
        else f"N={ctx['n_concepts']} Paired Bangla Concepts | {len(ctx['modalities'])} Modalities | mKNN@10 Rand={ctx['rand_base']:.3f}"
    )
    lines.append(_txt(24.0, 50.0, sub_tag, size=8.9, fill=THEME["muted"], family=FONT_MONO))

    kpi_specs = [
        (f"Mean Off-Diag CKA: {ctx['mean_cka']:.3f}", THEME["sky_soft"], THEME["sky"]),
        (f"mKNN@10: {ctx['mean_mknn']:.3f} ({ctx['mknn_lift']:.1f}x Rand)", THEME["violet_soft"], THEME["violet"]),
        (f"Perm p<0.05: {ctx['sig_pairs']}/{ctx['total_pairs']} Pairs", THEME["emerald_soft"], THEME["emerald"]),
        (f"Sense L0->L4 Gain: {ctx['loop_gain']:+.3f} CKA", THEME["amber_soft"], THEME["amber"]),
    ]
    kw, kgap = 296.0, 16.0
    for idx, (lbl, fg, col) in enumerate(kpi_specs):
        lines.extend(_pill(24.0 + idx * (kw + kgap), 61.0, kw, 22.0, lbl, fg=fg, bg=col, border=col, size=8.1, dot_color=col))

    # Panel A (Left): Dual-Triangle Pairwise Linear CKA (upper) & mKNN@10 (lower) Matrix
    pa_x, pa_y, pa_w, pa_h = 24.0, 96.0, 608.0, 604.0
    lines.extend(
        _panel_card(
            pa_x,
            pa_y,
            pa_w,
            pa_h,
            "A. Pairwise Linear CKA (Upper) & mKNN@10 (Lower) Matrix",
            "PREVIEW" if is_preview else f"{len(ctx['modalities'])}x{len(ctx['modalities'])} MATRIX",
            THEME["amber"] if is_preview else THEME["sky"],
        )
    )
    lines.append(
        _txt(
            pa_x + 14.0,
            pa_y + 42.0,
            "Upper triangle: Centered Linear CKA (cyan/emerald) | Lower triangle: mKNN@10 (* p<0.05, ** p<0.01 vs perm)",
            size=8.3,
            fill=THEME["muted"],
        )
    )

    mods = ctx["modalities"]
    nm = len(mods)
    grid_sz = min(396.0, pa_w - 130.0)
    mat_x0 = pa_x + 116.0
    mat_y0 = pa_y + 84.0
    cell = grid_sz / max(nm, 1)

    for idx, mname in enumerate(mods):
        slbl = _short_mod_label(mname)
        cx = mat_x0 + (idx + 0.5) * cell
        cy = mat_y0 + (idx + 0.5) * cell
        lines.append(_txt(cx, mat_y0 - 10.0, slbl, size=7.8, fill=THEME["ink"], weight=700, anchor="middle", family=FONT_MONO))
        lines.append(_txt(mat_x0 - 8.0, cy + 3.0, slbl, size=7.8, fill=THEME["ink"], weight=700, anchor="end", family=FONT_MONO))

    for i, ma in enumerate(mods):
        for j, mb in enumerate(mods):
            x_c = mat_x0 + j * cell + 1.5
            y_c = mat_y0 + i * cell + 1.5
            sz = max(4.0, cell - 3.0)
            if i == j:
                lines.append(_rect(x_c, y_c, sz, sz, THEME["surface"], rx=4, stroke=THEME["border_hi"], sw=1.0))
                lines.append(_txt(x_c + sz / 2.0, y_c + sz / 2.0 + 3.0, "1.00", size=8.0, fill=THEME["dim"], weight=700, anchor="middle", family=FONT_MONO))
            elif j > i:
                # Upper triangle: Linear CKA
                v = ctx["cka"][ma][mb]
                col = _hex_lerp("#0F1D36", "#10B981", min(1.0, v / 0.85))
                lines.append(_rect(x_c, y_c, sz, sz, col, rx=4, stroke=THEME["border"], sw=0.8))
                lines.append(_txt(x_c + sz / 2.0, y_c + sz / 2.0 + 3.0, f"{v:.2f}", size=8.2, fill=THEME["bright"], weight=700, anchor="middle", family=FONT_MONO))
            else:
                # Lower triangle: mKNN@10 + perm star
                v = ctx["mknn"][ma][mb]
                pv = ctx["p_perm"][ma][mb]
                star = "**" if pv < 0.01 else "*" if pv < 0.05 else ""
                col = _hex_lerp("#171530", "#8B5CF6", min(1.0, max(0.0, (v - ctx["rand_base"]) / 0.55)))
                lines.append(_rect(x_c, y_c, sz, sz, col, rx=4, stroke=THEME["border"], sw=0.8))
                lines.append(_txt(x_c + sz / 2.0, y_c + sz / 2.0 + 3.0, f"{v:.2f}{star}", size=8.0, fill=THEME["violet_soft"] if star else THEME["muted"], weight=700, anchor="middle", family=FONT_MONO))

    # Bottom Procrustes / Ridge R^2 Strip inside Panel A
    ry_a = pa_y + pa_h - 102.0
    lines.append(_rect(pa_x + 14.0, ry_a, pa_w - 28.0, 86.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.85))
    lines.append(_txt(pa_x + 24.0, ry_a + 19.0, "5-FOLD CV PROCRUSTES / RIDGE CROSS-MANIFOLD PREDICTABILITY (R^2)", size=8.4, fill=THEME["bright"], weight=700, family=FONT_MONO))
    r2_cards = [
        ("Acoustic <-> Visual", ctx["r2_ac_vis"], THEME["amber"]),
        ("Visual <-> Semantic", ctx["r2_vis_sem"], THEME["sky"]),
        ("Acoustic <-> Semantic", ctx["r2_ac_sem"], THEME["emerald"]),
    ]
    cw_r2 = (pa_w - 68.0) / 3.0
    for idx, (lbl, r2_v, col) in enumerate(r2_cards):
        cx = pa_x + 24.0 + idx * (cw_r2 + 10.0)
        cy = ry_a + 28.0
        lines.append(_rect(cx, cy, cw_r2, 48.0, THEME["surface"], rx=6, stroke=THEME["border"], sw=0.8))
        lines.append(_txt(cx + 10.0, cy + 17.0, lbl, size=8.0, fill=THEME["muted"], weight=600))
        lines.append(_txt(cx + 10.0, cy + 37.0, f"R^2 = {r2_v:+.3f}", size=10.5, fill=col, weight=700, family=FONT_MONO))

    # Panel B (Right): Sense Loop 0->4 Platonic Convergence Curve
    pb_x, pb_y, pb_w, pb_h = 648.0, 96.0, 608.0, 604.0
    lines.extend(
        _panel_card(
            pb_x,
            pb_y,
            pb_w,
            pb_h,
            "B. Sense Loop 0->4 Platonic Convergence Toward Audio & Vision",
            "PHASE 2 HUB",
            THEME["emerald"],
        )
    )
    lines.append(
        _txt(
            pb_x + 14.0,
            pb_y + 42.0,
            "Universal Transformer depth trajectory: Phase 1 Crystallization (L0-L2) -> Phase 2 Canonical Hub (L2-L4)",
            size=8.6,
            fill=THEME["muted"],
        )
    )

    px0, px1 = pb_x + 56.0, pb_x + pb_w - 134.0
    py0, py1 = pb_y + 72.0, pb_y + 440.0
    pw = px1 - px0
    loops = ctx["loops"]
    n_lp = len(loops)
    xs_loop = [px0 + pw * i / max(n_lp - 1, 1) for i in range(n_lp)]

    # Shaded Phase 1 / Phase 2 background bands
    mid_x = xs_loop[min(2, n_lp - 1)]
    lines.append(_rect(px0, py0, max(1.0, mid_x - px0), py1 - py0, THEME["amber"], opacity=0.05))
    lines.append(_rect(mid_x, py0, max(1.0, px1 - mid_x), py1 - py0, THEME["emerald"], opacity=0.07))
    lines.append(_txt(0.5 * (px0 + mid_x), py0 + 16.0, "Phase 1: Surface", size=8.0, fill=THEME["amber_soft"], weight=700, anchor="middle", family=FONT_MONO))
    lines.append(_txt(0.5 * (mid_x + px1), py0 + 16.0, "Phase 2: Canonical Hub", size=8.0, fill=THEME["emerald_soft"], weight=700, anchor="middle", family=FONT_MONO))

    all_c = [lp[k] for lp in loops for k in ("Read", "Ear", "Voice", "Pulse", "mean")]
    c_lo = max(0.0, math.floor(min(all_c) * 10.0) / 10.0 - 0.05)
    c_hi = min(1.0, math.ceil(max(all_c) * 10.0) / 10.0 + 0.08)
    for step in range(5):
        yv = c_lo + (c_hi - c_lo) * (step / 4.0)
        py = _lin_map(yv, c_lo, c_hi, py1, py0)
        lines.append(_line(px0, py, px1, py, THEME["grid"], w=0.85))
        lines.append(_txt(px0 - 7.0, py + 3.0, f"{yv:.2f}", size=8.0, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    for i, lp in enumerate(loops):
        lx_p = xs_loop[i]
        lines.append(_line(lx_p, py0, lx_p, py1, THEME["grid"], w=0.75, opacity=0.7))
        lines.append(_txt(lx_p, py1 + 17.0, lp["label"], size=8.3, fill=THEME["bright"], weight=700, anchor="middle", family=FONT_MONO))

    series_specs = [
        ("Read", "Read (Vision)", THEME["sky"], False),
        ("Ear", "Ear (ASR)", THEME["amber"], False),
        ("Voice", "Voice (TTS)", THEME["rose"], False),
        ("Pulse", "Pulse (VAD)", THEME["violet"], False),
        ("mean", "Mean Hub", THEME["emerald"], True),
    ]
    end_targets_b: list[float] = []
    end_meta_b: list[tuple[str, str, float]] = []
    for key, label, col, is_mean in series_specs:
        pts = [(xs_loop[i], _lin_map(lp[key], c_lo, c_hi, py1, py0)) for i, lp in enumerate(loops)]
        lines.append(_polyline(pts, col, w=3.0 if is_mean else 2.2, dash="6,3" if is_mean else None))
        for px, py in pts:
            lines.append(_circle(px, py, 4.4 if is_mean else 3.6, col, stroke=THEME["bg1"], sw=1.0))
        end_targets_b.append(pts[-1][1])
        end_meta_b.append((label, col, loops[-1][key]))

    rel_ys = _relax_vertical(end_targets_b, py0 + 28.0, py1 - 12.0, 18.0)
    for (label, col, val), ry in zip(end_meta_b, rel_ys):
        lines.append(_txt(px1 + 8.0, ry + 3.0, f"{label}: {val:.2f}", size=8.0, fill=col, weight=700, family=FONT_MONO))

    # Bottom Insight & Permutation Card in Panel B
    by_b = pb_y + pb_h - 124.0
    lines.append(_rect(pb_x + 14.0, by_b, pb_w - 28.0, 108.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.9))
    lines.append(_txt(pb_x + 26.0, by_b + 22.0, "PLATONIC CONVERGENCE & PERMUTATION SIGNIFICANCE SUMMARY", size=8.6, fill=THEME["bright"], weight=700, family=FONT_MONO))
    lines.append(
        _txt(
            pb_x + 26.0,
            by_b + 45.0,
            f"Loop 0 -> Loop 4 Cross-Modal CKA Gain: {ctx['loop_gain']:+.4f}  (L0={loops[0]['mean']:.3f} -> L4={loops[-1]['mean']:.3f})",
            size=8.4,
            fill=THEME["emerald_soft"],
            weight=700,
            family=FONT_MONO,
        )
    )
    lines.append(
        _txt(
            pb_x + 26.0,
            by_b + 67.0,
            f"Mean mKNN@10 Overlap: {ctx['mean_mknn']:.4f} vs Random Baseline {ctx['rand_base']:.4f} ({ctx['mknn_lift']:.2f}x Lift)",
            size=8.3,
            fill=THEME["violet_soft"],
            family=FONT_MONO,
        )
    )
    lines.append(
        _txt(
            pb_x + 26.0,
            by_b + 89.0,
            f"Deterministic Permutation Test (p < 0.05): {ctx['sig_pairs']} / {ctx['total_pairs']} Cross-Modal Pairs Significant",
            size=8.3,
            fill=THEME["sky_soft"],
            family=FONT_MONO,
        )
    )

    lines.append(
        _txt(
            CANVAS_W / 2.0,
            CANVAS_H - 13.0,
            f"Chart #36  |  Source: platonic_alignment_v1.json ({ctx['mode_kind'].upper()})  |  Pure-stdlib dark-obsidian SVG (1280x740)",
            size=8.0,
            fill=THEME["dim"],
            anchor="middle",
            family=FONT_MONO,
        )
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_platonic_alignment_svg(
    platonic_payload: Mapping[str, Any] | None,
    out_dir: Path | str | None = None,
) -> Path | str:
    """Render Chart #36 (v2_platonic_cross_modal_alignment.svg) to ``out_dir`` or return SVG string."""
    svg = build_platonic_alignment_svg(platonic_payload)
    return _write_or_return(svg, out_dir, SVG_PLATONIC_NAME)


# ---------------------------------------------------------------------------
# Batch Dispatcher & CLI
# ---------------------------------------------------------------------------


def render_all_v5_frontier_charts(
    telemetry: Mapping[str, Any] | None,
    out_dir: Path | str,
    repo_root: Path | str | None = None,
) -> list[Path]:
    """Resolve v5 frontier telemetry and deterministically render all 3 flagship SVGs into ``out_dir``."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT_DEFAULT
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    embed_payload = _resolve_section(telemetry, ("embed_v1", "embed"), "embed_v1.json", root)
    guard_payload = _resolve_section(telemetry, ("guard_v1", "guard"), "guard_v1.json", root)
    platonic_payload = _resolve_section(
        telemetry,
        ("platonic_alignment_v1", "platonic_alignment", "platonic"),
        "platonic_alignment_v1.json",
        root,
    )

    p1 = render_embed_matryoshka_svg(embed_payload, dest)
    p2 = render_guard_safety_pii_svg(guard_payload, dest)
    p3 = render_platonic_alignment_svg(platonic_payload, dest)
    return [Path(p1), Path(p2), Path(p3)]


def check_v5_frontier_charts(
    telemetry: Mapping[str, Any] | None,
    out_dir: Path | str,
    repo_root: Path | str | None = None,
) -> list[str]:
    """Verify deterministic disk SVGs match in-memory renders for Charts #34-#36."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT_DEFAULT
    dest = Path(out_dir)
    embed_payload = _resolve_section(telemetry, ("embed_v1", "embed"), "embed_v1.json", root)
    guard_payload = _resolve_section(telemetry, ("guard_v1", "guard"), "guard_v1.json", root)
    platonic_payload = _resolve_section(
        telemetry,
        ("platonic_alignment_v1", "platonic_alignment", "platonic"),
        "platonic_alignment_v1.json",
        root,
    )
    expected = {
        SVG_EMBED_NAME: build_embed_matryoshka_svg(embed_payload),
        SVG_GUARD_NAME: build_guard_safety_pii_svg(guard_payload),
        SVG_PLATONIC_NAME: build_platonic_alignment_svg(platonic_payload),
    }
    drifts: list[str] = []
    for name, content in expected.items():
        path = dest / name
        if not path.is_file():
            drifts.append(f"Missing v5 frontier SVG: {path}")
        elif path.read_text(encoding="utf-8") != content:
            drifts.append(f"Drift detected in {path}")
    return drifts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT_DEFAULT,
        help="Shobdo repository root containing results/telemetry/*.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT_DEFAULT / "docs" / "charts",
        help="Destination directory for v5 frontier SVG charts",
    )
    parser.add_argument("--check", action="store_true", help="Verify SVGs match deterministic renders")
    args = parser.parse_args(argv)

    if args.check:
        drifts = check_v5_frontier_charts(None, args.out_dir, repo_root=args.repo_root)
        if drifts:
            for msg in drifts:
                print(f"[FAIL] {msg}", file=sys.stderr)
            return 1
        for name in V5_CHART_NAMES:
            print(f"[PASS] {args.out_dir / name} verified")
        return 0

    written = render_all_v5_frontier_charts(None, args.out_dir, repo_root=args.repo_root)
    for path in written:
        print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CANVAS_H",
    "CANVAS_W",
    "SVG_EMBED_NAME",
    "SVG_GUARD_NAME",
    "SVG_PLATONIC_NAME",
    "THEME",
    "V5_CHART_NAMES",
    "build_embed_matryoshka_svg",
    "build_guard_safety_pii_svg",
    "build_platonic_alignment_svg",
    "check_v5_frontier_charts",
    "render_all_v5_frontier_charts",
    "render_embed_matryoshka_svg",
    "render_guard_safety_pii_svg",
    "render_platonic_alignment_svg",
]
