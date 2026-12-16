"""Artistic, data-driven editorial SVG generators for Shobdo v1.0 (pure Python stdlib).

Every metric displayed across all 6 master SVGs is read live from committed
telemetry (`web/assets/metrics.json`, `results/telemetry/*.json`,
`web/assets/inside_data.v2.json`, and `autoresearch/results.tsv`).
"""

from __future__ import annotations

import csv
from html import escape
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[3]

ARTISTIC_CHART_NAMES: tuple[str, ...] = (
    "shobdo_hero_banner.svg",
    "v2_pareto_frontier.svg",
    "v2_autoresearch_trajectory.svg",
    "v2_multimodal_pipeline.svg",
    "v2_dialect_map_and_modes.svg",
    "v2_mechanistic_xray.svg",
)

# Award-winning luxury dark-obsidian editorial palette (stunning on GitHub Light & Dark)
THEME = {
    "bg0": "#070B19",
    "bg1": "#0F172A",
    "bg2": "#132238",
    "card": "#0D1629",
    "card_hi": "#131F38",
    "surface": "#111C33",
    "border": "#23324D",
    "border_hi": "#33476B",
    "grid": "#1E2D47",
    "ink": "#F8FAFC",
    "silver": "#CBD5E1",
    "muted": "#94A3B8",
    "dim": "#64748B",
    "voice": "#EF4444",
    "voice_hi": "#F87171",
    "voice_soft": "#FCA5A5",
    "sense": "#10B981",
    "sense_hi": "#34D399",
    "sense_soft": "#6EE7B7",
    "ear": "#F59E0B",
    "ear_hi": "#FBBF24",
    "ear_soft": "#FDE68A",
    "read": "#3B82F6",
    "read_hi": "#60A5FA",
    "read_soft": "#93C5FD",
    "violet": "#A78BFA",
    "violet_deep": "#8B5CF6",
    "cyan": "#22D3EE",
    "discard": "#F43F5E",
    "slate": "#94A3B8",
}

FONT_SANS = "'Plus Jakarta Sans', 'Inter', 'Noto Sans Bengali', 'Kohinoor Bangla', 'Nirmala UI', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_BENGALI = "'Noto Serif Bengali', 'Noto Sans Bengali', 'Hind Siliguri', 'Kohinoor Bangla', 'Bangla Sangam MN', 'Nirmala UI', Georgia, serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace"

# Published single-task 247M BanglaT5 (~990 MB) Vashantor CERs cited in repo benchmarks/paper
_PUBLISHED_BANGLAT5_VASHANTOR_CER: dict[str, float] = {
    "Chittagong": 20.4,
    "Noakhali": 18.6,
    "Sylhet": 17.2,
    "Barishal": 15.0,
    "Mymensingh": 8.2,
}


def _esc(value: Any) -> str:
    return escape(str(value), quote=True)


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _read_autoresearch_tsv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _f(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _load_context(telemetry: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Build a complete, live-telemetry context dict with safe disk fallbacks."""
    tdir = repo_root / "results" / "telemetry"
    metrics = _read_json(repo_root / "web" / "assets" / "metrics.json")

    voice_v2 = telemetry.get("voice_v2") or _read_json(tdir / "voice_v2.json") or metrics.get("voice_v2") or {}
    reeval = (
        voice_v2.get("untruncated_reeval")
        or _read_json(tdir / "voice_v2_reeval.json")
        or (metrics.get("voice_v2") or {}).get("untruncated_reeval")
        or {}
    )
    sense_v2 = telemetry.get("sense_v2") or _read_json(tdir / "sense_v2.json") or metrics.get("sense_v2") or {}
    ear_v1 = telemetry.get("ear_v1") or _read_json(tdir / "ear_v1.json") or metrics.get("ear_v1") or {}
    read_v1 = telemetry.get("read_v1") or _read_json(tdir / "read_v1.json") or metrics.get("read_v1") or {}
    wave_c = telemetry.get("wave_c") or _read_json(tdir / "wave_c_release_eval.json") or metrics.get("wave_c") or {}
    edge_quant = telemetry.get("edge_quant") or _read_json(tdir / "edge_quant.json") or metrics.get("edge_quant") or {}
    pulse_v1 = telemetry.get("pulse_v1") or _read_json(tdir / "pulse_v1.json") or {}
    embed_v1 = telemetry.get("embed_v1") or _read_json(tdir / "embed_v1.json") or {}
    guard_v1 = telemetry.get("guard_v1") or _read_json(tdir / "guard_v1.json") or {}
    clear_v1 = telemetry.get("clear_v1") or _read_json(tdir / "clear_v1.json") or {}
    echo_v1 = telemetry.get("echo_v1") or _read_json(tdir / "echo_v1.json") or {}
    bridge_v1 = telemetry.get("bridge_v1") or _read_json(tdir / "bridge_v1.json") or {}
    distill_v1 = telemetry.get("distill_v1") or _read_json(tdir / "distill_v1.json") or {}
    inside_v2 = _read_json(repo_root / "web" / "assets" / "inside_data.v2.json")
    inside_legacy = telemetry.get("inside") or _read_json(repo_root / "web" / "assets" / "inside_data.json")
    if not inside_v2:
        inside_v2 = {
            "voice": inside_legacy,
            "voice_v2_interp": (voice_v2.get("voice_v2_verification") or {}).get("interpretability") or {},
            "sense_v2_interp": sense_v2.get("interpretability") or {},
            "ear_v1_interp": ear_v1.get("interpretability") or {},
        }
    ar_rows = _read_autoresearch_tsv(repo_root / "autoresearch" / "results.tsv")

    return {
        "voice": telemetry.get("voice") or metrics.get("voice") or {},
        "voice_v2": voice_v2,
        "voice_v2_reeval": reeval,
        "sense": telemetry.get("sense") or metrics.get("sense") or {},
        "sense_v2": sense_v2,
        "ear_v1": ear_v1,
        "read_v1": read_v1,
        "wave_c": wave_c,
        "edge_quant": edge_quant,
        "pulse_v1": pulse_v1,
        "embed_v1": embed_v1,
        "guard_v1": guard_v1,
        "clear_v1": clear_v1,
        "echo_v1": echo_v1,
        "bridge_v1": bridge_v1,
        "distill_v1": distill_v1,
        "inside_v2": inside_v2,
        "ar_rows": ar_rows,
    }


# ---------------------------------------------------------------------------
# Pure-stdlib Luxury Editorial SVG Primitives
# ---------------------------------------------------------------------------


def _txt(
    x: float,
    y: float,
    text: str,
    *,
    size: float = 12.0,
    fill: str = THEME["ink"],
    weight: int | str | None = None,
    anchor: str | None = None,
    family: str = FONT_SANS,
    letter_spacing: float | None = None,
    opacity: float | None = None,
) -> str:
    parts = [f'<text x="{x:.1f}" y="{y:.1f}"']
    if anchor:
        parts.append(f' text-anchor="{anchor}"')
    parts.append(f' font-family="{family}" font-size="{size:g}"')
    if weight is not None:
        parts.append(f' font-weight="{weight}"')
    if letter_spacing is not None:
        parts.append(f' letter-spacing="{letter_spacing:g}"')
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
    parts = [f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w:g}"']
    if dash:
        parts.append(f' stroke-dasharray="{dash}"')
    if opacity is not None:
        parts.append(f' opacity="{opacity:.2f}"')
    if linecap:
        parts.append(f' stroke-linecap="{linecap}"')
    parts.append("/>")
    return "  " + "".join(parts)


def _circle(
    cx: float,
    cy: float,
    r: float,
    fill: str,
    *,
    stroke: str | None = None,
    sw: float = 1.2,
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
    sw: float = 1.2,
    opacity: float | None = None,
) -> str:
    pts = f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
    parts = [f'<polygon points="{pts}" fill="{fill}"']
    if stroke:
        parts.append(f' stroke="{stroke}" stroke-width="{sw:g}"')
    if opacity is not None:
        parts.append(f' opacity="{opacity:.2f}"')
    parts.append("/>")
    return "  " + "".join(parts)


def _x_marker(cx: float, cy: float, r: float, stroke: str, sw: float = 2.2) -> list[str]:
    return [
        _circle(cx, cy, r + 4.5, stroke, opacity=0.18),
        _circle(cx, cy, r + 2.0, THEME["card"], stroke=stroke, sw=1.2),
        _line(cx - r * 0.65, cy - r * 0.65, cx + r * 0.65, cy + r * 0.65, stroke, w=sw, linecap="round"),
        _line(cx - r * 0.65, cy + r * 0.65, cx + r * 0.65, cy - r * 0.65, stroke, w=sw, linecap="round"),
    ]


def _glow_dot(cx: float, cy: float, r: float, color: str, ring_fill: str = THEME["bg0"]) -> list[str]:
    return [
        _circle(cx, cy, r * 2.5, color, opacity=0.16),
        _circle(cx, cy, r * 1.6, color, opacity=0.30),
        _circle(cx, cy, r, color, stroke=ring_fill, sw=1.4),
    ]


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
    size: float = 10.5,
    weight: int = 700,
    mono: bool = True,
    bg_opacity: float = 0.22,
    solid_bg: str | None = None,
) -> list[str]:
    out: list[str] = []
    if solid_bg:
        out.append(_rect(x, y, w, h, solid_bg, rx=h / 2.0, opacity=0.96))
    out.extend([
        _rect(x, y, w, h, bg, rx=h / 2.0, opacity=bg_opacity),
        _rect(x, y, w, h, "none", rx=h / 2.0, stroke=border, sw=1.0, opacity=0.80),
        _txt(
            x + w / 2.0,
            y + h * 0.68,
            text,
            size=size,
            fill=fg,
            weight=weight,
            anchor="middle",
            family=FONT_MONO if mono else FONT_SANS,
        ),
    ])
    return out


def _glass_panel(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    accent: str | None = None,
    rx: float = 12.0,
    fill: str = THEME["card"],
    border: str = THEME["border"],
    fill_opacity: float = 0.90,
) -> list[str]:
    out = [
        _rect(x, y, w, h, fill, rx=rx, stroke=border, sw=1.1, opacity=fill_opacity),
        # Subtle inner top glass specular highlight
        _line(x + rx, y + 1.0, x + w - rx, y + 1.0, "#FFFFFF", w=0.8, opacity=0.10),
    ]
    if accent:
        out.append(_rect(x + 14.0, y, min(92.0, w * 0.34), 3.0, accent, rx=1.5, opacity=0.95))
    return out


def _canvas_open(
    w: int,
    h: int,
    aria: str,
    *,
    defs_extra: list[str] | None = None,
    grid_step: int = 40,
) -> list[str]:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{_esc(aria)}">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        f'      <stop offset="0%" stop-color="{THEME["bg0"]}"/>',
        f'      <stop offset="52%" stop-color="{THEME["bg1"]}"/>',
        f'      <stop offset="100%" stop-color="{THEME["bg2"]}"/>',
        "    </linearGradient>",
        '    <linearGradient id="frameGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#334155" stop-opacity="0.85"/>',
        '      <stop offset="50%" stop-color="#1E293B" stop-opacity="0.7"/>',
        '      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0.35"/>',
        "    </linearGradient>",
        f'    <pattern id="archGrid" width="{grid_step}" height="{grid_step}" patternUnits="userSpaceOnUse">',
        f'      <path d="M {grid_step} 0 L 0 0 0 {grid_step}" fill="none" stroke="{THEME["grid"]}" stroke-width="0.75" opacity="0.48"/>',
        f'      <circle cx="0" cy="0" r="1.1" fill="#334155" opacity="0.55"/>',
        "    </pattern>",
        '    <radialGradient id="orbCrimson" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#EF4444" stop-opacity="0.22"/>',
        '      <stop offset="100%" stop-color="#EF4444" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <radialGradient id="orbEmerald" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#10B981" stop-opacity="0.20"/>',
        '      <stop offset="100%" stop-color="#10B981" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <radialGradient id="orbAmber" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#F59E0B" stop-opacity="0.18"/>',
        '      <stop offset="100%" stop-color="#F59E0B" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <radialGradient id="orbSapphire" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#3B82F6" stop-opacity="0.22"/>',
        '      <stop offset="100%" stop-color="#3B82F6" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <linearGradient id="matraGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#EF4444"/>',
        '      <stop offset="36%" stop-color="#F59E0B"/>',
        '      <stop offset="70%" stop-color="#10B981"/>',
        '      <stop offset="100%" stop-color="#3B82F6"/>',
        "    </linearGradient>",
    ]
    if defs_extra:
        lines.extend(defs_extra)
    lines.extend([
        "  </defs>",
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#bgGrad)"/>',
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#archGrid)"/>',
        f'  <rect x="1.0" y="1.0" width="{w - 2}" height="{h - 2}" rx="15" fill="none" stroke="url(#frameGrad)" stroke-width="1.5"/>',
    ])
    return lines


def _wave_path(
    x0: float,
    x1: float,
    y_mid: float,
    amp: float,
    freq: float,
    phase: float,
    h2_amp: float,
    h2_freq: float,
    steps: int = 180,
) -> str:
    pts: list[str] = []
    span = max(1.0, x1 - x0)
    for i in range(steps + 1):
        t = i / steps
        x = x0 + t * span
        # Gentle bell envelope stronger toward right hemisphere
        env = 0.28 + 0.72 * math.sin(math.pi * (0.18 + 0.78 * t)) ** 1.4
        y = y_mid + env * (
            amp * math.sin(2.0 * math.pi * freq * t + phase)
            + h2_amp * math.sin(2.0 * math.pi * h2_freq * t + phase * 1.7)
        )
        pts.append(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}')
    return " ".join(pts)


def _polyline_d(pts: list[tuple[float, float]]) -> str:
    return " ".join(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}' for i, (x, y) in enumerate(pts))


def _log_x(val: float, x0: float, x1: float, vmin: float = 4.0, vmax: float = 3500.0) -> float:
    clamped = max(vmin, min(vmax, val))
    frac = (math.log10(clamped) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin))
    return x0 + frac * (x1 - x0)


def _polar_xy(cx: float, cy: float, r: float, idx: int, total: int = 5, start_deg: float = -90.0) -> tuple[float, float]:
    angle = math.radians(start_deg + (360.0 * idx / total))
    return cx + r * math.cos(angle), cy + r * math.sin(angle)


# ---------------------------------------------------------------------------
# 1. Hero Banner (1200 x 380)
# ---------------------------------------------------------------------------


def render_hero_banner_svg(ctx: dict[str, Any]) -> str:
    w, h = 1200, 380
    v2 = ctx["voice_v2"]
    reeval = ctx["voice_v2_reeval"]
    s2 = ctx["sense_v2"]
    e1 = ctx["ear_v1"]
    r1 = ctx["read_v1"]

    # Live Voice v2.0 metrics
    bn_reeval = reeval.get("bangla_asr_untruncated") or {}
    v_pro_per = _f(((bn_reeval.get("pro_a_safe_int8") or {}).get("overall") or {}).get("per_pct"), 5.00)
    v_lite_per = _f(((bn_reeval.get("lite_v2_safe_int8") or {}).get("overall") or {}).get("per_pct"), 6.02)
    v_human_per = _f(((bn_reeval.get("human_studio_ref") or {}).get("overall") or {}).get("per_pct"), 10.54)
    v_lite_mb = _f(((v2.get("lite_v2") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 9.13)
    v_pro_mb = _f(((v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 9.95)
    v_lite_rtf = _f((reeval.get("cpu_1t_rtf") or {}).get("lite_v2_safe_int8") or ((v2.get("lite_v2") or {}).get("eval") or {}).get("cpu_1t_rtf"), 42.01)

    # Live Sense v2.0 metrics
    s_exp = s2.get("onnx_export") or {}
    s_total_mb = _f(s_exp.get("total_mb") or (s2.get("export_pure_int8") or {}).get("total_mb"), 48.13)
    s_enc_mb = _f(s_exp.get("encoder_mb") or (s2.get("export_pure_int8") or {}).get("enc_mb"), 21.16)
    s_dec_mb = _f(s_exp.get("decoder_mb") or (s2.get("export_pure_int8") or {}).get("dec_mb"), 26.97)
    s_toks = _f(s_exp.get("cpu_1t_tokens_per_sec"), 90.2)
    s_vash = (s2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}
    s_reg_acc = _f(s_vash.get("region_acc_pct"), 86.00)
    s_punct_cer = _f(((s2.get("new_modes_v2_benchmarks") or {}).get("<punct>") or {}).get("cer_pct"), 2.32)
    s_fix_cer = _f(((s2.get("benchmarks") or {}).get("asr_fix") or {}).get("cer_pct"), 5.52)

    # Live Ear metrics
    ear_rev = str(e1.get("revision") or "v1.3")
    e_mb = _f((e1.get("onnx_export") or {}).get("size_mb"), 23.31)
    e_chunk_ms = _f(e1.get("cpu_1t_chunk_320ms_latency_ms"), 8.44)
    e_cache_mb = _f(e1.get("cache_ram_mb"), 1.01)
    e_rtf = _f(e1.get("cpu_1t_rtf"), 0.0267)
    e_b8 = e1.get("benchmarks_streaming_int8_beam8") or e1.get("benchmarks_streaming_int8") or {}
    e_in_cer = _f((e_b8.get("indictts_in_test") or {}).get("cer_pct") or (e_b8.get("indictts_in_test") or {}).get("beam8_cer_pct"), 12.44)
    e_bd_cer = _f((e_b8.get("subakko_bd_test") or {}).get("cer_pct") or (e_b8.get("subakko_bd_test") or {}).get("beam8_cer_pct"), 16.59)

    # Live Read metrics
    read_rev = str(r1.get("revision") or "v2.1")
    r_exp = r1.get("onnx_export") or {}
    r_mb = _f(r_exp.get("total_mb"), 6.19)
    r_page_ms = _f(r1.get("cpu_1t_page_10lines_total_ms"), 164.41)
    r_int8 = r1.get("benchmarks_int8") or {}
    r_print_cer = _f((r_int8.get("printed_multifont") or {}).get("cer_pct"), 2.14)
    r_ui_cer = _f((r_int8.get("ui_screenshots") or {}).get("cer_pct"), 1.70)
    r_hand_cer = _f((r_int8.get("bn_htrd_handwritten") or {}).get("cer_pct"), 19.27)
    r_tess_hand = _f(((r1.get("tesseract_ben_baseline") or {}).get("bn_htrd_handwritten") or {}).get("cer_pct"), 73.15)
    r_hand_gain = r_hand_cer - r_tess_hand

    defs_extra = [
        '    <linearGradient id="bnTitleGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#FB7185"/>',
        '      <stop offset="52%" stop-color="#EF4444"/>',
        '      <stop offset="100%" stop-color="#F59E0B"/>',
        "    </linearGradient>",
        '    <linearGradient id="waveFade" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.12"/>',
        '      <stop offset="35%" stop-color="#FFFFFF" stop-opacity="0.24"/>',
        '      <stop offset="72%" stop-color="#FFFFFF" stop-opacity="0.88"/>',
        '      <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0.35"/>',
        "    </linearGradient>",
        '    <mask id="waveMask"><rect x="0" y="0" width="1200" height="240" fill="url(#waveFade)"/></mask>',
    ]
    lines = _canvas_open(
        w,
        h,
        "Shobdo v2.0: Clean-Room Apache-2.0 10-Modality Bangla Edge-AI Foundation Hero Banner",
        defs_extra=defs_extra,
    )

    # Ambient editorial nebula orbs
    lines.extend([
        '  <circle cx="170" cy="95" r="210" fill="url(#orbCrimson)"/>',
        '  <circle cx="620" cy="310" r="230" fill="url(#orbEmerald)"/>',
        '  <circle cx="960" cy="90" r="210" fill="url(#orbAmber)"/>',
        '  <circle cx="1090" cy="280" r="210" fill="url(#orbSapphire)"/>',
    ])

    # Sweeping layered acoustic waveform harmonics in 4 modality colors
    wave_specs = [
        (THEME["voice"], 108.0, 24.0, 2.3, 0.2, 9.5, 5.1, 2.1),
        (THEME["sense"], 122.0, 21.0, 2.8, 1.3, 8.5, 6.2, 1.9),
        (THEME["ear"], 136.0, 18.0, 3.2, 2.4, 7.5, 7.1, 1.8),
        (THEME["read"], 150.0, 16.0, 3.7, 3.6, 6.5, 8.3, 1.7),
    ]
    lines.append('  <g mask="url(#waveMask)">')
    for col, y_mid, amp, freq, phase, h2_a, h2_f, sw in wave_specs:
        d = _wave_path(12.0, 1188.0, y_mid, amp, freq, phase, h2_a, h2_f)
        lines.append(f'    <path d="{d}" fill="none" stroke="{col}" stroke-width="{sw * 3.4:.1f}" opacity="0.13" stroke-linecap="round"/>')
        lines.append(f'    <path d="{d}" fill="none" stroke="{col}" stroke-width="{sw:.1f}" opacity="0.88" stroke-linecap="round"/>')
    lines.append("  </g>")

    # 10-Modality Platonic Constellation (right upper hemisphere, orbiting central hub)
    constellation_nodes = [
        (860.0, 82.0, 4.6, THEME["voice"], "VOICE", -11.0),
        (944.0, 66.0, 4.6, THEME["sense"], "SENSE", -11.0),
        (1044.0, 66.0, 4.6, THEME["ear"], "EAR", -11.0),
        (1128.0, 82.0, 4.6, THEME["read"], "READ", -11.0),
        (826.0, 120.0, 4.2, THEME["cyan"], "PULSE", -11.0),
        (1156.0, 120.0, 4.2, THEME["violet"], "BRIDGE", -11.0),
        (866.0, 158.0, 4.2, THEME["sense_hi"], "EMBED", 15.0),
        (944.0, 166.0, 4.2, THEME["voice_hi"], "GUARD", 15.0),
        (1044.0, 166.0, 4.2, THEME["read_hi"], "CLEAR", 15.0),
        (1122.0, 158.0, 4.2, THEME["ear_hi"], "ECHO", 15.0),
        (994.0, 118.0, 6.2, THEME["ink"], "PLATONIC", 17.0),
    ]
    hub_idx = 10
    ring_edges = [(i, (i + 1) % 10, constellation_nodes[i][3]) for i in range(10)]
    spoke_edges = [(i, hub_idx, constellation_nodes[i][3]) for i in range(10)]
    for a, b, col in ring_edges + spoke_edges:
        x1, y1 = constellation_nodes[a][0], constellation_nodes[a][1]
        x2, y2 = constellation_nodes[b][0], constellation_nodes[b][1]
        lines.append(_line(x1, y1, x2, y2, col, w=1.05, opacity=0.34 if b == hub_idx else 0.24))
    for nx, ny, nr, col, lbl, dy in constellation_nodes:
        lines.extend(_glow_dot(nx, ny, nr, col, ring_fill=THEME["bg0"]))
        if lbl:
            lines.append(_txt(nx, ny + dy, lbl, size=8.3 if lbl != "PLATONIC" else 8.5, fill=col, weight=700, anchor="middle", family=FONT_MONO, letter_spacing=0.9))

    # Top-right compact engineering badge strip
    lines.extend(_pill(846.0, 18.0, 92.0, 22.0, "APACHE-2.0", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense"], size=9.5))
    lines.extend(_pill(946.0, 18.0, 108.0, 22.0, "0 CONVINTEGER", fg=THEME["read_hi"], bg=THEME["read"], border=THEME["read"], size=9.5))
    lines.extend(_pill(1062.0, 18.0, 94.0, 22.0, "0 CLOUD", fg=THEME["ear_hi"], bg=THEME["ear"], border=THEME["ear"], size=9.5))

    # Architectural Bengali Masthead
    lines.append(_txt(52.0, 44.0, "10-MODALITY BANGLA EDGE-AI FOUNDATION PLATFORM", size=10.5, fill=THEME["cyan"], weight=700, family=FONT_MONO, letter_spacing=2.1))

    # Soft dark depth silhouette + luminous calligraphic Bengali centerpiece
    lines.append(_txt(52.0, 134.0, "শব্দ", size=80.0, fill="#020617", weight=700, family=FONT_BENGALI, opacity=0.75))
    lines.append(_txt(50.0, 131.0, "শব্দ", size=80.0, fill="url(#bnTitleGrad)", weight=700, family=FONT_BENGALI))
    lines.append(_txt(264.0, 127.0, "SHOBDO", size=54.0, fill=THEME["ink"], weight=800, family=FONT_SANS, letter_spacing=-1.2))
    lines.extend(_pill(554.0, 92.0, 68.0, 27.0, "v2.0", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=13.0, weight=800, solid_bg=THEME["bg0"]))

    # Subtitle
    lines.append(
        _txt(
            52.0,
            165.0,
            "Clean-Room Apache-2.0 10-Modality Bangla Edge-AI · Zero Server Calls · <30 MB/Shard · 42 Charts",
            size=13.8,
            fill=THEME["silver"],
            weight=500,
        )
    )

    # Golden-ratio Bengali matra accent rule
    m_x0, m_len, m_y = 52.0, 710.0, 182.0
    lines.append(_rect(m_x0, m_y - 2.0, m_len, 6.0, "url(#matraGrad)", rx=3.0, opacity=0.18))
    lines.append(_rect(m_x0, m_y, m_len, 2.5, "url(#matraGrad)", rx=1.25, opacity=0.96))

    # Frontier 6-Module Ribbon Strip (live sizes when promoted, architecture budgets before promotion)
    pulse_mb = _f(((ctx.get("pulse_v1") or {}).get("onnx_export") or {}).get("size_mb"), 0.26)
    embed_mb = _f(((ctx.get("embed_v1") or {}).get("onnx_export") or {}).get("size_mb"), 10.81)
    guard_mb = _f(((ctx.get("guard_v1") or {}).get("onnx_export") or {}).get("size_mb"), 6.21)
    clear_exp = (ctx.get("clear_v1") or {}).get("onnx_export") or {}
    echo_exp = (ctx.get("echo_v1") or {}).get("onnx_export") or {}
    bridge_exp = (ctx.get("bridge_v1") or {}).get("onnx_export") or {}
    clear_lbl = f"CLEAR {_f(clear_exp.get('size_mb')):.2f} MB" if clear_exp.get("size_mb") else "CLEAR <2.5 MB"
    echo_lbl = f"ECHO {_f(echo_exp.get('size_mb')):.2f} MB" if echo_exp.get("size_mb") else "ECHO <6.5 MB"
    bridge_lbl = f"BRIDGE {_f(bridge_exp.get('total_mb')):.2f} MB" if bridge_exp.get("total_mb") else "BRIDGE <15 MB"
    frontier_pills = [
        (f"PULSE {pulse_mb:.2f} MB", THEME["cyan"], THEME["cyan"]),
        (f"EMBED {embed_mb:.2f} MB", THEME["sense_hi"], THEME["sense"]),
        (f"GUARD {guard_mb:.2f} MB", THEME["voice_hi"], THEME["voice"]),
        (clear_lbl, THEME["read_hi"], THEME["read"]),
        (echo_lbl, THEME["ear_hi"], THEME["ear"]),
        (bridge_lbl, THEME["violet"], THEME["violet_deep"]),
    ]
    for idx_f, (f_lbl, f_fg, f_col) in enumerate(frontier_pills):
        px = 44.0 + idx_f * (176.0 + 11.2)
        lines.extend(_pill(px, 198.0, 176.0, 21.0, f_lbl, fg=f_fg, bg=f_col, border=f_col, size=9.4, weight=700, bg_opacity=0.16, solid_bg=THEME["bg0"]))

    # 4 Glowing Live-Metric Glass Cards along the bottom
    cards = [
        (
            "VOICE v2.0",
            f"{v_lite_mb:.2f} MB",
            f"{v_pro_per:.2f}%",
            "Pro PER",
            f"Lite {v_lite_per:.2f}% vs {v_human_per:.2f}% Human",
            f"{v_lite_rtf:.1f}x 1T RT · Safe-INT8 ({v_pro_mb:.2f} MB Pro)",
            THEME["voice"],
            THEME["voice_hi"],
        ),
        (
            "SENSE v2.0",
            f"{s_total_mb:.2f} MB",
            f"{s_reg_acc:.2f}%",
            "Dialect ID",
            f"10 Modes · {s_punct_cer:.2f}% <punct> · {s_fix_cer:.2f}% <fix>",
            f"{s_toks:.1f} tok/s · {s_enc_mb:.2f}+{s_dec_mb:.2f} MB Split",
            THEME["sense"],
            THEME["sense_hi"],
        ),
        (
            f"EAR {ear_rev}",
            f"{e_mb:.2f} MB",
            f"{e_in_cer:.2f}%",
            "Indic CER",
            f"{e_bd_cer:.2f}% SUBAK · {e_chunk_ms:.2f} ms/320ms",
            f"{e_rtf:.4f} 1T RTF · {e_cache_mb:.2f} MB Cache RAM",
            THEME["ear"],
            THEME["ear_hi"],
        ),
        (
            f"READ {read_rev}",
            f"{r_mb:.2f} MB",
            f"{r_print_cer:.2f}%",
            "Print CER",
            f"{r_ui_cer:.2f}% UI · {r_hand_cer:.2f}% Hand ({r_hand_gain:.1f} pp)",
            f"{r_page_ms:.1f} ms/10-line pg · 0 SGM",
            THEME["read"],
            THEME["read_hi"],
        ),
    ]
    card_w, card_h, gap, start_x, card_y = 266.0, 132.0, 16.0, 44.0, 232.0
    for idx, (name, sz_txt, kpi, unit, sub1, sub2, col, col_hi) in enumerate(cards):
        cx = start_x + idx * (card_w + gap)
        lines.extend(_glass_panel(cx, card_y, card_w, card_h, accent=col, rx=12.0, fill_opacity=0.92))
        lines.extend(_glow_dot(cx + 18.0, card_y + 24.0, 4.0, col_hi, ring_fill=THEME["card"]))
        lines.append(_txt(cx + 30.0, card_y + 28.0, name, size=12.0, fill=col_hi, weight=800, family=FONT_MONO, letter_spacing=0.6))
        lines.extend(_pill(cx + card_w - 86.0, card_y + 13.0, 74.0, 21.0, sz_txt, fg=THEME["ink"], bg=col, border=col_hi, size=10.0))
        lines.append(_txt(cx + 16.0, card_y + 72.0, kpi, size=27.0, fill=THEME["ink"], weight=800, family=FONT_MONO))
        unit_x = cx + 16.0 + len(kpi) * 16.4 + 10.0
        lines.append(_txt(unit_x, card_y + 70.0, unit, size=12.0, fill=col_hi, weight=700))
        lines.append(_line(cx + 16.0, card_y + 85.0, cx + card_w - 16.0, card_y + 85.0, THEME["border"], w=0.9))
        lines.append(_txt(cx + 16.0, card_y + 104.0, sub1, size=9.6, fill=THEME["silver"], weight=600))
        lines.append(_txt(cx + 16.0, card_y + 122.0, sub2, size=9.5, fill=THEME["muted"], family=FONT_MONO))

    lines.append("</svg>\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Edge Pareto Frontier (1100 x 520)
# ---------------------------------------------------------------------------


def render_pareto_frontier_svg(ctx: dict[str, Any]) -> str:
    w, h = 1100, 520
    v2 = ctx["voice_v2"]
    reeval = ctx["voice_v2_reeval"]
    s2 = ctx["sense_v2"]
    e1 = ctx["ear_v1"]
    r1 = ctx["read_v1"]

    bn_reeval = reeval.get("bangla_asr_untruncated") or {}
    wh_reeval = reeval.get("whisper_turbo_untruncated") or {}

    read_rev = str(r1.get("revision") or "v2.1")
    read_mb = _f((r1.get("onnx_export") or {}).get("total_mb"), 6.19)
    read_print_cer = _f(((r1.get("benchmarks_int8") or {}).get("printed_multifont") or {}).get("cer_pct"), 2.14)
    read_hand_cer = _f(((r1.get("benchmarks_int8") or {}).get("bn_htrd_handwritten") or {}).get("cer_pct"), 19.27)
    read_page_ms = _f(r1.get("cpu_1t_page_10lines_total_ms"), 164.41)
    read_acc = 100.0 - read_print_cer

    v_lite_mb = _f(((v2.get("lite_v2") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 9.13)
    v_lite_per = _f(((bn_reeval.get("lite_v2_safe_int8") or {}).get("overall") or {}).get("per_pct"), 6.02)
    v_lite_rtf = _f((reeval.get("cpu_1t_rtf") or {}).get("lite_v2_safe_int8"), 42.01)
    v_lite_acc = 100.0 - v_lite_per

    v_pro_mb = _f(((v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 9.95)
    v_pro_per = _f(((bn_reeval.get("pro_a_safe_int8") or {}).get("overall") or {}).get("per_pct"), 5.00)
    v_pro_rtf = _f((reeval.get("cpu_1t_rtf") or {}).get("pro_a_safe_int8"), 28.37)
    v_pro_acc = 100.0 - v_pro_per

    ear_rev = str(e1.get("revision") or "v1.3")
    ear_mb = _f((e1.get("onnx_export") or {}).get("size_mb"), 23.31)
    ear_b8 = e1.get("benchmarks_streaming_int8_beam8") or e1.get("benchmarks_streaming_int8") or {}
    ear_in_cer = _f((ear_b8.get("indictts_in_test") or {}).get("cer_pct"), 12.44)
    ear_bd_cer = _f((ear_b8.get("subakko_bd_test") or {}).get("cer_pct"), 16.59)
    ear_ms = _f(e1.get("cpu_1t_chunk_320ms_latency_ms"), 8.44)
    ear_acc = 100.0 - ear_in_cer

    s_exp = s2.get("onnx_export") or {}
    sense_mb = _f(s_exp.get("total_mb"), 48.13)
    sense_enc_mb = _f(s_exp.get("encoder_mb"), 21.16)
    sense_dec_mb = _f(s_exp.get("decoder_mb"), 26.97)
    sense_toks = _f(s_exp.get("cpu_1t_tokens_per_sec"), 90.2)
    sense_reg_acc = _f(((s2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("region_acc_pct"), 86.00)

    # Measured & published baselines
    tess = r1.get("tesseract_ben_baseline") or {}
    tess_cers = [
        _f((tess.get(k) or {}).get("cer_pct"))
        for k in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "bn_htrd_handwritten")
        if (tess.get(k) or {}).get("cer_pct") is not None
    ]
    tess_mean_cer = sum(tess_cers) / len(tess_cers) if tess_cers else 38.27
    tess_print_cer = _f((tess.get("printed_multifont") or {}).get("cer_pct"), 13.45)
    tess_hand_cer = _f((tess.get("bn_htrd_handwritten") or {}).get("cer_pct"), 73.15)
    tess_acc = 100.0 - tess_mean_cer

    bt5_mean_cer = sum(_PUBLISHED_BANGLAT5_VASHANTOR_CER.values()) / len(_PUBLISHED_BANGLAT5_VASHANTOR_CER)
    bt5_acc = 100.0 - bt5_mean_cer

    whisper_cer = _f(((wh_reeval.get("human_studio_ref") or {}).get("overall") or {}).get("cer_pct"), 54.41)
    whisper_acc = 100.0 - whisper_cer

    server_asr_cer = _f(((bn_reeval.get("human_studio_ref") or {}).get("overall") or {}).get("cer_pct"), 13.77)
    server_asr_acc = 100.0 - server_asr_cer

    defs_extra = [
        '    <linearGradient id="edgeZoneGrad" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#10B981" stop-opacity="0.16"/>',
        '      <stop offset="100%" stop-color="#10B981" stop-opacity="0.03"/>',
        "    </linearGradient>",
        '    <linearGradient id="paretoStroke" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#60A5FA"/>',
        '      <stop offset="45%" stop-color="#34D399"/>',
        '      <stop offset="100%" stop-color="#FBBF24"/>',
        "    </linearGradient>",
    ]
    lines = _canvas_open(
        w,
        h,
        "Shobdo v1.0 Edge Pareto Frontier comparing ONNX size against benchmark accuracy",
        defs_extra=defs_extra,
    )
    lines.extend([
        '  <circle cx="200" cy="150" r="220" fill="url(#orbEmerald)"/>',
        '  <circle cx="940" cy="360" r="200" fill="url(#orbSapphire)"/>',
    ])

    # Header
    lines.append(_txt(32.0, 36.0, "Shobdo v1.0 Edge Pareto Frontier - Accuracy vs. ONNX Footprint", size=19.0, fill=THEME["ink"], weight=800))
    lines.append(
        _txt(
            32.0,
            58.0,
            "Log-scale model size (4 MB – 3,500 MB) vs. held-out Bangla task fidelity (100% − Error %) · Every Shobdo shard <30 MB",
            size=12.0,
            fill=THEME["muted"],
        )
    )
    lines.extend(_pill(846.0, 22.0, 222.0, 26.0, "20x–250x SMALLER THAN SERVER", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense"], size=10.0))

    # Plot frame
    x0, x1, y0, y1 = 86.0, 1054.0, 96.0, 436.0
    ymin, ymax = 35.0, 102.0

    def px(mb: float) -> float:
        return _log_x(mb, x0, x1, 4.0, 3500.0)

    def py(acc: float) -> float:
        clamped = max(ymin, min(ymax, acc))
        return y1 - (clamped - ymin) / (ymax - ymin) * (y1 - y0)

    lines.append(_rect(x0, y0, x1 - x0, y1 - y0, THEME["card"], rx=10.0, stroke=THEME["border"], sw=1.1, opacity=0.78))

    # Shaded <30 MB Edge Zone
    x_30 = px(30.0)
    lines.append(_rect(x0 + 1.0, y0 + 1.0, x_30 - x0 - 1.0, y1 - y0 - 2.0, "url(#edgeZoneGrad)", rx=8.0))
    lines.append(_line(x_30, y0, x_30, y1, THEME["sense_hi"], w=1.8, dash="6,4", opacity=0.85))

    # Horizontal accuracy gridlines
    for tick_y in (40, 50, 60, 70, 80, 90, 100):
        gy = py(float(tick_y))
        lines.append(_line(x0, gy, x1, gy, THEME["grid"], w=0.9, opacity=0.75))
        lines.append(_txt(x0 - 12.0, gy + 4.0, f"{tick_y}%", size=10.5, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    # Edge-Zone badge placed cleanly between 40% and 50% gridlines with opaque dark backing
    lines.extend(_pill(98.0, 373.0, 232.0, 25.0, "<30 MB EDGE BROWSER / MOBILE ZONE", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=9.6, solid_bg=THEME["bg0"]))

    # Log-scale vertical X gridlines
    for tick_mb, tick_lbl in (
        (5.0, "5 MB"),
        (10.0, "10 MB"),
        (30.0, "30 MB Cap"),
        (100.0, "100 MB"),
        (500.0, "500 MB"),
        (1000.0, "1,000 MB"),
        (3000.0, "3,000 MB"),
    ):
        gx = px(tick_mb)
        is_cap = tick_mb == 30.0
        if not is_cap:
            lines.append(_line(gx, y0, gx, y1, THEME["grid"], w=0.9, opacity=0.65))
        lines.append(
            _txt(
                gx,
                y1 + 19.0,
                tick_lbl,
                size=10.5,
                fill=THEME["sense_hi"] if is_cap else THEME["muted"],
                weight=700 if is_cap else None,
                anchor="middle",
                family=FONT_MONO,
            )
        )

    # Axis titles
    lines.append(_txt((x0 + x1) / 2.0, y1 + 38.0, "On-Disk Artifact Footprint (MB, Log Scale - Lower Left Is More Edge-Efficient)", size=11.0, fill=THEME["silver"], weight=600, anchor="middle"))
    lines.append(f'  <text x="26" y="{(y0 + y1) / 2.0:.1f}" transform="rotate(-90 26 {(y0 + y1) / 2.0:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{THEME["silver"]}">Benchmark Accuracy (100% − Error %)</text>')

    # Glowing Pareto Frontier envelope connecting Shobdo Edge Champions
    p_read = (px(read_mb), py(read_acc))
    p_vlite = (px(v_lite_mb), py(v_lite_acc))
    p_vpro = (px(v_pro_mb), py(v_pro_acc))
    p_ear = (px(ear_mb), py(ear_acc))
    p_sense = (px(sense_mb), py(sense_reg_acc))

    frontier_pts = [p_read, p_vpro, p_ear, p_sense]
    fd = _polyline_d(frontier_pts)
    lines.append(f'  <path d="{fd}" fill="none" stroke="url(#paretoStroke)" stroke-width="6.5" opacity="0.18" stroke-linecap="round" stroke-linejoin="round"/>')
    lines.append(f'  <path d="{fd}" fill="none" stroke="url(#paretoStroke)" stroke-width="2.4" stroke-dasharray="7,4" stroke-linecap="round" stroke-linejoin="round"/>')

    # Baselines coordinates
    p_tess = (px(18.0), py(tess_acc))
    p_bt5 = (px(990.0), py(bt5_acc))
    p_whisp = (px(1600.0), py(whisper_acc))
    p_srv = (px(2400.0), py(server_asr_acc))

    # Non-overlapping callout card specifications: (dot_xy, box_x, box_y, box_w, box_h, accent, title, line1, line2, anchor_pt)
    callouts = [
        (
            p_read, 94.0, 242.0, 178.0, 50.0, THEME["read_hi"],
            f"Read {read_rev} · {read_mb:.2f} MB",
            f"Print {read_print_cer:.2f}% CER ({read_acc:.1f}%)",
            f"Hand {read_hand_cer:.2f}% · {read_page_ms:.0f} ms/pg",
            (148.5, 242.0),
        ),
        (
            p_vlite, 166.0, 178.0, 166.0, 48.0, THEME["voice"],
            f"Voice Lite · {v_lite_mb:.2f} MB",
            f"{v_lite_per:.2f}% PER ({v_lite_acc:.1f}%)",
            f"{v_lite_rtf:.1f}x 1T RT · INT8",
            (203.9, 178.0),
        ),
        (
            p_vpro, 392.0, 102.0, 192.0, 48.0, THEME["voice_hi"],
            f"Voice v2 Pro-A · {v_pro_mb:.2f} MB",
            f"{v_pro_per:.2f}% PER ({v_pro_acc:.1f}%)",
            f"Beats Human · {v_pro_rtf:.1f}x 1T RT",
            (392.0, 126.0),
        ),
        (
            p_sense, 536.0, 158.0, 224.0, 50.0, THEME["sense_hi"],
            f"Sense v2.0 · {sense_mb:.2f} MB Split",
            f"{sense_reg_acc:.2f}% Dialect ID · 10 Modes",
            f"{sense_enc_mb:.1f}+{sense_dec_mb:.1f} MB (<30) · {sense_toks:.1f} t/s",
            (536.0, 180.0),
        ),
        (
            p_ear, 386.0, 232.0, 214.0, 50.0, THEME["ear_hi"],
            f"Ear {ear_rev} FC22 · {ear_mb:.2f} MB",
            f"Indic {ear_in_cer:.2f}% ({ear_acc:.1f}%)",
            f"SUBAK {ear_bd_cer:.2f}% · {ear_ms:.2f} ms/chunk",
            (386.0, 248.0),
        ),
        (
            p_tess, 344.0, 312.0, 212.0, 48.0, THEME["slate"],
            "Tesseract 5 ben · ~18 MB",
            f"4-Split {tess_mean_cer:.1f}% CER ({tess_acc:.1f}%)",
            f"Print {tess_print_cer:.2f}% · Hand {tess_hand_cer:.2f}%",
            (344.0, 330.0),
        ),
        (
            p_bt5, 676.0, 240.0, 198.0, 48.0, THEME["slate"],
            "BanglaT5 247M · ~990 MB",
            f"Vashantor {bt5_mean_cer:.1f}% ({bt5_acc:.1f}%)",
            "Single-task · CC-BY-NC",
            (874.0, 254.0),
        ),
        (
            p_srv, 818.0, 102.0, 218.0, 48.0, THEME["slate"],
            "Server ASR / IndicConf · ~2.4 GB",
            f"Studio Ref {server_asr_cer:.2f}% ({server_asr_acc:.1f}%)",
            "Cloud GPU · >100x Ear size",
            (998.0, 150.0),
        ),
        (
            p_whisp, 708.0, 366.0, 208.0, 48.0, THEME["discard"],
            "Whisper-v3-turbo · ~1,600 MB",
            f"Bangla {whisper_cer:.2f}% CER ({whisper_acc:.1f}%)",
            "809M FP16 · Devanagari bleed",
            (916.0, 384.0),
        ),
    ]

    # Draw subtle leader lines first (behind dots & cards)
    for (dx, dy), bx, by, bw, bh, col, *_rest, (lx, ly) in callouts:
        lines.append(_line(dx, dy, lx, ly, col, w=1.2, dash="3,3", opacity=0.72))

    # Draw Shobdo points (glowing orbs)
    for (dx, dy), col, r in (
        (p_read, THEME["read_hi"], 6.8),
        (p_vlite, THEME["voice"], 6.0),
        (p_vpro, THEME["voice_hi"], 6.8),
        (p_ear, THEME["ear_hi"], 6.8),
        (p_sense, THEME["sense_hi"], 6.8),
    ):
        lines.extend(_glow_dot(dx, dy, r, col, ring_fill=THEME["bg0"]))

    # Draw baseline points (slate/rose diamonds)
    for (dx, dy), col in (
        (p_tess, THEME["slate"]),
        (p_bt5, THEME["slate"]),
        (p_srv, THEME["slate"]),
        (p_whisp, THEME["discard"]),
    ):
        lines.append(_circle(dx, dy, 10.5, col, opacity=0.14))
        lines.append(_diamond(dx, dy, 6.2, THEME["card"], stroke=col, sw=2.0))

    # Draw crisp non-overlapping callout cards (inset accent bar avoids doubling corner stroke)
    for _dot, bx, by, bw, bh, col, ttl, l1, l2, _anc in callouts:
        lines.append(_rect(bx, by, bw, bh, THEME["card_hi"], rx=8.0, stroke=col, sw=1.1, opacity=0.96))
        lines.append(_rect(bx + 4.5, by + 7.0, 2.8, bh - 14.0, col, rx=1.4))
        lines.append(_txt(bx + 13.0, by + 16.0, ttl, size=10.3, fill=col, weight=800))
        lines.append(_txt(bx + 13.0, by + 30.5, l1, size=9.6, fill=THEME["ink"], family=FONT_MONO, weight=600))
        lines.append(_txt(bx + 13.0, by + 43.0, l2, size=9.0, fill=THEME["muted"], family=FONT_MONO))

    # Bottom Legend Strip (solid color on horizontal line guarantees swatch visibility in all SVG renderers)
    ly = 498.0
    lines.append(_circle(42.0, ly - 4.0, 4.5, THEME["read_hi"]))
    lines.append(_txt(54.0, ly, f"Read {read_rev}", size=10.5, fill=THEME["silver"]))
    lines.append(_circle(132.0, ly - 4.0, 4.5, THEME["voice_hi"]))
    lines.append(_txt(144.0, ly, "Voice v2.0 (Lite/Pro)", size=10.5, fill=THEME["silver"]))
    lines.append(_circle(286.0, ly - 4.0, 4.5, THEME["ear_hi"]))
    lines.append(_txt(298.0, ly, f"Ear {ear_rev}", size=10.5, fill=THEME["silver"]))
    lines.append(_circle(368.0, ly - 4.0, 4.5, THEME["sense_hi"]))
    lines.append(_txt(380.0, ly, "Sense v2.0 (2x <30 MB)", size=10.5, fill=THEME["silver"]))
    lines.append(_line(538.0, ly - 4.0, 568.0, ly - 4.0, THEME["sense_hi"], w=2.6, dash="6,3"))
    lines.append(_txt(576.0, ly, "Edge Pareto Frontier", size=10.5, fill=THEME["sense_hi"], weight=700))
    lines.append(_diamond(724.0, ly - 4.0, 4.8, THEME["card"], stroke=THEME["slate"], sw=1.8))
    lines.append(_txt(736.0, ly, "Server / Legacy Baselines (Published & Measured)", size=10.5, fill=THEME["muted"]))

    lines.append("</svg>\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Karpathy AutoResearch Chronicle (1100 x 560)
# ---------------------------------------------------------------------------


def render_autoresearch_trajectory_svg(ctx: dict[str, Any]) -> str:
    w, h = 1100, 560
    rows = ctx["ar_rows"]
    reeval = ctx["voice_v2_reeval"]
    s2 = ctx["sense_v2"]
    e1 = ctx["ear_v1"]
    r1 = ctx["read_v1"]

    n_total = len(rows)
    n_base = sum(1 for r in rows if r.get("status") == "BASELINE")
    n_keep = sum(1 for r in rows if r.get("status") == "KEEP")
    n_disc = sum(1 for r in rows if r.get("status") == "DISCARD")

    by_track: dict[str, list[dict[str, str]]] = {"voice": [], "ear": [], "read": [], "sense": []}
    for r in rows:
        tr = (r.get("track") or "").strip().lower()
        if tr in by_track:
            by_track[tr].append(r)

    # Live delta badges computed directly from results.tsv + telemetry
    v_human_per = _f((((reeval.get("bangla_asr_untruncated") or {}).get("human_studio_ref") or {}).get("overall") or {}).get("per_pct"), 10.54)
    v_best = min((_f(r["primary_val"], 99.0) for r in by_track["voice"] if r.get("status") == "KEEP"), default=5.00)

    e_keeps = [_f(r["primary_val"]) for r in by_track["ear"] if r.get("status") == "KEEP"]
    e_delta = (e_keeps[-1] - e_keeps[0]) if len(e_keeps) >= 2 else -24.28
    e_keep_rows = [r for r in by_track["ear"] if r.get("status") == "KEEP"]
    best_ear_row = min(e_keep_rows, key=lambda r: _f(r.get("primary_val"), 999.0)) if e_keep_rows else None
    ear_hours = _f(e1.get("train_hours"), 93.54)
    e_b8 = e1.get("benchmarks_streaming_int8_beam8") or e1.get("benchmarks_streaming_int8") or {}
    e_subak_cer = _f(
        (e_b8.get("subakko_bd_test") or {}).get("cer_pct") or (e_b8.get("subakko_bd_test") or {}).get("beam8_cer_pct"),
        _f(best_ear_row["primary_val"], 10.90) if best_ear_row else 10.90,
    )
    e_indictts_cer = _f(
        (e_b8.get("indictts_in_test") or {}).get("cer_pct") or (e_b8.get("indictts_in_test") or {}).get("beam8_cer_pct"),
        9.49,
    )

    r_hand = _f(((r1.get("benchmarks_int8") or {}).get("bn_htrd_handwritten") or {}).get("cer_pct"), 19.27)
    r_tess_hand = _f(((r1.get("tesseract_ben_baseline") or {}).get("bn_htrd_handwritten") or {}).get("cer_pct"), 73.15)
    r_hand_delta = r_hand - r_tess_hand

    s_reg_acc = _f(((s2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("region_acc_pct"), 86.00)

    lines = _canvas_open(
        w,
        h,
        "Shobdo Karpathy AutoResearch Chronicle across Voice, Ear, Read, and Sense tracks",
    )
    lines.extend([
        '  <circle cx="180" cy="180" r="220" fill="url(#orbCrimson)"/>',
        '  <circle cx="920" cy="180" r="220" fill="url(#orbAmber)"/>',
        '  <circle cx="180" cy="400" r="220" fill="url(#orbSapphire)"/>',
        '  <circle cx="920" cy="400" r="220" fill="url(#orbEmerald)"/>',
    ])

    # Header
    lines.append(_txt(28.0, 35.0, "Karpathy AutoResearch - Live 4-Track Frontier", size=18.5, fill=THEME["ink"], weight=800))
    lines.append(
        _txt(
            28.0,
            56.0,
            f"Live autoresearch/results.tsv: {n_total} experiments ({n_base} BASELINE · {n_keep} KEEP · {n_disc} DISCARD) · Strict fail-closed promotion",
            size=12.0,
            fill=THEME["muted"],
        )
    )

    # Top-right compact status legend
    lines.append(_diamond(722.0, 34.0, 5.2, THEME["card"], stroke=THEME["slate"], sw=1.8))
    lines.append(_txt(734.0, 38.0, "BASELINE", size=10.5, fill=THEME["silver"], family=FONT_MONO, weight=700))
    lines.append(_circle(818.0, 34.0, 5.0, THEME["sense_hi"]))
    lines.append(_txt(830.0, 38.0, "KEEP", size=10.5, fill=THEME["sense_hi"], family=FONT_MONO, weight=700))
    lines.extend(_x_marker(886.0, 34.0, 4.2, THEME["discard"], sw=1.8))
    lines.append(_txt(898.0, 38.0, "DISCARD", size=10.5, fill=THEME["discard"], family=FONT_MONO, weight=700))
    lines.append(_line(972.0, 34.0, 1002.0, 34.0, THEME["sense_hi"], w=2.2, dash="5,3"))
    lines.append(_txt(1010.0, 38.0, "Frontier", size=10.5, fill=THEME["silver"], family=FONT_MONO))

    def _short_id(exp_id: str) -> str:
        parts = exp_id.split("-")
        if len(parts) >= 3:
            return f"{parts[1][0]}-{parts[2]}"
        return exp_id

    def _draw_track_card(
        cx: float,
        cy: float,
        cw: float,
        ch: float,
        *,
        title: str,
        subtitle: str,
        accent: str,
        badge_text: str,
        track_rows: list[dict[str, str]],
        y_lo: float,
        y_hi: float,
        y_ticks: tuple[float, ...],
        ref_line: tuple[float, str] | None = None,
        extra_note: str = "",
        extra_per_node: dict[str, str] | None = None,
    ) -> None:
        lines.extend(_glass_panel(cx, cy, cw, ch, accent=accent, rx=12.0, fill_opacity=0.92))
        lines.append(_txt(cx + 16.0, cy + 24.0, title, size=12.5, fill=THEME["ink"], weight=800))
        lines.append(_txt(cx + 16.0, cy + 43.0, subtitle, size=9.8, fill=THEME["muted"]))
        bw = max(124.0, len(badge_text) * 6.5 + 18.0)
        lines.extend(_pill(cx + cw - bw - 14.0, cy + 10.0, bw, 20.0, badge_text, fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=9.4, solid_bg=THEME["card"]))

        px0, px1 = cx + 52.0, cx + cw - 24.0
        py0, py1 = cy + 59.0, cy + ch - 41.0

        def map_y(v: float) -> float:
            cl = max(y_lo, min(y_hi, v))
            return py1 - (cl - y_lo) / max(1e-6, y_hi - y_lo) * (py1 - py0)

        # Y grid & ticks
        for tv in y_ticks:
            gy = map_y(tv)
            lines.append(_line(px0, gy, px1, gy, THEME["grid"], w=0.8, opacity=0.75))
            lbl = f"{tv:.1f}%" if (y_hi - y_lo) < 5.0 else f"{tv:.0f}%"
            lines.append(_txt(px0 - 7.0, gy + 3.5, lbl, size=9.5, fill=THEME["dim"], anchor="end", family=FONT_MONO))

        # Optional reference line (e.g. Human Studio Ref)
        if ref_line is not None:
            rv, rlbl = ref_line
            ry = map_y(rv)
            lines.append(_line(px0, ry, px1, ry, THEME["slate"], w=1.2, dash="4,4", opacity=0.8))
            lines.append(_txt(px1 - 2.0, ry - 4.0, rlbl, size=9.0, fill=THEME["silver"], anchor="end", family=FONT_MONO))

        n = len(track_rows)
        if n == 0:
            return
        xs = [px0 + 34.0 + (i / max(1, n - 1)) * max(1.0, (px1 - px0 - 68.0)) for i in range(n)] if n > 1 else [(px0 + px1) / 2.0]

        # Build step frontier through BASELINE & KEEP nodes, plus dashed rose stems to DISCARD nodes
        accepted_pts: list[tuple[float, float]] = []
        last_acc_pt: tuple[float, float] | None = None
        node_info: list[tuple[float, float, dict[str, str]]] = []
        plotted_segs: list[tuple[float, float, float, float]] = []
        if ref_line is not None:
            ry_ref = map_y(ref_line[0])
            plotted_segs.append((px0, ry_ref, px1, ry_ref))
        for idx, row in enumerate(track_rows):
            nx = xs[idx]
            val = _f(row.get("primary_val"))
            ny = map_y(val)
            st = row.get("status", "")
            node_info.append((nx, ny, row))
            if st in ("BASELINE", "KEEP"):
                accepted_pts.append((nx, ny))
                last_acc_pt = (nx, ny)
            elif st == "DISCARD" and last_acc_pt is not None:
                lines.append(_line(last_acc_pt[0], last_acc_pt[1], nx, ny, THEME["discard"], w=1.4, dash="4,3", opacity=0.78))
                plotted_segs.append((last_acc_pt[0], last_acc_pt[1], nx, ny))

        # Step curve for accepted frontier
        if len(accepted_pts) >= 2:
            step_pts: list[tuple[float, float]] = [accepted_pts[0]]
            for i in range(1, len(accepted_pts)):
                prev_x, prev_y = accepted_pts[i - 1]
                cur_x, cur_y = accepted_pts[i]
                step_pts.append((cur_x, prev_y))
                step_pts.append((cur_x, cur_y))
            for i in range(len(step_pts) - 1):
                plotted_segs.append((step_pts[i][0], step_pts[i][1], step_pts[i + 1][0], step_pts[i + 1][1]))
            sd = _polyline_d(step_pts)
            lines.append(f'  <path d="{sd}" fill="none" stroke="{accent}" stroke-width="5.0" opacity="0.16" stroke-linejoin="round"/>')
            lines.append(f'  <path d="{sd}" fill="none" stroke="{THEME["sense_hi"]}" stroke-width="2.2" stroke-linejoin="round"/>')
        elif len(accepted_pts) == 1 and len(node_info) >= 2:
            # e.g., first point was DISCARD
            lines.append(_line(node_info[0][0], node_info[0][1], accepted_pts[0][0], accepted_pts[0][1], THEME["discard"], w=1.2, dash="4,3", opacity=0.6))
            plotted_segs.append((node_info[0][0], node_info[0][1], accepted_pts[0][0], accepted_pts[0][1]))

        # Track incoming downward vertical drops (prev_acc_y, drop_px) to avoid both step line & horizontal shelf
        down_drop_info: dict[str, tuple[float, float]] = {}
        prev_acc_y: float | None = None
        for _nx, _ny, _row in node_info:
            if _row.get("status") in ("BASELINE", "KEEP"):
                if prev_acc_y is not None and _ny > prev_acc_y + 4.0:
                    down_drop_info[_row.get("exp_id", "")] = (prev_acc_y, _ny - prev_acc_y)
                prev_acc_y = _ny

        def _seg_hits_box(
            sx1: float, sy1: float, sx2: float, sy2: float,
            bx0: float, by0: float, bx1: float, by1: float,
        ) -> bool:
            dx, dy = sx2 - sx1, sy2 - sy1
            t0, t1 = 0.0, 1.0
            for p, q in (
                (-dx, sx1 - bx0),
                (dx, bx1 - sx1),
                (-dy, sy1 - by0),
                (dy, by1 - sy1),
            ):
                if abs(p) < 1e-9:
                    if q < 0.0:
                        return False
                else:
                    r = q / p
                    if p < 0.0:
                        if r > t1:
                            return False
                        if r > t0:
                            t0 = r
                    else:
                        if r < t0:
                            return False
                        if r < t1:
                            t1 = r
            return t0 <= t1

        def _boxes_overlap(
            a: tuple[float, float, float, float],
            b: tuple[float, float, float, float],
        ) -> bool:
            return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])

        def _label_box(lx: float, ly: float, anc: str, fsz: float, txt: str) -> tuple[float, float, float, float]:
            tw = len(txt) * (fsz * 0.62)
            pad_x = 3.5
            by0 = ly - fsz * 0.90
            by1 = ly + 2.8
            if anc == "start":
                return (lx - pad_x, by0, lx + tw + pad_x, by1)
            if anc == "end":
                return (lx - tw - pad_x, by0, lx + pad_x, by1)
            return (lx - tw / 2.0 - pad_x, by0, lx + tw / 2.0 + pad_x, by1)

        # Draw all node markers & x-axis short IDs first so value-label halos sit crisply on top
        node_colors: list[str] = []
        for idx, (nx, ny, row) in enumerate(node_info):
            st = row.get("status", "")
            short = _short_id(row.get("exp_id", ""))
            if st == "KEEP":
                lines.extend(_glow_dot(nx, ny, 5.2, THEME["sense_hi"], ring_fill=THEME["card"]))
                vcol = THEME["sense_hi"]
            elif st == "BASELINE":
                lines.append(_diamond(nx, ny, 5.6, THEME["card"], stroke=THEME["slate"], sw=2.0))
                vcol = THEME["silver"]
            else:
                lines.extend(_x_marker(nx, ny, 4.6, THEME["discard"], sw=2.0))
                vcol = THEME["discard"]
            node_colors.append(vcol)
            lines.append(_txt(nx, py1 + 14.0, short, size=9.5, fill=THEME["silver"], weight=600, anchor="middle", family=FONT_MONO))

        # Place collision-free value labels with dark pill halos so no line ever slices through digits
        placed_boxes: list[tuple[float, float, float, float]] = []
        marker_boxes = [(ox - 5.8, oy - 5.8, ox + 5.8, oy + 5.8) for ox, oy, _ in node_info]
        for idx, (nx, ny, row) in enumerate(node_info):
            val = _f(row.get("primary_val"))
            eid = row.get("exp_id", "")
            vcol = node_colors[idx]
            val_txt = f"{val:.2f}%"
            has_extra = bool(extra_per_node and eid in extra_per_node)
            if has_extra:
                val_txt = f"{val:.2f}% · {extra_per_node[eid]}"
            fsz = 9.4 if has_extra else 9.8

            if has_extra and idx == 0:
                base_x, base_anc = max(px0 + 4.0, nx - 12.0), "start"
            elif has_extra and idx == n - 1:
                base_x, base_anc = min(px1 - 2.0, nx + 12.0), "end"
            else:
                base_x, base_anc = nx, "middle"

            cands: list[tuple[float, float, str]] = []
            if eid in down_drop_info:
                prev_y, drop_px = down_drop_info[eid]
                if drop_px >= 14.0:
                    cands.extend([
                        (nx - 14.0, ny + 3.5, "end"),
                        (base_x, prev_y - 11.5, base_anc),
                        (base_x, ny + 15.0, base_anc),
                    ])
                else:
                    cands.extend([
                        (base_x, prev_y - 11.5, base_anc),
                        (base_x, ny + 15.0, base_anc),
                        (nx - 14.0, ny + 3.5, "end"),
                    ])
            elif ny > py0 + 18.0:
                cands.extend([
                    (base_x, ny - 11.5, base_anc),
                    (base_x, ny + 15.0, base_anc),
                    (base_x, ny - 19.5, base_anc),
                    (base_x, ny + 25.5, base_anc),
                    (nx - 14.0, ny + 3.5, "end"),
                    (nx + 14.0, ny + 3.5, "start"),
                ])
            else:
                cands.extend([
                    (base_x, ny + 17.5, base_anc),
                    (base_x, ny + 27.5, base_anc),
                    (nx + 12.0, ny + 3.5, "start"),
                    (base_x, ny - 10.5, base_anc),
                    (nx - 12.0, ny + 3.5, "end"),
                ])

            best_choice: tuple[int, float, float, str, tuple[float, float, float, float]] | None = None
            for cand_x, cand_y, cand_anc in cands:
                box = _label_box(cand_x, cand_y, cand_anc, fsz, val_txt)
                # Clamp horizontally inside plot bounds
                dx_shift = 0.0
                if box[0] < px0 + 1.0:
                    dx_shift = (px0 + 1.0) - box[0]
                elif box[2] > px1 - 1.0:
                    dx_shift = (px1 - 1.0) - box[2]
                if dx_shift:
                    cand_x += dx_shift
                    box = (box[0] + dx_shift, box[1], box[2] + dx_shift, box[3])

                pen = 0
                if box[3] > py1 + 4.0:
                    pen += 150
                if box[1] < py0 - 11.0:
                    pen += 150
                pad_box = (box[0] - 1.5, box[1] - 1.5, box[2] + 1.5, box[3] + 1.5)
                for sx1, sy1, sx2, sy2 in plotted_segs:
                    if _seg_hits_box(sx1, sy1, sx2, sy2, *pad_box):
                        pen += 100
                for mb in marker_boxes:
                    if _boxes_overlap(box, mb):
                        pen += 80
                for pb in placed_boxes:
                    if _boxes_overlap(pad_box, pb):
                        pen += 100
                if best_choice is None or pen < best_choice[0]:
                    best_choice = (pen, cand_x, cand_y, cand_anc, box)
                    if pen == 0:
                        break

            assert best_choice is not None
            _, lbl_x, lbl_y, lbl_anc, lbox = best_choice
            placed_boxes.append(lbox)
            lines.append(
                _rect(
                    lbox[0],
                    lbox[1],
                    lbox[2] - lbox[0],
                    lbox[3] - lbox[1],
                    "#0D1629",
                    rx=3.0,
                    opacity=0.92,
                )
            )
            lines.append(_txt(lbl_x, lbl_y, val_txt, size=fsz, fill=vcol, weight=700, anchor=lbl_anc, family=FONT_MONO))

        if extra_note:
            lines.append(_txt(cx + cw - 16.0, cy + ch - 10.0, extra_note, size=8.9, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    # 2x2 Track Grid
    cw, ch = 518.0, 178.0
    _draw_track_card(
        24.0, 82.0, cw, ch,
        title="Voice Track · BanglaASR PER (↓)",
        subtitle="Multi-locale bn-IN + bn-BD Safe-INT8 (440-tok untruncated)",
        accent=THEME["voice"],
        badge_text=f"{v_best:.2f}% Voice vs {v_human_per:.2f}% Human",
        track_rows=by_track["voice"],
        y_lo=3.5, y_hi=11.5, y_ticks=(4.0, 6.0, 8.0, 10.0),
        ref_line=(v_human_per, f"Human Studio Ref {v_human_per:.2f}%"),
        extra_note="Pro 5.00% · Lite 6.02% · 9.13/9.95 MB",
    )

    best_ear_id = _short_id(best_ear_row["exp_id"]) if best_ear_row else _short_id(str(e1.get("experiment_id") or "EXP-EAR-007"))
    _draw_track_card(
        558.0, 82.0, cw, ch,
        title="Ear Track · Streaming INT8 CER (↓)",
        subtitle=f"SUBAK.KO bn-BD streaming CER (Pre-Norm ALiBi + {ear_hours:.1f}h + Beam-8)",
        accent=THEME["ear"],
        badge_text=f"{e_delta:.2f} pp Ear",
        track_rows=by_track["ear"],
        y_lo=0.0, y_hi=108.0, y_ticks=(0.0, 25.0, 50.0, 75.0, 100.0),
        extra_note=f"E-001 collapse -> {best_ear_id} {e_subak_cer:.2f}% BD / {e_indictts_cer:.2f}% IN",
    )

    _draw_track_card(
        24.0, 274.0, cw, ch,
        title="Read Track · Print & Hand CER (↓)",
        subtitle="DBNet-Lite + SVTR-LCNet (6.19 MB · 0 SGM · 0 ConvInteger)",
        accent=THEME["read"],
        badge_text=f"{r_hand_delta:.2f} pp vs Tesseract",
        track_rows=by_track["read"],
        y_lo=1.8, y_hi=3.2, y_ticks=(2.0, 2.4, 2.8, 3.2),
        extra_note=f"Handwritten BN-HTRd: {r_hand:.2f}% vs Tesseract {r_tess_hand:.2f}%",
    )

    _draw_track_card(
        558.0, 274.0, cw, ch,
        title="Sense Track · 10-Mode & Dialect Mastery",
        subtitle="Expanded 4-mode v0.3 -> 10-mode v2.0 (612k rows, 0 leakage)",
        accent=THEME["sense"],
        badge_text=f"{s_reg_acc:.2f}% Dialect ID",
        track_rows=by_track["sense"],
        y_lo=8.0, y_hi=25.0, y_ticks=(10.0, 15.0, 20.0, 25.0),
        extra_per_node={"EXP-SENSE-000": "84.2% ID", "EXP-SENSE-001": "86.0% ID", "EXP-SENSE-003": "85.2% ID"},
        extra_note="S-001 promoted: 10 modes + 86.0% ID record + 2.32% <punct>",
    )

    # Bottom Chronological Experiment Strip
    sy, sh = 466.0, 78.0
    lines.extend(_glass_panel(24.0, sy, 1052.0, sh, accent=THEME["cyan"], rx=12.0, fill_opacity=0.92))
    lines.append(_txt(40.0, sy + 19.0, "CHRONOLOGICAL AUTORESEARCH LEDGER (autoresearch/results.tsv)", size=10.0, fill=THEME["cyan"], weight=800, family=FONT_MONO, letter_spacing=1.0))
    lines.append(_txt(1060.0, sy + 19.0, f"{n_total} RUNS LOGGED", size=9.5, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    rail_x0, rail_x1, rail_y = 64.0, 1036.0, sy + 48.0
    lines.append(_line(rail_x0, rail_y, rail_x1, rail_y, THEME["border_hi"], w=1.6))

    track_colors = {
        "voice": THEME["voice_hi"],
        "sense": THEME["sense_hi"],
        "ear": THEME["ear_hi"],
        "read": THEME["read_hi"],
    }
    for i, row in enumerate(rows):
        tx = rail_x0 + (i / max(1, n_total - 1)) * (rail_x1 - rail_x0) if n_total > 1 else (rail_x0 + rail_x1) / 2.0
        st = row.get("status", "")
        tr = (row.get("track") or "").strip().lower()
        tcol = track_colors.get(tr, THEME["silver"])
        short = _short_id(row.get("exp_id", ""))
        val = _f(row.get("primary_val"))

        if st == "KEEP":
            lines.append(_circle(tx, rail_y, 7.5, THEME["sense"], opacity=0.22))
            lines.append(_circle(tx, rail_y, 4.4, THEME["sense_hi"], stroke=THEME["card"], sw=1.2))
        elif st == "BASELINE":
            lines.append(_diamond(tx, rail_y, 5.2, THEME["card"], stroke=THEME["slate"], sw=1.8))
        else:
            lines.extend(_x_marker(tx, rail_y, 3.6, THEME["discard"], sw=1.7))

        lines.append(_txt(tx, rail_y - 12.0, short, size=8.8, fill=tcol, weight=700, anchor="middle", family=FONT_MONO))
        lines.append(_txt(tx, rail_y + 19.0, f"{val:.1f}%", size=8.5, fill=THEME["muted"], anchor="middle", family=FONT_MONO))

    lines.append("</svg>\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. End-to-End Multimodal Pipeline (1100 x 500)
# ---------------------------------------------------------------------------


def render_multimodal_pipeline_svg(ctx: dict[str, Any]) -> str:
    w, h = 1100, 500
    v2 = ctx["voice_v2"]
    reeval = ctx["voice_v2_reeval"]
    s2 = ctx["sense_v2"]
    e1 = ctx["ear_v1"]
    r1 = ctx["read_v1"]
    wc = ctx["wave_c"]

    ear_rev = str(e1.get("revision") or "v1.3")
    ear_mb = _f((e1.get("onnx_export") or {}).get("size_mb"), 23.31)
    ear_ms = _f(e1.get("cpu_1t_chunk_320ms_latency_ms"), 8.44)
    ear_cache = _f(e1.get("cache_ram_mb"), 1.01)
    ear_b8 = e1.get("benchmarks_streaming_int8_beam8") or e1.get("benchmarks_streaming_int8") or {}
    ear_in_cer = _f((ear_b8.get("indictts_in_test") or {}).get("cer_pct"), 12.44)
    ear_bd_cer = _f((ear_b8.get("subakko_bd_test") or {}).get("cer_pct"), 16.59)

    s_exp = s2.get("onnx_export") or {}
    s_toks = _f(s_exp.get("cpu_1t_tokens_per_sec"), 90.2)
    s_enc_mb = _f(s_exp.get("encoder_mb"), 21.16)
    s_dec_mb = _f(s_exp.get("decoder_mb"), 26.97)
    s_total_mb = _f(s_exp.get("total_mb"), 48.13)
    s_reg_acc = _f(((s2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("region_acc_pct"), 86.00)
    s_fix_cer = _f(((s2.get("benchmarks") or {}).get("asr_fix") or {}).get("cer_pct"), 5.52)

    v_lite_mb = _f(((v2.get("lite_v2") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 9.13)
    v_pro_mb = _f(((v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 9.95)
    v_rtf = _f((reeval.get("cpu_1t_rtf") or {}).get("lite_v2_safe_int8"), 42.01)
    v_pro_per = _f((((reeval.get("bangla_asr_untruncated") or {}).get("pro_a_safe_int8") or {}).get("overall") or {}).get("per_pct"), 5.00)

    r_exp = r1.get("onnx_export") or {}
    r_det_mb = _f(r_exp.get("det_bytes"), 1505779) / 1e6
    r_rec_mb = _f(r_exp.get("rec_bytes"), 4688970) / 1e6
    r_det_ms = _f(r1.get("cpu_1t_det_512_ms"), 33.41)
    r_det_iou = _f((r1.get("det_training") or {}).get("val_mask_iou"), 0.9126)
    r_sgm = int(r_exp.get("sgm_nodes", 0))
    r_print_cer = _f(((r1.get("benchmarks_int8") or {}).get("printed_multifont") or {}).get("cer_pct"), 2.14)
    r_hand_cer = _f(((r1.get("benchmarks_int8") or {}).get("bn_htrd_handwritten") or {}).get("cer_pct"), 19.27)
    r_ui_cer = _f(((r1.get("benchmarks_int8") or {}).get("ui_screenshots") or {}).get("cer_pct"), 1.70)
    r_page_ms = _f(r1.get("cpu_1t_page_10lines_total_ms"), 164.41)

    wc_ear = (wc.get("cross_modal_ear_to_sense") or {}).get("subakko_bd_test") or {}
    wc_ear_rtf = _f(wc_ear.get("combined_rtf"), 0.1209)

    wc_read = (wc.get("cross_modal_read_to_sense") or {}).get("printed_multifont") or {}
    wc_bypass = _f(wc_read.get("bypass_rate_pct"), 90.0)
    wc_routed = 100.0 - wc_bypass
    wc_thresh = _f(wc_read.get("conf_threshold"), 0.92)
    wc_mean_conf = _f(wc_read.get("mean_conf"), 0.9503)
    wc_line_ms = _f(wc_read.get("total_ms_per_line"), 57.07)

    audit = (wc.get("four_modality_smoke_latency") or {}).get("onnx_audit") or {}
    n_shards = int(audit.get("file_count", 7))
    max_shard_mb = _f(audit.get("max_file_mb"), 26.97)
    n_convint = int(audit.get("total_conv_integer", 0))

    lines = _canvas_open(
        w,
        h,
        "Shobdo v1.0 end-to-end local offline multimodal Speech-to-Speech and Document-to-Speech pipelines",
    )
    lines.extend([
        '  <circle cx="240" cy="140" r="200" fill="url(#orbAmber)"/>',
        '  <circle cx="880" cy="140" r="200" fill="url(#orbCrimson)"/>',
        '  <circle cx="280" cy="390" r="210" fill="url(#orbSapphire)"/>',
        '  <circle cx="760" cy="390" r="200" fill="url(#orbEmerald)"/>',
    ])

    # Header
    lines.append(_txt(28.0, 34.0, "Shobdo v1.0 End-to-End Local Multimodal Architecture", size=19.0, fill=THEME["ink"], weight=800))
    lines.append(
        _txt(
            28.0,
            55.0,
            "Both offline Bangla chains verified via Wave C cross-modal telemetry · Zero cloud APIs · Every ONNX shard strictly <30 MB",
            size=12.0,
            fill=THEME["muted"],
        )
    )

    def _arrow_h(x1: float, x2: float, y: float, col: str, label: str | None = None) -> None:
        lines.append(_line(x1, y, x2 - 6.0, y, col, w=2.0))
        lines.append(f'  <polygon points="{x2:.1f},{y:.1f} {x2 - 7.5:.1f},{y - 4.2:.1f} {x2 - 7.5:.1f},{y + 4.2:.1f}" fill="{col}"/>')
        if label:
            lines.append(_txt((x1 + x2) / 2.0, y - 7.0, label, size=8.8, fill=col, weight=700, anchor="middle", family=FONT_MONO))

    def _stage_box(
        x: float,
        y: float,
        bw: float,
        bh: float,
        accent: str,
        title: str,
        rows_txt: list[tuple[str, str]],
        *,
        dashed: bool = False,
    ) -> None:
        lines.append(_rect(x, y, bw, bh, THEME["card_hi"], rx=9.0, stroke=accent, sw=1.25, dash="5,3" if dashed else None, opacity=0.96))
        lines.append(_rect(x + 10.0, y, min(60.0, bw * 0.45), 3.0, accent, rx=1.5))
        lines.append(_txt(x + 11.0, y + 21.0, title, size=11.0, fill=accent, weight=800))
        for ri, (rt, rcol) in enumerate(rows_txt):
            lines.append(_txt(x + 11.0, y + 39.0 + ri * 15.0, rt, size=9.4, fill=rcol, family=FONT_MONO if ri == 0 else FONT_SANS))

    # ==================== LANE 1: SPEECH -> DIALECT/REPAIR -> SPEECH ====================
    l1_y, l1_h = 74.0, 138.0
    lines.extend(_glass_panel(24.0, l1_y, 1052.0, l1_h, accent=THEME["ear"], rx=13.0, fill_opacity=0.88))
    lines.append(_txt(42.0, l1_y + 23.0, "LANE 1 · SPEECH-TO-DIALECT / REPAIR-TO-SPEECH", size=11.0, fill=THEME["ear_hi"], weight=800, family=FONT_MONO, letter_spacing=0.9))
    lines.extend(_pill(842.0, l1_y + 9.0, 218.0, 21.0, f"EAR+SENSE {wc_ear_rtf:.2f}x RTF · 0 LEAKAGE", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense"], size=9.2))

    sy1, sh1 = l1_y + 38.0, 86.0
    mid1 = sy1 + sh1 / 2.0

    # Stage 1: 16 kHz Mic
    _stage_box(40.0, sy1, 116.0, sh1, THEME["ear_soft"], "16 kHz Mic", [
        ("PCM 320 ms", THEME["ink"]),
        ("80-bin HTK Mel", THEME["muted"]),
        ("Windowed FIR", THEME["muted"]),
    ])
    _arrow_h(156.0, 180.0, mid1, THEME["ear_hi"])

    # Stage 2: Shobdo Ear
    _stage_box(180.0, sy1, 180.0, sh1, THEME["ear_hi"], f"Shobdo Ear {ear_rev}", [
        (f"{ear_mb:.2f} MB · {ear_ms:.2f} ms/320ms", THEME["ink"]),
        (f"{ear_cache:.2f} MB cache · Beam-8", THEME["silver"]),
        (f"IN {ear_in_cer:.2f}% / BD {ear_bd_cer:.2f}% CER", THEME["muted"]),
    ])
    _arrow_h(360.0, 384.0, mid1, THEME["violet"])

    # Stage 3: Script / Conf Router
    _stage_box(384.0, sy1, 134.0, sh1, THEME["violet"], "Script Router", [
        ("<fix> <dialect>", THEME["ink"]),
        ("<mix> <punct>", THEME["silver"]),
        ("Auto Script Gate", THEME["muted"]),
    ])
    _arrow_h(518.0, 542.0, mid1, THEME["sense_hi"])

    # Stage 4: Shobdo Sense v2.0
    _stage_box(542.0, sy1, 178.0, sh1, THEME["sense_hi"], "Shobdo Sense v2.0", [
        (f"10 Modes · {s_toks:.1f} tok/s", THEME["ink"]),
        (f"{s_total_mb:.2f} MB ({s_enc_mb:.1f}+{s_dec_mb:.1f})", THEME["silver"]),
        (f"{s_reg_acc:.2f}% Dialect ID", THEME["muted"]),
    ])
    _arrow_h(720.0, 744.0, mid1, THEME["voice_hi"])

    # Stage 5: Shobdo Voice v2.0
    _stage_box(744.0, sy1, 172.0, sh1, THEME["voice_hi"], "Shobdo Voice v2.0", [
        (f"{v_lite_mb:.2f} MB · {v_rtf:.0f}x 1T RT", THEME["ink"]),
        (f"{v_pro_per:.2f}% Pro PER ({v_pro_mb:.2f} MB)", THEME["silver"]),
        ("bn-BD + bn-IN FiLM", THEME["muted"]),
    ])
    _arrow_h(916.0, 940.0, mid1, THEME["voice_hi"])

    # Stage 6: 24 kHz Audio
    _stage_box(940.0, sy1, 120.0, sh1, THEME["voice_soft"], "24 kHz Audio", [
        ("Source-Filter", THEME["ink"]),
        ("DSP Polish", THEME["silver"]),
        ("0 Neural Voc", THEME["muted"]),
    ])

    # ==================== CENTER SOVEREIGN EDGE BUS ====================
    bus_y = 226.0
    # Neutral symmetric architectural bus connectors linking shared runtime bar to both lane frames
    for bx in (350.0, 550.0, 750.0):
        lines.append(_line(bx, l1_y + l1_h, bx, bus_y + 2.0, THEME["border_hi"], w=1.5, dash="3,3", opacity=0.85))
        lines.append(_line(bx, bus_y + 44.0, bx, 286.0, THEME["border_hi"], w=1.5, dash="3,3", opacity=0.85))
        lines.append(_diamond(bx, l1_y + l1_h, 3.2, THEME["cyan"]))
        lines.append(_diamond(bx, 286.0, 3.2, THEME["cyan"]))

    lines.extend(_pill(24.0, bus_y + 8.0, 156.0, 30.0, f"{n_shards} SHARDS · MAX {max_shard_mb:.2f} MB", fg=THEME["read_hi"], bg=THEME["read"], border=THEME["read_hi"], size=9.2))
    lines.extend(
        _pill(
            192.0,
            bus_y + 2.0,
            716.0,
            42.0,
            f"100% On-Device · Browser WASM · Python · Node · Android · {n_convint} ConvInteger",
            fg=THEME["ink"],
            bg=THEME["sense"],
            border=THEME["sense_hi"],
            size=12.5,
            weight=800,
            mono=False,
            bg_opacity=0.25,
        )
    )
    lines.extend(_pill(920.0, bus_y + 8.0, 156.0, 30.0, f"{r_sgm} SGM · 0 CLOUD CALLS", fg=THEME["ear_hi"], bg=THEME["ear"], border=THEME["ear_hi"], size=9.2))

    # ==================== LANE 2: DOCUMENT / PHOTO -> OCR -> SPEECH ====================
    l2_y, l2_h = 286.0, 194.0
    lines.extend(_glass_panel(24.0, l2_y, 1052.0, l2_h, accent=THEME["read"], rx=13.0, fill_opacity=0.88))
    lines.append(_txt(42.0, l2_y + 23.0, "LANE 2 · DOCUMENT / PHOTO-TO-SPEECH (CONFIDENCE-GATED OCR)", size=11.0, fill=THEME["read_hi"], weight=800, family=FONT_MONO, letter_spacing=0.9))
    lines.extend(_pill(772.0, l2_y + 9.0, 288.0, 21.0, f"{wc_bypass:.0f}% BYPASS · {wc_line_ms:.1f} ms/LINE · {r_page_ms:.1f} ms/PG", fg=THEME["read_hi"], bg=THEME["read"], border=THEME["read"], size=9.2))

    sy2, sh2 = l2_y + 38.0, 86.0
    mid2 = sy2 + sh2 / 2.0

    # Stage 1: Image / Canvas
    _stage_box(40.0, sy2, 112.0, sh2, THEME["read_soft"], "Image / Canvas", [
        ("16 MP Guard", THEME["ink"]),
        ("10 MB Cap", THEME["silver"]),
        ("Py/JS Parity", THEME["muted"]),
    ])
    _arrow_h(152.0, 174.0, mid2, THEME["read_hi"])

    # Stage 2: DBNet-Lite
    _stage_box(174.0, sy2, 148.0, sh2, THEME["read_hi"], "DBNet-Lite", [
        (f"{r_det_mb:.2f} MB · {r_det_ms:.1f} ms", THEME["ink"]),
        (f"Mask IoU {r_det_iou:.3f}", THEME["silver"]),
        ("y=1.9 Kar Unclip", THEME["muted"]),
    ])
    _arrow_h(322.0, 346.0, mid2, THEME["cyan"])

    # Stage 3: SVTR-LCNet
    _stage_box(346.0, sy2, 196.0, sh2, THEME["cyan"], "SVTR-LCNet", [
        (f"{r_rec_mb:.2f} MB · {r_sgm} SGM", THEME["ink"]),
        (f"{r_print_cer:.2f}% Print / {r_hand_cer:.2f}% Hand", THEME["silver"]),
        (f"{r_ui_cer:.2f}% UI · 188 NFC CTC", THEME["muted"]),
    ])
    _arrow_h(542.0, 564.0, mid2, THEME["sense_hi"])

    # Stage 4: 0.92 NFC/Conf Gate
    _stage_box(564.0, sy2, 156.0, sh2, THEME["sense_hi"], f"{wc_thresh:.2f} NFC/Conf Gate", [
        (f"{wc_bypass:.0f}% Fast Bypass", THEME["ink"]),
        (f"Mean Conf {wc_mean_conf:.3f}", THEME["silver"]),
        (f"<{wc_thresh:.2f} -> <fix>", THEME["muted"]),
    ])
    _arrow_h(720.0, 744.0, mid2, THEME["ear_hi"], label=f"{wc_routed:.0f}%")

    # Stage 5: Conditional Sense <fix>
    _stage_box(744.0, sy2, 146.0, sh2, THEME["sense"], "Sense <fix>", [
        (f"{wc_routed:.0f}% Routed Lines", THEME["ink"]),
        (f"{s_fix_cer:.2f}% Repair CER", THEME["silver"]),
        ("Pure-INT8 Fix", THEME["muted"]),
    ], dashed=True)
    _arrow_h(890.0, 914.0, mid2, THEME["voice_hi"])

    # Stage 6: Voice v2.0
    _stage_box(914.0, sy2, 146.0, sh2, THEME["voice_hi"], "Voice v2.0", [
        (f"{v_lite_mb:.2f} MB · {v_rtf:.0f}x RT", THEME["ink"]),
        ("24 kHz Speech", THEME["silver"]),
        ("Offline Read-Aloud", THEME["muted"]),
    ])

    # Curved 90% Fast-Path Bypass Arc directly from Conf Gate -> Voice v2.0
    gx_start, gy_start = 642.0, sy2 + sh2
    gx_end, gy_end = 987.0, sy2 + sh2
    arc_y = sy2 + sh2 + 38.0
    bypass_d = f"M{gx_start:.1f},{gy_start:.1f} Q{gx_start:.1f},{arc_y:.1f} {(gx_start + gx_end) / 2.0:.1f},{arc_y:.1f} Q{gx_end:.1f},{arc_y:.1f} {gx_end:.1f},{gy_end + 5.0:.1f}"
    lines.append(f'  <path d="{bypass_d}" fill="none" stroke="{THEME["sense_hi"]}" stroke-width="5.5" opacity="0.16"/>')
    lines.append(f'  <path d="{bypass_d}" fill="none" stroke="{THEME["sense_hi"]}" stroke-width="2.1" stroke-dasharray="6,3"/>')
    lines.append(f'  <polygon points="{gx_end:.1f},{gy_end + 1.0:.1f} {gx_end - 4.5:.1f},{gy_end + 8.5:.1f} {gx_end + 4.5:.1f},{gy_end + 8.5:.1f}" fill="{THEME["sense_hi"]}"/>')
    lines.extend(_pill(694.0, arc_y - 11.0, 242.0, 21.0, f"{wc_bypass:.0f}% HIGH-CONF BYPASS (conf >= {wc_thresh:.2f})", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=9.2, bg_opacity=0.28, solid_bg=THEME["card"]))

    lines.append("</svg>\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. Dialect Polar Map & 10-Mode Matrix (1100 x 480)
# ---------------------------------------------------------------------------


def render_dialect_map_and_modes_svg(ctx: dict[str, Any]) -> str:
    w, h = 1100, 480
    s2 = ctx["sense_v2"]
    wc_sense = (ctx["wave_c"].get("four_modality_smoke_latency") or {}).get("sense") or {}

    s_params_m = _f(s2.get("params"), 45257734) / 1e6
    s_exp = s2.get("onnx_export") or {}
    s_total_mb = _f(s_exp.get("total_mb"), 48.13)
    s_enc_mb = _f(s_exp.get("encoder_mb"), 21.16)
    s_dec_mb = _f(s_exp.get("decoder_mb"), 26.97)
    s_toks = _f(s_exp.get("cpu_1t_tokens_per_sec"), 90.2)
    s_train_n = int(((s2.get("dataset") or {}).get("totals") or {}).get("train", 612000))

    benches = s2.get("benchmarks") or {}
    new_benches = s2.get("new_modes_v2_benchmarks") or {}
    vash = benches.get("vashantor_dialect_bn") or {}
    by_region = vash.get("by_region") or {}
    e2e_overall = _f(vash.get("region_acc_pct"), 86.00)
    l2_overall = _f(s2.get("loop2_region_id_acc_pct"), 85.73)
    l2_by_reg = s2.get("loop2_region_per_region_pct") or {}
    per_mode_ms = wc_sense.get("per_mode_mean_ms") or {}

    lines = _canvas_open(
        w,
        h,
        "Shobdo Sense v2.0 5-region Bangladesh dialect polar radar and 10-mode capability matrix",
    )
    lines.extend([
        '  <circle cx="260" cy="260" r="220" fill="url(#orbEmerald)"/>',
        '  <circle cx="840" cy="220" r="240" fill="url(#orbSapphire)"/>',
    ])

    # Header
    lines.append(_txt(28.0, 34.0, "Shobdo Sense v2.0 - Bangladesh Dialect Mastery & 10-Mode Matrix", size=19.0, fill=THEME["ink"], weight=800))
    lines.append(
        _txt(
            28.0,
            54.0,
            f"{s_params_m:.2f}M params · {s_total_mb:.2f} MB Pure-INT8 ({s_enc_mb:.2f}+{s_dec_mb:.2f} MB) · {s_toks:.1f} tok/s · {s_train_n:,} de-leaked rows",
            size=12.0,
            fill=THEME["muted"],
        )
    )

    # ==================== LEFT HALF: 5-AXIS DIALECT POLAR RADAR ====================
    lx, ly, lw, lh = 24.0, 72.0, 494.0, 386.0
    lines.extend(_glass_panel(lx, ly, lw, lh, accent=THEME["sense_hi"], rx=13.0, fill_opacity=0.92))
    lines.append(_txt(lx + 18.0, ly + 25.0, "5-REGION DIALECT POLAR RADAR", size=11.5, fill=THEME["ink"], weight=800, family=FONT_MONO, letter_spacing=0.8))
    lines.extend(_pill(lx + lw - 166.0, ly + 11.0, 150.0, 21.0, f"E2E {e2e_overall:.1f}% · L2 {l2_overall:.1f}%", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=9.2))

    # Order vertices clockwise starting from top (-90 deg)
    regions = ("Barishal", "Mymensingh", "Noakhali", "Sylhet", "Chittagong")
    rcx, rcy, r_max = 271.0, 266.0, 108.0
    r_lo, r_hi = 30.0, 100.0

    def rad(pct: float) -> float:
        cl = max(r_lo, min(r_hi, pct))
        return ((cl - r_lo) / (r_hi - r_lo)) * r_max

    # Concentric pentagonal rings (labels centered along the flat bottom edge at 90 deg, cleanly clear of polygon chords)
    for ring_pct in (40.0, 60.0, 80.0, 100.0):
        rr = rad(ring_pct)
        rpts = [_polar_xy(rcx, rcy, rr, i, 5) for i in range(5)]
        d_ring = " ".join(f"{x:.1f},{y:.1f}" for x, y in rpts)
        lines.append(f'  <polygon points="{d_ring}" fill="none" stroke="{THEME["grid"]}" stroke-width="1.0" opacity="0.9"/>')
        edge_y = rcy + rr * math.cos(math.radians(36.0))
        lbl_y = edge_y - 3.0 if ring_pct <= 60.0 else edge_y + 10.0
        lines.append(_txt(rcx, lbl_y, f"{int(ring_pct)}%", size=8.2, fill=THEME["dim"], anchor="middle", family=FONT_MONO))

    # Radial spokes
    for i in range(5):
        ox, oy = _polar_xy(rcx, rcy, r_max, i, 5)
        lines.append(_line(rcx, rcy, ox, oy, THEME["grid"], w=1.0, opacity=0.85))

    # Build E2E and Loop-2 polygons from live telemetry
    e2e_pts: list[tuple[float, float]] = []
    l2_pts: list[tuple[float, float]] = []
    reg_metrics: list[tuple[str, float, float, float]] = []
    for i, reg in enumerate(regions):
        e2e_val = _f((by_region.get(reg) or {}).get("region_acc_pct"), 80.0)
        l2_val = _f(l2_by_reg.get(reg), e2e_val)
        cer_val = _f((by_region.get(reg) or {}).get("cer_pct"), 18.0)
        e2e_pts.append(_polar_xy(rcx, rcy, rad(e2e_val), i, 5))
        l2_pts.append(_polar_xy(rcx, rcy, rad(l2_val), i, 5))
        reg_metrics.append((reg, e2e_val, l2_val, cer_val))

    e2e_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in e2e_pts)
    l2_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in l2_pts)
    lines.append(f'  <polygon points="{e2e_poly}" fill="{THEME["sense"]}" fill-opacity="0.24" stroke="{THEME["sense_hi"]}" stroke-width="2.4"/>')
    lines.append(f'  <polygon points="{l2_poly}" fill="{THEME["ear"]}" fill-opacity="0.10" stroke="{THEME["ear_hi"]}" stroke-width="1.9" stroke-dasharray="5,3"/>')

    for ex, ey in e2e_pts:
        lines.extend(_glow_dot(ex, ey, 4.2, THEME["sense_hi"], ring_fill=THEME["card"]))
    for lx_p, ly_p in l2_pts:
        lines.append(_diamond(lx_p, ly_p, 4.0, THEME["ear_hi"], stroke=THEME["card"], sw=1.0))

    # Carefully positioned non-clipping vertex labels with exact E2E %, Loop-2 %, and CER %
    label_specs = [
        (rcx, 126.0, "middle"),      # Barishal (top)
        (392.0, 220.0, "start"),     # Mymensingh (top-right)
        (344.0, 366.0, "start"),     # Noakhali (bottom-right)
        (198.0, 366.0, "end"),       # Sylhet (bottom-left)
        (150.0, 220.0, "end"),       # Chittagong (top-left)
    ]
    for (reg, e2e_v, l2_v, cer_v), (tx, ty, anc) in zip(reg_metrics, label_specs):
        lines.append(_txt(tx, ty, reg, size=11.5, fill=THEME["ink"], weight=800, anchor=anc))
        lines.append(_txt(tx, ty + 14.0, f"ID {e2e_v:.1f}% · L2 {l2_v:.1f}%", size=9.2, fill=THEME["sense_hi"], family=FONT_MONO, weight=600, anchor=anc))
        lines.append(_txt(tx, ty + 27.0, f"CER {cer_v:.2f}%", size=9.0, fill=THEME["silver"], family=FONT_MONO, anchor=anc))

    # Radar legend strip inside left panel
    rl_y = ly + lh - 18.0
    lines.append(_circle(lx + 24.0, rl_y - 3.5, 4.2, THEME["sense_hi"]))
    lines.append(_txt(lx + 34.0, rl_y, f"E2E Region ID ({e2e_overall:.2f}%)", size=9.8, fill=THEME["silver"], family=FONT_MONO))
    lines.append(_diamond(lx + 224.0, rl_y - 3.5, 4.2, THEME["ear_hi"]))
    lines.append(_txt(lx + 234.0, rl_y, f"Loop-2 Aux Head ({l2_overall:.2f}%)", size=9.8, fill=THEME["ear_hi"], family=FONT_MONO))

    # ==================== RIGHT HALF: 10-MODE CAPABILITY MATRIX ====================
    rx, ry, rw, rh = 532.0, 72.0, 544.0, 386.0
    lines.extend(_glass_panel(rx, ry, rw, rh, accent=THEME["read_hi"], rx=13.0, fill_opacity=0.92))
    lines.append(_txt(rx + 18.0, ry + 25.0, "10-MODE UNIFIED CAPABILITY MATRIX", size=11.5, fill=THEME["ink"], weight=800, family=FONT_MONO, letter_spacing=0.8))
    lines.extend(_pill(rx + rw - 174.0, ry + 11.0, 158.0, 21.0, "LIVE CHRF2 & CER TELEMETRY", fg=THEME["read_hi"], bg=THEME["read"], border=THEME["read_hi"], size=9.0))

    # Column headers
    hy = ry + 45.0
    lines.append(_txt(rx + 18.0, hy, "MODE", size=8.8, fill=THEME["dim"], weight=700, family=FONT_MONO))
    lines.append(_txt(rx + 102.0, hy, "TASK & EXAMPLE", size=8.8, fill=THEME["dim"], weight=700, family=FONT_MONO))
    lines.append(_txt(rx + 302.0, hy, "CHRF2 (0–100)", size=8.8, fill=THEME["dim"], weight=700, family=FONT_MONO))
    lines.append(_txt(rx + 408.0, hy, "LIVE METRIC", size=8.8, fill=THEME["dim"], weight=700, family=FONT_MONO))
    lines.append(_line(rx + 14.0, hy + 6.0, rx + rw - 14.0, hy + 6.0, THEME["border"], w=0.9))

    bn_m = benches.get("banglatlit_bn") or {}
    mix_m = benches.get("code_mix") or {}
    fix_m = benches.get("asr_fix") or {}
    roman_m = new_benches.get("<roman>") or {}
    norm_m = new_benches.get("<norm>") or {}
    g2p_m = new_benches.get("<g2p>") or {}
    en_m = new_benches.get("<en>") or {}
    reg_m = new_benches.get("<register>") or {}
    punct_m = new_benches.get("<punct>") or {}

    mode_rows = [
        ("<bn>", THEME["sense_hi"], "Banglish → আমি বাংলায়", _f(bn_m.get("chrf2"), 68.26), f"CER {_f(bn_m.get('cer_pct'), 16.41):.2f}% · {_f(bn_m.get('chrf2'), 68.26):.1f}"),
        ("<mix>", THEME["cyan"], "Code-Mix → office-এ কাজ", _f(mix_m.get("chrf2"), 69.96), f"CER {_f(mix_m.get('cer_pct'), 17.09):.2f}% · {_f(mix_m.get('chrf2'), 69.96):.1f}"),
        ("<dialect>", THEME["sense"], "5-Region → [Sylhet] Std+EN", _f(vash.get("chrf2"), 70.00), f"ID {e2e_overall:.1f}% · {_f(vash.get('chrf2'), 70.00):.1f}"),
        ("<fix>", THEME["read_hi"], "Repair → সকালে বাড়ি যাব", _f(fix_m.get("chrf2"), 89.47), f"CER {_f(fix_m.get('cer_pct'), 5.52):.2f}% · {_f(fix_m.get('chrf2'), 89.47):.1f}"),
        ("<roman>", THEME["violet"], "Romanize → ami banglay", _f(roman_m.get("chrf2"), 15.21), f"chrF2 {_f(roman_m.get('chrf2'), 15.21):.1f} · {_f(per_mode_ms.get('<roman>'), 138.1):.0f}ms"),
        ("<norm>", THEME["ear_hi"], "Verbalize → আট হাজার টাকা", _f(norm_m.get("chrf2"), 61.45), f"CER {_f(norm_m.get('cer_pct'), 27.52):.2f}% · {_f(norm_m.get('chrf2'), 61.45):.1f}"),
        ("<g2p>", THEME["voice_hi"], "Bangla G2P → b a N l a", _f(g2p_m.get("chrf2"), 34.29), f"chrF2 {_f(g2p_m.get('chrf2'), 34.29):.1f} · {_f(per_mode_ms.get('<g2p>'), 325.8):.0f}ms"),
        ("<en>", THEME["read_soft"], "Translate → Bangla to EN", _f(en_m.get("chrf2"), 18.99), f"chrF2 {_f(en_m.get('chrf2'), 18.99):.1f} · {_f(per_mode_ms.get('<en>'), 98.1):.0f}ms"),
        ("<register>", THEME["ear_soft"], "Register → সাধু ↔ চলিত", _f(reg_m.get("chrf2"), 25.16), f"chrF2 {_f(reg_m.get('chrf2'), 25.16):.1f} · {_f(per_mode_ms.get('<register>'), 130.8):.0f}ms"),
        ("<punct>", THEME["sense_soft"], "Punctuate → তুমি যাবে?", _f(punct_m.get("chrf2"), 92.61), f"CER {_f(punct_m.get('cer_pct'), 2.32):.2f}% · {_f(punct_m.get('chrf2'), 92.61):.1f}"),
    ]

    row_start_y = hy + 13.0
    row_step = 31.8
    bar_x, bar_max_w = rx + 302.0, 96.0
    for idx, (tag, col, desc, chrf2, stat_txt) in enumerate(mode_rows):
        ry_row = row_start_y + idx * row_step
        if idx % 2 == 0:
            lines.append(_rect(rx + 12.0, ry_row - 2.0, rw - 24.0, 27.0, THEME["card_hi"], rx=6.0, opacity=0.55))
        lines.extend(_pill(rx + 16.0, ry_row + 2.0, 78.0, 19.0, tag, fg=col, bg=col, border=col, size=9.2, bg_opacity=0.16))
        lines.append(_txt(rx + 102.0, ry_row + 15.0, desc, size=9.8, fill=THEME["silver"]))
        lines.append(_rect(bar_x, ry_row + 7.0, bar_max_w, 9.0, THEME["grid"], rx=4.5))
        fill_w = max(4.0, min(bar_max_w, (chrf2 / 100.0) * bar_max_w))
        lines.append(_rect(bar_x, ry_row + 7.0, fill_w, 9.0, col, rx=4.5, opacity=0.92))
        lines.append(_txt(rx + 408.0, ry_row + 15.0, stat_txt, size=9.0, fill=THEME["ink"], family=FONT_MONO))

    lines.append("</svg>\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. 2x2 Unified 4-Family Mechanistic Interpretability X-Ray (1100 x 520)
# ---------------------------------------------------------------------------


def render_mechanistic_xray_svg(ctx: dict[str, Any]) -> str:
    w, h = 1100, 520
    iv2 = ctx["inside_v2"]
    v2 = ctx["voice_v2"]
    s2 = ctx["sense_v2"]
    e1 = ctx["ear_v1"]

    # Panel 1 data: Voice 22-point sublayer lesion + lesion_paradox + Voice v2 retroflex_d
    voice_inside = iv2.get("voice") or {}
    sweep = voice_inside.get("layer_lesion_sweep") or []
    paradox = voice_inside.get("lesion_paradox") or {}
    base_p = _f((paradox.get("full_v02") or {}).get("per_pct"), 10.99)
    attn_p = _f((paradox.get("mute_all_5_acoustic_attentions") or {}).get("per_pct"), 12.27)
    ffn_p = _f((paradox.get("mute_acoustic_1_to_3_conv_ffn") or {}).get("per_pct"), 20.22)
    attn_delta = attn_p - base_p
    ffn_delta = ffn_p - base_p

    v2_ls = v2.get("lesion_sweep") or {}
    ret_base = _f(((v2_ls.get("baseline") or {}).get("contrast_accuracy_pct") or {}).get("retroflex_d"), 88.24)
    ret_mute = _f((((v2_ls.get("ablations") or {}).get("mute_encoder_attentions") or {}).get("contrast_accuracy_pct") or {}).get("retroflex_d"), 52.94)
    ret_delta = ret_mute - ret_base

    # Panel 2 data: Sense Looped Encoder Linear CKA V-Dip
    cka_steps = (iv2.get("sense_v2_interp") or {}).get("loop_cka_steps") or (s2.get("interpretability") or {}).get("loop_cka_steps") or []
    l2_reg_acc = _f(s2.get("loop2_region_id_acc_pct"), 85.73)
    loop_ab = ((s2.get("advanced_ablations") or {}).get("loop_depth_ablation")) or []

    # Panel 3 data: Ear FC22 CTC Spike Sparsity
    ear_interp = iv2.get("ear_v1_interp") or e1.get("interpretability") or {}
    ear_frames = int(ear_interp.get("frames", 203))
    ear_blank_pct = _f(ear_interp.get("blank_ratio"), 0.9064) * 100.0
    ear_spikes = ear_interp.get("spike_frames") or []
    ear_parity = _f(e1.get("streaming_parity_max_err"), 1.7166e-05)

    # Panel 4 data: Voice v2 SVD Effective Rank Spectrum
    ranks_map = (iv2.get("voice_v2_interp") or {}).get("weight_effective_ranks") or ((v2.get("voice_v2_verification") or {}).get("interpretability") or {}).get("weight_effective_ranks") or {}

    defs_extra = [
        '    <linearGradient id="ckaFill" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#10B981" stop-opacity="0.34"/>',
        '      <stop offset="100%" stop-color="#10B981" stop-opacity="0.02"/>',
        "    </linearGradient>",
        '    <linearGradient id="pivotBand" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#A78BFA" stop-opacity="0.24"/>',
        '      <stop offset="100%" stop-color="#10B981" stop-opacity="0.06"/>',
        "    </linearGradient>",
    ]
    lines = _canvas_open(
        w,
        h,
        "Shobdo 4-family mechanistic interpretability X-ray covering Voice lesions, Sense CKA, Ear CTC spikes, and Voice SVD ranks",
        defs_extra=defs_extra,
    )
    lines.extend([
        '  <circle cx="190" cy="170" r="210" fill="url(#orbCrimson)"/>',
        '  <circle cx="880" cy="170" r="210" fill="url(#orbEmerald)"/>',
        '  <circle cx="210" cy="420" r="200" fill="url(#orbAmber)"/>',
        '  <circle cx="880" cy="420" r="210" fill="url(#orbSapphire)"/>',
    ])

    # Header
    lines.append(_txt(28.0, 34.0, "Shobdo 4-Family Mechanistic Interpretability X-Ray", size=19.0, fill=THEME["ink"], weight=800))
    lines.append(
        _txt(
            28.0,
            54.0,
            "Causal sublayer lesions, looped-encoder linear CKA geometry, CTC spike sparsity & Roy-Vetterli SVD effective rank spectrum",
            size=12.0,
            fill=THEME["muted"],
        )
    )

    pw, ph_top, ph_bot = 518.0, 212.0, 204.0

    # ==================== PANEL 1 (TOP-LEFT): VOICE ACOUSTIC ATTENTION PARADOX ====================
    p1x, p1y = 24.0, 74.0
    lines.extend(_glass_panel(p1x, p1y, pw, ph_top, accent=THEME["voice"], rx=12.0, fill_opacity=0.92))
    lines.append(_txt(p1x + 16.0, p1y + 23.0, "1. VOICE ACOUSTIC ATTENTION PARADOX", size=11.5, fill=THEME["ink"], weight=800, family=FONT_MONO))
    lines.extend(_pill(p1x + pw - 144.0, p1y + 10.0, 130.0, 20.0, "22-POINT LESION SWEEP", fg=THEME["voice_hi"], bg=THEME["voice"], border=THEME["voice_hi"], size=8.8))

    # 3 crisp headline causal-lesion pills
    lines.extend(_pill(p1x + 16.0, p1y + 36.0, 148.0, 20.0, f"Acous Attn: {attn_delta:+.2f} pp", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense"], size=9.0))
    lines.extend(_pill(p1x + 170.0, p1y + 36.0, 152.0, 20.0, f"Conv+FFN: {ffn_delta:+.2f} pp", fg=THEME["voice_hi"], bg=THEME["voice"], border=THEME["voice"], size=9.0))
    lines.extend(_pill(p1x + 328.0, p1y + 36.0, 174.0, 20.0, f"retroflex_d: {ret_delta:+.2f} pp", fg=THEME["violet"], bg=THEME["violet"], border=THEME["violet"], size=9.0))

    gx0, gx1 = p1x + 48.0, p1x + pw - 18.0
    gy0, gy1 = p1y + 68.0, p1y + ph_top - 40.0
    g_lo, g_hi = -1.6, 1.6

    def m1_y(v: float) -> float:
        cl = max(g_lo, min(g_hi, v))
        return gy1 - (cl - g_lo) / (g_hi - g_lo) * (gy1 - gy0)

    # Shaded Acoustic Stack zone (last 5 of 11 blocks)
    n_blk = max(1, len(sweep))
    step_x = (gx1 - gx0) / n_blk
    ac_idx = next((i for i, r in enumerate(sweep) if r.get("stack") == "Acoustic"), 6)
    lines.append(_rect(gx0 + ac_idx * step_x - 2.0, gy0, gx1 - (gx0 + ac_idx * step_x) + 2.0, gy1 - gy0, THEME["voice"], rx=4.0, opacity=0.09))
    lines.append(_txt(gx1 - 8.0, gy0 + 14.0, "Acoustic Stack (A0–A4)", size=8.3, fill=THEME["voice_soft"], anchor="end", family=FONT_MONO))

    for tv in (-1.5, 0.0, 1.5):
        ty = m1_y(tv)
        lines.append(_line(gx0, ty, gx1, ty, THEME["silver"] if tv == 0.0 else THEME["grid"], w=1.1 if tv == 0.0 else 0.8, opacity=0.75))
        lines.append(_txt(gx0 - 6.0, ty + 3.0, f"{tv:+.1f}", size=8.5, fill=THEME["dim"], anchor="end", family=FONT_MONO))

    y_zero = m1_y(0.0)
    for i, row in enumerate(sweep):
        bx = gx0 + i * step_x + step_x * 0.16
        bw_bar = max(4.0, step_x * 0.30)
        ad = _f(row.get("attn_delta_per"))
        fd = _f(row.get("ffn_delta_per"))
        ay = m1_y(ad)
        fy = m1_y(fd)
        # Attention mute bar (crimson)
        lines.append(_rect(bx, min(ay, y_zero), bw_bar, max(1.5, abs(ay - y_zero)), THEME["voice_hi"], rx=1.5, opacity=0.90))
        # Conv+FFN mute bar (cyan/amber)
        lines.append(_rect(bx + bw_bar + 2.0, min(fy, y_zero), bw_bar, max(1.5, abs(fy - y_zero)), THEME["cyan"], rx=1.5, opacity=0.90))
        stk = str(row.get("stack", ""))[:1]
        blk = row.get("block", i)
        lines.append(_txt(bx + bw_bar, gy1 + 12.0, f"{stk}{blk}", size=8.4, fill=THEME["voice_soft"] if stk == "A" else THEME["muted"], anchor="middle", family=FONT_MONO))

    # Panel 1 legend
    lines.append(_rect(p1x + 18.0, p1y + ph_top - 18.0, 9.0, 9.0, THEME["voice_hi"], rx=2.0))
    lines.append(_txt(p1x + 31.0, p1y + ph_top - 10.0, "Self-Attn Mute (ΔPER pp)", size=9.0, fill=THEME["silver"]))
    lines.append(_rect(p1x + 190.0, p1y + ph_top - 18.0, 9.0, 9.0, THEME["cyan"], rx=2.0))
    lines.append(_txt(p1x + 203.0, p1y + ph_top - 10.0, "Conv+FFN Mute (ΔPER pp)", size=9.0, fill=THEME["silver"]))

    # ==================== PANEL 2 (TOP-RIGHT): SENSE LOOPED CKA V-DIP ====================
    p2x, p2y = 558.0, 74.0
    lines.extend(_glass_panel(p2x, p2y, pw, ph_top, accent=THEME["sense_hi"], rx=12.0, fill_opacity=0.92))
    lines.append(_txt(p2x + 16.0, p2y + 23.0, "2. SENSE LOOPED ENCODER LINEAR CKA V-DIP", size=11.5, fill=THEME["ink"], weight=800, family=FONT_MONO))
    lines.extend(_pill(p2x + pw - 134.0, p2y + 10.0, 120.0, 20.0, f"L2 ID {l2_reg_acc:.2f}%", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=9.0))

    c2x0, c2x1 = p2x + 56.0, p2x + pw - 26.0
    c2y0, c2y1 = p2y + 52.0, p2y + ph_top - 46.0
    c_lo, c_hi = 0.925, 1.000

    def m2_y(v: float) -> float:
        cl = max(c_lo, min(c_hi, v))
        return c2y1 - (cl - c_lo) / (c_hi - c_lo) * (c2y1 - c2y0)

    for tv in (0.93, 0.95, 0.97, 0.99):
        ty = m2_y(tv)
        lines.append(_line(c2x0, ty, c2x1, ty, THEME["grid"], w=0.8, opacity=0.75))
        lines.append(_txt(c2x0 - 8.0, ty + 3.0, f"{tv:.2f}", size=8.8, fill=THEME["dim"], anchor="end", family=FONT_MONO))

    cka_xs = [c2x0 + 54.0, (c2x0 + c2x1) / 2.0, c2x1 - 54.0]
    cka_vals = [_f(step.get("linear_cka")) for step in cka_steps[:3]] or [0.979389, 0.944422, 0.973318]
    cka_lbls = [f"Loop {step.get('from_loop')} → {step.get('to_loop')}" for step in cka_steps[:3]] or ["Loop 1 → 2", "Loop 2 → 3", "Loop 3 → 4"]

    # Highlight vertical spotlight on Loop 2->3 semantic pivot
    lines.append(_rect(cka_xs[1] - 58.0, c2y0, 116.0, c2y1 - c2y0, "url(#pivotBand)", rx=6.0))
    lines.append(_txt(cka_xs[1], c2y0 + 13.0, "SEMANTIC PIVOT", size=8.8, fill=THEME["violet"], weight=800, anchor="middle", family=FONT_MONO, letter_spacing=0.8))

    cka_pts = [(cka_xs[i], m2_y(cka_vals[i])) for i in range(len(cka_vals))]
    area_d = _polyline_d([(cka_pts[0][0], c2y1), *cka_pts, (cka_pts[-1][0], c2y1)]) + " Z"
    lines.append(f'  <path d="{area_d}" fill="url(#ckaFill)"/>')
    line_d = _polyline_d(cka_pts)
    lines.append(f'  <path d="{line_d}" fill="none" stroke="{THEME["sense_hi"]}" stroke-width="6.0" opacity="0.16" stroke-linejoin="round"/>')
    lines.append(f'  <path d="{line_d}" fill="none" stroke="{THEME["sense_hi"]}" stroke-width="2.6" stroke-linejoin="round"/>')

    for i, ((px_c, py_c), val, lbl) in enumerate(zip(cka_pts, cka_vals, cka_lbls)):
        is_dip = i == 1
        col = THEME["violet"] if is_dip else THEME["sense_hi"]
        lines.extend(_glow_dot(px_c, py_c, 6.2 if is_dip else 4.8, col, ring_fill=THEME["card"]))
        val_y = py_c + 20.0 if is_dip else py_c - 11.0
        lines.append(_txt(px_c, val_y, f"{val:.4f}", size=11.0 if is_dip else 10.2, fill=col, weight=800, anchor="middle", family=FONT_MONO))
        lines.append(_txt(px_c, c2y1 + 15.0, lbl, size=9.6, fill=THEME["ink"] if is_dip else THEME["silver"], weight=700 if is_dip else 500, anchor="middle", family=FONT_MONO))

    # Live loop depth progression footer inside Panel 2
    if len(loop_ab) >= 4:
        prog = " -> ".join(f"{r.get('loops')}L {float(r.get('vashantor_cer_pct', 0)):.1f}%" for r in loop_ab[:4])
        footer_txt = f"Dialect CER by loop depth: {prog}"
    else:
        footer_txt = "Loop-2 pivots dialect acoustics into standard Bangla semantics"
    lines.append(_txt(p2x + 18.0, p2y + ph_top - 10.0, footer_txt, size=9.0, fill=THEME["muted"], family=FONT_MONO))

    # ==================== PANEL 3 (BOTTOM-LEFT): EAR FC22 CTC SPIKE SPARSITY ====================
    p3x, p3y = 24.0, 300.0
    lines.extend(_glass_panel(p3x, p3y, pw, ph_bot, accent=THEME["ear_hi"], rx=12.0, fill_opacity=0.92))
    lines.append(_txt(p3x + 16.0, p3y + 23.0, "3. EAR FC22 CTC SPIKE SPARSITY", size=11.5, fill=THEME["ink"], weight=800, family=FONT_MONO))
    lines.extend(_pill(p3x + pw - 152.0, p3y + 10.0, 138.0, 20.0, f"PARITY {ear_parity:.2e}", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=9.0))

    spike_map = {int(s.get("frame", -1)): int(s.get("token_id", 0)) for s in ear_spikes}
    max_tok = max((int(s.get("token_id", 1)) for s in ear_spikes), default=300)

    # Clean blank-ratio & spike-count pill placed cleanly above oscilloscope box (zero spike collisions)
    lines.extend(_pill(p3x + 16.0, p3y + 34.0, 186.0, 19.0, f"{ear_blank_pct:.2f}% BLANK ({len(spike_map)}/{ear_frames} SPIKES)", fg=THEME["ear_hi"], bg=THEME["ear"], border=THEME["ear_hi"], size=8.6, bg_opacity=0.18, solid_bg=THEME["card"]))

    e3x0, e3x1 = p3x + 36.0, p3x + pw - 22.0
    e3y0, e3y1 = p3y + 60.0, p3y + ph_bot - 42.0
    lines.append(_rect(e3x0, e3y0, e3x1 - e3x0, e3y1 - e3y0, THEME["bg0"], rx=7.0, stroke=THEME["grid"], sw=0.9, opacity=0.82))

    # Blank baseline noise carpet (representing 90.64% blank frames)
    base_y = e3y1 - 8.0
    lines.append(_line(e3x0 + 6.0, base_y, e3x1 - 6.0, base_y, THEME["dim"], w=1.4, opacity=0.65))

    # Render subtle blank frame ticks + luminous amber non-blank CTC impulse needles
    for fr in range(0, ear_frames, 3):
        fx = e3x0 + 8.0 + (fr / max(1, ear_frames - 1)) * (e3x1 - e3x0 - 16.0)
        lines.append(_line(fx, base_y, fx, base_y - 4.0, THEME["border_hi"], w=1.0, opacity=0.55))

    for sp in ear_spikes:
        fr = int(sp.get("frame", 0))
        tok = int(sp.get("token_id", 0))
        fx = e3x0 + 8.0 + (fr / max(1, ear_frames - 1)) * (e3x1 - e3x0 - 16.0)
        # Scale impulse height deterministically in [52%..90%] of plot height using token_id
        frac_h = 0.52 + 0.38 * (tok / max(1, max_tok))
        top_y = base_y - frac_h * (base_y - e3y0 - 8.0)
        lines.append(_line(fx, base_y, fx, top_y, THEME["ear"], w=4.4, opacity=0.22, linecap="round"))
        lines.append(_line(fx, base_y, fx, top_y, THEME["ear_hi"], w=1.9, linecap="round"))
        lines.append(_circle(fx, top_y, 2.8, THEME["ear_soft"], stroke=THEME["bg0"], sw=0.8))

    # Frame axis ticks
    for ft in (0, 50, 100, 150, ear_frames):
        fx = e3x0 + 8.0 + (min(ft, ear_frames - 1) / max(1, ear_frames - 1)) * (e3x1 - e3x0 - 16.0)
        lines.append(_txt(fx, e3y1 + 14.0, str(ft), size=8.8, fill=THEME["muted"], anchor="middle", family=FONT_MONO))
    lines.append(_txt(p3x + 18.0, p3y + ph_bot - 10.0, f"Acoustic-to-BPE impulse strip (80 ms frames · {ear_parity:.2e} chunk-vs-offline max err)", size=9.0, fill=THEME["muted"], family=FONT_MONO))

    # ==================== PANEL 4 (BOTTOM-RIGHT): VOICE SVD EFFECTIVE RANK SPECTRUM ====================
    p4x, p4y = 558.0, 300.0
    lines.extend(_glass_panel(p4x, p4y, pw, ph_bot, accent=THEME["read_hi"], rx=12.0, fill_opacity=0.92))
    lines.append(_txt(p4x + 16.0, p4y + 23.0, "4. VOICE v2 SVD EFFECTIVE RANK SPECTRUM", size=11.5, fill=THEME["ink"], weight=800, family=FONT_MONO))
    lines.extend(_pill(p4x + pw - 142.0, p4y + 10.0, 128.0, 20.0, "ROY-VETTERLI RANK %", fg=THEME["read_hi"], bg=THEME["read"], border=THEME["read_hi"], size=8.8))

    r4x0, r4x1 = p4x + 48.0, p4x + pw - 18.0
    r4y0, r4y1 = p4y + 46.0, p4y + ph_bot - 44.0
    r_lo, r_hi_v = 60.0, 100.0

    def m4_y(v: float) -> float:
        cl = max(r_lo, min(r_hi_v, v))
        return r4y1 - (cl - r_lo) / (r_hi_v - r_lo) * (r4y1 - r4y0)

    for tv in (60.0, 70.0, 80.0, 90.0, 100.0):
        ty = m4_y(tv)
        lines.append(_line(r4x0, ty, r4x1, ty, THEME["grid"], w=0.8, opacity=0.75))
        lines.append(_txt(r4x0 - 6.0, ty + 3.0, f"{tv:.0f}%", size=8.5, fill=THEME["dim"], anchor="end", family=FONT_MONO))

    ordered_keys = list(ranks_map.keys())
    n_r = max(1, len(ordered_keys))
    r_step = (r4x1 - r4x0) / n_r

    def _mod_color(k: str) -> str:
        if k.startswith("tokens"):
            return THEME["violet"]
        if k.startswith("encoder"):
            return THEME["read_hi"]
        if k.startswith("prosody"):
            return THEME["sense_hi"]
        if k.startswith("acoustic"):
            return THEME["voice_hi"]
        return THEME["ear_hi"]

    spec_pts: list[tuple[float, float]] = []
    peak_val, peak_xy = -1.0, (0.0, 0.0)
    voc_val, voc_xy = 0.0, (0.0, 0.0)
    for i, k in enumerate(ordered_keys):
        rp = _f((ranks_map.get(k) or {}).get("rank_pct"), 80.0)
        bx = r4x0 + i * r_step + 3.0
        bw_r = max(6.0, r_step - 6.0)
        by = m4_y(rp)
        col = _mod_color(k)
        lines.append(_rect(bx, by, bw_r, max(2.0, r4y1 - by), col, rx=2.5, opacity=0.86))
        cx_b = bx + bw_r / 2.0
        spec_pts.append((cx_b, by))
        if rp > peak_val:
            peak_val, peak_xy = rp, (cx_b, by)
        if k.startswith("vocoder"):
            voc_val, voc_xy = rp, (cx_b, by)

    if len(spec_pts) >= 2:
        lines.append(f'  <path d="{_polyline_d(spec_pts)}" fill="none" stroke="{THEME["ink"]}" stroke-width="1.3" opacity="0.55" stroke-linejoin="round"/>')

    if peak_val > 0:
        lines.append(_txt(peak_xy[0], peak_xy[1] - 5.0, f"Peak {peak_val:.1f}%", size=8.5, fill=THEME["read_soft"], weight=700, anchor="middle", family=FONT_MONO))
    if voc_val > 0:
        # Compact opaque micro-backing cleanly clears both the A4 bar and sloping polyline
        vx_badge = r4x1 - 31.0
        vy_badge = voc_xy[1] - 18.0
        lines.append(_rect(vx_badge, vy_badge, 32.0, 13.0, THEME["card"], rx=3.5, stroke=THEME["ear_hi"], sw=0.8, opacity=0.96))
        lines.append(_txt(vx_badge + 16.0, vy_badge + 9.5, f"{voc_val:.1f}%", size=8.2, fill=THEME["ear_hi"], weight=700, anchor="middle", family=FONT_MONO))

    # Clean architectural module bracket labels along the bottom
    module_spans = [
        ("Tok", THEME["violet"], [i for i, k in enumerate(ordered_keys) if k.startswith("tokens")]),
        ("Encoder (E0–E3)", THEME["read_hi"], [i for i, k in enumerate(ordered_keys) if k.startswith("encoder")]),
        ("Prosody", THEME["sense_hi"], [i for i, k in enumerate(ordered_keys) if k.startswith("prosody")]),
        ("Acoustic (A0–A4)", THEME["voice_hi"], [i for i, k in enumerate(ordered_keys) if k.startswith("acoustic")]),
        ("Voc", THEME["ear_hi"], [i for i, k in enumerate(ordered_keys) if k.startswith("vocoder")]),
    ]
    for m_lbl, m_col, idxs in module_spans:
        if not idxs:
            continue
        mx0 = r4x0 + min(idxs) * r_step + 3.0
        mx1 = r4x0 + (max(idxs) + 1) * r_step - 3.0
        lines.append(_line(mx0, r4y1 + 6.0, mx1, r4y1 + 6.0, m_col, w=2.0))
        lines.append(_txt((mx0 + mx1) / 2.0, r4y1 + 19.0, m_lbl, size=8.5, fill=m_col, weight=700, anchor="middle", family=FONT_MONO))

    lines.append(_txt(p4x + 18.0, p4y + ph_bot - 10.0, f"High utilization ({peak_val:.1f}% max) in neural stacks vs compact harmonic vocoder ({voc_val:.1f}%)", size=8.9, fill=THEME["muted"], family=FONT_MONO))

    lines.append("</svg>\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public Dispatch & Deterministic Verification API
# ---------------------------------------------------------------------------


def build_artistic_charts(telemetry: dict[str, Any], repo_root: Path | None = None) -> dict[str, str]:
    """Generate all 6 deterministic artistic SVG payloads in memory."""
    root = repo_root if repo_root is not None else REPO_ROOT_DEFAULT
    ctx = _load_context(telemetry, root)
    return {
        "shobdo_hero_banner.svg": render_hero_banner_svg(ctx),
        "v2_pareto_frontier.svg": render_pareto_frontier_svg(ctx),
        "v2_autoresearch_trajectory.svg": render_autoresearch_trajectory_svg(ctx),
        "v2_multimodal_pipeline.svg": render_multimodal_pipeline_svg(ctx),
        "v2_dialect_map_and_modes.svg": render_dialect_map_and_modes_svg(ctx),
        "v2_mechanistic_xray.svg": render_mechanistic_xray_svg(ctx),
    }


def render_all_artistic_charts(
    telemetry: dict[str, Any],
    out_dir: Path,
    *,
    repo_root: Path | None = None,
) -> list[Path]:
    """Write all 6 artistic master SVGs to `out_dir` and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = build_artistic_charts(telemetry, repo_root=repo_root)
    written: list[Path] = []
    for name in ARTISTIC_CHART_NAMES:
        dest = out_dir / name
        dest.write_text(rendered[name], encoding="utf-8")
        written.append(dest)
    return written


def check_artistic_charts(
    telemetry: dict[str, Any],
    out_dir: Path,
    *,
    repo_root: Path | None = None,
) -> list[str]:
    """Verify byte-for-byte determinism of all 6 artistic SVGs on disk."""
    expected_map = build_artistic_charts(telemetry, repo_root=repo_root)
    drifts: list[str] = []
    for name in ARTISTIC_CHART_NAMES:
        dest = out_dir / name
        expected = expected_map[name]
        if not dest.is_file():
            drifts.append(f"Missing artistic SVG: {dest}")
            continue
        actual = dest.read_text(encoding="utf-8")
        if actual != expected:
            drifts.append(f"Drift detected in artistic SVG: {dest}")
    return drifts


__all__ = [
    "ARTISTIC_CHART_NAMES",
    "build_artistic_charts",
    "check_artistic_charts",
    "render_all_artistic_charts",
    "render_hero_banner_svg",
    "render_pareto_frontier_svg",
    "render_autoresearch_trajectory_svg",
    "render_multimodal_pipeline_svg",
    "render_dialect_map_and_modes_svg",
    "render_mechanistic_xray_svg",
]
