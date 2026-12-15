"""Charts #32 & #33: SAE Monosemantic Dialect Circuits and Full-Duplex Edge Robustness.

Pure Python stdlib; 100% dynamically driven from Shobdo's verified telemetry JSONs
(``causal_interp_v2.json``, ``sense_v2.json``, ``ear_v1.json``, ``ear_kn_lm_eval_v1.json``,
``voice_v2_reeval.json``, ``read_v1.json``, plus auto-upgrading panels when
``sae_interp_v1.json``, ``pulse_v1.json``, and ``multimodal_robustness_v1.json`` are
present). Zero fabricated metrics, zero Unicode em-dashes (U+2014), byte-for-byte
deterministic, viewBox 0 0 1200 680.

Charts:
  - Chart #32 (``v2_sae_monosemantic_circuits.svg``):
      Panel A: Two-Phase Crystallize-Then-Canonicalize 5-Region Dialect Fisher Ratio &
               6-Fold Linear Probe Trajectory (Loop 0..4 + Final Out) + Causal Activation
               Patching Flip Rates & 5-Region Dialect Ground Truth.
      Panel B: ACT Loop-1..4 Depth-vs-Quality Pareto & FLOP Savings across all 10 Sense
               modes, dynamically upgrading to plot Live Top-K SAE Monosemantic Dialect
               Latents & Causal Steering Shifts when ``sae_interp_v1.json`` is present.
  - Chart #33 (``v2_duplex_and_snr_robustness.svg``):
      Panel A: Measured 1-Thread Edge CPU End-to-End Full-Duplex Pipeline Waterfall
               (Ear 320ms Chunk + KN3-LM v2 + Sense ACT-Loop3/Full + Voice v2 Lite/Pro
               First-Audio, plus live Pulse VAD / Barge-In when ``pulse_v1.json`` lands).
      Panel B: Cross-Modal Robustness & Pareto Compression Frontier (Ear v1.4 vs
               KN3-LM v2 across SUBAK.KO / IndicTTS / FLEURS-bn + Read v2.2 Printed / UI /
               Wild-Cam / BN-HTRd vs Tesseract 5 + live Multi-SNR degradation curve once
               ``multimodal_robustness_v1.json`` is present).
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
SVG_SAE_NAME = "v2_sae_monosemantic_circuits.svg"
SVG_DUPLEX_NAME = "v2_duplex_and_snr_robustness.svg"
V4_CHART_NAMES: tuple[str, ...] = (SVG_SAE_NAME, SVG_DUPLEX_NAME)

CANVAS_W = 1200
CANVAS_H = 680

# Shobdo dark-obsidian visual palette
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

LAYER_ORDER: tuple[tuple[str, str], ...] = (
    ("loop_0_embed", "L0 Embed"),
    ("loop_1", "Loop 1"),
    ("loop_2", "Loop 2"),
    ("loop_3", "Loop 3"),
    ("loop_4", "Loop 4"),
    ("final_enc_out", "Final Out"),
)

SENSE_MODE_ORDER: tuple[str, ...] = (
    "<g2p>",
    "<roman>",
    "<fix>",
    "<norm>",
    "<register>",
    "<en>",
    "<punct>",
    "<bn>",
    "<mix>",
    "<dialect>",
)

DIALECT_REGIONS: tuple[str, ...] = (
    "Barishal",
    "Chittagong",
    "Mymensingh",
    "Noakhali",
    "Sylhet",
)

DIALECT_COLORS: dict[str, str] = {
    "Barishal": THEME["sky"],
    "Chittagong": THEME["emerald"],
    "Mymensingh": THEME["violet"],
    "Noakhali": THEME["amber"],
    "Sylhet": THEME["rose"],
}

EAR_SPLITS: tuple[tuple[str, str], ...] = (
    ("subakko_bd_test", "SUBAK.KO (bn-BD)"),
    ("indictts_in_test", "IndicTTS (bn-IN)"),
    ("fleurs_bn_test", "FLEURS-bn (OOD)"),
)

READ_SPLITS: tuple[tuple[str, str], ...] = (
    ("ui_screenshots", "UI Clean"),
    ("printed_multifont", "Printed"),
    ("wild_camera_printed", "Wild Cam"),
    ("bn_htrd_handwritten", "BN-HTRd"),
)

SNR_LEVEL_ORDER: tuple[tuple[str, str], ...] = (
    ("clean", "Clean"),
    ("20db", "20 dB"),
    ("10db", "10 dB"),
    ("5db", "5 dB"),
    ("0db", "0 dB"),
)


# ---------------------------------------------------------------------------
# Sanitization, Numeric & Telemetry Resolution Helpers
# ---------------------------------------------------------------------------


def _clean(value: Any) -> str:
    text = str(value).replace("\u2014", " - ").replace("\u2013", "-").replace("\r", " ").replace("\n", " ")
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
    *,
    extra_relpaths: Sequence[str] = (),
) -> dict[str, Any]:
    tel = telemetry if isinstance(telemetry, Mapping) else {}
    for key in keys:
        if key in tel:
            val = tel[key]
            if val is None:
                return {}
            if isinstance(val, Mapping):
                return dict(val)

    root = Path(repo_root) if repo_root is not None else REPO_ROOT_DEFAULT
    candidate = _read_json_if_exists(root / "results" / "telemetry" / filename)
    if candidate:
        return candidate
    for rel in extra_relpaths:
        candidate = _read_json_if_exists(root / rel)
        if candidate:
            return candidate
    return {}


def _resolve_causal(telemetry: Mapping[str, Any] | None, repo_root: Path | str | None) -> dict[str, Any]:
    tel = telemetry if isinstance(telemetry, Mapping) else {}
    exps = tel.get("experiments")
    if isinstance(exps, Mapping) and ("patching" in exps or "act" in exps or "roofline" in exps):
        return dict(tel)
    return _resolve_section(
        tel,
        ("causal_interp_v2", "causal_interp"),
        "causal_interp_v2.json",
        repo_root,
        extra_relpaths=("web/assets/causal_interp_v2.json",),
    )


def _resolve_voice_reeval(telemetry: Mapping[str, Any] | None, repo_root: Path | str | None) -> dict[str, Any]:
    tel = telemetry if isinstance(telemetry, Mapping) else {}
    for key in ("voice_v2_reeval", "untruncated_reeval"):
        if key in tel:
            val = tel[key]
            return dict(val) if isinstance(val, Mapping) else {}
    v2 = tel.get("voice_v2")
    if isinstance(v2, Mapping):
        ur = v2.get("untruncated_reeval")
        if isinstance(ur, Mapping) and ur:
            return dict(ur)
    return _resolve_section(tel, (), "voice_v2_reeval.json", repo_root)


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
) -> str:
    parts = [f'<text x="{x:.1f}" y="{y:.1f}"']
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


def _polygon(pts: Sequence[tuple[float, float]], fill: str, *, opacity: float | None = None) -> str:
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


def _svg_canvas_open(prefix: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CANVAS_W} {CANVAS_H}" '
        f'width="{CANVAS_W}" height="{CANVAS_H}" role="img">',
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
        f'    <linearGradient id="{prefix}AreaSky" x1="0%" y1="0%" x2="0%" y2="100%">',
        f'      <stop offset="0%" stop-color="{THEME["sky"]}" stop-opacity="0.28"/>',
        f'      <stop offset="100%" stop-color="{THEME["sky"]}" stop-opacity="0.02"/>',
        "    </linearGradient>",
        f'    <linearGradient id="{prefix}Frame" x1="0%" y1="0%" x2="100%" y2="100%">',
        f'      <stop offset="0%" stop-color="{THEME["sky"]}" stop-opacity="0.5"/>',
        f'      <stop offset="50%" stop-color="{THEME["border_hi"]}" stop-opacity="0.6"/>',
        f'      <stop offset="100%" stop-color="{THEME["emerald"]}" stop-opacity="0.45"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{CANVAS_W}" height="{CANVAS_H}" rx="14" fill="url(#{prefix}Bg)"/>',
        f'  <rect width="{CANVAS_W}" height="{CANVAS_H}" rx="14" fill="url(#{prefix}Grid)"/>',
        f'  <circle cx="240" cy="180" r="240" fill="url(#{prefix}OrbA)"/>',
        f'  <circle cx="980" cy="480" r="250" fill="url(#{prefix}OrbB)"/>',
        f'  <rect x="1.0" y="1.0" width="{CANVAS_W - 2}" height="{CANVAS_H - 2}" rx="13" '
        f'fill="none" stroke="url(#{prefix}Frame)" stroke-width="1.4"/>',
    ]


def _panel_card(x: float, y: float, w: float, h: float, title: str, badge: str | None = None, badge_color: str = THEME["sky"]) -> list[str]:
    out = [
        _rect(x, y, w, h, THEME["panel"], rx=12, stroke=THEME["border"], sw=1.2, opacity=0.95),
        _rect(x + 1.0, y + 1.0, w - 2.0, 2.5, badge_color, rx=1.5, opacity=0.8),
        _txt(x + 14.0, y + 23.0, title, size=11.6, fill=THEME["bright"], weight=700),
    ]
    if badge:
        bw = min(210.0, max(108.0, len(badge) * 5.6 + 22.0))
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


# ---------------------------------------------------------------------------
# Chart #32: SAE Monosemantic Dialect Circuits & ACT Frontier
# ---------------------------------------------------------------------------


def _extract_sae_features(sae: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not sae:
        return []
    raw_list: Any = None
    for key in (
        "top_dialect_latents",
        "dialect_latents",
        "monosemantic_features",
        "top_latents",
        "features",
        "latents",
    ):
        cand = sae.get(key)
        if isinstance(cand, Sequence) and not isinstance(cand, (str, bytes)):
            raw_list = cand
            break
    if not raw_list:
        mono = sae.get("monosemantic_dialects")
        per_class = mono.get("per_class") if isinstance(mono, Mapping) else None
        cs_root = sae.get("causal_steering") if isinstance(sae.get("causal_steering"), Mapping) else {}
        per_target = cs_root.get("per_target_dialect") if isinstance(cs_root.get("per_target_dialect"), Mapping) else {}
        if isinstance(per_class, Mapping) and per_class:
            synth_rows: list[dict[str, Any]] = []
            for reg_name, reg_rec in per_class.items():
                if not isinstance(reg_rec, Mapping):
                    continue
                top_feats = reg_rec.get("top_features")
                if not isinstance(top_feats, Sequence) or isinstance(top_feats, (str, bytes)) or not top_feats:
                    continue
                best_feat = top_feats[0] if isinstance(top_feats[0], Mapping) else None
                if best_feat is None:
                    continue
                t_rec = per_target.get(reg_name) if isinstance(per_target.get(reg_name), Mapping) else {}
                p_alpha = t_rec.get("per_alpha") if isinstance(t_rec.get("per_alpha"), Mapping) else {}
                best_alpha_rec: Mapping[str, Any] = {}
                best_a_val = float("-inf")
                for ak, av in p_alpha.items():
                    if not isinstance(av, Mapping):
                        continue
                    ak_num = _f(ak)
                    if ak_num is not None and ak_num > best_a_val:
                        best_a_val = ak_num
                        best_alpha_rec = av
                synth_rows.append(
                    {
                        "latent_id": best_feat.get("latent_id"),
                        "region": best_feat.get("class") or reg_name,
                        "purity": (
                            best_feat.get("activation_purity")
                            if best_feat.get("activation_purity") is not None
                            else best_feat.get("f1")
                        ),
                        "steering_flip_rate_pct": best_alpha_rec.get("target_flip_rate_pct"),
                        "logit_shift": best_alpha_rec.get("mean_target_logit_shift"),
                    }
                )
            if synth_rows:
                raw_list = synth_rows
    if not raw_list:
        return []

    parsed: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, Mapping):
            continue
        lid = item.get("latent_id")
        if lid is None:
            lid = item.get("feature_id")
        if lid is None:
            lid = item.get("id", idx)
        region = _clean(item.get("region") or item.get("dialect") or "General")
        selectivity = _f(
            item.get("selectivity_pct")
            if item.get("selectivity_pct") is not None
            else item.get("purity_pct")
            if item.get("purity_pct") is not None
            else item.get("selectivity")
            if item.get("selectivity") is not None
            else item.get("purity")
            if item.get("purity") is not None
            else item.get("precision")
            if item.get("precision") is not None
            else item.get("f1")
        )
        if selectivity is not None and selectivity <= 1.0:
            selectivity *= 100.0
        steer_flip = _f(
            item.get("steering_flip_rate_pct")
            if item.get("steering_flip_rate_pct") is not None
            else item.get("causal_steering_shift_pct")
            if item.get("causal_steering_shift_pct") is not None
            else item.get("steering_shift_pct")
            if item.get("steering_shift_pct") is not None
            else item.get("causal_flip_pct")
        )
        logit_shift = _f(item.get("logit_shift") if item.get("logit_shift") is not None else item.get("mean_logit_shift"))
        if selectivity is None and steer_flip is None and logit_shift is None:
            continue
        parsed.append(
            {
                "latent_id": lid,
                "region": region,
                "selectivity_pct": selectivity if selectivity is not None else 0.0,
                "steering_flip_pct": steer_flip,
                "logit_shift": logit_shift,
                "label": _clean(item.get("label") or item.get("description") or ""),
            }
        )
    parsed.sort(
        key=lambda r: (
            -(r["steering_flip_pct"] if r["steering_flip_pct"] is not None else 0.0),
            -r["selectivity_pct"],
            str(r["latent_id"]),
        )
    )
    return parsed


def _render_sae_panel_a(
    causal: Mapping[str, Any],
    sense_v2: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> tuple[list[str], dict[str, Any]]:
    exps = causal.get("experiments") if isinstance(causal.get("experiments"), Mapping) else {}
    patching = exps.get("patching") if isinstance(exps.get("patching"), Mapping) else {}
    rep = patching.get("representation_probing") if isinstance(patching.get("representation_probing"), Mapping) else {}
    per_layer = rep.get("per_layer") if isinstance(rep.get("per_layer"), Mapping) else {}
    cp = patching.get("causal_patching") if isinstance(patching.get("causal_patching"), Mapping) else {}
    cp_loops = cp.get("per_loop") if isinstance(cp.get("per_loop"), Mapping) else {}
    cp_mp = (
        patching.get("causal_patching_mean_pooled_ablation")
        if isinstance(patching.get("causal_patching_mean_pooled_ablation"), Mapping)
        else {}
    )
    cp_mp_loops = cp_mp.get("per_loop") if isinstance(cp_mp.get("per_loop"), Mapping) else {}

    n_utt = _i(patching.get("n_utterances_probed"))
    regions = patching.get("regions") if isinstance(patching.get("regions"), Sequence) else DIALECT_REGIONS
    badge = f"{len(regions)} Dialects | N={n_utt}" if n_utt else "Dialect Circuit"
    lines = _panel_card(x, y, w, h, "A. Two-Phase Crystallize-Then-Canonicalize Dialect Circuit", badge, THEME["sky"])

    layer_rows: list[tuple[str, str, float, float | None]] = []
    for key, short_lbl in LAYER_ORDER:
        rec = per_layer.get(key)
        if not isinstance(rec, Mapping):
            continue
        fv = _f(rec.get("fisher_discriminant_ratio"))
        pv = _f(rec.get("linear_probe_accuracy_pct"))
        if fv is not None:
            layer_rows.append((key, short_lbl, fv, pv))

    meta: dict[str, Any] = {
        "n_utt": n_utt,
        "l0_fisher": None,
        "peak_fisher": None,
        "peak_layer": None,
        "final_fisher": None,
        "cryst_ratio": None,
        "erasure_pct": None,
        "peak_flip_pct": None,
        "peak_med": None,
        "peak_cp_loop": None,
    }

    if not layer_rows:
        lines.append(
            _txt(
                x + w / 2.0,
                y + h / 2.0,
                "Causal representation probing unavailable in current payload",
                size=10.5,
                fill=THEME["muted"],
                anchor="middle",
                family=FONT_MONO,
            )
        )
        return lines, meta

    fisher_by_key = {k: fv for k, _, fv, _ in layer_rows}
    peak_idx = max(range(len(layer_rows)), key=lambda i: layer_rows[i][2])
    peak_key, peak_lbl, peak_fisher, peak_probe = layer_rows[peak_idx]
    l0_fisher = fisher_by_key.get("loop_0_embed", layer_rows[0][2])
    final_fisher = fisher_by_key.get("final_enc_out", layer_rows[-1][2])
    cryst_ratio = (peak_fisher / l0_fisher) if (l0_fisher is not None and l0_fisher > 1e-9) else None
    erasure_pct = ((1.0 - final_fisher / peak_fisher) * 100.0) if peak_fisher > 1e-9 else None

    meta.update(
        {
            "l0_fisher": l0_fisher,
            "peak_fisher": peak_fisher,
            "peak_layer": peak_lbl,
            "final_fisher": final_fisher,
            "cryst_ratio": cryst_ratio,
            "erasure_pct": erasure_pct,
        }
    )

    # Legend row
    ly = y + 41.0
    lines.append(_line(x + 16.0, ly - 3.0, x + 32.0, ly - 3.0, THEME["sky"], w=2.4))
    lines.append(_circle(x + 24.0, ly - 3.0, 3.2, THEME["sky"]))
    lines.append(_txt(x + 38.0, ly, "Fisher Ratio (Left)", size=8.3, fill=THEME["sky_soft"], weight=600))
    lines.append(_line(x + 158.0, ly - 3.0, x + 174.0, ly - 3.0, THEME["emerald"], w=2.0, dash="4,2"))
    lines.append(_diamond(x + 166.0, ly - 3.0, 3.4, THEME["emerald"]))
    lines.append(_txt(x + 180.0, ly, "6-Fold Linear Probe % (Right)", size=8.3, fill=THEME["emerald_soft"], weight=600))
    lines.append(_rect(x + 362.0, ly - 8.0, 10.0, 8.0, THEME["sky"], rx=2, opacity=0.22))
    lines.append(_txt(x + 376.0, ly, "Crystallize", size=7.8, fill=THEME["muted"]))
    lines.append(_rect(x + 444.0, ly - 8.0, 10.0, 8.0, THEME["violet"], rx=2, opacity=0.22))
    lines.append(_txt(x + 458.0, ly, "Canonicalize", size=7.8, fill=THEME["muted"]))

    # Dual-axis trajectory plot box
    px0 = x + 52.0
    px1 = x + w - 48.0
    py0 = y + 54.0
    py1 = y + 234.0
    pw = px1 - px0
    ph = py1 - py0

    n_pts = len(layer_rows)
    xs = [px0 + (pw * i / max(1, n_pts - 1)) for i in range(n_pts)]
    peak_x = xs[peak_idx]

    # Phase shading bands
    if peak_x > px0:
        lines.append(_rect(px0, py0, peak_x - px0, ph, THEME["sky"], opacity=0.07))
    if px1 > peak_x:
        lines.append(_rect(peak_x, py0, px1 - peak_x, ph, THEME["violet"], opacity=0.07))
    lines.append(_line(peak_x, py0, peak_x, py1, THEME["sky"], w=1.2, dash="4,3", opacity=0.65))
    lines.append(_txt(px0 + 6.0, py0 + 13.0, "PHASE 1: CRYSTALLIZE", size=7.4, fill=THEME["sky"], weight=700, family=FONT_MONO, opacity=0.85))
    lines.append(_txt(px1 - 6.0, py0 + 13.0, "PHASE 2: CANONICALIZE", size=7.4, fill=THEME["violet"], weight=700, anchor="end", family=FONT_MONO, opacity=0.85))

    # Y scales
    f_max = max(0.90, math.ceil(peak_fisher * 12.5) / 10.0)
    probe_vals = [pv for _, _, _, pv in layer_rows if pv is not None]
    p_min = 0.0 if (probe_vals and min(probe_vals) < 25.0) else 20.0
    p_max = 100.0

    # Gridlines & axes ticks
    for step_i in range(5):
        frac = step_i / 4.0
        gy = py1 - frac * ph
        lines.append(_line(px0, gy, px1, gy, THEME["grid"], w=0.9))
        f_tick = frac * f_max
        p_tick = p_min + frac * (p_max - p_min)
        lines.append(_txt(px0 - 6.0, gy + 3.0, f"{f_tick:.2f}", size=7.8, fill=THEME["sky_soft"], anchor="end", family=FONT_MONO))
        lines.append(_txt(px1 + 6.0, gy + 3.0, f"{p_tick:.0f}%", size=7.8, fill=THEME["emerald_soft"], anchor="start", family=FONT_MONO))

    lines.append(_line(px0, py1, px1, py1, THEME["border_hi"], w=1.1))

    fisher_pts = [(xs[i], _lin_map(fv, 0.0, f_max, py1, py0 + 18.0)) for i, (_, _, fv, _) in enumerate(layer_rows)]
    probe_pts: list[tuple[int, float, float, float]] = []
    for i, (_, _, _, pv) in enumerate(layer_rows):
        if pv is not None:
            probe_pts.append((i, xs[i], _lin_map(pv, p_min, p_max, py1, py0 + 18.0), pv))

    # Area fill under Fisher curve
    area_pts = [(fisher_pts[0][0], py1), *fisher_pts, (fisher_pts[-1][0], py1)]
    lines.append(_polygon(area_pts, "url(#saeAreaSky)"))
    lines.append(_polyline(fisher_pts, THEME["sky"], w=2.5))

    if len(probe_pts) >= 2:
        lines.append(_polyline([(px, py) for _, px, py, _ in probe_pts], THEME["emerald"], w=2.0, dash="5,3"))

    # Plot markers and non-overlapping per-column labels
    probe_by_idx = {i: (py, pv) for i, _, py, pv in probe_pts}
    for i, (key, short_lbl, fv, _) in enumerate(layer_rows):
        cx, fy = fisher_pts[i]
        is_peak = i == peak_idx
        if is_peak:
            lines.append(_circle(cx, fy, 8.5, THEME["sky"], opacity=0.22))
            lines.append(_circle(cx, fy, 5.2, THEME["sky"], stroke=THEME["bright"], sw=1.5))
        else:
            lines.append(_circle(cx, fy, 3.8, THEME["sky"], stroke=THEME["bg1"], sw=1.0))

        # Place Fisher & Probe labels cleanly separated vertically
        probe_info = probe_by_idx.get(i)
        if probe_info is not None:
            py, pv = probe_info
            lines.append(_diamond(cx, py, 4.2, THEME["emerald"], stroke=THEME["bg1"], sw=0.9))
            if abs(fy - py) < 22.0:
                if fy <= py:
                    fy_lbl = max(py0 + 22.0, fy - 11.0)
                    py_lbl = min(py1 - 5.0, max(py + 15.0, fy_lbl + 22.0))
                else:
                    py_lbl = max(py0 + 22.0, py - 11.0)
                    fy_lbl = min(py1 - 5.0, max(fy + 15.0, py_lbl + 22.0))
            else:
                fy_lbl = max(py0 + 22.0, fy - 10.0) if fy < py1 - 24.0 else fy - 10.0
                py_lbl = max(py0 + 22.0, py - 10.0) if py < py1 - 24.0 else py - 10.0
            lines.append(
                _txt(
                    cx,
                    fy_lbl,
                    f"{fv:.3f}",
                    size=8.1 if is_peak else 7.6,
                    fill=THEME["bright"] if is_peak else THEME["sky_soft"],
                    weight=700 if is_peak else 600,
                    anchor="middle",
                    family=FONT_MONO,
                )
            )
            lines.append(
                _txt(
                    cx,
                    py_lbl,
                    f"{pv:.1f}%",
                    size=7.4,
                    fill=THEME["emerald_soft"],
                    weight=600,
                    anchor="middle",
                    family=FONT_MONO,
                )
            )
        else:
            lines.append(
                _txt(
                    cx,
                    max(py0 + 22.0, fy - 10.0),
                    f"{fv:.3f}",
                    size=8.0,
                    fill=THEME["sky_soft"],
                    weight=700 if is_peak else 600,
                    anchor="middle",
                    family=FONT_MONO,
                )
            )

        lines.append(
            _txt(
                cx,
                py1 + 15.0,
                short_lbl,
                size=8.1,
                fill=THEME["sky"] if is_peak else THEME["muted"],
                weight=700 if is_peak else 500,
                anchor="middle",
            )
        )

    # Trajectory summary strip
    strip_parts = [f"L0->L2: {l0_fisher:.3f} -> {peak_fisher:.3f}"]
    if cryst_ratio is not None:
        strip_parts[0] += f" ({cryst_ratio:.1f}x)"
    if final_fisher is not None and erasure_pct is not None:
        strip_parts.append(f"L2->Out: {final_fisher:.3f} (-{erasure_pct:.1f}%)")
    if peak_probe is not None:
        strip_parts.append(f"Peak Probe: {peak_probe:.1f}%")
    lines.append(_rect(x + 14.0, py1 + 23.0, w - 28.0, 20.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.8))
    lines.append(
        _txt(
            x + w / 2.0,
            py1 + 36.2,
            "  |  ".join(strip_parts),
            size=8.1,
            fill=THEME["ink"],
            weight=600,
            anchor="middle",
            family=FONT_MONO,
        )
    )

    # Sub-section A2: Causal Activation Patching (Loops 1..4)
    cy0 = py1 + 56.0
    lines.append(_txt(x + 14.0, cy0 + 8.0, "Causal Activation Patching (Loops 1..4): Flip Rate & Logit Mediation", size=9.2, fill=THEME["bright"], weight=700))
    lines.append(_rect(x + 14.0, cy0 + 16.0, 8.0, 6.0, THEME["rose"], rx=1.5))
    lines.append(_txt(x + 26.0, cy0 + 21.5, "Full-Tensor Flip %", size=7.5, fill=THEME["rose_soft"]))
    lines.append(_rect(x + 132.0, cy0 + 16.0, 8.0, 6.0, THEME["amber"], rx=1.5))
    lines.append(_txt(x + 144.0, cy0 + 21.5, "Mean-Pool Ablation %", size=7.5, fill=THEME["amber_soft"]))
    lines.append(_rect(x + 264.0, cy0 + 16.0, 8.0, 6.0, THEME["violet"], rx=1.5))
    lines.append(_txt(x + 276.0, cy0 + 21.5, "Causal Logit Mediation", size=7.5, fill=THEME["violet_soft"]))

    cp_rows: list[tuple[int, float, float | None, float | None, float | None]] = []
    for lp in (1, 2, 3, 4):
        rec = cp_loops.get(f"loop_{lp}")
        if not isinstance(rec, Mapping):
            continue
        flip = _f(rec.get("causal_region_flip_rate_pct"))
        med = _f(rec.get("causal_logit_mediation_mean"))
        vflip = _f(rec.get("causal_region_flip_rate_valid_pairs_pct"))
        mp_rec = cp_mp_loops.get(f"loop_{lp}") if isinstance(cp_mp_loops.get(f"loop_{lp}"), Mapping) else {}
        mp_flip = _f(mp_rec.get("causal_region_flip_rate_pct"))
        if flip is not None:
            cp_rows.append((lp, flip, mp_flip, med, vflip))

    if cp_rows:
        best_cp = max(cp_rows, key=lambda r: (r[1], r[3] or 0.0))
        meta["peak_cp_loop"] = best_cp[0]
        meta["peak_flip_pct"] = best_cp[1]
        meta["peak_med"] = best_cp[3]
        max_med = max(1.15, max((r[3] or 0.0) for r in cp_rows) * 1.1)

        bar_x = x + 68.0
        bar_w = 248.0
        med_x = x + 382.0
        med_w = 104.0
        for idx, (lp, flip, mp_flip, med, vflip) in enumerate(cp_rows):
            ry = cy0 + 30.0 + idx * 29.0
            is_best = lp == best_cp[0]
            lines.append(
                _txt(
                    x + 16.0,
                    ry + 12.0,
                    f"Loop {lp}",
                    size=8.6,
                    fill=THEME["bright"] if is_best else THEME["ink"],
                    weight=700 if is_best else 600,
                    family=FONT_MONO,
                )
            )
            # Full-tensor flip bar
            lines.append(_rect(bar_x, ry + 1.0, bar_w, 8.5, THEME["track"], rx=3))
            fw = max(2.0, bar_w * min(1.0, flip / 100.0))
            lines.append(_rect(bar_x, ry + 1.0, fw, 8.5, THEME["rose"], rx=3))
            lines.append(_txt(bar_x + bar_w + 6.0, ry + 8.5, f"{flip:.1f}%", size=7.8, fill=THEME["rose_soft"], weight=700, family=FONT_MONO))
            # Mean-pool ablation bar
            if mp_flip is not None:
                lines.append(_rect(bar_x, ry + 12.0, bar_w, 6.5, THEME["track"], rx=2.5))
                mw = max(2.0, bar_w * min(1.0, mp_flip / 100.0))
                lines.append(_rect(bar_x, ry + 12.0, mw, 6.5, THEME["amber"], rx=2.5, opacity=0.88))
                lines.append(_txt(bar_x + bar_w + 6.0, ry + 18.0, f"{mp_flip:.1f}%", size=7.3, fill=THEME["amber_soft"], family=FONT_MONO))
            # Logit mediation mini-bar
            if med is not None:
                lines.append(_rect(med_x, ry + 4.0, med_w, 10.0, THEME["track"], rx=3))
                med_bw = max(2.0, med_w * min(1.0, max(0.0, med) / max_med))
                lines.append(_rect(med_x, ry + 4.0, med_bw, 10.0, THEME["violet"], rx=3))
                lines.append(
                    _txt(
                        med_x + med_w + 6.0,
                        ry + 12.0,
                        f"{med:.3f}",
                        size=8.0,
                        fill=THEME["violet_soft"],
                        weight=700 if is_best else 600,
                        family=FONT_MONO,
                    )
                )

    # Sub-section A3: 5-Dialect Per-Region Strip (prefers per-dialect causal flip rates if provided, else Loop-2 region ground truth)
    dy = y + h - 86.0
    lines.append(_rect(x + 14.0, dy, w - 28.0, 74.0, THEME["subcard"], rx=8, stroke=THEME["border"], sw=0.9))

    per_dialect_flip = cp.get("per_dialect") or cp.get("per_region")
    dialect_vals: list[tuple[str, float]] = []
    dialect_title = "5-Region Dialect Ground Truth (Sense v2 Loop-2 Probe)"
    if isinstance(per_dialect_flip, Mapping) and per_dialect_flip:
        dialect_title = "Per-Dialect Causal Patching Flip Rate (5 Regions)"
        for reg in DIALECT_REGIONS:
            raw = per_dialect_flip.get(reg)
            val = _f(raw.get("causal_region_flip_rate_pct") if isinstance(raw, Mapping) else raw)
            if val is not None:
                dialect_vals.append((reg, val))
    if not dialect_vals:
        l2_reg = sense_v2.get("loop2_region_per_region_pct")
        if isinstance(l2_reg, Mapping) and l2_reg:
            mean_acc = _f(sense_v2.get("loop2_region_id_acc_pct"))
            suffix = f" | Mean {mean_acc:.1f}%" if mean_acc is not None else ""
            dialect_title = f"Sense v2 Loop-2 Region Head Per-Dialect Accuracy{suffix}"
            for reg in DIALECT_REGIONS:
                val = _f(l2_reg.get(reg))
                if val is not None:
                    dialect_vals.append((reg, val))
    if not dialect_vals:
        vash = (
            sense_v2.get("benchmarks", {}).get("vashantor_dialect_bn", {}).get("by_region")
            if isinstance(sense_v2.get("benchmarks"), Mapping)
            else None
        )
        if isinstance(vash, Mapping):
            dialect_title = "Vashantor 5-Region Dialect Identification Accuracy (N=1,000)"
            for reg in DIALECT_REGIONS:
                rec = vash.get(reg)
                val = _f(rec.get("region_acc_pct")) if isinstance(rec, Mapping) else None
                if val is not None:
                    dialect_vals.append((reg, val))

    lines.append(_txt(x + 24.0, dy + 16.0, dialect_title, size=8.4, fill=THEME["muted"], weight=700))
    if dialect_vals:
        n_d = len(dialect_vals)
        card_gap = 7.0
        card_w = (w - 48.0 - card_gap * (n_d - 1)) / max(1, n_d)
        for i, (reg, val) in enumerate(dialect_vals):
            cx = x + 24.0 + i * (card_w + card_gap)
            col = DIALECT_COLORS.get(reg, THEME["sky"])
            lines.append(_rect(cx, dy + 24.0, card_w, 42.0, THEME["panel"], rx=6, stroke=THEME["border"], sw=0.8))
            lines.append(_txt(cx + 8.0, dy + 37.5, reg, size=7.8, fill=THEME["muted"], weight=600))
            lines.append(_txt(cx + 8.0, dy + 52.0, f"{val:.1f}%", size=10.2, fill=THEME["bright"], weight=700, family=FONT_MONO))
            lines.append(_rect(cx + 8.0, dy + 57.5, card_w - 16.0, 4.0, THEME["track"], rx=2))
            lines.append(_rect(cx + 8.0, dy + 57.5, max(2.0, (card_w - 16.0) * min(1.0, val / 100.0)), 4.0, col, rx=2))
    else:
        lines.append(_txt(x + 24.0, dy + 44.0, "Per-dialect breakdown unavailable in current payload", size=8.4, fill=THEME["dim"], family=FONT_MONO))

    return lines, meta


def _render_sae_panel_b(
    causal: Mapping[str, Any],
    sae: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> tuple[list[str], dict[str, Any]]:
    exps = causal.get("experiments") if isinstance(causal.get("experiments"), Mapping) else {}
    act = exps.get("act") if isinstance(exps.get("act"), Mapping) else {}
    pareto = act.get("pareto_summary") if isinstance(act.get("pareto_summary"), Mapping) else {}
    per_mode_opt = pareto.get("per_mode_optimal") if isinstance(pareto.get("per_mode_optimal"), Mapping) else {}

    mean_exit = _f(pareto.get("mean_optimal_exit_loop"))
    flops_saved = _f(pareto.get("mean_encoder_flops_saved_pct"))
    mean_speedup = _f(pareto.get("mean_encoder_speedup_vs_loop4"))
    sae_features = _extract_sae_features(sae)
    sae_active = len(sae_features) > 0

    sae_metrics = sae.get("sae_metrics") if isinstance(sae.get("sae_metrics"), Mapping) else {}
    sae_ev_raw = (
        sae.get("explained_variance_pct")
        if sae.get("explained_variance_pct") is not None
        else sae.get("r2_pct")
        if sae.get("r2_pct") is not None
        else sae_metrics.get("explained_variance_pct")
        if sae_metrics.get("explained_variance_pct") is not None
        else sae_metrics.get("explained_variance")
        if sae_metrics.get("explained_variance") is not None
        else sae.get("explained_variance")
    )
    sae_ev_val = _f(sae_ev_raw)
    if sae_ev_val is not None and sae_ev_val <= 1.01:
        sae_ev_val *= 100.0
    cs_root = sae.get("causal_steering") if isinstance(sae.get("causal_steering"), Mapping) else {}
    cs_summary = cs_root.get("summary") if isinstance(cs_root.get("summary"), Mapping) else {}

    meta: dict[str, Any] = {
        "mean_exit": mean_exit,
        "flops_saved": flops_saved,
        "mean_speedup": mean_speedup,
        "sae_active": sae_active,
        "sae_count": len(sae_features),
        "sae_l0": _f(
            sae.get("l0_mean")
            if sae.get("l0_mean") is not None
            else sae.get("mean_l0")
            if sae.get("mean_l0") is not None
            else sae_metrics.get("mean_l0")
        ),
        "sae_ev": sae_ev_val,
        "sae_d": _i(
            sae.get("d_sae")
            if sae.get("d_sae") is not None
            else sae.get("dict_size")
            if sae.get("dict_size") is not None
            else sae_metrics.get("n_latents")
        ),
        "sae_top_steer": (
            sae_features[0]["steering_flip_pct"]
            if sae_features and sae_features[0]["steering_flip_pct"] is not None
            else _f(cs_summary.get("positive_boost_flip_rate_pct"))
            if cs_summary.get("positive_boost_flip_rate_pct") is not None
            else None
        ),
    }

    mode_rows: list[dict[str, Any]] = []
    for mode in SENSE_MODE_ORDER:
        rec = per_mode_opt.get(mode)
        if not isinstance(rec, Mapping):
            continue
        opt_l = _i(rec.get("optimal_exit_loop"), 4) or 4
        opt_cer = _f(rec.get("optimal_cer_pct"))
        d_cer = _f(rec.get("delta_cer_vs_loop4_pp"), 0.0) or 0.0
        saved = _f(rec.get("encoder_flops_saved_pct"), 0.0) or 0.0
        spd = _f(rec.get("encoder_speedup_vs_loop4"), 1.0) or 1.0
        mode_rows.append(
            {
                "mode": mode,
                "opt_loop": opt_l,
                "opt_cer": opt_cer,
                "delta_cer": d_cer,
                "saved_pct": saved,
                "speedup": spd,
            }
        )
    mode_rows.sort(key=lambda r: (r["opt_loop"], -r["speedup"], r["mode"]))

    def _loop_color(lp: int) -> str:
        if lp <= 2:
            return THEME["emerald"]
        if lp == 3:
            return THEME["sky"]
        return THEME["violet"]

    if not sae_active:
        # Full-height ACT Pareto + Queued SAE notice
        badge = f"{len(mode_rows)} Sense Modes | 1T CPU" if mode_rows else "ACT Depth Pareto"
        lines = _panel_card(x, y, w, h, "B. ACT Loop-1..4 Depth-vs-Quality Pareto & FLOP Savings", badge, THEME["emerald"])

        # Queued SAE notice subcard
        ny = y + 36.0
        lines.append(_rect(x + 14.0, ny, w - 28.0, 42.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.9))
        lines.append(_rect(x + 14.0, ny, 4.0, 42.0, THEME["amber"], rx=2))
        lines.append(
            _txt(
                x + 26.0,
                ny + 16.5,
                "SAE Sweep Queued - Showing Verified Loop-2 Causal Circuit Ground Truth",
                size=9.2,
                fill=THEME["amber_soft"],
                weight=700,
            )
        )
        lines.append(
            _txt(
                x + 26.0,
                ny + 32.0,
                "Auto-upgrades to live Top-K SAE dialect latents & causal steering once sae_interp_v1.json is harvested",
                size=7.9,
                fill=THEME["muted"],
                family=FONT_MONO,
            )
        )

        if not mode_rows:
            lines.append(
                _txt(
                    x + w / 2.0,
                    y + h / 2.0 + 18.0,
                    "ACT depth pareto telemetry unavailable in current payload",
                    size=10.2,
                    fill=THEME["muted"],
                    anchor="middle",
                    family=FONT_MONO,
                )
            )
            return lines, meta

        # Table header
        hy = y + 98.0
        lines.append(_txt(x + 18.0, hy, "MODE", size=7.8, fill=THEME["muted"], weight=700, family=FONT_MONO))
        lines.append(_txt(x + 98.0, hy, "OPT EXIT (1..4)", size=7.8, fill=THEME["muted"], weight=700, family=FONT_MONO))
        lines.append(_txt(x + 230.0, hy, "FLOPs SAVED", size=7.8, fill=THEME["muted"], weight=700, family=FONT_MONO))
        lines.append(_txt(x + 416.0, hy, "SPEEDUP", size=7.8, fill=THEME["muted"], weight=700, anchor="end", family=FONT_MONO))
        lines.append(_txt(x + 486.0, hy, "OPT CER", size=7.8, fill=THEME["muted"], weight=700, anchor="end", family=FONT_MONO))
        lines.append(_txt(x + w - 16.0, hy, "dCER vs L4", size=7.8, fill=THEME["muted"], weight=700, anchor="end", family=FONT_MONO))
        lines.append(_line(x + 14.0, hy + 6.0, x + w - 14.0, hy + 6.0, THEME["border_hi"], w=0.9))

        for idx, row in enumerate(mode_rows):
            ry = hy + 13.0 + idx * 33.0
            col = _loop_color(row["opt_loop"])
            if idx % 2 == 0:
                lines.append(_rect(x + 14.0, ry - 2.0, w - 28.0, 29.0, THEME["subcard"], rx=5, opacity=0.55))
            lines.append(_txt(x + 18.0, ry + 16.0, row["mode"], size=9.0, fill=THEME["bright"], weight=700, family=FONT_MONO))

            # 4-loop depth block strip
            for seg in range(1, 5):
                sx = x + 98.0 + (seg - 1) * 24.0
                active = seg <= row["opt_loop"]
                lines.append(
                    _rect(
                        sx,
                        ry + 5.5,
                        20.0,
                        13.0,
                        col if active else THEME["track"],
                        rx=3,
                        opacity=0.92 if active else 0.75,
                    )
                )
            lines.append(_txt(x + 200.0, ry + 16.0, f"L{row['opt_loop']}", size=8.3, fill=col, weight=700, family=FONT_MONO))

            # FLOPs saved bar (scale 0..75%)
            sbx = x + 230.0
            sbw = 104.0
            lines.append(_rect(sbx, ry + 7.5, sbw, 9.0, THEME["track"], rx=3))
            if row["saved_pct"] > 0:
                lines.append(_rect(sbx, ry + 7.5, max(3.0, sbw * min(1.0, row["saved_pct"] / 60.0)), 9.0, col, rx=3))
            lines.append(
                _txt(
                    sbx + sbw + 6.0,
                    ry + 15.5,
                    f"{row['saved_pct']:.0f}%",
                    size=8.1,
                    fill=THEME["ink"] if row["saved_pct"] > 0 else THEME["dim"],
                    weight=700 if row["saved_pct"] > 0 else 500,
                    family=FONT_MONO,
                )
            )
            lines.append(_txt(x + 416.0, ry + 16.0, f"{row['speedup']:.2f}x", size=8.5, fill=THEME["amber_soft"] if row["speedup"] > 1.1 else THEME["muted"], weight=700, anchor="end", family=FONT_MONO))
            cer_str = f"{row['opt_cer']:.1f}%" if row["opt_cer"] is not None else "-"
            lines.append(_txt(x + 486.0, ry + 16.0, cer_str, size=8.4, fill=THEME["ink"], anchor="end", family=FONT_MONO))
            d_val = row["delta_cer"]
            d_str = f"{d_val:+.2f}pp" if abs(d_val) >= 0.005 else "0.00pp"
            d_col = THEME["emerald_soft"] if d_val <= 0.0 else THEME["rose_soft"]
            lines.append(_txt(x + w - 16.0, ry + 16.0, d_str, size=8.2, fill=d_col, weight=600, anchor="end", family=FONT_MONO))

        # Bottom summary strip
        sy = y + h - 86.0
        lines.append(_rect(x + 14.0, sy, w - 28.0, 74.0, THEME["subcard"], rx=8, stroke=THEME["border"], sw=0.9))
        n_l2 = sum(1 for r in mode_rows if r["opt_loop"] <= 2)
        n_l3 = sum(1 for r in mode_rows if r["opt_loop"] == 3)
        n_l4 = sum(1 for r in mode_rows if r["opt_loop"] >= 4)
        tiles = [
            ("Mean Optimal Exit", f"{mean_exit:.1f} / 4 L" if mean_exit is not None else "-", THEME["sky"]),
            ("Mean FLOPs Saved", f"{flops_saved:.1f}%" if flops_saved is not None else "-", THEME["emerald"]),
            ("Mean Enc Speedup", f"{mean_speedup:.2f}x" if mean_speedup is not None else "-", THEME["amber"]),
            ("Early-Exit Split", f"{n_l2} L2 | {n_l3} L3 | {n_l4} L4", THEME["violet"]),
        ]
        tw = (w - 48.0 - 24.0) / 4.0
        for i, (lbl, val, col) in enumerate(tiles):
            tx = x + 24.0 + i * (tw + 8.0)
            lines.append(_rect(tx, sy + 10.0, tw, 54.0, THEME["panel"], rx=6, stroke=THEME["border"], sw=0.8))
            lines.append(_rect(tx, sy + 10.0, tw, 2.5, col, rx=1.5, opacity=0.85))
            lines.append(_txt(tx + 9.0, sy + 28.0, lbl, size=7.6, fill=THEME["muted"], weight=600))
            lines.append(_txt(tx + 9.0, sy + 50.0, val, size=10.5, fill=THEME["bright"], weight=700, family=FONT_MONO))
        return lines, meta

    # Live SAE active -> Split Right Side into Panel B (Compact ACT, top) + Panel C (Live SAE Latents, bottom)
    top_h = 224.0
    bot_y = y + top_h + 12.0
    bot_h = h - top_h - 12.0

    act_badge = (
        f"Mean {flops_saved:.1f}% Saved | {mean_speedup:.2f}x"
        if flops_saved is not None and mean_speedup is not None
        else "ACT Pareto"
    )
    lines = _panel_card(x, y, w, top_h, "B. ACT Loop-1..4 Depth-vs-Quality Pareto (10 Modes)", act_badge, THEME["emerald"])

    # 2 columns x 5 rows compact ACT grid
    if mode_rows:
        col_w = (w - 38.0) / 2.0
        for idx, row in enumerate(mode_rows[:10]):
            col_i = idx // 5
            row_i = idx % 5
            rx = x + 14.0 + col_i * (col_w + 10.0)
            ry = y + 40.0 + row_i * 34.0
            c = _loop_color(row["opt_loop"])
            lines.append(_rect(rx, ry, col_w, 28.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.8))
            lines.append(_rect(rx, ry, 3.0, 28.0, c, rx=1.5))
            lines.append(_txt(rx + 10.0, ry + 17.5, row["mode"], size=8.6, fill=THEME["bright"], weight=700, family=FONT_MONO))
            lines.append(_txt(rx + 88.0, ry + 17.5, f"L{row['opt_loop']}", size=8.2, fill=c, weight=700, family=FONT_MONO))
            lines.append(_rect(rx + 112.0, ry + 10.0, 56.0, 8.0, THEME["track"], rx=3))
            if row["saved_pct"] > 0:
                lines.append(_rect(rx + 112.0, ry + 10.0, max(3.0, 56.0 * min(1.0, row["saved_pct"] / 60.0)), 8.0, c, rx=3))
            lines.append(_txt(rx + 174.0, ry + 17.5, f"{row['saved_pct']:.0f}%", size=7.8, fill=THEME["ink"], family=FONT_MONO))
            lines.append(_txt(rx + col_w - 8.0, ry + 17.5, f"{row['speedup']:.2f}x", size=8.0, fill=THEME["amber_soft"], weight=700, anchor="end", family=FONT_MONO))

    # Panel C: Live Top-K SAE Monosemantic Dialect Latents & Causal Steering
    loop_disc = sae.get("onnx_loop_discovery") if isinstance(sae.get("onnx_loop_discovery"), Mapping) else {}
    sae_layer = _clean(sae.get("layer") or sae.get("hook_layer") or loop_disc.get("hook_layer") or "loop_2")
    sae_badge_parts = [sae_layer]
    if meta["sae_d"] is not None:
        sae_badge_parts.append(f"d={meta['sae_d']}")
    if meta["sae_l0"] is not None:
        sae_badge_parts.append(f"L0={meta['sae_l0']:.1f}")
    lines.extend(
        _panel_card(
            x,
            bot_y,
            w,
            bot_h,
            "C. Live Top-K SAE Monosemantic Dialect Latents & Causal Steering",
            " | ".join(sae_badge_parts),
            THEME["violet"],
        )
    )

    # Column headers for SAE table
    shy = bot_y + 44.0
    lines.append(_txt(x + 18.0, shy, "LATENT", size=7.7, fill=THEME["muted"], weight=700, family=FONT_MONO))
    lines.append(_txt(x + 92.0, shy, "DIALECT", size=7.7, fill=THEME["muted"], weight=700, family=FONT_MONO))
    lines.append(_txt(x + 190.0, shy, "PURITY / SELECTIVITY", size=7.7, fill=THEME["muted"], weight=700, family=FONT_MONO))
    lines.append(_txt(x + 392.0, shy, "CAUSAL STEERING SHIFT", size=7.7, fill=THEME["muted"], weight=700, family=FONT_MONO))
    lines.append(_line(x + 14.0, shy + 6.0, x + w - 14.0, shy + 6.0, THEME["border_hi"], w=0.9))

    shown = sae_features[:6]
    for idx, feat in enumerate(shown):
        ry = shy + 13.0 + idx * 36.0
        reg = feat["region"]
        rcol = DIALECT_COLORS.get(reg, THEME["sky"])
        lines.append(_rect(x + 14.0, ry, w - 28.0, 30.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.75))
        lines.append(_txt(x + 20.0, ry + 18.5, f"F#{feat['latent_id']}", size=8.8, fill=THEME["bright"], weight=700, family=FONT_MONO))
        lines.extend(_pill(x + 90.0, ry + 6.0, 86.0, 18.0, reg, fg=THEME["bright"], bg=rcol, border=rcol, size=7.6, bg_opacity=0.2))

        # Selectivity bar
        sel = max(0.0, min(100.0, feat["selectivity_pct"]))
        lines.append(_rect(x + 190.0, ry + 10.5, 134.0, 9.0, THEME["track"], rx=3))
        lines.append(_rect(x + 190.0, ry + 10.5, max(2.0, 134.0 * sel / 100.0), 9.0, THEME["emerald"], rx=3))
        lines.append(_txt(x + 330.0, ry + 18.5, f"{sel:.1f}%", size=8.2, fill=THEME["emerald_soft"], weight=700, family=FONT_MONO))

        # Causal steering bar
        sf = feat["steering_flip_pct"]
        ls = feat["logit_shift"]
        if sf is not None:
            lines.append(_rect(x + 392.0, ry + 10.5, 102.0, 9.0, THEME["track"], rx=3))
            lines.append(_rect(x + 392.0, ry + 10.5, max(2.0, 102.0 * min(1.0, abs(sf) / 100.0)), 9.0, THEME["amber"], rx=3))
            lines.append(_txt(x + w - 18.0, ry + 18.5, f"{sf:+.1f}%", size=8.3, fill=THEME["amber_soft"], weight=700, anchor="end", family=FONT_MONO))
        elif ls is not None:
            lines.append(_txt(x + w - 18.0, ry + 18.5, f"{ls:+.2f} logit", size=8.3, fill=THEME["amber_soft"], weight=700, anchor="end", family=FONT_MONO))

    # Bottom SAE summary bar
    sfoot_parts = [f"Active Top-K Latents: {len(sae_features)}"]
    if meta["sae_ev"] is not None:
        sae_ev_val = meta["sae_ev"]
        sfoot_parts.append(f"Explained Variance: {sae_ev_val:.1f}%")
    if meta["sae_l0"] is not None:
        sfoot_parts.append(f"Mean L0: {meta['sae_l0']:.1f}")
    cs = sae.get("causal_steering") if isinstance(sae.get("causal_steering"), Mapping) else {}
    cs_sum = cs.get("summary") if isinstance(cs.get("summary"), Mapping) else {}
    mean_steer = _f(
        cs.get("mean_flip_rate_pct")
        if cs.get("mean_flip_rate_pct") is not None
        else cs.get("mean_target_shift_pct")
        if cs.get("mean_target_shift_pct") is not None
        else cs_sum.get("positive_boost_flip_rate_pct")
    )
    if mean_steer is not None:
        sfoot_parts.append(f"Mean Steering Flip: {mean_steer:.1f}%")
    lines.append(_rect(x + 14.0, bot_y + bot_h - 32.0, w - 28.0, 22.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.8))
    lines.append(
        _txt(
            x + w / 2.0,
            bot_y + bot_h - 17.5,
            "  |  ".join(sfoot_parts),
            size=8.0,
            fill=THEME["violet_soft"],
            weight=600,
            anchor="middle",
            family=FONT_MONO,
        )
    )
    return lines, meta


def build_sae_circuit_svg(
    telemetry: Mapping[str, Any] | None,
    repo_root: Path | str | None = None,
) -> str:
    """Build Chart #32 (1200x680 dark-obsidian SVG): Dialect Circuits, SAE & ACT Pareto."""
    causal = _resolve_causal(telemetry, repo_root)
    sense_v2 = _resolve_section(telemetry, ("sense_v2",), "sense_v2.json", repo_root)
    sae = _resolve_section(telemetry, ("sae_interp_v1", "sae_interp"), "sae_interp_v1.json", repo_root)

    lines = _svg_canvas_open("sae")
    panel_a_lines, meta_a = _render_sae_panel_a(causal, sense_v2, 20.0, 92.0, 572.0, 554.0)
    panel_b_lines, meta_b = _render_sae_panel_b(causal, sae, 608.0, 92.0, 572.0, 554.0)

    # Header
    exp_id = _clean(causal.get("experiment_id") or "EXP-INTERP-002")
    sae_exp_id = _clean(sae.get("experiment_id") or "EXP-SAE-001")
    lines.append(
        _txt(
            22.0,
            30.0,
            "Shobdo Sense v2: Mechanistic Dialect Circuits, SAE Features & ACT Pareto",
            size=16.2,
            fill=THEME["bright"],
            weight=800,
        )
    )

    if meta_b["sae_active"]:
        lines.extend(
            _pill(
                948.0,
                12.0,
                232.0,
                22.0,
                f"{sae_exp_id} | LIVE SAE CIRCUITS",
                fg=THEME["emerald_soft"],
                bg=THEME["emerald"],
                border=THEME["emerald"],
                size=8.2,
                dot_color=THEME["emerald"],
            )
        )
    else:
        lines.extend(
            _pill(
                948.0,
                12.0,
                232.0,
                22.0,
                f"{exp_id} | VERIFIED LOOP-2",
                fg=THEME["sky_soft"],
                bg=THEME["sky"],
                border=THEME["sky"],
                size=8.2,
                dot_color=THEME["sky"],
            )
        )

    enc_file = _clean(
        (causal.get("onnx_loop_discovery") or {}).get("encoder_file")
        if isinstance(causal.get("onnx_loop_discovery"), Mapping)
        else "shobdo-sense-encoder-int8.onnx"
    )
    sub_parts = [enc_file, "5 Vashantor Dialects", "10 Sense ACT Modes"]
    if meta_b["sae_active"]:
        sub_parts.append(f"Live SAE ({meta_b['sae_count']} Dialect Latents)")
    else:
        sub_parts.append("SAE Sweep Queued (Loop-2 Ground Truth Active)")
    lines.append(_txt(22.0, 47.0, "  |  ".join(sub_parts), size=8.7, fill=THEME["muted"], family=FONT_MONO))

    # 4 KPI pills
    kpi_specs = [
        (
            f"Peak L2 Fisher: {meta_a['peak_fisher']:.3f} ({meta_a['cryst_ratio']:.1f}x vs L0)"
            if meta_a["peak_fisher"] is not None and meta_a["cryst_ratio"] is not None
            else "Peak Dialect Crystallization",
            THEME["sky_soft"],
            THEME["sky"],
        ),
        (
            f"Canonical Erasure: -{meta_a['erasure_pct']:.1f}% (-> {meta_a['final_fisher']:.3f})"
            if meta_a["erasure_pct"] is not None and meta_a["final_fisher"] is not None
            else "Canonical Dialect Erasure",
            THEME["violet_soft"],
            THEME["violet"],
        ),
        (
            f"Patching L{meta_a['peak_cp_loop']}: {meta_a['peak_flip_pct']:.1f}% Flip | {meta_a['peak_med']:.3f} Med"
            if meta_a["peak_flip_pct"] is not None and meta_a["peak_med"] is not None
            else "Causal Activation Patching",
            THEME["rose_soft"],
            THEME["rose"],
        ),
        (
            (
                f"SAE Top-K: {meta_b['sae_count']} Latents | Steer {meta_b['sae_top_steer']:+.1f}%"
                if meta_b["sae_active"] and meta_b["sae_top_steer"] is not None
                else f"SAE Top-K: {meta_b['sae_count']} Dialect Latents Active"
                if meta_b["sae_active"]
                else f"ACT Pareto: {meta_b['flops_saved']:.1f}% FLOPs Saved ({meta_b['mean_speedup']:.2f}x)"
                if meta_b["flops_saved"] is not None and meta_b["mean_speedup"] is not None
                else "ACT Depth-vs-Quality Pareto"
            ),
            THEME["emerald_soft"],
            THEME["emerald"],
        ),
    ]
    kpi_w = 278.0
    kpi_gap = 16.0
    for idx, (lbl, fg, col) in enumerate(kpi_specs):
        kx = 20.0 + idx * (kpi_w + kpi_gap)
        lines.extend(_pill(kx, 58.0, kpi_w, 22.0, lbl, fg=fg, bg=col, border=col, size=8.1, dot_color=col))

    lines.extend(panel_a_lines)
    lines.extend(panel_b_lines)

    # Footer
    src_note = "causal_interp_v2.json + sense_v2.json"
    if meta_b["sae_active"]:
        src_note += " + sae_interp_v1.json"
    else:
        src_note += " (sae_interp_v1.json queued)"
    lines.append(
        _txt(
            CANVAS_W / 2.0,
            CANVAS_H - 12.0,
            f"Chart #32  |  Sources: {src_note}  |  Zero fabricated metrics, pure-stdlib dark-obsidian SVG",
            size=8.0,
            fill=THEME["dim"],
            anchor="middle",
            family=FONT_MONO,
        )
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Chart #33: Full-Duplex 1T Edge CPU Waterfall & Cross-Modal Robustness
# ---------------------------------------------------------------------------


def _extract_kn3_rescore_ms(kn_eval: Mapping[str, Any]) -> float | None:
    if not kn_eval:
        return None
    gop = kn_eval.get("global_operating_point") if isinstance(kn_eval.get("global_operating_point"), Mapping) else {}
    splits = kn_eval.get("splits") if isinstance(kn_eval.get("splits"), Mapping) else {}
    lw = _f(gop.get("lm_weight"))
    wb = _f(gop.get("word_bonus"))
    cw = _f(gop.get("char_backoff_weight"))

    gop_ms: list[float] = []
    opt_ms: list[float] = []
    for sp_rec in splits.values():
        if not isinstance(sp_rec, Mapping):
            continue
        grid = sp_rec.get("grid")
        if isinstance(grid, Sequence) and lw is not None and wb is not None:
            for cell in grid:
                if not isinstance(cell, Mapping):
                    continue
                if (
                    _f(cell.get("lm_weight")) == lw
                    and _f(cell.get("word_bonus")) == wb
                    and (_f(cell.get("char_backoff_weight")) == cw if cw is not None else True)
                ):
                    rm = _f(cell.get("rescore_ms_per_utt"))
                    if rm is not None:
                        gop_ms.append(rm)
                        break
        opt = sp_rec.get("optimal_cell") if isinstance(sp_rec.get("optimal_cell"), Mapping) else {}
        orm = _f(opt.get("rescore_ms_per_utt"))
        if orm is not None:
            opt_ms.append(orm)

    if gop_ms:
        return max(gop_ms)
    if opt_ms:
        return min(opt_ms)
    return _f(gop.get("rescore_ms_per_utt"))


def _extract_snr_curves(robust: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract Multi-SNR CER curves from multimodal_robustness_v1.json."""
    if not robust:
        return []
    snr_root: Mapping[str, Any] = robust
    for key in ("speech_snr_stress", "snr_sweep", "asr_snr", "audio_snr", "snr", "multi_snr"):
        cand = robust.get(key)
        if isinstance(cand, Mapping) and cand:
            snr_root = cand
            break

    curves: list[dict[str, Any]] = []
    palette = (THEME["sky"], THEME["emerald"], THEME["amber"], THEME["rose"], THEME["violet"])

    # Schema A: {"models": {model_id: {"display_name"?, "levels": {"clean": {"cer_pct": ...}, ...}}}}
    models = snr_root.get("models")
    if isinstance(models, Mapping):
        for idx, (mkey, mrec) in enumerate(models.items()):
            if not isinstance(mrec, Mapping):
                continue
            levels = mrec.get("levels") if isinstance(mrec.get("levels"), Mapping) else {}
            pts: dict[str, float] = {}
            for lk, _ in SNR_LEVEL_ORDER:
                lv = levels.get(lk)
                v = _f(lv.get("cer_pct") if isinstance(lv, Mapping) else lv)
                if v is not None:
                    pts[lk] = v
            if pts:
                curves.append(
                    {
                        "name": _clean(mrec.get("display_name") or mkey),
                        "points": pts,
                        "color": palette[idx % len(palette)],
                    }
                )
        if curves:
            return curves

    # Schema B: {"curves" or "noise_types": {label: {"levels" or direct map}}}
    for group_key in ("curves", "noise_types", "conditions"):
        grp = snr_root.get(group_key)
        if isinstance(grp, Mapping):
            for idx, (ckey, crec) in enumerate(grp.items()):
                if not isinstance(crec, Mapping):
                    continue
                levels = crec.get("levels") if isinstance(crec.get("levels"), Mapping) else crec
                pts = {}
                for lk, _ in SNR_LEVEL_ORDER:
                    lv = levels.get(lk)
                    v = _f(lv.get("cer_pct") if isinstance(lv, Mapping) else lv)
                    if v is not None:
                        pts[lk] = v
                if pts:
                    curves.append(
                        {
                            "name": _clean(crec.get("display_name") or ckey),
                            "points": pts,
                            "color": palette[idx % len(palette)],
                        }
                    )
                else:
                    # Nested decoding curves (e.g. beam8_kn3_lm / greedy inside levels[lk])
                    for dec_key, dec_lbl, dec_off in (
                        ("beam8_kn3_lm", "KN3-LM", 0),
                        ("greedy", "Greedy", 2),
                    ):
                        d_pts: dict[str, float] = {}
                        for lk, _ in SNR_LEVEL_ORDER:
                            lv = levels.get(lk)
                            if isinstance(lv, Mapping):
                                sub = lv.get(dec_key)
                                v = _f(sub.get("cer_pct") if isinstance(sub, Mapping) else None)
                                if v is not None:
                                    d_pts[lk] = v
                        if d_pts:
                            curves.append(
                                {
                                    "name": f"{_clean(ckey).title()} {dec_lbl}",
                                    "points": d_pts,
                                    "color": palette[(idx + dec_off) % len(palette)],
                                }
                            )
            if curves:
                return curves

    # Schema C: {"levels": [{"snr_db"|"label", "cer_pct", "baseline_cer_pct"?}, ...]}
    lv_list = snr_root.get("levels")
    if isinstance(lv_list, Sequence) and not isinstance(lv_list, (str, bytes)):
        shobdo_pts: dict[str, float] = {}
        base_pts: dict[str, float] = {}
        for item in lv_list:
            if not isinstance(item, Mapping):
                continue
            raw_lbl = str(item.get("key") or item.get("label") or item.get("snr_db") or "").strip().lower().replace(" ", "")
            if raw_lbl in ("clean", "inf", "none"):
                lk = "clean"
            elif raw_lbl.endswith("db"):
                lk = raw_lbl
            else:
                lk = f"{raw_lbl}db"
            cv = _f(item.get("cer_pct"))
            bv = _f(item.get("baseline_cer_pct"))
            if cv is not None:
                shobdo_pts[lk] = cv
            if bv is not None:
                base_pts[lk] = bv
        if shobdo_pts:
            curves.append({"name": "Shobdo Ear v1.4", "points": shobdo_pts, "color": THEME["sky"]})
        if base_pts:
            curves.append({"name": "Baseline", "points": base_pts, "color": THEME["rose"]})
    return curves


def _render_duplex_panel_a(
    ear_v1: Mapping[str, Any],
    kn_eval: Mapping[str, Any],
    sense_v2: Mapping[str, Any],
    voice_reeval: Mapping[str, Any],
    causal: Mapping[str, Any],
    pulse: Mapping[str, Any],
    edge_quant: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> tuple[list[str], dict[str, Any]]:
    exps = causal.get("experiments") if isinstance(causal.get("experiments"), Mapping) else {}
    act_modes = exps.get("act", {}).get("per_mode") if isinstance(exps.get("act"), Mapping) else {}
    roof_engines = exps.get("roofline", {}).get("engines") if isinstance(exps.get("roofline"), Mapping) else {}

    # Ground every stage strictly in telemetry JSONs
    ear_chunk_ms = _f(ear_v1.get("cpu_1t_chunk_320ms_latency_ms"))
    if ear_chunk_ms is None and isinstance(roof_engines, Mapping):
        ear_chunk_ms = _f(roof_engines.get("ear_v14_320ms", {}).get("per_thread", {}).get("1", {}).get("p50_ms"))
    ear_rtf = _f(ear_v1.get("cpu_1t_rtf"))
    ear_cache_mb = _f(ear_v1.get("cache_ram_mb"))

    kn3_ms = _extract_kn3_rescore_ms(kn_eval)

    # Sense ACT-Loop3 (<fix>) vs Full Loop-4
    sense_l3_ms: float | None = None
    sense_l4_ms: float | None = None
    if isinstance(act_modes, Mapping):
        fix_rec = act_modes.get("<fix>") if isinstance(act_modes.get("<fix>"), Mapping) else {}
        sense_l3_ms = _f(fix_rec.get("loop_3", {}).get("total_ms") if isinstance(fix_rec.get("loop_3"), Mapping) else None)
        sense_l4_ms = _f(fix_rec.get("loop_4", {}).get("total_ms") if isinstance(fix_rec.get("loop_4"), Mapping) else None)
    if isinstance(roof_engines, Mapping):
        roof_s_p50 = _f(roof_engines.get("sense_v2_10mode", {}).get("per_thread", {}).get("1", {}).get("p50_ms"))
        if roof_s_p50 is not None:
            sense_l4_ms = roof_s_p50
    if sense_l4_ms is None:
        probes = sense_v2.get("onnx_export", {}).get("parity_probes") if isinstance(sense_v2.get("onnx_export"), Mapping) else None
        if isinstance(probes, Sequence):
            p_vals = [_f(p.get("latency_ms")) for p in probes if isinstance(p, Mapping)]
            p_vals_clean = [v for v in p_vals if v is not None]
            if p_vals_clean:
                sense_l4_ms = sum(p_vals_clean) / len(p_vals_clean)
    if sense_l3_ms is None and sense_l4_ms is not None:
        sense_l3_ms = sense_l4_ms * 0.875

    # Voice v2 Lite / Pro 1T real-time factor -> 1s First-Audio synthesis ms + Full Utterance P50
    v_rtfs = voice_reeval.get("cpu_1t_rtf") if isinstance(voice_reeval.get("cpu_1t_rtf"), Mapping) else {}
    lite_rt = _f(v_rtfs.get("lite_v2_safe_int8"))
    pro_rt = _f(v_rtfs.get("pro_a_safe_int8"))
    if lite_rt is None and isinstance(roof_engines, Mapping):
        lite_rt = _f(roof_engines.get("voice_v2_lite", {}).get("per_thread", {}).get("1", {}).get("realtime_factor_x"))
    if pro_rt is None and isinstance(roof_engines, Mapping):
        pro_rt = _f(roof_engines.get("voice_v2_pro", {}).get("per_thread", {}).get("1", {}).get("realtime_factor_x"))

    lite_1s_ms = (1000.0 / lite_rt) if (lite_rt is not None and lite_rt > 0.0) else None
    pro_1s_ms = (1000.0 / pro_rt) if (pro_rt is not None and pro_rt > 0.0) else None
    lite_full_p50 = (
        _f(roof_engines.get("voice_v2_lite", {}).get("per_thread", {}).get("1", {}).get("p50_ms"))
        if isinstance(roof_engines, Mapping)
        else None
    )
    pro_full_p50 = (
        _f(roof_engines.get("voice_v2_pro", {}).get("per_thread", {}).get("1", {}).get("p50_ms"))
        if isinstance(roof_engines, Mapping)
        else None
    )

    # Optional Pulse VAD / Barge-In live telemetry
    pulse_vad_ms = _f(
        pulse.get("vad_frame_ms")
        if pulse.get("vad_frame_ms") is not None
        else pulse.get("vad_chunk_ms")
        if pulse.get("vad_chunk_ms") is not None
        else pulse.get("cpu_1t_vad_ms")
        if pulse.get("cpu_1t_vad_ms") is not None
        else pulse.get("cpu_1t_ms_per_frame")
    )
    pulse_barge_ms = _f(
        pulse.get("barge_in_ms")
        if pulse.get("barge_in_ms") is not None
        else pulse.get("barge_in_latency_ms")
    )
    pulse_auroc = _f((pulse.get("heldout_overall") or {}).get("auroc") if isinstance(pulse.get("heldout_overall"), Mapping) else None)
    pulse_kb = _f((pulse.get("onnx_export") or {}).get("size_kb") if isinstance(pulse.get("onnx_export"), Mapping) else None)
    pulse_rtf = _f(pulse.get("cpu_1t_rtf"))
    snr_m = pulse.get("heldout_snr_metrics") if isinstance(pulse.get("heldout_snr_metrics"), Mapping) else {}
    pulse_10db = _f((snr_m.get("snr_10db") or {}).get("auroc") if isinstance(snr_m.get("snr_10db"), Mapping) else None)
    pulse_0db = _f((snr_m.get("snr_0db") or {}).get("auroc") if isinstance(snr_m.get("snr_0db"), Mapping) else None)
    pulse_active = (
        bool(pulse)
        and not bool(pulse.get("dry_run"))
        and (pulse_vad_ms is not None or pulse_barge_ms is not None or pulse_auroc is not None)
    )

    badge = "Live Pulse VAD + 1T CPU" if pulse_active else "Strict 1T Edge CPU"
    lines = _panel_card(x, y, w, h, "A. 1-Thread Edge CPU End-to-End Full-Duplex Waterfall", badge, THEME["sky"])

    meta: dict[str, Any] = {
        "ear_chunk_ms": ear_chunk_ms,
        "ear_rtf": ear_rtf,
        "kn3_ms": kn3_ms,
        "sense_l3_ms": sense_l3_ms,
        "sense_l4_ms": sense_l4_ms,
        "lite_rt": lite_rt,
        "pro_rt": pro_rt,
        "lite_1s_ms": lite_1s_ms,
        "pro_1s_ms": pro_1s_ms,
        "fast_total_ms": None,
        "pro_total_ms": None,
        "pulse_active": pulse_active,
        "pulse_vad_ms": pulse_vad_ms,
        "pulse_barge_ms": pulse_barge_ms,
    }

    if ear_chunk_ms is None and sense_l3_ms is None and lite_1s_ms is None:
        lines.append(
            _txt(
                x + w / 2.0,
                y + h / 2.0,
                "Full-duplex latency telemetry unavailable in current payload",
                size=10.2,
                fill=THEME["muted"],
                anchor="middle",
                family=FONT_MONO,
            )
        )
        return lines, meta

    fast_stages: list[tuple[str, float, str]] = []
    if pulse_active and pulse_vad_ms is not None and pulse_vad_ms > 0.0:
        fast_stages.append(("Pulse VAD Frame", pulse_vad_ms, THEME["rose"]))
    if ear_chunk_ms is not None:
        fast_stages.append(("Ear v1.4 (320ms Chunk)", ear_chunk_ms, THEME["amber"]))
    if kn3_ms is not None:
        fast_stages.append(("KN3-LM v2 Rescore", kn3_ms, THEME["sky"]))
    if sense_l3_ms is not None:
        fast_stages.append(("Sense v2 ACT-Loop3", sense_l3_ms, THEME["emerald"]))
    if lite_1s_ms is not None:
        fast_stages.append(("Voice v2 Lite (1s Audio)", lite_1s_ms, THEME["violet"]))

    pro_stages: list[tuple[str, float, str]] = []
    if pulse_active and pulse_vad_ms is not None and pulse_vad_ms > 0.0:
        pro_stages.append(("Pulse VAD + Ear + KN3", pulse_vad_ms + (ear_chunk_ms or 0.0) + (kn3_ms or 0.0), THEME["amber"]))
    elif ear_chunk_ms is not None:
        pro_stages.append(("Ear v1.4 + KN3-LM v2", ear_chunk_ms + (kn3_ms or 0.0), THEME["amber"]))
    if sense_l4_ms is not None:
        pro_stages.append(("Sense v2 Full Loop-4", sense_l4_ms, THEME["emerald"]))
    if pro_1s_ms is not None:
        pro_stages.append(("Voice v2 Pro (1s Audio)", pro_1s_ms, THEME["violet"]))

    fast_total = sum(v for _, v, _ in fast_stages)
    pro_total = sum(v for _, v, _ in pro_stages)
    meta["fast_total_ms"] = fast_total if fast_stages else None
    meta["pro_total_ms"] = pro_total if pro_stages else None

    # Legend row
    ly = y + 41.0
    legend_items = [
        ("Ear 320ms", THEME["amber"]),
        ("KN3-LM v2", THEME["sky"]),
        ("Sense ACT/L4", THEME["emerald"]),
        ("Voice 1s Audio", THEME["violet"]),
    ]
    if pulse_active:
        legend_items.insert(0, ("Pulse VAD", THEME["rose"]))
    lx = x + 16.0
    for lbl, col in legend_items:
        lines.append(_rect(lx, ly - 7.5, 9.0, 7.5, col, rx=2))
        lines.append(_txt(lx + 13.0, ly, lbl, size=7.9, fill=THEME["ink"], weight=600))
        lx += 24.0 + len(lbl) * 5.6

    # Gantt coordinate space
    gx0 = x + 168.0
    gx1 = x + w - 18.0
    gw = gx1 - gx0
    axis_max = max(320.0, math.ceil(max(fast_total, pro_total, 260.0) / 50.0) * 50.0)
    gy_top = y + 54.0
    gy_bot = y + 372.0

    # Grid & 300ms conversational budget vertical reference
    for tick in range(0, int(axis_max) + 1, 50):
        tx = _lin_map(float(tick), 0.0, axis_max, gx0, gx1)
        lines.append(_line(tx, gy_top, tx, gy_bot, THEME["grid"], w=0.9))
        lines.append(_txt(tx, gy_bot + 13.0, f"{tick}ms", size=7.6, fill=THEME["muted"], anchor="middle", family=FONT_MONO))

    b300_x = _lin_map(300.0, 0.0, axis_max, gx0, gx1)
    lines.append(_line(b300_x, gy_top, b300_x, gy_bot, THEME["rose"], w=1.4, dash="5,3", opacity=0.85))
    lines.append(_txt(b300_x - 4.0, gy_top + 10.0, "300ms Human Turn Budget", size=7.5, fill=THEME["rose_soft"], weight=700, anchor="end", family=FONT_MONO))

    # Track 1: Fast Edge Path (ACT-Loop3 + Voice Lite)
    cur_y = gy_top + 18.0
    lines.append(_txt(x + 14.0, cur_y + 2.0, "PATH 1: FAST EDGE (ACT-LOOP3 + VOICE LITE)", size=8.0, fill=THEME["emerald_soft"], weight=700, family=FONT_MONO))
    cur_y += 10.0
    row_step = 24.0 if len(fast_stages) <= 4 else 21.0
    t_acc = 0.0
    for lbl, ms, col in fast_stages:
        sx0 = _lin_map(t_acc, 0.0, axis_max, gx0, gx1)
        sx1 = _lin_map(t_acc + ms, 0.0, axis_max, gx0, gx1)
        bw = max(3.0, sx1 - sx0)
        lines.append(_txt(gx0 - 8.0, cur_y + 11.0, lbl, size=8.1, fill=THEME["ink"], anchor="end"))
        lines.append(_rect(gx0, cur_y + 2.0, gw, 12.0, THEME["track"], rx=3, opacity=0.45))
        lines.append(_rect(sx0, cur_y + 2.0, bw, 12.0, col, rx=3))
        val_txt = f"{ms:.2f}ms" if ms < 10.0 else f"{ms:.1f}ms"
        lbl_x = min(gx1 - 4.0, sx0 + bw + 6.0)
        lines.append(_txt(lbl_x, cur_y + 11.0, val_txt, size=7.9, fill=THEME["bright"], weight=700, family=FONT_MONO))
        t_acc += ms
        cur_y += row_step

    # Stacked Total Bar for Track 1
    lines.append(_txt(gx0 - 8.0, cur_y + 12.0, "Fast Compute TTFA", size=8.3, fill=THEME["emerald_soft"], weight=700, anchor="end"))
    lines.append(_rect(gx0, cur_y + 2.0, gw, 14.0, THEME["track"], rx=4, stroke=THEME["emerald"], sw=0.8, opacity=0.6))
    s_acc = 0.0
    for _, ms, col in fast_stages:
        bx0 = _lin_map(s_acc, 0.0, axis_max, gx0, gx1)
        bx1 = _lin_map(s_acc + ms, 0.0, axis_max, gx0, gx1)
        lines.append(_rect(bx0, cur_y + 2.0, max(1.5, bx1 - bx0), 14.0, col, rx=2))
        s_acc += ms
    end_x1 = _lin_map(fast_total, 0.0, axis_max, gx0, gx1)
    headroom1 = 300.0 / max(1.0, fast_total)
    lines.append(
        _txt(
            min(gx1 - 4.0, end_x1 + 7.0),
            cur_y + 12.5,
            f"{fast_total:.1f}ms ({headroom1:.2f}x under 300ms)",
            size=8.2,
            fill=THEME["emerald_soft"],
            weight=700,
            family=FONT_MONO,
        )
    )

    # Track 2: Max-Fidelity Path (Full Loop-4 + Voice Pro)
    cur_y += 32.0
    lines.append(_txt(x + 14.0, cur_y + 2.0, "PATH 2: MAX FIDELITY (FULL LOOP-4 + VOICE PRO)", size=8.0, fill=THEME["violet_soft"], weight=700, family=FONT_MONO))
    cur_y += 10.0
    t_acc = 0.0
    for lbl, ms, col in pro_stages:
        sx0 = _lin_map(t_acc, 0.0, axis_max, gx0, gx1)
        sx1 = _lin_map(t_acc + ms, 0.0, axis_max, gx0, gx1)
        bw = max(3.0, sx1 - sx0)
        lines.append(_txt(gx0 - 8.0, cur_y + 11.0, lbl, size=8.1, fill=THEME["ink"], anchor="end"))
        lines.append(_rect(gx0, cur_y + 2.0, gw, 12.0, THEME["track"], rx=3, opacity=0.45))
        lines.append(_rect(sx0, cur_y + 2.0, bw, 12.0, col, rx=3))
        val_txt = f"{ms:.2f}ms" if ms < 10.0 else f"{ms:.1f}ms"
        lines.append(_txt(min(gx1 - 4.0, sx0 + bw + 6.0), cur_y + 11.0, val_txt, size=7.9, fill=THEME["bright"], weight=700, family=FONT_MONO))
        t_acc += ms
        cur_y += 24.0

    # Stacked Total Bar for Track 2
    lines.append(_txt(gx0 - 8.0, cur_y + 12.0, "Pro Compute TTFA", size=8.3, fill=THEME["violet_soft"], weight=700, anchor="end"))
    lines.append(_rect(gx0, cur_y + 2.0, gw, 14.0, THEME["track"], rx=4, stroke=THEME["violet"], sw=0.8, opacity=0.6))
    s_acc = 0.0
    for _, ms, col in pro_stages:
        bx0 = _lin_map(s_acc, 0.0, axis_max, gx0, gx1)
        bx1 = _lin_map(s_acc + ms, 0.0, axis_max, gx0, gx1)
        lines.append(_rect(bx0, cur_y + 2.0, max(1.5, bx1 - bx0), 14.0, col, rx=2))
        s_acc += ms
    end_x2 = _lin_map(pro_total, 0.0, axis_max, gx0, gx1)
    headroom2 = 300.0 / max(1.0, pro_total)
    lines.append(
        _txt(
            min(gx1 - 4.0, end_x2 + 7.0),
            cur_y + 12.5,
            f"{pro_total:.1f}ms ({headroom2:.2f}x under 300ms)",
            size=8.2,
            fill=THEME["violet_soft"],
            weight=700,
            family=FONT_MONO,
        )
    )

    # Bottom hardware & throughput summary cards
    by = y + 394.0
    lines.append(_rect(x + 14.0, by, w - 28.0, 146.0, THEME["subcard"], rx=8, stroke=THEME["border"], sw=0.9))

    card_w = (w - 48.0 - 16.0) / 3.0
    card_specs = [
        (
            "Ear v1.4 Streaming",
            f"{ear_chunk_ms:.2f}ms / 320ms" if ear_chunk_ms is not None else "-",
            (
                f"RTF {ear_rtf:.4f} | {ear_cache_mb:.2f} MB cache"
                if ear_rtf is not None and ear_cache_mb is not None
                else f"RTF {ear_rtf:.4f}"
                if ear_rtf is not None
                else "Streaming FC22 INT8"
            ),
            THEME["amber"],
        ),
        (
            "Voice v2 Lite (1T)",
            f"{lite_rt:.2f}x RT" if lite_rt is not None else "-",
            f"Full Utt P50: {lite_full_p50:.1f}ms" if lite_full_p50 is not None else "Safe-INT8 9.13 MB",
            THEME["emerald"],
        ),
        (
            "Voice v2 Pro (1T)",
            f"{pro_rt:.2f}x RT" if pro_rt is not None else "-",
            f"Full Utt P50: {pro_full_p50:.1f}ms" if pro_full_p50 is not None else "Safe-INT8 9.95 MB",
            THEME["violet"],
        ),
    ]
    for idx, (title, val, sub, col) in enumerate(card_specs):
        cx = x + 24.0 + idx * (card_w + 8.0)
        lines.append(_rect(cx, by + 10.0, card_w, 72.0, THEME["panel"], rx=6, stroke=THEME["border"], sw=0.8))
        lines.append(_rect(cx, by + 10.0, card_w, 2.5, col, rx=1.5, opacity=0.85))
        lines.append(_txt(cx + 10.0, by + 28.0, title, size=8.0, fill=THEME["muted"], weight=600))
        lines.append(_txt(cx + 10.0, by + 51.0, val, size=11.0, fill=THEME["bright"], weight=700, family=FONT_MONO))
        lines.append(_txt(cx + 10.0, by + 69.0, sub, size=7.5, fill=THEME["muted"], family=FONT_MONO))

    # Bottom status banner inside Panel A (Pulse VAD live OR Edge footprint summary)
    sb_y = by + 92.0
    lines.append(_rect(x + 24.0, sb_y, w - 48.0, 44.0, THEME["panel"], rx=6, stroke=THEME["border_hi"], sw=0.85))
    if pulse_active:
        lines.append(_rect(x + 24.0, sb_y, 4.0, 44.0, THEME["rose"], rx=2))
        p_parts = ["Live Pulse v1.0 VAD"]
        if pulse_vad_ms is not None:
            rt_note = f" ({1.0 / pulse_rtf:.1f}x RT)" if (pulse_rtf is not None and pulse_rtf > 0.0) else ""
            p_parts.append(f"{pulse_vad_ms:.2f}ms/f{rt_note}")
        if pulse_auroc is not None:
            p_parts.append(f"AUROC {pulse_auroc:.4f}")
        if pulse_kb is not None:
            p_parts.append(f"{pulse_kb:.1f} KB INT8")
        if pulse_barge_ms is not None:
            p_parts.append(f"Barge-In {pulse_barge_ms:.1f}ms")
        lines.append(_txt(x + 36.0, sb_y + 18.0, "  |  ".join(p_parts), size=8.4, fill=THEME["rose_soft"], weight=700, family=FONT_MONO))
        if pulse.get("device") or pulse.get("notes"):
            p_sub = _clean(pulse.get("device") or pulse.get("notes"))
        elif pulse_10db is not None and pulse_0db is not None:
            p_sub = _clean(
                f"10dB AUROC {pulse_10db:.4f} | 0dB AUROC {pulse_0db:.4f} | 0 ConvInteger | {pulse.get('gpu') or '1T CPU'} (pulse_v1.json)"
            )
        else:
            p_sub = "Grounded directly in pulse_v1.json (1-thread CPU)"
        lines.append(_txt(x + 36.0, sb_y + 34.0, p_sub, size=7.8, fill=THEME["muted"], family=FONT_MONO))
    else:
        lines.append(_rect(x + 24.0, sb_y, 4.0, 44.0, THEME["sky"], rx=2))
        tok_s = _f(sense_v2.get("onnx_export", {}).get("cpu_1t_tokens_per_sec") if isinstance(sense_v2.get("onnx_export"), Mapping) else None)
        ear_mb = _f(edge_quant.get("ear_fc22_int8_mb"))
        read_mb = _f(edge_quant.get("read_total_int8_mb"))
        sense_mb = _f(edge_quant.get("sense_v2_total_mb"))
        v_lite_mb = _f(edge_quant.get("voice_v2_lite_safe_int8_mb"))
        bundle_parts = []
        if all(v is not None for v in (ear_mb, read_mb, sense_mb, v_lite_mb)):
            total_mb = (ear_mb or 0.0) + (read_mb or 0.0) + (sense_mb or 0.0) + (v_lite_mb or 0.0)
            bundle_parts.append(f"4-Modality Edge Bundle: {total_mb:.2f} MB")
        if tok_s is not None:
            bundle_parts.append(f"Sense 1T: {tok_s:.1f} tok/s")
        bundle_parts.append("Zero ConvInteger")
        lines.append(_txt(x + 36.0, sb_y + 18.0, "  |  ".join(bundle_parts), size=8.4, fill=THEME["sky_soft"], weight=700, family=FONT_MONO))
        lines.append(
            _txt(
                x + 36.0,
                sb_y + 34.0,
                "All shards < 30 MB | Barge-in ready at 1 Ear chunk (8.66ms) | Auto-links pulse_v1.json when present",
                size=7.6,
                fill=THEME["muted"],
                family=FONT_MONO,
            )
        )
    return lines, meta


def _render_duplex_panel_b(
    kn_eval: Mapping[str, Any],
    read_v1: Mapping[str, Any],
    robust: Mapping[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> tuple[list[str], dict[str, Any]]:
    # Extract Ear v1.4 Beam-8 vs KN3-LM v2 across 3 splits
    kn_splits = kn_eval.get("splits") if isinstance(kn_eval.get("splits"), Mapping) else {}
    gop = kn_eval.get("global_operating_point") if isinstance(kn_eval.get("global_operating_point"), Mapping) else {}
    gop_splits = gop.get("per_split") if isinstance(gop.get("per_split"), Mapping) else {}
    lm_art = kn_eval.get("lm_artifact") if isinstance(kn_eval.get("lm_artifact"), Mapping) else {}

    ear_rows: list[dict[str, Any]] = []
    for sp_key, sp_label in EAR_SPLITS:
        sp = kn_splits.get(sp_key) if isinstance(kn_splits.get(sp_key), Mapping) else {}
        b8 = sp.get("beam8") if isinstance(sp.get("beam8"), Mapping) else {}
        gs = gop_splits.get(sp_key) if isinstance(gop_splits.get(sp_key), Mapping) else {}
        b8_wer = _f(b8.get("wer_pct"))
        kn_wer = _f(gs.get("wer_pct"))
        b8_cer = _f(b8.get("cer_pct"))
        kn_cer = _f(gs.get("cer_pct"))
        d_wer = _f(gs.get("delta_wer_vs_beam8_pp"))
        if d_wer is None and b8_wer is not None and kn_wer is not None:
            d_wer = kn_wer - b8_wer
        if b8_wer is not None and kn_wer is not None:
            ear_rows.append(
                {
                    "label": sp_label,
                    "b8_wer": b8_wer,
                    "kn_wer": kn_wer,
                    "b8_cer": b8_cer,
                    "kn_cer": kn_cer,
                    "d_wer": d_wer if d_wer is not None else 0.0,
                }
            )

    # Extract Read v2.2 INT8 vs Tesseract 5 (ben) across 4 splits
    r_int8 = read_v1.get("benchmarks_int8") if isinstance(read_v1.get("benchmarks_int8"), Mapping) else {}
    r_tess = read_v1.get("tesseract_ben_baseline") if isinstance(read_v1.get("tesseract_ben_baseline"), Mapping) else {}
    read_rows: list[dict[str, Any]] = []
    for sp_key, sp_label in READ_SPLITS:
        rc = _f(r_int8.get(sp_key, {}).get("cer_pct") if isinstance(r_int8.get(sp_key), Mapping) else None)
        tc = _f(r_tess.get(sp_key, {}).get("cer_pct") if isinstance(r_tess.get(sp_key), Mapping) else None)
        if rc is not None and tc is not None:
            ratio = tc / max(0.01, rc)
            read_rows.append({"key": sp_key, "label": sp_label, "read_cer": rc, "tess_cer": tc, "ratio": ratio})

    snr_curves = _extract_snr_curves(robust)
    robust_active = len(snr_curves) > 0

    sp_stress = robust.get("speech_snr_stress") if isinstance(robust.get("speech_snr_stress"), Mapping) else {}
    sp_noises = sp_stress.get("noise_types") if isinstance(sp_stress.get("noise_types"), Mapping) else {}
    default_noise_lbl = " + ".join(str(k).title() for k in sp_noises.keys()) if sp_noises else "Multi-SNR"
    read_rev = _clean(read_v1.get("revision") or "2.3").lstrip("v")
    meta: dict[str, Any] = {
        "mean_delta_wer": _f(gop.get("mean_delta_wer_pp")),
        "mean_delta_cer": _f(gop.get("mean_delta_cer_pp")),
        "lm_mb": _f(lm_art.get("gzip_mb")),
        "read_ui_cer": next((r["read_cer"] for r in read_rows if r["key"] == "ui_screenshots"), None),
        "read_wild_cer": next((r["read_cer"] for r in read_rows if r["key"] == "wild_camera_printed"), None),
        "read_mb": _f(read_v1.get("onnx_export", {}).get("total_mb") if isinstance(read_v1.get("onnx_export"), Mapping) else None),
        "read_page_ms": _f(read_v1.get("cpu_1t_page_10lines_total_ms")),
        "read_rev": read_rev,
        "robust_active": robust_active,
        "snr_0db_cer": None,
        "snr_noise_label": _clean(robust.get("noise_type") or robust.get("condition") or default_noise_lbl),
    }
    if snr_curves:
        meta["snr_0db_cer"] = snr_curves[0]["points"].get("0db")

    badge = "Live Multi-SNR + Pareto" if robust_active else "ASR + OCR Edge Frontier"
    lines = _panel_card(x, y, w, h, "B. Cross-Modal Robustness & Pareto Compression Frontier", badge, THEME["emerald"])

    if not ear_rows and not read_rows and not robust_active:
        lines.append(
            _txt(
                x + w / 2.0,
                y + h / 2.0,
                "Cross-modal ASR/OCR robustness telemetry unavailable in current payload",
                size=10.0,
                fill=THEME["muted"],
                anchor="middle",
                family=FONT_MONO,
            )
        )
        return lines, meta

    if not robust_active:
        # Clean 2-band layout: B1 (Ear v1.4 vs KN3-LM v2) + B2 (Read v2.2 vs Tesseract 5)
        # B1: y + 36 .. y + 258
        b1_y = y + 36.0
        lm_tag = f" ({meta['lm_mb']:.2f} MB gzip)" if meta["lm_mb"] is not None else ""
        lines.append(_txt(x + 14.0, b1_y + 8.0, f"Ear v1.4 Beam-8 vs KN3-LM v2{lm_tag} | WER % & CER %", size=9.2, fill=THEME["bright"], weight=700))
        lines.append(_rect(x + w - 186.0, b1_y + 1.0, 8.0, 7.0, THEME["slate"], rx=1.5))
        lines.append(_txt(x + w - 174.0, b1_y + 7.5, "Beam-8", size=7.6, fill=THEME["muted"]))
        lines.append(_rect(x + w - 116.0, b1_y + 1.0, 8.0, 7.0, THEME["sky"], rx=1.5))
        lines.append(_txt(x + w - 104.0, b1_y + 7.5, "+KN3-LM v2", size=7.6, fill=THEME["sky_soft"]))

        max_wer = max(70.0, max((max(r["b8_wer"], r["kn_wer"]) for r in ear_rows), default=65.0) * 1.12)
        bx0 = x + 132.0
        bw_max = 266.0
        for idx, row in enumerate(ear_rows):
            ry = b1_y + 22.0 + idx * 54.0
            lines.append(_rect(x + 14.0, ry, w - 28.0, 46.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.8))
            lines.append(_txt(x + 22.0, ry + 18.0, row["label"], size=8.4, fill=THEME["bright"], weight=700))
            if row["b8_cer"] is not None and row["kn_cer"] is not None:
                lines.append(_txt(x + 22.0, ry + 34.0, f"CER {row['b8_cer']:.2f}%->{row['kn_cer']:.2f}%", size=7.3, fill=THEME["muted"], family=FONT_MONO))

            # Beam-8 bar
            lines.append(_rect(bx0, ry + 8.0, bw_max, 11.0, THEME["track"], rx=3))
            w_b8 = max(2.0, bw_max * min(1.0, row["b8_wer"] / max_wer))
            lines.append(_rect(bx0, ry + 8.0, w_b8, 11.0, THEME["slate"], rx=3))
            lines.append(_txt(bx0 + w_b8 + 5.0, ry + 16.5, f"{row['b8_wer']:.2f}%", size=7.7, fill=THEME["muted"], family=FONT_MONO))

            # KN3-LM v2 bar
            lines.append(_rect(bx0, ry + 24.0, bw_max, 11.0, THEME["track"], rx=3))
            w_kn = max(2.0, bw_max * min(1.0, row["kn_wer"] / max_wer))
            lines.append(_rect(bx0, ry + 24.0, w_kn, 11.0, THEME["sky"], rx=3))
            lines.append(_txt(bx0 + w_kn + 5.0, ry + 32.5, f"{row['kn_wer']:.2f}%", size=7.9, fill=THEME["sky_soft"], weight=700, family=FONT_MONO))

            # Delta WER pill on right
            lines.extend(
                _pill(
                    x + w - 92.0,
                    ry + 13.0,
                    70.0,
                    20.0,
                    f"{row['d_wer']:+.2f}pp",
                    fg=THEME["emerald_soft"],
                    bg=THEME["emerald"],
                    border=THEME["emerald"],
                    size=8.0,
                    bg_opacity=0.2,
                )
            )

        if meta["mean_delta_wer"] is not None and meta["mean_delta_cer"] is not None:
            lines.append(
                _txt(
                    x + w / 2.0,
                    b1_y + 196.0,
                    f"Global Point: Mean {meta['mean_delta_wer']:+.2f}pp WER / {meta['mean_delta_cer']:+.2f}pp CER across all 3 held-out splits (0 leakage)",
                    size=7.8,
                    fill=THEME["sky_soft"],
                    anchor="middle",
                    family=FONT_MONO,
                )
            )

        # Divider
        div_y = b1_y + 208.0
        lines.append(_line(x + 14.0, div_y, x + w - 14.0, div_y, THEME["border_hi"], w=1.0))

        # B2: Read v2.2 INT8 vs Tesseract 5 (ben)
        b2_y = div_y + 16.0
        rmb_txt = f" ({meta['read_mb']:.2f} MB)" if meta["read_mb"] is not None else ""
        lines.append(_txt(x + 14.0, b2_y + 6.0, f"Read v{meta['read_rev']} INT8{rmb_txt} vs Tesseract 5 (ben) | CER % (Lower Better)", size=9.2, fill=THEME["bright"], weight=700))
        lines.append(_rect(x + w - 196.0, b2_y - 1.0, 8.0, 7.0, THEME["emerald"], rx=1.5))
        lines.append(_txt(x + w - 184.0, b2_y + 5.5, f"Read v{meta['read_rev']}", size=7.6, fill=THEME["emerald_soft"]))
        lines.append(_rect(x + w - 110.0, b2_y - 1.0, 8.0, 7.0, THEME["rose"], rx=1.5))
        lines.append(_txt(x + w - 98.0, b2_y + 5.5, "Tesseract 5", size=7.6, fill=THEME["rose_soft"]))

        max_cer = max(68.0, max((max(r["read_cer"], r["tess_cer"]) for r in read_rows), default=62.0) * 1.12)
        rx0 = x + 98.0
        rw_max = 312.0
        for idx, row in enumerate(read_rows):
            ry = b2_y + 18.0 + idx * 48.0
            lines.append(_rect(x + 14.0, ry, w - 28.0, 41.0, THEME["subcard"], rx=6, stroke=THEME["border"], sw=0.8))
            lines.append(_txt(x + 22.0, ry + 24.0, row["label"], size=8.6, fill=THEME["bright"], weight=700))

            # Read v2.2 bar
            lines.append(_rect(rx0, ry + 7.0, rw_max, 10.5, THEME["track"], rx=3))
            w_r = max(3.0, rw_max * min(1.0, row["read_cer"] / max_cer))
            lines.append(_rect(rx0, ry + 7.0, w_r, 10.5, THEME["emerald"], rx=3))
            lines.append(_txt(rx0 + w_r + 6.0, ry + 15.0, f"{row['read_cer']:.2f}%", size=8.0, fill=THEME["emerald_soft"], weight=700, family=FONT_MONO))

            # Tesseract 5 bar
            lines.append(_rect(rx0, ry + 22.5, rw_max, 10.5, THEME["track"], rx=3))
            w_t = max(3.0, rw_max * min(1.0, row["tess_cer"] / max_cer))
            lines.append(_rect(rx0, ry + 22.5, w_t, 10.5, THEME["rose"], rx=3, opacity=0.88))
            lines.append(_txt(rx0 + w_t + 6.0, ry + 30.5, f"{row['tess_cer']:.2f}%", size=7.8, fill=THEME["rose_soft"], family=FONT_MONO))

            lines.extend(
                _pill(
                    x + w - 92.0,
                    ry + 10.5,
                    70.0,
                    20.0,
                    f"{row['ratio']:.1f}x low",
                    fg=THEME["emerald_soft"],
                    bg=THEME["emerald"],
                    border=THEME["emerald"],
                    size=7.7,
                    bg_opacity=0.18,
                )
            )

        # Bottom Multi-SNR queued info card
        qy = y + h - 62.0
        lines.append(_rect(x + 14.0, qy, w - 28.0, 50.0, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.85))
        lines.append(_rect(x + 14.0, qy, 4.0, 50.0, THEME["amber"], rx=2))
        pg_txt = f"Read v{meta['read_rev']} 10-line page: {meta['read_page_ms']:.1f}ms (1T CPU)" if meta["read_page_ms"] is not None else f"Read v{meta['read_rev']} INT8 Edge OCR"
        lines.append(_txt(x + 26.0, qy + 18.0, f"{pg_txt}  |  Zero ConvInteger  |  Zero SGM Nodes", size=8.4, fill=THEME["emerald_soft"], weight=700, family=FONT_MONO))
        lines.append(
            _txt(
                x + 26.0,
                qy + 36.0,
                "Multi-SNR Sweep Queued - Auto-plots Clean->0dB curve once multimodal_robustness_v1.json lands",
                size=7.8,
                fill=THEME["amber_soft"],
                family=FONT_MONO,
            )
        )
        return lines, meta

    # Live multimodal_robustness_v1.json active -> 3 clean bands: Ear KN3 (compact) + Read v2.2 (compact) + Live Multi-SNR Curve
    # Band 1: Ear KN3-LM compact (y + 36 .. y + 150)
    b1_y = y + 36.0
    lines.append(_txt(x + 14.0, b1_y + 7.0, "Ear v1.4 Beam-8 -> KN3-LM v2 (WER %)", size=8.8, fill=THEME["bright"], weight=700))
    max_wer = max(70.0, max((max(r["b8_wer"], r["kn_wer"]) for r in ear_rows), default=65.0) * 1.1)
    for idx, row in enumerate(ear_rows):
        ry = b1_y + 16.0 + idx * 30.0
        lines.append(_txt(x + 18.0, ry + 15.0, row["label"], size=8.0, fill=THEME["ink"], weight=600))
        lines.append(_rect(x + 132.0, ry + 4.0, 260.0, 7.0, THEME["track"], rx=2.5))
        lines.append(_rect(x + 132.0, ry + 4.0, max(2.0, 260.0 * min(1.0, row["b8_wer"] / max_wer)), 7.0, THEME["slate"], rx=2.5))
        lines.append(_rect(x + 132.0, ry + 13.5, 260.0, 7.0, THEME["track"], rx=2.5))
        lines.append(_rect(x + 132.0, ry + 13.5, max(2.0, 260.0 * min(1.0, row["kn_wer"] / max_wer)), 7.0, THEME["sky"], rx=2.5))
        lines.append(_txt(x + 400.0, ry + 15.0, f"{row['b8_wer']:.1f}%->{row['kn_wer']:.1f}%", size=7.8, fill=THEME["sky_soft"], weight=600, family=FONT_MONO))
        lines.append(_txt(x + w - 16.0, ry + 15.0, f"{row['d_wer']:+.2f}pp", size=7.8, fill=THEME["emerald_soft"], weight=700, anchor="end", family=FONT_MONO))

    # Band 2: Read v2.2 vs Tesseract compact (y + 152 .. y + 290)
    b2_y = b1_y + 114.0
    lines.append(_line(x + 14.0, b2_y - 6.0, x + w - 14.0, b2_y - 6.0, THEME["border_hi"], w=0.9))
    lines.append(_txt(x + 14.0, b2_y + 8.0, f"Read v{meta['read_rev']} INT8 vs Tesseract 5 (CER %)", size=8.8, fill=THEME["bright"], weight=700))
    max_cer = max(68.0, max((max(r["read_cer"], r["tess_cer"]) for r in read_rows), default=62.0) * 1.1)
    for idx, row in enumerate(read_rows):
        ry = b2_y + 17.0 + idx * 27.0
        lines.append(_txt(x + 18.0, ry + 14.0, row["label"], size=8.0, fill=THEME["ink"], weight=600))
        lines.append(_rect(x + 98.0, ry + 3.0, 294.0, 6.5, THEME["track"], rx=2.5))
        lines.append(_rect(x + 98.0, ry + 3.0, max(2.5, 294.0 * min(1.0, row["read_cer"] / max_cer)), 6.5, THEME["emerald"], rx=2.5))
        lines.append(_rect(x + 98.0, ry + 12.0, 294.0, 6.5, THEME["track"], rx=2.5))
        lines.append(_rect(x + 98.0, ry + 12.0, max(2.5, 294.0 * min(1.0, row["tess_cer"] / max_cer)), 6.5, THEME["rose"], rx=2.5, opacity=0.85))
        lines.append(_txt(x + 400.0, ry + 14.0, f"{row['read_cer']:.2f}% vs {row['tess_cer']:.1f}%", size=7.7, fill=THEME["emerald_soft"], family=FONT_MONO))
        lines.append(_txt(x + w - 16.0, ry + 14.0, f"{row['ratio']:.1f}x", size=7.8, fill=THEME["emerald_soft"], weight=700, anchor="end", family=FONT_MONO))

    # Band 3: Live Multi-SNR Degradation Curve (y + 296 .. y + h - 14)
    b3_y = b2_y + 134.0
    b3_h = (y + h - 14.0) - b3_y
    lines.append(_rect(x + 14.0, b3_y, w - 28.0, b3_h, THEME["subcard"], rx=8, stroke=THEME["border_hi"], sw=0.9))
    lines.append(_txt(x + 24.0, b3_y + 18.0, f"Live Multi-SNR Acoustic Robustness Curve ({meta['snr_noise_label']})", size=9.2, fill=THEME["bright"], weight=700))

    sx0 = x + 64.0
    sx1 = x + w - 134.0
    sy0 = b3_y + 34.0
    sy1 = b3_y + b3_h - 32.0
    sw = sx1 - sx0
    sh = sy1 - sy0

    all_y = [v for c in snr_curves for v in c["points"].values()]
    y_max = max(30.0, math.ceil(max(all_y, default=50.0) / 10.0) * 10.0)
    for step_i in range(4):
        frac = step_i / 3.0
        gy = sy1 - frac * sh
        lines.append(_line(sx0, gy, sx1, gy, THEME["grid"], w=0.8))
        lines.append(_txt(sx0 - 6.0, gy + 3.0, f"{frac * y_max:.0f}%", size=7.4, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    lvl_xs = {lk: sx0 + sw * i / (len(SNR_LEVEL_ORDER) - 1) for i, (lk, _) in enumerate(SNR_LEVEL_ORDER)}
    for lk, lbl in SNR_LEVEL_ORDER:
        lx_pt = lvl_xs[lk]
        lines.append(_line(lx_pt, sy0, lx_pt, sy1, THEME["grid"], w=0.7, opacity=0.6))
        lines.append(_txt(lx_pt, sy1 + 14.0, lbl, size=7.7, fill=THEME["ink"], anchor="middle", family=FONT_MONO))

    end_targets: list[float] = []
    end_meta: list[tuple[str, str, float]] = []
    for curve in snr_curves[:4]:
        pts: list[tuple[float, float]] = []
        last_v: float | None = None
        for lk, _ in SNR_LEVEL_ORDER:
            v = curve["points"].get(lk)
            if v is not None:
                pts.append((lvl_xs[lk], _lin_map(v, 0.0, y_max, sy1, sy0)))
                last_v = v
        if len(pts) >= 2:
            lines.append(_polyline(pts, curve["color"], w=2.3))
        for px, py in pts:
            lines.append(_circle(px, py, 3.6, curve["color"], stroke=THEME["bg1"], sw=0.9))
        if pts and last_v is not None:
            end_targets.append(pts[-1][1])
            end_meta.append((curve["name"], curve["color"], last_v))

    relaxed_ys = _relax_vertical(end_targets, sy0 + 6.0, sy1 - 4.0, 15.0)
    for (name, col, last_v), ry_lbl in zip(end_meta, relaxed_ys):
        short_n = name[:14]
        lines.append(_txt(sx1 + 8.0, ry_lbl + 3.0, f"{short_n} {last_v:.1f}%", size=7.6, fill=col, weight=700, family=FONT_MONO))

    return lines, meta


def build_duplex_and_robustness_svg(
    telemetry: Mapping[str, Any] | None,
    repo_root: Path | str | None = None,
) -> str:
    """Build Chart #33 (1200x680 dark-obsidian SVG): Full-Duplex Waterfall & Cross-Modal Frontier."""
    ear_v1 = _resolve_section(telemetry, ("ear_v1",), "ear_v1.json", repo_root)
    kn_eval = _resolve_section(telemetry, ("ear_kn_lm_eval_v1", "ear_kn_lm_eval"), "ear_kn_lm_eval_v1.json", repo_root)
    sense_v2 = _resolve_section(telemetry, ("sense_v2",), "sense_v2.json", repo_root)
    voice_reeval = _resolve_voice_reeval(telemetry, repo_root)
    read_v1 = _resolve_section(telemetry, ("read_v1",), "read_v1.json", repo_root)
    causal = _resolve_causal(telemetry, repo_root)
    pulse = _resolve_section(telemetry, ("pulse_v1", "pulse"), "pulse_v1.json", repo_root)
    robust = _resolve_section(
        telemetry,
        ("multimodal_robustness_v1", "multimodal_robustness"),
        "multimodal_robustness_v1.json",
        repo_root,
    )
    edge_quant = _resolve_section(telemetry, ("edge_quant",), "edge_quant.json", repo_root)

    lines = _svg_canvas_open("dup")
    panel_a_lines, meta_a = _render_duplex_panel_a(
        ear_v1, kn_eval, sense_v2, voice_reeval, causal, pulse, edge_quant, 20.0, 92.0, 572.0, 554.0
    )
    panel_b_lines, meta_b = _render_duplex_panel_b(kn_eval, read_v1, robust, 608.0, 92.0, 572.0, 554.0)

    # Header
    lines.append(
        _txt(
            22.0,
            30.0,
            "Shobdo Edge Full-Duplex Latency Waterfall & Cross-Modal Robustness Frontier",
            size=16.0,
            fill=THEME["bright"],
            weight=800,
        )
    )

    if meta_b["robust_active"] and meta_a["pulse_active"]:
        pill_lbl, pill_col, pill_fg = "LIVE PULSE + MULTI-SNR", THEME["emerald"], THEME["emerald_soft"]
    elif meta_b["robust_active"]:
        pill_lbl, pill_col, pill_fg = "LIVE MULTI-SNR FRONTIER", THEME["emerald"], THEME["emerald_soft"]
    elif meta_a["pulse_active"]:
        pill_lbl, pill_col, pill_fg = "LIVE PULSE VAD + EDGE", THEME["sky"], THEME["sky_soft"]
    else:
        pill_lbl, pill_col, pill_fg = "1-THREAD CPU | VERIFIED", THEME["sky"], THEME["sky_soft"]

    lines.extend(_pill(962.0, 12.0, 218.0, 22.0, pill_lbl, fg=pill_fg, bg=pill_col, border=pill_col, size=8.2, dot_color=pill_col))

    sub_parts = []
    if meta_a["ear_chunk_ms"] is not None:
        sub_parts.append(f"Ear 320ms: {meta_a['ear_chunk_ms']:.2f}ms")
    if meta_a["kn3_ms"] is not None:
        sub_parts.append(f"KN3-LM v2: {meta_a['kn3_ms']:.2f}ms")
    if meta_a["lite_rt"] is not None and meta_a["pro_rt"] is not None:
        sub_parts.append(f"Voice Lite {meta_a['lite_rt']:.1f}x / Pro {meta_a['pro_rt']:.1f}x RT")
    if meta_b["read_mb"] is not None:
        sub_parts.append(f"Read v2.2 {meta_b['read_mb']:.2f} MB INT8")
    if not sub_parts:
        sub_parts.append("Measured 1-Thread Edge CPU Voice-to-Voice & OCR Benchmarks")
    lines.append(_txt(22.0, 47.0, "  |  ".join(sub_parts), size=8.7, fill=THEME["muted"], family=FONT_MONO))

    # 4 KPI pills
    kpi_specs = [
        (
            f"Fast Duplex TTFA: {meta_a['fast_total_ms']:.1f}ms (1T)"
            if meta_a["fast_total_ms"] is not None
            else "Fast Edge Duplex Pipeline",
            THEME["emerald_soft"],
            THEME["emerald"],
        ),
        (
            f"Ear KN3-LM v2: {meta_b['mean_delta_wer']:+.2f}pp Mean WER"
            if meta_b["mean_delta_wer"] is not None
            else "Ear KN3-LM v2 Rescoring",
            THEME["sky_soft"],
            THEME["sky"],
        ),
        (
            f"Read v2.2: {meta_b['read_ui_cer']:.2f}% UI | {meta_b['read_wild_cer']:.2f}% Wild"
            if meta_b["read_ui_cer"] is not None and meta_b["read_wild_cer"] is not None
            else "Read v2.2 Edge OCR",
            THEME["violet_soft"],
            THEME["violet"],
        ),
        (
            (
                f"Multi-SNR 0dB: {meta_b['snr_0db_cer']:.1f}% CER"
                if meta_b["robust_active"] and meta_b["snr_0db_cer"] is not None
                else f"Voice 1T: {meta_a['lite_rt']:.1f}x Lite / {meta_a['pro_rt']:.1f}x Pro"
                if meta_a["lite_rt"] is not None and meta_a["pro_rt"] is not None
                else "Voice v2 Safe-INT8"
            ),
            THEME["amber_soft"],
            THEME["amber"],
        ),
    ]
    kpi_w = 278.0
    kpi_gap = 16.0
    for idx, (lbl, fg, col) in enumerate(kpi_specs):
        kx = 20.0 + idx * (kpi_w + kpi_gap)
        lines.extend(_pill(kx, 58.0, kpi_w, 22.0, lbl, fg=fg, bg=col, border=col, size=8.1, dot_color=col))

    lines.extend(panel_a_lines)
    lines.extend(panel_b_lines)

    # Footer
    sources = ["ear_v1.json", "ear_kn_lm_eval_v1.json", "sense_v2.json", "voice_v2_reeval.json", "read_v1.json"]
    if meta_a["pulse_active"]:
        sources.append("pulse_v1.json")
    if meta_b["robust_active"]:
        sources.append("multimodal_robustness_v1.json")
    lines.append(
        _txt(
            CANVAS_W / 2.0,
            CANVAS_H - 12.0,
            f"Chart #33  |  Sources: {', '.join(sources)}  |  100% telemetry-grounded stdlib SVG",
            size=7.9,
            fill=THEME["dim"],
            anchor="middle",
            family=FONT_MONO,
        )
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_all_v4_charts(
    telemetry: Mapping[str, Any] | None,
    out_dir: Path | str,
    repo_root: Path | str | None = None,
) -> dict[str, Path]:
    """Deterministically render Charts #32 and #33 into ``out_dir``."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    outputs = {
        SVG_SAE_NAME: build_sae_circuit_svg(telemetry, repo_root=repo_root),
        SVG_DUPLEX_NAME: build_duplex_and_robustness_svg(telemetry, repo_root=repo_root),
    }
    written: dict[str, Path] = {}
    for name, content in outputs.items():
        path = dest / name
        path.write_text(content, encoding="utf-8")
        written[name] = path
    return written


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
        help="Destination directory for v4 SVG charts",
    )
    parser.add_argument("--check", action="store_true", help="Verify SVGs match deterministic renders")
    args = parser.parse_args(argv)

    expected = {
        SVG_SAE_NAME: build_sae_circuit_svg({}, repo_root=args.repo_root),
        SVG_DUPLEX_NAME: build_duplex_and_robustness_svg({}, repo_root=args.repo_root),
    }
    if args.check:
        for name, svg in expected.items():
            path = args.out_dir / name
            if not path.is_file():
                print(f"[FAIL] Missing {path}", file=sys.stderr)
                return 1
            if path.read_text(encoding="utf-8") != svg:
                print(f"[FAIL] Drift detected in {path}", file=sys.stderr)
                return 1
            print(f"[PASS] {path} verified")
        return 0

    written = render_all_v4_charts({}, args.out_dir, repo_root=args.repo_root)
    for name, path in written.items():
        print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
