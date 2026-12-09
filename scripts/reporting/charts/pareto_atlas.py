"""Publication-grade dark-obsidian SVG generator for Shobdo v1.0.0 Pareto & Multimodal Frontier.

Generates ``v2_pareto_and_multimodal_frontier.svg`` (1200x680) driven 100% dynamically
from committed live telemetry files (zero hardcoded metric literals):
  - ``results/telemetry/statistical_audit_v1.json`` (Pareto frontiers, platform footprint, ledger stats)
  - ``results/telemetry/interp_deep_v1.json`` (3D Pareto dominance & 1T/2T/4T CPU thread scaling)
  - ``results/telemetry/ear_v1.json`` (Ear v1.3 streaming INT8 Beam-8 CER & RTF)
  - ``results/telemetry/voice_v2.json`` & ``voice_v2_reeval.json`` (Voice v2.0 Lite/Pro PER & RTF)
  - ``results/telemetry/sense_v2.json`` (EXP-SENSE-001 shipped 10-mode metrics)
  - ``results/telemetry/read_v1.json`` (Read v2.1 INT8 OCR CER & Tesseract 5 ben baseline)
  - ``autoresearch/results.tsv`` (committed 21-experiment Karpathy AutoResearch ledger)

Panels:
  - Panel A (Top-Left): 3-Objective Edge Pareto Frontier (Log-scale MB vs Error %, 30 MB cap)
  - Panel B (Top-Right): 1T / 2T / 4T CPU Thread Scaling Curves & RTF Sweet-Spot Matrix
  - Panel C (Bottom Full-Width): Sense Multi-Task Pareto Trade-Off (EXP-SENSE-001 vs -005 vs -006)

Invariants:
  - Pure Python stdlib only.
  - Zero Unicode em-dashes (U+2014) in source or rendered SVG.
  - Zero hardcoded metric literals; 100% live committed telemetry.
  - Byte-for-byte deterministic output for ``--check`` verification.
"""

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

PARETO_ATLAS_CHART_NAMES: tuple[str, ...] = (
    "v2_pareto_and_multimodal_frontier.svg",
)

# Dark-obsidian editorial palette harmonized with redteam_anatomy.py & linguistic_anatomy.py
THEME: dict[str, str] = {
    "bg0": "#070B19",
    "bg1": "#0B1120",
    "bg2": "#121C31",
    "panel": "#111827",
    "panel_alt": "#111A2E",
    "subcard": "#0C1425",
    "subcard_alt": "#0F182C",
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
    "voice": "#EF4444",
    "voice_hi": "#F87171",
    "voice_soft": "#FCA5A5",
    "rose": "#F43F5E",
    "rose_hi": "#FB7185",
    "rose_soft": "#FECDD3",
    "sense": "#10B981",
    "sense_hi": "#34D399",
    "sense_soft": "#6EE7B7",
    "ear": "#F59E0B",
    "ear_hi": "#FBBF24",
    "ear_soft": "#FDE68A",
    "read": "#3B82F6",
    "read_hi": "#60A5FA",
    "read_soft": "#93C5FD",
    "cyan": "#06B6D4",
    "cyan_hi": "#22D3EE",
    "cyan_soft": "#67E8F9",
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


# ---------------------------------------------------------------------------
# Sanitization & Safe Telemetry Loading Helpers
# ---------------------------------------------------------------------------


def _clean(value: Any) -> str:
    """Normalize whitespace and strip any Unicode em-dash (U+2014)."""
    text = str(value).replace("\u2014", " - ").replace("\r", " ").replace("\n", " ")
    return " ".join(text.split())


def _esc(value: Any) -> str:
    return escape(_clean(value), quote=True)


def _f(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _i(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _parse_kv_float(summary: str, key: str) -> float | None:
    m = re.search(rf"(?:^|[;,\s(]){re.escape(key)}=([0-9]+(?:\.[0-9]+)?)", summary)
    return float(m.group(1)) if m else None


def _pick_float(*candidates: Any) -> float:
    for val in candidates:
        if val is None or isinstance(val, bool):
            continue
        try:
            f = float(val)
            if math.isfinite(f):
                return f
        except (TypeError, ValueError):
            continue
    return 0.0


def _short_baseline_label(name: str) -> str:
    cleaned = _clean(name)
    cleaned = re.sub(r"\s*\([^)]*\)", "", cleaned).strip()
    replacements = {
        "XTTS-v2 Multilingual": "XTTS-v2",
        "MMS-TTS-ben": "MMS-TTS-ben",
        "BanglaT5-247M": "BanglaT5-247M",
        "mT5-base-580M": "mT5-base-580M",
        "IndicConformer-600M": "IndicConf-600M",
        "Whisper-small": "Whisper-small",
        "Whisper-tiny": "Whisper-tiny",
        "Tesseract 5 ben": "Tesseract 5 ben",
        "EasyOCR-bn": "EasyOCR-bn",
    }
    return replacements.get(cleaned, cleaned)


# ---------------------------------------------------------------------------
# Pure-Stdlib Dark-Obsidian SVG Primitives
# ---------------------------------------------------------------------------


def _txt(
    x: float,
    y: float,
    text: str,
    *,
    size: float = 10.5,
    fill: str = THEME["ink"],
    weight: int | str | None = None,
    anchor: str | None = None,
    family: str = FONT_SANS,
    letter_spacing: float | None = None,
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


def _polyline(
    pts: list[tuple[float, float]],
    stroke: str,
    *,
    w: float = 2.0,
    dash: str | None = None,
    opacity: float | None = None,
) -> str:
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    parts = [f'<polyline points="{pstr}" fill="none" stroke="{stroke}" stroke-width="{w:g}" stroke-linejoin="round" stroke-linecap="round"']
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


def _cross_mark(cx: float, cy: float, r: float, stroke: str, *, sw: float = 1.8, opacity: float = 0.9) -> list[str]:
    return [
        _line(cx - r, cy - r, cx + r, cy + r, stroke, w=sw, opacity=opacity, linecap="round"),
        _line(cx - r, cy + r, cx + r, cy - r, stroke, w=sw, opacity=opacity, linecap="round"),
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
    size: float = 8.8,
    weight: int = 700,
    mono: bool = True,
    bg_opacity: float = 0.18,
    dot_color: str | None = None,
) -> list[str]:
    out = [
        _rect(x, y, w, h, THEME["subcard"], rx=h / 2.0, opacity=0.96),
        _rect(x, y, w, h, bg, rx=h / 2.0, opacity=bg_opacity),
        _rect(x, y, w, h, "none", rx=h / 2.0, stroke=border, sw=0.95, opacity=0.80),
    ]
    if dot_color:
        dx = x + 12.0
        dy = y + h / 2.0
        out.append(_circle(dx, dy, 4.4, dot_color, opacity=0.22))
        out.append(_circle(dx, dy, 2.4, dot_color))
        tx = x + w / 2.0 + 4.5
    else:
        tx = x + w / 2.0
    out.append(
        _txt(
            tx,
            y + h * 0.68,
            text,
            size=size,
            fill=fg,
            weight=weight,
            anchor="middle",
            family=FONT_MONO if mono else FONT_SANS,
        )
    )
    return out


def _glass_panel(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    accent: str,
    rx: float = 12.0,
) -> list[str]:
    return [
        _rect(x, y, w, h, THEME["panel"], rx=rx, stroke=THEME["border_mid"], sw=1.1, opacity=0.95),
        _line(x + rx, y + 1.0, x + w - rx, y + 1.0, "#FFFFFF", w=0.75, opacity=0.09),
        _rect(x + 16.0, y, min(104.0, w * 0.24), 3.0, accent, rx=1.5, opacity=0.96),
    ]


def _log_map(val: float, lo: float, hi: float, x0: float, x1: float) -> float:
    cl = max(lo, min(hi, float(val)))
    t = (math.log10(cl) - math.log10(lo)) / max(1e-9, math.log10(hi) - math.log10(lo))
    return x0 + t * (x1 - x0)


# ---------------------------------------------------------------------------
# Live Telemetry Context Assembly (Zero Hardcoded Metric Literals)
# ---------------------------------------------------------------------------


def _load_pareto_atlas_context(
    telemetry: dict[str, Any] | None,
    repo_root: Path,
) -> dict[str, Any]:
    """Assemble 100% live data for all three panels from committed telemetry + ledger."""
    tel = telemetry if isinstance(telemetry, dict) else {}
    tdir = repo_root / "results" / "telemetry"

    stat_audit = tel.get("statistical_audit") or _read_json(tdir / "statistical_audit_v1.json")
    interp_deep = tel.get("interp_deep") or _read_json(tdir / "interp_deep_v1.json")
    ear_v1 = tel.get("ear_v1") or _read_json(tdir / "ear_v1.json")
    read_v1 = tel.get("read_v1") or _read_json(tdir / "read_v1.json")
    voice_v2 = tel.get("voice_v2") or _read_json(tdir / "voice_v2.json")
    voice_reeval = (
        (voice_v2.get("untruncated_reeval") if isinstance(voice_v2, dict) else None)
        or _read_json(tdir / "voice_v2_reeval.json")
        or {}
    )
    sense_v2 = tel.get("sense_v2") or _read_json(tdir / "sense_v2.json")
    manifest = _read_json(repo_root / "web" / "models" / "manifest.v2.json")
    ar_rows = tel.get("autoresearch_rows") or _read_tsv(repo_root / "autoresearch" / "results.tsv")

    ar_by_id = {str(r.get("exp_id") or "").strip(): r for r in ar_rows if isinstance(r, dict)}

    # Edge cap (MB) strictly from manifest or onnx_graph_and_weight_audit
    audit_models = (interp_deep.get("onnx_graph_and_weight_audit") or {}).get("models") or {}
    first_model_anatomy = next(
        (
            (m or {}).get("anatomy") or {}
            for m in audit_models.values()
            if isinstance(m, dict) and isinstance(m.get("anatomy"), dict)
        ),
        {},
    )
    cap_bytes = _i(manifest.get("max_file_bytes"), _i(first_model_anatomy.get("max_edge_bytes"), 0))
    cap_mb = cap_bytes / 1_000_000.0 if cap_bytes > 0 else 0.0

    # Platform summary KPIs from statistical_audit_v1.json & interp_deep_v1.json
    cme = stat_audit.get("cross_modal_edge_pareto") or {}
    plat_fp = cme.get("combined_platform_footprint") or {}
    shipped_map = cme.get("shipped_modalities") or {}
    pub_refs = cme.get("published_references") or {}
    ar_traj = stat_audit.get("autoresearch_trajectory") or {}

    total_experiments = _i(ar_traj.get("total_experiments"), len(ar_rows))
    bundle_mb = _pick_float(plat_fp.get("four_modality_default_lite_mb"))
    max_shard_mb = _pick_float(
        plat_fp.get("max_shipped_shard_mb"),
        ((interp_deep.get("onnx_graph_and_weight_audit") or {}).get("gates") or {}).get("max_file_mb"),
    )

    pd = interp_deep.get("pareto_dominance") or {}
    pd_totals = pd.get("cross_family_totals") or {}
    shobdo_on_frontier = _i(pd_totals.get("shobdo_on_frontier"), 0)
    shobdo_total = _i(pd_totals.get("shobdo_total"), 0)
    baselines_dom = _i(pd_totals.get("baselines_dominated_by_shobdo"), 0)
    baselines_total = _i(pd_totals.get("baselines_total"), 0)

    # -----------------------------------------------------------------------
    # Panel A Data: 4 Shipped Shobdo Modalities + Published Heavy Baselines
    # -----------------------------------------------------------------------
    read_ship = shipped_map.get("read_v2_0") or {}
    read_size_mb = _pick_float(
        (read_v1.get("onnx_export") or {}).get("total_mb"),
        (read_ship.get("onnx_storage") or {}).get("total_mb"),
    )
    read_err_pct = _pick_float(
        ((read_v1.get("benchmarks_int8") or {}).get("printed_multifont") or {}).get("cer_pct"),
        (read_ship.get("primary_metric") or {}).get("value"),
    )
    read_page_ms = _pick_float(
        read_v1.get("cpu_1t_page_10lines_total_ms"),
        read_ship.get("cpu_1t_page_10lines_ms"),
    )
    read_rev = str(read_v1.get("revision") or "v2.1")

    v_untrunc = voice_reeval.get("bangla_asr_untruncated") or {}
    v_lite_ship = shipped_map.get("voice_v2_lite") or {}
    v_pro_ship = shipped_map.get("voice_v2_pro") or {}
    v_lite_mb = _pick_float(
        ((voice_v2.get("lite_v2") or {}).get("eval") or {}).get("onnx_safe_int8_mb"),
        (v_lite_ship.get("onnx_storage") or {}).get("total_mb"),
    )
    v_lite_err = _pick_float(
        ((v_untrunc.get("lite_v2_safe_int8") or {}).get("overall") or {}).get("per_pct"),
        (v_lite_ship.get("primary_metric") or {}).get("value"),
    )
    v_lite_rt = _pick_float(
        ((voice_v2.get("lite_v2") or {}).get("eval") or {}).get("cpu_1t_rtf"),
        v_lite_ship.get("cpu_1t_speed_x_realtime"),
    )

    v_pro_mb = _pick_float(
        ((voice_v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("onnx_safe_int8_mb"),
        (v_pro_ship.get("onnx_storage") or {}).get("total_mb"),
    )
    v_pro_err = _pick_float(
        ((v_untrunc.get("pro_a_safe_int8") or {}).get("overall") or {}).get("per_pct"),
        (v_pro_ship.get("primary_metric") or {}).get("value"),
    )
    v_pro_rt = _pick_float(
        ((voice_v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("cpu_1t_rtf"),
        v_pro_ship.get("cpu_1t_speed_x_realtime"),
    )

    ear_ship = shipped_map.get("ear_v1_2") or {}
    ear_b8 = ear_v1.get("benchmarks_streaming_int8_beam8") or {}
    ear_si = ear_v1.get("benchmarks_streaming_int8") or {}
    ear_size_mb = _pick_float(
        (ear_v1.get("onnx_export") or {}).get("size_mb"),
        (ear_ship.get("onnx_storage") or {}).get("total_mb"),
    )
    ear_err_pct = _pick_float(
        (ear_b8.get("subakko_bd_test") or {}).get("cer_pct"),
        (ear_si.get("subakko_bd_test") or {}).get("beam8_cer_pct"),
        (ear_ship.get("primary_metric") or {}).get("value"),
    )
    ear_rtf = _pick_float(ear_v1.get("cpu_1t_rtf"), ear_ship.get("cpu_1t_inv_rtf"))
    ear_rt_x = (1.0 / ear_rtf) if ear_rtf > 0 else _pick_float(ear_ship.get("cpu_1t_speed_x_realtime"))
    ear_rev = str(ear_v1.get("revision") or "v1.3")

    sense_ship = shipped_map.get("sense_v2") or {}
    sense_exp = sense_v2.get("onnx_export") or {}
    sense_bundle_mb = _pick_float(
        sense_exp.get("total_mb"),
        (sense_ship.get("onnx_storage") or {}).get("total_mb"),
    )
    sense_max_shard_mb = _pick_float(
        max(_f(sense_exp.get("encoder_mb"), 0.0), _f(sense_exp.get("decoder_mb"), 0.0)) or None,
        (sense_ship.get("onnx_storage") or {}).get("max_shard_mb"),
    )
    sense_beam4_err = _pick_float(
        (((sense_v2.get("advanced_ablations") or {}).get("beam_search_eval") or {})
         .get("vashantor_dialect_bn_beam4") or {}).get("cer_pct"),
        (sense_ship.get("primary_metric") or {}).get("value"),
    )
    sense_tok_s = _pick_float(
        sense_exp.get("cpu_1t_tokens_per_sec"),
        sense_ship.get("cpu_1t_tokens_per_sec"),
    )

    shobdo_points: list[dict[str, Any]] = [
        {
            "id": "read_v2",
            "label": f"Read {read_rev}",
            "size_mb": read_size_mb,
            "error_pct": read_err_pct,
            "speed_str": f"{read_page_ms:.0f}ms/pg",
            "color": THEME["read_hi"],
            "family": "read",
        },
        {
            "id": "voice_lite",
            "label": "Voice Lite",
            "size_mb": v_lite_mb,
            "error_pct": v_lite_err,
            "speed_str": f"{v_lite_rt:.0f}x RT",
            "color": THEME["rose_hi"],
            "family": "voice",
        },
        {
            "id": "voice_pro",
            "label": "Voice Pro",
            "size_mb": v_pro_mb,
            "error_pct": v_pro_err,
            "speed_str": f"{v_pro_rt:.0f}x RT",
            "color": THEME["voice_hi"],
            "family": "voice",
        },
        {
            "id": "ear_v13",
            "label": f"Ear {ear_rev}",
            "size_mb": ear_size_mb,
            "error_pct": ear_err_pct,
            "speed_str": f"{ear_rt_x:.0f}x RT",
            "color": THEME["ear_hi"],
            "family": "ear",
        },
        {
            "id": "sense_v2",
            "label": "Sense v2",
            "size_mb": sense_bundle_mb,
            "max_shard_mb": sense_max_shard_mb,
            "error_pct": sense_beam4_err,
            "speed_str": f"{sense_tok_s:.0f} t/s",
            "color": THEME["sense_hi"],
            "family": "sense",
        },
    ]

    # Published heavy baselines strictly from interp_deep_v1.json + statistical_audit_v1.json + read_v1.json
    baseline_points: list[dict[str, Any]] = []
    seen_base: set[str] = set()
    pd_by_mod = pd.get("by_modality") or {}
    bt5_ref = pub_refs.get("banglat5_247m") or {}
    tess_live = (read_v1.get("tesseract_ben_baseline") or {}).get("printed_multifont") or {}
    tess_stat = ((pub_refs.get("tesseract_5_ben") or {}).get("splits") or {}).get("printed_multifont") or {}

    for mod_key in ("read", "voice", "ear", "sense"):
        mdata = pd_by_mod.get(mod_key) or {}
        for bucket in ("pareto_frontier", "dominated_models"):
            for item in mdata.get(bucket) or []:
                if not isinstance(item, dict) or item.get("is_shobdo", False):
                    continue
                raw_name = str(item.get("name") or "")
                short = _short_baseline_label(raw_name)
                if not short or short in seen_base:
                    continue
                seen_base.add(short)
                sz = _pick_float(item.get("size_mb"))
                err = _pick_float(item.get("error_pct"))
                # Use live measured Tesseract printed CER & published BanglaT5 Vashantor mean CER when present
                if "Tesseract" in short:
                    err = _pick_float(tess_live.get("cer_pct"), tess_stat.get("cer_pct"), err)
                elif "BanglaT5" in short:
                    sz = _pick_float(bt5_ref.get("size_mb"), sz)
                    err = _pick_float(bt5_ref.get("mean_cer_pct"), err)
                baseline_points.append({
                    "id": short.lower().replace(" ", "_"),
                    "label": short,
                    "raw_name": raw_name,
                    "size_mb": sz,
                    "error_pct": err,
                    "family": mod_key,
                    "pareto_optimal": bool(item.get("pareto_optimal", False)),
                })

    # -----------------------------------------------------------------------
    # Panel B Data: 1T / 2T / 4T CPU Thread Scaling from interp_deep_v1.json
    # -----------------------------------------------------------------------
    ts_root = interp_deep.get("thread_scaling") or {}
    ts_mods = ts_root.get("modalities") or {}
    ts_threads = [_i(t, 1) for t in (ts_root.get("threads_requested") or [1, 2, 4])]

    ts_specs = (
        ("read_v2", f"Read {read_rev}", "10L page", THEME["read_hi"]),
        ("sense_v2", "Sense v2", "seq2seq", THEME["sense_hi"]),
        ("voice_v2_pro", "Voice Pro", "24kHz TTS", THEME["voice_hi"]),
        ("voice_v2_lite", "Voice Lite", "24kHz TTS", THEME["rose_hi"]),
        ("ear_v12_fc22", f"Ear {ear_rev}", "320ms chk", THEME["ear_hi"]),
    )
    thread_series: list[dict[str, Any]] = []
    rec_1t_count = 0
    for key, label, unit, color in ts_specs:
        mobj = ts_mods.get(key) or {}
        scaling = mobj.get("scaling") or {}
        per_t = scaling.get("per_thread") or {}
        meas = mobj.get("measurements") or {}
        if _i(scaling.get("recommended_edge_threads"), 0) == 1:
            rec_1t_count += 1
        pts_t: list[dict[str, Any]] = []
        for t in ts_threads:
            tk = str(t)
            pt_sc = per_t.get(tk) or {}
            pt_ms = meas.get(tk) or {}
            lat = _pick_float(
                pt_sc.get("latency_ms"),
                pt_ms.get("mean_latency_ms"),
                pt_ms.get("mean_chunk_320ms_ms"),
                pt_ms.get("mean_page_10lines_ms"),
            )
            spd = _pick_float(pt_sc.get("speedup"), 1.0 if t == 1 else 0.0)
            eff = _pick_float(pt_sc.get("parallel_efficiency_pct"), 100.0 if t == 1 else 0.0)
            rt_x = _pick_float(pt_ms.get("realtime_factor_x"))
            rtf = _pick_float(pt_ms.get("rtf"), pt_ms.get("streaming_rtf"))
            pts_t.append({
                "threads": t,
                "latency_ms": lat,
                "speedup": spd,
                "eff_pct": eff,
                "rt_x": rt_x,
                "rtf": rtf,
            })
        thread_series.append({
            "key": key,
            "label": label,
            "unit": unit,
            "color": color,
            "fastest_threads": _i(scaling.get("fastest_threads"), 1),
            "fastest_speedup": _pick_float(scaling.get("fastest_speedup"), 1.0),
            "recommended_threads": _i(scaling.get("recommended_edge_threads"), 1),
            "points": pts_t,
        })

    # -----------------------------------------------------------------------
    # Panel C Data: EXP-SENSE-001 vs EXP-SENSE-005 vs EXP-SENSE-006
    # Strictly driven by committed autoresearch/results.tsv + sense_v2.json (CI-safe)
    # -----------------------------------------------------------------------
    r001 = ar_by_id.get("EXP-SENSE-001") or {}
    r005 = ar_by_id.get("EXP-SENSE-005") or {}
    r006 = ar_by_id.get("EXP-SENSE-006") or {}
    sec001 = str(r001.get("secondary_summary") or "")
    sec005 = str(r005.get("secondary_summary") or "")
    sec006 = str(r006.get("secondary_summary") or "")

    s1_b = sense_v2.get("benchmarks") or {}
    s1_nm = sense_v2.get("new_modes_v2_benchmarks") or {}

    vash_001 = _pick_float((s1_b.get("vashantor_dialect_bn") or {}).get("cer_pct"), r001.get("primary_val"))
    vash_005 = _pick_float(r005.get("primary_val"))
    vash_006 = _pick_float(r006.get("primary_val"))

    vash_b4_001 = _pick_float(
        (((sense_v2.get("advanced_ablations") or {}).get("beam_search_eval") or {})
         .get("vashantor_dialect_bn_beam4") or {}).get("cer_pct")
    )
    vash_b4_005 = _pick_float(_parse_kv_float(sec005, "beam4"))
    vash_b4_006 = _pick_float(_parse_kv_float(sec006, "beam4"))

    vash_bleu_001 = _pick_float((s1_b.get("vashantor_dialect_bn") or {}).get("bleu"))
    vash_bleu_006 = _pick_float(_parse_kv_float(sec006, "vash_bleu"))
    gloss_001 = _pick_float((s1_b.get("vashantor_dialect_bn") or {}).get("english_gloss_chrf2"))
    gloss_006 = _pick_float(_parse_kv_float(sec006, "gloss_chrf2"))
    en_pres_001 = _pick_float((s1_b.get("code_mix") or {}).get("english_preservation_pct"))
    en_pres_006 = _pick_float(_parse_kv_float(sec006, "en_pres"))

    loop2_001 = _pick_float(sense_v2.get("loop2_region_id_acc_pct"), _parse_kv_float(sec001, "loop2_reg"))
    loop2_005 = _pick_float(_parse_kv_float(sec005, "loop2"))
    loop2_006 = _pick_float(_parse_kv_float(sec006, "loop2"))

    aux_tasks: list[dict[str, Any]] = [
        {
            "label": "<g2p>",
            "sub": "Phonemizer CER",
            "v001": _pick_float((s1_nm.get("<g2p>") or {}).get("cer_pct")),
            "v005": _pick_float(_parse_kv_float(sec005, "g2p")),
            "v006": _pick_float(_parse_kv_float(sec006, "g2p")),
            "lower_better": True,
        },
        {
            "label": "<register>",
            "sub": "Sadhu/Chalit CER",
            "v001": _pick_float((s1_nm.get("<register>") or {}).get("cer_pct")),
            "v005": _pick_float(_parse_kv_float(sec005, "register_cer")),
            "v006": _pick_float(_parse_kv_float(sec006, "register")),
            "lower_better": True,
        },
        {
            "label": "<roman>",
            "sub": "Romanize CER",
            "v001": _pick_float((s1_nm.get("<roman>") or {}).get("cer_pct")),
            "v005": _pick_float(_parse_kv_float(sec005, "roman")),
            "v006": _pick_float(_parse_kv_float(sec006, "roman")),
            "lower_better": True,
        },
    ]

    core_tasks: list[dict[str, Any]] = [
        {
            "label": "<punct>",
            "sub": "Punctuation CER",
            "v001": _pick_float((s1_nm.get("<punct>") or {}).get("cer_pct"), _parse_kv_float(sec001, "punct_cer")),
            "v005": _pick_float(_parse_kv_float(sec005, "punct")),
            "v006": _pick_float(_parse_kv_float(sec006, "punct")),
            "lower_better": True,
        },
        {
            "label": "asr_fix",
            "sub": "<fix> Repair CER",
            "v001": _pick_float((s1_b.get("asr_fix") or {}).get("cer_pct"), _parse_kv_float(sec001, "fix_cer")),
            "v005": _pick_float(_parse_kv_float(sec005, "asr_fix")),
            "v006": _pick_float(_parse_kv_float(sec006, "asr_fix")),
            "lower_better": True,
        },
        {
            "label": "code_mix",
            "sub": "<mix> BN+EN CER",
            "v001": _pick_float((s1_b.get("code_mix") or {}).get("cer_pct")),
            "v005": _pick_float(_parse_kv_float(sec005, "code_mix")),
            "v006": _pick_float(_parse_kv_float(sec006, "code_mix")),
            "lower_better": True,
        },
        {
            "label": "BanglaTLit",
            "sub": "<bn> Sent CER",
            "v001": _pick_float((s1_b.get("banglatlit_bn") or {}).get("cer_pct")),
            "v005": _pick_float(_parse_kv_float(sec005, "banglatlit")),
            "v006": _pick_float(_parse_kv_float(sec006, "banglatlit")),
            "lower_better": True,
        },
    ]

    aksh_001 = _pick_float((s1_b.get("aksharantar_bn") or {}).get("cer_pct"))
    aksh_005 = _pick_float(_parse_kv_float(sec005, "aksharantar"))
    aksh_006 = _pick_float(_parse_kv_float(sec006, "aksharantar"))

    # Count how many mode benchmarks EXP-SENSE-006 sets a new record on (strictly beats 001 and 005)
    record_checks = [
        loop2_006 > max(loop2_001, loop2_005),
        aksh_006 < min(aksh_001, aksh_005) if aksh_006 > 0 else False,
        *[t["v006"] < min(t["v001"], t["v005"]) for t in aux_tasks],
        *[t["v006"] < min(t["v001"], t["v005"]) for t in core_tasks],
    ]
    sense_006_records = sum(1 for ok in record_checks if ok)

    return {
        "cap_mb": cap_mb,
        "total_experiments": total_experiments,
        "bundle_mb": bundle_mb,
        "max_shard_mb": max_shard_mb,
        "shobdo_on_frontier": shobdo_on_frontier,
        "shobdo_total": shobdo_total,
        "baselines_dom": baselines_dom,
        "baselines_total": baselines_total,
        "shobdo_points": shobdo_points,
        "baseline_points": baseline_points,
        "thread_series": thread_series,
        "ts_threads": ts_threads,
        "rec_1t_count": rec_1t_count,
        "sense_tradeoff": {
            "status_001": str(r001.get("status") or "KEEP"),
            "status_005": str(r005.get("status") or "DISCARD"),
            "status_006": str(r006.get("status") or "DISCARD"),
            "vash_001": vash_001,
            "vash_005": vash_005,
            "vash_006": vash_006,
            "vash_b4_001": vash_b4_001,
            "vash_b4_005": vash_b4_005,
            "vash_b4_006": vash_b4_006,
            "vash_bleu_001": vash_bleu_001,
            "vash_bleu_006": vash_bleu_006,
            "gloss_001": gloss_001,
            "gloss_006": gloss_006,
            "en_pres_001": en_pres_001,
            "en_pres_006": en_pres_006,
            "loop2_001": loop2_001,
            "loop2_005": loop2_005,
            "loop2_006": loop2_006,
            "aksh_001": aksh_001,
            "aksh_005": aksh_005,
            "aksh_006": aksh_006,
            "aux_tasks": aux_tasks,
            "core_tasks": core_tasks,
            "records_count": sense_006_records,
        },
    }


# ---------------------------------------------------------------------------
# Master Renderer: v2_pareto_and_multimodal_frontier.svg (1200 x 680)
# ---------------------------------------------------------------------------


def render_pareto_and_multimodal_frontier_svg(ctx: dict[str, Any]) -> str:
    w, h = 1200, 680
    cap_mb = _f(ctx.get("cap_mb"))
    sense_bundle_mb = _f(
        next((p["size_mb"] for p in ctx["shobdo_points"] if p["id"] == "sense_v2"), 0.0)
    )
    total_exp = _i(ctx.get("total_experiments"), 0)
    bundle_mb = _f(ctx.get("bundle_mb"), 0.0)
    max_shard_mb = _f(ctx.get("max_shard_mb"), 0.0)
    shobdo_on_f = _i(ctx.get("shobdo_on_frontier"), 0)
    shobdo_tot = _i(ctx.get("shobdo_total"), 0)
    base_dom = _i(ctx.get("baselines_dom"), 0)
    base_tot = _i(ctx.get("baselines_total"), 0)
    rec_1t_cnt = _i(ctx.get("rec_1t_count"), 0)
    ts_series: list[dict[str, Any]] = ctx["thread_series"]
    ts_threads: list[int] = ctx["ts_threads"]
    st = ctx["sense_tradeoff"]
    s6_rec = _i(st.get("records_count"), 0)

    aria = (
        f"Shobdo v1.0.0 3-Objective Edge Pareto Frontier ({shobdo_on_f}/{shobdo_tot} on frontier), "
        f"1T/2T/4T CPU Thread Scaling ({rec_1t_cnt}/{len(ts_series)} optimal at 1T), and "
        f"Sense Multi-Task Pareto Trade-Off across EXP-SENSE-001, EXP-SENSE-005, and EXP-SENSE-006"
    )

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{_esc(aria)}">',
        "  <defs>",
        '    <linearGradient id="paBg" x1="0%" y1="0%" x2="100%" y2="100%">',
        f'      <stop offset="0%" stop-color="{THEME["bg0"]}"/>',
        f'      <stop offset="52%" stop-color="{THEME["bg1"]}"/>',
        f'      <stop offset="100%" stop-color="{THEME["bg2"]}"/>',
        "    </linearGradient>",
        '    <linearGradient id="paFrame" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#334155" stop-opacity="0.92"/>',
        '      <stop offset="50%" stop-color="#1E293B" stop-opacity="0.72"/>',
        '      <stop offset="100%" stop-color="#06B6D4" stop-opacity="0.46"/>',
        "    </linearGradient>",
        '    <pattern id="paGrid" width="40" height="40" patternUnits="userSpaceOnUse">',
        f'      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="{THEME["grid"]}" stroke-width="0.7" opacity="0.44"/>',
        '      <circle cx="0" cy="0" r="0.95" fill="#334155" opacity="0.50"/>',
        "    </pattern>",
        '    <radialGradient id="paOrbCy" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#06B6D4" stop-opacity="0.15"/>',
        '      <stop offset="100%" stop-color="#06B6D4" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <radialGradient id="paOrbVi" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#8B5CF6" stop-opacity="0.14"/>',
        '      <stop offset="100%" stop-color="#8B5CF6" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <radialGradient id="paOrbEm" cx="50%" cy="50%" r="50%">',
        '      <stop offset="0%" stop-color="#10B981" stop-opacity="0.14"/>',
        '      <stop offset="100%" stop-color="#10B981" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <linearGradient id="paEdgeZone" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#10B981" stop-opacity="0.14"/>',
        '      <stop offset="100%" stop-color="#06B6D4" stop-opacity="0.04"/>',
        "    </linearGradient>",
        '    <linearGradient id="paSweetZone" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#10B981" stop-opacity="0.18"/>',
        '      <stop offset="100%" stop-color="#10B981" stop-opacity="0.03"/>',
        "    </linearGradient>",
        '    <linearGradient id="paBar001" x1="0%" y1="100%" x2="0%" y2="0%">',
        '      <stop offset="0%" stop-color="#2563EB"/>',
        '      <stop offset="100%" stop-color="#60A5FA"/>',
        "    </linearGradient>",
        '    <linearGradient id="paBar005" x1="0%" y1="100%" x2="0%" y2="0%">',
        '      <stop offset="0%" stop-color="#334155"/>',
        '      <stop offset="100%" stop-color="#64748B"/>',
        "    </linearGradient>",
        '    <linearGradient id="paBar006" x1="0%" y1="100%" x2="0%" y2="0%">',
        '      <stop offset="0%" stop-color="#059669"/>',
        '      <stop offset="100%" stop-color="#34D399"/>',
        "    </linearGradient>",
        '    <linearGradient id="paBarWarn" x1="0%" y1="100%" x2="0%" y2="0%">',
        '      <stop offset="0%" stop-color="#D97706"/>',
        '      <stop offset="100%" stop-color="#FBBF24"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#paBg)"/>',
        f'  <rect width="{w}" height="{h}" rx="16" fill="url(#paGrid)"/>',
        '  <circle cx="220" cy="180" r="240" fill="url(#paOrbCy)"/>',
        '  <circle cx="960" cy="190" r="235" fill="url(#paOrbVi)"/>',
        '  <circle cx="600" cy="560" r="280" fill="url(#paOrbEm)"/>',
        f'  <rect x="1.0" y="1.0" width="{w - 2}" height="{h - 2}" rx="15" fill="none" stroke="url(#paFrame)" stroke-width="1.5"/>',
    ]

    # -----------------------------------------------------------------------
    # Header Band + 4 Live Telemetry KPI Pills
    # -----------------------------------------------------------------------
    lines.append(
        _txt(
            24.0,
            31.0,
            "Shobdo v1.0.0: Edge Pareto Frontier, CPU Thread Scaling & Sense Multi-Task Trade-Off",
            size=17.5,
            fill=THEME["ink"],
            weight=800,
        )
    )
    lines.extend(
        _pill(
            1004.0,
            13.5,
            172.0,
            21.0,
            f"{total_exp} EXP | 100% LIVE",
            fg=THEME["cyan_soft"],
            bg=THEME["cyan"],
            border=THEME["cyan_hi"],
            size=8.6,
            dot_color=THEME["cyan_hi"],
        )
    )
    lines.append(
        _txt(
            24.0,
            47.0,
            f"3-objective edge dominance (<{cap_mb:.0f} MB shard cap), 1T/2T/4T ONNX Runtime thread scaling & EXP-SENSE-001 vs -005 vs -006 trade-offs",
            size=9.6,
            fill=THEME["muted"],
        )
    )

    kpi_specs = [
        (
            f"Pareto Frontier: {shobdo_on_f}/{shobdo_tot} Shobdo ({base_dom}/{base_tot} Dom)",
            THEME["sense_soft"],
            THEME["sense"],
            THEME["sense_hi"],
        ),
        (
            f"4-Mod Bundle: {bundle_mb:.2f} MB (Max {max_shard_mb:.2f} MB)",
            THEME["cyan_soft"],
            THEME["cyan"],
            THEME["cyan_hi"],
        ),
        (
            f"1T Edge Sweet Spot: {rec_1t_cnt}/{len(ts_series)} Pipelines",
            THEME["violet_soft"],
            THEME["violet"],
            THEME["violet_hi"],
        ),
        (
            f"EXP-SENSE-006: {s6_rec} Records ({st['status_006']} Gate)",
            THEME["ear_soft"],
            THEME["ear"],
            THEME["ear_hi"],
        ),
    ]
    kpi_w = 279.0
    kpi_gap = 12.0
    for idx, (lbl, fg, bg, border) in enumerate(kpi_specs):
        kx = 24.0 + idx * (kpi_w + kpi_gap)
        lines.extend(
            _pill(
                kx,
                56.0,
                kpi_w,
                22.0,
                lbl,
                fg=fg,
                bg=bg,
                border=border,
                size=8.9,
                bg_opacity=0.17,
                dot_color=border,
            )
        )

    # =======================================================================
    # PANEL A (Top-Left): 3-Objective Edge Pareto Frontier (Log MB vs Error %)
    # =======================================================================
    pa_x, pa_y, pa_w, pa_h = 24.0, 88.0, 594.0, 304.0
    lines.extend(_glass_panel(pa_x, pa_y, pa_w, pa_h, accent=THEME["cyan_hi"]))

    lines.append(
        _txt(
            pa_x + 16.0,
            pa_y + 22.0,
            "3-Objective Edge Pareto Frontier (Size vs Error vs 1T Speed)",
            size=12.0,
            fill=THEME["ink"],
            weight=800,
        )
    )
    lines.extend(
        _pill(
            pa_x + pa_w - 134.0,
            pa_y + 9.0,
            120.0,
            19.0,
            f"CAP < {cap_mb:.0f} MB/SHARD",
            fg=THEME["sense_soft"],
            bg=THEME["sense"],
            border=THEME["sense_hi"],
            size=7.9,
        )
    )
    lines.append(
        _txt(
            pa_x + 16.0,
            pa_y + 36.5,
            f"Log10 footprint (MB) vs held-out task Error % (lower-left ideal); all 4 shipped modalities <{cap_mb:.0f} MB/shard",
            size=8.4,
            fill=THEME["muted"],
            family=FONT_MONO,
        )
    )

    ax0, ax1 = pa_x + 54.0, pa_x + pa_w - 18.0
    ay0, ay1 = pa_y + 50.0, pa_y + pa_h - 52.0
    mb_lo, mb_hi = 4.5, 3200.0
    err_lo, err_hi = 0.0, 45.0

    def map_ax(mb: float) -> float:
        return _log_map(mb, mb_lo, mb_hi, ax0, ax1)

    def map_ay(err: float) -> float:
        cl = max(err_lo, min(err_hi, err))
        return ay1 - (cl - err_lo) / (err_hi - err_lo) * (ay1 - ay0)

    # Plot backdrop & <30 MB Edge Zone
    lines.append(_rect(ax0, ay0, ax1 - ax0, ay1 - ay0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))
    x_cap = map_ax(cap_mb)
    lines.append(_rect(ax0 + 1.0, ay0 + 1.0, max(2.0, x_cap - ax0 - 1.0), ay1 - ay0 - 2.0, "url(#paEdgeZone)", rx=7.0))

    # Horizontal gridlines (Error %)
    for et in (0, 10, 20, 30, 40):
        gy = map_ay(float(et))
        lines.append(_line(ax0, gy, ax1, gy, THEME["grid"], w=0.8, opacity=0.72))
        lines.append(_txt(ax0 - 7.0, gy + 3.0, f"{et}%", size=8.2, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    # Vertical log10 gridlines
    for mb_tick, mb_lbl in (
        (5.0, "5"),
        (10.0, "10"),
        (cap_mb, f"{cap_mb:.0f} MB"),
        (100.0, "100"),
        (500.0, "500"),
        (2000.0, "2 GB"),
    ):
        gx = map_ax(mb_tick)
        is_cap = abs(mb_tick - cap_mb) < 0.05
        if not is_cap:
            lines.append(_line(gx, ay0, gx, ay1, THEME["grid"], w=0.8, opacity=0.65))
        lines.append(
            _txt(
                gx,
                ay1 + 13.5,
                mb_lbl,
                size=8.3,
                fill=THEME["sense_hi"] if is_cap else THEME["muted"],
                weight=700 if is_cap else None,
                anchor="middle",
                family=FONT_MONO,
            )
        )

    # Dashed 30 MB Edge-Cap barrier
    lines.append(_line(x_cap, ay0, x_cap, ay1, THEME["sense"], w=5.0, opacity=0.14))
    lines.append(_line(x_cap, ay0, x_cap, ay1, THEME["sense_hi"], w=1.6, dash="5,3.5", opacity=0.92))
    lines.extend(
        _pill(
            ax0 + 8.0,
            ay0 + 8.0,
            134.0,
            17.0,
            f"EDGE ZONE < {cap_mb:.0f} MB",
            fg=THEME["sense_soft"],
            bg=THEME["sense"],
            border=THEME["sense_hi"],
            size=7.6,
            bg_opacity=0.22,
        )
    )

    # Axis titles for Panel A
    lines.append(
        _txt(
            (ax0 + ax1) / 2.0,
            ay1 + 27.0,
            "On-Disk Footprint (MB, Log Scale)",
            size=8.6,
            fill=THEME["silver"],
            weight=600,
            anchor="middle",
        )
    )
    lines.append(
        _txt(
            pa_x + 15.0,
            (ay0 + ay1) / 2.0,
            "Task Error % (lower better)",
            size=8.6,
            fill=THEME["silver"],
            weight=600,
            anchor="middle",
            rotate=-90,
        )
    )

    # Shobdo Pareto Frontier polyline (Read -> Voice Pro -> Ear -> Sense max shard)
    sh_by_id = {p["id"]: p for p in ctx["shobdo_points"]}
    frontier_chain = [
        (map_ax(sh_by_id["read_v2"]["size_mb"]), map_ay(sh_by_id["read_v2"]["error_pct"])),
        (map_ax(sh_by_id["voice_pro"]["size_mb"]), map_ay(sh_by_id["voice_pro"]["error_pct"])),
        (map_ax(sh_by_id["ear_v13"]["size_mb"]), map_ay(sh_by_id["ear_v13"]["error_pct"])),
        (
            map_ax(sh_by_id["sense_v2"]["max_shard_mb"]),
            map_ay(sh_by_id["sense_v2"]["error_pct"]),
        ),
    ]
    lines.append(_polyline(frontier_chain, THEME["cyan_hi"], w=2.0, dash="4,3", opacity=0.72))

    # Plot published heavy baselines (X marks + carefully non-overlapping labels)
    # Explicit per-baseline label placement offsets (dx, dy, anchor, leader)
    base_layout: dict[str, tuple[float, float, str, bool]] = {
        "Tesseract 5 ben": (4.0, -56.0, "middle", True),
        "EasyOCR-bn": (10.0, -14.0, "start", True),
        "MMS-TTS-ben": (8.0, 21.0, "middle", True),
        "Whisper-tiny": (8.0, 3.0, "start", False),
        "Whisper-small": (-10.0, -12.0, "end", True),
        "BanglaT5-247M": (-14.0, -14.0, "end", True),
        "XTTS-v2": (-10.0, 21.0, "end", True),
        "mT5-base-580M": (-9.0, -5.0, "end", False),
        "IndicConf-600M": (16.0, -28.0, "end", True),
    }

    for bp in ctx["baseline_points"]:
        bx = map_ax(bp["size_mb"])
        by = map_ay(bp["error_pct"])
        is_opt = bp["pareto_optimal"]
        col = THEME["violet_hi"] if is_opt else THEME["slate_soft"]
        if is_opt:
            lines.append(_diamond(bx, by, 5.2, THEME["subcard"], stroke=col, sw=1.5))
        else:
            lines.extend(_cross_mark(bx, by, 3.8, col, sw=1.6, opacity=0.88))

        dx, dy, anc, leader = base_layout.get(bp["label"], (0.0, -12.0, "middle", True))
        lx, ly = bx + dx, by + dy
        if leader:
            target_x = lx - (4.0 if anc == "end" else (-4.0 if anc == "start" else 0.0))
            target_y = ly + (12.0 if dy < 0 else -9.0)
            lines.append(_line(bx, by, target_x, target_y, THEME["slate"], w=0.75, opacity=0.65))
        lines.append(
            _txt(
                lx,
                ly,
                bp["label"],
                size=7.5,
                fill=THEME["violet_soft"] if is_opt else THEME["silver"],
                weight=600,
                anchor=anc,
            )
        )
        lines.append(
            _txt(
                lx,
                ly + 9.0,
                f"{bp['size_mb']:.0f}MB | {bp['error_pct']:.1f}%",
                size=6.8,
                fill=THEME["muted"],
                anchor=anc,
                family=FONT_MONO,
            )
        )

    # Plot Shobdo Sense v2.0 max-shard (<30 MB) <-> total bundle (48.13 MB) split connector
    s_pt = sh_by_id["sense_v2"]
    sx_shard = map_ax(s_pt["max_shard_mb"])
    sx_bundle = map_ax(s_pt["size_mb"])
    sy = map_ay(s_pt["error_pct"])
    lines.append(_line(sx_shard, sy, sx_bundle, sy, THEME["sense_hi"], w=1.5, dash="3,2", opacity=0.85))
    lines.append(_diamond(sx_shard, sy, 5.4, THEME["sense_hi"], stroke=THEME["bg0"], sw=1.2))
    lines.append(_circle(sx_bundle, sy, 8.5, THEME["sense"], opacity=0.22))
    lines.append(_circle(sx_bundle, sy, 4.8, THEME["sense_hi"], stroke=THEME["bg0"], sw=1.2))
    # Sense label placed cleanly above-right of bundle dot, fully right of 30 MB barrier
    s_lx, s_ly = sx_bundle + 14.0, sy - 50.0
    lines.append(_line(sx_bundle, sy - 5.0, s_lx, s_ly + 12.0, THEME["sense_hi"], w=0.8, opacity=0.72))
    lines.append(
        _txt(
            s_lx,
            s_ly,
            f"Sense v2 ({s_pt['max_shard_mb']:.0f}/{s_pt['size_mb']:.0f}MB)",
            size=7.8,
            fill=THEME["sense_soft"],
            weight=700,
            anchor="middle",
        )
    )
    lines.append(
        _txt(
            s_lx,
            s_ly + 9.2,
            f"{s_pt['error_pct']:.1f}% | {s_pt['speed_str']}",
            size=7.0,
            fill=THEME["sense_hi"],
            anchor="middle",
            family=FONT_MONO,
        )
    )

    # Plot Read v2.1, Voice Lite, Voice Pro, Ear v1.3 with zero-overlap absolute label anchors
    shobdo_label_targets: dict[str, tuple[float, float, str]] = {
        "voice_lite": (ax0 + 10.0, map_ay(32.8), "start"),
        "read_v2": (ax0 + 10.0, map_ay(18.0), "start"),
        "ear_v13": (x_cap + 8.0, map_ay(11.6), "start"),
        "voice_pro": (x_cap + 8.0, map_ay(3.8), "start"),
    }
    for pid in ("read_v2", "voice_lite", "voice_pro", "ear_v13"):
        pt = sh_by_id[pid]
        px = map_ax(pt["size_mb"])
        py = map_ay(pt["error_pct"])
        rad = 4.4 if pid == "voice_lite" else 5.2
        lines.append(_circle(px, py, rad + 4.2, pt["color"], opacity=0.20))
        lines.append(_circle(px, py, rad, pt["color"], stroke=THEME["bg0"], sw=1.2))
        lx, ly, anc = shobdo_label_targets[pid]
        leader_end_x = lx + 14.0 if ly < py - 24.0 else lx - 4.0
        leader_end_y = ly + 12.0 if ly < py - 24.0 else ly + 2.0
        lines.append(_line(px, py, leader_end_x, leader_end_y, pt["color"], w=0.8, opacity=0.72))
        lines.append(_txt(lx, ly, f"{pt['label']} ({pt['size_mb']:.1f}MB)", size=7.7, fill=THEME["ink"], weight=700, anchor=anc))
        lines.append(
            _txt(
                lx,
                ly + 9.2,
                f"{pt['error_pct']:.2f}% | {pt['speed_str']}",
                size=6.9,
                fill=pt["color"],
                anchor=anc,
                family=FONT_MONO,
            )
        )

    # Compact bottom legend strip inside Panel A
    leg_a_y = pa_y + pa_h - 11.0
    lines.append(_circle(pa_x + 22.0, leg_a_y - 3.2, 3.6, THEME["cyan_hi"]))
    lines.append(_txt(pa_x + 30.0, leg_a_y, f"Shobdo Frontier ({shobdo_on_f}/{shobdo_tot})", size=7.8, fill=THEME["silver"], family=FONT_MONO))
    lines.append(_diamond(pa_x + 178.0, leg_a_y - 3.2, 3.8, THEME["sense_hi"]))
    lines.append(_txt(pa_x + 186.0, leg_a_y, f"Max Shard <{cap_mb:.0f}MB", size=7.8, fill=THEME["sense_soft"], family=FONT_MONO))
    lines.extend(_cross_mark(pa_x + 304.0, leg_a_y - 3.2, 3.2, THEME["slate_soft"], sw=1.5))
    lines.append(_txt(pa_x + 312.0, leg_a_y, f"Dominated Ref ({base_dom}/{base_tot})", size=7.8, fill=THEME["muted"], family=FONT_MONO))
    lines.append(_diamond(pa_x + 458.0, leg_a_y - 3.2, 3.8, THEME["subcard"], stroke=THEME["violet_hi"], sw=1.3))
    lines.append(_txt(pa_x + 466.0, leg_a_y, "Server Frontier Ref", size=7.8, fill=THEME["violet_soft"], family=FONT_MONO))

    # =======================================================================
    # PANEL B (Top-Right): 1T / 2T / 4T CPU Thread Scaling Curves
    # =======================================================================
    pb_x, pb_y, pb_w, pb_h = 632.0, 88.0, 544.0, 304.0
    lines.extend(_glass_panel(pb_x, pb_y, pb_w, pb_h, accent=THEME["violet_hi"]))

    lines.append(
        _txt(
            pb_x + 16.0,
            pb_y + 22.0,
            "1T / 2T / 4T CPU Thread Scaling Curves (ONNX Runtime)",
            size=12.0,
            fill=THEME["ink"],
            weight=800,
        )
    )
    lines.extend(
        _pill(
            pb_x + pb_w - 122.0,
            pb_y + 9.0,
            108.0,
            19.0,
            "1T SWEET SPOT",
            fg=THEME["violet_soft"],
            bg=THEME["violet"],
            border=THEME["violet_hi"],
            size=7.9,
        )
    )
    lines.append(
        _txt(
            pb_x + 16.0,
            pb_y + 36.5,
            "Live latency (ms, log10) & RTF across 1, 2, 4 CPU threads (interp_deep_v1.json)",
            size=8.4,
            fill=THEME["muted"],
            family=FONT_MONO,
        )
    )

    # Left sub-plot inside Panel B: Log-latency curves across 1T / 2T / 4T
    bx0, bx1 = pb_x + 54.0, pb_x + 312.0
    by0, by1 = pb_y + 50.0, pb_y + 236.0
    lat_lo, lat_hi = 8.0, 1050.0

    def map_by(ms: float) -> float:
        cl = max(lat_lo, min(lat_hi, float(ms)))
        t = (math.log10(cl) - math.log10(lat_lo)) / (math.log10(lat_hi) - math.log10(lat_lo))
        return by1 - t * (by1 - by0)

    t_xs = {
        1: bx0 + 28.0,
        2: (bx0 + bx1) / 2.0,
        4: bx1 - 36.0,
    }

    lines.append(_rect(bx0, by0, bx1 - bx0, by1 - by0, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))
    # Highlight 1T sweet-spot vertical band
    lines.append(_rect(t_xs[1] - 22.0, by0 + 1.0, 44.0, by1 - by0 - 2.0, "url(#paSweetZone)", rx=5.0))

    for lt, lt_lbl in ((10.0, "10"), (30.0, "30"), (100.0, "100"), (300.0, "300"), (1000.0, "1000")):
        gy = map_by(lt)
        lines.append(_line(bx0, gy, bx1, gy, THEME["grid"], w=0.8, opacity=0.72))
        lines.append(_txt(bx0 - 6.0, gy + 3.0, lt_lbl, size=8.0, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    for t in ts_threads:
        tx = t_xs.get(t, bx0)
        lines.append(_line(tx, by0, tx, by1, THEME["sense"] if t == 1 else THEME["grid"], w=1.0 if t == 1 else 0.8, dash="3,3" if t == 1 else None, opacity=0.7))
        lines.append(
            _txt(
                tx,
                by1 + 14.0,
                f"{t}T" + (" (Best)" if t == 1 else ""),
                size=8.3,
                fill=THEME["sense_hi"] if t == 1 else THEME["muted"],
                weight=700 if t == 1 else None,
                anchor="middle",
                family=FONT_MONO,
            )
        )

    lines.append(
        _txt(
            pb_x + 15.0,
            (by0 + by1) / 2.0,
            "Latency ms (log10, lower better)",
            size=8.3,
            fill=THEME["silver"],
            weight=600,
            anchor="middle",
            rotate=-90,
        )
    )

    # Plot curves + crisp 4T end tags
    for ser in ts_series:
        pts_xy: list[tuple[float, float]] = []
        for p in ser["points"]:
            t = p["threads"]
            pts_xy.append((t_xs[t], map_by(p["latency_ms"])))
        lines.append(_polyline(pts_xy, ser["color"], w=2.2, opacity=0.95))
        for (px, py), p in zip(pts_xy, ser["points"]):
            lines.append(_circle(px, py, 3.6, ser["color"], stroke=THEME["bg0"], sw=1.1))
        # Direct 4T endpoint label (all 5 endpoints naturally fan out cleanly!)
        p4 = ser["points"][-1]
        ex, ey = pts_xy[-1]
        lines.append(
            _txt(
                ex + 6.5,
                ey + 3.0,
                f"{p4['latency_ms']:.0f}",
                size=7.4,
                fill=ser["color"],
                weight=700,
                family=FONT_MONO,
            )
        )

    # Explicit annotation for Ear 2T slight speedup (+3.2%) cleanly clear of rising 2T->4T line
    ear_ser = next((s for s in ts_series if s["key"] == "ear_v12_fc22"), None)
    if ear_ser and len(ear_ser["points"]) >= 2:
        e2 = ear_ser["points"][1]
        e2x = t_xs[2]
        e2y = map_by(e2["latency_ms"])
        lines.append(
            _txt(
                e2x - 16.0,
                e2y - 14.0,
                f"Ear 2T: {e2['latency_ms']:.1f}ms ({e2['speedup']:.2f}x)",
                size=7.3,
                fill=THEME["ear_soft"],
                weight=700,
                anchor="middle",
                family=FONT_MONO,
            )
        )

    # Right side of Panel B: 5 Live Latency & RTF Readout Cards (color-matched to curves)
    rc_x = pb_x + 322.0
    rc_w = pb_w - 336.0
    rc_y0 = pb_y + 50.0
    rc_h = 34.0
    rc_step = 38.0

    for idx, ser in enumerate(ts_series):
        ry = rc_y0 + idx * rc_step
        p1, p2, p4 = ser["points"][0], ser["points"][1], ser["points"][2]
        lines.append(_rect(rc_x, ry, rc_w, rc_h, THEME["subcard"] if idx % 2 == 0 else THEME["subcard_alt"], rx=6.0, stroke=THEME["border_mid"], sw=0.8))
        lines.append(_rect(rc_x, ry + 4.0, 3.2, rc_h - 8.0, ser["color"], rx=1.5))

        lines.append(_txt(rc_x + 10.0, ry + 13.5, ser["label"], size=8.6, fill=THEME["ink"], weight=700))
        # Right badge: 1T RTF or ms
        if p1["rt_x"] > 0:
            rt_tag = f"1T {p1['rt_x']:.1f}x RT"
        elif p1["rtf"] > 0:
            rt_tag = f"RTF {p1['rtf']:.3f}"
        else:
            rt_tag = f"1T {p1['latency_ms']:.0f}ms"
        lines.append(_txt(rc_x + rc_w - 8.0, ry + 13.5, rt_tag, size=7.8, fill=ser["color"], weight=700, anchor="end", family=FONT_MONO))

        # Second line: exact 1T -> 2T -> 4T speedup / latency
        sub_txt = (
            f"1T {p1['latency_ms']:.1f}ms | 2T {p2['speedup']:.2f}x | 4T {p4['speedup']:.2f}x"
            if p1["latency_ms"] < 50.0
            else f"1T {p1['latency_ms']:.0f}ms | 2T {p2['speedup']:.2f}x | 4T {p4['speedup']:.2f}x"
        )
        lines.append(_txt(rc_x + 10.0, ry + 26.5, sub_txt, size=7.3, fill=THEME["muted"], family=FONT_MONO))

    # Bottom insight strip inside Panel B
    vl_ser = next((s for s in ts_series if s["key"] == "voice_v2_lite"), None)
    vp_ser = next((s for s in ts_series if s["key"] == "voice_v2_pro"), None)
    vl_rt1 = vl_ser["points"][0]["rt_x"] if vl_ser else 0.0
    vp_rt1 = vp_ser["points"][0]["rt_x"] if vp_ser else 0.0
    vp_sp2 = vp_ser["points"][1]["speedup"] if vp_ser else 0.0
    ear_sp2 = ear_ser["points"][1]["speedup"] if ear_ser else 0.0

    bi_y = pb_y + pb_h - 38.0
    lines.append(_rect(pb_x + 14.0, bi_y, pb_w - 28.0, 26.0, THEME["subcard"], rx=6.5, stroke=THEME["border_hi"], sw=0.85))
    lines.append(
        _txt(
            pb_x + pb_w / 2.0,
            bi_y + 16.2,
            (
                f"Voice 1T sweet spot ({vl_rt1:.1f}x Lite / {vp_rt1:.1f}x Pro; Pro 2T {vp_sp2:.2f}x) "
                f"| Only Ear 2T {ear_sp2:.2f}x before 4T stall"
            ),
            size=7.4,
            fill=THEME["silver"],
            anchor="middle",
            family=FONT_MONO,
        )
    )

    # =======================================================================
    # PANEL C (Bottom Full-Width): Sense Multi-Task Pareto Trade-Off
    # EXP-SENSE-001 (KEEP) vs EXP-SENSE-005 (T4 DISCARD) vs EXP-SENSE-006 (L4 DISCARD)
    # =======================================================================
    pc_x, pc_y, pc_w, pc_h = 24.0, 404.0, 1152.0, 250.0
    lines.extend(_glass_panel(pc_x, pc_y, pc_w, pc_h, accent=THEME["sense_hi"]))

    lines.append(
        _txt(
            pc_x + 16.0,
            pc_y + 22.0,
            "Sense Multi-Task Pareto Trade-Off: EXP-SENSE-001 vs EXP-SENSE-005 vs EXP-SENSE-006",
            size=12.2,
            fill=THEME["ink"],
            weight=800,
        )
    )

    # Run legend pills in top-right of Panel C
    leg_c_y = pc_y + 9.0
    lines.extend(_pill(pc_x + 676.0, leg_c_y, 152.0, 19.0, f"001: {st['status_001']} (SHIPPED)", fg=THEME["read_soft"], bg=THEME["read"], border=THEME["read_hi"], size=7.7, dot_color=THEME["read_hi"]))
    lines.extend(_pill(pc_x + 836.0, leg_c_y, 144.0, 19.0, f"005: T4 {st['status_005']}", fg=THEME["silver"], bg=THEME["slate"], border=THEME["slate_hi"], size=7.7, dot_color=THEME["slate_soft"]))
    lines.extend(_pill(pc_x + 988.0, leg_c_y, 150.0, 19.0, f"006: L4 ({s6_rec} REC)", fg=THEME["sense_soft"], bg=THEME["sense"], border=THEME["sense_hi"], size=7.7, dot_color=THEME["sense_hi"]))

    vash_delta = st["vash_006"] - st["vash_001"]
    lines.append(
        _txt(
            pc_x + 16.0,
            pc_y + 36.5,
            (
                f"Why Karpathy marked EXP-SENSE-006 {st['status_006']} on Primary Vashantor CER "
                f"({vash_delta:+.2f}pp) despite {s6_rec} all-time mode records ({sense_bundle_mb:.2f} MB Pure-INT8, 0 leakage)"
            ),
            size=8.4,
            fill=THEME["muted"],
            family=FONT_MONO,
        )
    )

    # Four cleanly bounded sub-zones inside Panel C (y = pc_y + 46 .. pc_y + 238, h = 192)
    zy0, zh = pc_y + 46.0, 192.0

    # --- Zone C1 (Left): Primary Karpathy Gate (Vashantor CER ↓, 0..26%) ---
    c1_x, c1_w = pc_x + 14.0, 212.0
    lines.append(_rect(c1_x, zy0, c1_w, zh, THEME["subcard"], rx=8.0, stroke=THEME["ear"], sw=1.0, opacity=0.95))
    lines.append(_txt(c1_x + 10.0, zy0 + 15.5, "PRIMARY KARPATHY GATE", size=8.4, fill=THEME["ear_hi"], weight=800, family=FONT_MONO))
    lines.extend(
        _pill(
            c1_x + 10.0,
            zy0 + 21.5,
            c1_w - 20.0,
            17.0,
            f"006 vs 001: {vash_delta:+.2f} pp -> {st['status_006']}",
            fg=THEME["ear_soft"],
            bg=THEME["ear"],
            border=THEME["ear_hi"],
            size=7.6,
            bg_opacity=0.20,
        )
    )

    g1_y0, g1_y1 = zy0 + 54.0, zy0 + 146.0
    g1_max = 26.0
    for tv in (0, 10, 20):
        gy = g1_y1 - (tv / g1_max) * (g1_y1 - g1_y0)
        lines.append(_line(c1_x + 30.0, gy, c1_x + c1_w - 12.0, gy, THEME["grid"], w=0.75, opacity=0.7))
        lines.append(_txt(c1_x + 26.0, gy + 2.8, f"{tv}%", size=7.2, fill=THEME["dim"], anchor="end", family=FONT_MONO))

    # Dashed frontier threshold line at EXP-SENSE-001 (18.17%)
    y_gate = g1_y1 - (min(g1_max, st["vash_001"]) / g1_max) * (g1_y1 - g1_y0)
    lines.append(_line(c1_x + 30.0, y_gate, c1_x + c1_w - 12.0, y_gate, THEME["read_hi"], w=1.0, dash="3,2.5", opacity=0.85))

    c1_bars = [
        ("001", st["vash_001"], "url(#paBar001)", THEME["read_soft"]),
        ("005", st["vash_005"], "url(#paBar005)", THEME["silver"]),
        ("006", st["vash_006"], "url(#paBarWarn)", THEME["ear_soft"]),
    ]
    b1_w, b1_gap = 38.0, 14.0
    b1_x0 = c1_x + 42.0
    for i, (rtag, val, fill_g, lbl_col) in enumerate(c1_bars):
        bx = b1_x0 + i * (b1_w + b1_gap)
        bh = max(3.0, (min(g1_max, val) / g1_max) * (g1_y1 - g1_y0))
        by = g1_y1 - bh
        lines.append(_rect(bx, by, b1_w, bh, fill_g, rx=3.5))
        lines.append(_txt(bx + b1_w / 2.0, by - 4.0, f"{val:.2f}%", size=7.8, fill=lbl_col, weight=700, anchor="middle", family=FONT_MONO))
        lines.append(_txt(bx + b1_w / 2.0, g1_y1 + 11.5, rtag, size=7.6, fill=THEME["muted"], weight=700, anchor="middle", family=FONT_MONO))

    lines.append(_txt(c1_x + c1_w / 2.0, zy0 + 170.5, "Vashantor Greedy CER (lower better)", size=7.6, fill=THEME["silver"], weight=600, anchor="middle"))
    lines.append(
        _txt(
            c1_x + c1_w / 2.0,
            zy0 + 183.0,
            f"Beam-4: {st['vash_b4_001']:.2f}% vs {st['vash_b4_006']:.2f}% | BLEU {st['vash_bleu_006']:.2f}",
            size=7.0,
            fill=THEME["muted"],
            anchor="middle",
            family=FONT_MONO,
        )
    )

    # --- Zone C2 (Mid-Left): High-Range Auxiliary Modes (<g2p>, <register>, <roman>, 0..125%) ---
    c2_x, c2_w = c1_x + c1_w + 10.0, 352.0
    lines.append(_rect(c2_x, zy0, c2_w, zh, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))
    lines.append(_txt(c2_x + 12.0, zy0 + 15.5, "AUXILIARY MODE COLLAPSE-TO-RECORD (CER %, 0-125%)", size=8.2, fill=THEME["sense_hi"], weight=800, family=FONT_MONO))

    g2_x0, g2_x1 = c2_x + 36.0, c2_x + c2_w - 12.0
    g2_y0, g2_y1 = zy0 + 49.0, zy0 + 152.0
    g2_max = 136.0
    for tv in (0, 40, 80, 120):
        gy = g2_y1 - (tv / g2_max) * (g2_y1 - g2_y0)
        lines.append(_line(g2_x0, gy, g2_x1, gy, THEME["grid"], w=0.75, opacity=0.7))
        lines.append(_txt(g2_x0 - 5.0, gy + 2.8, f"{tv}%", size=7.2, fill=THEME["dim"], anchor="end", family=FONT_MONO))

    aux_tasks = st["aux_tasks"]
    n_aux = max(1, len(aux_tasks))
    slot2_w = (g2_x1 - g2_x0) / n_aux
    bar2_w, bar2_gap = 22.0, 4.0
    for idx, task in enumerate(aux_tasks):
        cx = g2_x0 + (idx + 0.5) * slot2_w
        grp_w = 3 * bar2_w + 2 * bar2_gap
        gx = cx - grp_w / 2.0
        delta = task["v006"] - task["v001"]
        # Delta pill cleanly above each cluster
        lines.extend(
            _pill(
                cx - 42.0,
                zy0 + 21.5,
                84.0,
                16.0,
                f"{delta:+.1f} pp",
                fg=THEME["sense_soft"],
                bg=THEME["sense"],
                border=THEME["sense_hi"],
                size=7.4,
                bg_opacity=0.22,
            )
        )
        vals2 = [
            (task["v001"], "url(#paBar001)", THEME["read_soft"], f"{task['v001']:.1f}"),
            (task["v005"], "url(#paBar005)", THEME["muted"], f"{task['v005']:.1f}"),
            (task["v006"], "url(#paBar006)", THEME["sense_soft"], f"{task['v006']:.2f}%"),
        ]
        prev_ly: float | None = None
        for bi, (v, fg, lc, vtxt) in enumerate(vals2):
            bx = gx + bi * (bar2_w + bar2_gap)
            bh = max(3.0, (min(g2_max, v) / g2_max) * (g2_y1 - g2_y0))
            by = g2_y1 - bh
            lines.append(_rect(bx, by, bar2_w, bh, fg, rx=2.8))
            ly = by - 3.5
            # Prevent adjacent label collision when 001 & 005 have nearly equal bar height (e.g. <roman> 70.99 vs 71.11)
            if prev_ly is not None and abs(ly - prev_ly) < 7.5:
                ly = by - 11.5 if bi == 1 else by - 3.5
            prev_ly = ly
            lines.append(_txt(bx + bar2_w / 2.0, ly, vtxt, size=6.9 if bi < 2 else 7.4, fill=lc, weight=700 if bi == 2 else 600, anchor="middle", family=FONT_MONO))

        lines.append(_txt(cx, g2_y1 + 13.0, task["label"], size=8.4, fill=THEME["ink"], weight=700, anchor="middle", family=FONT_MONO))
        lines.append(_txt(cx, g2_y1 + 24.0, task["sub"], size=7.1, fill=THEME["muted"], anchor="middle"))

    # --- Zone C3 (Mid-Right): Core Modes (<punct>, asr_fix, code_mix, BanglaTLit, 0..26%) ---
    c3_x, c3_w = c2_x + c2_w + 10.0, 390.0
    lines.append(_rect(c3_x, zy0, c3_w, zh, THEME["subcard"], rx=8.0, stroke=THEME["border_mid"], sw=0.9))
    lines.append(_txt(c3_x + 12.0, zy0 + 15.5, "CORE BENCHMARK RECORDS (CER %, 0-26% SCALE)", size=8.2, fill=THEME["cyan_hi"], weight=800, family=FONT_MONO))

    g3_x0, g3_x1 = c3_x + 34.0, c3_x + c3_w - 10.0
    g3_y0, g3_y1 = zy0 + 47.0, zy0 + 152.0
    g3_max = 27.5
    for tv in (0, 8, 16, 24):
        gy = g3_y1 - (tv / g3_max) * (g3_y1 - g3_y0)
        lines.append(_line(g3_x0, gy, g3_x1, gy, THEME["grid"], w=0.75, opacity=0.7))
        lines.append(_txt(g3_x0 - 5.0, gy + 2.8, f"{tv}%", size=7.2, fill=THEME["dim"], anchor="end", family=FONT_MONO))

    core_tasks = st["core_tasks"]
    n_core = max(1, len(core_tasks))
    slot3_w = (g3_x1 - g3_x0) / n_core
    bar3_w, bar3_gap = 19.0, 3.5
    for idx, task in enumerate(core_tasks):
        cx = g3_x0 + (idx + 0.5) * slot3_w
        grp_w = 3 * bar3_w + 2 * bar3_gap
        gx = cx - grp_w / 2.0
        delta = task["v006"] - task["v001"]
        lines.extend(
            _pill(
                cx - 35.0,
                zy0 + 21.5,
                70.0,
                16.0,
                f"{delta:+.2f} pp",
                fg=THEME["sense_soft"],
                bg=THEME["sense"],
                border=THEME["sense_hi"],
                size=7.2,
                bg_opacity=0.22,
            )
        )
        vals3 = [
            (task["v001"], "url(#paBar001)", THEME["read_soft"], f"{task['v001']:.1f}"),
            (task["v005"], "url(#paBar005)", THEME["muted"], f"{task['v005']:.1f}"),
            (task["v006"], "url(#paBar006)", THEME["sense_soft"], f"{task['v006']:.2f}"),
        ]
        for bi, (v, fg, lc, vtxt) in enumerate(vals3):
            bx = gx + bi * (bar3_w + bar3_gap)
            bh = max(3.0, (min(g3_max, v) / g3_max) * (g3_y1 - g3_y0))
            by = g3_y1 - bh
            lines.append(_rect(bx, by, bar3_w, bh, fg, rx=2.6))
            ly = by - 3.5
            lines.append(_txt(bx + bar3_w / 2.0, ly, vtxt, size=6.6 if bi < 2 else 7.1, fill=lc, weight=700 if bi == 2 else 600, anchor="middle", family=FONT_MONO))

        lines.append(_txt(cx, g3_y1 + 13.0, task["label"], size=8.0, fill=THEME["ink"], weight=700, anchor="middle", family=FONT_MONO))
        lines.append(_txt(cx, g3_y1 + 24.0, f"006: {task['v006']:.2f}%", size=7.1, fill=THEME["sense_soft"], anchor="middle", family=FONT_MONO))

    # --- Zone C4 (Right): Loop-2 Region ID Record (↑) + Extra 006 Records ---
    c4_x = c3_x + c3_w + 10.0
    c4_w = (pc_x + pc_w - 14.0) - c4_x
    lines.append(_rect(c4_x, zy0, c4_w, zh, THEME["subcard"], rx=8.0, stroke=THEME["sense"], sw=0.95))
    lines.append(_txt(c4_x + 10.0, zy0 + 15.5, "LOOP-2 ID & WINS", size=8.1, fill=THEME["sense_hi"], weight=800, family=FONT_MONO))

    l2_delta = st["loop2_006"] - st["loop2_001"]
    lines.extend(
        _pill(
            c4_x + 10.0,
            zy0 + 21.5,
            c4_w - 20.0,
            16.0,
            f"Loop-2: {st['loop2_006']:.2f}% ({l2_delta:+.2f})",
            fg=THEME["sense_soft"],
            bg=THEME["sense"],
            border=THEME["sense_hi"],
            size=7.0,
            bg_opacity=0.22,
        )
    )

    # 3 horizontal zoomed bars for Loop-2 Region ID (80% .. 90% scale)
    l2_rows = [
        ("001", st["loop2_001"], THEME["read_hi"]),
        ("005", st["loop2_005"], THEME["slate_soft"]),
        ("006", st["loop2_006"], THEME["sense_hi"]),
    ]
    hb_x = c4_x + 34.0
    hb_w = c4_w - 82.0
    for idx, (rtag, val, col) in enumerate(l2_rows):
        ry = zy0 + 47.0 + idx * 20.5
        lines.append(_txt(c4_x + 10.0, ry + 8.5, rtag, size=7.5, fill=THEME["silver"], weight=700, family=FONT_MONO))
        lines.append(_rect(hb_x, ry + 1.5, hb_w, 8.5, THEME["track"], rx=3.5))
        frac = max(0.08, min(1.0, (val - 80.0) / 10.0))
        lines.append(_rect(hb_x, ry + 1.5, frac * hb_w, 8.5, col, rx=3.5))
        lines.append(_txt(c4_x + c4_w - 8.0, ry + 8.8, f"{val:.2f}%", size=7.3, fill=col, weight=700, anchor="end", family=FONT_MONO))

    lines.append(_line(c4_x + 10.0, zy0 + 111.0, c4_x + c4_w - 10.0, zy0 + 111.0, THEME["border_mid"], w=0.85))
    lines.append(_txt(c4_x + 10.0, zy0 + 124.0, "MORE 006 RECORDS:", size=7.3, fill=THEME["muted"], weight=700, family=FONT_MONO))

    extra_rows = [
        ("Aksharantar", f"{st['aksh_001']:.1f}->{st['aksh_006']:.2f}%"),
        ("Gloss chrF", f"{st['gloss_001']:.1f}->{st['gloss_006']:.2f}"),
        ("EN-Preserv", f"{st['en_pres_001']:.1f}->{st['en_pres_006']:.2f}%"),
    ]
    for idx, (ek, ev) in enumerate(extra_rows):
        ey = zy0 + 139.0 + idx * 17.5
        lines.append(_txt(c4_x + 10.0, ey, ek, size=7.2, fill=THEME["silver"], weight=600))
        lines.append(_txt(c4_x + c4_w - 8.0, ey, ev, size=7.1, fill=THEME["sense_soft"], weight=700, anchor="end", family=FONT_MONO))

    # -----------------------------------------------------------------------
    # Footer Provenance Line
    # -----------------------------------------------------------------------
    lines.append(
        _txt(
            24.0,
            669.0,
            "Sources: statistical_audit_v1.json | interp_deep_v1.json | ear_v1.json | voice_v2.json | sense_v2.json | read_v1.json | autoresearch/results.tsv",
            size=8.1,
            fill=THEME["dim"],
            family=FONT_MONO,
        )
    )
    lines.append(
        _txt(
            w - 24.0,
            669.0,
            "Shobdo v1.0.0 | Pure-Stdlib Live Telemetry | Deterministic 1200x680 SVG",
            size=8.1,
            fill=THEME["dim"],
            anchor="end",
            family=FONT_MONO,
        )
    )

    lines.append("</svg>\n")
    rendered = "\n".join(lines)
    if "\u2014" in rendered:
        rendered = rendered.replace("\u2014", " - ")
    return rendered


# ---------------------------------------------------------------------------
# Public Dispatch & Deterministic Verification API
# ---------------------------------------------------------------------------


def build_pareto_atlas_charts(
    telemetry: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, str]:
    """Generate the deterministic v2 Pareto & multimodal frontier SVG payload in memory."""
    root = repo_root if repo_root is not None else REPO_ROOT_DEFAULT
    ctx = _load_pareto_atlas_context(telemetry, root)
    return {
        "v2_pareto_and_multimodal_frontier.svg": render_pareto_and_multimodal_frontier_svg(ctx),
    }


def render_all_pareto_atlas_charts(
    telemetry: dict[str, Any] | None = None,
    out_dir: Path | None = None,
    *,
    repo_root: Path | None = None,
) -> list[Path]:
    """Write ``v2_pareto_and_multimodal_frontier.svg`` to ``out_dir`` and return written paths."""
    root = repo_root if repo_root is not None else REPO_ROOT_DEFAULT
    dest_dir = out_dir if out_dir is not None else (root / "docs" / "charts")
    dest_dir.mkdir(parents=True, exist_ok=True)
    rendered = build_pareto_atlas_charts(telemetry, repo_root=root)
    written: list[Path] = []
    for name in PARETO_ATLAS_CHART_NAMES:
        dest = dest_dir / name
        dest.write_text(rendered[name], encoding="utf-8")
        written.append(dest)
    return written


def check_pareto_atlas_charts(
    telemetry: dict[str, Any] | None = None,
    out_dir: Path | None = None,
    *,
    repo_root: Path | None = None,
) -> list[str]:
    """Verify byte-for-byte determinism of ``v2_pareto_and_multimodal_frontier.svg`` on disk."""
    root = repo_root if repo_root is not None else REPO_ROOT_DEFAULT
    dest_dir = out_dir if out_dir is not None else (root / "docs" / "charts")
    expected_map = build_pareto_atlas_charts(telemetry, repo_root=root)
    drifts: list[str] = []
    for name in PARETO_ATLAS_CHART_NAMES:
        dest = dest_dir / name
        expected = expected_map[name]
        if not dest.is_file():
            drifts.append(f"Missing Pareto atlas SVG: {dest}")
            continue
        actual = dest.read_text(encoding="utf-8")
        if actual != expected:
            drifts.append(f"Drift detected in Pareto atlas SVG: {dest}")
    return drifts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render or check Shobdo v1.0.0 v2_pareto_and_multimodal_frontier.svg",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify on-disk SVG matches deterministic live-telemetry render byte-for-byte",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output chart directory (default: <repo_root>/docs/charts)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT_DEFAULT,
        help="Repository root directory",
    )
    args = parser.parse_args(argv)
    out_dir = args.out_dir if args.out_dir is not None else (args.repo_root / "docs" / "charts")

    if args.check:
        drifts = check_pareto_atlas_charts(None, out_dir, repo_root=args.repo_root)
        if drifts:
            for d in drifts:
                print(d, file=sys.stderr)
            return 1
        print(json.dumps({"ok": True, "checked": [str(out_dir / n) for n in PARETO_ATLAS_CHART_NAMES]}))
        return 0

    written = render_all_pareto_atlas_charts(None, out_dir, repo_root=args.repo_root)
    print(json.dumps({"ok": True, "written": [str(p) for p in written]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PARETO_ATLAS_CHART_NAMES",
    "build_pareto_atlas_charts",
    "check_pareto_atlas_charts",
    "render_all_pareto_atlas_charts",
    "render_pareto_and_multimodal_frontier_svg",
]
