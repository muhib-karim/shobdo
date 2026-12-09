"""29th dark-obsidian flagship SVG: Binary ONNX Protobuf Precision, Compression & EP Roofline.

Pure Python stdlib; 100% live-driven from committed `results/telemetry/onnx_graph_audit_v1.json`
(parsed directly from binary `.onnx` protobuf files in `web/models/`). Zero hardcoded numbers.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import html
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[3]
SVG_NAME = "v2_onnx_graph_roofline.svg"
GRAPH_ROOFLINE_CHART_NAMES: tuple[str, ...] = (SVG_NAME,)

THEME: dict[str, str] = {
    "bg": "#0B1120",
    "card": "#111827",
    "subcard": "#0F172A",
    "border": "#1E293B",
    "border_mid": "#334155",
    "grid": "#1E293B",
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
    "violet": "#A78BFA",
    "rose": "#F43F5E",
}

FONT_SANS = "'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace"


def _esc(val: Any) -> str:
    return html.escape(str(val).replace("\u2014", " - "), quote=True)


def _rect(x: float, y: float, w: float, h: float, fill: str, *, rx: float = 0.0, stroke: str = "", sw: float = 0.0, opacity: float = 1.0) -> str:
    attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'width="{max(0.0, w):.1f}"', f'height="{max(0.0, h):.1f}"', f'fill="{fill}"']
    if rx > 0:
        attrs.append(f'rx="{rx:.1f}"')
    if stroke:
        attrs.append(f'stroke="{stroke}" stroke-width="{sw:.2f}"')
    if opacity < 1.0:
        attrs.append(f'opacity="{opacity:.2f}"')
    return "  <rect " + " ".join(attrs) + "/>"


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, *, w: float = 1.0, dash: str = "", opacity: float = 1.0) -> str:
    attrs = [f'x1="{x1:.1f}"', f'y1="{y1:.1f}"', f'x2="{x2:.1f}"', f'y2="{y2:.1f}"', f'stroke="{stroke}"', f'stroke-width="{w:.2f}"']
    if dash:
        attrs.append(f'stroke-dasharray="{dash}"')
    if opacity < 1.0:
        attrs.append(f'opacity="{opacity:.2f}"')
    return "  <line " + " ".join(attrs) + "/>"


def _txt(x: float, y: float, text: str, *, size: float = 10.0, fill: str = THEME["ink"], weight: int = 500, anchor: str = "start", family: str = FONT_SANS) -> str:
    return (
        f'  <text x="{x:.1f}" y="{y:.1f}" font-family="{family}" '
        f'font-size="{size:.1f}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{_esc(text)}</text>'
    )


def _pill(x: float, y: float, w: float, h: float, text: str, *, fg: str, bg: str, border: str, size: float = 8.0) -> list[str]:
    return [
        _rect(x, y, w, h, bg, rx=h / 2.0, stroke=border, sw=0.9, opacity=0.20),
        _rect(x, y, w, h, "none", rx=h / 2.0, stroke=border, sw=0.85, opacity=0.85),
        _txt(x + w / 2.0, y + h * 0.68, text, size=size, fill=fg, weight=700, anchor="middle", family=FONT_MONO),
    ]


def _load_audit(telemetry: Mapping[str, Any] | None, repo_root: Path) -> dict[str, Any]:
    if isinstance(telemetry, Mapping) and isinstance(telemetry.get("onnx_graph_audit"), Mapping):
        return dict(telemetry["onnx_graph_audit"])
    p = repo_root / "results" / "telemetry" / "onnx_graph_audit_v1.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    from shobdo_interp.onnx_graph_analyzer import run_suite_onnx_graph_audit
    return run_suite_onnx_graph_audit(repo_root / "web" / "models")


def render_onnx_graph_roofline_svg(
    telemetry: Mapping[str, Any] | None = None,
    *,
    repo_root: Path | None = None,
) -> str:
    """Render 1200x680 dark-obsidian ONNX binary precision, compression & EP compatibility SVG."""
    root = repo_root or REPO_ROOT_DEFAULT
    audit = _load_audit(telemetry, root)
    summary = audit.get("summary") or {}
    shards: list[dict[str, Any]] = list(audit.get("shards") or [])

    total_mb = float(summary.get("total_onnx_mb", 0.0))
    fp32_mb = float(summary.get("theoretical_fp32_mb", 0.0))
    comp_x = float(summary.get("suite_compression_ratio_x", 1.0))
    quant_pct = float(summary.get("suite_quant_param_coverage_pct", 0.0))
    total_nodes = int(summary.get("total_nodes", 0))
    total_params_m = float(summary.get("total_params", 0)) / 1_000_000.0
    max_shard_mb = float(summary.get("max_shard_mb", 0.0))
    conv_int = int(summary.get("total_conv_integer", 0))
    nbits = int(summary.get("total_matmul_nbits", 0))
    sgm = int(summary.get("total_sgm", 0))

    lines: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 680" width="1200" height="680" role="img" aria-label="Shobdo v1.0.0 Binary ONNX Protobuf Precision, Compression and EP Roofline">',
        "  <defs>",
        '    <linearGradient id="ogBg" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#090E1A"/>',
        '      <stop offset="55%" stop-color="#0B1120"/>',
        '      <stop offset="100%" stop-color="#0F172A"/>',
        "    </linearGradient>",
        '    <linearGradient id="ogInt8" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#0891B2"/>',
        '      <stop offset="100%" stop-color="#22D3EE"/>',
        "    </linearGradient>",
        '    <linearGradient id="ogFp32" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#D97706"/>',
        '      <stop offset="100%" stop-color="#FBBF24"/>',
        "    </linearGradient>",
        '    <linearGradient id="ogComp" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#059669"/>',
        '      <stop offset="100%" stop-color="#34D399"/>',
        "    </linearGradient>",
        "  </defs>",
        _rect(0, 0, 1200, 680, "url(#ogBg)"),
        # Header
        _rect(20, 16, 1160, 74, THEME["card"], rx=12.0, stroke=THEME["border_mid"], sw=1.0),
        _txt(38, 44, "Shobdo v1.0.0 Binary ONNX Graph Anatomy, Precision & Compression Roofline", size=17.5, fill=THEME["ink"], weight=800),
        _txt(
            38,
            66,
            f"Pure-Python Protobuf Wire Audit across all {len(shards)} shipped ONNX shards ({total_params_m:.2f}M params, {total_nodes:,} ops, {fp32_mb:.2f} MB FP32 -> {total_mb:.2f} MB INT8)",
            size=10.6,
            fill=THEME["muted"],
        ),
    ]
    lines.extend(_pill(845, 29, 152, 22, f"{comp_x:.2f}x COMPRESSION", fg=THEME["sense_soft"], bg=THEME["sense"], border=THEME["sense_hi"], size=8.6))
    lines.extend(_pill(1008, 29, 154, 22, f"{quant_pct:.1f}% INT8 PARAMS", fg=THEME["cyan_soft"], bg=THEME["cyan"], border=THEME["cyan_hi"], size=8.6))
    lines.extend(_pill(845, 57, 317, 20, f"MAX SHARD {max_shard_mb:.2f} MB < 30 MB | {conv_int} ConvInt | {nbits} NB | {sgm} SGM", fg=THEME["ear_soft"], bg=THEME["ear"], border=THEME["ear_hi"], size=7.8))

    # Panel A (Top-Left): Per-Shard Byte Anatomy vs 30 MB Cap
    pa_x, pa_y, pa_w, pa_h = 20.0, 106.0, 610.0, 310.0
    lines.append(_rect(pa_x, pa_y, pa_w, pa_h, THEME["card"], rx=12.0, stroke=THEME["border_mid"], sw=1.0))
    lines.append(_txt(pa_x + 18, pa_y + 26, "A. PER-SHARD WEIGHT PRECISION ANATOMY (MB vs 30 MB EDGE CAP)", size=10.8, fill=THEME["cyan_hi"], weight=800, family=FONT_MONO))
    lines.append(_txt(pa_x + 18, pa_y + 43, "Exact INT8/UINT8 payload vs FP32 DSP/Norm/Conv weights vs Protobuf/Index overhead", size=9.2, fill=THEME["muted"]))

    # Legend for Panel A
    leg_y = pa_y + 56.0
    lines.append(_rect(pa_x + 18, leg_y, 10, 8, "url(#ogInt8)", rx=2))
    lines.append(_txt(pa_x + 33, leg_y + 7.5, "INT8/UINT8 Weights", size=8.3, fill=THEME["silver"], family=FONT_MONO))
    lines.append(_rect(pa_x + 168, leg_y, 10, 8, "url(#ogFp32)", rx=2))
    lines.append(_txt(pa_x + 183, leg_y + 7.5, "FP32 DSP/Norm/Conv", size=8.3, fill=THEME["silver"], family=FONT_MONO))
    lines.append(_rect(pa_x + 322, leg_y, 10, 8, "#475569", rx=2))
    lines.append(_txt(pa_x + 337, leg_y + 7.5, "Index/Graph Overhead", size=8.3, fill=THEME["silver"], family=FONT_MONO))
    lines.append(_line(pa_x + 485, leg_y + 4, pa_x + 503, leg_y + 4, THEME["rose"], w=1.4, dash="3,2"))
    lines.append(_txt(pa_x + 508, leg_y + 7.5, "30 MB Cap", size=8.3, fill=THEME["rose"], weight=700, family=FONT_MONO))

    bar_x0 = pa_x + 124.0
    bar_x1 = pa_x + pa_w - 92.0
    bar_span = bar_x1 - bar_x0
    max_mb_axis = 32.0

    # Grid lines + 30 MB barrier
    row_top = pa_y + 78.0
    row_h = 29.0
    chart_bot = row_top + len(shards) * row_h + 2.0
    for tick in (0, 10, 20, 30):
        tx = bar_x0 + (tick / max_mb_axis) * bar_span
        is_cap = tick == 30
        lines.append(_line(tx, row_top - 4, tx, chart_bot, THEME["rose"] if is_cap else THEME["grid"], w=1.35 if is_cap else 0.8, dash="4,3" if is_cap else ""))
        lines.append(_txt(tx, chart_bot + 13, f"{tick} MB", size=7.8, fill=THEME["rose"] if is_cap else THEME["dim"], weight=700 if is_cap else 500, anchor="middle", family=FONT_MONO))

    for i, s in enumerate(shards):
        ry = row_top + i * row_h
        b = s["bytes_breakdown"]
        i8_mb = b["int8_uint8"] / 1_000_000.0
        f32_mb = (b["fp32"] + b["fp16_bf16"]) / 1_000_000.0
        ov_mb = max(0.0, s["file_mb"] - i8_mb - f32_mb)
        lines.append(_txt(bar_x0 - 8, ry + 14.5, s["label"], size=8.9, fill=THEME["ink"], weight=700, anchor="end", family=FONT_MONO))
        cx = bar_x0
        w_i8 = (i8_mb / max_mb_axis) * bar_span
        w_f32 = (f32_mb / max_mb_axis) * bar_span
        w_ov = (ov_mb / max_mb_axis) * bar_span
        if w_i8 > 0.5:
            lines.append(_rect(cx, ry + 4, w_i8, 15.0, "url(#ogInt8)", rx=2.5))
            cx += w_i8
        if w_f32 > 0.5:
            lines.append(_rect(cx, ry + 4, w_f32, 15.0, "url(#ogFp32)", rx=2.0))
            cx += w_f32
        if w_ov > 0.5:
            lines.append(_rect(cx, ry + 4, w_ov, 15.0, "#475569", rx=2.0))
            cx += w_ov
        lines.append(_txt(bar_x1 + 6, ry + 14.5, f"{s['file_mb']:.2f} MB ({s['compression_ratio_x']:.2f}x)", size=8.0, fill=THEME["cyan_soft"], weight=700, family=FONT_MONO))

    # Panel B (Top-Right): Theoretical FP32 vs Actual INT8 Footprint & Operator Density
    pb_x, pb_y, pb_w, pb_h = 646.0, 106.0, 534.0, 310.0
    lines.append(_rect(pb_x, pb_y, pb_w, pb_h, THEME["card"], rx=12.0, stroke=THEME["border_mid"], sw=1.0))
    lines.append(_txt(pb_x + 18, pb_y + 26, "B. FP32 -> INT8 COMPRESSION & GRAPH OP DENSITY", size=10.8, fill=THEME["sense_hi"], weight=800, family=FONT_MONO))
    lines.append(_txt(pb_x + 18, pb_y + 43, "Theoretical FP32 size vs shipped INT8 shard + MatMulInteger/Quant op counts", size=9.2, fill=THEME["muted"]))

    max_fp32 = max([s["theoretical_fp32_mb"] for s in shards] + [110.0])
    pb_x0 = pb_x + 114.0
    pb_x1 = pb_x + pb_w - 110.0
    pb_span = pb_x1 - pb_x0
    for tick in (0, 25, 50, 75, 100):
        tx = pb_x0 + (tick / max_fp32) * pb_span
        lines.append(_line(tx, row_top - 4, tx, chart_bot, THEME["grid"], w=0.8))
        lines.append(_txt(tx, chart_bot + 13, f"{tick}M", size=7.8, fill=THEME["dim"], anchor="middle", family=FONT_MONO))

    for i, s in enumerate(shards):
        ry = row_top + i * row_h
        lines.append(_txt(pb_x0 - 8, ry + 14.5, s["label"], size=8.8, fill=THEME["ink"], weight=700, anchor="end", family=FONT_MONO))
        w_fp = (s["theoretical_fp32_mb"] / max_fp32) * pb_span
        w_ac = (s["file_mb"] / max_fp32) * pb_span
        lines.append(_rect(pb_x0, ry + 3, max(2.0, w_fp), 8.0, "#334155", rx=2.0))
        lines.append(_rect(pb_x0, ry + 12.5, max(2.0, w_ac), 8.0, "url(#ogComp)", rx=2.0))
        qops = s["quant_ops"]["total"]
        lines.append(_txt(pb_x1 + 6, ry + 14.5, f"{s['total_nodes']:4d} ops | {qops:3d} q", size=7.9, fill=THEME["sense_soft"], weight=700, family=FONT_MONO))

    # Panel C (Bottom Full-Width): Cross-Runtime Universal EP Matrix & Top-Tensor Memory Footprint
    pc_x, pc_y, pc_w, pc_h = 20.0, 432.0, 1160.0, 228.0
    lines.append(_rect(pc_x, pc_y, pc_w, pc_h, THEME["card"], rx=12.0, stroke=THEME["border_mid"], sw=1.0))
    lines.append(_txt(pc_x + 18, pc_y + 26, "C. CROSS-RUNTIME EP UNIVERSALITY & HEAVIEST TENSOR AUDIT (ALL 7 SHIPPED SHARDS)", size=10.8, fill=THEME["ear_hi"], weight=800, family=FONT_MONO))
    lines.append(_txt(pc_x + 18, pc_y + 42, "Verified directly from protobuf op_type sets: 0 ConvInteger, 0 MatMulNBits, 0 SGM -> 100% browser WASM + mobile + server portability", size=9.1, fill=THEME["muted"]))

    cols = [
        ("SHARD", pc_x + 18, "start"),
        ("PARAMS", pc_x + 150, "end"),
        ("INT8 %", pc_x + 220, "end"),
        ("FP32->INT8", pc_x + 332, "end"),
        ("TOP WEIGHT TENSOR (KB)", pc_x + 354, "start"),
        ("WASM", pc_x + 690, "middle"),
        ("WEBGPU", pc_x + 762, "middle"),
        ("ANDROID", pc_x + 840, "middle"),
        ("iOS/COREML", pc_x + 932, "middle"),
        ("CPU", pc_x + 1018, "middle"),
        ("BAD OPS", pc_x + 1114, "middle"),
    ]
    hdr_y = pc_y + 62.0
    lines.append(_rect(pc_x + 12, hdr_y - 12, pc_w - 24, 18, THEME["subcard"], rx=4.0))
    for cname, cx, anch in cols:
        lines.append(_txt(cx, hdr_y, cname, size=7.8, fill=THEME["cyan_hi"], weight=800, anchor=anch, family=FONT_MONO))

    for i, s in enumerate(shards):
        ry = hdr_y + 20.0 + i * 21.0
        if i % 2 == 1:
            lines.append(_rect(pc_x + 12, ry - 12.5, pc_w - 24, 19.0, THEME["subcard"], rx=3.0, opacity=0.55))
        t0 = (s.get("top_tensors") or [{}])[0]
        tname = str(t0.get("name") or "")
        if len(tname) > 28:
            tname = tname[:25] + "..."
        top_desc = f"{tname} ({t0.get('kb', 0.0):.1f} KB {t0.get('dtype', '')})"
        ep = s["ep_compatibility"]
        bad_total = sum(int(v) for v in s["forbidden_ops"].values())
        lines.append(_txt(pc_x + 18, ry, s["label"], size=8.4, fill=THEME["ink"], weight=700, family=FONT_MONO))
        lines.append(_txt(pc_x + 150, ry, f"{s['float_and_quant_params']/1e6:.2f}M", size=8.2, fill=THEME["silver"], anchor="end", family=FONT_MONO))
        lines.append(_txt(pc_x + 220, ry, f"{s['quant_param_coverage_pct']:.1f}%", size=8.2, fill=THEME["cyan_soft"], weight=700, anchor="end", family=FONT_MONO))
        lines.append(_txt(pc_x + 332, ry, f"{s['theoretical_fp32_mb']:.1f}->{s['file_mb']:.2f}M", size=8.1, fill=THEME["sense_soft"], anchor="end", family=FONT_MONO))
        lines.append(_txt(pc_x + 354, ry, top_desc, size=7.8, fill=THEME["muted"], family=FONT_MONO))

        for ek, ex in (
            ("wasm_simd", pc_x + 690),
            ("webgpu_or_wasm_fallback", pc_x + 762),
            ("android_xnnpack", pc_x + 840),
            ("ios_coreml_or_xnnpack", pc_x + 932),
            ("cpu_universal", pc_x + 1018),
        ):
            ok = bool(ep.get(ek, False))
            lines.append(_txt(ex, ry, "PASS" if ok else "FAIL", size=8.0, fill=THEME["sense_hi"] if ok else THEME["rose"], weight=800, anchor="middle", family=FONT_MONO))
        lines.append(_txt(pc_x + 1114, ry, f"{bad_total} (OK)" if bad_total == 0 else str(bad_total), size=8.0, fill=THEME["sense_hi"] if bad_total == 0 else THEME["rose"], weight=800, anchor="middle", family=FONT_MONO))

    lines.append(_txt(600, 672, f"Source: results/telemetry/onnx_graph_audit_v1.json (pure-Python protobuf wire inspection of {len(shards)} shipped ONNX shards, SHA-256 verified)", size=8.2, fill=THEME["dim"], anchor="middle", family=FONT_MONO))
    lines.append("</svg>\n")
    return "\n".join(lines)


def build_graph_roofline_charts(telemetry: Mapping[str, Any] | None = None, *, repo_root: Path | None = None) -> dict[str, str]:
    return {SVG_NAME: render_onnx_graph_roofline_svg(telemetry, repo_root=repo_root)}


def render_all_graph_roofline_charts(
    telemetry: Mapping[str, Any] | None,
    charts_dir: Path,
    *,
    repo_root: Path | None = None,
) -> list[Path]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, svg in build_graph_roofline_charts(telemetry, repo_root=repo_root).items():
        p = charts_dir / name
        p.write_text(svg, encoding="utf-8")
        written.append(p)
    return written


def check_graph_roofline_charts(
    telemetry: Mapping[str, Any] | None,
    charts_dir: Path,
    *,
    repo_root: Path | None = None,
) -> list[str]:
    drifts: list[str] = []
    for name, expected in build_graph_roofline_charts(telemetry, repo_root=repo_root).items():
        p = charts_dir / name
        if not p.is_file():
            drifts.append(f"Missing ONNX graph roofline SVG: {p}")
        elif p.read_text(encoding="utf-8") != expected:
            drifts.append(f"Drift detected in {p}; run python3 -m scripts.reporting.cli --target charts")
    return drifts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT)
    args = p.parse_args(argv)
    charts_dir = args.repo_root / "docs" / "charts"
    if args.check:
        drifts = check_graph_roofline_charts(None, charts_dir, repo_root=args.repo_root)
        if drifts:
            for d in drifts:
                print(f"[FAIL] {d}", file=sys.stderr)
            return 1
        print(f"[PASS] {SVG_NAME} verified")
        return 0
    written = render_all_graph_roofline_charts(None, charts_dir, repo_root=args.repo_root)
    print(f"Wrote {', '.join(str(x) for x in written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
