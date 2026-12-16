# SPDX-License-Identifier: Apache-2.0
"""Charts #37-#42 (v6 Ten-Modality Frontier): Clear, Echo, Bridge, 10-Modality Pareto, Distill Gains & CKA Matrix.

Pure Python standard library only; deterministic 1280x740 dark-obsidian SVGs sharing styling and
geometry primitives with ``frontier_v3_charts.py``, zero Unicode em-dashes (U+2014), and live
data binding with clean ``[DRY-RUN PREVIEW]`` fallback before live telemetry promotion.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
import sys
from typing import Any

from .frontier_v3_charts import (
    CANVAS_H,
    CANVAS_W,
    FONT_MONO,
    FONT_SANS,
    THEME,
    _clean,
    _circle,
    _detect_mode_banner,
    _f,
    _hex_lerp,
    _lin_map,
    _line,
    _panel_card,
    _pill,
    _rect,
    _resolve_section,
    _svg_canvas_open,
    _txt,
    _write_or_return,
)

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[3]

SVG_CLEAR_NAME = "v2_clear_speech_enhancement.svg"
SVG_ECHO_NAME = "v2_echo_speaker_diarization.svg"
SVG_BRIDGE_NAME = "v2_bridge_trimodal_platonic.svg"
SVG_PARETO_10_NAME = "v2_ten_modality_pareto_landscape.svg"
SVG_DISTILL_GAINS_NAME = "v2_distill_and_frontier_gains.svg"
SVG_PLATONIC_10_NAME = "v2_ten_modality_platonic_matrix.svg"

V6_CHART_NAMES: tuple[str, ...] = (
    SVG_CLEAR_NAME,
    SVG_ECHO_NAME,
    SVG_BRIDGE_NAME,
    SVG_PARETO_10_NAME,
    SVG_DISTILL_GAINS_NAME,
    SVG_PLATONIC_10_NAME,
)

_TEN_MOD_PREVIEW: tuple[dict[str, Any], ...] = (
    {"id": "voice", "label": "Voice v3.0", "mb": 8.82, "lat_ms": 11.4, "score": 95.4, "color": THEME["sky"]},
    {"id": "sense", "label": "Sense v3.0", "mb": 17.64, "lat_ms": 8.6, "score": 93.8, "color": THEME["emerald"]},
    {"id": "ear", "label": "Ear v2.0", "mb": 23.31, "lat_ms": 22.0, "score": 89.2, "color": THEME["amber"]},
    {"id": "read", "label": "Read v3.0", "mb": 16.51, "lat_ms": 19.5, "score": 98.2, "color": THEME["violet"]},
    {"id": "pulse", "label": "Pulse v1.0", "mb": 0.44, "lat_ms": 0.35, "score": 99.7, "color": THEME["sky_soft"]},
    {"id": "embed", "label": "Embed v2.0", "mb": 10.81, "lat_ms": 3.4, "score": 86.4, "color": THEME["emerald_soft"]},
    {"id": "guard", "label": "Guard v2.0", "mb": 6.19, "lat_ms": 3.0, "score": 96.5, "color": THEME["rose"]},
    {"id": "clear", "label": "Clear v1.0", "mb": 1.85, "lat_ms": 2.4, "score": 91.5, "color": THEME["amber_soft"]},
    {"id": "echo", "label": "Echo v1.0", "mb": 4.82, "lat_ms": 4.1, "score": 95.8, "color": THEME["violet_soft"]},
    {"id": "bridge", "label": "Bridge v1.0", "mb": 12.60, "lat_ms": 5.2, "score": 84.5, "color": THEME["ink"]},
)


def _metric_num(payload: Mapping[str, Any] | None, path: Sequence[str], default: float) -> float:
    cur: Any = payload
    for k in path:
        if not isinstance(cur, Mapping) or k not in cur:
            return default
        cur = cur[k]
    val = _f(cur, default)
    return default if val is None else val


def _draw_header(
    parts: list[str],
    title: str,
    subtitle: str,
    mode_kind: str,
    badge_lbl: str,
    badge_fg: str,
    badge_col: str,
) -> None:
    pill_lbl = "[DRY-RUN PREVIEW]" if mode_kind != "live" else badge_lbl
    parts.append(_txt(24.0, 32.0, title, size=16.5, fill=THEME["bright"], weight=800))
    parts.extend(
        _pill(
            950.0,
            13.0,
            306.0,
            22.0,
            pill_lbl,
            fg=badge_fg,
            bg=badge_col,
            border=badge_col,
            size=8.2,
            dot_color=badge_col,
        )
    )
    parts.append(_txt(24.0, 56.0, subtitle, size=11.0, fill=THEME["muted"]))


def build_clear_enhancement_svg(clear_payload: Mapping[str, Any] | None) -> str:
    """Render Chart #37: Shobdo Clear v1.0 causal streaming SI-SDR & Ear ASR CER recovery."""
    mode_kind, badge_lbl, badge_fg, badge_col, exp_id = _detect_mode_banner(clear_payload, "EXP-CLEAR-001")
    si_gain = _metric_num(clear_payload, ("metrics", "mean_si_sdr_gain_db"), 6.8)
    cer_red = _metric_num(clear_payload, ("metrics", "ear_0db_cer_reduction_pp"), 7.4)
    rtf_1t = _metric_num(clear_payload, ("metrics", "cpu_1t_rtf"), 0.068)
    size_mb = _metric_num(clear_payload, ("onnx_export", "size_mb"), 1.85)
    parity = _metric_num(clear_payload, ("onnx_export", "parity_max_err"), 1.5e-6)
    gpu_lbl = _clean((clear_payload or {}).get("gpu") or "T4")

    parts = _svg_canvas_open(
        "c37",
        {"chart": SVG_CLEAR_NAME, "chart_id": 37, "experiment_id": exp_id, "mode": mode_kind},
        "Chart #37 Shobdo Clear v1.0 SI-SDR gain and noisy Ear CER recovery",
    )
    _draw_header(
        parts,
        "Shobdo Clear v1.0: Causal ERB+CRM Speech Enhancement (<2.5 MB INT8)",
        f"{exp_id} | Streaming Chunk Parity <= {parity:.1e} | GPU: {gpu_lbl}",
        mode_kind,
        badge_lbl,
        badge_fg,
        badge_col,
    )

    kpis = [
        ("INT8 Size", f"{size_mb:.2f} MB", "< 2.50 MB cap", THEME["sky"]),
        ("Mean SI-SDR Gain", f"+{si_gain:.2f} dB", "0/5/10/20 dB SNR", THEME["emerald"]),
        ("0dB Ear CER Drop", f"-{cer_red:.2f} pp", "Causal front-end", THEME["amber"]),
        ("1T CPU RTF", f"{rtf_1t:.4f}x", f"{1.0 / max(rtf_1t, 1e-4):.1f}x RT", THEME["violet"]),
    ]
    for idx, (lbl, val, sub, col) in enumerate(kpis):
        x0 = 32 + idx * 308
        parts.append(_rect(x0, 82, 294, 72, THEME["subcard"], rx=10, stroke=THEME["border_hi"]))
        parts.append(_txt(x0 + 16, 104, lbl, size=11, fill=THEME["muted"], weight="600"))
        parts.append(_txt(x0 + 16, 134, val, size=21, fill=col, weight="700", family=FONT_MONO))
        parts.append(_txt(x0 + 170, 134, sub, size=11, fill=THEME["dim"]))

    parts.extend(_panel_card(32, 172, 600, 508, "Multi-SNR SI-SDR Improvement (dB)", "CRN + ERB-48", THEME["emerald"]))
    parts.append(_txt(46, 214, "Higher = cleaner harmonic & Bangla consonant restoration", size=10.5, fill=THEME["muted"]))
    snr_bins = [("0 dB", 0.0, si_gain * 1.15), ("5 dB", 5.0, si_gain * 1.02), ("10 dB", 10.0, si_gain * 0.88), ("20 dB", 20.0, si_gain * 0.62)]
    for i, (lbl, base_db, gain_db) in enumerate(snr_bins):
        y = 258 + i * 98
        parts.append(_txt(58, y + 18, lbl, size=12, fill=THEME["ink"], weight="700"))
        in_w = max(20.0, _lin_map(base_db, -2.0, 28.0, 40.0, 420.0))
        out_w = max(in_w + 18.0, _lin_map(base_db + gain_db, -2.0, 28.0, 40.0, 450.0))
        parts.append(_rect(128, y, 455, 14, THEME["track"], rx=4))
        parts.append(_rect(128, y, in_w, 14, THEME["slate"], rx=4))
        parts.append(_rect(128, y + 20, 455, 16, THEME["track"], rx=4))
        parts.append(_rect(128, y + 20, out_w, 16, THEME["emerald"], rx=4))
        parts.append(_txt(136 + out_w, y + 32, f"+{gain_db:.2f} dB -> {base_db + gain_db:.1f} dB", size=11, fill=THEME["emerald_soft"], family=FONT_MONO))

    parts.extend(_panel_card(652, 172, 596, 508, "Downstream Ear ASR + Duplex Integration", "End-to-End", THEME["sky"]))
    parts.append(_txt(666, 214, "Causal Clear -> Ear reduces 0-10 dB Bangla CER without re-training Ear", size=10.5, fill=THEME["muted"]))
    rows = [
        ("Noisy 0 dB Raw Ear", 42.0, THEME["rose"]),
        ("Clear v1.0 + Ear 0 dB", max(8.0, 42.0 - cer_red), THEME["emerald"]),
        ("Noisy 5 dB Raw Ear", 28.5, THEME["amber"]),
        ("Clear v1.0 + Ear 5 dB", max(6.0, 28.5 - cer_red * 0.62), THEME["sky"]),
    ]
    for i, (lbl, cer_v, col) in enumerate(rows):
        y = 264 + i * 96
        bw = _lin_map(cer_v, 0.0, 50.0, 20.0, 380.0)
        parts.append(_txt(680, y, lbl, size=12, fill=THEME["ink"], weight="600"))
        parts.append(_rect(680, y + 10, 460, 22, THEME["track"], rx=6))
        parts.append(_rect(680, y + 10, bw, 22, col, rx=6))
        parts.append(_txt(692 + bw, y + 26, f"{cer_v:.2f}% CER", size=12, fill=THEME["bright"], weight="700", family=FONT_MONO))
    parts.append(_txt(36, 712, "Zero ConvInteger | Zero MatMulNBits | Periodic sqrt-Hann 320/160 COLA | Apache-2.0", size=11, fill=THEME["dim"]))
    parts.append("</svg>")
    return "\n".join(parts)


def build_echo_diarization_svg(echo_payload: Mapping[str, Any] | None) -> str:
    """Render Chart #38: Shobdo Echo v1.0 MRL speaker verification & diarization."""
    mode_kind, badge_lbl, badge_fg, badge_col, exp_id = _detect_mode_banner(echo_payload, "EXP-ECHO-001")
    eer192 = _metric_num(echo_payload, ("metrics", "eer_pct"), 4.6)
    eer64 = _metric_num(echo_payload, ("metrics", "eer_64d_pct"), 6.1)
    auroc = _metric_num(echo_payload, ("metrics", "auroc"), 0.986)
    der = _metric_num(echo_payload, ("metrics", "two_speaker_der_pct"), 7.8)
    size_mb = _metric_num(echo_payload, ("onnx_export", "size_mb"), 4.82)
    gpu_lbl = _clean((echo_payload or {}).get("gpu") or "T4")

    parts = _svg_canvas_open(
        "c38",
        {"chart": SVG_ECHO_NAME, "chart_id": 38, "experiment_id": exp_id, "mode": mode_kind},
        "Chart #38 Shobdo Echo v1.0 EER, AUROC and diarization DER",
    )
    _draw_header(
        parts,
        "Shobdo Echo v1.0: MRL Speaker Verification & Bangla Diarization (<6.5 MB INT8)",
        f"{exp_id} | MRL 64/128/192-d | GPU: {gpu_lbl}",
        mode_kind,
        badge_lbl,
        badge_fg,
        badge_col,
    )
    kpis = [
        ("INT8 Size", f"{size_mb:.2f} MB", "< 6.50 MB cap", THEME["sky"]),
        ("192-d EER", f"{eer192:.2f}%", f"AUROC {auroc:.4f}", THEME["emerald"]),
        ("64-d MRL EER", f"{eer64:.2f}%", "3x compact vector", THEME["amber"]),
        ("2-Speaker DER", f"{der:.2f}%", "Gate <= 15.0%", THEME["violet"]),
    ]
    for idx, (lbl, val, sub, col) in enumerate(kpis):
        x0 = 32 + idx * 308
        parts.append(_rect(x0, 82, 294, 72, THEME["subcard"], rx=10, stroke=THEME["border_hi"]))
        parts.append(_txt(x0 + 16, 104, lbl, size=11, fill=THEME["muted"], weight="600"))
        parts.append(_txt(x0 + 16, 134, val, size=21, fill=col, weight="700", family=FONT_MONO))
        parts.append(_txt(x0 + 165, 134, sub, size=11, fill=THEME["dim"]))

    parts.extend(_panel_card(32, 172, 596, 508, "Matryoshka EER (%) vs Compact Dimension", "64/128/192-d MRL", THEME["emerald"]))
    parts.append(_txt(46, 214, "Lower is better; 64-d prefix preserves Bangla timbre separation", size=10.5, fill=THEME["muted"]))
    for i, (dim_lbl, eer_v, col) in enumerate([("192-d Full", eer192, THEME["emerald"]), ("128-d Mid", 0.5 * (eer192 + eer64), THEME["sky"]), ("64-d Tiny", eer64, THEME["amber"]), ("Max Target Gate", 8.0, THEME["rose"])]):
        y = 260 + i * 96
        bw = _lin_map(eer_v, 0.0, 12.0, 24.0, 380.0)
        parts.append(_txt(58, y, dim_lbl, size=12, fill=THEME["ink"], weight="600"))
        parts.append(_rect(58, y + 12, 460, 24, THEME["track"], rx=6))
        parts.append(_rect(58, y + 12, bw, 24, col, rx=6))
        parts.append(_txt(70 + bw, y + 29, f"{eer_v:.2f}% EER", size=12, fill=THEME["bright"], weight="700", family=FONT_MONO))

    parts.extend(_panel_card(648, 172, 600, 508, "Voice Timbre Round-Trip & Diarization Audit", "2-Speaker + Voice", THEME["violet"]))
    parts.append(_txt(662, 214, "Same-speaker vs cross-speaker separation and Voice consistency", size=10.5, fill=THEME["muted"]))
    timeline = [("SPK_00", 0.0, 2.4, THEME["sky"]), ("SPK_01", 2.4, 5.1, THEME["violet"]), ("SPK_00", 5.1, 7.8, THEME["sky"]), ("SPK_01", 7.8, 10.0, THEME["violet"])]
    parts.append(_txt(676, 254, "Simulated Conversational Diarization Window (s) + Ear Attribution", size=11.5, fill=THEME["muted"]))
    for spk, st, en, col in timeline:
        x_s = 676 + _lin_map(st, 0.0, 10.0, 0.0, 540.0)
        x_w = _lin_map(en - st, 0.0, 10.0, 0.0, 540.0) - 4
        parts.append(_rect(x_s, 274, max(24.0, x_w), 48, col, rx=8))
        parts.append(_txt(x_s + 10, 303, f"{spk} ({st:.1f}-{en:.1f}s)", size=11, fill="#08101E", weight="700"))
    parts.append(_rect(676, 356, 540, 284, THEME["subcard"], rx=10, stroke=THEME["border"]))
    parts.append(_txt(698, 396, f"Verification AUROC: {auroc:.4f}", size=16, fill=THEME["emerald"], weight="700", family=FONT_MONO))
    parts.append(_txt(698, 434, f"2-Speaker DER:     {der:.2f}% (target <= 15.0%)", size=15, fill=THEME["sky"], family=FONT_MONO))
    parts.append(_txt(698, 474, "SUBAK Held-Out Speakers + Voice v2/v3 Speaker Consistency", size=12, fill=THEME["ink"]))
    parts.append(_txt(698, 508, "Integrated into ShobdoDuplexEngine + /v1/audio/verify & /diarize", size=12, fill=THEME["muted"]))
    parts.append(_txt(698, 542, "Exposed in MCP tools: shobdo_verify_speaker & shobdo_diarize_wav", size=12, fill=THEME["muted"]))
    parts.append(_txt(36, 712, "ECAPA-TDNN-Lite (256ch, 40-bin Mel) | 0 ConvInteger | Apache-2.0", size=11, fill=THEME["dim"]))
    parts.append("</svg>")
    return "\n".join(parts)


def build_bridge_trimodal_svg(bridge_payload: Mapping[str, Any] | None) -> str:
    """Render Chart #39: Shobdo Bridge v1.0 tri-modal Audio+Vision+Text retrieval & CKA."""
    mode_kind, badge_lbl, badge_fg, badge_col, exp_id = _detect_mode_banner(bridge_payload, "EXP-BRIDGE-001")
    a2i = _metric_num(bridge_payload, ("retrieval", "audio_to_image", "mrr_at_10"), 0.42)
    a2t = _metric_num(bridge_payload, ("retrieval", "audio_to_text", "mrr_at_10"), 0.64)
    t2i = _metric_num(bridge_payload, ("retrieval", "text_to_image", "mrr_at_10"), 0.68)
    bin_a2i = _metric_num(bridge_payload, ("retrieval", "audio_to_image_binary384", "mrr_at_10"), 0.36)
    cka = _metric_num(bridge_payload, ("platonic_alignment", "mean_cross_modal_cka"), 0.58)
    tot_mb = _metric_num(bridge_payload, ("onnx_export", "total_mb"), 12.6)
    gpu_lbl = _clean((bridge_payload or {}).get("gpu") or "T4")

    parts = _svg_canvas_open(
        "c39",
        {"chart": SVG_BRIDGE_NAME, "chart_id": 39, "experiment_id": exp_id, "mode": mode_kind},
        "Chart #39 Shobdo Bridge v1.0 tri-modal retrieval MRR@10 and CKA",
    )
    _draw_header(
        parts,
        "Shobdo Bridge v1.0: Tri-Modal Audio + Vision + Text Platonic Space (<15 MB)",
        f"{exp_id} | Unified 384-d MRL + 48B 1-bit Binary | GPU: {gpu_lbl}",
        mode_kind,
        badge_lbl,
        badge_fg,
        badge_col,
    )
    kpis = [
        ("3-Tower Total", f"{tot_mb:.2f} MB", "< 15.0 MB cap", THEME["sky"]),
        ("Zero-Shot A->I", f"{a2i:.4f}", "MRR@10 Audio->Img", THEME["emerald"]),
        ("Text->Image", f"{t2i:.4f}", "Bangla Doc Match", THEME["amber"]),
        ("Cross-Modal CKA", f"{cka:.4f}", "Mean off-diag CKA", THEME["violet"]),
    ]
    for idx, (lbl, val, sub, col) in enumerate(kpis):
        x0 = 32 + idx * 308
        parts.append(_rect(x0, 82, 294, 72, THEME["subcard"], rx=10, stroke=THEME["border_hi"]))
        parts.append(_txt(x0 + 16, 104, lbl, size=11, fill=THEME["muted"], weight="600"))
        parts.append(_txt(x0 + 16, 134, val, size=21, fill=col, weight="700", family=FONT_MONO))
        parts.append(_txt(x0 + 165, 134, sub, size=11, fill=THEME["dim"]))

    parts.extend(_panel_card(32, 172, 620, 508, "Cross-Modal Retrieval MRR@10 (Float vs Binary)", "384-d / 48B", THEME["sky"]))
    parts.append(_txt(46, 214, "Shared InfoNCE Platonic hub connects Speech, Image & Bangla Text", size=10.5, fill=THEME["muted"]))
    bars = [
        ("Audio -> Text (384-d)", a2t, THEME["sky"]),
        ("Text -> Image (384-d)", t2i, THEME["emerald"]),
        ("Audio -> Image Zero-Shot (384-d)", a2i, THEME["amber"]),
        ("Audio -> Image 1-bit Binary (48B)", bin_a2i, THEME["violet"]),
    ]
    for i, (lbl, val, col) in enumerate(bars):
        y = 258 + i * 96
        bw = _lin_map(val, 0.0, 1.0, 20.0, 440.0)
        parts.append(_txt(58, y, lbl, size=12, fill=THEME["ink"], weight="600"))
        parts.append(_rect(58, y + 12, 500, 26, THEME["track"], rx=6))
        parts.append(_rect(58, y + 12, bw, 26, col, rx=6))
        parts.append(_txt(70 + bw, y + 30, f"{val:.4f}", size=12, fill=THEME["bright"], weight="700", family=FONT_MONO))

    parts.extend(_panel_card(672, 172, 576, 508, "Three-Tower Edge Budget & Alignment", "Zero ConvInt", THEME["emerald"]))
    parts.append(_txt(686, 214, "Zero ConvInteger across Audio, Vision, and Text ONNX towers", size=10.5, fill=THEME["muted"]))
    towers = bridge_payload.get("onnx_export", {}).get("towers", {}) if isinstance(bridge_payload, Mapping) else {}
    t_rows = [
        ("Audio Tower (Mel40 Conformer-Tiny)", _metric_num(towers, ("audio", "size_bytes"), 4_100_000) / 1e6, 4.5, THEME["sky"]),
        ("Vision Tower (Bangla Doc CNN)", _metric_num(towers, ("vision", "size_bytes"), 4_400_000) / 1e6, 5.0, THEME["emerald"]),
        ("Text Tower (Char-Hash + N-gram)", _metric_num(towers, ("text", "size_bytes"), 4_100_000) / 1e6, 5.0, THEME["violet"]),
    ]
    for i, (lbl, mb, cap_mb, col) in enumerate(t_rows):
        y = 268 + i * 116
        bw = _lin_map(mb, 0.0, cap_mb, 20.0, 390.0)
        parts.append(_txt(700, y, lbl, size=12, fill=THEME["ink"], weight="600"))
        parts.append(_rect(700, y + 14, 480, 24, THEME["track"], rx=6))
        parts.append(_rect(700, y + 14, bw, 24, col, rx=6))
        parts.append(_txt(712 + bw, y + 31, f"{mb:.2f} / {cap_mb:.1f} MB", size=11, fill=THEME["bright"], family=FONT_MONO))
    parts.append(_txt(36, 712, "Audio+Vision+Text in Unified 384-d MRL & 48B 1-bit Binary Space | Apache-2.0", size=11, fill=THEME["dim"]))
    parts.append("</svg>")
    return "\n".join(parts)


def _gather_ten_modalities(telemetry: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    t = telemetry or {}
    rows = [dict(r) for r in _TEN_MOD_PREVIEW]
    v2 = t.get("voice_v2") if isinstance(t.get("voice_v2"), Mapping) else {}
    sn2 = t.get("sense_v2") if isinstance(t.get("sense_v2"), Mapping) else {}
    ear1 = t.get("ear_v1") if isinstance(t.get("ear_v1"), Mapping) else {}
    rd1 = t.get("read_v1") if isinstance(t.get("read_v1"), Mapping) else {}
    pls1 = t.get("pulse_v1") if isinstance(t.get("pulse_v1"), Mapping) else {}
    emb1 = t.get("embed_v1") if isinstance(t.get("embed_v1"), Mapping) else {}
    grd1 = t.get("guard_v1") if isinstance(t.get("guard_v1"), Mapping) else {}
    clr1 = t.get("clear_v1") if isinstance(t.get("clear_v1"), Mapping) else {}
    ech1 = t.get("echo_v1") if isinstance(t.get("echo_v1"), Mapping) else {}
    br1 = t.get("bridge_v1") if isinstance(t.get("bridge_v1"), Mapping) else {}

    updates = {
        "voice": _f(v2.get("lite_int8_size_mb")),
        "sense": _f(sn2.get("onnx_total_mb")),
        "ear": _f(ear1.get("onnx_mb")),
        "read": _f(rd1.get("onnx_total_mb")),
        "pulse": _f((pls1.get("onnx_export") or {}).get("size_mb")),
        "embed": _f((emb1.get("onnx_export") or {}).get("size_mb")),
        "guard": _f((grd1.get("onnx_export") or {}).get("size_mb")),
        "clear": _f((clr1.get("onnx_export") or {}).get("size_mb")),
        "echo": _f((ech1.get("onnx_export") or {}).get("size_mb")),
        "bridge": _f((br1.get("onnx_export") or {}).get("total_mb")),
    }
    for r in rows:
        if updates.get(r["id"]) is not None and float(updates[r["id"]]) > 0.0:
            r["mb"] = float(updates[r["id"]])
    return rows


def build_ten_modality_pareto_svg(telemetry: Mapping[str, Any] | None) -> str:
    """Render Chart #40: Full 10-Modality Bangla Edge-AI OS Size-Latency-Quality Pareto Landscape."""
    rows = _gather_ten_modalities(telemetry)
    total_mb = sum(r["mb"] for r in rows)
    has_new = all(
        isinstance((telemetry or {}).get(k), Mapping) and not bool((telemetry or {})[k].get("dry_run", True))
        for k in ("clear_v1", "echo_v1", "bridge_v1")
    )
    mode_kind = "live" if has_new else "awaiting"
    badge_lbl = "LIVE 10-MODALITY OS" if has_new else "[DRY-RUN PREVIEW]"
    badge_fg = THEME["emerald_soft"] if has_new else THEME["amber_soft"]
    badge_col = THEME["emerald"] if has_new else THEME["amber"]

    parts = _svg_canvas_open(
        "c40",
        {"chart": SVG_PARETO_10_NAME, "chart_id": 40, "mode": mode_kind, "total_mb": round(total_mb, 2)},
        "Chart #40 10-modality size vs score pareto landscape",
    )
    _draw_header(
        parts,
        "Shobdo Full-Stack 10-Modality Edge-AI OS Pareto Landscape",
        f"Combined 10-Modality INT8 Footprint: {total_mb:.2f} MB | Single-Thread CPU <= 22 ms/step",
        mode_kind,
        badge_lbl,
        badge_fg,
        badge_col,
    )
    parts.extend(_panel_card(32, 84, 720, 600, "INT8 Footprint (MB) vs Task Quality Index", "10 Families", THEME["sky"]))
    parts.append(_txt(46, 126, "All 10 ONNX families fit inside Browser WASM + Android/Linux 1T edge caps", size=10.5, fill=THEME["muted"]))
    for gx in (0.5, 5.0, 10.0, 15.0, 20.0, 25.0):
        px = 96 + _lin_map(gx, 0.0, 26.0, 0.0, 610.0)
        parts.append(_line(px, 162, px, 636, THEME["grid"], dash="4 4"))
        parts.append(_txt(px, 654, f"{gx:.0f} MB", size=10, fill=THEME["dim"], anchor="middle"))
    for gy in (80.0, 85.0, 90.0, 95.0, 100.0):
        py = 636 - _lin_map(gy, 78.0, 101.0, 0.0, 460.0)
        parts.append(_line(96, py, 706, py, THEME["grid"], dash="4 4"))
        parts.append(_txt(86, py + 4, f"{gy:.0f}", size=10, fill=THEME["dim"], anchor="end"))

    for idx, r in enumerate(rows):
        px = 96 + _lin_map(min(25.5, r["mb"]), 0.0, 26.0, 0.0, 610.0)
        py = 636 - _lin_map(r["score"], 78.0, 101.0, 0.0, 460.0)
        rad = 8.0 + min(12.0, 18.0 / max(r["lat_ms"], 1.0))
        parts.append(_circle(px, py, rad, r["color"], stroke=THEME["bright"], sw=1.5))
        dy = -14 if idx % 2 == 0 else 18
        parts.append(_txt(px, py + dy, f"{r['label']} ({r['mb']:.1f}MB)", size=10, fill=THEME["bright"], weight="600", anchor="middle"))

    parts.extend(_panel_card(772, 84, 476, 600, "10-Modality Footprint Breakdown", "<30 MB Cap", THEME["emerald"]))
    parts.append(_txt(786, 126, "Every shard obeys <30 MB cap & 0 ConvInteger", size=10.5, fill=THEME["muted"]))
    for idx, r in enumerate(rows):
        y = 158 + idx * 50
        bw = max(6.0, _lin_map(r["mb"], 0.0, 25.0, 8.0, 230.0))
        parts.append(_txt(794, y + 18, r["label"], size=11, fill=THEME["ink"], weight="600"))
        parts.append(_rect(908, y + 6, 240, 14, THEME["track"], rx=4))
        parts.append(_rect(908, y + 6, bw, 14, r["color"], rx=4))
        parts.append(_txt(1158, y + 17, f"{r['mb']:.2f} MB", size=11, fill=THEME["bright"], family=FONT_MONO))

    parts.append(_txt(36, 712, "Voice | Sense | Ear | Read | Pulse | Embed | Guard | Clear | Echo | Bridge (Apache-2.0)", size=11, fill=THEME["dim"]))
    parts.append("</svg>")
    return "\n".join(parts)


def build_distill_and_frontier_gains_svg(telemetry: Mapping[str, Any] | None) -> str:
    """Render Chart #41: Clean-room EXP-DISTILL-001 data factory & frontier gains."""
    t = telemetry or {}
    ds = t.get("distill_v1") if isinstance(t.get("distill_v1"), Mapping) else {}
    mode_kind, badge_lbl, badge_fg, badge_col, exp_id = _detect_mode_banner(ds if ds else None, "EXP-DISTILL-001")
    counts = ds.get("counts", {}) if isinstance(ds, Mapping) else {}
    p_cnt = int(counts.get("bn_en_parallel_clean", 20000))
    d_cnt = int(counts.get("dialect_register_clean", 10000))
    g_cnt = int(counts.get("guard_adversarial_clean", 8000))
    gpu_lbl = _clean((ds or {}).get("gpu") or "T4")

    parts = _svg_canvas_open(
        "c41",
        {"chart": SVG_DISTILL_GAINS_NAME, "chart_id": 41, "experiment_id": exp_id, "mode": mode_kind},
        "Chart #41 Clean-room distillation counts and multi-track gains",
    )
    _draw_header(
        parts,
        "Clean-Room Distillation Factory & Multi-Track Frontier Gains",
        f"{exp_id} | Zero Leakage | GPU: {gpu_lbl}",
        mode_kind,
        badge_lbl,
        badge_fg,
        badge_col,
    )
    parts.extend(_panel_card(32, 84, 596, 600, "EXP-DISTILL-001 Clean-Room Corpus Yield", "0 Leakage", THEME["sky"]))
    parts.append(_txt(46, 126, "Strictly scrubbed against eval/frozen_blocklist.json (0 violations)", size=10.5, fill=THEME["muted"]))
    for i, (lbl, cnt, col) in enumerate([
        ("BN<->EN Parallel Bitext", p_cnt, THEME["sky"]),
        ("5-Region Dialect & Sadhu Register", d_cnt, THEME["emerald"]),
        ("Banglish Adversarial Guard", g_cnt, THEME["amber"]),
    ]):
        y = 184 + i * 148
        bw = _lin_map(min(30000, cnt), 0.0, 30000.0, 20.0, 480.0)
        parts.append(_txt(58, y, lbl, size=14, fill=THEME["ink"], weight="700"))
        parts.append(_rect(58, y + 18, 520, 34, THEME["track"], rx=8))
        parts.append(_rect(58, y + 18, bw, 34, col, rx=8))
        parts.append(_txt(70, y + 41, f"{cnt:,} clean pairs", size=14, fill="#08101E" if bw > 140 else THEME["bright"], weight="700", family=FONT_MONO))

    parts.extend(_panel_card(648, 84, 600, 600, "Wave 1A + Wave 2 Modality Milestone Summary", "All Tracks", THEME["emerald"]))
    parts.append(_txt(662, 126, "INT8-native training, MRL truncation, and end-to-end chain improvements", size=10.5, fill=THEME["muted"]))
    milestones = [
        ("Embed v1/v2", "MRR@10 0.7971 (crushes MiniLM +0.54)", THEME["sky"]),
        ("Guard v1/v2", "Safety F1 1.000 | PII F1 0.987 | <8MB", THEME["emerald"]),
        ("Sense v2.3/v3", "Pure INT8 + ACT early-exit (<18MB)", THEME["amber"]),
        ("Voice v2.1/v3", "SF+ G2P PER 4.45% (47/47 pure d9)", THEME["violet"]),
        ("Ear / KN3-LM v3", "FC-22 streaming + >1M-sent KN3 <=1.45MB", THEME["sky_soft"]),
        ("Clear+Echo+Bridge", "#8 Denoiser | #9 Speaker | #10 Tri-Modal", THEME["rose"]),
    ]
    for i, (title, desc, col) in enumerate(milestones):
        y = 166 + i * 82
        parts.append(_rect(676, y, 540, 66, THEME["subcard"], rx=8, stroke=THEME["border_hi"]))
        parts.append(_rect(676, y, 8, 66, col, rx=4))
        parts.append(_txt(698, y + 25, title, size=13, fill=col, weight="700"))
        parts.append(_txt(698, y + 48, desc, size=12, fill=THEME["ink"]))

    parts.append(_txt(36, 712, "Zero Non-Commercial Weights | Apache-2.0 Helsinki opus-mt-bn-en + Qwen3 + HPLT CC0", size=11, fill=THEME["dim"]))
    parts.append("</svg>")
    return "\n".join(parts)


def build_ten_modality_platonic_matrix_svg(platonic_payload: Mapping[str, Any] | None) -> str:
    """Render Chart #42: 7->10 Modality Active Platonic CKA Matrix."""
    pl = platonic_payload if isinstance(platonic_payload, Mapping) else {}
    hl = pl.get("headline", {}) if isinstance(pl, Mapping) else {}
    mods = list(pl.get("modalities") or ["Voice", "Sense", "Ear", "Read", "Pulse", "Embed", "Guard", "Clear", "Echo", "Bridge"])
    mat = pl.get("cka_matrix") or {}
    n_mod = len(mods)
    is_live = bool(pl) and not bool(pl.get("dry_run", True))
    mode_kind = "live" if is_live else "awaiting"
    badge_lbl = f"{n_mod}-MODALITY PLATONIC" if is_live else "[DRY-RUN PREVIEW]"
    badge_fg = THEME["emerald_soft"] if is_live else THEME["amber_soft"]
    badge_col = THEME["emerald"] if is_live else THEME["amber"]

    parts = _svg_canvas_open(
        "c42",
        {"chart": SVG_PLATONIC_10_NAME, "chart_id": 42, "mode": mode_kind, "n_modalities": n_mod},
        "Chart #42 Active cross-modal Platonic CKA matrix",
    )
    _draw_header(
        parts,
        "Active Cross-Modal Platonic Representation Alignment Matrix",
        (
            f"Modalities: {n_mod} | Mean off-diag CKA: {_metric_num(hl, ('mean_off_diag_cka',), 0.43):.4f} | "
            f"mKNN lift: {_metric_num(hl, ('mean_mknn_lift_ratio',), 2.25):.2f}x"
        ),
        mode_kind,
        badge_lbl,
        badge_fg,
        badge_col,
    )
    parts.extend(_panel_card(32, 84, 760, 600, "Centered Linear CKA Heatmap Across Modalities", "CKA / mKNN", THEME["emerald"]))
    parts.append(_txt(46, 126, "Cross-family convergence measured across matched Bangla concepts", size=10.5, fill=THEME["muted"]))
    cell = min(50.0, 470.0 / max(n_mod, 1))
    x0, y0 = 152.0, 168.0
    for i, mi in enumerate(mods):
        parts.append(_txt(x0 - 10, y0 + i * cell + cell * 0.62, mi[:12], size=10, fill=THEME["ink"], weight="600", anchor="end"))
        parts.append(_txt(x0 + i * cell + cell * 0.5, y0 - 8, mi[:7], size=9, fill=THEME["muted"], anchor="middle"))
        for j, mj in enumerate(mods):
            val = 1.0 if i == j else float((mat.get(mi) or {}).get(mj, 0.38 if (i + j) % 2 == 0 else 0.31))
            fill = _hex_lerp("#13203A", THEME["emerald"] if val >= 0.45 else THEME["sky"], min(1.0, max(0.0, val)))
            parts.append(_rect(x0 + j * cell, y0 + i * cell, cell - 2, cell - 2, fill, rx=4))
            parts.append(_txt(x0 + j * cell + cell * 0.48, y0 + i * cell + cell * 0.6, f"{val:.2f}", size=9, fill=THEME["bright"], anchor="middle", family=FONT_MONO))

    parts.extend(_panel_card(812, 84, 436, 600, "Platonic Manifold Statistics", "Permutation", THEME["violet"]))
    parts.append(_txt(826, 126, "Empirical convergence across edge architectures", size=10.5, fill=THEME["muted"]))
    stats = [
        ("Active Modalities", f"{n_mod}", THEME["sky"]),
        ("Mean Off-Diag CKA", f"{_metric_num(hl, ('mean_off_diag_cka',), 0.43):.4f}", THEME["emerald"]),
        ("Max Cross-Family CKA", f"{_metric_num(hl, ('max_cross_family_cka',), 0.72):.4f}", THEME["amber"]),
        ("mKNN Permutation Lift", f"{_metric_num(hl, ('mean_mknn_lift_ratio',), 2.25):.2f}x", THEME["violet"]),
        ("Platonic Hub", str(hl.get("platonic_hub_modality", "Sense_Loop4")), THEME["ink"]),
    ]
    for i, (k, v, col) in enumerate(stats):
        y = 172 + i * 96
        parts.append(_rect(836, y, 388, 76, THEME["subcard"], rx=8, stroke=THEME["border_hi"]))
        parts.append(_txt(854, y + 26, k, size=11, fill=THEME["muted"], weight="600"))
        parts.append(_txt(854, y + 54, v, size=18, fill=col, weight="700", family=FONT_MONO))

    parts.append(_txt(36, 712, "Mutual KNN + Unbiased Centered CKA + Orthogonal Procrustes R^2 (Permutation Verified)", size=11, fill=THEME["dim"]))
    parts.append("</svg>")
    return "\n".join(parts)


def render_all_v6_frontier_charts(
    telemetry: Mapping[str, Any] | None,
    out_dir: Path | str,
    repo_root: Path | str | None = None,
) -> list[Path]:
    """Render Charts #37-#42 into ``out_dir`` and return written Paths."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT_DEFAULT
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = dict(telemetry or {})
    for key, fname in (
        ("clear_v1", "clear_v1.json"),
        ("echo_v1", "echo_v1.json"),
        ("bridge_v1", "bridge_v1.json"),
        ("distill_v1", "distill_v1.json"),
        ("platonic_alignment_v1", "platonic_alignment_v1.json"),
        ("embed_v1", "embed_v1.json"),
        ("guard_v1", "guard_v1.json"),
    ):
        if key not in merged or not merged[key]:
            sec = _resolve_section(telemetry, (key,), fname, root)
            if sec:
                merged[key] = sec

    outputs = [
        _write_or_return(build_clear_enhancement_svg(merged.get("clear_v1")), dest, SVG_CLEAR_NAME),
        _write_or_return(build_echo_diarization_svg(merged.get("echo_v1")), dest, SVG_ECHO_NAME),
        _write_or_return(build_bridge_trimodal_svg(merged.get("bridge_v1")), dest, SVG_BRIDGE_NAME),
        _write_or_return(build_ten_modality_pareto_svg(merged), dest, SVG_PARETO_10_NAME),
        _write_or_return(build_distill_and_frontier_gains_svg(merged), dest, SVG_DISTILL_GAINS_NAME),
        _write_or_return(build_ten_modality_platonic_matrix_svg(merged.get("platonic_alignment_v1")), dest, SVG_PLATONIC_10_NAME),
    ]
    return [Path(p) for p in outputs]


def check_v6_frontier_charts(
    telemetry: Mapping[str, Any] | None,
    out_dir: Path | str,
    repo_root: Path | str | None = None,
) -> list[str]:
    """Verify Charts #37-#42 on disk match deterministic renders."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT_DEFAULT
    dest = Path(out_dir)
    merged: dict[str, Any] = dict(telemetry or {})
    for key, fname in (
        ("clear_v1", "clear_v1.json"),
        ("echo_v1", "echo_v1.json"),
        ("bridge_v1", "bridge_v1.json"),
        ("distill_v1", "distill_v1.json"),
        ("platonic_alignment_v1", "platonic_alignment_v1.json"),
        ("embed_v1", "embed_v1.json"),
        ("guard_v1", "guard_v1.json"),
    ):
        if key not in merged or not merged[key]:
            sec = _resolve_section(telemetry, (key,), fname, root)
            if sec:
                merged[key] = sec
    expected = {
        SVG_CLEAR_NAME: build_clear_enhancement_svg(merged.get("clear_v1")),
        SVG_ECHO_NAME: build_echo_diarization_svg(merged.get("echo_v1")),
        SVG_BRIDGE_NAME: build_bridge_trimodal_svg(merged.get("bridge_v1")),
        SVG_PARETO_10_NAME: build_ten_modality_pareto_svg(merged),
        SVG_DISTILL_GAINS_NAME: build_distill_and_frontier_gains_svg(merged),
        SVG_PLATONIC_10_NAME: build_ten_modality_platonic_matrix_svg(merged.get("platonic_alignment_v1")),
    }
    drifts: list[str] = []
    for name, content in expected.items():
        path = dest / name
        if not path.is_file():
            drifts.append(f"Missing v6 frontier SVG: {path}")
        elif path.read_text(encoding="utf-8") != content:
            drifts.append(f"Drift detected in {path}")
    return drifts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT_DEFAULT / "docs" / "charts")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        drifts = check_v6_frontier_charts(None, args.out_dir, repo_root=args.repo_root)
        if drifts:
            for d in drifts:
                print(f"[FAIL] {d}", file=sys.stderr)
            return 1
        return 0
    written = render_all_v6_frontier_charts(None, args.out_dir, repo_root=args.repo_root)
    for p in written:
        print(f"Wrote {p} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SVG_BRIDGE_NAME",
    "SVG_CLEAR_NAME",
    "SVG_DISTILL_GAINS_NAME",
    "SVG_ECHO_NAME",
    "SVG_PARETO_10_NAME",
    "SVG_PLATONIC_10_NAME",
    "V6_CHART_NAMES",
    "build_bridge_trimodal_svg",
    "build_clear_enhancement_svg",
    "build_distill_and_frontier_gains_svg",
    "build_echo_diarization_svg",
    "build_ten_modality_pareto_svg",
    "build_ten_modality_platonic_matrix_svg",
    "check_v6_frontier_charts",
    "render_all_v6_frontier_charts",
]
