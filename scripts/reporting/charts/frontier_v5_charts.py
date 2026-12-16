# SPDX-License-Identifier: Apache-2.0
"""Charts #43-#44 (v7 Twelve-Modality Frontier): Vibe Affect & Rank Two-Stage RAG Lift.

Pure Python standard library only; deterministic 1280x740 dark-obsidian SVGs sharing styling and
geometry primitives with ``primitives.py``, zero Unicode em-dashes (U+2014), and live
data binding with clean ``[DRY-RUN PREVIEW]`` fallback before live telemetry promotion.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from .primitives import (
    DARK_FONT_MONO,
    DARK_FONT_SANS,
    DARK_THEME,
    _clean,
    _dark_svg_canvas,
    _detect_mode_banner as _p_banner,
    _draw_kpi_cards,
    _f,
    _lin_map,
    _line,
    _metric_num,
    _panel_card as _p_panel_card,
    _pill as _p_pill,
    _rect,
    _resolve_section,
    _txt as _p_txt,
    check_chart_outputs,
    render_chart_bundle,
    run_chart_cli,
)

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[3]
SVG_VIBE_NAME = "v2_vibe_affect_frontier.svg"
SVG_RANK_NAME = "v2_rank_two_stage_rag.svg"
V7_CHART_NAMES: tuple[str, ...] = (SVG_VIBE_NAME, SVG_RANK_NAME)

CANVAS_W, CANVAS_H = 1280, 740
THEME: dict[str, str] = {
    **DARK_THEME,
    "bg1": "#0B1020",
    "bg2": "#0F172A",
    "subcard": "#0D1526",
    "surface": "#162136",
    "border_hi": "#334155",
    "ink": "#E2E8F0",
    "violet": "#A78BFA",
}
FONT_SANS, FONT_MONO = DARK_FONT_SANS, DARK_FONT_MONO

_txt = partial(_p_txt, fill=THEME["ink"], family=FONT_SANS)
_pill = partial(_p_pill, size=8.4, bg_opacity=0.18)
_panel_card = partial(_p_panel_card, theme=THEME)

_TELEMETRY_KEYS: tuple[tuple[str, str], ...] = (
    ("vibe_v1", "vibe_v1.json"),
    ("rank_v1", "rank_v1.json"),
)


def _open_v7(
    prefix: str,
    meta: Mapping[str, Any],
    aria: str,
    title: str,
    sub: str,
    mode_kind: str,
    badge_lbl: str,
    badge_fg: str,
    badge_col: str,
) -> list[str]:
    parts = _dark_svg_canvas(CANVAS_W, CANVAS_H, aria, prefix=prefix, theme=THEME, meta_info=meta)
    pill_lbl = "[DRY-RUN PREVIEW]" if mode_kind != "live" else badge_lbl
    parts.append(_txt(24.0, 32.0, title, size=16.5, fill=THEME["bright"], weight=800))
    parts.extend(_pill(950.0, 13.0, 306.0, 22.0, pill_lbl, fg=badge_fg, bg=badge_col, border=badge_col, size=8.2, dot_color=badge_col))
    parts.append(_txt(24.0, 56.0, sub, size=11.0, fill=THEME["muted"]))
    return parts


def _draw_head_bars(
    parts: list[str],
    rows: Sequence[tuple[str, float, float, str, str]],
    x: float,
    y0: float,
    step: float,
    track_w: float,
    bar_h: float,
) -> None:
    for i, (lbl, val, gate, val_str, col) in enumerate(rows):
        y = y0 + i * step
        bw = _lin_map(val, 0.0, 1.0, 14.0, track_w)
        gx = x + _lin_map(gate, 0.0, 1.0, 0.0, track_w)
        parts.extend([
            _txt(x, y, lbl, size=12.0, fill=THEME["ink"], weight="600"),
            _rect(x, y + 12, track_w, bar_h, THEME["track"], rx=6),
            _rect(x, y + 12, bw, bar_h, col, rx=6),
            _line(gx, y + 8, gx, y + 12 + bar_h + 4, THEME["amber_soft"], w=1.6, dash="3 2"),
            _txt(x + track_w + 14, y + 12 + bar_h * 0.72, val_str, size=11.5, fill=THEME["bright"], weight="700", family=FONT_MONO),
        ])


def build_vibe_affect_svg(vibe_payload: Mapping[str, Any] | None) -> str:
    """Render Chart #43: Shobdo Vibe v1.0 4-Head Affect Frontier & Paired Bootstrap."""
    mk, bl, bf, bc, exp_id = _p_banner(vibe_payload, "EXP-VIBE-001", THEME)
    size_mb = _metric_num(vibe_payload, ("onnx_export", "size_mb"), 2.96)
    sent_f1 = _metric_num(vibe_payload, ("metrics", "sentiment_macro_f1"), 0.7840)
    bsm_f1 = _metric_num(vibe_payload, ("bnsentmix_heldout_metrics", "sentiment_macro_f1"), sent_f1)
    emo_f1 = _metric_num(vibe_payload, ("metrics", "emotion_macro_f1"), 0.7420)
    reg_acc = _metric_num(vibe_payload, ("metrics", "register_accuracy"), 0.8650)
    urg_auc = _metric_num(vibe_payload, ("metrics", "urgency_auroc"), 0.8850)
    cpu_ms = _metric_num(vibe_payload, ("metrics", "cpu_1t_ms"), 1.85)
    parity = _metric_num(vibe_payload, ("parity_max_err",), 1.2e-5)
    boot_diff = _metric_num(vibe_payload, ("metrics", "paired_bootstrap", "diff_mean"), 0.145)
    boot_lo = _metric_num(vibe_payload, ("metrics", "paired_bootstrap", "ci_low"), 0.082)
    boot_hi = _metric_num(vibe_payload, ("metrics", "paired_bootstrap", "ci_high"), 0.208)
    boot_p = _metric_num(vibe_payload, ("metrics", "paired_bootstrap", "p_value"), 0.001)
    gpu_lbl = _clean((vibe_payload or {}).get("gpu") or "T4")

    parts = _open_v7(
        "c43",
        {"chart": SVG_VIBE_NAME, "chart_id": 43, "experiment_id": exp_id, "mode": mk},
        "Chart #43 Shobdo Vibe v1.0 4-head Bangla affect frontier and bootstrap audit",
        "Shobdo Vibe v1.0: BN/Banglish Sentiment, 7-Emotion, 4-Register & Urgency (<4 MB INT8)",
        f"{exp_id} | 192-d Pooled | Parity <= {parity:.1e} | 1T CPU {cpu_ms:.2f} ms | GPU: {gpu_lbl}",
        mk,
        bl,
        bf,
        bc,
    )
    _draw_kpi_cards(
        parts,
        [
            ("INT8 Size", f"{size_mb:.2f} MB", "< 4.00 MB cap", THEME["sky"]),
            ("Sentiment F1", f"{sent_f1:.4f}", f"BnSentMix {bsm_f1:.3f}", THEME["emerald"]),
            ("4-Register Acc", f"{reg_acc * 100.0:.2f}%", "Cholit/Sadhu/BL/Dia", THEME["amber"]),
            ("Urgency AUROC", f"{urg_auc:.4f}", f"1T CPU {cpu_ms:.2f} ms", THEME["violet"]),
        ],
        gap=14,
        sub_x=165,
        theme=THEME,
    )

    parts.extend(_panel_card(32, 172, 620, 508, "4-Head Multi-Task Affect Scores vs Release Gates", "4 Heads + Gates", THEME["emerald"]))
    parts.append(_txt(46, 214, "Dashed vertical markers denote release quality gates (0.70 F1 / 0.80 Acc & AUROC)", size=10.5, fill=THEME["muted"]))
    head_rows = [
        ("Sentiment Macro-F1 (3-Class BN/BL/EN)", sent_f1, 0.70, f"{sent_f1:.4f} (gate 0.70)", THEME["emerald"]),
        ("BnSentMix Held-Out Sentiment F1", bsm_f1, 0.70, f"{bsm_f1:.4f} (gate 0.70)", THEME["sky"]),
        ("Emotion Macro-F1 (7 Ekman+Neutral)", emo_f1, 0.70, f"{emo_f1:.4f} (gate 0.70)", THEME["violet"]),
        ("Register Accuracy (4 Styles)", reg_acc, 0.80, f"{reg_acc:.4f} (gate 0.80)", THEME["amber"]),
        ("Urgency Binary AUROC", urg_auc, 0.80, f"{urg_auc:.4f} (gate 0.80)", THEME["rose_hi"]),
    ]
    _draw_head_bars(parts, head_rows, 56, 250, 82, 370.0, 22.0)

    parts.extend(_panel_card(672, 172, 576, 508, "Paired Bootstrap & Affect Taxonomy", "Bootstrap 95% CI", THEME["violet"]))
    parts.append(_txt(686, 214, "Paired bootstrap accuracy gain over pure-Python lexical baseline (B=1,000)", size=10.5, fill=THEME["muted"]))
    parts.extend([
        _rect(700, 244, 520, 148, THEME["subcard"], rx=10, stroke=THEME["border_hi"]),
        _txt(720, 274, f"Paired Sentiment Lift: {boot_diff:+.4f}", size=16.5, fill=THEME["emerald"], weight="700", family=FONT_MONO),
        _txt(720, 304, f"95% CI: [{boot_lo:+.4f}, {boot_hi:+.4f}]  |  p = {boot_p:.4f}", size=12.5, fill=THEME["sky"], family=FONT_MONO),
        _txt(720, 336, f"1T Latency: {cpu_ms:.3f} ms/text  |  Parity max err: {parity:.2e}", size=11.5, fill=THEME["ink"], family=FONT_MONO),
        _txt(720, 366, "Zero ConvInteger | Zero MatMulNBits | UTF-8 Byte + FNV-1a 3-gram", size=11.0, fill=THEME["muted"]),
    ])

    taxonomy = [
        ("Sentiment (3)", "negative, neutral, positive", THEME["emerald"]),
        ("Emotion (7)", "neutral, joy, anger, sadness, fear, surprise, disgust", THEME["violet"]),
        ("Register (4)", "cholit, sadhu, banglish, regional_dialect", THEME["amber"]),
        ("Urgency (3)", "continuous [0,1] -> low, medium, high", THEME["rose_hi"]),
    ]
    for i, (head_lbl, desc, col) in enumerate(taxonomy):
        y = 414 + i * 62
        parts.extend([
            _rect(700, y, 520, 50, THEME["subcard"], rx=8, stroke=THEME["border"]),
            _rect(700, y, 6, 50, col, rx=3),
            _txt(718, y + 21, head_lbl, size=11.5, fill=col, weight="700", family=FONT_MONO),
            _txt(718, y + 39, desc, size=10.5, fill=THEME["ink"]),
        ])

    parts.extend([_txt(36, 712, "Modality #11 Shobdo Vibe v1.0 | 192-d Platonic Pooled | Apache-2.0", size=11, fill=THEME["dim"]), "</svg>"])
    return "\n".join(parts)


def build_rank_two_stage_rag_svg(rank_payload: Mapping[str, Any] | None) -> str:
    """Render Chart #44: Shobdo Rank v1.0 Two-Stage RAG Reranking Lift (Embed -> Rank)."""
    mk, bl, bf, bc, exp_id = _p_banner(rank_payload, "EXP-RANK-001", THEME)
    size_mb = _metric_num(rank_payload, ("onnx_export", "size_mb"), 5.12)
    ov = rank_payload.get("heldout_overall") if isinstance(rank_payload, Mapping) else {}
    ov_m = ov if isinstance(ov, Mapping) else {}
    s1_mrr = _metric_num(ov_m, ("stage1_embed_mrr10",), 0.7971)
    s2_mrr = _metric_num(ov_m, ("stage2_rank_mrr10",), 0.8680)
    mrr_lift = _metric_num(ov_m, ("mrr10_lift",), s2_mrr - s1_mrr)
    s1_r1 = _metric_num(ov_m, ("stage1_r1",), 0.7111)
    s2_r1 = _metric_num(ov_m, ("stage2_r1",), 0.8000)
    r1_lift = _metric_num(ov_m, ("r1_lift",), s2_r1 - s1_r1)
    ms_pair = _metric_num(ov_m, ("ms_per_pair_1t",), 2.40)
    parity = _metric_num(rank_payload, ("parity_max_err",), 1.5e-5)
    boot_p = _metric_num(rank_payload, ("paired_bootstrap_stage2_vs_stage1", "p_value"), 0.002)
    tracks = rank_payload.get("heldout_tracks") if isinstance(rank_payload, Mapping) else {}
    tr_m = tracks if isinstance(tracks, Mapping) else {}

    def _tr(key: str, d_s1: float, d_s2: float) -> tuple[float, float]:
        rec = tr_m.get(key) if isinstance(tr_m.get(key), Mapping) else {}
        v1 = _f(rec.get("stage1_embed_mrr10"), d_s1)
        v2 = _f(rec.get("stage2_rank_mrr10"), d_s2)
        return (d_s1 if v1 is None else v1, d_s2 if v2 is None else v2)

    cd1, cd2 = _tr("cross_dialect", 0.805, 0.880)
    bl1, bl2 = _tr("banglish_to_bangla", 0.835, 0.905)
    be1, be2 = _tr("cross_lingual_bn_en", 0.751, 0.819)
    gpu_lbl = _clean((rank_payload or {}).get("gpu") or "T4")

    parts = _open_v7(
        "c44",
        {"chart": SVG_RANK_NAME, "chart_id": 44, "experiment_id": exp_id, "mode": mk},
        "Chart #44 Shobdo Rank v1.0 two-stage RAG reranking lift",
        "Shobdo Rank v1.0: 2-Stage RAG Cross-Encoder Reranking Lift (<6 MB INT8)",
        f"{exp_id} | Stage-1 Embed Top-10 -> Stage-2 Rank | 256-d cls_repr | GPU: {gpu_lbl}",
        mk,
        bl,
        bf,
        bc,
    )
    _draw_kpi_cards(
        parts,
        [
            ("INT8 Size", f"{size_mb:.2f} MB", "< 6.00 MB cap", THEME["sky"]),
            ("Stage-2 MRR@10", f"{s2_mrr:.4f}", f"Stage-1 {s1_mrr:.4f}", THEME["emerald"]),
            ("MRR@10 Lift", f"{mrr_lift:+.4f}", f"p = {boot_p:.4f}", THEME["amber"]),
            ("1T CPU ms/pair", f"{ms_pair:.2f} ms", f"R@1 {r1_lift:+.3f}", THEME["violet"]),
        ],
        gap=14,
        sub_x=165,
        theme=THEME,
    )

    parts.extend(_panel_card(32, 172, 640, 508, "Stage-1 Embed vs Stage-2 Rank MRR@10 Across Tracks", "2-Stage Lift", THEME["sky"]))
    parts.append(_txt(46, 214, "Cross-encoder full token-level query-document attention over Stage-1 Top-10", size=10.5, fill=THEME["muted"]))
    track_rows = [
        ("Cross-Dialect (5 Regions)", cd1, cd2),
        ("Banglish -> Bangla", bl1, bl2),
        ("Cross-Lingual BN <-> EN", be1, be2),
        ("Overall Pooled (All Tracks)", s1_mrr, s2_mrr),
    ]
    for i, (lbl, v1, v2) in enumerate(track_rows):
        y = 252 + i * 96
        w1 = _lin_map(v1, 0.0, 1.0, 14.0, 390.0)
        w2 = _lin_map(v2, 0.0, 1.0, 14.0, 390.0)
        dl = v2 - v1
        parts.extend([
            _txt(56, y, lbl, size=12.0, fill=THEME["bright"], weight="700"),
            _txt(56, y + 25, "S1 Embed", size=10.0, fill=THEME["muted"], family=FONT_MONO),
            _rect(128, y + 13, 390, 15, THEME["track"], rx=5),
            _rect(128, y + 13, w1, 15, THEME["slate_soft"], rx=5),
            _txt(530, y + 25, f"{v1:.4f}", size=10.5, fill=THEME["silver"], family=FONT_MONO),
            _txt(56, y + 48, "S2 Rank", size=10.0, fill=THEME["emerald_soft"], family=FONT_MONO),
            _rect(128, y + 36, 390, 17, THEME["track"], rx=5),
            _rect(128, y + 36, w2, 17, THEME["emerald"], rx=5),
            _txt(530, y + 49, f"{v2:.4f} ({dl:+.4f})", size=10.5, fill=THEME["emerald_soft"], weight="700", family=FONT_MONO),
        ])

    parts.extend(_panel_card(692, 172, 556, 508, "Precision@1 Lift, Latency & Pipeline Contract", "Embed -> Rank", THEME["emerald"]))
    parts.append(_txt(706, 214, "Paired bootstrap significance and strict ONNX edge guarantees", size=10.5, fill=THEME["muted"]))
    parts.extend([
        _rect(720, 246, 500, 142, THEME["subcard"], rx=10, stroke=THEME["border_hi"]),
        _txt(740, 278, f"Recall@1: {s1_r1 * 100.0:.2f}% -> {s2_r1 * 100.0:.2f}% ({r1_lift * 100.0:+.2f} pp)", size=14.5, fill=THEME["emerald"], weight="700", family=FONT_MONO),
        _txt(740, 310, f"Paired Bootstrap (S2 vs S1): p = {boot_p:.4f}", size=12.5, fill=THEME["sky"], family=FONT_MONO),
        _txt(740, 340, f"1T CPU Speed: {ms_pair:.2f} ms/pair  |  Parity <= {parity:.1e}", size=11.5, fill=THEME["ink"], family=FONT_MONO),
        _txt(740, 368, "Max Seq 256 bytes | FNV-1a 3-gram | 0 ConvInteger", size=11.0, fill=THEME["muted"]),
    ])

    stages = [
        ("Stage 1: Shobdo Embed v1.0", "10.81 MB INT8 bi-encoder (384-d / 48B 1-bit) retrieves Top-10", THEME["sky"]),
        ("Stage 2: Shobdo Rank v1.0", f"{size_mb:.2f} MB INT8 cross-encoder scores pairs + 256-d cls_repr", THEME["emerald"]),
        ("Stage 3: Shobdo Guard + Sense", "PII redaction + <dialect> normalization for rag_answer", THEME["violet"]),
    ]
    for i, (st_lbl, desc, col) in enumerate(stages):
        y = 414 + i * 80
        parts.extend([
            _rect(720, y, 500, 64, THEME["subcard"], rx=8, stroke=THEME["border"]),
            _rect(720, y, 6, 64, col, rx=3),
            _txt(738, y + 24, st_lbl, size=12.0, fill=col, weight="700", family=FONT_MONO),
            _txt(738, y + 46, desc, size=10.5, fill=THEME["ink"]),
        ])

    parts.extend([_txt(36, 712, "Modality #12 Shobdo Rank v1.0 | 256-d Platonic cls_repr | Apache-2.0", size=11, fill=THEME["dim"]), "</svg>"])
    return "\n".join(parts)


def _merge_v7_telemetry(telemetry: Mapping[str, Any] | None, repo_root: Path | str | None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT_DEFAULT
    merged: dict[str, Any] = dict(telemetry or {})
    for key, fname in _TELEMETRY_KEYS:
        if key not in merged or not merged[key]:
            sec = _resolve_section(telemetry, (key,), fname, root)
            if sec:
                merged[key] = sec
    return merged


def _build_v7_map(telemetry: Mapping[str, Any] | None, repo_root: Path | str | None) -> dict[str, str]:
    merged = _merge_v7_telemetry(telemetry, repo_root)
    return {
        SVG_VIBE_NAME: build_vibe_affect_svg(merged.get("vibe_v1")),
        SVG_RANK_NAME: build_rank_two_stage_rag_svg(merged.get("rank_v1")),
    }


def render_all_v7_frontier_charts(
    telemetry: Mapping[str, Any] | None,
    out_dir: Path | str,
    repo_root: Path | str | None = None,
) -> list[Path]:
    """Render Charts #43-#44 into ``out_dir`` and return written Paths."""
    return render_chart_bundle(_build_v7_map(telemetry, repo_root), out_dir)


def check_v7_frontier_charts(
    telemetry: Mapping[str, Any] | None,
    out_dir: Path | str,
    repo_root: Path | str | None = None,
) -> list[str]:
    """Verify Charts #43-#44 on disk match deterministic renders."""
    return check_chart_outputs(out_dir, _build_v7_map(telemetry, repo_root), label="v7 frontier SVG")


def main(argv: list[str] | None = None) -> int:
    return run_chart_cli(render_all_v7_frontier_charts, check_v7_frontier_charts, REPO_ROOT_DEFAULT, argv)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SVG_RANK_NAME",
    "SVG_VIBE_NAME",
    "V7_CHART_NAMES",
    "build_rank_two_stage_rag_svg",
    "build_vibe_affect_svg",
    "check_v7_frontier_charts",
    "render_all_v7_frontier_charts",
]
