"""Generate crisp archival-editorial SVG charts directly from real Shobdo metrics.

Pure Python standard library (zero matplotlib/seaborn dependency) so CI can
regenerate and verify every chart deterministically from web/assets/metrics.json
and web/assets/inside_data.json.
"""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path

PALETTE = {
    "bg": "#F7F5EF",
    "surface": "#FDFCF9",
    "border": "#D8D1C4",
    "grid": "#E7E1D6",
    "ink": "#15181C",
    "muted": "#525A64",
    "red": "#B62E2C",
    "red_soft": "#E5A09E",
    "green": "#15624B",
    "green_soft": "#8EBBA9",
    "ochre": "#9A5B13",
    "slate": "#4B5563",
}

PUBLISHED_BANGLAT5_CER = {
    "Chittagong": 20.4,
    "Noakhali": 18.6,
    "Sylhet": 17.2,
    "Barishal": 15.0,
    "Mymensingh": 8.2,
}


def svg_header(w: int, h: int, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">\n'
        f'  <rect width="{w}" height="{h}" rx="10" fill="{PALETTE["bg"]}" stroke="{PALETTE["border"]}" stroke-width="1.2"/>\n'
    )


def build_architecture_svg(out_path: Path, metrics: dict | None = None) -> None:
    v_mb = ((metrics or {}).get("voice") or {}).get("onnx_export", {}).get("size_mb")
    s_mb = ((metrics or {}).get("sense") or {}).get("onnx_export", {}).get("total_mb")
    s_p = ((metrics or {}).get("sense") or {}).get("params")
    v_label = f"{v_mb} MB ONNX" if v_mb else "~22.5 MB ONNX"
    s_plabel = f"{s_p / 1e6:.2f}M params" if s_p else "37.36M params"
    s_mlabel = f"{s_mb} MB INT8 ONNX" if s_mb else "~39 MB INT8 ONNX"
    w, h = 960, 390
    lines = [svg_header(w, h, "Shobdo two-model architecture running locally in browser WASM and Android")]
    lines.append(
        f'  <text x="28" y="38" font-family="Inter, -apple-system, sans-serif" font-size="18" font-weight="700" fill="{PALETTE["ink"]}">Shobdo Architecture: Two Tiny Models, Zero Server Calls</text>'
    )
    lines.append(
        f'  <text x="28" y="59" font-family="Inter, -apple-system, sans-serif" font-size="12.5" fill="{PALETTE["muted"]}">Both models share deterministic Python/JS front-ends (100% bit-for-bit verified) and run locally via ONNX Runtime.</text>'
    )

    # Track 1: Shobdo Voice
    lines.append(f'  <rect x="24" y="80" width="912" height="132" rx="8" fill="{PALETTE["surface"]}" stroke="{PALETTE["border"]}"/>')
    lines.append(f'  <rect x="24" y="80" width="6" height="132" rx="2" fill="{PALETTE["red"]}"/>')
    lines.append(f'  <text x="44" y="104" font-family="Inter, sans-serif" font-size="14" font-weight="700" fill="{PALETTE["red"]}">1. Shobdo Voice (4.53M params, {v_label}, 24 kHz)</text>')

    voice_boxes = [
        (44, "Bengali Script", "Schwa deletion, harmony,\nphala, Hayes-Lahiri weight"),
        (224, "4L Encoder + Dur", "46 phonemes, articulatory\nseeded from tiny-voca"),
        (404, "2L Prosody Stack", "Log F0, voicing logit,\nframe RMS energy"),
        (584, "5L Acoustic Stack", "Complex cepstra + noise\nenvelope (no HiFi-GAN)"),
        (764, "Source-Filter + Polish", "Band-limited pulse train +\n24 kHz Bangla DSP Polish"),
    ]
    for idx, (bx, heading, sub) in enumerate(voice_boxes):
        lines.append(f'  <rect x="{bx}" y="118" width="156" height="78" rx="6" fill="{PALETTE["bg"]}" stroke="{PALETTE["border"]}"/>')
        lines.append(f'  <text x="{bx + 10}" y="138" font-family="Inter, sans-serif" font-size="12" font-weight="700" fill="{PALETTE["ink"]}">{escape(heading)}</text>')
        for li, sline in enumerate(sub.split("\n")):
            lines.append(f'  <text x="{bx + 10}" y="{157 + li * 16}" font-family="Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{escape(sline)}</text>')
        if idx < len(voice_boxes) - 1:
            ax = bx + 158
            lines.append(f'  <line x1="{ax}" y1="157" x2="{ax + 18}" y2="157" stroke="{PALETTE["red"]}" stroke-width="1.8"/>')
            lines.append(f'  <polygon points="{ax + 20},157 {ax + 13},153 {ax + 13},161" fill="{PALETTE["red"]}"/>')

    # Track 2: Shobdo Sense
    lines.append(f'  <rect x="24" y="230" width="912" height="136" rx="8" fill="{PALETTE["surface"]}" stroke="{PALETTE["border"]}"/>')
    lines.append(f'  <rect x="24" y="230" width="6" height="136" rx="2" fill="{PALETTE["green"]}"/>')
    lines.append(f'  <text x="44" y="254" font-family="Inter, sans-serif" font-size="14" font-weight="700" fill="{PALETTE["green"]}">2. Shobdo Sense ({s_plabel}, {s_mlabel} in 2 files)</text>')

    sense_boxes = [
        (44, "Unified Input + Tag", "<bn>, <mix>, <dialect>,\n<fix> + 20-dim features"),
        (224, "3x4 Looped Encoder", "3 unique layers x 4 loops\n(12-layer effective depth)"),
        (404, "Cross-Attn K/V Cache", "Precomputed once per\nutterance in Encoder ONNX"),
        (584, "8L Flan-T5 Decoder", "Warm-started KV-cached\n8,192 bilingual SPM vocab"),
        (764, "3-Point SWA Output", "Standard Bangla, BN+EN,\n[Region] Std | English"),
    ]
    for idx, (bx, heading, sub) in enumerate(sense_boxes):
        lines.append(f'  <rect x="{bx}" y="268" width="156" height="80" rx="6" fill="{PALETTE["bg"]}" stroke="{PALETTE["border"]}"/>')
        lines.append(f'  <text x="{bx + 10}" y="288" font-family="Inter, sans-serif" font-size="12" font-weight="700" fill="{PALETTE["ink"]}">{escape(heading)}</text>')
        for li, sline in enumerate(sub.split("\n")):
            lines.append(f'  <text x="{bx + 10}" y="{307 + li * 16}" font-family="Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{escape(sline)}</text>')
        if idx < len(sense_boxes) - 1:
            ax = bx + 158
            lines.append(f'  <line x1="{ax}" y1="308" x2="{ax + 18}" y2="308" stroke="{PALETTE["green"]}" stroke-width="1.8"/>')
            lines.append(f'  <polygon points="{ax + 20},308 {ax + 13},304 {ax + 13},312" fill="{PALETTE["green"]}"/>')

    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_voice_ablation_svg(metrics: dict, out_path: Path) -> bool:
    asr = (metrics.get("voice") or {}).get("asr_eval") or {}
    ordered = [
        ("human_recordings", "Human studio recordings (IndicTTS ref)", PALETTE["slate"]),
        ("step0_transplant", "Step 0: Articulatory transplant (0 steps)", PALETTE["ochre"]),
        ("ablation_naive_3k", "Ablation: Literal grapheme G2P (3k steps)", PALETTE["red_soft"]),
        ("ablation_plain_3k", "Ablation: Plain English copy start (3k steps)", PALETTE["red_soft"]),
        ("shobdo_v01_raw", "Shobdo Voice v0.1 raw (10k spectral)", PALETTE["red"]),
        ("shobdo_v01_polish", "Shobdo Voice v0.1 + Bangla Polish", PALETTE["green_soft"]),
        ("shobdo_v02_gan_raw", "Shobdo Voice v0.2 GAN raw (20k)", PALETTE["red"]),
        ("shobdo_v02_gan_polish", "Shobdo Voice v0.2 Adversarial GAN + Polish", PALETTE["green"]),
    ]
    rows = []
    for key, label, col in ordered:
        overall = (asr.get(key) or {}).get("overall")
        if overall and "per_pct" in overall:
            rows.append((label, float(overall["per_pct"]), float(overall.get("cer_pct", 0.0)), col))
    if not rows:
        return False

    w = 920
    row_h = 40
    top = 84
    h = top + len(rows) * row_h + 52
    left_label = 340
    chart_w = w - left_label - 86
    max_val = max(max(r[1], r[2]) for r in rows)
    x_max = max(20.0, min(100.0, ((int(max_val) // 10) + 1) * 10.0))

    lines = [svg_header(w, h, "Shobdo Voice Bengali ASR ablation chart (PER and CER, lower is better)")]
    lines.append(f'  <text x="26" y="34" font-family="Inter, sans-serif" font-size="17" font-weight="700" fill="{PALETTE["ink"]}">Shobdo Voice: Controlled Bengali Ablations (Independent BanglaASR Judge)</text>')
    lines.append(f'  <text x="26" y="56" font-family="Inter, sans-serif" font-size="12" fill="{PALETTE["muted"]}">Phoneme Error Rate (PER, solid bar) and Character Error Rate (CER, thin lower bar) on unseen IndicTTS test sentences. Lower is better.</text>')

    # Vertical grid lines
    ticks = 5
    for i in range(ticks + 1):
        val = x_max * i / ticks
        gx = left_label + (val / x_max) * chart_w
        lines.append(f'  <line x1="{gx:.1f}" y1="{top - 10}" x2="{gx:.1f}" y2="{h - 38}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        lines.append(f'  <text x="{gx:.1f}" y="{h - 18}" text-anchor="middle" font-family="Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{val:.0f}%</text>')

    for idx, (label, per, cer, col) in enumerate(rows):
        y = top + idx * row_h
        pw = max(2.0, (min(per, x_max) / x_max) * chart_w)
        cw = max(2.0, (min(cer, x_max) / x_max) * chart_w)
        lines.append(f'  <text x="{left_label - 12}" y="{y + 18}" text-anchor="end" font-family="Inter, sans-serif" font-size="12.5" fill="{PALETTE["ink"]}">{escape(label)}</text>')
        lines.append(f'  <rect x="{left_label}" y="{y + 4}" width="{pw:.1f}" height="15" rx="3" fill="{col}"/>')
        lines.append(f'  <rect x="{left_label}" y="{y + 21}" width="{cw:.1f}" height="7" rx="2" fill="{PALETTE["ink"]}" opacity="0.28"/>')
        lines.append(f'  <text x="{left_label + max(pw, cw) + 8:.1f}" y="{y + 18}" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="{PALETTE["ink"]}">PER {per:.1f}% / CER {cer:.1f}%</text>')

    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def build_vashantor_svg(metrics: dict, out_path: Path) -> bool:
    vash = ((metrics.get("sense") or {}).get("benchmarks") or {}).get("vashantor_dialect_bn") or {}
    by_reg = vash.get("by_region") or {}
    regions = [r for r in ("Chittagong", "Noakhali", "Sylhet", "Barishal", "Mymensingh") if r in by_reg]
    if not regions:
        return False

    w, h = 920, 380
    left, right, top, bottom = 72, 34, 86, 74
    plot_w = w - left - right
    plot_h = h - top - bottom
    max_cer = max(
        max(float(by_reg[r]["cer_pct"]), PUBLISHED_BANGLAT5_CER[r])
        for r in regions
    )
    y_max = max(25.0, ((int(max_cer) // 5) + 1) * 5.0)

    s_mb = ((metrics.get("sense") or {}).get("onnx_export") or {}).get("total_mb")
    s_p = (metrics.get("sense") or {}).get("params")
    s_tag = f"{s_p / 1e6:.2f}M, {s_mb} MB INT8" if (s_p and s_mb) else "37.36M, ~39 MB INT8"
    lines = [svg_header(w, h, "Vashantor 5-region Bangladeshi dialect normalization CER vs published 247M BanglaT5")]
    lines.append(f'  <text x="26" y="34" font-family="Inter, sans-serif" font-size="17" font-weight="700" fill="{PALETTE["ink"]}">Shobdo Sense ({s_tag}) vs Published 247M BanglaT5 (~1 GB) on Vashantor</text>')
    lines.append(f'  <text x="26" y="56" font-family="Inter, sans-serif" font-size="12" fill="{PALETTE["muted"]}">Character Error Rate (CER %, lower is better) across 5 Bangladeshi regional dialects. Region ID accuracy shown above each Shobdo bar.</text>')

    # Horizontal grid
    for i in range(6):
        val = y_max * i / 5
        gy = top + plot_h - (val / y_max) * plot_h
        lines.append(f'  <line x1="{left}" y1="{gy:.1f}" x2="{w - right}" y2="{gy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        lines.append(f'  <text x="{left - 10}" y="{gy + 4:.1f}" text-anchor="end" font-family="Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{val:.0f}%</text>')

    group_w = plot_w / len(regions)
    bar_w = min(46.0, group_w * 0.28)
    for idx, reg in enumerate(regions):
        cx = left + (idx + 0.5) * group_w
        s_cer = float(by_reg[reg]["cer_pct"])
        s_acc = float(by_reg[reg].get("region_acc_pct", 0.0))
        b_cer = PUBLISHED_BANGLAT5_CER[reg]

        sh = (s_cer / y_max) * plot_h
        bh = (b_cer / y_max) * plot_h
        sx = cx - bar_w - 4
        bx = cx + 4
        sy = top + plot_h - sh
        by = top + plot_h - bh

        lines.append(f'  <rect x="{sx:.1f}" y="{sy:.1f}" width="{bar_w:.1f}" height="{sh:.1f}" rx="4" fill="{PALETTE["green"]}"/>')
        lines.append(f'  <text x="{sx + bar_w / 2:.1f}" y="{sy - 6:.1f}" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11" font-weight="700" fill="{PALETTE["green"]}">{s_cer:.1f}%</text>')
        lines.append(f'  <text x="{sx + bar_w / 2:.1f}" y="{sy - 20:.1f}" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" fill="{PALETTE["muted"]}">ID {s_acc:.0f}%</text>')

        lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{PALETTE["slate"]}" opacity="0.65"/>')
        lines.append(f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11" fill="{PALETTE["slate"]}">{b_cer:.1f}%</text>')

        lines.append(f'  <text x="{cx:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="Inter, sans-serif" font-size="13" font-weight="600" fill="{PALETTE["ink"]}">{escape(reg)}</text>')

    # Legend
    ly = h - 22
    lines.append(f'  <rect x="{left}" y="{ly - 10}" width="12" height="12" rx="2" fill="{PALETTE["green"]}"/>')
    lines.append(f'  <text x="{left + 18}" y="{ly}" font-family="Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Shobdo Sense ({s_tag}, multi-task)</text>')
    lines.append(f'  <rect x="{left + 330}" y="{ly - 10}" width="12" height="12" rx="2" fill="{PALETTE["slate"]}" opacity="0.65"/>')
    lines.append(f'  <text x="{left + 348}" y="{ly}" font-family="Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Published BanglaT5 (247M, ~1 GB, single-task baseline)</text>')
    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def build_phoneme_pca_svg(inside_data: dict, out_path: Path) -> bool:
    pts = inside_data.get("phoneme_pca") or []
    if not pts:
        return False

    w, h = 760, 440
    pad_l, pad_r, pad_t, pad_b = 46, 36, 74, 52
    colors = {
        "oral_vowel": PALETTE["green"],
        "nasal_vowel": PALETTE["red"],
        "retroflex": PALETTE["ochre"],
        "consonant": PALETTE["slate"],
    }

    lines = [svg_header(w, h, "2D PCA of 46 learned Bengali phoneme embeddings in Shobdo Voice")]
    lines.append(f'  <text x="26" y="34" font-family="Inter, sans-serif" font-size="17" font-weight="700" fill="{PALETTE["ink"]}">Learned 46-Phoneme Embedding Geometry (2D PCA of Published Shobdo Voice)</text>')
    lines.append(f'  <text x="26" y="54" font-family="Inter, sans-serif" font-size="12" fill="{PALETTE["muted"]}">Oral vowels, nasalized vowels (ঁ), retroflexes (ট/ড/ড়), and Bengali consonants self-organize by articulatory class.</text>')

    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    lines.append(f'  <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" rx="6" fill="{PALETTE["surface"]}" stroke="{PALETTE["border"]}"/>')
    lines.append(f'  <line x1="{pad_l}" y1="{pad_t + ph / 2:.1f}" x2="{pad_l + pw}" y2="{pad_t + ph / 2:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
    lines.append(f'  <line x1="{pad_l + pw / 2:.1f}" y1="{pad_t}" x2="{pad_l + pw / 2:.1f}" y2="{pad_t + ph}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')

    for pt in pts:
        grp = pt.get("group", "consonant")
        if grp == "special":
            continue
        cx = pad_l + 24 + ((float(pt["x"]) + 1.0) / 2.0) * (pw - 48)
        cy = pad_t + ph - 20 - ((float(pt["y"]) + 1.0) / 2.0) * (ph - 40)
        col = colors.get(grp, PALETTE["slate"])
        r = 5.4 if grp in ("retroflex", "nasal_vowel") else 4.0
        lines.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" opacity="0.88"/>')
        lines.append(f'  <text x="{cx + 7:.1f}" y="{cy + 4:.1f}" font-family="ui-monospace, Menlo, monospace" font-size="12" font-weight="600" fill="{col}">{escape(str(pt["symbol"]))}</text>')

    ly = h - 18
    legend = [
        (pad_l, PALETTE["green"], "Oral vowels"),
        (pad_l + 140, PALETTE["red"], "Nasal vowels (ঁ)"),
        (pad_l + 305, PALETTE["ochre"], "Retroflexes (ট, ড, ড়)"),
        (pad_l + 495, PALETTE["slate"], "Other consonants"),
    ]
    for lx, col, label in legend:
        lines.append(f'  <circle cx="{lx + 5}" cy="{ly - 4}" r="4.5" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 15}" y="{ly}" font-family="Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">{escape(label)}</text>')
    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def generate_all_charts(repo_root: Path) -> list[str]:
    charts_dir = repo_root / "docs" / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    metrics_path = repo_root / "web" / "assets" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

    arch = charts_dir / "architecture_overview.svg"
    build_architecture_svg(arch, metrics)
    written.append(str(arch.relative_to(repo_root)))

    if metrics is not None:
        va = charts_dir / "voice_ablation.svg"
        if build_voice_ablation_svg(metrics, va):
            written.append(str(va.relative_to(repo_root)))
        vd = charts_dir / "vashantor_dialects.svg"
        if build_vashantor_svg(metrics, vd):
            written.append(str(vd.relative_to(repo_root)))

    inside_path = repo_root / "web" / "assets" / "inside_data.json"
    if inside_path.exists():
        inside = json.loads(inside_path.read_text(encoding="utf-8"))
        pca = charts_dir / "phoneme_pca.svg"
        if build_phoneme_pca_svg(inside, pca):
            written.append(str(pca.relative_to(repo_root)))

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    written = generate_all_charts(args.repo_root)
    print("Generated charts:", written)


if __name__ == "__main__":
    main()
