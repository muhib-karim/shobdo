"""Generate crisp gallery-editorial SVG charts directly from real Shobdo metrics.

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
    "bg": "#F8F9FA",
    "surface": "#FFFFFF",
    "subtle": "#F1F3F6",
    "border": "#DCE2EA",
    "grid": "#E2E8F0",
    "ink": "#0B132B",
    "muted": "#475569",
    "red": "#C81D25",
    "red_soft": "#E5989B",
    "green": "#0E6B50",
    "green_soft": "#6EB29C",
    "ochre": "#9A5B13",
    "slate": "#475569",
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
    v = (metrics or {}).get("voice") or {}
    s = (metrics or {}).get("sense") or {}
    v_mb = (v.get("onnx_export") or {}).get("size_mb")
    vl_mb = (v.get("onnx_export_lite") or {}).get("size_mb")
    s_mb = (s.get("onnx_export") or {}).get("total_mb")
    s_p = s.get("params")
    scfg = s.get("config") or {}
    enc_l = scfg.get("enc_layers", 3)
    enc_k = scfg.get("enc_loops", 4)
    eff_l = enc_l * enc_k

    v_label = f"{v_mb} MB Full" + (f" / {vl_mb} MB Lite" if vl_mb else "") if v_mb else "~22.5 MB ONNX"
    s_plabel = f"{s_p / 1e6:.2f}M params" if s_p else "37.36M params"
    s_mlabel = f"{s_mb} MB INT8 ONNX" if s_mb else "~39 MB INT8 ONNX"

    w, h = 960, 396
    lines = [svg_header(w, h, "Shobdo two-model architecture running locally in browser WASM, Python, and Android")]
    lines.append(
        f'  <text x="28" y="38" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="18" font-weight="800" fill="{PALETTE["ink"]}">Shobdo Architecture: Two Compact Bangla Models, Zero Server Calls</text>'
    )
    lines.append(
        f'  <text x="28" y="59" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12.5" fill="{PALETTE["muted"]}">Bit-for-bit verified Python and JavaScript front-ends powering ONNX Runtime in browsers, CLI, and Android.</text>'
    )

    # Track 1: Shobdo Voice
    lines.append(f'  <rect x="24" y="80" width="912" height="136" rx="8" fill="{PALETTE["surface"]}" stroke="{PALETTE["border"]}"/>')
    lines.append(f'  <rect x="24" y="80" width="6" height="136" rx="2" fill="{PALETTE["red"]}"/>')
    lines.append(f'  <text x="44" y="104" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="14" font-weight="700" fill="{PALETTE["red"]}">1. Shobdo Voice (4.53M Full / 3.79M Pruned Lite, {v_label}, 24 kHz)</text>')

    voice_boxes = [
        (44, "Bengali Script", "Schwa deletion, harmony,\nphala, Hayes-Lahiri weight"),
        (224, "4L Encoder + Dur", "46 phonemes, articulatory\nseeded from tiny-voca"),
        (404, "2L Prosody Stack", "Log F0, voicing logit,\nframe RMS energy"),
        (584, "5L Acoustic Stack", "Complex cepstra + noise\n(Lite prunes all 5 attns)"),
        (764, "Source-Filter + Polish", "Band-limited pulse train +\n24 kHz Bangla DSP Polish"),
    ]
    for idx, (bx, heading, sub) in enumerate(voice_boxes):
        lines.append(f'  <rect x="{bx}" y="118" width="156" height="80" rx="6" fill="{PALETTE["subtle"]}" stroke="{PALETTE["border"]}"/>')
        lines.append(f'  <text x="{bx + 10}" y="138" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" font-weight="700" fill="{PALETTE["ink"]}">{escape(heading)}</text>')
        for li, sline in enumerate(sub.split("\n")):
            lines.append(f'  <text x="{bx + 10}" y="{158 + li * 16}" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{escape(sline)}</text>')
        if idx < len(voice_boxes) - 1:
            ax = bx + 158
            lines.append(f'  <line x1="{ax}" y1="158" x2="{ax + 18}" y2="158" stroke="{PALETTE["red"]}" stroke-width="1.8"/>')
            lines.append(f'  <polygon points="{ax + 20},158 {ax + 13},154 {ax + 13},162" fill="{PALETTE["red"]}"/>')

    # Track 2: Shobdo Sense
    lines.append(f'  <rect x="24" y="234" width="912" height="138" rx="8" fill="{PALETTE["surface"]}" stroke="{PALETTE["border"]}"/>')
    lines.append(f'  <rect x="24" y="234" width="6" height="138" rx="2" fill="{PALETTE["green"]}"/>')
    lines.append(f'  <text x="44" y="258" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="14" font-weight="700" fill="{PALETTE["green"]}">2. Shobdo Sense ({s_plabel}, {s_mlabel} split &lt;30 MB/file)</text>')

    sense_boxes = [
        (44, "Unified Input + Tag", "<bn>, <mix>, <dialect>,\n<fix> + 20-dim features"),
        (224, f"{enc_l}x{enc_k} Looped Encoder", f"{enc_l} unique layers x {enc_k} loops\n({eff_l}-layer effective depth)"),
        (404, "Cross-Attn K/V Cache", "Precomputed once per\nutterance in Encoder ONNX"),
        (584, "8L Flan-T5 Decoder", "Warm-started KV-cached\n8,192 bilingual SPM vocab"),
        (764, "SWA + R-Drop Output", "Standard Bangla, BN+EN,\n[Region] Std | English"),
    ]
    for idx, (bx, heading, sub) in enumerate(sense_boxes):
        lines.append(f'  <rect x="{bx}" y="272" width="156" height="80" rx="6" fill="{PALETTE["subtle"]}" stroke="{PALETTE["border"]}"/>')
        lines.append(f'  <text x="{bx + 10}" y="292" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" font-weight="700" fill="{PALETTE["ink"]}">{escape(heading)}</text>')
        for li, sline in enumerate(sub.split("\n")):
            lines.append(f'  <text x="{bx + 10}" y="{312 + li * 16}" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{escape(sline)}</text>')
        if idx < len(sense_boxes) - 1:
            ax = bx + 158
            lines.append(f'  <line x1="{ax}" y1="312" x2="{ax + 18}" y2="312" stroke="{PALETTE["green"]}" stroke-width="1.8"/>')
            lines.append(f'  <polygon points="{ax + 20},312 {ax + 13},308 {ax + 13},316" fill="{PALETTE["green"]}"/>')

    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_voice_ablation_svg(metrics: dict, out_path: Path) -> bool:
    asr = (metrics.get("voice") or {}).get("asr_eval") or {}
    ordered = [
        ("human_recordings", "Human studio recordings (IndicTTS ref)", PALETTE["slate"]),
        ("step0_transplant", "Step 0: Articulatory transplant (0 steps)", PALETTE["ochre"]),
        ("ablation_naive_3k", "Ablation: Literal grapheme G2P (3k steps)", PALETTE["red_soft"]),
        ("ablation_plain_3k", "Ablation: Plain English copy start (3k steps)", PALETTE["red_soft"]),
        ("shobdo_v01_raw", "Shobdo Voice spectral raw (no Polish)", PALETTE["red"]),
        ("shobdo_v01_polish", "Shobdo Voice spectral + Bangla Polish", PALETTE["green_soft"]),
        ("shobdo_v02_gan_raw", "Shobdo Voice adversarial GAN raw", PALETTE["red"]),
        ("shobdo_v02_gan_polish", "Shobdo Voice adversarial GAN + Polish", PALETTE["green"]),
        ("shobdo_lite_gan_polish", "Shobdo Voice Lite (3.79M pruned + GAN)", PALETTE["ink"]),
    ]
    rows = []
    for key, label, col in ordered:
        overall = (asr.get(key) or {}).get("overall")
        if overall and "per_pct" in overall:
            rows.append((label, float(overall["per_pct"]), float(overall.get("cer_pct", 0.0)), col))
    if not rows:
        return False

    w = 940
    row_h = 40
    top = 84
    h = top + len(rows) * row_h + 52
    left_label = 345
    chart_w = w - left_label - 135
    max_val = max(max(r[1], r[2]) for r in rows)
    x_max = max(20.0, min(100.0, ((int(max_val) // 10) + 1) * 10.0))

    n_sent = (asr.get("human_recordings") or {}).get("overall", {}).get("n_sentences", "")
    lines = [svg_header(w, h, "Shobdo Voice Bengali ASR ablation chart (PER and CER, lower is better)")]
    lines.append(f'  <text x="26" y="34" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="17" font-weight="800" fill="{PALETTE["ink"]}">Shobdo Voice: Controlled Bengali Ablations (Independent BanglaASR Judge)</text>')
    lines.append(f'  <text x="26" y="56" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["muted"]}">Phoneme Error Rate (PER, solid bar) and Character Error Rate (CER, thin lower bar) on {n_sent} unseen IndicTTS test sentences. Lower is better.</text>')

    for i in range(6):
        val = x_max * i / 5
        gx = left_label + (val / x_max) * chart_w
        lines.append(f'  <line x1="{gx:.1f}" y1="{top - 10}" x2="{gx:.1f}" y2="{h - 38}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        lines.append(f'  <text x="{gx:.1f}" y="{h - 18}" text-anchor="middle" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{val:.0f}%</text>')

    for idx, (label, per, cer, col) in enumerate(rows):
        y = top + idx * row_h
        pw = max(2.0, (min(per, x_max) / x_max) * chart_w)
        cw = max(2.0, (min(cer, x_max) / x_max) * chart_w)
        lines.append(f'  <text x="{left_label - 12}" y="{y + 18}" text-anchor="end" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12.5" fill="{PALETTE["ink"]}">{escape(label)}</text>')
        lines.append(f'  <rect x="{left_label}" y="{y + 4}" width="{pw:.1f}" height="15" rx="3" fill="{col}"/>')
        lines.append(f'  <rect x="{left_label}" y="{y + 21}" width="{cw:.1f}" height="7" rx="2" fill="{PALETTE["ink"]}" opacity="0.25"/>')
        lines.append(f'  <text x="{left_label + max(pw, cw) + 8:.1f}" y="{y + 18}" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="{PALETTE["ink"]}">PER {per:.2f}% / CER {cer:.2f}%</text>')

    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def build_layer_lesion_svg(inside_data: dict, out_path: Path) -> bool:
    sweep = inside_data.get("layer_lesion_sweep") or []
    if not sweep:
        return False

    w = 920
    row_h = 34
    top = 80
    h = top + len(sweep) * row_h + 54
    left = 148
    chart_w = w - left - 185
    max_d = max(5.0, *(max(abs(float(r["attn_delta_per"])), abs(float(r["ffn_delta_per"]))) for r in sweep))
    x_max = ((int(max_d) // 5) + 1) * 5.0

    lines = [svg_header(w, h, "22-point layer-by-layer sublayer lesion sweep across all 11 blocks of Shobdo Voice")]
    lines.append(f'  <text x="26" y="34" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="17" font-weight="800" fill="{PALETTE["ink"]}">22-Point Layer-by-Layer Sublayer Lesion Sweep (All 11 Transformer Blocks)</text>')
    lines.append(f'  <text x="26" y="56" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["muted"]}">Change in held-out Bengali PER (%) when zeroing each block\'s Self-Attention vs Conv+FFN sublayer. Acoustic attentions contribute near-zero error.</text>')

    for i in range(6):
        val = x_max * i / 5
        gx = left + (val / x_max) * chart_w
        lines.append(f'  <line x1="{gx:.1f}" y1="{top - 8}" x2="{gx:.1f}" y2="{h - 42}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        lines.append(f'  <text x="{gx:.1f}" y="{h - 24}" text-anchor="middle" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">+{val:.0f}%</text>')

    for idx, r in enumerate(sweep):
        y = top + idx * row_h
        ad = float(r["attn_delta_per"])
        fd = float(r["ffn_delta_per"])
        aw = max(2.0, (max(0.0, ad) / x_max) * chart_w)
        fw = max(2.0, (max(0.0, fd) / x_max) * chart_w)
        lcol = PALETTE["red"] if r.get("stack") == "Acoustic" else PALETTE["ink"]
        lines.append(f'  <text x="{left - 12}" y="{y + 18}" text-anchor="end" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12.5" font-weight="600" fill="{lcol}">{escape(str(r["label"]))}</text>')
        lines.append(f'  <rect x="{left}" y="{y + 3}" width="{aw:.1f}" height="11" rx="2" fill="{PALETTE["red"]}"/>')
        lines.append(f'  <rect x="{left}" y="{y + 16}" width="{fw:.1f}" height="11" rx="2" fill="{PALETTE["ink"]}" opacity="0.82"/>')
        lines.append(f'  <text x="{left + max(aw, fw) + 8:.1f}" y="{y + 18}" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="{PALETTE["muted"]}">Attn {ad:+.2f}% | FFN {fd:+.2f}%</text>')

    ly = h - 10
    lines.append(f'  <rect x="26" y="{ly - 10}" width="11" height="11" rx="2" fill="{PALETTE["red"]}"/>')
    lines.append(f'  <text x="42" y="{ly}" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Self-Attention muted</text>')
    lines.append(f'  <rect x="200" y="{ly - 10}" width="11" height="11" rx="2" fill="{PALETTE["ink"]}" opacity="0.82"/>')
    lines.append(f'  <text x="216" y="{ly}" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Depthwise Conv + FFN muted</text>')
    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def build_vashantor_svg(metrics: dict, out_path: Path) -> bool:
    s = metrics.get("sense") or {}
    vash = (s.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}
    by_reg = vash.get("by_region") or {}
    regions = [r for r in ("Chittagong", "Noakhali", "Sylhet", "Barishal", "Mymensingh") if r in by_reg]
    if not regions:
        return False

    w, h = 920, 384
    left, right, top, bottom = 72, 34, 88, 74
    plot_w = w - left - right
    plot_h = h - top - bottom
    max_cer = max(max(float(by_reg[r]["cer_pct"]), PUBLISHED_BANGLAT5_CER[r]) for r in regions)
    y_max = max(25.0, ((int(max_cer) // 5) + 1) * 5.0)

    s_mb = (s.get("onnx_export") or {}).get("total_mb")
    s_p = s.get("params")
    s_tag = f"{s_p / 1e6:.2f}M, {s_mb} MB INT8" if (s_p and s_mb) else "37.36M, ~39 MB INT8"

    lines = [svg_header(w, h, "Vashantor 5-region Bangladeshi dialect normalization CER vs published 247M BanglaT5")]
    lines.append(f'  <text x="26" y="34" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="17" font-weight="800" fill="{PALETTE["ink"]}">Shobdo Sense ({s_tag}) vs Published 247M BanglaT5 (~1 GB) on Vashantor</text>')
    lines.append(f'  <text x="26" y="56" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["muted"]}">Character Error Rate (CER %, lower is better) across 5 Bangladeshi regional dialects. Region ID accuracy shown above each Shobdo bar.</text>')

    for i in range(6):
        val = y_max * i / 5
        gy = top + plot_h - (val / y_max) * plot_h
        lines.append(f'  <line x1="{left}" y1="{gy:.1f}" x2="{w - right}" y2="{gy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        lines.append(f'  <text x="{left - 10}" y="{gy + 4:.1f}" text-anchor="end" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{val:.0f}%</text>')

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
        lines.append(f'  <text x="{sx + bar_w / 2:.1f}" y="{sy - 20:.1f}" text-anchor="middle" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="10" fill="{PALETTE["muted"]}">ID {s_acc:.0f}%</text>')

        lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{PALETTE["slate"]}" opacity="0.55"/>')
        lines.append(f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11" fill="{PALETTE["slate"]}">{b_cer:.1f}%</text>')

        lines.append(f'  <text x="{cx:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="13" font-weight="700" fill="{PALETTE["ink"]}">{escape(reg)}</text>')

    ly = h - 22
    lines.append(f'  <rect x="{left}" y="{ly - 10}" width="12" height="12" rx="2" fill="{PALETTE["green"]}"/>')
    lines.append(f'  <text x="{left + 18}" y="{ly}" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Shobdo Sense ({s_tag}, multi-task)</text>')
    lines.append(f'  <rect x="{left + 350}" y="{ly - 10}" width="12" height="12" rx="2" fill="{PALETTE["slate"]}" opacity="0.55"/>')
    lines.append(f'  <text x="{left + 368}" y="{ly}" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Published BanglaT5 (247M, ~1 GB, single-task)</text>')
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
    lines.append(f'  <text x="26" y="34" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="17" font-weight="800" fill="{PALETTE["ink"]}">Learned 46-Phoneme Embedding Geometry (2D PCA of Published Shobdo Voice)</text>')
    lines.append(f'  <text x="26" y="54" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["muted"]}">Oral vowels, nasalized vowels (ঁ), retroflexes (ট/ড/ড়), and Bengali consonants self-organize by articulatory class.</text>')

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
        lines.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" opacity="0.9"/>')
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
        lines.append(f'  <text x="{lx + 15}" y="{ly}" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">{escape(label)}</text>')
    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def build_sense_loop_svg(metrics: dict, out_path: Path) -> bool:
    loops = ((metrics.get("sense") or {}).get("advanced_ablations") or {}).get("loop_depth_ablation") or []
    if not loops:
        return False

    w, h = 880, 320
    left, right, top, bottom = 72, 46, 80, 66
    pw, ph = w - left - right, h - top - bottom
    max_cer = max(20.0, *(max(float(r["banglatlit_cer_pct"]), float(r["vashantor_cer_pct"])) for r in loops))
    y_max = ((int(max_cer) // 5) + 1) * 5.0

    lines = [svg_header(w, h, "Shobdo Sense looped encoder depth ablation (1 to 4 recurrent passes)")]
    lines.append(f'  <text x="26" y="34" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="17" font-weight="800" fill="{PALETTE["ink"]}">Looped Encoder Depth Scaling (Same Weights Evaluated at 1 to {len(loops)} Loops)</text>')
    lines.append(f'  <text x="26" y="56" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["muted"]}">Held-out CER (%) on Vashantor regional dialects and BanglaTLit as recurrent encoder depth increases (lower is better).</text>')

    for i in range(6):
        val = y_max * i / 5
        gy = top + ph - (val / y_max) * ph
        lines.append(f'  <line x1="{left}" y1="{gy:.1f}" x2="{w - right}" y2="{gy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        lines.append(f'  <text x="{left - 10}" y="{gy + 4:.1f}" text-anchor="end" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{val:.0f}%</text>')

    pts_v, pts_t = [], []
    for idx, r in enumerate(loops):
        x = left + (pw / 2 if len(loops) == 1 else idx / (len(loops) - 1) * pw)
        yv = top + ph - (float(r["vashantor_cer_pct"]) / y_max) * ph
        yt = top + ph - (float(r["banglatlit_cer_pct"]) / y_max) * ph
        pts_v.append((x, yv, r))
        pts_t.append((x, yt, r))
        lines.append(f'  <text x="{x:.1f}" y="{top + ph + 24}" text-anchor="middle" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12.5" font-weight="700" fill="{PALETTE["ink"]}">{r["loops"]} loop{"s" if r["loops"] > 1 else ""} ({r["effective_encoder_layers"]}L)</text>')

    pv_d = " ".join(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}' for i, (x, y, _) in enumerate(pts_v))
    pt_d = " ".join(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}' for i, (x, y, _) in enumerate(pts_t))
    lines.append(f'  <path d="{pv_d}" fill="none" stroke="{PALETTE["red"]}" stroke-width="2.6"/>')
    lines.append(f'  <path d="{pt_d}" fill="none" stroke="{PALETTE["green"]}" stroke-width="2.6"/>')

    for x, y, r in pts_v:
        lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.8" fill="{PALETTE["red"]}"/>')
        lines.append(f'  <text x="{x:.1f}" y="{y - 10:.1f}" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11.5" font-weight="700" fill="{PALETTE["red"]}">{float(r["vashantor_cer_pct"]):.1f}%</text>')
    for x, y, r in pts_t:
        lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.8" fill="{PALETTE["green"]}"/>')
        lines.append(f'  <text x="{x:.1f}" y="{y + 18:.1f}" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11.5" font-weight="700" fill="{PALETTE["green"]}">{float(r["banglatlit_cer_pct"]):.1f}%</text>')

    ly = h - 14
    lines.append(f'  <rect x="{left}" y="{ly - 10}" width="12" height="12" rx="2" fill="{PALETTE["red"]}"/>')
    lines.append(f'  <text x="{left + 18}" y="{ly}" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Vashantor 5-Region Dialect CER</text>')
    lines.append(f'  <rect x="{left + 250}" y="{ly - 10}" width="12" height="12" rx="2" fill="{PALETTE["green"]}"/>')
    lines.append(f'  <text x="{left + 268}" y="{ly}" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">BanglaTLit Official Test CER</text>')
    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def build_sense_convergence_svg(metrics: dict, out_path: Path) -> bool:
    curve = (metrics.get("sense") or {}).get("training_curve") or []
    if len(curve) < 2:
        return False

    w, h = 880, 320
    left, right, top, bottom = 72, 38, 80, 58
    pw, ph = w - left - right, h - top - bottom
    max_step = max(int(pt["step"]) for pt in curve)
    vals = [float(pt["val_nll"]) for pt in curve] + [float(pt["train_loss"]) for pt in curve if "train_loss" in pt]
    y_min = max(0.0, min(vals) - 0.15)
    y_max = max(vals) + 0.15

    lines = [svg_header(w, h, "Shobdo Sense training and validation NLL convergence curve")]
    lines.append(f'  <text x="26" y="34" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="17" font-weight="800" fill="{PALETTE["ink"]}">Shobdo Sense Convergence Trajectory ({max_step:,} Steps with R-Drop &amp; Cosine SWA)</text>')
    lines.append(f'  <text x="26" y="56" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["muted"]}">Held-out validation token negative log-likelihood (NLL) and smoothed training loss across optimization steps (lower is better).</text>')

    for i in range(5):
        v = y_min + (y_max - y_min) * i / 4
        gy = top + ph - ((v - y_min) / max(y_max - y_min, 1e-6)) * ph
        lines.append(f'  <line x1="{left}" y1="{gy:.1f}" x2="{w - right}" y2="{gy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        lines.append(f'  <text x="{left - 10}" y="{gy + 4:.1f}" text-anchor="end" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{v:.2f}</text>')

    for i in range(5):
        st = max_step * i / 4
        gx = left + (st / max(max_step, 1)) * pw
        lines.append(f'  <text x="{gx:.1f}" y="{top + ph + 20}" text-anchor="middle" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{int(st):,}</text>')

    val_pts, tr_pts = [], []
    for pt in curve:
        x = left + (float(pt["step"]) / max(max_step, 1)) * pw
        yv = top + ph - ((float(pt["val_nll"]) - y_min) / max(y_max - y_min, 1e-6)) * ph
        val_pts.append((x, yv, pt))
        if "train_loss" in pt:
            yt = top + ph - ((float(pt["train_loss"]) - y_min) / max(y_max - y_min, 1e-6)) * ph
            tr_pts.append((x, yt))

    if tr_pts:
        td = " ".join(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}' for i, (x, y) in enumerate(tr_pts))
        lines.append(f'  <path d="{td}" fill="none" stroke="{PALETTE["slate"]}" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.7"/>')
    vd = " ".join(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}' for i, (x, y, _) in enumerate(val_pts))
    lines.append(f'  <path d="{vd}" fill="none" stroke="{PALETTE["green"]}" stroke-width="2.6"/>')
    last_x, last_y, last_pt = val_pts[-1]
    lines.append(f'  <circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="4.5" fill="{PALETTE["green"]}"/>')
    lines.append(f'  <text x="{last_x - 8:.1f}" y="{last_y - 10:.1f}" text-anchor="end" font-family="ui-monospace, Menlo, monospace" font-size="11.5" font-weight="700" fill="{PALETTE["green"]}">val_nll {float(last_pt["val_nll"]):.4f}</text>')

    ly = h - 12
    lines.append(f'  <rect x="{left}" y="{ly - 10}" width="12" height="12" rx="2" fill="{PALETTE["green"]}"/>')
    lines.append(f'  <text x="{left + 18}" y="{ly}" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Validation NLL</text>')
    lines.append(f'  <line x1="{left + 150}" y1="{ly - 4}" x2="{left + 174}" y2="{ly - 4}" stroke="{PALETTE["slate"]}" stroke-width="2" stroke-dasharray="5,4"/>')
    lines.append(f'  <text x="{left + 182}" y="{ly}" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Training loss (CE + R-Drop)</text>')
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
        sl = charts_dir / "sense_loop_ablation.svg"
        if build_sense_loop_svg(metrics, sl):
            written.append(str(sl.relative_to(repo_root)))
        sc = charts_dir / "sense_convergence.svg"
        if build_sense_convergence_svg(metrics, sc):
            written.append(str(sc.relative_to(repo_root)))

    inside_path = repo_root / "web" / "assets" / "inside_data.json"
    if inside_path.exists():
        inside = json.loads(inside_path.read_text(encoding="utf-8"))
        pca = charts_dir / "phoneme_pca.svg"
        if build_phoneme_pca_svg(inside, pca):
            written.append(str(pca.relative_to(repo_root)))
        ls = charts_dir / "layer_lesion_sweep.svg"
        if build_layer_lesion_svg(inside, ls):
            written.append(str(ls.relative_to(repo_root)))

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    written = generate_all_charts(args.repo_root)
    print("Generated charts:", written)


if __name__ == "__main__":
    main()
