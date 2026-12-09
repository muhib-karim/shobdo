"""Generate gallery-editorial SVG charts directly from Shobdo metrics (pure stdlib)."""
from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path

PALETTE = {
    "bg": "#F8F9FA", "surface": "#FFFFFF", "subtle": "#F1F3F6", "border": "#DCE2EA", "grid": "#E2E8F0",
    "ink": "#0B132B", "muted": "#475569", "red": "#C81D25", "red_soft": "#E5989B", "green": "#0E6B50",
    "green_soft": "#6EB29C", "ochre": "#9A5B13", "slate": "#475569", "blue": "#1D4ED8",
}
PUBLISHED_BANGLAT5_CER = {"Chittagong": 20.4, "Noakhali": 18.6, "Sylhet": 17.2, "Barishal": 15.0, "Mymensingh": 8.2}
_SANS, _MONO = "Plus Jakarta Sans, Inter, sans-serif", "ui-monospace, Menlo, monospace"


def svg_header(w: int, h: int, title: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">\n'
            f'  <rect width="{w}" height="{h}" rx="10" fill="{PALETTE["bg"]}" stroke="{PALETTE["border"]}" stroke-width="1.2"/>\n')


def _txt(x: float, y: float, s: str, sz: float = 12, fill: str | None = None, wt: int | None = None, anc: str | None = None, mono: bool = False) -> str:
    a, w = (f' text-anchor="{anc}"' if anc else ""), (f' font-weight="{wt}"' if wt else "")
    return f'  <text x="{x:.1f}" y="{y:.1f}"{a} font-family="{_MONO if mono else _SANS}" font-size="{sz}"{w} fill="{fill or PALETTE["ink"]}">{escape(s)}</text>'


def _rect(x: float, y: float, w: float, h: float, fill: str, rx: float = 0, stroke: str | None = None, op: float | None = None) -> str:
    ex = (f' rx="{rx}"' if rx else "") + (f' stroke="{stroke}"' if stroke else "") + (f' opacity="{op}"' if op is not None else "")
    return f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"{ex} fill="{fill}"/>'


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, w: float = 1, dash: str | None = None) -> str:
    return f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"


def _dot(cx: float, cy: float, r: float, fill: str, op: float | None = None) -> str:
    return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}"' + (f' opacity="{op}"' if op is not None else "") + "/>"


def _path(pts: list[tuple[float, float]], stroke: str, w: float = 2.6, dash: str | None = None, op: float | None = None) -> str:
    d = " ".join(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}' for i, (x, y) in enumerate(pts))
    return f'  <path d="{d}" fill="none" stroke="{stroke}" stroke-width="{w}"' + (f' stroke-dasharray="{dash}"' if dash else "") + (f' opacity="{op}"' if op is not None else "") + "/>"


def _start(w: int, h: int, aria: str, title: str, sub: str, tsz: int = 17, tx: int = 26, ty: int = 34, sy: int = 56) -> list[str]:
    return [svg_header(w, h, aria), _txt(tx, ty, title, sz=tsz, wt=800), _txt(tx, sy, sub, fill=PALETTE["muted"])]


def _grid(lines: list[str], axis: str, x0: float, x1: float, y0: float, y1: float, lo: float, hi: float, fmt_fn, n: int = 5, lbl_pos: float = 0) -> None:
    span = max(hi - lo, 1e-6)
    for i in range(n + 1):
        v = lo + (hi - lo) * i / n
        if axis == "x":
            gx = x0 + (v - lo) / span * (x1 - x0)
            lines += [_line(gx, y0, gx, y1, PALETTE["grid"]), _txt(gx, lbl_pos, fmt_fn(v), sz=11, fill=PALETTE["muted"], anc="middle")]
        else:
            gy = y1 - (v - lo) / span * (y1 - y0)
            lines += [_line(x0, gy, x1, gy, PALETTE["grid"]), _txt(x0 - 10, gy + 4, fmt_fn(v), sz=11, fill=PALETTE["muted"], anc="end")]


def _legend(lines: list[str], ly: float, items: list[tuple[float, str, str, str, float | None]]) -> None:
    for lx, kind, col, label, op in items:
        if kind == "rect":
            lines += [_rect(lx, ly - 10, 12, 12, col, rx=2, op=op), _txt(lx + 18, ly, label)]
        elif kind == "circle":
            lines += [_dot(lx + 5, ly - 4, 4.5, col), _txt(lx + 15, ly, label)]
        else:
            lines += [_line(lx, ly - 4, lx + 24, ly - 4, col, w=2, dash="5,4"), _txt(lx + 32, ly, label)]


def _save(out_path: Path, lines: list[str]) -> bool:
    out_path.write_text("\n".join([*lines, "</svg>\n"]), encoding="utf-8")
    return True


def _hbar_svg(out_path: Path, w: int, top: int, rh: int, left: int, rpad: int, bpad: int, aria: str, title: str, sub: str,
              x_max: float, x_fmt, rows: list[tuple], bar_spec: tuple, legend_items: list | None = None) -> bool:
    h, cw = top + len(rows) * rh + bpad, w - left - rpad
    lines = _start(w, h, aria, title, sub)
    _grid(lines, "x", left, left + cw, top - 10, h - bpad + 14, 0.0, x_max, x_fmt, lbl_pos=h - bpad + 32)
    y1, h1, r1, y2, h2, op2, vfill = bar_spec
    for idx, (lbl, lcol, lwt, v1, c1, v2, c2, vtxt) in enumerate(rows):
        y = top + idx * rh
        w1, w2 = max(2.0, max(0.0, min(v1, x_max)) / x_max * cw), max(2.0, max(0.0, min(v2, x_max)) / x_max * cw)
        lines += [_txt(left - 12, y + 18, lbl, sz=12.5, fill=lcol, wt=lwt, anc="end"), _rect(left, y + y1, w1, h1, c1, rx=r1),
                  _rect(left, y + y2, w2, h2, c2, rx=2, op=op2), _txt(left + max(w1, w2) + 8, y + 18, vtxt, sz=11.5, fill=vfill, mono=True)]
    if legend_items:
        _legend(lines, h - 10, legend_items)
    return _save(out_path, lines)


def build_architecture_svg(out_path: Path, metrics: dict | None = None) -> None:
    m = metrics or {}
    v, s = m.get("voice") or {}, m.get("sense") or {}
    v2, s2, e1, r1 = m.get("voice_v2") or {}, m.get("sense_v2") or {}, m.get("ear_v1") or {}, m.get("read_v1") or {}
    v_mb, vl_meta = (v.get("onnx_export") or {}).get("size_mb"), (v.get("onnx_export_lite") or {})
    vl_mb, vl_p = vl_meta.get("size_mb"), vl_meta.get("params")
    v2_mb = ((v2.get("lite_v2") or {}).get("eval") or {}).get("onnx_safe_int8_mb") or (v2.get("voice_v2_verification") or {}).get("onnx_safe_int8_mb")
    v2_pro_mb = ((v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("onnx_safe_int8_mb")
    v2_lite_p = (v2.get("lite_v2") or {}).get("params") or ((v2.get("voice_v2_verification") or {}).get("params") or {}).get("lite_v2")
    v2_pro_p = (v2.get("pro_a_sf_plus") or {}).get("params") or ((v2.get("voice_v2_verification") or {}).get("params") or {}).get("pro_a_sf_plus")
    s_mb, s_p, scfg = (s.get("onnx_export") or {}).get("total_mb"), s.get("params"), (s2.get("config") or s.get("config") or {})
    enc_l, enc_k = scfg.get("enc_layers", 3), scfg.get("enc_loops", 4)
    v_lbl = f"{v2_mb} MB Lite / {v2_pro_mb} MB Pro INT8" if (v2_mb and v2_pro_mb) else (f"{v_mb} MB Full" + (f" / {vl_mb} MB Lite" if vl_mb else "") + (f" / {v2_mb} MB v2 INT8" if v2_mb else "") if v_mb else "~22.5 MB ONNX")
    v_plbl = f"{v2_lite_p / 1e6:.2f}M Lite / {v2_pro_p / 1e6:.2f}M Pro" if (v2_lite_p and v2_pro_p) else f"4.53M Full / {vl_p / 1e6:.2f}M Lite" if vl_p else "4.53M Full / 3.94M Lite"
    s2_exp = s2.get("export_pure_int8") or {}
    s_p_use = s2.get("params") or s_p
    s_mb_use = s2_exp.get("total_mb") or s_mb
    s_plbl = f"{s_p_use / 1e6:.2f}M params" if s_p_use else "45.23M params"
    s_mlbl = f"{s_mb_use} MB INT8 ONNX" if s_mb_use else "Pure-INT8 ONNX"
    e_p, e_mb = e1.get("params"), (e1.get("onnx_export") or {}).get("size_mb")
    e_plbl = f"{e_p / 1e6:.2f}M params" if e_p else "20.56M params"
    e_mlbl = f"{e_mb} MB Selective INT8" if e_mb else "<25 MB Selective INT8"
    r_det_p, r_rec_p, r_mb = r1.get("det_params"), r1.get("rec_params_with_sgm"), (r1.get("onnx_export") or {}).get("total_mb")
    r_plbl = f"{(r_det_p + r_rec_p) / 1e6:.2f}M params" if (r_det_p and r_rec_p) else "2.86M params"
    r_mlbl = f"{r_mb} MB total INT8" if r_mb else "<12 MB total INT8"

    lines = _start(960, 704, "Shobdo four-modality edge architecture running locally in browser WASM, Python, Node, and Android",
                   "Shobdo Architecture: Four Compact Bangla Edge Models, Zero Server Calls",
                   "Clean-room Apache-2.0 Voice, Sense, Ear ASR, and Read OCR running locally under 30 MB per ONNX shard.", tsz=18, tx=28, ty=38, sy=59)
    tracks = (
        (80, 136, PALETTE["red"], f"1. Shobdo Voice v2.0 ({v_plbl} Safe-INT8, {v_lbl}, 24 kHz)", (
            ("shobdo_norm + G2P", "10-stage normalizer,\nschwa, 67-sym v2 schema"),
            ("4L Encoder + Dur", "Articulatory transplant\n+ multi-locale FiLM"),
            ("2L Prosody Stack", "Log F0, voicing logit,\nframe RMS energy"),
            ("5L Acoustic Stack", "Complex cepstra + noise\n(Lite prunes all 5 attns)"),
            ("Source-Filter + Polish", "Band-limited pulse train\n+ 24 kHz DSP Polish"),
        )),
        (234, 136, PALETTE["green"], f"2. Shobdo Sense ({s_plbl}, {s_mlbl} split <30 MB/file, 10 modes)", (
            ("10-Mode Tag + Feats", "<bn> <mix> <dialect> <fix>\n+ 6 v2 tags, 20-d feats"),
            (f"{enc_l}x{enc_k} Looped Encoder", f"{enc_l} blocks x {enc_k} loops\n({enc_l * enc_k}L effective depth)"),
            ("Loop-2 Region + K/V", "Auxiliary 5-region head\n+ precomputed cross K/V"),
            ("8L Flan-T5 Decoder", "Warm-started KV-cached\n8,192 bilingual SPM"),
            ("Beam-4 + Myers Stitch", "Native ONNX Beam-4,\nunbounded stream stitch"),
        )),
        (388, 136, PALETTE["ochre"], f"3. Shobdo Ear Streaming ASR (ShobdoEar-FC22, {e_plbl}, {e_mlbl}, 16 kHz)", (
            ("16 kHz HTK Log-Mel", "Windowed-sinc FIR +\n80-bin causal frames"),
            ("8x Causal DW Stem", "RMSNorm downsampling\nto 80 ms frame rate"),
            ("14L FastConformer", "Pre-Norm Causal ALiBi,\n<2.1 MB rolling cache"),
            ("SC-CTC (L5, L10)", "Self-conditioned CTC,\n1,025 BPE + <blank>"),
            ("Sense <fix> Router", "0 ConvInteger ops +\nauto <fix>/<mix> route"),
        )),
        (542, 136, PALETTE["blue"], f"4. Shobdo Read Bangla OCR (DBNet-Lite + SVTR-LCNet, {r_plbl}, {r_mlbl})", (
            ("Image / Canvas In", "16 MP / 10 MB guard +\nexact Py/JS parity"),
            ("DBNet-Lite (512)", "Anisotropic unclipping\ny=1.9, x=1.4 for kars"),
            ("H=48 Line Crops", "Aspect-preserving RGB\n[-1, 1] CHW tensor"),
            ("SVTR-LCNet (0 SGM)", "5-stage CNN + 2L MHSA\nreorders visual-left kars"),
            ("NFC Gate + <fix>", "188 NFC CTC symbols;\nconf <0.92 -> Sense"),
        )),
    )
    for ty, th, col, heading, boxes in tracks:
        lines += [_rect(24, ty, 912, th, PALETTE["surface"], rx=8, stroke=PALETTE["border"]),
                  _rect(24, ty, 6, th, col, rx=2), _txt(44, ty + 24, heading, sz=14, fill=col, wt=700)]
        by = ty + 38
        for i, (ttl, sub) in enumerate(boxes):
            bx = 44 + i * 180
            lines += [_rect(bx, by, 156, 80, PALETTE["subtle"], rx=6, stroke=PALETTE["border"]), _txt(bx + 10, by + 20, ttl, wt=700),
                      *(_txt(bx + 10, by + 40 + li * 16, sl, sz=11, fill=PALETTE["muted"]) for li, sl in enumerate(sub.split("\n")))]
            if i < len(boxes) - 1:
                ax, ay = bx + 158, by + 40
                lines += [_line(ax, ay, ax + 18, ay, col, w=1.8), f'  <polygon points="{ax + 20},{ay} {ax + 13},{ay - 4} {ax + 13},{ay + 4}" fill="{col}"/>']
    _save(out_path, lines)


def build_voice_ablation_svg(metrics: dict, out_path: Path) -> bool:
    asr = (metrics.get("voice") or {}).get("asr_eval") or {}
    vl_p = ((metrics.get("voice") or {}).get("onnx_export_lite") or {}).get("params")
    vl_plbl = f"{vl_p / 1e6:.2f}M" if vl_p else "3.94M"
    order = (
        ("human_recordings", "Human studio recordings (IndicTTS ref)", PALETTE["slate"]),
        ("step0_transplant", "Step 0: Articulatory transplant (0 steps)", PALETTE["ochre"]),
        ("ablation_naive_3k", "Ablation: Literal grapheme G2P (3k steps)", PALETTE["red_soft"]),
        ("ablation_plain_3k", "Ablation: Plain English copy start (3k steps)", PALETTE["red_soft"]),
        ("shobdo_v01_raw", "Shobdo Voice spectral raw (no Polish)", PALETTE["red"]),
        ("shobdo_v01_polish", "Shobdo Voice spectral + Bangla Polish", PALETTE["green_soft"]),
        ("shobdo_v02_gan_raw", "Shobdo Voice adversarial GAN raw", PALETTE["red"]),
        ("shobdo_v02_gan_polish", "Shobdo Voice adversarial GAN + Polish", PALETTE["green"]),
        ("shobdo_lite_gan_polish", f"Shobdo Voice Lite ({vl_plbl} SE-FiLM + GAN)", PALETTE["ink"]),
    )
    rows = [(lbl, PALETTE["ink"], None, float(ov["per_pct"]), col, float(ov.get("cer_pct", 0.0)), PALETTE["ink"],
             f"PER {float(ov['per_pct']):.2f}% / CER {float(ov.get('cer_pct', 0.0)):.2f}%")
            for k, lbl, col in order if (ov := (asr.get(k) or {}).get("overall")) and "per_pct" in ov]
    if not rows:
        return False
    x_max = max(20.0, min(100.0, ((int(max(max(r[3], r[5]) for r in rows)) // 10) + 1) * 10.0))
    n_sent = (asr.get("human_recordings") or {}).get("overall", {}).get("n_sentences", "")
    return _hbar_svg(out_path, 940, 84, 40, 345, 135, 52, "Shobdo Voice Bengali ASR ablation chart (PER and CER, lower is better)",
                     "Shobdo Voice: Controlled Bengali Ablations (Independent BanglaASR Judge)",
                     f"Phoneme Error Rate (PER, solid bar) and Character Error Rate (CER, thin lower bar) on {n_sent} unseen IndicTTS test sentences. Lower is better.",
                     x_max, lambda v: f"{v:.0f}%", rows, (4, 15, 3, 21, 7, 0.25, PALETTE["ink"]))


def build_layer_lesion_svg(inside_data: dict, out_path: Path) -> bool:
    if not (sweep := inside_data.get("layer_lesion_sweep") or []):
        return False
    x_max = ((int(max(5.0, *(max(abs(float(r["attn_delta_per"])), abs(float(r["ffn_delta_per"]))) for r in sweep))) // 5) + 1) * 5.0
    rows = [(str(r["label"]), PALETTE["red"] if r.get("stack") == "Acoustic" else PALETTE["ink"], 600,
             float(r["attn_delta_per"]), PALETTE["red"], float(r["ffn_delta_per"]), PALETTE["ink"],
             f"Attn {float(r['attn_delta_per']):+.2f}% | FFN {float(r['ffn_delta_per']):+.2f}%") for r in sweep]
    return _hbar_svg(out_path, 920, 80, 34, 148, 185, 54, "22-point layer-by-layer sublayer lesion sweep across all 11 blocks of Shobdo Voice",
                     "22-Point Layer-by-Layer Sublayer Lesion Sweep (All 11 Transformer Blocks)",
                     "Change in held-out Bengali PER (%) when zeroing each block's Self-Attention vs Conv+FFN sublayer. Acoustic attentions contribute near-zero error.",
                     x_max, lambda v: f"+{v:.0f}%", rows, (3, 11, 2, 16, 11, 0.82, PALETTE["muted"]),
                     [(26, "rect", PALETTE["red"], "Self-Attention muted", None), (200, "rect", PALETTE["ink"], "Depthwise Conv + FFN muted", 0.82)])


def build_vashantor_svg(metrics: dict, out_path: Path) -> bool:
    s = metrics.get("sense") or {}
    by_reg = (((s.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("by_region")) or {}
    if not (regions := [r for r in PUBLISHED_BANGLAT5_CER if r in by_reg]):
        return False
    w, h, left, right, top, bottom = 920, 384, 72, 34, 88, 74
    pw, ph = w - left - right, h - top - bottom
    y_max = max(25.0, ((int(max(max(float(by_reg[r]["cer_pct"]), PUBLISHED_BANGLAT5_CER[r]) for r in regions)) // 5) + 1) * 5.0)
    s_mb, s_p = (s.get("onnx_export") or {}).get("total_mb"), s.get("params")
    s_tag = f"{s_p / 1e6:.2f}M, {s_mb} MB INT8" if (s_p and s_mb) else "37.36M, ~39 MB INT8"
    lines = _start(w, h, "Vashantor 5-region Bangladeshi dialect normalization CER vs published 247M BanglaT5",
                   f"Shobdo Sense ({s_tag}) vs Published 247M BanglaT5 (~1 GB) on Vashantor",
                   "Character Error Rate (CER %, lower is better) across 5 Bangladeshi regional dialects. Region ID accuracy shown above each Shobdo bar.")
    _grid(lines, "y", left, w - right, top, top + ph, 0.0, y_max, lambda v: f"{v:.0f}%")
    gw, bw = pw / len(regions), min(46.0, pw / len(regions) * 0.28)
    for idx, reg in enumerate(regions):
        cx, sc, sa, bc = left + (idx + 0.5) * gw, float(by_reg[reg]["cer_pct"]), float(by_reg[reg].get("region_acc_pct", 0.0)), PUBLISHED_BANGLAT5_CER[reg]
        sh, bh, sx, bx = sc / y_max * ph, bc / y_max * ph, cx - bw - 4, cx + 4
        sy, by = top + ph - sh, top + ph - bh
        lines += [_rect(sx, sy, bw, sh, PALETTE["green"], rx=4), _txt(sx + bw / 2, sy - 6, f"{sc:.1f}%", sz=11, fill=PALETTE["green"], wt=700, anc="middle", mono=True),
                  _txt(sx + bw / 2, sy - 20, f"ID {sa:.0f}%", sz=10, fill=PALETTE["muted"], anc="middle"),
                  _rect(bx, by, bw, bh, PALETTE["slate"], rx=4, op=0.55), _txt(bx + bw / 2, by - 6, f"{bc:.1f}%", sz=11, fill=PALETTE["slate"], anc="middle", mono=True),
                  _txt(cx, top + ph + 22, reg, sz=13, wt=700, anc="middle")]
    _legend(lines, h - 22, [(left, "rect", PALETTE["green"], f"Shobdo Sense ({s_tag}, multi-task)", None),
                            (left + 350, "rect", PALETTE["slate"], "Published BanglaT5 (247M, ~1 GB, single-task)", 0.55)])
    return _save(out_path, lines)


def build_phoneme_pca_svg(inside_data: dict, out_path: Path) -> bool:
    if not (pts := inside_data.get("phoneme_pca") or []):
        return False
    w, h, pl, pr, pt_y, pb = 760, 440, 46, 36, 74, 52
    pw, ph = w - pl - pr, h - pt_y - pb
    colors = {"oral_vowel": PALETTE["green"], "nasal_vowel": PALETTE["red"], "retroflex": PALETTE["ochre"], "consonant": PALETTE["slate"]}
    lines = _start(w, h, "2D PCA of 46 learned Bengali phoneme embeddings in Shobdo Voice",
                   "Learned 46-Phoneme Embedding Geometry (2D PCA of Published Shobdo Voice)",
                   "Oral vowels, nasalized vowels (ঁ), retroflexes (ট/ড/ড়), and Bengali consonants self-organize by articulatory class.", sy=54)
    lines += [_rect(pl, pt_y, pw, ph, PALETTE["surface"], rx=6, stroke=PALETTE["border"]),
              _line(pl, pt_y + ph / 2, pl + pw, pt_y + ph / 2, PALETTE["grid"]), _line(pl + pw / 2, pt_y, pl + pw / 2, pt_y + ph, PALETTE["grid"])]
    for pt in pts:
        if (grp := pt.get("group", "consonant")) != "special":
            cx, cy = pl + 24 + (float(pt["x"]) + 1.0) / 2.0 * (pw - 48), pt_y + ph - 20 - (float(pt["y"]) + 1.0) / 2.0 * (ph - 40)
            col = colors.get(grp, PALETTE["slate"])
            lines += [_dot(cx, cy, 5.4 if grp in ("retroflex", "nasal_vowel") else 4.0, col, op=0.9), _txt(cx + 7, cy + 4, str(pt["symbol"]), fill=col, wt=600, mono=True)]
    _legend(lines, h - 18, [(pl, "circle", PALETTE["green"], "Oral vowels", None), (pl + 140, "circle", PALETTE["red"], "Nasal vowels (ঁ)", None),
                            (pl + 305, "circle", PALETTE["ochre"], "Retroflexes (ট, ড, ড়)", None), (pl + 495, "circle", PALETTE["slate"], "Other consonants", None)])
    return _save(out_path, lines)


def build_sense_loop_svg(metrics: dict, out_path: Path) -> bool:
    if not (loops := ((metrics.get("sense") or {}).get("advanced_ablations") or {}).get("loop_depth_ablation") or []):
        return False
    w, h, left, right, top, bottom = 880, 320, 72, 46, 80, 66
    pw, ph = w - left - right, h - top - bottom
    y_max = ((int(max(20.0, *(max(float(r["banglatlit_cer_pct"]), float(r["vashantor_cer_pct"])) for r in loops))) // 5) + 1) * 5.0
    lines = _start(w, h, "Shobdo Sense looped encoder depth ablation (1 to 4 recurrent passes)",
                   f"Looped Encoder Depth Scaling (Same Weights Evaluated at 1 to {len(loops)} Loops)",
                   "Held-out CER (%) on Vashantor regional dialects and BanglaTLit as recurrent encoder depth increases (lower is better).")
    _grid(lines, "y", left, w - right, top, top + ph, 0.0, y_max, lambda v: f"{v:.0f}%")
    xs = [left + (pw / 2 if len(loops) == 1 else i / (len(loops) - 1) * pw) for i in range(len(loops))]
    lines += [_txt(x, top + ph + 24, f'{r["loops"]} loop{"s" if r["loops"] > 1 else ""} ({r["effective_encoder_layers"]}L)', sz=12.5, wt=700, anc="middle") for x, r in zip(xs, loops)]
    for col, key, dy in ((PALETTE["red"], "vashantor_cer_pct", -10), (PALETTE["green"], "banglatlit_cer_pct", 18)):
        pts = [(x, top + ph - float(r[key]) / y_max * ph) for x, r in zip(xs, loops)]
        lines.append(_path(pts, col))
        for (x, y), r in zip(pts, loops):
            lines += [_dot(x, y, 4.8, col), _txt(x, y + dy, f"{float(r[key]):.1f}%", sz=11.5, fill=col, wt=700, anc="middle", mono=True)]
    _legend(lines, h - 14, [(left, "rect", PALETTE["red"], "Vashantor 5-Region Dialect CER", None), (left + 250, "rect", PALETTE["green"], "BanglaTLit Official Test CER", None)])
    return _save(out_path, lines)


def build_sense_convergence_svg(metrics: dict, out_path: Path) -> bool:
    if len(curve := (metrics.get("sense") or {}).get("training_curve") or []) < 2:
        return False
    w, h, left, right, top, bottom = 880, 320, 72, 38, 80, 58
    pw, ph, max_step = w - left - right, h - top - bottom, max(int(pt["step"]) for pt in curve)
    vals = [float(pt["val_nll"]) for pt in curve] + [float(pt["train_loss"]) for pt in curve if "train_loss" in pt]
    y_min, y_max = max(0.0, min(vals) - 0.15), max(vals) + 0.15
    span = max(y_max - y_min, 1e-6)
    lines = _start(w, h, "Shobdo Sense training and validation NLL convergence curve",
                   f"Shobdo Sense Convergence Trajectory ({max_step:,} Steps with R-Drop & Cosine SWA)",
                   "Held-out validation token negative log-likelihood (NLL) and smoothed training loss across optimization steps (lower is better).")
    _grid(lines, "y", left, w - right, top, top + ph, y_min, y_max, lambda v: f"{v:.2f}", n=4)
    lines += [_txt(left + (max_step * i / 4) / max(max_step, 1) * pw, top + ph + 20, f"{int(max_step * i / 4):,}", sz=11, fill=PALETTE["muted"], anc="middle") for i in range(5)]
    val_pts = [(left + float(p["step"]) / max(max_step, 1) * pw, top + ph - (float(p["val_nll"]) - y_min) / span * ph) for p in curve]
    tr_pts = [(left + float(p["step"]) / max(max_step, 1) * pw, top + ph - (float(p["train_loss"]) - y_min) / span * ph) for p in curve if "train_loss" in p]
    if tr_pts:
        lines.append(_path(tr_pts, PALETTE["slate"], w=1.8, dash="5,4", op=0.7))
    lx, ly = val_pts[-1]
    lines += [_path(val_pts, PALETTE["green"]), _dot(lx, ly, 4.5, PALETTE["green"]),
              _txt(lx - 8, ly - 10, f'val_nll {float(curve[-1]["val_nll"]):.4f}', sz=11.5, fill=PALETTE["green"], wt=700, anc="end", mono=True)]
    _legend(lines, h - 12, [(left, "rect", PALETTE["green"], "Validation NLL", None), (left + 150, "line", PALETTE["slate"], "Training loss (CE + R-Drop)", None)])
    return _save(out_path, lines)


def generate_all_charts(repo_root: Path) -> list[str]:
    charts_dir = repo_root / "docs" / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    mp, ip = repo_root / "web" / "assets" / "metrics.json", repo_root / "web" / "assets" / "inside_data.json"
    metrics = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None
    inside = json.loads(ip.read_text(encoding="utf-8")) if ip.exists() else None
    arch = charts_dir / "architecture_overview.svg"
    build_architecture_svg(arch, metrics)
    written = [str(arch.relative_to(repo_root))]
    for data, fname, fn in ((metrics, "voice_ablation.svg", build_voice_ablation_svg), (metrics, "vashantor_dialects.svg", build_vashantor_svg),
                            (metrics, "sense_loop_ablation.svg", build_sense_loop_svg), (metrics, "sense_convergence.svg", build_sense_convergence_svg),
                            (inside, "phoneme_pca.svg", build_phoneme_pca_svg), (inside, "layer_lesion_sweep.svg", build_layer_lesion_svg)):
        if data is not None and fn(data, charts_dir / fname):
            written.append(str((charts_dir / fname).relative_to(repo_root)))
    return written


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    print("Generated charts:", generate_all_charts(p.parse_args().repo_root))


if __name__ == "__main__":
    main()
