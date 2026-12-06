"""Merge Colab telemetry into web/assets/metrics.json, regenerate SVG charts,
and build README.md + docs/TECHNICAL_REPORT.md (--check verifies CI sync).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_charts import generate_all_charts  # noqa: E402

PUBLISHED_BANGLAT5 = {
    "Chittagong": ("20.4%", "33.9%", "44.0"), "Noakhali": ("18.6%", "32.1%", "47.4"),
    "Sylhet": ("17.2%", "28.0%", "51.1"), "Barishal": ("15.0%", "24.6%", "53.5"), "Mymensingh": ("8.2%", "15.5%", "69.1"),
}
_ALIGN = {"l": ":---", "c": ":---:", "r": "---:"}


def fmt(val, suffix: str = "", default: str = "n/a") -> str:
    return default if val is None else f"{val}{suffix}"


def md_table(headers: list[str], aligns: str, rows: list[list]) -> str:
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(_ALIGN[a] for a in aligns) + " |",
        *("| " + " | ".join(str(c) for c in r) + " |" for r in rows),
    ])


def _img(src: str, alt: str, width: str = "100%") -> str:
    return f'<p align="center"><img src="{src}" alt="{alt}" width="{width}" /></p>'


def _pick(d: dict, *keys: str):
    return next((d[k] for k in keys if d.get(k)), None)


def _sec(lines: list[str], heading: str, body: str) -> None:
    if body:
        lines += [heading, "", body, ""]


def merge_metrics(repo_root: Path, voice_json: Path | None, sense_json: Path | None, rambler_json: Path | None) -> dict:
    p = repo_root / "web" / "assets" / "metrics.json"
    merged = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    for key, src in (("voice", voice_json), ("sense", sense_json), ("rambler_eval", rambler_json)):
        if src and src.exists():
            merged[key] = json.loads(src.read_text(encoding="utf-8"))
    if voice_json or sense_json or rambler_json or "generated_utc" not in merged:
        merged["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return merged


def render_voice_table(v: dict) -> str:
    asr = v.get("asr_eval") or {}
    order = (
        ("human_recordings", "Human studio recordings (`IndicTTS_Bengali` reference)"),
        ("step0_transplant", "Step 0: English to Bangla articulatory transplant (0 steps)"),
        ("ablation_naive_3k", "Ablation: Literal grapheme G2P (3k steps)"),
        ("ablation_plain_3k", "Ablation: Plain English copy start (3k steps)"),
        ("shobdo_v01_raw", "Shobdo Voice spectral raw (no Polish)"),
        ("shobdo_v01_polish", "Shobdo Voice spectral + Bangla DSP Polish"),
        ("shobdo_v02_gan_raw", "Shobdo Voice adversarial GAN raw"),
        ("shobdo_v02_gan_polish", "**Shobdo Voice adversarial GAN + Bangla DSP Polish**"),
        ("shobdo_lite_gan_polish", "**Shobdo Voice Lite v0.2 (3.94M, pruned + dilated DW-conv + SE FiLM)**"),
    )
    rows = [
        [lbl, ov["n_sentences"], f"{ov['per_pct']}%", f"{ov['cer_pct']}%", f"{ov['wer_pct']}%",
         fmt((ov.get("contrast_accuracy_pct") or {}).get("retroflex_flap"), "%"),
         fmt((ov.get("contrast_accuracy_pct") or {}).get("retroflex_t"), "%")]
        for k, lbl in order if (ov := (asr.get(k) or {}).get("overall"))
    ]
    return md_table(["Checkpoint / Ablation", "Sentences", "PER (↓)", "CER (↓)", "WER (↓)", "ড় flap acc.", "ট retroflex acc."], "lrrrrrr", rows)


def render_acoustics_table(v: dict) -> str:
    if not (am := v.get("acoustic_metrics") or {}):
        return ""
    rows = [[f"`{k}`", m["n_sentences"], f"**{m['mcd_db']} dB**", m["mr_stft_loss"], m["mel_l1"],
             f"{m['duration_mae_pct']}%", fmt(m.get("f0_mean_err_semitones"), " st")] for k, m in am.items()]
    return md_table(["Checkpoint", "Clips", "DTW MCD (↓ dB)", "MR-STFT (↓)", "Mel L1 (↓)", "Duration MAE (↓)", "Voiced F0 Err (↓ st)"], "lrrrrrr", rows)


def render_sense_table(s: dict) -> str:
    sb = s.get("benchmarks") or {}
    specs = (
        ("banglatlit_bn", "BanglaTLit official test", "`<bn>`", lambda m: f"Exact: {m['exact_pct']}%"),
        ("aksharantar_bn", "Aksharantar held-out", "`<bn>`", lambda m: f"Exact: {m['exact_pct']}%"),
        ("code_mix", "Code-Mixed BN+EN", "`<mix>`", lambda m: f"EN preserved: {m.get('english_preservation_pct', 'n/a')}%"),
        ("asr_fix", "Noisy ASR / Spelling Repair", "`<fix>`", lambda m: f"WER {m.get('wer_before_repair_pct', 'n/a')}% -> {m['wer_pct']}% · Exact: {m['exact_pct']}%"),
        ("vashantor_dialect_bn", "Vashantor 5-Region Dialect (Bangla)", "`<dialect>`", lambda m: f"Region ID: {m['region_acc_pct']}% · EN chrF++: {m.get('english_gloss_chrf2', 'n/a')}"),
        ("vashantor_dialect_bl", "Vashantor 5-Region Dialect (Banglish)", "`<dialect>`", lambda m: f"Region ID: {m['region_acc_pct']}%"),
    )
    rows = [[lbl, tag, m["n"], f"{m['cer_pct']}%", f"{m['wer_pct']}%", m["chrf2"], fn(m)] for k, lbl, tag, fn in specs if (m := sb.get(k))]
    return md_table(["Held-out Benchmark", "Task Tag", "Items", "CER (↓)", "WER (↓)", "chrF++ (↑)", "Key Metric"], "lcrrrrl", rows)


def render_vashantor_table(s: dict) -> str:
    by_reg = (((s.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("by_region")) or {}
    rows = [[r, f"**{m['cer_pct']}%**", f"{m['wer_pct']}%", m["bleu"], f"{m['region_acc_pct']}%", " / ".join(PUBLISHED_BANGLAT5[r])]
            for r in PUBLISHED_BANGLAT5 if (m := by_reg.get(r))]
    return md_table(["Bangladeshi Region", "Shobdo CER", "Shobdo WER", "Shobdo BLEU", "Region ID Acc", "Published 247M BanglaT5 (CER / WER / BLEU)"], "lrrrrc", rows)


def render_loop_table(s: dict) -> str:
    if not (loops := ((s.get("advanced_ablations") or {}).get("loop_depth_ablation")) or []):
        return ""
    rows = [[r["loops"], r["effective_encoder_layers"], f"**{r['banglatlit_cer_pct']}%**", r["banglatlit_chrf2"],
             f"**{r['vashantor_cer_pct']}%**", r["vashantor_bleu"], f"{r['vashantor_region_acc_pct']}%"] for r in loops]
    return md_table(["Recurrent Loops", "Effective Encoder Layers", "BanglaTLit CER (↓)", "BanglaTLit chrF++ (↑)",
                     "Vashantor CER (↓)", "Vashantor BLEU (↑)", "Region ID (↑)"], "rrrrrrr", rows)


def render_quant_audit_table(s: dict) -> str:
    if not (qa := ((s.get("advanced_ablations") or {}).get("int8_quantization_audit")) or {}):
        return ""
    rows = [[f"`{k}`", m["n"], f"{m['fp32_cer_pct']}%", f"**{m['int8_cer_pct']}%**", f"{m['delta_cer_pct']:+.2f}%",
             f"{m['fp32_chrf2']} -> {m['int8_chrf2']}"] for k, m in qa.items()]
    return md_table(["Task", "Held-out Items", "FP32 PyTorch CER", "INT8 ONNX CER", "Delta CER", "chrF++ (FP32 -> INT8)"], "lrrrrr", rows)


def _extract_voice_extra_diagnostics(metrics: dict, inside: dict | None):
    v, ins = metrics.get("voice") or {}, inside or {}
    diag = metrics.get("voice_extra_diagnostics") or v.get("voice_extra_diagnostics") or v.get("extra_diagnostics") or ins.get("voice_extra_diagnostics") or {}
    diag = diag if isinstance(diag, dict) else {}
    confusion = _pick(diag, "phoneme_confusion", "confusion_matrix", "hard_contrast_confusion") or ins.get("phoneme_confusion") or v.get("phoneme_confusion")
    int8_bench = _pick(diag, "voice_int8_onnx", "onnx_int8", "int8_onnx", "int8_benchmark") or v.get("onnx_export_int8") or ins.get("voice_int8_onnx")
    return confusion, int8_bench


def _normalize_confusion_pairs(raw):
    pairs, labels, matrix = [], None, None

    def _add(ref, hyp, count, rate=None):
        if ref is None or hyp is None:
            return
        try:
            c = int(count)
        except (TypeError, ValueError):
            return
        if c > 0:
            pairs.append({"expected": str(ref), "predicted": str(hyp), "count": c, "rate_pct": round(float(rate), 2) if rate is not None else None})

    def _add_items(items):
        for it in items:
            if isinstance(it, dict):
                _add(next((it[k] for k in ("expected", "ref", "target", "from") if k in it), None),
                     next((it[k] for k in ("predicted", "hyp", "actual", "to") if k in it), None),
                     next((it[k] for k in ("count", "n", "freq") if k in it), 0),
                     next((it[k] for k in ("rate_pct", "pct", "rate") if k in it), None))

    if isinstance(raw, list):
        _add_items(raw)
    elif isinstance(raw, dict):
        rl, rm = _pick(raw, "labels", "symbols"), _pick(raw, "matrix", "counts")
        if isinstance(rl, list) and isinstance(rm, list):
            labels, matrix = [str(x) for x in rl], [[int(v or 0) for v in row] for row in rm if isinstance(row, list)]
        if isinstance(src := _pick(raw, "pairs", "top_confusions", "confusions", "substitutions"), list):
            _add_items(src)
        elif labels and matrix:
            for i, ref in enumerate(labels[:len(matrix)]):
                row, tot = matrix[i], sum(matrix[i])
                for j, hyp in enumerate(labels[:len(row)]):
                    if i != j and row[j] > 0:
                        _add(ref, hyp, row[j], (100.0 * row[j] / tot) if tot > 0 else None)
        else:
            for ref, inner in raw.items():
                if isinstance(inner, dict):
                    tot = sum(int(v or 0) for v in inner.values())
                    for hyp, cnt in inner.items():
                        if ref != hyp:
                            _add(ref, hyp, cnt, (100.0 * int(cnt or 0) / tot) if tot > 0 else None)

    pairs.sort(key=lambda x: (-x["count"], x["expected"], x["predicted"]))
    return labels, matrix, pairs


def render_voice_extra_diagnostics(metrics: dict, inside: dict | None) -> str:
    confusion, int8_bench = _extract_voice_extra_diagnostics(metrics, inside)
    blocks: list[str] = []
    if int8_bench:
        entries = (
            [(str(int8_bench.get("label") or int8_bench.get("file") or "Shobdo Voice INT8 ONNX"), int8_bench)]
            if isinstance(int8_bench, dict) and any(k in int8_bench for k in ("size_mb", "cpu_1t_realtime_factor", "realtime_factor_x", "rtf", "file"))
            else [(str(v.get("label") or v.get("file") or k), v) for k, v in int8_bench.items() if isinstance(v, dict)] if isinstance(int8_bench, dict)
            else [(str(v.get("label") or v.get("file") or f"Variant {i + 1}"), v) for i, v in enumerate(int8_bench) if isinstance(v, dict)] if isinstance(int8_bench, list) else []
        )
        if entries:
            rows = []
            for label, e in entries:
                rtf_x = e.get("cpu_1t_realtime_factor", e.get("realtime_factor_x"))
                speed = f"**{rtf_x}x real-time**" if rtf_x is not None else fmt(e.get("rtf"), " RTF", "n/a")
                notes = [s for ok, s in (
                    (e.get("per_pct") is not None, f"PER {e.get('per_pct')}%"),
                    (e.get("delta_per_pct") is not None, f"dPER {float(e['delta_per_pct']):+.2f}%" if e.get("delta_per_pct") is not None else ""),
                    (e.get("mcd_db") is not None, f"MCD {e.get('mcd_db')} dB"),
                    (e.get("size_reduction_pct") is not None, f"-{e.get('size_reduction_pct')}% size"),
                    (bool(e.get("note")), str(e.get("note", ""))),
                ) if ok]
                rows.append([f"`{label}`", f"**{fmt(e.get('size_mb'), ' MB', 'n/a')}**", speed, " · ".join(notes) or "-"])
            blocks.append("#### Voice INT8 ONNX Size & CPU Speed Benchmark\n\n" + md_table(
                ["Variant / Artifact", "On-Disk Size", "1-Thread CPU Speed", "Quality / Fidelity"], "lrrl", rows))
    if confusion:
        labels, matrix, pairs = _normalize_confusion_pairs(confusion)
        sub: list[str] = []
        if labels and matrix and len(labels) <= 12:
            m_rows = [[f"**`{lbl}`**", *(str(matrix[i][j]) if j < len(matrix[i]) else "0" for j in range(len(labels)))] for i, lbl in enumerate(labels[:len(matrix)])]
            sub += ["#### Bengali Hard-Contrast Phoneme Confusion Matrix", "",
                    md_table(["Expected \\ Predicted", *(f"`{l}`" for l in labels)], "l" + "r" * len(labels), m_rows), ""]
        if pairs:
            if not sub:
                sub += ["#### Bengali Hard-Contrast Phoneme Confusions", ""]
            sub.append(md_table(["Expected Phoneme", "Predicted Phoneme", "Substitutions", "Row Rate"], "ccrr",
                                [[f"`{p['expected']}`", f"`{p['predicted']}`", p["count"], f"{p['rate_pct']}%" if p["rate_pct"] is not None else "-"] for p in pairs[:12]]))
        if sub:
            blocks.append("\n".join(sub).strip())
    return "\n\n".join(blocks)


_BADGES = "\n".join(f"  [![{a}]({u})]({h})" for a, u, h in (
    ("Live Studio", "https://img.shields.io/badge/Live%20Studio-muhib--karim.github.io%2Fshobdo-C81D25?style=for-the-badge", "https://muhib-karim.github.io/shobdo/"),
    ("Inside X-Ray Lab", "https://img.shields.io/badge/Inside%20Lab-FFT%20%26%20Lesions-0E6B50?style=for-the-badge", "https://muhib-karim.github.io/shobdo/inside.html"),
    ("Benchmarks", "https://img.shields.io/badge/Benchmarks-Interactive-0B132B?style=for-the-badge", "https://muhib-karim.github.io/shobdo/benchmarks.html"),
    ("Docs", "https://img.shields.io/badge/Docs-SDK%20%26%20ONNX-334155?style=for-the-badge", "https://muhib-karim.github.io/shobdo/docs.html"),
    ("CI", "https://img.shields.io/github/actions/workflow/status/muhib-karim/shobdo/ci.yml?branch=main&style=for-the-badge&label=CI", "https://github.com/muhib-karim/shobdo/actions/workflows/ci.yml"),
    ("License", "https://img.shields.io/badge/License-Apache--2.0-475569?style=for-the-badge", "LICENSE"),
    ("Release", "https://img.shields.io/github/v/release/muhib-karim/shobdo?style=for-the-badge&color=0E6B50", "https://github.com/muhib-karim/shobdo/releases"),
))
_README_HERO = (
    f'<div align="center">\n  <img src="docs/banner.svg" alt="Shobdo banner" width="100%" />\n\n{_BADGES}\n\n'
    "  **Clean-room Apache-2.0 four-modality Bangla Edge-AI platform (Voice, Sense, Ear ASR, Read OCR) running 100% locally in browsers, Python, Node, and Android under 30 MB per shard.**\n"
    "  Zero API keys. Zero backend servers. Zero audio, images, or keystrokes ever leave your device.\n</div>\n\n---\n\n## Model Family"
)
_COLAB = "https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/"
_README_LINKS = (
    "### Live Production Site & Turnkey Offline Apps (GitHub Pages, Zero Backend)\n\n"
    "- **Interactive Studio Pro v2 (Voice + Sense + Ear ASR + Read OCR + Multimodal Pipeline + Phonology Lab):** [muhib-karim.github.io/shobdo](https://muhib-karim.github.io/shobdo/)\n"
    "- **5 Turnkey Offline Bangla Apps:** [Dialect Translator](https://muhib-karim.github.io/shobdo/apps/dialect-translator.html) · [Audiobook Narrator](https://muhib-karim.github.io/shobdo/apps/narrator.html) · [Banglish IME Sandbox](https://muhib-karim.github.io/shobdo/apps/ime-sandbox.html) · [Voice Typing](https://muhib-karim.github.io/shobdo/apps/voice-typing.html) · [Accessibility Reader](https://muhib-karim.github.io/shobdo/apps/a11y-reader.html)\n"
    "- **Inside X-Ray Lab v2 (Live 24 kHz Radix-2 FFT Spectrogram, 22-Point Lesion Sweep, Loop-2 CKA & Ear CTC Spikes):** [muhib-karim.github.io/shobdo/inside.html](https://muhib-karim.github.io/shobdo/inside.html)\n"
    "- **Interactive Benchmarks & Scaling Explorer:** [muhib-karim.github.io/shobdo/benchmarks.html](https://muhib-karim.github.io/shobdo/benchmarks.html)\n"
    "- **Searchable Developer Docs (Python, `@shobdo/*` TypeScript, Android/Kotlin, OpenAI `shobdo serve`):** [muhib-karim.github.io/shobdo/docs.html](https://muhib-karim.github.io/shobdo/docs.html)\n"
    "- **Research Paper & Technical Docs:** [paper/shobdo_paper.tex](paper/shobdo_paper.tex) · [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/TRAINING.md](docs/TRAINING.md)\n"
    "- **Model Cards:** [Voice](docs/MODEL_CARD_VOICE.md) · [Sense](docs/MODEL_CARD_SENSE.md) · [Ear](docs/MODEL_CARD_EAR.md) · [Read](docs/MODEL_CARD_READ.md)\n"
    "- **Governance & Releases:** [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [data/provenance_registry.json](data/provenance_registry.json)\n\n"
    "### Interactive Notebooks (Open in Colab)\n\n"
    + md_table(["Notebook", "What You Can Run (100% CPU, Zero API Keys)", "Launch"], "llc", [
        [f"[{nb}](notebooks/{nb})", desc, f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({_COLAB}{nb})"]
        for nb, desc in (
            ("01_shobdo_quickstart_inference.ipynb", "Bengali minimal-pair phonology trace, all 4 Shobdo Sense modes, 24 kHz Voice synthesis (Full & Lite) with inline audio, and Sense -> Voice chaining"),
            ("02_shobdo_mechanistic_interpretability.ipynb", "Reproducible matplotlib plots from committed telemetry: 46-phoneme 2D PCA, Step-0 vs Trained L2 distances, Acoustic Attention Paradox & 22-point lesion sweep, Roy-Vetterli ranks, and Looped-Encoder depth scaling"),
            ("03_shobdo_voice_v2_finetune_colab.ipynb", "Shobdo Voice v2.0 (bn-IN + bn-BD 67-symbol bilingual schema, Nasal/Flap losses, Safe-INT8 export & SSML-Lite)"),
            ("04_shobdo_sense_v2_regional_dialect.ipynb", "Shobdo Sense v2.0 (10 modes, Loop-2 regional dialect head, streaming Myers stitcher & Pure-INT8 export)"),
            ("05_shobdo_ear_asr_and_read_ocr.ipynb", "Shobdo Ear FC22 cache-aware streaming ASR + Shobdo Read DBNet-Lite/SVTR-CTC Bangla OCR"),
            ("06_shobdo_unified_4modality_benchmark.ipynb", "Shobdo-Bench v1.0 8-axis unified evaluation, paired bootstrap 95% CIs & cross-modal chains"),
        )
    ])
    + "\n\n" + _img("docs/charts/architecture_overview.svg", "Shobdo architecture overview") + "\n\n---\n\n## Scientific & Engineering Findings"
)
_README_FOOTER = (
    '---\n\n## Quickstart\n\n### Python SDK & CLI\n```bash\ngit clone https://github.com/muhib-karim/shobdo.git\ncd shobdo\npip install -e ".[onnx]"\n\n'
    '# Zero-dependency Bengali phonological trace\nshobdo-phonology "বাড়ি আর বারি, কাঁটা আর কাটা, বিজ্ঞান ও স্বাধীন দেশ।"\n\n'
    '# Local 24 kHz ONNX speech synthesis (Full or Pruned Lite)\nshobdo-voice "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির।" --voice female --output tagore.wav\n\n'
    '# Local split INT8 Sense (<bn>, <mix>, <dialect>, <fix>)\nshobdo-sense "afne kila asoin?" --mode "<dialect>"\n```\n\n'
    "### Local Web Studio (Zero Backend)\n```bash\npython3 -m http.server 8080 --directory web\n# Open http://localhost:8080  (Studio, Inside Lab, Benchmarks, Docs)\n```\n\n"
    "### Verify Python <-> JS Parity, Contracts & Android Edge Bundle\n```bash\npython3 scripts/verify_js_parity.py\npython3 scripts/build_report.py --check\n"
    "python3 -m unittest discover -s tests -v\npython3 scripts/export_rambler_bundle.py --models-dir web/models --output dist/v1.0.0 --release-tag v1.0.0 --include-all\n```\n\n"
    "---\n\n## Repository Layout\n\n"
    + md_table(["Path", "Purpose"], "ll", [
        ["`shobdo/`", "Zero-dependency Python SDK (`Phonology`, `VoiceONNX`, `SenseONNX`, `EarONNX`, `ReadONNX`), OpenAI-compatible local server (`shobdo serve`), and CLI entrypoints"],
        ["`shobdo_norm/`", "Deterministic 10-stage Bangla text normalizer (South-Asian numbers, Taka currency, dates, units, honorifics, Latin loanwords)"],
        ["`shobdo_voice/`", "24 kHz source-filter TTS (v0.3 Full/Lite + v2.0 `bn-IN`/`bn-BD` 67-symbol bilingual schema, Nasal/Flap/Margin losses, Safe-INT8, SSML-Lite)"],
        ["`shobdo_sense/`", "Looped articulatory encoder + 8L Flan-T5 decoder (v0.3 4-mode & v2.0 10-mode Loop-2 region head, Myers stitcher, `<30 MB` Pure-INT8)"],
        ["`shobdo_ear/`", "`ShobdoEar-FC22` cache-aware 16 kHz streaming FastConformer + SC-CTC Bangla/Banglish ASR (`<25 MB` Selective INT8, `0` `ConvInteger`)"],
        ["`shobdo_read/`", "`DBNet-Lite` anisotropic line detector + SGM-stripped `SVTR-LCNet` Bangla OCR (`<12 MB` total INT8, `0` SGM nodes)"],
        ["`shobdo_interp/`", "Unified 4-family mechanistic interpretability toolkit (Roy-Vetterli effective rank, looped-encoder CKA, lesion sweeps, CTC spikes)"],
        ["`bench/`", "`Shobdo-Bench v1.0` 8-axis reproducible evaluation harness with paired bootstrap 95% CIs and SHA-256 lockfile verification"],
        ["`autoresearch/`", "Fixed-budget keep/discard AutoResearch protocol (`program.md`) and chronological experiment ledger (`results.tsv`)"],
        ["`paper/`", "Zero-manual-numbers LaTeX manuscript (`shobdo_paper.tex`) with CI-checked generated macros and tables"],
        ["`packages/`", "Strict TypeScript workspaces (`@shobdo/phonology`, `@shobdo/web`, `@shobdo/node`) sharing golden parity vectors"],
        ["`android/`", "Android/Kotlin offline SDK (`android/shobdo-android/`) and `Rambler-Bangla` manifest integration"],
        ["`web/`", "Production multi-page static PWA (`index.html`, `inside.html`, `benchmarks.html`, `docs.html`, `apps/*.html`) + WASM ONNX engines"],
        ["`examples/`", "Runnable Python quickstarts (phonology, Voice ONNX, Sense ONNX, end-to-end Banglish-to-Speech chain)"],
        ["`notebooks/`", "Interactive Google Colab / Jupyter notebooks (quickstart CPU inference, interpretability, Voice/Sense/Ear/Read & 8-axis benchmark)"],
        ["`scripts/`", "Training runners, modular `scripts/reporting/` pipeline, dual-ASR/DTW evaluators, SVG chart & report builders, release integrators"],
        ["`tests/`", "Phonology, normalization, 4-modality model, SDK/CLI, JS syntax, SVG XML, AutoResearch, Bench, paper & repo contract tests"],
    ])
    + "\n\n---\n\n## Known Limits & Honest Caveats\n\n"
    "1. **Accent Coverage (`bn-IN` & `bn-BD`):** Shipped v0.3 Voice weights (`shobdo-voice-v0.1.onnx` / `lite`) were trained on Standard Indian Bengali (`SPRINGLab/IndicTTS_Bengali`, CC-BY-4.0), intentionally excluding CC-BY-SA-4.0 audio to preserve clean Apache-2.0 weights. Shobdo Voice v2.0 introduces multi-locale `bn-IN` + `bn-BD` FiLM conditioning and clean-room Bangladeshi (`SUBAK.KO`, CC-BY-4.0) training support (see [docs/MODEL_CARD_VOICE.md](docs/MODEL_CARD_VOICE.md)).\n"
    "2. **Automated Metrics != Human Ear:** Dual ASR (`BanglaASR` + `whisper-large-v3-turbo`) and objective DTW MCD / F0 metrics verify intelligibility and spectral fidelity, not expressive warmth. Listen directly to the A/B audio deck at [muhib-karim.github.io/shobdo/#samples](https://muhib-karim.github.io/shobdo/#samples).\n"
    "3. **Deterministic Schwa Exceptions:** Rare archaic borrowings and novel proper nouns can still retain or drop an unexpected medial schwa in the rule-based front-end.\n"
    "4. **Synthetic Code-Mix & Dictation Bounds:** `<mix>` and `<fix>` training templates cover common Banglish, phonetic confusion (`স/শ/ষ`, `ন/ণ`, `র/ড়`), and punctuation errors; real-world spontaneous errors are broader and tracked zero-shot via `Rambler-Bangla`.\n\n"
    "---\n\n## Citation & Open-Source Attribution\n\n```bibtex\n@software{karim2026shobdo,\n  author = {Karim, Muhib},\n"
    "  title = {Shobdo: Compact Open-Source Bangla Speech and Script Intelligence on the Edge},\n  year = {2026},\n  license = {Apache-2.0},\n"
    "  url = {https://github.com/muhib-karim/shobdo}\n}\n```\n\n"
    "Shobdo builds transparently on generous open-source research (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [CITATION.cff](CITATION.cff)):\n\n"
    "- **Muhammed Nazeem ([n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca)):** 4.5M source-filter neural TTS architecture and English foundation checkpoint (Apache-2.0).\n"
    "- **Ekansh Srivastva ([77ethers/alpa](https://github.com/77ethers/alpa), [77ethers/alpa-sense](https://github.com/77ethers/alpa-sense)):** Articulatory weight transplant, zero-retrain DSP `Polish`, looped-encoder Sense architecture, and mechanistic interpretability blueprint.\n"
    "- **Open Bengali Datasets & Models:** `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `aplycaebous/BanglaTLit` (MIT), `zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0), `ai4bharat/Aksharantar` (CC-BY-4.0), `google/flan-t5-small` (Apache-2.0), and `bangla-speech-processing/BanglaASR` (MIT).\n"
)


def _format_sense_v2_size(ex: dict) -> str:
    tot = ex.get("total_mb")
    if tot is None:
        tot = (ex.get("bundle_gate") or {}).get("total_mb")
    if ex.get("enc_mb") is not None and ex.get("dec_mb") is not None:
        tot_s = f" (`{tot} MB` total)" if tot is not None else ""
        return f"Pure-INT8 `{ex['enc_mb']} + {ex['dec_mb']} MB`{tot_s}"
    if ex.get("enc_io_mb") is not None and ex.get("enc_step_mb") is not None:
        tot_s = f" (`{tot} MB` total)" if tot is not None else ""
        return f"Pure-INT8 enc `{ex['enc_io_mb']} + {ex['enc_step_mb']} MB`{tot_s}"
    if tot is not None:
        return f"Pure-INT8 `{tot} MB`"
    return ""


def _load_autoresearch_summary(repo_root: Path) -> tuple[list, dict]:
    tsv = repo_root / "autoresearch" / "results.tsv"
    if not tsv.is_file():
        return [], {}
    try:
        from scripts.autoresearch_ledger import best_by_track, load_results
        rows = load_results(tsv)
        return rows, best_by_track(rows)
    except Exception:
        return [], {}


def render_v2_technical_sections(metrics: dict, repo_root: Path | None = None) -> str:
    v2 = metrics.get("voice_v2") or {}
    s2 = metrics.get("sense_v2") or {}
    e1 = metrics.get("ear_v1") or {}
    r1 = metrics.get("read_v1") or {}
    wc = metrics.get("wave_c") or {}
    ar_rows, ar_best = _load_autoresearch_summary(repo_root or REPO_ROOT)
    if not any((v2, s2, e1, r1, wc, ar_best)):
        return ""

    lines = ["## 4. Shobdo v1.0 Live Multi-Modality Telemetry (Voice v2, Sense v2, Ear ASR, Read OCR, Wave C & AutoResearch)", ""]
    sub_idx = 0
    if v2:
        sub_idx += 1
        lines += [f"### 4.{sub_idx} Shobdo Voice v2.0 (`bn-IN` + `bn-BD`, Safe-INT8 & Phonology v2.0 Lift)", ""]
        if al2 := (v2.get("phonology_v2_alignment_lift") or {}):
            yl = al2.get("yield_lift_pct_ci") or {}
            mp = al2.get("mean_token_prob_ci") or {}
            lines.append(
                f"- **Forced-Alignment Lift (`{al2.get('n_clips', 'n/a')}` IndicTTS clips):** `{al2.get('v1_accept_pct', 'n/a')}%` -> **`{al2.get('v2_accept_pct', 'n/a')}%`** "
                f"(diff `{yl.get('diff_mean', 'n/a')}%`, 95% CI `[{yl.get('ci_low', 'n/a')}, {yl.get('ci_high', 'n/a')}]`, `p={yl.get('p_value', 'n/a')}`; "
                f"mean token prob `{mp.get('mean_b', 'n/a')} -> {mp.get('mean_a', 'n/a')}`, `p={mp.get('p_value', 'n/a')}`)."
            )
        if vv2 := (v2.get("voice_v2_verification") or {}):
            prm = vv2.get("params") or {}
            dsp_n = vv2.get("excluded_dsp_nodes")
            dsp_note = f"{dsp_n} DSP vocoder projection nodes preserved in FP32" if dsp_n is not None else "all DSP vocoder projection nodes preserved in FP32"
            lines.append(
                f"- **Safe-INT8 & Track Verification (`{v2.get('gpu', 'n/a')}`):** FP32 `{fmt(vv2.get('onnx_fp32_mb'), ' MB')}` -> Safe-INT8 **`{fmt(vv2.get('onnx_safe_int8_mb'), ' MB')}`** "
                f"at **`{fmt(vv2.get('cpu_1t_rtf'), 'x')}`** 1-thread CPU RTF ({dsp_note}; params: "
                + ", ".join(f"`{k}={int(val):,}`" for k, val in prm.items()) + ")."
            )
        v2_eval_rows = []
        for var_key, lbl in (("lite_v2", "Voice v2 Lite"), ("pro_a_sf_plus", "Voice v2 Pro-A SF+")):
            ev = (v2.get(var_key) or {}).get("eval") or {}
            if ev:
                fp_ov = (ev.get("bangla_asr_fp32") or {}).get("overall") or {}
                i8_ov = ev.get("bangla_asr_safe_int8") or {}
                v2_eval_rows.append([
                    lbl, fmt(fp_ov.get("per_pct"), "%"), fmt(i8_ov.get("per_pct"), "%"),
                    fmt(ev.get("delta_per_int8_vs_fp32"), "%"), fmt(ev.get("onnx_safe_int8_mb"), " MB"), fmt(ev.get("cpu_1t_rtf"), "x"),
                ])
        if v2_eval_rows:
            lines += ["", md_table(["Voice v2 Track", "FP32 PER (↓)", "Safe-INT8 PER (↓)", "Delta PER", "Safe-INT8 Size", "1T CPU RTF"], "lrrrrr", v2_eval_rows)]
        lines.append("")

    if s2:
        sub_idx += 1
        lines += [f"### 4.{sub_idx} Shobdo Sense v2.0 (10-Mode Looped Seq2Seq & Loop-2 Region Peak)", ""]
        ex2 = s2.get("export_pure_int8") or {}
        sz_s = _format_sense_v2_size(ex2)
        lat_s = f", 4-loop 1T enc `{ex2['cpu_1t_4loop_enc_ms']} ms`" if ex2.get("cpu_1t_4loop_enc_ms") is not None else ""
        lines.append(
            f"- **Verified Architecture (`{s2.get('gpu', 'n/a')}`):** `{s2.get('params', 'n/a'):,}` params"
            if isinstance(s2.get("params"), int)
            else f"- **Verified Architecture (`{s2.get('gpu', 'n/a')}`):** `{s2.get('params', 'n/a')}` params"
        )
        lines[-1] += f", Loop-2 5-region accuracy **`{s2.get('loop2_region_id_acc_pct', 'n/a')}%`**, `{s2.get('leakage_violations', 0)}` leakage violations" + (f", {sz_s}{lat_s}." if sz_s else ".")
        if per_reg := (s2.get("loop2_region_per_region_pct") or {}):
            lines += ["", md_table(["Bangladeshi Region", "Loop-2 Region ID Acc (↑)"], "lr", [[r, f"**{acc}%**"] for r, acc in sorted(per_reg.items())])]
        if cka_steps := ((s2.get("interpretability") or {}).get("loop_cka_steps") or []):
            lines += ["", md_table(["Encoder Loop Transition", "Linear CKA"], "cr", [[f"Loop {st['from_loop']} -> Loop {st['to_loop']}", f"`{st['linear_cka']:.6f}`"] for st in cka_steps])]
        if s2_b := (s2.get("benchmarks") or {}):
            lines += ["", render_sense_table(s2)]
        if s2_new := (s2.get("new_modes_v2_benchmarks") or {}):
            nm_rows = [[f"`{m}`", it.get("n", "--"), fmt(it.get("cer_pct"), "%"), fmt(it.get("wer_pct"), "%"), fmt(it.get("exact_pct"), "%"), fmt(it.get("chrf2"))] for m, it in s2_new.items()]
            lines += ["", md_table(["Sense v2 New Mode", "Items", "CER (↓)", "WER (↓)", "Exact (↑)", "chrF++ (↑)"], "lcrrrr", nm_rows)]
        lines.append("")

    if e1:
        sub_idx += 1
        lines += [f"### 4.{sub_idx} Shobdo Ear (`ShobdoEar-FC22` Cache-Aware Streaming ASR)", ""]
        e_exp = e1.get("onnx_export") or {}
        lines.append(
            f"- **Artifact & Runtime (`{e1.get('gpu', 'n/a')}`):** `{e1.get('params', 'n/a'):,}` params"
            if isinstance(e1.get("params"), int)
            else f"- **Artifact & Runtime (`{e1.get('gpu', 'n/a')}`):** `{e1.get('params', 'n/a')}` params"
        )
        lines[-1] += (
            f", `{e1.get('train_hours', 'n/a')} h` (`{e1.get('train_utterances', 'n/a')}` utterances, `{e1.get('leakage_violations', 0)}` leakage violations), "
            f"Selective INT8 **`{fmt(e_exp.get('size_mb'), ' MB')}`** (`{e_exp.get('ops', 'n/a')}` ops, `0` `ConvInteger`), "
            f"cache RAM `{fmt(e1.get('cache_ram_mb'), ' MB')}`, **`{fmt(e1.get('cpu_1t_chunk_320ms_latency_ms'), ' ms')}`**/320 ms chunk (**`{e1.get('cpu_1t_rtf', 'n/a')}` 1T RTF**)."
        )
        eb_fp = e1.get("benchmarks_fp32") or {}
        eb_i8 = e1.get("benchmarks_streaming_int8") or {}
        ear_rows = []
        for k, lbl in (("subakko_bd_test", "SUBAK.KO (`bn-BD`)"), ("indictts_in_test", "IndicTTS (`bn-IN`)"), ("fleurs_bn_test", "FLEURS-bn (Zero-Shot)")):
            fp, i8 = eb_fp.get(k) or {}, eb_i8.get(k) or {}
            if fp or i8:
                ear_rows.append([
                    lbl,
                    f"{fp.get('n', '--')} / {i8.get('n', '--')}",
                    fmt(fp.get("cer_pct"), "%"), fmt(fp.get("wer_pct"), "%"),
                    fmt(i8.get("cer_pct"), "%"), fmt(i8.get("wer_pct"), "%"),
                    fmt(i8.get("cpu_1t_rtf")),
                ])
        if ear_rows:
            lines += ["", md_table(["Held-Out ASR Split", "N (FP32/INT8)", "FP32 CER (↓)", "FP32 WER (↓)", "Stream INT8 CER (↓)", "Stream INT8 WER (↓)", "1T RTF"], "lcrrrrr", ear_rows)]
        lines.append("")

    if r1:
        sub_idx += 1
        lines += [f"### 4.{sub_idx} Shobdo Read (`DBNet-Lite` + `SVTR-LCNet` Bangla OCR)", ""]
        r_exp = r1.get("onnx_export") or {}
        lines.append(
            f"- **Artifact & Runtime (`{r1.get('gpu', 'n/a')}`):** Detector `{r1.get('det_params', 'n/a'):,}` params (val IoU `{((r1.get('det_training') or {}).get('val_mask_iou', 'n/a'))}`), "
            f"Recognizer `{r1.get('rec_params_with_sgm', 'n/a'):,}` params (`0` SGM nodes in ONNX), "
            f"Total INT8 **`{fmt(r_exp.get('total_mb'), ' MB')}`**, **`{fmt(r1.get('cpu_1t_page_10lines_total_ms'), ' ms')}`** per 10-line page "
            f"(det `{fmt(r1.get('cpu_1t_det_512_ms'), ' ms')}` + 10-line rec `{fmt(r1.get('cpu_1t_rec_10lines_ms'), ' ms')}`)."
        )
        rb_fp, rb_i8, tb = r1.get("benchmarks_fp32") or {}, r1.get("benchmarks_int8") or {}, r1.get("tesseract_ben_baseline") or {}
        read_rows = []
        for k, lbl in (("ui_screenshots", "UI Screenshots"), ("printed_multifont", "Printed Multi-Font"), ("bengali_ocr_synthetic_test", "Bengali OCR Synthetic Test"), ("bn_htrd_handwritten", "BN-HTRd Handwritten")):
            fp, i8, ts = rb_fp.get(k) or {}, rb_i8.get(k) or {}, tb.get(k) or {}
            if fp or i8:
                read_rows.append([
                    lbl, i8.get("n", fp.get("n", "--")),
                    fmt(fp.get("cer_pct"), "%"), f"**{fmt(i8.get('cer_pct'), '%')}**" if i8.get("cer_pct") is not None else "n/a",
                    fmt(i8.get("exact_pct", fp.get("exact_pct")), "%"), fmt(i8.get("ms_per_line_1t"), " ms"),
                    fmt(ts.get("cer_pct"), "%"),
                ])
        if read_rows:
            lines += ["", md_table(["Held-Out OCR Split", "Items", "FP32 CER (↓)", "INT8 CER (↓)", "Exact (↑)", "1T Line Latency", "Tesseract 5 `ben` CER (↓)"], "lrrrrrr", read_rows)]
        lines.append("")

    if wc:
        sub_idx += 1
        lines += [f"### 4.{sub_idx} Wave C Zero-Shot & Cross-Modal Repair Evaluation", ""]
        ram_b4 = wc.get("rambler_zero_shot_beam4") or {}
        ram_gr = wc.get("rambler_zero_shot_greedy") or {}
        if ram_b4 or ram_gr:
            r_use = ram_b4 or ram_gr
            lines.append(
                f"- **Rambler-Bangla Zero-Shot (`n={r_use.get('n', 'n/a')}`, Beam-{r_use.get('beam_size', 1)}):** "
                f"WER `{r_use.get('before_wer_pct', 'n/a')}%` -> **`{r_use.get('after_wer_pct', 'n/a')}%`**, "
                f"CER `{r_use.get('before_cer_pct', 'n/a')}%` -> **`{r_use.get('after_cer_pct', 'n/a')}%`**."
            )
        cm_rows = []
        for pipe_lbl, blk in (("Ear -> Sense `<fix>`", wc.get("cross_modal_ear_to_sense") or {}), ("Read -> Sense `<fix>`", wc.get("cross_modal_read_to_sense") or {})):
            for split_k, obj in blk.items():
                bef, aft = obj.get("before") or {}, obj.get("after_sense_fix") or {}
                cm_rows.append([pipe_lbl, f"`{split_k}`", fmt(bef.get("cer_pct"), "%"), fmt(aft.get("cer_pct"), "%"), fmt(bef.get("wer_pct"), "%"), fmt(aft.get("wer_pct"), "%")])
        if cm_rows:
            lines += ["", md_table(["Cross-Modal Chain", "Split", "Before CER", "After `<fix>` CER", "Before WER", "After `<fix>` WER"], "llrrrr", cm_rows)]
        lines.append("")

    if ar_best:
        sub_idx += 1
        lines += [f"### 4.{sub_idx} AutoResearch Active Frontier (`autoresearch/results.tsv`)", ""]
        ar_tbl_rows = [
            [f"`{track}`", f"`{r.exp_id}`", f"`{r.primary_metric}`", f"**{r.primary_val:.2f}**", f"{r.onnx_mb:.2f} MB", f"**{r.status}**", r.description]
            for track, r in sorted(ar_best.items())
        ]
        lines += [md_table(["Track", "Best Exp", "Primary Metric", "Value", "ONNX Size", "Status", "Finding"], "lllrrcl", ar_tbl_rows), ""]
        lines.append(f"_Total logged experiments: `{len(ar_rows)}` (see [`docs/AUTORESEARCH_LOG.md`](AUTORESEARCH_LOG.md))._")
        lines.append("")

    return "\n".join(lines).strip()


def render_readme(metrics: dict, inside: dict | None, charts: list[str], repo_root: Path | None = None) -> str:
    v, s, reval = metrics.get("voice") or {}, metrics.get("sense") or {}, metrics.get("rambler_eval")
    vx, vlx, sx, scfg = v.get("onnx_export") or {}, v.get("onnx_export_lite") or {}, s.get("onnx_export") or {}, s.get("config") or {}
    enc_l, enc_k = scfg.get("enc_layers", 3), scfg.get("enc_loops", 4)
    vp = _pick(v.get("alignment_phonological") or {}, "counts", "train") or {}
    vn = _pick(v.get("alignment_naive") or {}, "counts", "train") or {}
    train_total = sum((((v.get("import") or {}).get("kept") or {}).get("train") or {}).values()) or 11562
    n_phon, n_naive = vp.get("train", vp.get("accepted")), vn.get("train", vn.get("accepted"))
    pct_phon, pct_naive = (round(100.0 * n_phon / train_total, 1) if n_phon else 62.1), (round(100.0 * n_naive / train_total, 1) if n_naive else 22.9)

    interp, chart_set = inside or v.get("interpretability") or {}, set(charts)
    lp, adv, asr = interp.get("lesion_paradox") or {}, s.get("advanced_ablations") or {}, v.get("asr_eval") or {}
    v_size, v_rtf = fmt(vx.get("size_mb"), " MB", "~22.5 MB"), fmt(vx.get("cpu_1t_realtime_factor"), "x real-time", "measured on 1 CPU thread")
    s_size, s_toks = fmt(sx.get("total_mb"), " MB", "~39 MB"), fmt(sx.get("cpu_1t_tokens_per_sec"), " tok/s", "measured on 1 CPU thread")
    s_params = f"{s['params'] / 1e6:.2f}M" if s.get("params") else "37.36M"
    best_v_ov = (asr.get("shobdo_v02_gan_polish" if "shobdo_v02_gan_polish" in asr else "shobdo_v01_polish") or {}).get("overall") or {}
    human_ov = (asr.get("human_recordings") or {}).get("overall") or {}

    lite_params = f"{vlx['params'] / 1e6:.2f}M" if vlx.get("params") else "3.79M"
    family_rows = [
        ["**Shobdo Voice (Full)** (`shobdo-voice-v0.1.onnx`)", "**4.53M**", f"**{v_size}** (FP32 ONNX)", f"**{v_rtf}**",
         "24 kHz Bengali TTS (Female + Male), deterministic schwa deletion & vowel harmony, source-filter synthesis, adversarial GAN + Bangla DSP Polish", "Apache-2.0"],
        *([["**Shobdo Voice Lite (Pruned SE-FiLM)** (`shobdo-voice-lite-v0.1.onnx`)", f"**{lite_params}**", f"**{fmt(vlx.get('size_mb'), ' MB')}** (FP32 ONNX)",
            f"**{fmt(vlx.get('cpu_1t_realtime_factor'), 'x real-time')}**",
            "Mechanistically pruned acoustic stack (0 acoustic attentions) + dilated DW-conv & masked global SE FiLM for ultra-fast edge synthesis", "Apache-2.0"]] if vlx else []),
        ["**Shobdo Sense** (`shobdo-sense-*-int8.onnx`)", f"**{s_params}**", f"**{s_size}** (2 INT8 files `<30 MB`)", f"**{s_toks}**",
         f"`{enc_l}x{enc_k}` looped encoder ({enc_l * enc_k} effective layers) + 8L Flan-T5 decoder: Banglish (`<bn>`), Code-Mix BN+EN (`<mix>`), 5 BD Dialects -> Std Bangla + EN (`<dialect>`), ASR/Spelling Repair (`<fix>`), plus v2 10-mode Loop-2 region head", "Apache-2.0"],
    ]
    v2, s2, e1, r1 = metrics.get("voice_v2") or {}, metrics.get("sense_v2") or {}, metrics.get("ear_v1") or {}, metrics.get("read_v1") or {}
    if vv2 := (v2.get("voice_v2_verification") or {}):
        family_rows.append([
            "**Shobdo Voice v2.0** (`Safe-INT8` `bn-IN` + `bn-BD`)",
            f"**{((vv2.get('params') or {}).get('lite_v2', 3970000) / 1e6):.2f}M**",
            f"**{fmt(vv2.get('onnx_safe_int8_mb'), ' MB')}** (Safe-INT8)",
            f"**{fmt(vv2.get('cpu_1t_rtf'), 'x real-time')}**",
            "67-symbol bilingual schema v2, multi-locale FiLM (`bn-IN` + `bn-BD`), Nasal/Flap/Margin losses, streaming SSML-Lite, all DSP vocoder projection nodes preserved in FP32",
            "Apache-2.0",
        ])
    if e1.get("onnx_export"):
        family_rows.append([
            "**Shobdo Ear (`ShobdoEar-FC22`)** (`shobdo-ear-fc22-int8.onnx`)",
            f"**{(e1.get('params', 20550528) / 1e6):.2f}M**",
            f"**{fmt(e1['onnx_export'].get('size_mb'), ' MB')}** (Selective INT8)",
            f"**{fmt(e1.get('cpu_1t_chunk_320ms_latency_ms'), ' ms/chunk')}** ({fmt(e1.get('cpu_1t_rtf'))} RTF)",
            "Cache-aware streaming 16 kHz FastConformer + SC-CTC Bangla+Banglish ASR (`<2.1 MB` cache RAM, `0` `ConvInteger` ops)",
            "Apache-2.0",
        ])
    if r1.get("onnx_export"):
        family_rows.append([
            "**Shobdo Read** (`DBNet-Lite` + `SVTR-LCNet` OCR)",
            f"**{((r1.get('det_params', 375313) + r1.get('rec_params_with_sgm', 2488620)) / 1e6):.2f}M**",
            f"**{fmt(r1['onnx_export'].get('total_mb'), ' MB')}** (Det+Rec `<12 MB`)",
            f"**{fmt(r1.get('cpu_1t_page_10lines_total_ms'), ' ms/10-line page')}**",
            "Anisotropic Bengali diacritic line detector + SGM-stripped 1-pass CTC recognizer solving visual-left *kars* (`0` SGM nodes, confidence-gated Sense `<fix>`)",
            "Apache-2.0",
        ])
    align_bullets = (
        [f"- **Literal grapheme front-end (`naive`):** accepted only **{n_naive:,} / {train_total:,} ({pct_naive}%)** clips.",
         f"- **Shobdo Bengali phonological front-end (`phonological`):** jumped **{n_phon / max(n_naive, 1):.2f}x** to **{n_phon:,} / {train_total:,} ({pct_phon}%)** clips."]
        if n_phon and n_naive else ["- **Literal grapheme (`naive`):** 22.9% accepted vs **Shobdo phonological:** **62.1% accepted**."]
    )
    voice_note = f" (human reference PER: **{human_ov.get('per_pct')}%**, best Shobdo Voice PER: **{best_v_ov.get('per_pct')}%**)" if best_v_ov else ""
    lines = [
        _README_HERO, "", md_table(["Model", "Parameters", "On-Disk Size (Browser / Edge)", "1-Thread CPU Speed", "Capabilities", "License"], "lccclc", family_rows), "",
        _README_LINKS, "",
        f"### 1. Bengali Phonology More Than Triples Alignment Yield (`{pct_naive}% -> {pct_phon}%`) & IndicTTS Metadata Fix",
        "Standard Bengali is **not** read literally like Sanskrit. Modeling inherent schwa deletion (`অ-লোপ`), vowel harmony (`অতি -> oti`, `নদী -> nodi`), `এ -> æ` lowering (`এক -> Ek`), and conjunct assimilation (`ক্ষ -> kkh`, `জ্ঞ -> gg~`, `ব/য/ম-ফলা`) dramatically expands clean training supervision on the exact same `SPRINGLab/IndicTTS_Bengali` recordings:",
        "", *align_bullets,
        "- **Upstream Dataset Bug Found & Fixed:** Every one of the `12,852` Parquet rows in `SPRINGLab/IndicTTS_Bengali` ships with `gender='male'` in its metadata column despite containing both female (`6,665`) and male (`6,187`) studio speakers. [shobdo_voice/indictts.py](shobdo_voice/indictts.py) recovers true speaker identity from `utterance_id` with strict text-hash deduplicated splits across voices.",
        "", "### 2. Shobdo Voice: Controlled Ablations, Adversarial GAN, Pruned Lite & Objective Acoustics",
        f"Evaluated on unseen held-out sentences using independent `bangla-speech-processing/BanglaASR`{voice_note}:", "",
        render_voice_table(v) if asr else "_Voice benchmark table pending._", "",
    ]
    if "docs/charts/voice_ablation.svg" in chart_set:
        lines += [_img("docs/charts/voice_ablation.svg", "Shobdo Voice BanglaASR ablation chart"), ""]
    _sec(lines, "#### Objective Acoustic Fidelity Against Studio Waveforms (DTW MCD, MR-STFT, Duration, Voiced F0)", render_acoustics_table(v))
    if extra_diag := render_voice_extra_diagnostics(metrics, inside):
        lines += [extra_diag, ""]
    if lp:
        attn_pct = interp.get("acoustic_attention_pct", "16.4")
        lp_rows = [[lbl, f"**{(lp.get(k) or {}).get('per_pct')}%**", f"{(lp.get(k) or {}).get('cer_pct')}%", f"{(lp.get(k) or {}).get('wer_pct')}%"] for k, lbl in (
            ("full_v02", "Full published model (all 11 blocks active)"),
            ("mute_all_5_acoustic_attentions", f"Mute ALL 5 Acoustic self-attentions (**{attn_pct}% weights OFF**)"),
            ("mute_acoustic_1_to_3_conv_ffn", "Mute Acoustic blocks 1 to 3 Conv + FFN (control)"),
        )]
        lines += [
            "### 3. Mechanistic Interpretability: Acoustic Attention Paradox & 22-Point Layer Lesion Sweep",
            f"Direct sublayer bypass lesions on {lp.get('n_sentences', 40)} held-out Bengali sentences prove that **all 5 acoustic self-attention blocks ({attn_pct}% of model weights) carry negligible intelligibility** compared to local depthwise convolution + FFN, directly motivating our structurally pruned `shobdo-voice-lite` model:",
            "", md_table(["Sublayer Intervention", "Held-out PER (↓)", "Held-out CER (↓)", "Held-out WER (↓)"], "lrrr", lp_rows), "",
        ]
        for cp, alt, wd in (("docs/charts/layer_lesion_sweep.svg", "22-point per-block sublayer lesion sweep", "100%"), ("docs/charts/phoneme_pca.svg", "2D PCA of 46 learned Bengali phonemes", "88%")):
            if cp in chart_set:
                lines += [_img(cp, alt, wd), ""]

    lines += [
        f"### 4. Shobdo Sense: One {s_size} Split INT8 Model Across 4 Real-World Bangla Tasks",
        f"A `{enc_l}x{enc_k}` looped character encoder ({enc_l * enc_k} effective layers) with 20-dimensional Bangla-Latin articulatory features paired with an 8-layer KV-cached `google/flan-t5-small` decoder ({s_params} params, 8,192 bilingual SentencePiece vocab, cosine-tail SWA soup):",
        "", render_sense_table(s) if s.get("benchmarks") else "_Sense benchmark table pending._", "",
    ]
    if ((s.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("by_region"):
        _sec(lines, "#### Head-to-Head on Vashantor 5-Region Bangladeshi Dialects vs Published 247M BanglaT5 (~1 GB)", render_vashantor_table(s))
        if "docs/charts/vashantor_dialects.svg" in chart_set:
            lines += [_img("docs/charts/vashantor_dialects.svg", "Vashantor per-region CER chart"), ""]

    loop_tbl, quant_tbl = render_loop_table(s), render_quant_audit_table(s)
    if loop_tbl or quant_tbl or "docs/charts/sense_convergence.svg" in chart_set:
        lines += ["### 5. Scaling & Quantization Audits (Looped Depth, Beam-4, INT8 Fidelity)", ""]
        if loop_tbl:
            lines += [loop_tbl, ""]
            if "docs/charts/sense_loop_ablation.svg" in chart_set:
                lines += [_img("docs/charts/sense_loop_ablation.svg", "Looped encoder depth scaling curve", "95%"), ""]
        beam = adv.get("beam_search_eval") or {}
        if beam.get("vashantor_dialect_bn_beam4") or beam.get("banglatlit_bn_beam4"):
            if bv := beam.get("vashantor_dialect_bn_beam4"):
                lines.append(f"- **Beam-4 Decoding on Vashantor 5-Region Dialect:** CER **`{bv['cer_pct']}%`**, BLEU **`{bv['bleu']}`**, chrF++ **`{bv['chrf2']}`**, Region ID **`{bv['region_acc_pct']}%`**.")
            if bt := beam.get("banglatlit_bn_beam4"):
                lines.append(f"- **Beam-4 Decoding on BanglaTLit Official Test:** CER **`{bt['cer_pct']}%`**, WER **`{bt['wer_pct']}%`**, chrF++ **`{bt['chrf2']}`**.")
            lines.append("")
        _sec(lines, "#### Full-Benchmark INT8 ONNX vs FP32 PyTorch Quantization Audit", quant_tbl)
        if "docs/charts/sense_convergence.svg" in chart_set:
            lines += [_img("docs/charts/sense_convergence.svg", "Shobdo Sense training convergence curve", "95%"), ""]

    if reval:
        beam_lbl = f"Beam-{reval['beam_size']}" if reval.get("beam_size", 1) > 1 else "Greedy"
        greedy_note = (
            f" (Greedy: `{reval['greedy_wer_pct']}%` WER, `{reval['greedy_cer_pct']}%` CER, `{reval['greedy_exact_pct']}%` Exact, `{reval['greedy_chrf2']}` chrF++)"
            if reval.get("greedy_wer_pct") is not None else ""
        )
        lines += [
            "### 6. Zero-Shot Out-of-Domain Dictation Transfer (`Rambler-Bangla`)",
            f"Evaluated strictly zero-shot on `{reval.get('dataset', 'Rambler-Bangla tests/dictation/bangla_eval.jsonl')}` ({reval.get('n', 0)} real Bangladeshi dictation & code-mixed utterances never seen during training):", "",
            f"- **Before `<fix>` repair (raw noisy input):** CER `{reval.get('before_cer_pct')}%`, WER `{reval.get('before_wer_pct')}%`",
            f"- **After Shobdo Sense `<fix>` (`{s_size}` INT8, {beam_lbl}):** WER **`{reval.get('after_wer_pct')}%`**, CER **`{reval.get('after_cer_pct')}%`**, Exact **`{reval.get('after_exact_pct')}%`**, chrF++ **`{reval.get('after_chrf2')}`**{greedy_note}", "",
        ]
    if v2 or s2 or e1 or r1:
        lines += ["### 7. Shobdo v1.0 Four-Modality Edge Platform Telemetry (Voice v2, Sense v2, Ear ASR, Read OCR)", ""]
        if al2 := (v2.get("phonology_v2_alignment_lift") or {}):
            lines.append(f"- **Phonology v2.0 + 10-Stage `shobdo_norm` Forced-Alignment Lift ({al2.get('n_clips')} real IndicTTS clips):** `{al2.get('v1_accept_pct')}%` -> **`{al2.get('v2_accept_pct')}%`**.")
        if v2_lite := ((v2.get("lite_v2") or {}).get("eval") or {}):
            fp_ov = (v2_lite.get("bangla_asr_fp32") or {}).get("overall") or {}
            i8_ov = v2_lite.get("bangla_asr_safe_int8") or {}
            lines.append(f"- **Shobdo Voice v2.0 Multi-Locale (`bn-IN` + `bn-BD`, 4 studio voices):** FP32 PER **`{fp_ov.get('per_pct')}%`**, Safe-INT8 (`{v2_lite.get('onnx_safe_int8_mb')} MB`, `{v2_lite.get('cpu_1t_rtf')}x` 1T RTF) PER **`{i8_ov.get('per_pct')}%`** (`dPER {v2_lite.get('delta_per_int8_vs_fp32')}%`).")
        elif vv2 := (v2.get("voice_v2_verification") or {}):
            dsp_n = vv2.get("excluded_dsp_nodes")
            dsp_s = f"{dsp_n} DSP vocoder projection nodes preserved in FP32" if dsp_n is not None else "all DSP vocoder projection nodes preserved in FP32"
            lines.append(f"- **Shobdo Voice v2.0 Safe-INT8:** **`{vv2.get('onnx_safe_int8_mb')} MB`** at **`{vv2.get('cpu_1t_rtf')}x`** 1-thread CPU RTF ({dsp_s}).")
        if s2.get("loop2_region_id_acc_pct") is not None:
            s2_vash = (s2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}
            vash_s = f" | Vashantor CER **`{s2_vash.get('cer_pct')}%`**, Region ID **`{s2_vash.get('region_acc_pct')}%`**" if s2_vash else ""
            s2_sz_s = _format_sense_v2_size(s2.get("export_pure_int8") or {})
            s2_sz_part = f" | {s2_sz_s}" if s2_sz_s else ""
            lines.append(f"- **Shobdo Sense v2.0 (10 Modes + Loop-2 Region Head):** Loop-2 5-region accuracy **`{s2.get('loop2_region_id_acc_pct')}%`** (`{s2.get('leakage_violations', 0)}` leakage violations){s2_sz_part}{vash_s}.")
        if e1.get("onnx_export"):
            eb = e1.get("benchmarks_streaming_int8") or e1.get("benchmarks_fp32") or {}
            fl_s = f" | FLEURS-bn WER **`{eb['fleurs_bn_test']['wer_pct']}%`**" if "fleurs_bn_test" in eb else ""
            sub_s = f" | SUBAK.KO `bn-BD` WER **`{eb['subakko_bd_test']['wer_pct']}%`**" if "subakko_bd_test" in eb else ""
            ind_s = f" | IndicTTS `bn-IN` WER **`{eb['indictts_in_test']['wer_pct']}%`**" if "indictts_in_test" in eb else ""
            lines.append(f"- **Shobdo Ear (`ShobdoEar-FC22` Streaming ASR):** **`{e1['onnx_export'].get('size_mb')} MB`** selective INT8 (`0` `ConvInteger`), **`{e1.get('cpu_1t_chunk_320ms_latency_ms')} ms`** per 320 ms chunk (**`{e1.get('cpu_1t_rtf')}` RTF**){fl_s}{sub_s}{ind_s}.")
        if r1.get("onnx_export"):
            rb = r1.get("benchmarks_int8") or r1.get("benchmarks_fp32") or {}
            tb = r1.get("tesseract_ben_baseline") or {}
            ocr_bits = []
            if "ui_screenshots" in rb:
                ocr_bits.append(f"UI CER **`{rb['ui_screenshots']['cer_pct']}%`**")
            if "printed_multifont" in rb:
                t_cmp = f" vs Tesseract `{tb['printed_multifont']['cer_pct']}%`" if "printed_multifont" in tb else ""
                ocr_bits.append(f"Printed CER **`{rb['printed_multifont']['cer_pct']}%`**{t_cmp}")
            if "bn_htrd_handwritten" in rb:
                ocr_bits.append(f"BN-HTRd Handwritten CER **`{rb['bn_htrd_handwritten']['cer_pct']}%`**")
            extra_ocr = (" | " + ", ".join(ocr_bits)) if ocr_bits else ""
            lines.append(f"- **Shobdo Read (`DBNet-Lite` + `SVTR-LCNet` OCR):** **`{r1['onnx_export'].get('total_mb')} MB`** total INT8 (`0` SGM nodes), **`{r1.get('cpu_1t_page_10lines_total_ms')} ms`** per 10-line page{extra_ocr}.")
        if wc := (metrics.get("wave_c") or {}):
            wc_ram = wc.get("rambler_zero_shot_beam4") or wc.get("rambler_zero_shot_greedy") or {}
            if wc_ram:
                lines.append(f"- **Wave C Cross-Modal & Zero-Shot Audit:** Rambler-Bangla WER `{wc_ram.get('before_wer_pct')}%` -> **`{wc_ram.get('after_wer_pct')}%`** (Beam-{wc_ram.get('beam_size', 1)}).")
        ar_rows, ar_best = _load_autoresearch_summary(repo_root or REPO_ROOT)
        if ar_best:
            frontier_bits = [f"`{t}` `{r.exp_id}` (`{r.primary_metric}={r.primary_val:.2f}`)" for t, r in sorted(ar_best.items())]
            lines.append(f"- **AutoResearch Frontier (`{len(ar_rows)}` logged runs in [docs/AUTORESEARCH_LOG.md](docs/AUTORESEARCH_LOG.md)):** " + " · ".join(frontier_bits) + ".")
        lines.append("")
        for cp, alt in (
            ("docs/charts/v2_edge_sizes.svg", "Shobdo v1.0 4-modality ONNX edge artifact sizes (<30 MB cap)"),
            ("docs/charts/v2_voice_per.svg", "Shobdo Voice BanglaASR PER comparison"),
            ("docs/charts/v2_sense_dialects.svg", "Shobdo Sense 5-region Bangladeshi dialect CER"),
            ("docs/charts/v2_ear_footprint.svg", "Shobdo Ear FC22 streaming ASR footprint and held-out WER"),
            ("docs/charts/v2_read_footprint.svg", "Shobdo Read Bangla OCR vs Tesseract 5 ben"),
            ("docs/charts/v2_interp_lesion.svg", "Shobdo Voice sublayer lesion sweep"),
        ):
            if cp in chart_set:
                lines += [_img(cp, alt, "92%"), ""]
    return "\n".join([*lines, _README_FOOTER])


def render_technical_report(metrics: dict, inside: dict | None, repo_root: Path | None = None) -> str:
    v, s = metrics.get("voice") or {}, metrics.get("sense") or {}
    interp, asr = inside or v.get("interpretability") or {}, v.get("asr_eval") or {}
    lines = [
        "# Shobdo Technical Report", "",
        f"Generated strictly from committed experimental telemetry (`web/assets/metrics.json`, timestamp `{metrics.get('generated_utc', 'n/a')}`).", "",
        "## 1. Shobdo Voice: Bengali Acoustic Front-End, GAN, Pruned Lite & Ablations", "",
        render_voice_table(v) if asr else "_Pending Voice evaluation results._", "",
    ]
    best_key = "shobdo_v02_gan_polish" if "shobdo_v02_gan_polish" in asr else "shobdo_v01_polish"
    if by_voice := (asr.get(best_key) or {}).get("by_voice") or {}:
        _sec(lines, f"### Per-Voice Breakdown (`{best_key}`)", md_table(
            ["Voice", "Sentences", "PER (↓)", "CER (↓)", "WER (↓)", "ড় flap acc.", "ট retroflex acc."], "lrrrrrr",
            [[sp, m["n_sentences"], f"{m['per_pct']}%", f"{m['cer_pct']}%", f"{m['wer_pct']}%",
              fmt((m.get("contrast_accuracy_pct") or {}).get("retroflex_flap"), "%"),
              fmt((m.get("contrast_accuracy_pct") or {}).get("retroflex_t"), "%")] for sp, m in sorted(by_voice.items())]))
    _sec(lines, "### Objective Acoustic Quality Metrics", render_acoustics_table(v))
    _sec(lines, "### Voice Extra Diagnostics (Hard-Contrast Confusions & INT8 ONNX)", render_voice_extra_diagnostics(metrics, inside))
    if dual := v.get("dual_asr_whisper_turbo"):
        _sec(lines, "### Secondary Independent ASR Cross-Check (`openai/whisper-large-v3-turbo`)", md_table(
            ["System", "Sentences", "PER (↓)", "CER (↓)", "WER (↓)"], "lrrrr",
            [[f"`{k}`", m["n_sentences"], f"{m['per_pct']}%", f"{m['cer_pct']}%", f"{m['wer_pct']}%"] for k, m in dual.items()]))

    if sweep := interp.get("layer_lesion_sweep") or []:
        lines += ["## 2. Mechanistic Interpretability: 22-Point Layer Lesion Sweep, Geometry & Rank", ""]
        _sec(lines, "### Full 22-Point Layer-by-Layer Sublayer Lesion Sweep", md_table(
            ["Block", "Stack", "Attn Mute PER", "Attn dPER", "Conv+FFN Mute PER", "Conv+FFN dPER"], "llrrrr",
            [[f"`{r['label']}`", r["stack"], f"{r['attn_mute_per_pct']}%", f"{r['attn_delta_per']:+.2f}%",
              f"{r['ffn_mute_per_pct']}%", f"**{r['ffn_delta_per']:+.2f}%**"] for r in sweep]))
    else:
        lines += ["## 2. Mechanistic Interpretability: Embedding Geometry & Effective Rank", ""]
    if dists := interp.get("articulatory_distances") or []:
        _sec(lines, "### Articulatory Separation (Step 0 Transplant vs Trained Checkpoint)", md_table(
            ["Bengali Phonemic Contrast", "Step 0 L2", "Trained L2"], "lrr", [[d["pair"], d["step0_l2"], f"**{d['trained_l2']}**"] for d in dists]))
    if (ripple := interp.get("polish_ripple") or {}) and ripple.get("raw_db") and ripple.get("polished_db"):
        _sec(lines, "### Bangla DSP Polish: Spectral Comb Ripple Depth (dB, Lower = Less Metallic Buzz)",
             f"Probe sentence: `{ripple.get('sentence', '')}`\n\n" + md_table(
                 ["Frequency Band", "Raw Voice (dB)", "After Bangla DSP Polish (dB)"], "lrr",
                 [[b, rv, f"**{ripple['polished_db'].get(b, 'n/a')}**"] for b, rv in ripple["raw_db"].items()]))
    if anatomy := (interp.get("weight_anatomy") or [])[:16]:
        _sec(lines, "### Weight-Matrix Roy-Vetterli Effective Rank Anatomy (Top Tensors)", md_table(
            ["Parameter Tensor", "Shape", "Parameters", "Effective Rank", "Utilization"], "lcrcr",
            [[f"`{w['name']}`", f"`{'x'.join(map(str, w['shape']))}`", f"{w['params']:,}", f"{w['effective_rank']} / {w['max_rank']}", f"{w['rank_pct']}%"] for w in anatomy]))

    has_vash = bool(((s.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("by_region"))
    lines += [
        "## 3. Shobdo Sense: Multi-Task Benchmarks, Scaling Ablations & INT8 Parity", "",
        render_sense_table(s) if s.get("benchmarks") else "_Pending Sense evaluation results._", "",
        render_vashantor_table(s) if has_vash else "", "",
    ]
    _sec(lines, "### Looped Encoder Depth Ablation", render_loop_table(s))
    _sec(lines, "### Full-Benchmark INT8 ONNX vs FP32 PyTorch Fidelity Audit", render_quant_audit_table(s))
    if probes := ((s.get("onnx_export") or {}).get("parity_probes")) or []:
        _sec(lines, "### PyTorch FP32 vs INT8 ONNX End-to-End Parity Probes", md_table(
            ["Task", "Input", "PyTorch FP32 Output", "ONNX INT8 Output", "1-Thread CPU Latency"], "clllr",
            [[f"`{p['mode']}`", f"`{p['src']}`", str(p["pytorch"]).replace("|", "\\|"), str(p["onnx_int8"]).replace("|", "\\|"), f"{p['latency_ms']} ms"] for p in probes]))
    if v2_tech := render_v2_technical_sections(metrics, repo_root=repo_root):
        lines += [v2_tech, ""]
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p.add_argument("--voice-summary", type=Path)
    p.add_argument("--sense-summary", type=Path)
    p.add_argument("--rambler-eval", type=Path)
    p.add_argument("--check", action="store_true", help="Verify committed README/report/charts match metrics.json")
    args = p.parse_args()

    root = args.repo_root
    metrics = merge_metrics(root, args.voice_summary, args.sense_summary, args.rambler_eval)
    inside_p = root / "web" / "assets" / "inside_data.json"
    inside = json.loads(inside_p.read_text(encoding="utf-8")) if inside_p.exists() else None
    charts_dir = root / "docs" / "charts"
    if not args.check:
        mp = root / "web" / "assets" / "metrics.json"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        generate_all_charts(root)
        charts = sorted(str(x.relative_to(root)) for x in charts_dir.glob("*.svg")) if charts_dir.exists() else []
        (root / "README.md").write_text(render_readme(metrics, inside, charts, repo_root=root), encoding="utf-8")
        (root / "docs" / "TECHNICAL_REPORT.md").write_text(render_technical_report(metrics, inside, repo_root=root), encoding="utf-8")
        print(f"Updated metrics.json, {len(charts)} charts, README.md, and docs/TECHNICAL_REPORT.md")
        return
    charts = sorted(str(x.relative_to(root)) for x in charts_dir.glob("*.svg")) if charts_dir.exists() else []
    if (root / "README.md").read_text(encoding="utf-8") != render_readme(metrics, inside, charts, repo_root=root):
        raise SystemExit("README.md is out of sync with metrics.json; run scripts/build_report.py")
    if (root / "docs" / "TECHNICAL_REPORT.md").read_text(encoding="utf-8") != render_technical_report(metrics, inside, repo_root=root):
        raise SystemExit("docs/TECHNICAL_REPORT.md is out of sync with metrics.json; run scripts/build_report.py")
    print("Report check PASSED: README.md and docs/TECHNICAL_REPORT.md match metrics.json")


if __name__ == "__main__":
    main()
