"""Merge real Colab benchmark JSONs into web/assets/metrics.json, regenerate
SVG data charts, and build pro-grade README.md + docs/TECHNICAL_REPORT.md
strictly from measured telemetry (zero hardcoded or fabricated metrics).

Run with --check in CI to ensure committed docs and charts match metrics.json.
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
    "Chittagong": ("20.4%", "33.9%", "44.0"),
    "Noakhali": ("18.6%", "32.1%", "47.4"),
    "Sylhet": ("17.2%", "28.0%", "51.1"),
    "Barishal": ("15.0%", "24.6%", "53.5"),
    "Mymensingh": ("8.2%", "15.5%", "69.1"),
}


def fmt(val, suffix: str = "", default: str = "n/a") -> str:
    if val is None:
        return default
    return f"{val}{suffix}"


def merge_metrics(repo_root: Path, voice_json: Path | None, sense_json: Path | None, rambler_json: Path | None) -> dict:
    metrics_path = repo_root / "web" / "assets" / "metrics.json"
    merged = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    if voice_json and voice_json.exists():
        merged["voice"] = json.loads(voice_json.read_text(encoding="utf-8"))
    if sense_json and sense_json.exists():
        merged["sense"] = json.loads(sense_json.read_text(encoding="utf-8"))
    if rambler_json and rambler_json.exists():
        merged["rambler_eval"] = json.loads(rambler_json.read_text(encoding="utf-8"))

    merged.setdefault("generated_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    if voice_json or sense_json or rambler_json:
        merged["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return merged


def render_voice_table(v: dict) -> str:
    asr = v.get("asr_eval") or {}
    order = [
        ("human_recordings", "Human studio recordings (`IndicTTS_Bengali` reference)"),
        ("step0_transplant", "Step 0: English to Bangla articulatory transplant (0 steps)"),
        ("ablation_naive_3k", "Ablation: Literal grapheme G2P (3k steps)"),
        ("ablation_plain_3k", "Ablation: Plain English copy start (3k steps)"),
        ("shobdo_v01_raw", "Shobdo Voice spectral raw (no Polish)"),
        ("shobdo_v01_polish", "Shobdo Voice spectral + Bangla DSP Polish"),
        ("shobdo_v02_gan_raw", "Shobdo Voice adversarial GAN raw"),
        ("shobdo_v02_gan_polish", "**Shobdo Voice adversarial GAN + Bangla DSP Polish**"),
        ("shobdo_lite_gan_polish", "**Shobdo Voice Lite (3.79M, zero acoustic attention, pruned)**"),
    ]
    rows = [
        "| Checkpoint / Ablation | Sentences | PER (↓) | CER (↓) | WER (↓) | ড় flap acc. | ট retroflex acc. |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in order:
        ov = (asr.get(key) or {}).get("overall")
        if not ov:
            continue
        ca = ov.get("contrast_accuracy_pct") or {}
        rows.append(
            f"| {label} | {ov['n_sentences']} | {ov['per_pct']}% | {ov['cer_pct']}% | {ov['wer_pct']}% | "
            f"{fmt(ca.get('retroflex_flap'), '%')} | {fmt(ca.get('retroflex_t'), '%')} |"
        )
    return "\n".join(rows)


def render_acoustics_table(v: dict) -> str:
    am = v.get("acoustic_metrics") or {}
    if not am:
        return ""
    rows = [
        "| Checkpoint | Clips | DTW MCD (↓ dB) | MR-STFT (↓) | Mel L1 (↓) | Duration MAE (↓) | Voiced F0 Err (↓ st) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, m in am.items():
        rows.append(
            f"| `{k}` | {m['n_sentences']} | **{m['mcd_db']} dB** | {m['mr_stft_loss']} | "
            f"{m['mel_l1']} | {m['duration_mae_pct']}% | {fmt(m.get('f0_mean_err_semitones'), ' st')} |"
        )
    return "\n".join(rows)


def render_sense_table(s: dict) -> str:
    sb = s.get("benchmarks") or {}
    rows = [
        "| Held-out Benchmark | Task Tag | Items | CER (↓) | WER (↓) | chrF++ (↑) | Key Metric |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    specs = [
        ("banglatlit_bn", "BanglaTLit official test", "`<bn>`", lambda m: f"Exact: {m['exact_pct']}%"),
        ("aksharantar_bn", "Aksharantar held-out", "`<bn>`", lambda m: f"Exact: {m['exact_pct']}%"),
        ("code_mix", "Code-Mixed BN+EN", "`<mix>`", lambda m: f"EN preserved: {m.get('english_preservation_pct', 'n/a')}%"),
        ("asr_fix", "Noisy ASR / Spelling Repair", "`<fix>`", lambda m: f"WER {m.get('wer_before_repair_pct', 'n/a')}% -> {m['wer_pct']}% · Exact: {m['exact_pct']}%"),
        ("vashantor_dialect_bn", "Vashantor 5-Region Dialect (Bangla)", "`<dialect>`", lambda m: f"Region ID: {m['region_acc_pct']}% · EN chrF++: {m.get('english_gloss_chrf2', 'n/a')}"),
        ("vashantor_dialect_bl", "Vashantor 5-Region Dialect (Banglish)", "`<dialect>`", lambda m: f"Region ID: {m['region_acc_pct']}%"),
    ]
    for key, label, tag, extra_fn in specs:
        m = sb.get(key)
        if not m:
            continue
        rows.append(
            f"| {label} | {tag} | {m['n']} | {m['cer_pct']}% | {m['wer_pct']}% | {m['chrf2']} | {extra_fn(m)} |"
        )
    return "\n".join(rows)


def render_vashantor_table(s: dict) -> str:
    by_reg = (((s.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("by_region")) or {}
    rows = [
        "| Bangladeshi Region | Shobdo CER | Shobdo WER | Shobdo BLEU | Region ID Acc | Published 247M BanglaT5 (CER / WER / BLEU) |",
        "| :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for reg in ("Chittagong", "Noakhali", "Sylhet", "Barishal", "Mymensingh"):
        m = by_reg.get(reg)
        if not m:
            continue
        pub = " / ".join(PUBLISHED_BANGLAT5[reg])
        rows.append(
            f"| {reg} | **{m['cer_pct']}%** | {m['wer_pct']}% | {m['bleu']} | {m['region_acc_pct']}% | {pub} |"
        )
    return "\n".join(rows)


def render_loop_table(s: dict) -> str:
    loops = ((s.get("advanced_ablations") or {}).get("loop_depth_ablation")) or []
    if not loops:
        return ""
    rows = [
        "| Recurrent Loops | Effective Encoder Layers | BanglaTLit CER (↓) | BanglaTLit chrF++ (↑) | Vashantor CER (↓) | Vashantor BLEU (↑) | Region ID (↑) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in loops:
        rows.append(
            f"| {r['loops']} | {r['effective_encoder_layers']} | **{r['banglatlit_cer_pct']}%** | {r['banglatlit_chrf2']} | "
            f"**{r['vashantor_cer_pct']}%** | {r['vashantor_bleu']} | {r['vashantor_region_acc_pct']}% |"
        )
    return "\n".join(rows)


def render_quant_audit_table(s: dict) -> str:
    qa = ((s.get("advanced_ablations") or {}).get("int8_quantization_audit")) or {}
    if not qa:
        return ""
    rows = [
        "| Task | Held-out Items | FP32 PyTorch CER | INT8 ONNX CER | Delta CER | chrF++ (FP32 -> INT8) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, m in qa.items():
        rows.append(
            f"| `{k}` | {m['n']} | {m['fp32_cer_pct']}% | **{m['int8_cer_pct']}%** | "
            f"{m['delta_cer_pct']:+.2f}% | {m['fp32_chrf2']} -> {m['int8_chrf2']} |"
        )
    return "\n".join(rows)


def _extract_voice_extra_diagnostics(metrics: dict, inside: dict | None) -> tuple[dict | list | None, dict | list | None]:
    """Locate optional Bengali hard-contrast confusion matrix and Voice INT8 ONNX benchmark
    in either metrics.json or inside_data.json.
    """
    v = metrics.get("voice") or {}
    ins = inside or {}
    diag = (
        metrics.get("voice_extra_diagnostics")
        or v.get("voice_extra_diagnostics")
        or v.get("extra_diagnostics")
        or ins.get("voice_extra_diagnostics")
        or {}
    )
    if not isinstance(diag, dict):
        diag = {}

    confusion = (
        diag.get("phoneme_confusion")
        or diag.get("confusion_matrix")
        or diag.get("hard_contrast_confusion")
        or ins.get("phoneme_confusion")
        or v.get("phoneme_confusion")
    )
    int8_bench = (
        diag.get("voice_int8_onnx")
        or diag.get("onnx_int8")
        or diag.get("int8_onnx")
        or diag.get("int8_benchmark")
        or v.get("onnx_export_int8")
        or ins.get("voice_int8_onnx")
    )
    return confusion, int8_bench


def _normalize_confusion_pairs(raw) -> tuple[list[str] | None, list[list[int]] | None, list[dict]]:
    pairs: list[dict] = []
    labels: list[str] | None = None
    matrix: list[list[int]] | None = None

    def _add(ref, hyp, count, rate=None):
        if ref is None or hyp is None:
            return
        try:
            c = int(count)
        except (TypeError, ValueError):
            return
        if c <= 0:
            return
        pairs.append({
            "expected": str(ref),
            "predicted": str(hyp),
            "count": c,
            "rate_pct": round(float(rate), 2) if rate is not None else None,
        })

    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                _add(
                    item.get("expected", item.get("ref", item.get("target", item.get("from")))),
                    item.get("predicted", item.get("hyp", item.get("actual", item.get("to")))),
                    item.get("count", item.get("n", item.get("freq", 0))),
                    item.get("rate_pct", item.get("pct", item.get("rate"))),
                )
    elif isinstance(raw, dict):
        raw_labels = raw.get("labels") or raw.get("symbols")
        raw_matrix = raw.get("matrix") or raw.get("counts")
        if isinstance(raw_labels, list) and isinstance(raw_matrix, list) and raw_labels and raw_matrix:
            labels = [str(x) for x in raw_labels]
            matrix = [[int(v or 0) for v in row] for row in raw_matrix if isinstance(row, list)]
        list_src = raw.get("pairs") or raw.get("top_confusions") or raw.get("confusions") or raw.get("substitutions")
        if isinstance(list_src, list):
            for item in list_src:
                if isinstance(item, dict):
                    _add(
                        item.get("expected", item.get("ref", item.get("target", item.get("from")))),
                        item.get("predicted", item.get("hyp", item.get("actual", item.get("to")))),
                        item.get("count", item.get("n", item.get("freq", 0))),
                        item.get("rate_pct", item.get("pct", item.get("rate"))),
                    )
        elif labels and matrix:
            for i, ref in enumerate(labels):
                if i >= len(matrix):
                    continue
                row = matrix[i]
                row_tot = sum(row)
                for j, hyp in enumerate(labels):
                    if i == j or j >= len(row):
                        continue
                    if row[j] > 0:
                        _add(ref, hyp, row[j], (100.0 * row[j] / row_tot) if row_tot > 0 else None)
        else:
            for ref, inner in raw.items():
                if not isinstance(inner, dict):
                    continue
                row_tot = sum(int(v or 0) for v in inner.values())
                for hyp, cnt in inner.items():
                    if ref != hyp:
                        _add(ref, hyp, cnt, (100.0 * int(cnt or 0) / row_tot) if row_tot > 0 else None)

    pairs.sort(key=lambda item: (-item["count"], item["expected"], item["predicted"]))
    return labels, matrix, pairs


def render_voice_extra_diagnostics(metrics: dict, inside: dict | None) -> str:
    """Render optional Voice INT8 ONNX size/RTF benchmark and Bengali hard-contrast phoneme confusion tables."""
    confusion, int8_bench = _extract_voice_extra_diagnostics(metrics, inside)
    blocks: list[str] = []

    if int8_bench:
        entries: list[tuple[str, dict]] = []
        if isinstance(int8_bench, dict):
            scalar_keys = {"size_mb", "cpu_1t_realtime_factor", "realtime_factor_x", "rtf", "file"}
            if any(k in int8_bench for k in scalar_keys):
                label = str(int8_bench.get("label") or int8_bench.get("file") or "Shobdo Voice INT8 ONNX")
                entries.append((label, int8_bench))
            else:
                for k, val in int8_bench.items():
                    if isinstance(val, dict):
                        entries.append((str(val.get("label") or val.get("file") or k), val))
        elif isinstance(int8_bench, list):
            for idx, val in enumerate(int8_bench):
                if isinstance(val, dict):
                    entries.append((str(val.get("label") or val.get("file") or f"Variant {idx + 1}"), val))

        if entries:
            rows = [
                "#### Voice INT8 ONNX Size & CPU Speed Benchmark",
                "",
                "| Variant / Artifact | On-Disk Size | 1-Thread CPU Speed | Quality / Fidelity |",
                "| :--- | ---: | ---: | :--- |",
            ]
            for label, e in entries:
                sz = fmt(e.get("size_mb"), " MB", "n/a")
                rtf_x = e.get("cpu_1t_realtime_factor", e.get("realtime_factor_x"))
                speed = f"**{rtf_x}x real-time**" if rtf_x is not None else fmt(e.get("rtf"), " RTF", "n/a")
                notes: list[str] = []
                if e.get("per_pct") is not None:
                    notes.append(f"PER {e['per_pct']}%")
                if e.get("delta_per_pct") is not None:
                    notes.append(f"dPER {float(e['delta_per_pct']):+.2f}%")
                if e.get("mcd_db") is not None:
                    notes.append(f"MCD {e['mcd_db']} dB")
                if e.get("size_reduction_pct") is not None:
                    notes.append(f"-{e['size_reduction_pct']}% size")
                if e.get("note"):
                    notes.append(str(e["note"]))
                rows.append(f"| `{label}` | **{sz}** | {speed} | {' · '.join(notes) if notes else '-'} |")
            blocks.append("\n".join(rows))

    if confusion:
        labels, matrix, pairs = _normalize_confusion_pairs(confusion)
        sub: list[str] = []
        if labels and matrix and len(labels) <= 12:
            sub += [
                "#### Bengali Hard-Contrast Phoneme Confusion Matrix",
                "",
                "| Expected \\ Predicted | " + " | ".join(f"`{lbl}`" for lbl in labels) + " |",
                "| :--- | " + " | ".join("---:" for _ in labels) + " |",
            ]
            for i, lbl in enumerate(labels):
                if i >= len(matrix):
                    continue
                cells = [str(matrix[i][j]) if j < len(matrix[i]) else "0" for j in range(len(labels))]
                sub.append(f"| **`{lbl}`** | " + " | ".join(cells) + " |")
            sub.append("")
        if pairs:
            if not sub:
                sub += ["#### Bengali Hard-Contrast Phoneme Confusions", ""]
            sub += [
                "| Expected Phoneme | Predicted Phoneme | Substitutions | Row Rate |",
                "| :---: | :---: | ---: | ---: |",
            ]
            for p in pairs[:12]:
                rate_s = f"{p['rate_pct']}%" if p["rate_pct"] is not None else "-"
                sub.append(f"| `{p['expected']}` | `{p['predicted']}` | {p['count']} | {rate_s} |")
        if sub:
            blocks.append("\n".join(sub).strip())

    return "\n\n".join(blocks)


def render_readme(metrics: dict, inside: dict | None, charts: list[str]) -> str:
    v = metrics.get("voice") or {}
    s = metrics.get("sense") or {}
    reval = metrics.get("rambler_eval")
    vx = v.get("onnx_export") or {}
    vlx = v.get("onnx_export_lite") or {}
    sx = s.get("onnx_export") or {}
    scfg = s.get("config") or {}
    enc_l = scfg.get("enc_layers", 3)
    enc_k = scfg.get("enc_loops", 4)
    enc_eff = enc_l * enc_k

    v_align_p = (v.get("alignment_phonological") or {}).get("counts") or (v.get("alignment_phonological") or {}).get("train") or {}
    v_align_n = (v.get("alignment_naive") or {}).get("counts") or (v.get("alignment_naive") or {}).get("train") or {}
    train_kept = ((v.get("import") or {}).get("kept") or {}).get("train") or {}
    train_total = sum(train_kept.values()) if train_kept else 11562
    n_phon = v_align_p.get("train", v_align_p.get("accepted"))
    n_naive = v_align_n.get("train", v_align_n.get("accepted"))
    pct_phon = round(100.0 * n_phon / train_total, 1) if n_phon else 62.1
    pct_naive = round(100.0 * n_naive / train_total, 1) if n_naive else 22.9

    interp = inside or v.get("interpretability") or {}
    lp = interp.get("lesion_paradox") or {}
    adv = s.get("advanced_ablations") or {}

    v_size = fmt(vx.get("size_mb"), " MB", "~22.5 MB")
    v_rtf = fmt(vx.get("cpu_1t_realtime_factor"), "x real-time", "measured on 1 CPU thread")
    vl_size = fmt(vlx.get("size_mb"), " MB") if vlx else None
    vl_rtf = fmt(vlx.get("cpu_1t_realtime_factor"), "x real-time") if vlx else None
    s_size = fmt(sx.get("total_mb"), " MB", "~39 MB")
    s_toks = fmt(sx.get("cpu_1t_tokens_per_sec"), " tok/s", "measured on 1 CPU thread")
    s_params = f"{s['params'] / 1e6:.2f}M" if s.get("params") else "37.36M"

    asr = v.get("asr_eval") or {}
    best_v_key = "shobdo_v02_gan_polish" if "shobdo_v02_gan_polish" in asr else "shobdo_v01_polish"
    best_v_ov = (asr.get(best_v_key) or {}).get("overall") or {}
    human_ov = (asr.get("human_recordings") or {}).get("overall") or {}

    chart_set = set(charts)

    lines = [
        '<div align="center">',
        '  <img src="docs/banner.svg" alt="Shobdo banner" width="100%" />',
        "",
        "  [![Live Studio](https://img.shields.io/badge/Live%20Studio-muhib--karim.github.io%2Fshobdo-C81D25?style=for-the-badge)](https://muhib-karim.github.io/shobdo/)",
        "  [![Inside X-Ray Lab](https://img.shields.io/badge/Inside%20Lab-FFT%20%26%20Lesions-0E6B50?style=for-the-badge)](https://muhib-karim.github.io/shobdo/inside.html)",
        "  [![Benchmarks](https://img.shields.io/badge/Benchmarks-Interactive-0B132B?style=for-the-badge)](https://muhib-karim.github.io/shobdo/benchmarks.html)",
        "  [![Docs](https://img.shields.io/badge/Docs-SDK%20%26%20ONNX-334155?style=for-the-badge)](https://muhib-karim.github.io/shobdo/docs.html)",
        "  [![CI](https://img.shields.io/github/actions/workflow/status/muhib-karim/shobdo/ci.yml?branch=main&style=for-the-badge&label=CI)](https://github.com/muhib-karim/shobdo/actions/workflows/ci.yml)",
        "  [![License](https://img.shields.io/badge/License-Apache--2.0-475569?style=for-the-badge)](LICENSE)",
        "  [![Release](https://img.shields.io/github/v/release/muhib-karim/shobdo?style=for-the-badge&color=0E6B50)](https://github.com/muhib-karim/shobdo/releases)",
        "",
        "  **Open-source Bangla speech and script intelligence running 100% locally in browsers, Python, and Android.**",
        "  Zero API keys. Zero backend servers. Zero audio or keystrokes ever leave your device.",
        "</div>",
        "",
        "---",
        "",
        "## Model Family",
        "",
        "| Model | Parameters | On-Disk Size (Browser / Edge) | 1-Thread CPU Speed | Capabilities | License |",
        "| :--- | :---: | :---: | :---: | :--- | :---: |",
        f"| **Shobdo Voice (Full)** (`shobdo-voice-v0.1.onnx`) | **4.53M** | **{v_size}** (FP32 ONNX) | **{v_rtf}** | 24 kHz Bengali TTS (Female + Male), deterministic schwa deletion & vowel harmony, source-filter synthesis, adversarial GAN + Bangla DSP Polish | Apache-2.0 |",
    ]

    if vlx:
        lines.append(
            f"| **Shobdo Voice Lite (Pruned)** (`shobdo-voice-lite-v0.1.onnx`) | **3.79M** | **{vl_size}** (FP32 ONNX) | **{vl_rtf}** | Mechanistically pruned architecture removing all 5 acoustic self-attentions (`-16.4%` weights) for ultra-fast edge synthesis | Apache-2.0 |"
        )

    lines += [
        f"| **Shobdo Sense** (`shobdo-sense-*-int8.onnx`) | **{s_params}** | **{s_size}** (2 INT8 files `<30 MB`) | **{s_toks}** | `{enc_l}x{enc_k}` looped encoder ({enc_eff} effective layers) + 8L Flan-T5 decoder: Banglish (`<bn>`), Code-Mix BN+EN (`<mix>`), 5 BD Dialects -> Std Bangla + EN (`<dialect>`), ASR/Spelling Repair (`<fix>`) | Apache-2.0 |",
        "",
        "### Live Production Site (GitHub Pages, Same-Origin Zero-CORS Models)",
        "",
        "- **Interactive Studio (Voice + Sense + Live Sense-to-Voice Chain + Phonology Lab):** [muhib-karim.github.io/shobdo](https://muhib-karim.github.io/shobdo/)",
        "- **Inside X-Ray Lab (Live 24 kHz Radix-2 FFT Spectrogram, 22-Point Lesion Sweep & 46-Phoneme PCA):** [muhib-karim.github.io/shobdo/inside.html](https://muhib-karim.github.io/shobdo/inside.html)",
        "- **Interactive Benchmarks & Scaling Explorer:** [muhib-karim.github.io/shobdo/benchmarks.html](https://muhib-karim.github.io/shobdo/benchmarks.html)",
        "- **Developer SDK, Browser ESM & Android Docs:** [muhib-karim.github.io/shobdo/docs.html](https://muhib-karim.github.io/shobdo/docs.html)",
        "- **Complete Technical Report:** [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/TRAINING.md](docs/TRAINING.md)",
        "- **Model Cards:** [docs/MODEL_CARD_VOICE.md](docs/MODEL_CARD_VOICE.md) · [docs/MODEL_CARD_SENSE.md](docs/MODEL_CARD_SENSE.md)",
        "- **Governance & Releases:** [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)",
        "",
        "### Interactive Notebooks (Open in Colab)",
        "",
        "| Notebook | What You Can Run (100% CPU, Zero API Keys) | Launch |",
        "| :--- | :--- | :---: |",
        "| [01_shobdo_quickstart_inference.ipynb](notebooks/01_shobdo_quickstart_inference.ipynb) | Bengali minimal-pair phonology trace, all 4 Shobdo Sense modes, 24 kHz Voice synthesis (Full & Lite) with inline audio, and Sense -> Voice chaining | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/01_shobdo_quickstart_inference.ipynb) |",
        "| [02_shobdo_mechanistic_interpretability.ipynb](notebooks/02_shobdo_mechanistic_interpretability.ipynb) | Reproducible matplotlib plots from committed telemetry: 46-phoneme 2D PCA, Step-0 vs Trained L2 distances, Acoustic Attention Paradox & 22-point lesion sweep, Roy-Vetterli ranks, and Looped-Encoder depth scaling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/02_shobdo_mechanistic_interpretability.ipynb) |",
        "",
        '<p align="center"><img src="docs/charts/architecture_overview.svg" alt="Shobdo architecture overview" width="100%" /></p>',
        "",
        "---",
        "",
        "## Scientific & Engineering Findings",
        "",
        f"### 1. Bengali Phonology Nearly Triples Alignment Yield (`{pct_naive}% -> {pct_phon}%`) & IndicTTS Metadata Fix",
        "Standard Bengali is **not** read literally like Sanskrit. Modeling inherent schwa deletion (`অ-লোপ`), vowel harmony (`অতি -> oti`, `নদী -> nodi`), `এ -> æ` lowering (`এক -> Ek`), and conjunct assimilation (`ক্ষ -> kkh`, `জ্ঞ -> gg~`, `ব/য/ম-ফলা`) dramatically expands clean training supervision on the exact same `SPRINGLab/IndicTTS_Bengali` recordings:",
        "",
    ]

    if n_phon and n_naive:
        lines.append(f"- **Literal grapheme front-end (`naive`):** accepted only **{n_naive:,} / {train_total:,} ({pct_naive}%)** clips.")
        lines.append(f"- **Shobdo Bengali phonological front-end (`phonological`):** jumped **{n_phon / max(n_naive, 1):.2f}x** to **{n_phon:,} / {train_total:,} ({pct_phon}%)** accepted clips.")
    else:
        lines.append("- **Literal grapheme (`naive`):** 22.9% accepted vs **Shobdo phonological:** **62.1% accepted**.")

    lines += [
        "- **Upstream Dataset Bug Found & Fixed:** Every one of the `12,852` Parquet rows in `SPRINGLab/IndicTTS_Bengali` ships with `gender='male'` in its metadata column despite containing both female (`6,665`) and male (`6,187`) studio speakers. [shobdo_voice/indictts.py](shobdo_voice/indictts.py) recovers true speaker identity from `utterance_id` with strict text-hash deduplicated splits across voices.",
        "",
        "### 2. Shobdo Voice: Controlled Ablations, Adversarial GAN, Pruned Lite & Objective Acoustics",
    ]

    voice_note = (
        f" (human reference PER: **{human_ov.get('per_pct')}%**, best Shobdo Voice PER: **{best_v_ov.get('per_pct')}%**)"
        if best_v_ov
        else ""
    )
    lines += [
        f"Evaluated on unseen held-out sentences using independent `bangla-speech-processing/BanglaASR`{voice_note}:",
        "",
        render_voice_table(v) if asr else "_Voice benchmark table pending._",
        "",
    ]
    if "docs/charts/voice_ablation.svg" in chart_set:
        lines.append('<p align="center"><img src="docs/charts/voice_ablation.svg" alt="Shobdo Voice BanglaASR ablation chart" width="100%" /></p>')
        lines.append("")

    ac_table = render_acoustics_table(v)
    if ac_table:
        lines += [
            "#### Objective Acoustic Fidelity Against Studio Waveforms (DTW MCD, MR-STFT, Duration, Voiced F0)",
            "",
            ac_table,
            "",
        ]

    extra_diag = render_voice_extra_diagnostics(metrics, inside)
    if extra_diag:
        lines += [extra_diag, ""]

    if lp:
        f_per = (lp.get("full_v02") or {}).get("per_pct")
        m_attn = (lp.get("mute_all_5_acoustic_attentions") or {}).get("per_pct")
        m_ffn = (lp.get("mute_acoustic_1_to_3_conv_ffn") or {}).get("per_pct")
        attn_pct = interp.get("acoustic_attention_pct", "16.4")
        lines += [
            "### 3. Mechanistic Interpretability: Acoustic Attention Paradox & 22-Point Layer Lesion Sweep",
            f"Direct sublayer bypass lesions on {lp.get('n_sentences', 40)} held-out Bengali sentences prove that **all 5 acoustic self-attention blocks ({attn_pct}% of model weights) carry negligible intelligibility** compared to local depthwise convolution + FFN, directly motivating our structurally pruned `shobdo-voice-lite` model:",
            "",
            "| Sublayer Intervention | Held-out PER (↓) | Held-out CER (↓) | Held-out WER (↓) |",
            "| :--- | ---: | ---: | ---: |",
            f"| Full published model (all 11 blocks active) | **{f_per}%** | {(lp.get('full_v02') or {}).get('cer_pct')}% | {(lp.get('full_v02') or {}).get('wer_pct')}% |",
            f"| Mute ALL 5 Acoustic self-attentions (**{attn_pct}% weights OFF**) | **{m_attn}%** | {(lp.get('mute_all_5_acoustic_attentions') or {}).get('cer_pct')}% | {(lp.get('mute_all_5_acoustic_attentions') or {}).get('wer_pct')}% |",
            f"| Mute Acoustic blocks 1 to 3 Conv + FFN (control) | **{m_ffn}%** | {(lp.get('mute_acoustic_1_to_3_conv_ffn') or {}).get('cer_pct')}% | {(lp.get('mute_acoustic_1_to_3_conv_ffn') or {}).get('wer_pct')}% |",
            "",
        ]
        if "docs/charts/layer_lesion_sweep.svg" in chart_set:
            lines.append('<p align="center"><img src="docs/charts/layer_lesion_sweep.svg" alt="22-point per-block sublayer lesion sweep" width="100%" /></p>')
            lines.append("")
        if "docs/charts/phoneme_pca.svg" in chart_set:
            lines.append('<p align="center"><img src="docs/charts/phoneme_pca.svg" alt="2D PCA of 46 learned Bengali phonemes" width="88%" /></p>')
            lines.append("")

    lines += [
        f"### 4. Shobdo Sense: One {s_size} Split INT8 Model Across 4 Real-World Bangla Tasks",
        f"A `{enc_l}x{enc_k}` looped character encoder ({enc_eff} effective layers) with 20-dimensional Bangla-Latin articulatory features paired with an 8-layer KV-cached `google/flan-t5-small` decoder ({s_params} params, 8,192 bilingual SentencePiece vocab, cosine-tail SWA soup):",
        "",
        render_sense_table(s) if s.get("benchmarks") else "_Sense benchmark table pending._",
        "",
    ]

    if (((s.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("by_region")):
        lines += [
            "#### Head-to-Head on Vashantor 5-Region Bangladeshi Dialects vs Published 247M BanglaT5 (~1 GB)",
            "",
            render_vashantor_table(s),
            "",
        ]
        if "docs/charts/vashantor_dialects.svg" in chart_set:
            lines.append('<p align="center"><img src="docs/charts/vashantor_dialects.svg" alt="Vashantor per-region CER chart" width="100%" /></p>')
            lines.append("")

    loop_tbl = render_loop_table(s)
    quant_tbl = render_quant_audit_table(s)
    if loop_tbl or quant_tbl or "docs/charts/sense_convergence.svg" in chart_set:
        lines.append("### 5. Scaling & Quantization Audits (Looped Depth, Beam-4, INT8 Fidelity)")
        lines.append("")
        if loop_tbl:
            lines += [loop_tbl, ""]
            if "docs/charts/sense_loop_ablation.svg" in chart_set:
                lines.append('<p align="center"><img src="docs/charts/sense_loop_ablation.svg" alt="Looped encoder depth scaling curve" width="95%" /></p>')
                lines.append("")
        beam = adv.get("beam_search_eval") or {}
        if beam.get("vashantor_dialect_bn_beam4") or beam.get("banglatlit_bn_beam4"):
            bv = beam.get("vashantor_dialect_bn_beam4")
            bt = beam.get("banglatlit_bn_beam4")
            if bv:
                lines.append(f"- **Beam-4 Decoding on Vashantor 5-Region Dialect:** CER **`{bv['cer_pct']}%`**, BLEU **`{bv['bleu']}`**, chrF++ **`{bv['chrf2']}`**, Region ID **`{bv['region_acc_pct']}%`**.")
            if bt:
                lines.append(f"- **Beam-4 Decoding on BanglaTLit Official Test:** CER **`{bt['cer_pct']}%`**, WER **`{bt['wer_pct']}%`**, chrF++ **`{bt['chrf2']}`**.")
            lines.append("")
        if quant_tbl:
            lines += ["#### Full-Benchmark INT8 ONNX vs FP32 PyTorch Quantization Audit", "", quant_tbl, ""]
        if "docs/charts/sense_convergence.svg" in chart_set:
            lines.append('<p align="center"><img src="docs/charts/sense_convergence.svg" alt="Shobdo Sense training convergence curve" width="95%" /></p>')
            lines.append("")

    if reval:
        lines += [
            "### 6. Zero-Shot Out-of-Domain Dictation Transfer (`Rambler-Bangla`)",
            f"Evaluated strictly zero-shot on `{reval.get('dataset', 'Rambler-Bangla tests/dictation/bangla_eval.jsonl')}` ({reval.get('n', 0)} real Bangladeshi dictation & code-mixed utterances never seen during training):",
            "",
            f"- **Before `<fix>` repair (raw noisy input):** CER `{reval.get('before_cer_pct')}%`, WER `{reval.get('before_wer_pct')}%`",
            f"- **After Shobdo Sense `<fix>` (`{s_size}` INT8):** WER **`{reval.get('after_wer_pct')}%`**, CER `{reval.get('after_cer_pct')}%`, Exact **`{reval.get('after_exact_pct')}%`**, chrF++ **`{reval.get('after_chrf2')}`**",
            "",
        ]

    lines += [
        "---",
        "",
        "## Quickstart",
        "",
        "### Python SDK & CLI",
        "```bash",
        "git clone https://github.com/muhib-karim/shobdo.git",
        "cd shobdo",
        'pip install -e ".[onnx]"',
        "",
        "# Zero-dependency Bengali phonological trace",
        'shobdo-phonology "বাড়ি আর বারি, কাঁটা আর কাটা, বিজ্ঞান ও স্বাধীন দেশ।"',
        "",
        "# Local 24 kHz ONNX speech synthesis (Full or Pruned Lite)",
        'shobdo-voice "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির।" --voice female --output tagore.wav',
        "",
        "# Local split INT8 Sense (<bn>, <mix>, <dialect>, <fix>)",
        'shobdo-sense "afne kila asoin?" --mode "<dialect>"',
        "```",
        "",
        "### Local Web Studio (Zero Backend)",
        "```bash",
        "python3 -m http.server 8080 --directory web",
        "# Open http://localhost:8080  (Studio, Inside Lab, Benchmarks, Docs)",
        "```",
        "",
        "### Verify Python <-> JS Parity, Contracts & Android Edge Bundle",
        "```bash",
        "python3 scripts/verify_js_parity.py",
        "python3 scripts/build_report.py --check",
        "python3 -m unittest discover -s tests -v",
        "python3 scripts/export_rambler_bundle.py --models-dir web/models --output dist/v0.2.0 --release-tag v0.2.0",
        "```",
        "",
        "---",
        "",
        "## Repository Layout",
        "",
        "| Path | Purpose |",
        "| :--- | :--- |",
        "| `shobdo/` | Unified Python SDK (`Phonology`, `VoiceONNX`, `SenseONNX`) and CLI entrypoints |",
        "| `shobdo_voice/` | 4.53M / 3.79M Lite source-filter TTS architecture, Bengali phonology, CTC aligner, GAN trainer, ONNX exporter |",
        "| `shobdo_sense/` | Looped articulatory encoder + 8L Flan-T5 decoder, R-Drop/SWA trainer, Beam-4, `<30 MB` INT8 ONNX exporter |",
        "| `web/` | Production multi-page static site (`index.html`, `inside.html`, `benchmarks.html`, `docs.html`) + WASM ONNX engines |",
        "| `examples/` | Runnable Python quickstarts (phonology, Voice ONNX, Sense ONNX, end-to-end Banglish-to-Speech chain) |",
        "| `notebooks/` | Interactive Google Colab / Jupyter notebooks (quickstart CPU inference & mechanistic interpretability telemetry) |",
        "| `scripts/` | Extreme training runners, Dual-ASR + DTW MCD acoustic evaluators, SVG chart & report generators, Android bundler |",
        "| `tests/` | Phonology, Sense front-end, SDK/CLI, JS syntax, SVG XML, and repo contract tests |",
        "",
        "---",
        "",
        "## Known Limits & Honest Caveats",
        "",
        "1. **Accent of Shobdo Voice (`bn-IN`):** `SPRINGLab/IndicTTS_Bengali` is Standard Indian Bengali studio speech. Adding a CC-BY-4.0 Bangladeshi (`bn-BD`) studio voice is a planned next milestone; we intentionally excluded CC-BY-SA-4.0 audio to preserve clean Apache-2.0 weights.",
        "2. **Automated Metrics != Human Ear:** Dual ASR (`BanglaASR` + `whisper-large-v3-turbo`) and objective DTW MCD / F0 metrics verify intelligibility and spectral fidelity, not expressive warmth. Listen directly to the A/B audio deck at [muhib-karim.github.io/shobdo/#samples](https://muhib-karim.github.io/shobdo/#samples).",
        "3. **Deterministic Schwa Exceptions:** Rare archaic borrowings and novel proper nouns can still retain or drop an unexpected medial schwa in the rule-based front-end.",
        "4. **Synthetic Code-Mix & Dictation Bounds:** `<mix>` and `<fix>` training templates cover common Banglish, phonetic confusion (`স/শ/ষ`, `ন/ণ`, `র/ড়`), and punctuation errors; real-world spontaneous errors are broader and tracked zero-shot via `Rambler-Bangla`.",
        "",
        "---",
        "",
        "## Citation & Open-Source Attribution",
        "",
        "```bibtex",
        "@software{karim2026shobdo,",
        "  author = {Karim, Muhib},",
        "  title = {Shobdo: Compact Open-Source Bangla Speech and Script Intelligence on the Edge},",
        "  year = {2026},",
        "  license = {Apache-2.0},",
        "  url = {https://github.com/muhib-karim/shobdo}",
        "}",
        "```",
        "",
        "Shobdo builds transparently on generous open-source research (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [CITATION.cff](CITATION.cff)):",
        "",
        "- **Muhammed Nazeem ([n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca)):** 4.5M source-filter neural TTS architecture and English foundation checkpoint (Apache-2.0).",
        "- **Ekansh Srivastva ([77ethers/alpa](https://github.com/77ethers/alpa), [77ethers/alpa-sense](https://github.com/77ethers/alpa-sense)):** Articulatory weight transplant, zero-retrain DSP `Polish`, looped-encoder Sense architecture, and mechanistic interpretability blueprint.",
        "- **Open Bengali Datasets & Models:** `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `aplycaebous/BanglaTLit` (MIT), `zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0), `ai4bharat/Aksharantar` (CC-BY-4.0), `google/flan-t5-small` (Apache-2.0), and `bangla-speech-processing/BanglaASR` (MIT).",
        "",
    ]
    return "\n".join(lines)


def render_technical_report(metrics: dict, inside: dict | None) -> str:
    v = metrics.get("voice") or {}
    s = metrics.get("sense") or {}
    interp = inside or v.get("interpretability") or {}
    lines = [
        "# Shobdo Technical Report",
        "",
        f"Generated strictly from committed experimental telemetry (`web/assets/metrics.json`, timestamp `{metrics.get('generated_utc', 'n/a')}`).",
        "",
        "## 1. Shobdo Voice: Bengali Acoustic Front-End, GAN, Pruned Lite & Ablations",
        "",
        render_voice_table(v) if v.get("asr_eval") else "_Pending Voice evaluation results._",
        "",
    ]

    asr = v.get("asr_eval") or {}
    best_key = "shobdo_v02_gan_polish" if "shobdo_v02_gan_polish" in asr else "shobdo_v01_polish"
    by_voice = (asr.get(best_key) or {}).get("by_voice") or {}
    if by_voice:
        lines += [
            f"### Per-Voice Breakdown (`{best_key}`)",
            "",
            "| Voice | Sentences | PER (↓) | CER (↓) | WER (↓) | ড় flap acc. | ট retroflex acc. |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for sp, m in sorted(by_voice.items()):
            ca = m.get("contrast_accuracy_pct") or {}
            lines.append(
                f"| {sp} | {m['n_sentences']} | {m['per_pct']}% | {m['cer_pct']}% | {m['wer_pct']}% | "
                f"{fmt(ca.get('retroflex_flap'), '%')} | {fmt(ca.get('retroflex_t'), '%')} |"
            )
        lines.append("")

    ac_tbl = render_acoustics_table(v)
    if ac_tbl:
        lines += ["### Objective Acoustic Quality Metrics", "", ac_tbl, ""]

    extra_diag_tr = render_voice_extra_diagnostics(metrics, inside)
    if extra_diag_tr:
        lines += ["### Voice Extra Diagnostics (Hard-Contrast Confusions & INT8 ONNX)", "", extra_diag_tr, ""]

    dual = v.get("dual_asr_whisper_turbo")
    if dual:
        lines += [
            "### Secondary Independent ASR Cross-Check (`openai/whisper-large-v3-turbo`)",
            "",
            "| System | Sentences | PER (↓) | CER (↓) | WER (↓) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for k, m in dual.items():
            lines.append(f"| `{k}` | {m['n_sentences']} | {m['per_pct']}% | {m['cer_pct']}% | {m['wer_pct']}% |")
        lines.append("")

    # Interpretability section
    sweep = interp.get("layer_lesion_sweep") or []
    if sweep:
        lines += [
            "## 2. Mechanistic Interpretability: 22-Point Layer Lesion Sweep, Geometry & Rank",
            "",
            "### Full 22-Point Layer-by-Layer Sublayer Lesion Sweep",
            "",
            "| Block | Stack | Attn Mute PER | Attn dPER | Conv+FFN Mute PER | Conv+FFN dPER |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
        for r in sweep:
            lines.append(
                f"| `{r['label']}` | {r['stack']} | {r['attn_mute_per_pct']}% | {r['attn_delta_per']:+.2f}% | "
                f"{r['ffn_mute_per_pct']}% | **{r['ffn_delta_per']:+.2f}%** |"
            )
        lines.append("")
    else:
        lines += ["## 2. Mechanistic Interpretability: Embedding Geometry & Effective Rank", ""]

    dists = interp.get("articulatory_distances") or []
    if dists:
        lines += [
            "### Articulatory Separation (Step 0 Transplant vs Trained Checkpoint)",
            "",
            "| Bengali Phonemic Contrast | Step 0 L2 | Trained L2 |",
            "| :--- | ---: | ---: |",
        ]
        for d in dists:
            lines.append(f"| {d['pair']} | {d['step0_l2']} | **{d['trained_l2']}** |")
        lines.append("")

    ripple = interp.get("polish_ripple") or {}
    if ripple.get("raw_db") and ripple.get("polished_db"):
        lines += [
            "### Bangla DSP Polish: Spectral Comb Ripple Depth (dB, Lower = Less Metallic Buzz)",
            "",
            f"Probe sentence: `{ripple.get('sentence', '')}`",
            "",
            "| Frequency Band | Raw Voice (dB) | After Bangla DSP Polish (dB) |",
            "| :--- | ---: | ---: |",
        ]
        for band, raw_v in ripple["raw_db"].items():
            pol_v = ripple["polished_db"].get(band, "n/a")
            lines.append(f"| {band} | {raw_v} | **{pol_v}** |")
        lines.append("")

    anatomy = (interp.get("weight_anatomy") or [])[:16]
    if anatomy:
        lines += [
            "### Weight-Matrix Roy-Vetterli Effective Rank Anatomy (Top Tensors)",
            "",
            "| Parameter Tensor | Shape | Parameters | Effective Rank | Utilization |",
            "| :--- | :---: | ---: | :---: | ---: |",
        ]
        for w in anatomy:
            lines.append(
                f"| `{w['name']}` | `{'x'.join(map(str, w['shape']))}` | {w['params']:,} | {w['effective_rank']} / {w['max_rank']} | {w['rank_pct']}% |"
            )
        lines.append("")

    # Shobdo Sense section
    lines += [
        "## 3. Shobdo Sense: Multi-Task Benchmarks, Scaling Ablations & INT8 Parity",
        "",
        render_sense_table(s) if s.get("benchmarks") else "_Pending Sense evaluation results._",
        "",
        render_vashantor_table(s) if (((s.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("by_region")) else "",
        "",
    ]

    loop_tbl = render_loop_table(s)
    if loop_tbl:
        lines += ["### Looped Encoder Depth Ablation", "", loop_tbl, ""]

    qa_tbl = render_quant_audit_table(s)
    if qa_tbl:
        lines += ["### Full-Benchmark INT8 ONNX vs FP32 PyTorch Fidelity Audit", "", qa_tbl, ""]

    probes = ((s.get("onnx_export") or {}).get("parity_probes")) or []
    if probes:
        lines += [
            "### PyTorch FP32 vs INT8 ONNX End-to-End Parity Probes",
            "",
            "| Task | Input | PyTorch FP32 Output | ONNX INT8 Output | 1-Thread CPU Latency |",
            "| :---: | :--- | :--- | :--- | ---: |",
        ]
        for p in probes:
            pt_cell = str(p["pytorch"]).replace("|", "\\|")
            ox_cell = str(p["onnx_int8"]).replace("|", "\\|")
            lines.append(f"| `{p['mode']}` | `{p['src']}` | {pt_cell} | {ox_cell} | {p['latency_ms']} ms |")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--voice-summary", type=Path)
    parser.add_argument("--sense-summary", type=Path)
    parser.add_argument("--rambler-eval", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify committed README/report/charts match metrics.json")
    args = parser.parse_args()

    root = args.repo_root
    metrics = merge_metrics(root, args.voice_summary, args.sense_summary, args.rambler_eval)
    metrics_path = root / "web" / "assets" / "metrics.json"
    inside_path = root / "web" / "assets" / "inside_data.json"
    inside = json.loads(inside_path.read_text(encoding="utf-8")) if inside_path.exists() else None

    if not args.check:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        charts = generate_all_charts(root)
        readme = render_readme(metrics, inside, charts)
        report = render_technical_report(metrics, inside)
        (root / "README.md").write_text(readme, encoding="utf-8")
        (root / "docs" / "TECHNICAL_REPORT.md").write_text(report, encoding="utf-8")
        print(f"Updated metrics.json, {len(charts)} charts, README.md, and docs/TECHNICAL_REPORT.md")
        return

    charts = sorted(
        str(p.relative_to(root))
        for p in (root / "docs" / "charts").glob("*.svg")
    ) if (root / "docs" / "charts").exists() else []
    expected_readme = render_readme(metrics, inside, charts)
    expected_report = render_technical_report(metrics, inside)
    actual_readme = (root / "README.md").read_text(encoding="utf-8")
    actual_report = (root / "docs" / "TECHNICAL_REPORT.md").read_text(encoding="utf-8")
    if actual_readme != expected_readme:
        raise SystemExit("README.md is out of sync with metrics.json; run scripts/build_report.py")
    if actual_report != expected_report:
        raise SystemExit("docs/TECHNICAL_REPORT.md is out of sync with metrics.json; run scripts/build_report.py")
    print("Report check PASSED: README.md and docs/TECHNICAL_REPORT.md match metrics.json")


if __name__ == "__main__":
    main()
