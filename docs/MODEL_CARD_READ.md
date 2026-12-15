---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- ocr
- optical-character-recognition
- dbnet
- svtr
- bangla
- bengali
- handwriting-ocr
- onnx
- int8
- webassembly
- edge-ai
datasets:
- rifathridoy/bengali-ocr-synthetic
- Reza2kn/bangla-ocr-double-benchmark
metrics:
- cer
- wer
---

# Model Card for Shobdo Read (`v2.3` `EXP-READ-006`: `DBNet-Lite` + `SVTR-LCNet`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_INT8_Bundle-7.01_MB_(1.51%2B5.50_MB)-1D4ED8?style=flat-square" alt="7.01 MB INT8 Bundle" />
  <img src="https://img.shields.io/badge/ConvInteger_%2F_SGM-0_%2F_0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger / 0 SGM" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/CER-1.81%25_Print_%7C_3.23%25_Wild_Cam_%7C_6.86%25_HTR-C81D25?style=flat-square" alt="1.81% Print / 3.23% Wild Camera / 6.86% Handwritten CER" />
  <img src="https://img.shields.io/badge/vs_Tesseract_5_ben-5.5x--23.8x_Lower_Error-9A5B13?style=flat-square" alt="5.5x-23.8x Lower Error vs Tesseract" />
</p>

**Shobdo Read v2.3 (`EXP-READ-006`)** is a clean-room **Apache-2.0** offline Bangla printed, UI, wild-camera, synthetic, and real handwritten optical character recognition (OCR) pipeline fitting in **`7.01 MB` total INT8 ONNX** (`1.51 MB` detector + `5.50 MB` recognizer) with zero `ConvInteger` operators, zero SGM inference nodes, **`0.00%`** FP32->INT8 printed & UI CER drift, and **`162.77 ms`** 1-thread CPU latency per 10-line page. Every metric below matches committed telemetry verbatim ([`results/telemetry/read_v1.json`](../results/telemetry/read_v1.json), [`results/telemetry/live_showcase_v1.json`](../results/telemetry/live_showcase_v1.json), [`results/telemetry/chain_calibration_v1.json`](../results/telemetry/chain_calibration_v1.json), [`results/telemetry/interp_deep_v1.json`](../results/telemetry/interp_deep_v1.json), [`results/telemetry/redteam_audit_v1.json`](../results/telemetry/redteam_audit_v1.json), and [`results/telemetry/wave_c_release_eval.json`](../results/telemetry/wave_c_release_eval.json)). For embedded real PNG line crops and end-to-end showcase telemetry, see **[Live Outputs Showcase](SHOWCASE_OUTPUTS.md)**.

<p align="center">
  <img src="charts/v2_read_footprint.svg" alt="Shobdo Read v2.3 Bangla OCR INT8 CER vs Tesseract 5 ben across UI, Multi-Font Print, Wild Camera, Synthetic, and Handwritten BN-HTRd" width="96%" />
</p>

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["Input Page Image<br/>(Fail-Closed <=16 MP / <=10 MB Cap)"] --> B["DBNet-Lite Detector (512x512)<br/>shobdo-read-det-int8.onnx (1.51 MB, 31.57 ms)<br/>val_mask_iou = 0.9126"]
    B --> C["Anisotropic Matra-Safe Unclipping<br/>(x=1.4, y=1.9) + H=48 Bilinear RGB<br/>(Py<->JS Canvas Parity <= 1e-4)"]
    C --> D["SVTR-LCNet Recognizer (3 _GlobalBlocks)<br/>shobdo-read-rec-int8.onnx (5.50 MB)<br/>0 SGM Nodes, 0 ConvInteger"]
    D --> E["Greedy CTC + Line Confidence<br/>(188 Canonical NFC Bangla Symbols)"]
    E --> F{"NFC Valid AND<br/>CalibratedRepairGuard?"}
    F -->|Yes: 91.0% Wave C / 99.5% Guard Bypass| G["Reading-Order Output"]
    F -->|No: Guarded Repair| H["Shobdo Sense <fix>"] --> G
```

### Verified Architecture & Quantization Contract (`EXP-READ-006`, Tesla T4)

| Property | Measured Value (`results/telemetry/read_v1.json`) |
| :--- | :--- |
| **Text Detector** | `DBNet-Lite` (`375,313` params / `372,961` ONNX initializers, `512x512` input, anisotropic matra-safe unclipping `x=1.4, y=1.9`, held-out `val_mask_iou = 0.9126`, `105` ONNX ops) |
| **Line Recognizer** | `SVTR-LCNet` (`3,501,100` training params / `3,162,714` ONNX initializers: `d_model=256`, `heads=4`, `num_global_blocks=3`, `dropout=0.10`, `max_w=640`/`T=160` + learned-query cross-attention GTC/SGM auxiliary head stripped at export -> **`0` SGM nodes**, **`0 ConvInteger`**, `413` ONNX ops) |
| **Vocabulary** | `188` canonical logical NFC Unicode symbols (`<blank>` + 187 Sense v1 chars; matra/kar/juktakkhor and composed nuktas preserved) |
| **Line Preprocessor** | Exact `H=48` aspect-preserving bilinear RGB resize (`max_w=640`, up from `480`) + `[-1, 1]` CHW normalization (Py<->JS Canvas parity `<= 1e-4`, locked in `tests/fixtures/read_canvas_golden.bin`) |
| **INT8 ONNX Bundle Size** | **`7.01 MB` total** (`det: 1,505,779 B` / `1.51 MB` + `rec: 5,501,353 B` / `5.50 MB`, strictly `<= 8.5 MB` and `< 30 MB`/file) |
| **Quantization Drift** | **`0.00%` Printed & UI CER delta** (`1.81%` FP32 vs `1.81%` INT8; `1.58%` UI; `+0.11%` on SynTest; `-0.08%` on Wild Camera; `-0.02%` on `BN-HTRd`) |
| **1-Thread CPU Latency** | **`31.57 ms`** (`512x512` det) + **`131.20 ms`** (`10` printed lines @ `13.12 ms/line`) = **`162.77 ms` / 10-line page** (`23.48 ms/line` HTR, `5.22 ms/line` SynTest) |
| **Training Curriculum** | `20,360` steps (`8,722.9 s` rec, `9,433.3 s` total, `exp_read_006_h100`): 3-stage cosine warm-restart (`14k` Stage-1 + `12k` Stage-2 + `8k` Stage-3 schedule; `max_w=640`, full CC-BY-4.0 Mendeley `BN-HTRd` `12,346` de-leaked lines with `2x` `U+09CD` conjunct oversampling -> `22,634` lines + handwriting elastic/ink/cutout + view-consistency KL `0.05` + EMA `0.997`, CTC+SGM `53.9064 -> 0.6282`) |
| **Safety Limits & Red-Team** | Fail-closed `16 MP` pixel cap and `10 MB` byte cap enforced BEFORE PIL decode/RGB across Python, Browser Canvas, and Android Kotlin; **`15/15` PASS** live-ONNX image guardrail red-team audit (`redteam_audit_v1.json`) |
| **Edge Scaling & Spectrum** | `EXP-INTERP-001` (`Linux aarch64` 2-core): `2T` CPU optimal (`325.85 ms` 1T vs `223.84 ms` 2T vs `510.11 ms` 4T); max weight dynamic range `59.27 dB` (det) / `59.57 dB` (rec), effective rank `86.18%` / `82.06%` |

---

## Held-Out Bangla OCR Benchmarks (`EXP-READ-006` vs `Tesseract 5 ben`)

### 1. Five-Split INT8 ONNX Benchmark (`results/telemetry/read_v1.json`)

| Held-Out Split | Items | Shobdo Read FP32 CER (↓) | **Shobdo Read INT8 CER (↓)** | **Shobdo Read INT8 Exact (↑)** | Shobdo Read 1T Latency | `Tesseract 5 ben` CER (↓) | `Tesseract 5 ben` Latency | Error Reduction vs Tesseract |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **UI Screenshots** | 300 | `1.58%` | **`1.58%`** (`0.00%` Δ) | **`76.67%`** | **`17.99 ms/line`** | `16.06%` | `79.35 ms/line` | **10.2x lower CER** (`4.4x` faster) |
| **Printed Multi-Font** | 300 | `1.81%` | **`1.81%`** (`0.00%` Δ) | **`68.33%`** | **`13.12 ms/line`** | `12.46%` | `88.60 ms/line` | **6.9x lower CER** (`6.8x` faster) |
| **Wild Camera Printed** | 200 | `3.31%` | **`3.23%`** (`-0.08%` Δ) | **`54.50%`** | **`13.55 ms/line`** | `17.65%` | `90.35 ms/line` | **`-14.42 pp` CER** (`6.7x` faster) |
| **`bengali-ocr-synthetic` Test** | 400 | `1.99%` | **`2.10%`** (`+0.11%` Δ) | **`88.75%`** | **`5.22 ms/line`** | `50.08%` | `55.62 ms/line` | **23.8x lower CER** (`10.7x` faster) |
| **Real Handwritten `BN-HTRd`** | 321 | `6.88%` | **`6.86%`** (`-0.02%` Δ) | **`7.79%`** | **`23.48 ms/line`** | `60.48%` | `159.37 ms/line` | **`-53.62 pp` CER** (`6.8x` faster) |

### 1b. Live Bangla OCR Visual Gallery (Actual Base64 PNG Crops, `live_showcase_v1.json`)

The SVG gallery below embeds the **actual base64-encoded PNG line crops** fed directly into shipped Read v2.3 ONNX Runtime on 1 CPU thread (`29.2-38.0 ms/line`, `dry_run: false`; full breakdown in **[`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md)**):

<p align="center">
  <img src="charts/v2_live_ocr_gallery.svg" alt="Shobdo Read v2.3 Live Bangla OCR Visual Gallery with Embedded Real PNG Line Strips" width="100%" />
</p>

| Specimen | Stress / Font Profile | Ground Truth (NFC) | Actual Read v2.3 ONNX Output | CER (↓) | Conf (↑) | 1T Latency | `CalibratedRepairGuard` |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| **Crisp UI** (`445x48`) | `HindSiliguri-Regular`, clean UI | শব্দ সম্পূর্ণ অফলাইনে বাংলা পড়তে পারে | শব্দ সম্পূর্ণ অফলাইনে বাংলা পড়তে পারে f | `3.12%` | `0.9266` | `30.80 ms` | `high_confidence_bypass` (`0 ms`) |
| **Multi-Font Print** (`540x48`) | `TiroBangla-Regular`, editorial serif | ঢাকা ও কলকাতার সাহিত্যে বাংলা ভাষার ঐতিহ্য | ঢাকা ও কলকাতার সাহিত্যে বাংলা ভাষার ঐতিহ্য | **`0.00%`** | `0.9405` | `38.00 ms` | `high_confidence_bypass` (`0 ms`) |
| **Wild Camera Aug** (`465x48`) | `eval_stress` margin + skew + shadow + blur + grain | বাংলাদেশের স্বাধীনতা দিবস ছাব্বিশে মার্চ | বাংলাদেশের স্বাধীনতা দিবস ছাব্বিশে মার্চ | **`0.00%`** | `0.9449` | `31.90 ms` | `high_confidence_bypass` (`0 ms`) |
| **Dark Inverted Adversarial Scan** (`426x48`) | `HindSiliguri`, inverted + `0.75x` low contrast | স্বাস্থ্য ও শিক্ষাই জাতির উন্নতির মূল ভিত্তি | স্বাস্থ্য ও শিক্ষাই জাতির উন্নতির মূল ভিত্তি | **`0.00%`** | `0.9714` | `29.22 ms` | `high_confidence_bypass` (`0 ms`) |

### 2. Wave C Live Cross-Modal `Read v2.2 -> Sense v2.0 <fix>` & `EXP-CHAIN-001` Calibration

| Cross-Modal OCR Split (`n=200`, Wave C `conf_threshold=0.92`) | Raw Read v2.2 CER | **Wave C Bypass Rate** | After Naive `<fix>` CER | **Wave C Amortized Latency** | `CalibratedRepairGuard` (`tau=0.60, rho=0.08`) |
| :--- | :---: | ---: | :---: | ---: | :--- |
| **`printed_multifont`** | **`1.76%`** | **`91.0%`** (`182/200`) | `2.82%` | **`76.75 ms/line`** | Wave C **`1.76%`** (`0.00 pp` drift); `EXP-CHAIN-001` **`1.97%`** CER (`-3.80 pp` vs uncond, `99.5%` bypass, `70.9 ms`, `4.83x`, `p=0.001`) |
| **`wild_camera_printed`** | **`3.50%`** | **`83.0%`** (`166/200`) | `4.75%` | **`40.11 ms/line`** | Wave C **`3.50%`** (`0.00 pp` drift, `197/200` bypass, `3/3` over-edits abstained) |
| **`bengali_ocr_synthetic_test`** | **`4.93%`** | **`75.0%`** (`150/200`) | `5.91%` | **`67.90 ms/line`** | Wave C **`4.93%`** (`0.00 pp` drift); `EXP-CHAIN-001` **`4.62%`** CER (`-5.23 pp` vs uncond, `92.5%` bypass, `31.3 ms`, `4.12x`, `p=0.001`) |

*Honest Gate Finding:* On printed text, Read v2.2's Wave C confidence calibration bypasses **`91.0%` (`182/200`)** of lines at **`76.75 ms/line`** amortized latency (`1.76%` raw CER, `4.99%` WER; **`83.0%`** bypass on wild camera at `3.50%` raw CER). Under `EXP-CHAIN-001` (`results/telemetry/chain_calibration_v1.json`), pairing Read v2.2 with **`CalibratedRepairGuard.for_ocr(conf_threshold=0.60, max_edit_ratio=0.08)`** holds printed CER at **`1.97%`** (`99.5%` bypass, `70.9 ms`, `4.83x` faster) while recovering **`-3.80 pp`** CER on printed and **`-5.23 pp`** on synthetic splits (`p = 0.001`) and still forcing Sense repair on malformed Bengali NFC strings (e.g., leading `ি` or double hasanta) even at `conf = 0.99`.

<p align="center">
  <img src="charts/architecture_overview.svg" alt="Shobdo 4-Modality Edge Architecture Overview including Shobdo Read OCR" width="96%" />
</p>

---

## Training Data & Clean-Room Provenance

All fonts and OCR datasets are registered in [`data/provenance_registry.json`](../data/provenance_registry.json) (`OFL-1.1` and `CC-BY-4.0` only; zero non-commercial or share-alike corpora).

| Source | License | Role & Strict Alignment Filtering | Verified Counts |
| :--- | :---: | :--- | :--- |
| **11 Verified SIL OFL 1.1 Bengali Fonts** | `OFL-1.1` | HarfBuzz/RAQM complex-script shaping (`HindSiliguri-Regular/SemiBold`, `TiroBangla`, `Mina`, `Galada`, `Atma`, `NotoSansBengali`, `NotoSerifBengali`, `AnekBangla`, `BalooDa2`, `Alkatra`) | Clean UI (`18%/15%`) + augmented multi-font print (`42%/35%`) |
| `rifathridoy/bengali-ocr-synthetic` | `CC-BY-4.0` | Real-world synthetic Bangla line crops | `15,273` train / `200` val / `400` test |
| `Reza2kn/bangla-ocr-double-benchmark` (`BN-HTRd`) + Mendeley `BN-HTR_Dataset` | `CC-BY-4.0` | Real handwritten Bengali pages (`mendeley_bn_htrd_v4_gt_boxed` DOI `10.17632/743k6dm543.4` GT boxes + `filter_aligned_htrd_pages` eval) + `2x` `U+09CD` conjunct oversampling | **`12,346` de-leaked Mendeley GT lines -> `22,634` train lines** (`0` leakage vs Reza2kn holdout) + `775` val / `321` test |
| `Reza2kn/bangla-ocr-double-benchmark` (`Bongabdo`) | `CC-BY-4.0` | Audited under identical valley filter | Rejected `1,200/1,200` pages (`1,178` invalid GT line count) -> **zero noisy labels ingested** |

---

## Failure Modes, AutoResearch Trajectory & Known Limits

| Exp ID | Track | GPU / Budget | Primary Metric (`Printed CER ↓`) | Handwritten `BN-HTRd` | ONNX MB | Decision | Honest Finding & Lesson |
| :--- | :---: | :--- | ---: | ---: | ---: | :---: | :--- |
| `EXP-READ-001` | `read` | Tesla T4 (`1,835.3 s`) | `2.56%` | n/a | `6.19 MB` | `KEEP` | Wave A Read v1.0 baseline (`DBNet-Lite` IoU `0.9126` + `SVTR-LCNet` `num_global=2`, `0` SGM nodes, UI `1.74%`, SynTest `4.28%`). |
| `EXP-READ-002` | `read` | Tesla T4 (`2,000.6 s`) | `2.80%` | `61.52%` | `7.01 MB` | **`DISCARD`** | Adding a 3rd `_GlobalBlock` (`7.01 MB`) + loosely filtered `3,209` `BN-HTRd` lines beat Tesseract on handwriting (`61.52%` vs `73.15%`), but misaligned handwritten labels regressed printed CER (`2.56% -> 2.80%`) under 6.5k steps; discarded. |
| `EXP-READ-003` | `read` | Tesla T4 (`2,621.0 s`) | `2.14%` | **`19.27%`** | `6.19 MB` | `KEEP` | Kept lean `num_global=2` (`6.19 MB`), enforced **exact-valley-match `BN-HTRd` filtering** (`598` noisy pages rejected), and trained an `11k`-step 2-stage curriculum (`2.14%` Print, `1.70%` UI, `3.67%` SynTest, **`19.27%` `BN-HTRd`**). |
| `EXP-READ-004` | `read` | Tesla T4 (`3,217.4 s`) | `2.02%` | `19.89%` | `6.19 MB` | `KEEP` | Added **Wild-Document Camera Augmentation** (affine skew, uneven directional shadows, Gaussian defocus, paper grain, stroke jitter) + 3-stage cosine warm-restart (`11,718` steps) inside `6.19 MB` (Read v2.1 predecessor): Printed `2.02%` (`+0.01%` INT8 drift), `154.59 ms`/page, Wild Camera `7.33%` vs Tesseract `21.02%`. |
| `EXP-READ-005` | `read` | NVIDIA L4 (`4,492.8 s`) | `1.87%` | `16.02%` | `6.19 MB` | `KEEP` | **Read v2.2 Conjunct Frontier:** Lean `num_global=2` (`6.19 MB`, `0` SGM, `0 ConvInteger`), `2x` `U+09CD` conjunct oversampling (`3,414 -> 6,178` lines) + JPEG/perspective camera aug + `22,000`-step curriculum + Tail SWA (`k=6`): `1.87%` Printed, `1.57%` UI, `3.47%` SynTest, `3.96%` Wild Camera, `16.02%` `BN-HTRd` at `131.10 ms`/page. |
| `EXP-READ-006` | `read` | Tesla T4 (`9,433.3 s`) | **`1.81%`** | **`6.86%`** | **`7.01 MB`** | **`KEEP` (Frontier)** | **Read v2.3 Full Mendeley + 3-GlobalBlock Frontier:** `3` `_GlobalBlock`s (`5.50 MB` rec / `7.01 MB` total, `0` SGM, `0 ConvInteger`), `max_w=640` (`T=160`), `12,346` de-leaked `CC-BY-4.0` Mendeley GT lines (`22,634` after `2x` conjunct boost), handwriting elastic/ink/cutout aug, uncapped `syn_train=27,007` + BanglaPR/BanglaGEC prose, view-consistency KL (`0.05`), and Stage-3 EMA: **`1.81%`** Printed (`0.00%` drift), **`1.58%`** UI, **`2.10%`** SynTest (`-1.37 pp`), **`3.23%`** Wild Camera (`-0.73 pp`), and **`6.86%`** `BN-HTRd` (`-9.16 pp`) at **`162.77 ms`/10-line page**. |

**Known Operational Limits:**
1. **Complex Multi-Column Layouts & Extreme Perspective Skew:** `DBNet-Lite`'s horizontal row-band projection works best on single-column pages, UI screenshots, receipts, and cleanly framed documents; rotated or multi-column newspaper spreads should be pre-deskewed/cropped per column.
2. **Dense Cursive Handwriting & Rare Conjuncts:** While Read v2.3's **`6.86%`** CER on real `BN-HTRd` (`321` held-out lines) outperforms live `Tesseract 5 ben` (`60.48%`) by **`-53.62 pp`** (improving **`-9.16 pp`** over Read v2.2's `16.02%`), exact whole-line match on unconstrained cursive handwriting (`7.79%`) remains harder than printed text, with visually similar juktakkhors accounting for remaining errors.
3. **Hard Input Caps:** Images above `16 MP` or `10 MB` fail closed by design to prevent browser/mobile OOM crashes.

---

## Edge Deployment Snippets (Python, Browser JS/WASM, Android Kotlin)

### Python (`shobdo` SDK & Offline OCR-to-Speech Pipeline)
```python
from shobdo import ReadONNX, SenseONNX, ShobdoPipeline, VoiceONNX

read = ReadONNX("web/models", threads=1, conf_threshold=0.92)
lines = read.read_image("page.png")
for item in lines:
    print(f"{item['conf']:.2f} | {item['text']}")

# Optional offline OCR -> CalibratedRepairGuard + Sense <fix> -> Voice v2 narration
pipe = ShobdoPipeline(
    voice=VoiceONNX("web/models/shobdo-voice-v2-lite-int8.onnx"),
    sense=SenseONNX("web/models"),
    read=read,
)
```
```bash
# Verify shobdo-read-{det,rec}-int8.onnx (SHA-256, 7.01 MB, 0 ConvInteger, 0 SGM) & CalibratedRepairGuard.for_ocr
shobdo doctor
shobdo read page.png
```

*Real embedded PNG crop gallery & live telemetry: [`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md) | Research Atlas: [`docs/RESEARCH_ATLAS.md`](RESEARCH_ATLAS.md).*

### Browser WebAssembly (`onnxruntime-web`, Worker-Safe)
```javascript
import { ReadONNXEngine } from "./web/src/onnx_read.js";

const detSess = await ort.InferenceSession.create(detBuf, { executionProviders: ["wasm"] });
const recSess = await ort.InferenceSession.create(recBuf, { executionProviders: ["wasm"] });
const meta = await (await fetch("./web/models/shobdo-read-meta.json")).json();
const read = new ReadONNXEngine(ort, detSess, recSess, { meta, confThreshold: 0.92 });

const lines = await read.recognizeDocument(rgbUint8, width, height, fileByteSize);
```

### Android / Kotlin (`onnxruntime-android`)
```kotlin
import dev.shobdo.ReadEngine
import java.io.File

ReadEngine(
    detFile = File(modelsDir, "shobdo-read-det-int8.onnx"),
    recFile = File(modelsDir, "shobdo-read-rec-int8.onnx"),
    symbols = readMetaSymbols,
    threads = 2,
).use { engine ->
    val probMap = engine.detectTextMap(chwPage512, height = 512, width = 512)
    val line = engine.recognizeLine(chwLine48, width = lineW, height = 48)
    val needsRepair = ReadEngine.shouldRouteToSenseFix(line.text, line.confidence)
}
```

---

## Ethical & Document-Privacy Considerations

- **100% Offline Sensitive-Document OCR:** National ID cards, medical prescriptions, bank receipts, and personal handwritten notes can be digitized in `7.01 MB` strictly on-device with zero cloud image uploads.
- **Bengali Script Fidelity & Accessibility:** Anisotropic unclipping (`y=1.9`) specifically protects Bengali top *matra* strokes and lower *kar* vowel signs (`ু`, `ূ`, `ৃ`), pairing directly with Shobdo Voice Lite (`16.14 MB` combined) for offline blind/low-vision Bangla document narration.

---

## Artifact Manifest & SHA-256 Verification (`v1.0.0`, `EXP-READ-006`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-read-det-int8.onnx` | `1,505,779` B (`1.51 MB`) | `62b66c7526c632538c66fff6af61fb3c0a976dba0bb7e0781b16b6eecdba5e43` |
| `shobdo-read-rec-int8.onnx` | `5,501,353` B (`5.50 MB`) | `46a7440f0abb2ee1fdeaa9fda6ff9b6a999b8f555ea4b2cd1ae729a532cf9387` |
| `shobdo-read-meta.json` | `2,256` B | `73bf94d4f51cf7860fa87d55cc5b1637661015ad07f60dff8c34635310dbb7b7` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Fonts & Corpora ([`data/provenance_registry.json`](../data/provenance_registry.json)):** 11 SIL OFL 1.1 Bengali Google Fonts, `rifathridoy/bengali-ocr-synthetic` (CC-BY-4.0), and `Reza2kn/bangla-ocr-double-benchmark` (CC-BY-4.0).
