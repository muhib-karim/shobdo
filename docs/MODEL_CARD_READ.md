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

# Model Card for Shobdo Read (`v2.1` `EXP-READ-004`: `DBNet-Lite` + `SVTR-LCNet`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_INT8_Bundle-6.19_MB_(1.51%2B4.69_MB)-1D4ED8?style=flat-square" alt="6.19 MB INT8 Bundle" />
  <img src="https://img.shields.io/badge/ConvInteger_%2F_SGM-0_%2F_0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger / 0 SGM" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/CER-2.02%25_Print_%7C_7.33%25_Wild_Cam_%7C_19.89%25_HTR-C81D25?style=flat-square" alt="2.02% Print / 7.33% Wild Camera / 19.89% Handwritten CER" />
  <img src="https://img.shields.io/badge/vs_Tesseract_5_ben-2.9x--12.1x_Lower_Error-9A5B13?style=flat-square" alt="2.9x-12.1x Lower Error vs Tesseract" />
</p>

**Shobdo Read v2.1 (`EXP-READ-004`)** is a clean-room **Apache-2.0** offline Bangla printed, UI, wild-camera, synthetic, and real handwritten optical character recognition (OCR) pipeline fitting in **`6.19 MB` total INT8 ONNX** (`1.51 MB` detector + `4.69 MB` recognizer) with zero `ConvInteger` operators, zero SGM inference nodes, `+0.01%` FP32->INT8 printed CER drift, and `154.59 ms` 1-thread CPU latency per 10-line page. Every metric below matches committed telemetry verbatim ([`results/telemetry/read_v1.json`](../results/telemetry/read_v1.json), [`results/telemetry/live_showcase_v1.json`](../results/telemetry/live_showcase_v1.json), [`results/telemetry/chain_calibration_v1.json`](../results/telemetry/chain_calibration_v1.json), [`results/telemetry/interp_deep_v1.json`](../results/telemetry/interp_deep_v1.json), [`results/telemetry/redteam_audit_v1.json`](../results/telemetry/redteam_audit_v1.json), and [`results/telemetry/wave_c_release_eval.json`](../results/telemetry/wave_c_release_eval.json)). For embedded real PNG line crops and end-to-end showcase telemetry, see **[Live Outputs Showcase](SHOWCASE_OUTPUTS.md)**.

<p align="center">
  <img src="charts/v2_read_footprint.svg" alt="Shobdo Read v2.1 Bangla OCR INT8 CER vs Tesseract 5 ben across UI, Multi-Font Print, Wild Camera, Synthetic, and Handwritten BN-HTRd" width="96%" />
</p>

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["Input Page Image<br/>(Fail-Closed <=16 MP / <=10 MB Cap)"] --> B["DBNet-Lite Detector (512x512)<br/>shobdo-read-det-int8.onnx (1.51 MB, 44.99 ms)<br/>val_mask_iou = 0.9126"]
    B --> C["Anisotropic Matra-Safe Unclipping<br/>(x=1.4, y=1.9) + H=48 Bilinear RGB<br/>(Py<->JS Canvas Parity <= 1e-4)"]
    C --> D["SVTR-LCNet Recognizer (2 _GlobalBlocks)<br/>shobdo-read-rec-int8.onnx (4.69 MB)<br/>0 SGM Nodes, 0 ConvInteger"]
    D --> E["Greedy CTC + Line Confidence<br/>(188 Canonical NFC Bangla Symbols)"]
    E --> F{"NFC Valid AND<br/>CalibratedRepairGuard?"}
    F -->|Yes: 92.0% Wave C / 99.5% Guard Bypass| G["Reading-Order Output"]
    F -->|No: Guarded Repair| H["Shobdo Sense <fix>"] --> G
```

### Verified Architecture & Quantization Contract (`EXP-READ-004`, Tesla T4)

| Property | Measured Value (`results/telemetry/read_v1.json`) |
| :--- | :--- |
| **Text Detector** | `DBNet-Lite` (`375,313` params, `512x512` input, anisotropic matra-safe unclipping `x=1.4, y=1.9`, held-out `val_mask_iou = 0.9126`, `105` ONNX ops) |
| **Line Recognizer** | `SVTR-LCNet` (`2,712,108` training params: `d_model=256`, `heads=4`, lean `num_global_blocks=2` + learned-query cross-attention GTC/SGM auxiliary head stripped at export -> **`0` SGM nodes**, **`0 ConvInteger`**, `341` ONNX ops) |
| **Vocabulary** | `188` canonical logical NFC Unicode symbols (`<blank>` + 187 Sense v1 chars; matra/kar/juktakkhor and composed nuktas preserved) |
| **Line Preprocessor** | Exact `H=48` aspect-preserving bilinear RGB resize (`max_w=480`/`640`) + `[-1, 1]` CHW normalization (Py<->JS Canvas parity `<= 1e-4`, locked in `tests/fixtures/read_canvas_golden.bin`) |
| **INT8 ONNX Bundle Size** | **`6.19 MB` total** (`det: 1,505,779 B` / `1.51 MB` + `rec: 4,688,968 B` / `4.69 MB`, strictly `<= 12 MB` and `< 30 MB`/file) |
| **Quantization Drift** | **`+0.01%` Printed CER delta** (`2.01%` FP32 vs `2.02%` INT8; `+0.03%` on SynTest; `+0.07%` on UI; `+0.05%` on `BN-HTRd`; `+0.10%` on Wild Camera) |
| **1-Thread CPU Latency** | **`44.99 ms`** (`512x512` det) + **`109.60 ms`** (`10` printed lines @ `10.96 ms/line`) = **`154.59 ms` / 10-line page** (`-9.82 ms` faster than v2.0) |
| **Training Curriculum** | `11,718` steps (`3,217.4 s` T4): 3-stage cosine warm-restart (`7.5k` clean -> `3.5k` 70/30 wild-camera + exact-valley `BN-HTRd` -> low-LR joint polish, CTC+SGM `36.8993 -> 0.2626`) |
| **Safety Limits & Red-Team** | Fail-closed `16 MP` pixel cap and `10 MB` byte cap enforced BEFORE PIL decode/RGB across Python, Browser Canvas, and Android Kotlin; **`15/15` PASS** live-ONNX image guardrail red-team audit (`redteam_audit_v1.json`) |
| **Edge Scaling & Spectrum** | `EXP-INTERP-001`: `1T` CPU optimal (`177.83 ms` 1T vs `262.61 ms` 2T vs `820.03 ms` 4T); max weight dynamic range `59.3 dB` (det) / `57.5 dB` (rec), effective rank `76.8%` / `81.8%` |

---

## Held-Out Bangla OCR Benchmarks (`EXP-READ-004` vs `Tesseract 5 ben`)

### 1. Five-Split INT8 ONNX Benchmark (`results/telemetry/read_v1.json`)

| Held-Out Split | Items | Shobdo Read FP32 CER (↓) | **Shobdo Read INT8 CER (↓)** | **Shobdo Read INT8 Exact (↑)** | Shobdo Read 1T Latency | `Tesseract 5 ben` CER (↓) | `Tesseract 5 ben` Latency | Error Reduction vs Tesseract |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **UI Screenshots** | 300 | `1.68%` | **`1.75%`** | **`71.33%`** | **`11.72 ms/line`** | `16.20%` | `84.49 ms/line` | **9.3x lower CER** (`7.2x` faster) |
| **Printed Multi-Font** | 300 | `2.01%` | **`2.02%`** (`+0.01%` Δ) | **`68.67%`** | **`10.96 ms/line`** | `12.85%` | `93.16 ms/line` | **6.4x lower CER** (`8.5x` faster) |
| **Wild Camera Printed** | 200 | `7.23%` | **`7.33%`** (`+0.10%` Δ) | **`36.00%`** | **`11.26 ms/line`** | `21.02%` | `95.32 ms/line` | **`-13.69 pp` CER** (`8.5x` faster) |
| **`bengali-ocr-synthetic` Test** | 400 | `4.11%` | **`4.14%`** (`+0.03%` Δ) | **`78.25%`** | **`4.89 ms/line`** | `50.08%` | `53.46 ms/line` | **12.1x lower CER** (`10.9x` faster) |
| **Real Handwritten `BN-HTRd`** | 221 | `19.84%` | **`19.89%`** | `0.00%` | **`14.97 ms/line`** | `60.48%` | `166.41 ms/line` | **`-40.59 pp` CER** (`11.1x` faster) |

### 1b. Live Bangla OCR Visual Gallery (Actual Base64 PNG Crops, `live_showcase_v1.json`)

The SVG gallery below embeds the **actual base64-encoded PNG line crops** fed directly into shipped Read v2.1 ONNX Runtime on 1 CPU thread (`12.1-15.6 ms/line`, `dry_run: false`; full breakdown in **[`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md#2-live-read-v21-ocr-visual-gallery-619-mb-int8)**):

<p align="center">
  <img src="charts/v2_live_ocr_gallery.svg" alt="Shobdo Read v2.1 Live Bangla OCR Visual Gallery with Embedded Real PNG Line Strips" width="100%" />
</p>

| Specimen | Stress / Font Profile | Ground Truth (NFC) | Actual Read v2.1 ONNX Output | CER (↓) | Conf (↑) | 1T Latency | `CalibratedRepairGuard` |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| **Crisp UI** (`445x48`) | `HindSiliguri-Regular`, clean UI | শব্দ সম্পূর্ণ অফলাইনে বাংলা পড়তে পারে | শব্দ সম্পূর্ণ অফলাইনে বাংলা পড়তে পারে | **`0.00%`** | `0.9633` | `12.59 ms` | `high_confidence_bypass` (`0 ms`) |
| **Multi-Font Print** (`540x48`) | `TiroBangla-Regular`, editorial serif | ঢাকা ও কলকাতার সাহিত্যে বাংলা ভাষার ঐতিহ্য | ঢাকা ও কলকাতার সাহিত্যে বাংলা ভাষার এতিহ্য | **`2.78%`** | `0.9516` | `15.62 ms` | `high_confidence_bypass` (`0 ms`) |
| **Wild Camera Aug** (`457x48`) | Skew + shadow + defocus + grain + stroke | বাংলাদেশের স্বাধীনতা দিবস ছাব্বিশে মার্চ | বাংলাদেশের স্বাধীনতা দিবস ছাব্বিশে মা্চ | **`2.78%`** | `0.9353` | `12.79 ms` | `high_confidence_bypass` (`0 ms`) |
| **Dark Inverted Adversarial Scan** (`426x48`) | `HindSiliguri`, inverted + `0.75x` low contrast | স্বাস্থ্য ও শিক্ষাই জাতির উন্নতির মূল ভিত্তি | স্বাস্থ্য ও শিক্ষাই জাতির উন্নতির মূল ভিত্তি | **`0.00%`** | `0.9856` | `12.07 ms` | `high_confidence_bypass` (`0 ms`) |

### 2. Wave C Live Cross-Modal `Read v2.1 -> Sense v2.0 <fix>` & `EXP-CHAIN-001` Calibration

| Cross-Modal OCR Split (`n=200`, Wave C `conf_threshold=0.92`) | Raw Read v2.1 CER | **Wave C Bypass Rate** | After Naive `<fix>` CER | **Wave C Amortized Latency** | `CalibratedRepairGuard` (`tau=0.60, rho=0.08`) |
| :--- | :---: | ---: | :---: | ---: | :--- |
| **`printed_multifont`** | **`2.16%`** | **`92.0%`** (`184/200`) | `3.03%` | **`54.11 ms/line`** | **`2.11%`** CER (`-4.07 pp` vs uncond, `99.5%` bypass, `39.1 ms`, `5.24x`, `p=0.001`) |
| **`bengali_ocr_synthetic_test`** | **`5.05%`** | **`76.0%`** (`152/200`) | `6.47%` | **`66.38 ms/line`** | **`4.37%`** CER (`-5.05 pp` vs uncond, `100.0%` bypass, `17.1 ms`, `6.62x`, `p=0.001`) |

*Honest Gate Finding:* On printed text, Read v2.1's Wave C confidence calibration bypasses **`92.0%` (`184/200`)** of lines at **`54.11 ms/line`** amortized latency (`2.16%` raw CER, `6.72%` WER). Under `EXP-CHAIN-001` (`results/telemetry/chain_calibration_v1.json`), pairing Read v2.1 with **`CalibratedRepairGuard.for_ocr(conf_threshold=0.60, max_edit_ratio=0.08)`** cuts amortized latency further to **`39.1 ms/line`** (`99.5%` bypass) while recovering **`-4.07 pp`** CER on printed and **`-5.05 pp`** on synthetic splits (`p = 0.001`) and still forcing Sense repair on malformed Bengali NFC strings (e.g., leading `ি` or double hasanta) even at `conf = 0.99`.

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
| `Reza2kn/bangla-ocr-double-benchmark` (`BN-HTRd`) | `CC-BY-4.0` | Real handwritten Bengali pages filtered via **`filter_aligned_htrd_pages` (exact valley match, `max_band_delta=0`, `max_height_cv=0.35`)** | Kept **`176/774` pages (`22.74%`) = `3,208` exact-aligned lines** (`2,428` train / `559` val / `221` test); rejected `598` misaligned pages (`509` band mismatch + `89` inconsistent row heights) |
| `Reza2kn/bangla-ocr-double-benchmark` (`Bongabdo`) | `CC-BY-4.0` | Audited under identical valley filter | Rejected `1,200/1,200` pages (`1,178` invalid GT line count) -> **zero noisy labels ingested** |

---

## Failure Modes, AutoResearch Trajectory & Known Limits

| Exp ID | Track | GPU / Budget | Primary Metric (`Printed CER ↓`) | Handwritten `BN-HTRd` | ONNX MB | Decision | Honest Finding & Lesson |
| :--- | :---: | :--- | ---: | ---: | ---: | :---: | :--- |
| `EXP-READ-001` | `read` | Tesla T4 (`1,835.3 s`) | `2.56%` | n/a | `6.19 MB` | `KEEP` | Wave A Read v1.0 baseline (`DBNet-Lite` IoU `0.9126` + `SVTR-LCNet` `num_global=2`, `0` SGM nodes, UI `1.74%`, SynTest `4.28%`). |
| `EXP-READ-002` | `read` | Tesla T4 (`2,000.6 s`) | `2.80%` | `61.52%` | `7.01 MB` | **`DISCARD`** | Adding a 3rd `_GlobalBlock` (`7.01 MB`) + loosely filtered `3,209` `BN-HTRd` lines beat Tesseract on handwriting (`61.52%` vs `73.15%`), but misaligned handwritten labels regressed printed CER (`2.56% -> 2.80%`) under 6.5k steps; discarded. |
| `EXP-READ-003` | `read` | Tesla T4 (`2,621.0 s`) | `2.14%` | **`19.27%`** | `6.19 MB` | `KEEP` | Kept lean `num_global=2` (`6.19 MB`), enforced **exact-valley-match `BN-HTRd` filtering** (`598` noisy pages rejected), and trained an `11k`-step 2-stage curriculum (`2.14%` Print, `1.70%` UI, `3.67%` SynTest, **`19.27%` `BN-HTRd`**). |
| `EXP-READ-004` | `read` | Tesla T4 (`3,217.4 s`) | **`2.02%`** | `19.89%` | **`6.19 MB`** | **`KEEP` (Frontier)** | Added **Wild-Document Camera Augmentation** (affine skew, uneven directional shadows, Gaussian defocus, paper grain, stroke jitter) + 3-stage cosine warm-restart (`11,718` steps) inside `6.19 MB`: set new Printed CER record (**`2.02%`**, `+0.01%` INT8 drift), cut page latency to **`154.59 ms`**, and beat Tesseract on Wild Camera by **`-13.69 pp`** (`7.33%` vs `21.02%`). |

**Known Operational Limits:**
1. **Complex Multi-Column Layouts & Extreme Perspective Skew:** `DBNet-Lite`'s horizontal row-band projection works best on single-column pages, UI screenshots, receipts, and cleanly framed documents; rotated or multi-column newspaper spreads should be pre-deskewed/cropped per column.
2. **Dense Cursive Handwriting & Rare Conjuncts:** While Read v2.1's `19.89%` CER on real `BN-HTRd` outperforms live `Tesseract 5 ben` (`60.48%`) by `-40.59 pp` (`EXP-READ-003` achieved `19.27%` / `0.90%` exact prior to adding wild-camera robustness), exact whole-line match on unconstrained handwriting remains `0.00%`, with visually similar juktakkhors (e.g., `ত্ম` vs `হ্ম`) accounting for remaining errors.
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
# Verify shobdo-read-{det,rec}-int8.onnx (SHA-256, 6.19 MB, 0 ConvInteger, 0 SGM) & CalibratedRepairGuard.for_ocr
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

- **100% Offline Sensitive-Document OCR:** National ID cards, medical prescriptions, bank receipts, and personal handwritten notes can be digitized in `6.19 MB` strictly on-device with zero cloud image uploads.
- **Bengali Script Fidelity & Accessibility:** Anisotropic unclipping (`y=1.9`) specifically protects Bengali top *matra* strokes and lower *kar* vowel signs (`ু`, `ূ`, `ৃ`), pairing directly with Shobdo Voice Lite (`15.32 MB` combined) for offline blind/low-vision Bangla document narration.

---

## Artifact Manifest & SHA-256 Verification (`v1.0.0`, `EXP-READ-004`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-read-det-int8.onnx` | `1,505,779` B (`1.51 MB`) | `62b66c7526c632538c66fff6af61fb3c0a976dba0bb7e0781b16b6eecdba5e43` |
| `shobdo-read-rec-int8.onnx` | `4,688,968` B (`4.69 MB`) | `25ff545e23956b6f8e22896f2af8a742ffa8938afc20185f2874dad1df806c6e` |
| `shobdo-read-meta.json` | `2,181` B | `da6ad4f781a045845b3c351cbd6dfd7ec5c3a6d5387e1846b841b4b15d7be40d` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Fonts & Corpora ([`data/provenance_registry.json`](../data/provenance_registry.json)):** 11 SIL OFL 1.1 Bengali Google Fonts, `rifathridoy/bengali-ocr-synthetic` (CC-BY-4.0), and `Reza2kn/bangla-ocr-double-benchmark` (CC-BY-4.0).
