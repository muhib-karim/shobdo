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
- onnx
- int8
- edge-ai
metrics:
- cer
- wer
---

# Model Card for Shobdo Read (`DBNet-Lite` + `SVTR-LCNet`)

Shobdo Read is a clean-room **Apache-2.0** offline Bangla printed and scene optical character recognition (OCR) pipeline designed for `<= 12 MB` total INT8 edge deployment, paired with optional confidence-gated `Shobdo Sense <fix>` post-correction. Every figure below matches committed telemetry verbatim ([`results/telemetry/read_v1.json`](../results/telemetry/read_v1.json)).

## Model Architecture & Verified Telemetry (`v1.0.0`, Tesla T4)

| Property | Value (Measured) |
| :--- | :--- |
| **Text Detector** | `DBNet-Lite` (`375,313` params, `512x512` input, anisotropic unclipping `x=1.4, y=1.9`, held-out `val_mask_iou = 0.9126`) |
| **Line Recognizer** | `SVTR-LCNet` (`2,488,620` params during training with auxiliary SGM head; **0 SGM nodes** and **0 `ConvInteger`** in exported inference graph) |
| **Vocabulary** | `188` canonical logical NFC Unicode symbols (`<blank>` + 187 Sense v1 chars) |
| **Line Preprocessor** | Exact `H=48` aspect-preserving bilinear RGB resize + `[-1, 1]` CHW normalization (Py<->JS Canvas parity `<= 1e-4`) |
| **INT8 ONNX Bundle Size** | **`6.19 MB` total** (`det: 1,505,779 B` / `1.51 MB` + `rec: 4,688,971 B` / `4.69 MB`, strictly `<= 12 MB`) |
| **1-Thread CPU Latency** | **`41.32 ms`** (`512x512` det) + **`100.50 ms`** (10 printed lines, `10.05 ms/line`) = **`141.82 ms` per 10-line page** |
| **Training Convergence** | Detector BCE `1.4541 -> 0.1203` (900 steps), Recognizer CTC+SGM `47.2602 -> 0.1377` (6,500 steps, best val CER `2.31%`) |
| **License** | Apache-2.0 |

## Held-Out Bangla OCR Benchmarks (Exported INT8 ONNX vs `Tesseract 5 ben`)

| Held-Out Split | Shobdo Read FP32 CER (↓) | Shobdo Read INT8 CER (↓) | Shobdo Read INT8 Exact (↑) | Shobdo Read 1T Latency | `Tesseract 5 ben` CER (↓) | `Tesseract 5 ben` Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **UI Screenshots (`n=300`)** | `1.74%` | **`1.74%`** | `71.67%` | `14.04 ms/line` | `16.39%` | `76.85 ms/line` |
| **Printed Multi-Font (`n=300`)** | `2.54%` | **`2.56%`** (`+0.02%` Δ) | `66.33%` | `10.05 ms/line` | `13.45%` | `84.22 ms/line` |
| **`bengali-ocr-synthetic` Test (`n=400`)** | `4.20%` | **`4.28%`** | `76.75%` | `4.36 ms/line` | `50.08%` | `54.17 ms/line` |

## Training Data & Governance
- Trained on **16 verified SIL OFL 1.1 Bengali fonts** rendered via HarfBuzz/RAQM (`HindSiliguri`, `TiroBangla`, `Mina`, `Galada`, `Atma`, `NotoSansBengali`, `NotoSerifBengali`, `AnekBangla`, `BalooDa2`, `Alkatra`, `Lohit-Bengali`) plus `rifathridoy/bengali-ocr-synthetic` (`CC-BY-4.0`, 16,000 train / 600 test), all registered in [`data/provenance_registry.json`](../data/provenance_registry.json).
- Image inputs enforce fail-closed `16 MP` and `10 MB` safety limits across both Python and browser Canvas runtimes.
- **Status:** Trained, exported (`6.19 MB` universal INT8 ONNX), SHA-256 verified in `web/models/manifest.v2.json` and `shobdo/registry.v2.json`, and shipped in `v1.0.0`.
