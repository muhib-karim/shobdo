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
datasets:
- rifathridoy/bengali-ocr-synthetic
- Reza2kn/bangla-ocr-double-benchmark
metrics:
- cer
- wer
---

# Model Card for Shobdo Read (`DBNet-Lite` + `SVTR-LCNet`)

Shobdo Read is a clean-room **Apache-2.0** offline Bangla printed and scene optical character recognition (OCR) pipeline designed for `<= 12 MB` total INT8 edge deployment, paired with optional confidence-gated `Shobdo Sense <fix>` post-correction. Every figure below matches committed telemetry verbatim ([`results/telemetry/read_v1.json`](../results/telemetry/read_v1.json)).

## Model Architecture & Verified Telemetry (`EXP-READ-003` v2.0 AutoResearch, Tesla T4)

| Property | Value (Measured) |
| :--- | :--- |
| **Text Detector** | `DBNet-Lite` (`375,313` params, `512x512` input, anisotropic unclipping `x=1.4, y=1.9`, held-out `val_mask_iou = 0.9126`) |
| **Line Recognizer** | `SVTR-LCNet` (`2,712,108` params during training with 2 `_GlobalBlock`s + learned-query cross-attention GTC/SGM head; **0 SGM nodes** and **0 `ConvInteger`** in exported inference graph) |
| **Vocabulary** | `188` canonical logical NFC Unicode symbols (`<blank>` + 187 Sense v1 chars) |
| **Line Preprocessor** | Exact `H=48` aspect-preserving bilinear RGB resize + `[-1, 1]` CHW normalization (Py<->JS Canvas parity `<= 1e-4`) |
| **INT8 ONNX Bundle Size** | **`6.19 MB` total** (`det: 1,505,779 B` / `1.51 MB` + `rec: 4,688,970 B` / `4.69 MB`, strictly `<= 12 MB`) |
| **1-Thread CPU Latency** | **`33.41 ms`** (`512x512` det) + **`131.00 ms`** (10 printed lines, `13.10 ms/line`) = **`164.41 ms` per 10-line page** |
| **Training Curriculum (`11,000` steps)** | Stage 1 (`8,500` steps clean printed/UI/synthetic, best val `2.34%`) -> Stage 2 (`2,500` steps 80/20 replay w/ `3,208` exact-valley-filtered real `BN-HTRd` handwritten lines + printed-guarded Tail SWA k=4, CTC+SGM `36.1132 -> 0.3460`) |
| **License** | Apache-2.0 |

## Held-Out Bangla OCR Benchmarks (Exported INT8 ONNX vs `Tesseract 5 ben`)

| Held-Out Split | Shobdo Read FP32 CER (↓) | Shobdo Read INT8 CER (↓) | Shobdo Read INT8 Exact (↑) | Shobdo Read 1T Latency | `Tesseract 5 ben` CER (↓) | `Tesseract 5 ben` Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **UI Screenshots (`n=300`)** | `1.67%` | **`1.70%`** | **`73.00%`** | `10.89 ms/line` | `16.39%` | `76.85 ms/line` |
| **Printed Multi-Font (`n=300`)** | `2.14%` | **`2.14%`** (`0.00%` Δ) | **`69.33%`** | `13.10 ms/line` | `13.45%` | `84.22 ms/line` |
| **`bengali-ocr-synthetic` Test (`n=400`)** | `3.72%` | **`3.67%`** (`-0.05%` Δ) | **`80.50%`** | `4.49 ms/line` | `50.08%` | `54.17 ms/line` |
| **Real Handwritten `BN-HTRd` (`n=221` exact-aligned)** | `19.10%` | **`19.27%`** | `0.90%` | `14.87 ms/line` | `73.15%` | `159.76 ms/line` |

## Artifact Manifest & SHA-256 Verification (`v1.0.0`, `EXP-READ-003`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-read-det-int8.onnx` | `1,505,779` B (`1.51 MB`) | `62b66c7526c632538c66fff6af61fb3c0a976dba0bb7e0781b16b6eecdba5e43` |
| `shobdo-read-rec-int8.onnx` | `4,688,970` B (`4.69 MB`) | `cfacd7610e1b729f6f3add0cf1266a1de1c8b3fed2a6316ee424dfeea8cea2aa` |
| `shobdo-read-meta.json` | `2,181` B | `62aa6636760f78bd51312bd21287c52377c2c3735edbac72451d4a680b1d09ca` |

## How to Get Started

```python
from shobdo import ReadONNX, SenseONNX, ShobdoPipeline, VoiceONNX

read = ReadONNX("web/models", threads=1)
lines = read.read_image("page.png")
print([(item["text"], item["conf"]) for item in lines])

# Optional offline OCR -> Confidence-Gated Sense <fix> -> Voice narration
pipe = ShobdoPipeline(
    voice=VoiceONNX("web/models/shobdo-voice-v2-lite-int8.onnx"),
    sense=SenseONNX("web/models"),
    read=read,
)
```

## Training Data & Governance
- Trained on **verified SIL OFL 1.1 Bengali fonts** rendered via HarfBuzz/RAQM (`HindSiliguri`, `TiroBangla`, `Mina`, `Galada`, `Atma`, `NotoSansBengali`, `NotoSerifBengali`, `AnekBangla`, `BalooDa2`, `Alkatra`), `rifathridoy/bengali-ocr-synthetic` (`CC-BY-4.0`, `15,273` train / `200` val / `400` test), and `Reza2kn/bangla-ocr-double-benchmark` `BN-HTRd` (`3,208` exact-valley-aligned real handwritten lines: `2,428` train / `559` val / `221` test after rejecting `598` misaligned pages), all registered in [`data/provenance_registry.json`](../data/provenance_registry.json).
- Image inputs enforce fail-closed `16 MP` and `10 MB` safety limits across both Python and browser Canvas runtimes.
- **Status:** Karpathy AutoResearch `EXP-READ-003` (`KEEP`, `6.19 MB` universal INT8 ONNX, `0` SGM, `0 ConvInteger`) improved every benchmark simultaneously (`Printed 2.56% -> 2.14%`, `UI 1.74% -> 1.70%`, `SynTest 4.28% -> 3.67%`, and real `BN-HTRd` handwriting `19.27%` vs Tesseract `73.15%`), SHA-256 verified in `web/models/manifest.v2.json` and `shobdo/registry.v2.json`.
