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

## Model Architecture & Verified Telemetry (Wave 1, Tesla T4)

| Property | Value (Measured) |
| :--- | :--- |
| **Text Detector** | `DBNet-Lite` (`375,313` params, `512x512` input, anisotropic unclipping `x=1.4, y=1.9` to preserve Bengali upper/lower matra glyphs) |
| **Line Recognizer** | `SVTR-LCNet` (`2,488,620` params during training with auxiliary SGM head; **0 SGM nodes** in exported inference graph) |
| **Vocabulary** | `188` canonical logical NFC Unicode symbols (`<blank>` + 187 Sense v1 chars) |
| **Line Preprocessor** | Exact `H=48` aspect-preserving bilinear RGB resize + `[-1, 1]` CHW normalization (Py<->JS Canvas parity `<= 1e-4`) |
| **INT8 ONNX Bundle Size** | **`5.11 MB` total** (`det: 438,716 B` / `0.44 MB` + `rec: 4,667,915 B` / `4.67 MB`, strictly `<= 12 MB`) |
| **1-Thread CPU Latency** | **`81.81 ms`** (`512x512` det) + **`66.74 ms`** (10 line crops) = **`148.55 ms` per 10-line page** |
| **GPU Canary Convergence** | Detector BCE `0.7786 -> 0.5897`, Recognizer CTC+SGM `23.7199 -> 0.2409` (20 steps on Tesla T4) |
| **License** | Apache-2.0 |

## Training Data & Governance
- Synthetic HarfBuzz/RAQM rendering uses strictly **SIL OFL 1.1** Bengali fonts registered in [`data/provenance_registry.json`](../data/provenance_registry.json).
- Image inputs enforce fail-closed `16 MP` and `10 MB` safety limits across both Python and browser Canvas runtimes.
- **Status:** Wave 1 verified GPU convergence, zero-SGM ONNX stripping, INT8 export (`5.11 MB`), and 1-thread CPU page latency (`148.55 ms`). Full synthetic + real Bangla OCR weights will publish under `v1.0.x` release assets.
