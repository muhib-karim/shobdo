---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- automatic-speech-recognition
- asr
- streaming-asr
- fastconformer
- bangla
- bengali
- banglish
- onnx
- int8
- edge-ai
metrics:
- wer
- cer
---

# Model Card for Shobdo Ear (`ShobdoEar-FC22`)

Shobdo Ear is a clean-room **Apache-2.0** cache-aware streaming Bangla + Banglish speech recognition (ASR) architecture engineered for `< 25 MB` selective-INT8 browser WebAssembly, Python, Android, and iOS execution with zero `ConvInteger` operators. Every figure below matches committed telemetry verbatim ([`results/telemetry/ear_v1.json`](../results/telemetry/ear_v1.json)).

## Model Architecture & Verified Telemetry (Wave 1, Tesla T4)

| Property | Value (Measured) |
| :--- | :--- |
| **Architecture** | 14-layer Cache-Aware Causal FastConformer (`d_model=256`, `n_heads=4`, `d_ff=896`, `conv_kernel=9`, SC-CTC at layers 5 & 10) |
| **Parameters** | **20,550,528** (`20.55M`) |
| **Vocabulary** | `1,025` tokens (`1,024` bilingual Bangla+Banglish BPE + `<blank>=0`) |
| **Audio Frontend** | 16 kHz causal 80-bin log-mel (`win=400`, `hop=160`, `n_fft=512`, `preemph=0.97`, windowed-sinc FIR resampler; Py<->JS parity `<= 1e-4`) |
| **Streaming Chunk / Cache RAM** | `320 ms` (`[1, 32, 80]`) / **`0.97 MB`** FP16 rolling KV+Conv cache |
| **Selective INT8 ONNX Size** | **`23.84 MB`** (`23,835,910` bytes, `2,996` ops, **0 `ConvInteger` ops**, strictly `<= 25 MB`) |
| **1-Thread CPU Streaming Speed** | **`7.13 ms`** per `320 ms` chunk (**`0.0223` RTF** / `44.8x` real-time) |
| **GPU SC-CTC Canary Loss** | `8.7125 -> 0.1082` (30 steps on Tesla T4) |
| **License** | Apache-2.0 |

## Training Data & Governance
- Eligible clean-room speech corpora are tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`, `MIT` only; YouTube scrapes, `CC-BY-SA`, and `CC-BY-NC` are excluded).
- **Status:** Wave 1 verified end-to-end GPU convergence, fixed-shape streaming cache invariance, selective MatMul-only INT8 ONNX export (`23.84 MB`), and 1-thread CPU RTF (`0.0223`). Multi-epoch full-corpus ASR checkpoints will publish under `v1.0.x` release assets upon completion of full-scale Wave 2 training.
