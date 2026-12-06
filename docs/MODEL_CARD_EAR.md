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

## Model Architecture & Verified Telemetry (Wave B, Tesla T4)

| Property | Value (Measured) |
| :--- | :--- |
| **Architecture** | 14-layer Pre-Norm Causal FastConformer with Causal ALiBi (`d_model=256`, `n_heads=4`, `d_ff=896`, `conv_kernel=9`, SC-CTC at layers 5 & 10) |
| **Parameters** | **20,557,185** (`20.56M`) |
| **Training Corpus** | **42.24 hours** (`19,388` utterances across clean-room `SUBAK.KO` `bn-BD` + `IndicTTS_Bengali` `bn-IN`, `0` leakage violations, `12,000` steps) |
| **Vocabulary** | `1,025` tokens (`1,024` bilingual Bangla+Banglish BPE + `<blank>=0`) |
| **Audio Frontend** | 16 kHz causal 80-bin log-mel (`win=400`, `hop=160`, `n_fft=512`, `preemph=0.97`, windowed-sinc FIR resampler; Py<->JS parity `<= 1e-4`) |
| **Streaming Chunk / Cache RAM** | `320 ms` (`[1, 32, 80]`) / **`0.97 MB`** FP16 rolling KV+Conv cache |
| **Selective INT8 ONNX Size** | **`23.91 MB`** (`23,907,912` bytes, `3,249` ops, **0 `ConvInteger` ops**, strictly `<= 25 MB`) |
| **1-Thread CPU Streaming Speed** | **`8.26 ms`** per `320 ms` chunk (**`0.0261` RTF** / `38.3x` real-time) |
| **SC-CTC Training Loss** | `17.6581 -> 1.1035` (`best_val_wer = 54.99%`) |
| **Held-Out Eval (FP32 Full / INT8 320 ms Streaming)** | `IndicTTS bn-IN` (`n=400/200`): **`16.51%` / `29.62%` CER**; `SUBAK.KO bn-BD` (`n=450/200`): **`21.04%` / `40.87%` CER**; `FLEURS bn_in` zero-shot (`n=400/200`): **`43.82%` / `60.38%` CER** |
| **License** | Apache-2.0 |

## Training Data & Governance
- Eligible clean-room speech corpora are tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`, `MIT` only; YouTube scrapes, `CC-BY-SA`, and `CC-BY-NC` are excluded).
- **Status:** Wave B trained full-corpus `ShobdoEar-FC22` (`42.24h`, `0` leakage violations), verified `23.91 MB` Selective MatMul-only INT8 ONNX (`0` `ConvInteger`) and `0.0261` 1-thread CPU RTF, and published verified SHA-256 weights in `web/models/` and `shobdo/registry.v2.json`. AutoResearch v1.1 targets closing the 320 ms chunk boundary streaming CER gap (`+13.1%`) via causal stem caching and chunk-aware training.
