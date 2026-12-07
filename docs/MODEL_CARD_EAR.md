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
datasets:
- SUST-CSE-Speech/SUBAK.KO
- SPRINGLab/IndicTTS_Bengali
- bengaliAI/Ben-10
- google/fleurs
metrics:
- wer
- cer
---

# Model Card for Shobdo Ear (`ShobdoEar-FC22`)

Shobdo Ear is a clean-room **Apache-2.0** cache-aware streaming Bangla + Banglish speech recognition (ASR) architecture engineered for `< 25 MB` selective-INT8 browser WebAssembly, Python, Android, and iOS execution with zero `ConvInteger` operators. Every figure below matches committed telemetry verbatim ([`results/telemetry/ear_v1.json`](../results/telemetry/ear_v1.json)).

## Model Architecture & Verified Telemetry (`EXP-EAR-004` v1.2 AutoResearch, Tesla T4)

| Property | Value (Measured) |
| :--- | :--- |
| **Architecture** | 14-layer Pre-Norm Causal FastConformer with Causal ALiBi (`d_model=256`, `n_heads=4`, `d_ff=896`, `conv_kernel=9`, SC-CTC at layers 5 & 10) + 3-stage causal stem caches (`cache_s1..s3`) & `cache_len` mask |
| **Parameters** | **20,557,185** (`20.56M`) |
| **Training Corpus** | **74.52 hours** clean (`32,825` utterances across clean-room `SUBAK.KO` `59.02 h` + `IndicTTS_Bengali` `18.46 h` + `Ben-10` `0.51 h`; scrubbed `833` exact + `474` MinHash near-dups -> **`0` leakage violations**; `18,000` steps with SpeedPerturb `0.9–1.1x`, SNR jitter, SpecAugment, and `EMA 0.999`) |
| **Vocabulary** | `1,025` tokens (`1,024` bilingual Bangla+Banglish BPE + `<blank>=0`) |
| **Audio Frontend** | 16 kHz causal 80-bin log-mel (`win=400`, `hop=160`, `n_fft=512`, `preemph=0.97`, windowed-sinc FIR resampler; Py<->JS parity `<= 1e-4` + 1:1 Py<->JS CTC Prefix Beam-8) |
| **Streaming-vs-Offline Parity** | **`max_err = 1.72e-05`** (completely eliminating v1.0's `+19.83 pp` stateless-stem chunk gap) |
| **Streaming Chunk / Cache RAM** | `320 ms` (`[1, 32, 80]`) / **`1.01 MB`** FP16 rolling KV+Conv+Stem cache (`cache_k`, `cache_v`, `cache_conv`, `cache_len`, `cache_s1..s3`) |
| **Selective INT8 ONNX Size** | **`23.31 MB`** (`23,305,558` bytes, `2,802` ops, **0 `ConvInteger` ops**, strictly `<= 25 MB`, `-600 KB` smaller than v1.0 via canonicalized FP32 heads) |
| **1-Thread CPU Streaming Speed** | **`8.44 ms`** per `320 ms` chunk (**`0.0267` RTF** / `37.5x` real-time) |
| **SC-CTC Training Loss** | `16.3930 -> 1.8099` (`best_val_wer = 46.35%`, `ema_final`) |
| **Held-Out Eval (320 ms Streaming INT8 Greedy / Beam-8)** | `IndicTTS bn-IN` (`n=200`): **`12.93%` / `12.44%` CER** (WER `51.38%` / `50.33%`, down from v1.0 `29.62%`); `SUBAK.KO bn-BD` (`n=200`): **`17.25%` / `16.59%` CER** (WER `45.86%` / `44.61%`, down from v1.0 `40.87%`, `-24.28 pp`, matching FP32 `16.62%`); `FLEURS bn_in` zero-shot (`n=200`): **`46.84%` / `46.14%` CER** (WER `76.30%` / `75.86%`, down from v1.0 `60.38%`) |
| **License** | Apache-2.0 |

## Artifact Manifest & SHA-256 Verification (`v1.0.0`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-ear-fc22-int8.onnx` | `23,305,558` B (`23.31 MB`) | `02efafc0360dba9f45dfd475991828a7fd1123c43b02394b6f628dc420f5ab23` |
| `shobdo-ear-meta.json` | `23,188` B | `46d3fac2721929634a3e3dee26c7b3c1f300f89604457efcf6cc9d7fc362cfab` |

## How to Get Started

```python
from pathlib import Path
from shobdo import EarONNX

ear = EarONNX("web/models/shobdo-ear-fc22-int8.onnx", threads=1)
transcript = ear.transcribe(Path("sample_16k.wav").read_bytes(), beam_size=8)
print(transcript)
```

## Training Data & Governance
- Eligible clean-room speech corpora are tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`, `MIT` only; YouTube scrapes, `CC-BY-SA`, and `CC-BY-NC` are excluded).
- **Status:** Karpathy AutoResearch `EXP-EAR-004` (`74.52h`, 3-stage causal stem caches + `cache_len` mask + SpeedPerturb/SNR/EMA + 1:1 Py/JS Beam-8) cut `SUBAK.KO` streaming INT8 CER by **`-24.28 pp`** (`40.87% -> 16.59%`) and `IndicTTS` by **`-17.18 pp`** (`29.62% -> 12.44%`) while shrinking the ONNX artifact to **`23.31 MB`** (`0 ConvInteger`, `0.0267` RTF). Verified SHA-256 weights are published in `web/models/` and `shobdo/registry.v2.json`.
