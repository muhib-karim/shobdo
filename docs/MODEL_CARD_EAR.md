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
- webassembly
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

# Model Card for Shobdo Ear (`ShobdoEar-FC22` v1.2 Streaming ASR)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_Selective--INT8-23.31_MB-1D4ED8?style=flat-square" alt="23.31 MB Selective-INT8" />
  <img src="https://img.shields.io/badge/ConvInteger-0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/Streaming_Beam--8_CER-16.59%25_SUBAK.KO_%7C_12.44%25_IndicTTS-C81D25?style=flat-square" alt="16.59% SUBAK.KO / 12.44% IndicTTS CER" />
  <img src="https://img.shields.io/badge/CPU_1T_Chunk-8.44_ms_(0.0267_RTF)-9A5B13?style=flat-square" alt="8.44 ms/chunk (0.0267 RTF)" />
</p>

**Shobdo Ear (`ShobdoEar-FC22` v1.2)** is a clean-room **Apache-2.0** cache-aware streaming Bangla + Banglish automatic speech recognition (ASR) model engineered from scratch for `< 25 MB` selective-INT8 execution across browser WebAssembly (`onnxruntime-web`), Python, Android (`onnxruntime-android`), and iOS with zero `ConvInteger` operators and `1.01 MB` streaming state RAM. Every metric below matches committed telemetry verbatim ([`results/telemetry/ear_v1.json`](../results/telemetry/ear_v1.json) and [`results/telemetry/wave_c_release_eval.json`](../results/telemetry/wave_c_release_eval.json)).

<p align="center">
  <img src="charts/v2_ear_footprint.svg" alt="Shobdo Ear FC22 Held-Out Streaming ASR WER and CER across SUBAK.KO, IndicTTS, and FLEURS-bn" width="96%" />
</p>

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["16 kHz PCM Audio<br/>(Windowed-Sinc FIR Resampler)"] --> B["Causal 80-Bin Log-Mel<br/>320 ms Chunk [1, 32, 80]"]
    B --> C["3-Stage Causal 8x Subsampling Stem<br/>(RMSNorm + Ring Caches cache_s1..s3)"]
    C --> D["14-Layer Pre-Norm Causal FastConformer<br/>Causal ALiBi + Rolling cache_k, cache_v,<br/>cache_conv, cache_len (1.01 MB FP16 RAM)"]
    D -->|SC-CTC Aux L5 & L10| E["1,025-Token Bilingual BPE Head<br/>(Selective MatMul-INT8, 23.31 MB, 0 ConvInteger)"]
    E --> F["1:1 Py/JS CTC Prefix Beam-8 Decoder<br/>(NFC Nukta Canonicalization)"]
    F --> G["Auto Mode Router<br/>route_to_sense_mode() -> Sense / Voice"]
```

### Verified Architecture & Runtime Contract (`EXP-EAR-004` v1.2, Tesla T4)

| Property | Measured Value (`results/telemetry/ear_v1.json`) |
| :--- | :--- |
| **Backbone** | 14-layer Pre-Norm Causal FastConformer with Causal ALiBi (`d_model=256`, `n_heads=4`, `d_ff=896`, `conv_kernel=9`, `left_context=64`, Self-Conditioned CTC at layers 5 & 10) |
| **Causal Stem Caches** | 3-stage causal 8x strided subsampling stem with explicit ring buffers (`cache_s1`, `cache_s2`, `cache_s3`) and explicit valid-frame `cache_len` mask |
| **Parameters** | **20,557,185** (`20.56M`) |
| **Vocabulary** | `1,025` tokens (`1,024` bilingual Bangla+Banglish SentencePiece BPE + `<blank>=0`) |
| **Audio Frontend** | 16 kHz causal 80-bin log-mel (`win=400`, `hop=160`, `n_fft=512`, `preemph=0.97`, windowed-sinc FIR resampler); Py<->JS parity `<= 1e-4` + 1:1 Py<->JS CTC Prefix Beam-8 |
| **Streaming-vs-Offline Parity** | **`max_err = 1.72e-5`** (`1.7166e-05`; eliminates v1.0's `+19.83 pp` stateless-stem chunk mismatch) |
| **Streaming Chunk & State RAM** | `320 ms` chunk (`[1, 32, 80]` mel) / **`1.01 MB`** FP16 rolling cache (`cache_k`, `cache_v`, `cache_conv`, `cache_len`, `cache_s1..s3`) |
| **Selective INT8 ONNX Size** | **`23.31 MB`** (`23,305,558` B, `2,802` ops, **0 `ConvInteger`**, **0 `MatMulNBits`**, strictly `<= 25 MB` and `< 30 MB`) |
| **1-Thread CPU Streaming Speed** | **`8.44 ms`** per `320 ms` chunk (**`0.0267` RTF** / **`37.5x` real-time** on T4 host; `13.13 ms` / `0.0410` RTF on Wave C CPU) |
| **Training Objective** | `18,000` steps SC-CTC (`16.3930 -> 1.8099`, `best_val_wer = 46.35%`, `EMA 0.999`, SpeedPerturb `0.9-1.1x`, SNR jitter, SpecAugment, `5,314.5 s` T4) |
| **License** | Apache-2.0 (trained 100% clean-room from scratch; `warm_start_tensors = 0`) |

---

## Held-Out Streaming ASR Benchmarks (`EXP-EAR-004` v1.2)

Evaluated strictly on held-out, zero-leakage test splits comparing full-utterance FP32 against `320 ms` chunked Streaming INT8 ONNX with both Greedy and CTC Prefix Beam-8 decoding:

| Held-Out Test Split | N (FP32 / Stream) | FP32 Greedy CER / WER | FP32 Beam-8 CER / WER | **Stream INT8 Greedy CER / WER** | **Stream INT8 Beam-8 CER / WER** | 1T Chunk Latency / RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IndicTTS` (`bn-IN`)** | `400 / 200` | `14.67%` / `51.14%` | `14.20%` / `50.24%` | `12.93%` / `51.38%` | **`12.44%`** / **`50.33%`** | `8.59 ms` / `0.0275` |
| **`SUBAK.KO` (`bn-BD`)** | `450 / 200` | `17.20%` / `44.66%` | `16.62%` / `43.60%` | `17.25%` / `45.86%` | **`16.59%`** / **`44.61%`** | **`8.44 ms`** / **`0.0267`** |
| **`FLEURS` (`bn_in`, Zero-Shot)** | `400 / 200` | `47.72%` / `76.33%` | `46.94%` / `75.93%` | `46.84%` / `76.30%` | **`46.14%`** / **`75.86%`** | **`8.44 ms`** / **`0.0267`** |

- **Zero Streaming Degradation:** On `SUBAK.KO`, `320 ms` Streaming INT8 Beam-8 (**`16.59%` CER**) matches full-utterance offline FP32 Beam-8 (`16.62%` CER) within noise thanks to explicit `cache_s1..s3` stem caches (`1.72e-5` parity) and canonicalized FP32 output heads.
- **Wave C Live `Ear -> Sense <fix>` Cross-Modal Audit (`wave_c_release_eval.json`, `n=150` each):**
  - `subakko_bd_test`: raw Ear Beam-8 **`15.71%` CER / `43.65%` WER** (`576.72 ms/utt`, `ear_rtf = 0.0555`) -> after Wave B Sense `<fix>`: `20.57%` CER / `50.46%` WER (`combined_rtf = 0.1209`).
  - `fleurs_bn_test`: raw Ear Beam-8 **`46.85%` CER / `76.91%` WER** (`ear_rtf = 0.0581`) -> after Wave B Sense `<fix>`: `48.76%` CER / `77.88%` WER (`combined_rtf = 0.1010`).

<p align="center">
  <img src="charts/architecture_overview.svg" alt="Shobdo 4-Modality Edge Architecture Overview including Shobdo Ear FC22" width="96%" />
</p>

---

## Training Data & Clean-Room Provenance

All training speech is tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`Apache-2.0`, `MIT`, `CC0-1.0`, `CC-BY-4.0` only; YouTube scrapes, `CC-BY-SA`, and `CC-BY-NC` corpora are strictly blocked).

| Corpus | License | Locale / Domain | Hours Used | Hygiene & Anti-Leakage |
| :--- | :---: | :--- | ---: | :--- |
| `SUST-CSE-Speech/SUBAK.KO` | `CC-BY-4.0` | `bn-BD` studio speech (8 divisions) | `59.02 h` | 12 h YouTube split strictly excluded |
| `SPRINGLab/IndicTTS_Bengali` | `CC-BY-4.0` | `bn-IN` studio speech | `18.46 h` | Official held-out test strictly isolated |
| `bengaliAI/Ben-10` | `CC0-1.0` | `bn-BD` 10-district regional speech | `0.51 h` | Clean public-domain regional supplement |
| `google/fleurs` (`bn_in`) | `CC-BY-4.0` | Zero-shot held-out evaluation ONLY | `0.00 h` train | Never included in training |
| **Total Clean Training Set** | **Permissive Only** | **Multi-Locale `bn-BD` + `bn-IN`** | **`74.52 h`** (`32,825` utts) | Scrubbed `833` exact + `474` MinHash near-dups -> **`0` leakage violations** |

---

## Failure Modes, AutoResearch Trajectory & Known Limits

| Exp ID | Track | GPU / Budget | Primary Metric (`SUBAK Stream CER ↓`) | ONNX MB | Decision | Honest Finding & Lesson |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `EXP-EAR-001` | `ear` | NVIDIA L4 (`1,446.0 s`) | `100.00%` (val) | `23.90 MB` | **`DISCARD`** | 14-layer **Post-LN** FastConformer suffered catastrophic **CTC blank collapse** at step `7,000` (loss plateau `5.76`). Root cause: unstable residual gradients without Pre-Norm + positive blank bias. |
| `EXP-EAR-002` | `ear` | Tesla T4 (`3,230.1 s`) | `40.87%` | `23.91 MB` | `KEEP` | Switching to **Pre-Norm + Causal ALiBi + RMSNorm 8x stem + blank bias `-1.0`** (`42.24 h`) broke blank collapse (`21.04%` offline FP32), but exposed a **`+19.83 pp` streaming gap** caused by stateless subsampling convolutions across 320 ms boundaries. |
| `EXP-EAR-004` | `ear` | Tesla T4 (`5,314.5 s`) | **`16.59%`** | **`23.31 MB`** | **`KEEP` (Frontier)** | Added **3-stage causal stem ring-buffer caches (`cache_s1..s3`) + `cache_len` mask**, scaled to **`74.52 h`**, added SpeedPerturb/SNR/EMA + 1:1 Py/JS Beam-8: cut `SUBAK.KO` streaming CER by **`-24.28 pp`** (`40.87% -> 16.59%`) and `IndicTTS` by **`-17.18 pp`** (`29.62% -> 12.44%`), achieving **`1.72e-5`** parity while shrinking ONNX by `-600 KB`. |

**Known Operational Limits:**
1. **Zero-Shot Out-of-Domain / Rare Proper Nouns (`FLEURS` `46.14%` CER):** Because `EXP-EAR-004` is trained on `74.52 h` of clean-room read speech without an external language model, rare foreign proper nouns and noisy crowd recordings in `FLEURS` exhibit higher phonetic substitutions.
2. **Far-Field Noise & Continuous Mic Streams:** Pair `ShobdoEar-FC22` with the companion `0.45 MB` Apache-2.0 `TEN-framework/ten-vad` (`web/src/worklets/mic_vad_processor.js`) to gate long silence stretches and avoid spurious emissions.
3. **Unadapted `Ear -> Sense <fix>` Drift:** Passing raw Ear CTC transcripts through Wave B `Sense <fix>` currently increases CER (`+4.86 pp` on `SUBAK.KO`); prefer raw Ear Beam-8 output or a gated edit budget until Sense v1.1 warm-started polish adapts specifically to Ear CTC errors.

---

## Edge Deployment Snippets (Python, Browser JS/WASM, Android Kotlin)

### Python (`shobdo` SDK & CLI)
```python
from pathlib import Path
from shobdo import EarONNX

ear = EarONNX("web/models/shobdo-ear-fc22-int8.onnx", threads=1)
transcript = ear.transcribe(Path("sample_16k.wav").read_bytes(), beam_size=8)
print(transcript)
```
```bash
shobdo ear sample_16k.wav --beam-size 8
```

### Browser WebAssembly (`onnxruntime-web`, Worker-Safe)
```javascript
import { EarONNXEngine } from "./web/src/onnx_ear.js";

const session = await ort.InferenceSession.create(modelBuf, { executionProviders: ["wasm"] });
const meta = await (await fetch("./web/models/shobdo-ear-meta.json")).json();
const ear = new EarONNXEngine(ort, session, meta);

// Feed 320 ms (5,120 samples @ 16 kHz) or arbitrary sample-rate mic frames
const { text } = await ear.pushAudioChunk(float32PcmChunk, 16000);
```

### Android / Kotlin (`onnxruntime-android`)
```kotlin
import dev.shobdo.EarEngine
import java.io.File

EarEngine(
    modelFile = File(modelsDir, "shobdo-ear-fc22-int8.onnx"),
    pieces = earMetaPieces,
    melMean = earMetaMelMean,
    melInvStd = earMetaMelInvStd,
    threads = 2,
).use { engine ->
    val state = engine.newStreamState()
    val (_, partialText) = engine.stepChunk(melChunk32x80, state)
}
```

---

## Ethical & Dialectal Considerations

- **Multi-Regional Representation:** Training spans both Bangladeshi (`SUBAK.KO` across 8 divisions + `Ben-10` across 10 districts) and Indian Bengali (`IndicTTS`), reducing accent bias compared to single-country corpora. Further rural dialect expansion (Chittagonian, Sylheti, Rohingya/Cox's Bazar, Rangpuri speech) remains an active community priority ([`CONTRIBUTING_DIALECTS_AND_VOICES.md`](CONTRIBUTING_DIALECTS_AND_VOICES.md)).
- **Zero-Cloud Voice Privacy:** Complete on-device streaming in `23.31 MB` + `1.01 MB` RAM allows offline dictation, medical note-taking, and assistive voice typing without transmitting raw microphone audio to remote servers.

---

## Artifact Manifest & SHA-256 Verification (`v1.0.0`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-ear-fc22-int8.onnx` | `23,305,558` B (`23.31 MB`) | `02efafc0360dba9f45dfd475991828a7fd1123c43b02394b6f628dc420f5ab23` |
| `shobdo-ear-meta.json` | `23,188` B | `46d3fac2721929634a3e3dee26c7b3c1f300f89604457efcf6cc9d7fc362cfab` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Speech Corpora ([`data/provenance_registry.json`](../data/provenance_registry.json)):** `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0), `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `bengaliAI/Ben-10` (CC0-1.0), and `google/fleurs` (CC-BY-4.0, held-out eval only).
