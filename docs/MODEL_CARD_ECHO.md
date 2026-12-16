---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- speaker-verification
- speaker-diarization
- audio-classification
- ecapa-tdnn
- matryoshka
- bangla
- bengali
- onnx
- int8
- edge-ai
datasets:
- SUST-CSE-Speech/SUBAK.KO
- SPRINGLab/IndicTTS_Bengali
- fsicoli/common_voice_17_0
- bengaliAI/Ben-10
metrics:
- eer
- roc_auc
- der
---

# Model Card for Shobdo Echo (`v1.0` MRL ECAPA-TDNN-Lite Speaker Verification & Diarization, `EXP-ECHO-002e`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_Selective--INT8-2.70_MB_(%3C6.5_MB)-1D4ED8?style=flat-square" alt="2.70 MB Selective-INT8" />
  <img src="https://img.shields.io/badge/ConvInteger_%2F_MatMulNBits-0_%2F_0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger / 0 MatMulNBits" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/EER-1.04%25_192d_%7C_0.78%25_64d_(AUROC_0.9991)-C81D25?style=flat-square" alt="1.04% 192d / 0.78% 64d EER" />
  <img src="https://img.shields.io/badge/2--Speaker_DER-14.09%25_(1,284_Train_Spks)-9A5B13?style=flat-square" alt="14.09% 2-Speaker DER" />
</p>

**Shobdo Echo (`v1.0`, `EXP-ECHO-002e` `KEEP`)** is a clean-room **Apache-2.0** Bangla & multilingual ECAPA-TDNN-Lite speaker embedding, voice verification, and multi-speaker diarization engine packaged in **`2.70 MB`** (`2,701,604` B) Selective-INT8 ONNX (`0` `ConvInteger`, `0` `MatMulNBits`, **`1.83e-07`** FP32 parity, **`0.999501`** minimum INT8 cosine similarity). Trained with PK-balanced SubCenter AAM + InfoNCE Matryoshka loss (`64 / 128 / 192-d`) across **`1,284` speakers** from four permissive corpora (`0` leakage), Echo achieves **`1.04%` EER** (`192-d` / `128-d`), **`0.78%` EER** (`64-d` compact MRL), **`0.9991` AUROC**, and **`0.0417` minDCF** across `768` disjoint verification trials (`64` unseen test speakers), plus **`14.09%` 2-speaker DER** via boundary-pruned anti-chaining relative-dispersion spherical K-means clustering (`EchoONNX.diarize_audio`). Every metric below matches committed telemetry verbatim ([`results/telemetry/echo_v1.json`](../results/telemetry/echo_v1.json) and [`web/models/shobdo-echo-meta.json`](../web/models/shobdo-echo-meta.json)).

<p align="center">
  <img src="charts/v2_echo_speaker_diarization.svg" alt="Shobdo Echo v1.0 Speaker Verification EER and Multi-Speaker Diarization" width="96%" />
</p>

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["16 kHz Speech Audio<br/>(Utterance-CMVN 40-Bin Log-Mel)"] --> B["Conv1d Stem (40->384, k=5)<br/>+ RMSNorm + SiLU"]
    B --> C["3 SE-TDNN Dilated Blocks<br/>(channels=384, se=96, dilations=[1,2,3])"]
    C --> D["Multi-Layer Feature Aggregation (1152->384)<br/>+ Attentive Statistics Pooling (768->192)"]
    D --> E["Matryoshka L2 Embeddings (64/128/192-d)<br/>Verify (cos>=0.3615) / Spherical K-Means Diarize"]
```

### Verified Architecture & Runtime Contract (`EXP-ECHO-002e`, Tesla T4)

| Property | Measured Value (`results/telemetry/echo_v1.json` & `shobdo-echo-meta.json`) |
| :--- | :--- |
| **Backbone (`ShobdoEchoNet`)** | `Conv1d` stem (`40 -> 384`, `k=5`) + `3` SE-TDNN blocks (`channels=384`, `se_bottleneck=96`, `dilations=[1, 2, 3]`, depthwise dilated Conv1d + SE channel gate) + MFA (`1152 -> 384`) + Attentive Statistics Pooling (`768 -> 192` weighted mean & std) + L2 norm |
| **Parameters** | **`1,933,728`** (`1.93M`) |
| **Audio Frontend** | `16 kHz` mono, `40`-bin log-mel (`n_fft=512`, `win_length=400`, `hop_length=160`) with utterance-level zero-mean CMVN; sliding diarization windows `1.2 s` (`hop = 0.4 s`) |
| **Matryoshka Dimensions** | Nested L2-normalized **`64 / 128 / 192-d`** (`verify` threshold `0.3615`; `diarization_threshold = 0.46`) |
| **Selective-INT8 ONNX Size** | **`2,701,604` B** (**`2.70 MB`** / `2,638.29 KB`; strictly `< 6.5 MB` & `< 30 MB`) |
| **ONNX Graph & Op Audit** | Opset `17`; **`0` `ConvInteger`**, **`0` `MatMulNBits`** (`shobdo-echo-v1-int8.onnx`) |
| **FP32 <-> INT8 Parity** | Max error **`1.83e-07`** (`1.825392246246338e-07`); minimum INT8/FP32 cosine similarity **`0.999501`** |
| **Training Objective** | `15,000` steps (`batch_size=64`, `lr=0.0018 -> 3e-5`, `warmup=600`, `ema_decay=0.998`, loss `11.227 -> 1.0036`, `SubCenter AAM + InfoNCE MRL`, `1,284` train speakers, `735.29 s` eval / `EXP-ECHO-002` train) |
| **Release Gate Verification** | **`12/12` gates PASS** (`echo_v1_gates.all_passed: true`) |
| **License** | Apache-2.0 (`100%` clean-room, `0` leakage) |

---

## Held-Out Speaker Verification & Diarization Benchmarks (`EXP-ECHO-002e`)

Evaluated across **`768` unseen disjoint-speaker trials** (`64` test speakers excluded from all `1,284` training speakers after scrubbing `33` exact and `25` near-duplicate overlaps):

| Benchmark Axis (`results/telemetry/echo_v1.json`) | Measured Value | Target Gate | Notes |
| :--- | ---: | :---: | :--- |
| **`192-d` Speaker Verification EER (↓)** | **`1.04%`** | `< 8.00%` | Optimal cosine threshold `0.3615` (`768` trials) |
| **`128-d` MRL Verification EER (↓)** | **`1.04%`** | `< 8.00%` | Zero EER loss at `128-d` prefix |
| **`64-d` Compact MRL EER (↓)** | **`0.78%`** | `< 10.00%` | `3x` smaller vector (`64` floats) lowers EER to `0.78%` |
| **Verification ROC-AUC (↑)** | **`0.9991`** | `>= 0.9600` | Near-ceiling speaker separability |
| **Minimum DCF (`P_tar = 0.01`, ↓)** | **`0.0417`** | `--` | Operating calibration at `best_threshold = 0.3615` |
| **2-Speaker Conversational DER (↓)** | **`14.09%`** | `<= 15.00%` | `1.2 s / 0.4 s` sliding windows + anti-chaining spherical K-means (`threshold=0.46`) |
| **Voice v2.0 Timbre Round-Trip Audit** | `0.7061` vs `0.2366` | `status: ok` | `bd_female` same-speaker cosine **`0.7061`** vs `bd_female vs bd_male` **`0.2366`** (`+0.4695` margin) |

---

## Training Data & Clean-Room Provenance

All corpora are tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`CC-BY-4.0` and `CC0-1.0` only; `1,284` training speakers, `64` disjoint test speakers, **`0` leakage violations**):

| Corpus | License | Locale / Role | Coverage / Limits |
| :--- | :---: | :--- | :--- |
| `SUST-CSE-Speech/SUBAK.KO` | `CC-BY-4.0` | `bn-BD` multi-speaker studio speech (`14` shards) | Human speaker IDs parsed via fixed metadata regex; YouTube excluded |
| `SPRINGLab/IndicTTS_Bengali` | `CC-BY-4.0` | `bn-IN` studio speakers | Disjoint speaker separation enforced |
| `fsicoli/common_voice_17_0` | `CC0-1.0` | `bn` crowd-mic multi-speaker corpus (`cv_cap = 16,000`) | Loaded across validated/train/other TSVs |
| `bengaliAI/Ben-10` | `CC0-1.0` | `bn-BD` 10-district regional speech | Regional speaker diversity supplement |

---

## AutoResearch Trajectory & Known Limits

| Exp ID | Track | GPU / Budget | Primary Metric (`EER ↓` / `DER ↓`) | ONNX Size | Decision | Honest Finding & Lesson |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `EXP-ECHO-001` | `echo` | Tesla T4 (`856.0 s`) | `13.33%` EER / `26.67%` DER | `1.77 MB` | **`DISCARD`** | CommonVoice-17 `other/` tar sort order skipped `train/validated` TSVs (`cv17=0`, only `64` train speakers) and naive merging caused speaker chaining. |
| `EXP-ECHO-002e` | `echo` | Tesla T4 (`735.3 s`) | **`1.04%` EER (`0.78%` 64d) / `14.09%` DER** | **`2.70 MB`** | **`KEEP` (Frontier)** | Scaled ECAPA channels (`256 -> 384`), fixed CV17 + SUBAK human-ID parsing (`1,284` speakers), and introduced boundary pruning + relative-dispersion spherical K-means: **`1.04%` EER**, **`0.9991` AUROC**, **`14.09%` 2-speaker DER**, **`12/12` gates PASS**. |

**Known Operational Limits:**
1. **Overlapped Speech & Very Short Segments (`< 0.4 s`):** Clips shorter than `0.4 s` cannot support multi-window diarization (`num_speakers = 0` or `1`), and simultaneous overlapping speech within a `1.2 s` window receives a single dominant speaker label.
2. **Severe Acoustic Noise:** High background noise lowers cosine margins; cascade [`Shobdo Clear v1.0`](MODEL_CARD_CLEAR.md) ahead of `EchoONNX` in noisy field recordings.
3. **Biometric Calibration & Consent:** For high-security authentication, recalibrate `default_threshold` (`0.3615`) and pair with liveness checks plus explicit speaker enrollment consent.

---

## Edge Deployment Snippets (Python, `ShobdoOmni`, CLI, HTTP & MCP)

### Python (`EchoONNX`, `ShobdoOmni` & Diarize+Transcribe)
```python
from shobdo import EarONNX, EchoONNX, ShobdoOmni

echo = EchoONNX("web/models", threads=1)
emb_64 = echo.embed_audio(pcm_a_16k, sample_rate=16000, dim=64)
verdict = echo.verify(pcm_a_16k, pcm_b_16k, sample_rate=16000, dim=192)
print(verdict["same_speaker"], verdict["cosine_similarity"])

# Speaker diarization + Ear v1.4 Bangla ASR attribution
ear = EarONNX("web/models", threads=1)
transcript = echo.diarize_and_transcribe(meeting_pcm_16k, ear_runtime=ear, sample_rate=16000)
print(transcript["speakers"], transcript["segments"])

# Via unified 10-modality facade
omni = ShobdoOmni("web/models", threads=1)
diar = omni.diarize(meeting_pcm_16k, sample_rate=16000)
```

```bash
# CLI embedding, speaker comparison, or multi-speaker diarization
shobdo echo spk_a.wav --compare spk_b.wav --model web/models --dim 64
shobdo echo meeting.wav --diarize --model web/models
```

HTTP API endpoints (`shobdo serve`): `POST /v1/audio/verify`, `POST /v1/audio/diarize`. MCP tools (`shobdo mcp`): `shobdo_verify_speaker`, `shobdo_diarize_wav`.

---

## Ethical & Biometric Considerations

- **Consent-First Speaker Verification:** Speaker embeddings should only be enrolled, stored, or matched with explicit user notice and consent; never deploy silent covert voiceprinting.
- **Zero-Cloud Voice Biometrics:** Computing `64-d` to `192-d` speaker vectors strictly on-device avoids transmitting raw voiceprints to external servers.

---

## Artifact Manifest & SHA-256 Verification (`v1.0`, `EXP-ECHO-002e`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-echo-v1-int8.onnx` | `2,701,604` B (`2.70 MB`) | `02419627154f5b4f6e6c5495a8f7c0313a0d5a463a7ffdf2f60a7d7d95a73f95` |
| `shobdo-echo-meta.json` | `1,084` B (`1.06 KB`) | `b5994db1d24ddc00dace46ed07a1563a9df09b7ed5d3e49803d24009502ca871` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Speech Corpora ([`data/provenance_registry.json`](../data/provenance_registry.json)):** `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0), `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `fsicoli/common_voice_17_0` (CC0-1.0), and `bengaliAI/Ben-10` (CC0-1.0).
