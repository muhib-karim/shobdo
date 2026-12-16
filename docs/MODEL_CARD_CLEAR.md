---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- speech-enhancement
- denoising
- audio-to-audio
- streaming-audio
- bangla
- bengali
- onnx
- int8
- edge-ai
datasets:
- SUST-CSE-Speech/SUBAK.KO
- SPRINGLab/IndicTTS_Bengali
metrics:
- si_sdr
- cer
---

# Model Card for Shobdo Clear (`v2.0` Causal Streaming CRM+ERB Bangla Speech Enhancer, `EXP-CLEAR-002`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_Selective--INT8-1.39_MB_(%3C2.5_MB)-1D4ED8?style=flat-square" alt="1.39 MB Selective-INT8" />
  <img src="https://img.shields.io/badge/ConvInteger_%2F_MatMulNBits-0_%2F_0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger / 0 MatMulNBits" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/Mean_SI--SDR_Gain-%2B7.89_dB_(0dB_Ear_-16.86_pp)-C81D25?style=flat-square" alt="+7.89 dB SI-SDR / -16.86 pp Ear CER" />
  <img src="https://img.shields.io/badge/CPU_1T_Speed-13.3x_RT_(0.0753_RTF)-9A5B13?style=flat-square" alt="13.3x RT (0.0753 RTF)" />
</p>

**Shobdo Clear (`v2.0`, `EXP-CLEAR-002` `KEEP`)** is a clean-room **Apache-2.0** causal streaming Complex-Ratio-Mask (CRM) + Equivalent-Rectangular-Bandwidth (ERB) speech denoiser and dereverberation front-end trained with a **Perceptual 80-bin HTK Log-Mel L1 loss** (`weight=0.25`) aligned to Shobdo Ear's ASR acoustic front-end. Packaged into **`1.39 MB`** (`1,386,526` B) Selective-INT8 ONNX (`0` `ConvInteger`, `0` `MatMulNBits`, **`8,704` B** flat streaming cache RAM) running at **`13.3x` real-time (`0.0753` RTF)** on 1 CPU thread (`3.58e-07` chunk streaming parity), Clear delivers **`+7.89 dB` mean SI-SDR gain** across `-5`, `0`, `+5`, `+10`, and `+20 dB` held-out noisy Bangla speech (`+10.05 dB` at `-5 dB`, `+9.55 dB` at `0 dB`) and rescues downstream **Shobdo Ear FC22 v1.4** ASR by **`-16.86 pp` CER at `0 dB`** (`87.91% -> 71.05%`, **`+6.18 pp` stronger** than Clear v1.0), **`-12.02 pp` at `+5 dB`**, and **`-10.27 pp` at `-5 dB`** without retraining Ear. Every metric below matches committed telemetry verbatim ([`results/telemetry/clear_v1.json`](../results/telemetry/clear_v1.json) and [`web/models/shobdo-clear-meta.json`](../web/models/shobdo-clear-meta.json)).

<p align="center">
  <img src="charts/v2_clear_speech_enhancement.svg" alt="Shobdo Clear v2.0 Causal CRM+ERB Speech Enhancement and Ear CER Rescue" width="96%" />
</p>

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["16 kHz Noisy PCM<br/>(Periodic sqrt-Hann 320/160 Hop = 10 ms)"] --> B["Causal Complex STFT<br/>(n_fft=320, n_bins=161, spec_ri [B,T,322])"]
    B --> C["Spectral + 48-Band ERB Features<br/>(log1p|X|, unit cos/sin phase, ERB-48)"]
    C --> D["4-Block Causal Gated TCN + MatMul-GRU<br/>(d_model=128, k=5, gru=128, 8,704 B Cache)"]
    D --> E["Bounded Complex Ratio Mask + Mag Gain<br/>(1.8*tanh CRM, 2.0*sigmoid g_mag)"]
    E --> F["COLA iSTFT -> Enhanced 16 kHz PCM<br/>(Ready for Ear / Echo / Duplex)"]
```

### Verified Architecture & Runtime Contract (`EXP-CLEAR-002`, Tesla T4)

| Property | Measured Value (`results/telemetry/clear_v1.json` & `shobdo-clear-meta.json`) |
| :--- | :--- |
| **Backbone (`ShobdoClearNet`)** | `3*161 + 48 = 531`-dim spectral/phase/ERB input -> `4`-block Causal Gated TCN (`d_model=128`, `conv_kernel=5`, `d_ff=256`, GLU + causal DW-Conv1d + SiLU FFN) + MatMul-only Causal GRU (`gru_hidden=128`) + post-MLP -> bounded CRM (`1.8 * tanh`) + magnitude gain (`2.0 * sigmoid`) |
| **Parameters** | **`728,291`** (`0.73M`) |
| **STFT & COLA Contract** | `16 kHz` mono, `n_fft=320`, `win_length=320`, `hop_length=160` (`10.0 ms`/hop), `n_bins=161`, periodic `sqrt-Hann` exact 50%-overlap COLA window |
| **Streaming Cache RAM** | **`8,704` bytes** (`8.50 KB`; flat `cache_in`/`cache_out` `[1, 2176]`) |
| **Selective-INT8 ONNX Size** | **`1,386,526` B** (**`1.39 MB`** / `1,354.03 KB`; strictly `< 2.5 MB` & `< 30 MB`) |
| **ONNX Graph & Op Audit** | Opset `17`; **`0` `ConvInteger`**, **`0` `MatMulNBits`** (`shobdo-clear-v1-int8.onnx`) |
| **Quantization & Stream Parity** | Streaming chunk parity max err **`3.58e-07`** (`<= 1e-4` gate PASS) |
| **1-Thread CPU Speed** | **`0.0753` RTF** (**`13.3x` real-time**; faster than `EXP-CLEAR-001b` `12.2x` RT) |
| **Training Objective** | `9,899` steps (`batch_size=32`, `lr=0.0012 -> 2.5e-5`, `warmup=400`, `ema_decay=0.998`, STFT Mag/RI + SI-SDR + Perceptual 80-bin HTK Log-Mel L1 `weight=0.25`, loss `1.2803 -> -0.0068`, `0` leakage after scrubbing `88` exact + `81` near-duplicate overlaps) |
| **Release Gate Verification** | **`9/9` gates PASS** (`clear_v1_gates.all_passed: true`) |
| **License** | Apache-2.0 (`100%` clean-room, `0` leakage) |

---

## Held-Out Multi-SNR SI-SDR & Ear ASR Recovery (`EXP-CLEAR-002`)

Evaluated strictly on **`80` held-out clean-room Bangla clips** per SNR level (`0` leakage after scrubbing `88` exact and `81` near-duplicate overlaps), measuring both waveform SI-SDR restoration and live downstream **Shobdo Ear FC22 v1.4** (`23.31 MB`) recognition error reduction:

| Held-Out SNR Tier | Clips (`n`) | Input SI-SDR | Enhanced SI-SDR | **SI-SDR Gain (↑)** | Raw Noisy Ear CER | **Clear + Ear CER** | **Ear CER Cut (↓)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`-5 dB` Extreme Noise** | `80` | `-5.01 dB` | `+5.04 dB` | **`+10.05 dB`** | `94.26%` | `83.99%` | **`-10.27 pp`** |
| **`0 dB` Equal Speech/Noise** | `80` | `+0.01 dB` | `+9.56 dB` | **`+9.55 dB`** | `87.91%` | `71.05%` | **`-16.86 pp`** |
| **`+5 dB` Street / Transit** | `80` | `+5.00 dB` | `+13.52 dB` | **`+8.52 dB`** | `71.74%` | `59.72%` | **`-12.02 pp`** |
| **`+10 dB` Indoor Noise** | `80` | `+10.00 dB` | `+17.17 dB` | **`+7.17 dB`** | `60.90%` | `54.90%` | **`-6.00 pp`** |
| **`+20 dB` Near-Clean** | `80` | `+20.00 dB` | `+24.14 dB` | **`+4.14 dB`** | `--` | `--` | `--` |
| **Mean / Headline** | **`80/SNR`** | `--` | `--` | **`+7.89 dB`** | `--` | **`0 dB: -16.86 pp`** | **`clear_helps_ear_asr: true`** |

---

## Training Data & Clean-Room Provenance

All training and evaluation audio is tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`CC-BY-4.0` corpora only; `88` exact + `81` near-duplicate clips removed, `0` blocklist hits, **`0` leakage violations**):

| Corpus | License | Locale / Role | Corpus Details | Anti-Leakage Notes |
| :--- | :---: | :--- | :--- | :--- |
| `SUST-CSE-Speech/SUBAK.KO` | `CC-BY-4.0` | `bn-BD` studio speech (`12` shards) | Combined up to `train_cap=24,000` (`9,899` steps) | YouTube split strictly excluded |
| `SPRINGLab/IndicTTS_Bengali` | `CC-BY-4.0` | `bn-IN` studio speech | Paired multi-speaker clean source | `80` held-out clips strictly isolated (`0` leakage) |

---

## AutoResearch Trajectory & Known Limits

| Exp ID | Track | GPU / Budget | Primary Metric & ASR Impact | ONNX Size | Decision | Honest Finding & Lesson |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `EXP-CLEAR-001` | `clear` | Tesla T4 (`1,848.9 s`) | `+8.08 dB` (`8/9` gates) | `1.39 MB` | **`DISCARD`** | Training succeeded (`+8.08 dB` SI-SDR, `0.0796` RTF, `5.96e-07` parity), but the evaluation tarball omitted `shobdo-ear-meta.json` causing EarONNX to emit empty strings (`0.0 pp` ASR cut). |
| `EXP-CLEAR-001b` | `clear` | Tesla T4 (`488.4 s`) | `+8.08 dB` (`-10.68 pp` Ear @ 0 dB) | `1.39 MB` | **`KEEP` (v1.0)** | Re-evaluated identical `1.39 MB` checkpoint with complete Ear v1.4 metadata: verified `9/9` gates PASS and `-10.68 pp` 0 dB Ear CER reduction at `12.2x` real-time. |
| `EXP-CLEAR-002` | `clear` | Tesla T4 (`2,969.6 s`) | **`+7.89 dB`** (**`-16.86 pp` Ear @ 0 dB**) | **`1.39 MB`** | **`KEEP` (Frontier)** | Added Perceptual 80-bin HTK Log-Mel L1 loss (`weight=0.25`) + `9,899` steps (`ema=0.998`): lifted 0 dB Ear CER rescue from `-10.68 pp` to **`-16.86 pp`** (`87.91% -> 71.05%`), `-5 dB` `-10.27 pp`, `+5 dB` `-12.02 pp`, and accelerated CPU RTF to `13.3x`. |

**Known Operational Limits:**
1. **Severe Negative-SNR Ceiling (`83.99%` Ear CER at `-5 dB`):** Although Clear v2.0 adds **`+10.05 dB` SI-SDR** at `-5 dB` and cuts Ear CER by **`-10.27 pp`**, heavily masked speech remains challenging for zero-shot ASR below `0 dB`.
2. **`10 ms` STFT Lookahead Alignment:** Streaming `enhance_chunk()` yields causal `160`-sample hops (`10 ms`), while `enhance_pcm()` applies a 1-hop COLA lookahead pad so enhanced sample `[0]` aligns 1:1 with input sample `[0]`.
3. **16 kHz Mono Speech Scope:** Optimized for `16 kHz` Bangla speech enhancement (resamples automatically via `resample_fir`); not intended as a 48 kHz studio music stem separator.

---

## Edge Deployment Snippets (Python, `ShobdoOmni`, CLI, HTTP & MCP)

### Python (`ClearONNX`, `ShobdoOmni` & `ShobdoDuplexEngine`)
```python
from shobdo import ClearONNX, EarONNX, ShobdoOmni

# 1. Standalone causal denoising ahead of Ear ASR (1.39 MB INT8, 1 CPU thread)
clear = ClearONNX("web/models", threads=1)
ear = EarONNX("web/models", threads=1)
noisy_pcm_16k = [0.05] * 16000
clean_pcm_16k = clear.enhance_pcm(noisy_pcm_16k, sample_rate=16000)
text = ear.transcribe(clean_pcm_16k, sample_rate=16000)

# 2. Streaming chunk-by-chunk mode or unified ShobdoOmni
omni = ShobdoOmni("web/models", threads=1)
for hop in (noisy_pcm_16k[i : i + 1600] for i in range(0, len(noisy_pcm_16k), 1600)):
    enhanced_hop = omni.clear.enhance_chunk(hop, sample_rate=16000)
```

```bash
# CLI denoising (or pure-Python fallback if onnxruntime is absent)
shobdo clear noisy_16k.wav -o clean_16k.wav --model web/models --json
```

HTTP API endpoint (`shobdo serve`): `POST /v1/audio/enhance`. MCP tool (`shobdo mcp`): `shobdo_enhance_wav`.

---

## Ethical & Privacy Considerations

- **Edge Noise Suppression Without Cloud Uploads:** Street traffic, ceiling fan hum, and crowded cafe noise can be suppressed locally on mobile/browser CPUs before transcription or speaker verification without uploading raw background audio.
- **No Synthetic Speech Hallucination:** Complex ratio masking + magnitude gain (`g_mag`) attenuates noise components while preserving the speaker's natural vocal identity and Bengali consonant bursts rather than resynthesizing fabricated audio.

---

## Artifact Manifest & SHA-256 Verification (`v2.0`, `EXP-CLEAR-002`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-clear-v1-int8.onnx` | `1,386,526` B (`1.39 MB`) | `47e012c65554c67591a76f387c819dc3a009c13cede464f96ed68d6152948f49` |
| `shobdo-clear-meta.json` | `1,229` B (`1.20 KB`) | `027b997fa2be8719936232dfa7d3d82e4d81f2d8761153e0858779bfb0539c1c` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Speech Corpora ([`data/provenance_registry.json`](../data/provenance_registry.json)):** `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0) and `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0).
