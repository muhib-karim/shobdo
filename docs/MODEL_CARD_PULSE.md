---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- voice-activity-detection
- vad
- endpointing
- streaming-audio
- bangla
- bengali
- duplex-voice
- onnx
- int8
- edge-ai
datasets:
- SUST-CSE-Speech/SUBAK.KO
- SPRINGLab/IndicTTS_Bengali
- google/fleurs
metrics:
- roc_auc
- f1
- mae
---

# Model Card for Shobdo Pulse (`v1.0` Streaming Bangla VAD, Endpointer, Accent & SNR, `EXP-VAD-001`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_Selective--INT8-256.59_KB_(0.26_MB)-1D4ED8?style=flat-square" alt="256.59 KB Selective-INT8" />
  <img src="https://img.shields.io/badge/ConvInteger_%2F_MatMulNBits-0_%2F_0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger / 0 MatMulNBits" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/Held--Out_AUROC-0.9542_(0.9769_@_10dB)-C81D25?style=flat-square" alt="0.9542 Held-Out AUROC" />
  <img src="https://img.shields.io/badge/CPU_1T_Frame-0.5286_ms_(37.8x_RT)-9A5B13?style=flat-square" alt="0.5286 ms/frame (37.8x RT)" />
</p>

**Shobdo Pulse (`v1.0`, `EXP-VAD-001` `KEEP`)** is a clean-room **Apache-2.0** ultra-compact causal streaming voice activity detector (VAD), semantic endpointer, soft 6-class Bangla accent/non-speech probe, and live SNR estimator engineered for `< 500 KB` universal ONNX Runtime execution (`256.59 KB` / `262,750` B Selective-INT8, zero `ConvInteger`, zero `MatMulNBits`, `2,816` B flat cache state RAM). Operating frame-by-frame at `20 ms` (`320` samples @ `16 kHz`), Pulse gates full-duplex conversational barge-in inside [`ShobdoDuplexEngine`](../shobdo/duplex.py) in **`0.5286 ms`/frame (`0.0264` RTF = `37.8x` real-time on 1 CPU thread)** with **`5.72e-06`** streaming parity against offline batch inference. Across **`350,430` held-out frames** spanning five SNR tiers (`-5`, `0`, `5`, `10`, `20 dB`) and four noise profiles (`white`, `pink`, `babble`, `room_reverb`), Pulse reaches **`0.9542` overall AUROC** (`0.9769` at `+10 dB`, `0.9362` at `0 dB`, `0.8953` at `-5 dB`), **`0.8922` F1**, and **`1.6563 dB` SNR MAE**. Every metric below matches committed telemetry verbatim ([`results/telemetry/pulse_v1.json`](../results/telemetry/pulse_v1.json) and [`web/models/shobdo-pulse-meta.json`](../web/models/shobdo-pulse-meta.json)).

<p align="center">
  <img src="charts/v2_duplex_and_snr_robustness.svg" alt="Shobdo Pulse v1.0 Full-Duplex Voice Latency Timeline and Multi-SNR Acoustic Robustness" width="96%" />
</p>

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["16 kHz PCM Stream<br/>(20 ms Frame = 320 Samples)"] --> B["Causal 40-Bin Log-Mel<br/>(preemph=0.97, Hann, n_fft=512, 50-7600 Hz)"]
    B --> C["3-Block Causal Gated TCN<br/>(d_model=48, k=5, d_ff=192, GLU + DW-Conv1d)"]
    C --> D["Causal MatMul-Only GRU<br/>(gru_hidden=128 + 2,816 B Rolling Cache)"]
    D --> E["Multi-Head Output<br/>(speech_prob, endpoint_prob, 6-cls accent, snr_est_db)"]
    E --> F["StreamingEndpointer State Machine<br/>(onset=0.55, offset=0.35, barge_in=100ms)"]
```

### Verified Architecture & Runtime Contract (`EXP-VAD-001`, Tesla T4)

| Property | Measured Value (`results/telemetry/pulse_v1.json` & `shobdo-pulse-meta.json`) |
| :--- | :--- |
| **Backbone (`ShobdoPulseNet`)** | Input projection (`40 -> 48`, RMSNorm) + `3` Causal Gated TCN blocks (`d_model=48`, `conv_kernel=5`, `d_ff=192`, GLU + causal depthwise `Conv1d` + SiLU FFN) + MatMul-only Causal GRU (`gru_hidden=128`) + residual post-MLP (`128 -> 128 -> 48`) |
| **Parameters** | **`171,881`** (`0.17M`) |
| **Outputs & Heads** | `speech_prob [1,1]`, `endpoint_prob [1,1]`, `accent_logits [1,1,6]` (`standard_bd`, `standard_in`, `sylhet`, `chittagong`, `noakhali_barishal`, `non_speech`), `snr_est_db [1,1]` bounded `[-15, +35] dB`, `cache_out [1,704]` |
| **Audio Frontend** | `16 kHz` `20 ms` (`320` samples), `preemph=0.97`, Hann window (`320`), `512`-pt radix-2 FFT, `40` mel bins (`50-7600 Hz`), per-bin mean/inv-std locked in `shobdo-pulse-meta.json` |
| **Streaming Cache RAM** | **`2,816` bytes** (`2.75 KB`; `cache_in`/`cache_out` `[1, 704]` packing `cache_conv [3, 1, 48, 4]` + `cache_h [1, 128]`) |
| **Selective-INT8 ONNX Size** | **`262,750` B** (**`256.59 KB`** / `0.2627 MB`, vs `723,829` B FP32; strictly `< 500 KB` & `< 30 MB`) |
| **ONNX Graph & Op Audit** | IR / Opset `17`; **`402` nodes** (`17` `MatMulInteger`, `17` `DynamicQuantizeLinear`, `3` `Conv`, `4` `MatMul`, **`0` `ConvInteger`**, **`0` `MatMulNBits`**) |
| **Streaming Parity & Speed** | Frame-vs-batch max error **`5.72e-06`** (`5.7220458984375e-06`); 1T CPU **`0.5286 ms`/20 ms frame** (**`0.026428` RTF** / **`37.8x` real-time**) |
| **Endpointer & Barge-In State** | `StreamingEndpointer` hysteresis (`onset=0.55`, `offset=0.35`, `endpoint=0.65`, `min_speech_ms=120`, `hangover_ms=400`, `endpoint_fast_hangover_ms=160`, `barge_in_ms=100`) |
| **Training Objective** | `8,000` steps (`batch_size=32`, `lr=0.002`, `ema_decay=0.999`, loss `2.09527 -> 0.69044`, `2,694.48 s` on Tesla T4; `white`, `pink`, `babble`, `room_reverb` mixes) |
| **Release Gate Verification** | **`11/11` gates PASS** (`pulse_v1_gates.all_passed: true`) |
| **License** | Apache-2.0 (`100%` clean-room from scratch, `0` leakage) |

---

## Held-Out Multi-SNR Streaming VAD Benchmarks (`EXP-VAD-001`)

Evaluated across `646` strictly isolated held-out `google/fleurs` (`bn_in`) test recordings totaling **`350,430` causal `20 ms` frames** (`70,086` frames per SNR condition across `white`, `pink`, `babble`, and `room_reverb` noise):

| Condition | Held-Out Frames | AUROC (↑) | F1 (↑) | Precision (↑) | Recall (↑) | FAR (↓) | FRR (↓) | Frame Accuracy (↑) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Extreme Noise (`-5 dB`)** | `70,086` | `0.8953` | `0.8250` | `0.9133` | `0.7522` | `0.1100` | `0.2478` | `0.8065` |
| **Heavy Noise (`0 dB`)** | `70,086` | `0.9362` | `0.8700` | `0.9500` | `0.8025` | `0.0651` | `0.1975` | `0.8546` |
| **Moderate Noise (`+5 dB`)** | `70,086` | `0.9598` | `0.9053` | `0.9658` | `0.8519` | `0.0465` | `0.1481` | `0.8919` |
| **Clean Conversational (`+10 dB`)** | `70,086` | `0.9769` | `0.9267` | `0.9754` | `0.8827` | `0.0342` | `0.1173` | `0.9154` |
| **Studio / Near-Clean (`+20 dB`)** | `70,086` | `0.9799` | `0.9307` | `0.9818` | `0.8846` | `0.0253` | `0.1154` | `0.9201` |
| **Overall Aggregate** | **`350,430`** | **`0.9542`** | **`0.8922`** | **`0.9581`** | **`0.8348`** | **`0.0562`** | **`0.1652`** | **`0.8777`** |

- **Auxiliary Telemetry Heads:** Frame-level SNR regression achieves **`1.6563 dB` MAE** across `[-5, +20] dB`, and the 6-class acoustic accent/non-speech probe achieves **`49.60%` accuracy** (`0.496018`) inside `256.59 KB` (`shobdo-pulse-v1-int8.onnx`).
- **Full-Duplex Barge-In Integration:** When paired with [`ShobdoDuplexEngine`](../shobdo/duplex.py), `PulseONNX` supports zero-dependency pure-Python energy fallback (`fallback_mode=True`) as well as live `256.59 KB` INT8 execution, triggering TTS playback cancellation within `100 ms` (`5` frames) of sustained user speech onset.

---

## Training Data & Clean-Room Provenance

All corpora are tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`CC-BY-4.0` permissive datasets only; YouTube splits and non-commercial sources strictly excluded):

| Corpus | License | Role | Utterance Counts | Anti-Leakage Status |
| :--- | :---: | :--- | ---: | :--- |
| `SUST-CSE-Speech/SUBAK.KO` | `CC-BY-4.0` | `bn-BD` studio speech (YouTube excluded) | `4,000` train | `0` exact / `0` blocklist / `0` near-dup drops |
| `SPRINGLab/IndicTTS_Bengali` | `CC-BY-4.0` | `bn-IN` studio speech | `2,000` train | Strictly isolated from held-out eval |
| `google/fleurs` (`bn_in`) | `CC-BY-4.0` | Multi-speaker train + isolated test | `2,204` train / `646` test | Held-out test (`350,430` frames) isolated (`0` violations) |

---

## AutoResearch Trajectory & Known Limits

| Exp ID | Track | GPU / Budget | Primary Metric (`VAD AUROC ↑`) | ONNX Size | Decision | Honest Finding & Lesson |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `EXP-VAD-001` | `pulse` | Tesla T4 (`2,694.5 s`) | **`0.9542`** (`0.9769` @ 10 dB) | **`256.59 KB`** (`0.26 MB`) | **`KEEP` (Frontier)** | 3-block causal gated TCN + MatMul-GRU (`171,881` params, `2,816` B RAM, `0 ConvInteger`, `5.72e-06` parity) meets all `11/11` streaming VAD, endpointing, and real-time CPU (`37.8x` RT) gates. |

**Known Operational Limits:**
1. **Accent Head Is a Soft Routing Hint (`49.60%` 6-Class Accuracy):** Operating on `20 ms` causal acoustic frames (`d_model=48`) cannot match full-utterance lexical/text dialect classification; use Pulse's accent probability (`dialect_confidence_threshold=0.55`) only as a soft hint into `Sense <dialect>`, relying on Sense v2.3 (`86.10%` greedy / `88.00%` Beam-4) for authoritative regional identification.
2. **Low-SNR False Rejections (`24.78%` FRR at `-5 dB`):** Under heavy `-5 dB` babble or non-stationary noise, quiet Bangla onsets can drop below `onset_threshold=0.55`. Pair Pulse with [`Shobdo Clear v1.0`](MODEL_CARD_CLEAR.md) (`1.39 MB`, `+10.34 dB` SI-SDR at `-5 dB`) ahead of ASR transcription.
3. **Sample Rate Contract:** Native causal framing expects `16 kHz` mono PCM (`320`-sample frames). Arbitrary input rates are automatically resampled via `resample_fir`.

---

## Edge Deployment Snippets (Python, `ShobdoOmni`, CLI)

### Python (`PulseONNX`, `ShobdoOmni` & `ShobdoDuplexEngine`)
```python
import math
from shobdo import ShobdoDuplexEngine, ShobdoOmni
from shobdo_pulse import PulseONNX

# 1. Direct streaming VAD & segmenter (256.59 KB INT8 ONNX, 1 CPU thread)
pulse = PulseONNX("web/models/shobdo-pulse-v1-int8.onnx", threads=1)
pcm_16k = [0.2 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0) for i in range(8000)]
segments = pulse.detect_speech_segments(pcm_16k, sample_rate=16000)
print(segments)

# 2. Via unified 10-modality facade + full-duplex turn loop
omni = ShobdoOmni("web/models", threads=1)
frames = omni.pulse.process_chunk(pcm_16k, sample_rate=16000)
print(frames[0].to_dict())

duplex = ShobdoDuplexEngine(pulse=omni.pulse, ear=omni.ear, sense=omni.sense, voice=omni.voice)
```

```bash
# Inspect Pulse architecture/sizes or run streaming segment detection on a WAV file
shobdo pulse --json
shobdo pulse sample_16k.wav --model web/models --json
shobdo duplex --barge-in-test --json
```

---

## Ethical & Privacy Considerations

- **Always-On Zero-Cloud Microphone Gating:** Running a `256.59 KB` VAD strictly locally guarantees that ambient household or workplace audio never leaves the device before explicit user speech onset is detected.
- **Balanced Dialect Representation:** Training mixes both Bangladeshi (`SUBAK.KO`) and Indian (`IndicTTS_Bengali`, `FLEURS`) Bengali speakers to avoid over-triggering or premature endpointing on regional prosodic pauses.

---

## Artifact Manifest & SHA-256 Verification (`v1.0`, `EXP-VAD-001`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-pulse-v1-int8.onnx` | `262,750` B (`256.59 KB`) | `1074826a5ee7d7b77bc2962c3bd803af5999cdce6d843a471910e469e52605f1` |
| `shobdo-pulse-meta.json` | `2,618` B (`2.56 KB`) | `6d54944b9374e36eafbc0d699a43ce9e2d62e15f337dda14e18d1b070ec6b151` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Speech Corpora ([`data/provenance_registry.json`](../data/provenance_registry.json)):** `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0), `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), and `google/fleurs` (CC-BY-4.0).
