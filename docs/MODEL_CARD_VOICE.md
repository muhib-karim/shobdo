---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- text-to-speech
- tts
- bangla
- bengali
- source-filter
- onnx
- int8
- webassembly
- edge-ai
- acoustic-attention-paradox
datasets:
- SPRINGLab/IndicTTS_Bengali
- SUST-CSE-Speech/SUBAK.KO
base_model:
- n4ze3m/tiny-voca
metrics:
- cer
- wer
- per
---

# Model Card for Shobdo Voice (`v2.1` Multi-Locale Safe-INT8, `v2.0` & `v0.3`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_Safe--INT8-8.82_MB_Lite_%7C_9.48_MB_Pro-1D4ED8?style=flat-square" alt="8.82 MB Lite / 9.48 MB Pro Safe-INT8" />
  <img src="https://img.shields.io/badge/ConvInteger-0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/BanglaASR_PER-4.45%25_Pro_%7C_4.52%25_Lite_(Matched80)-C81D25?style=flat-square" alt="4.45% Pro / 4.52% Lite PER" />
  <img src="https://img.shields.io/badge/CPU_1T_Speed-50.2x_Lite_%7C_33.5x_Pro_RTF-9A5B13?style=flat-square" alt="50.2x Lite / 33.5x Pro RTF" />
</p>

**Shobdo Voice** (`v2.1` `EXP-VOICE-006 KEEP`, upgrading `v2.0` `EXP-VOICE-001b` `9.13 / 9.95 MB`, `6.02% / 5.00%` `N=160` PER vs Human `10.54%`) is a clean-room **Apache-2.0** family of ultra-compact **24 kHz Bengali & BN+EN neural text-to-speech (TTS)** models built for 100% local single-thread CPU, browser WebAssembly (`onnxruntime-web`), Android (`onnxruntime-android`), and iOS execution without a heavy neural vocoder. Every metric below is verified verbatim from committed release telemetry ([`results/telemetry/voice_v2.json`](../results/telemetry/voice_v2.json), [`results/telemetry/voice_v2_reeval.json`](../results/telemetry/voice_v2_reeval.json), [`results/telemetry/live_showcase_v1.json`](../results/telemetry/live_showcase_v1.json), [`results/telemetry/interp_deep_v1.json`](../results/telemetry/interp_deep_v1.json), [`results/telemetry/wave_c_release_eval.json`](../results/telemetry/wave_c_release_eval.json), [`web/assets/metrics.json`](../web/assets/metrics.json), and [`web/assets/inside_data.json`](../web/assets/inside_data.json)). For playable `.wav` outputs, spectrograms, and full cross-modal diagnostics, see **[Live Outputs Showcase](SHOWCASE_OUTPUTS.md)**.

<p align="center">
  <img src="charts/v2_voice_per.svg" alt="Shobdo Voice BanglaASR PER Comparison across Human Studio, Step-0 Transplant, v0.2/v0.3, and Voice v2.0 Safe-INT8" width="96%" />
</p>

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["Bangla / BN+EN Text + SSML-Lite"] --> B["shobdo_norm (10-Stage Deterministic Normalizer)"]
    B --> C["Phonology v2.0 (67-Symbol Schema v2 + Syllable Weight)"]
    C --> D["4-Block RoPE Token Encoder + Speaker/Locale FiLM"]
    D --> E["2-Layer Conv1d Duration & Pause Predictor"]
    E --> F["2-Block Frame Prosody Stack (log-F0, Voicing, Energy)"]
    F --> G["5-Block Acoustic Stack<br/>Pro-A SF+: RoPE Attn + DW-Conv + FFN<br/>Lite v2: 0 Attn + Dilated DW-Conv + SE-FiLM"]
    G --> H["6 FP32 DSP Source-Filter Projections<br/>(80+16 Harmonic + 32 Noise Cepstra)"]
    H --> I["Zero-Retrain Bangla DSP Polish + 24 kHz iSTFT"]
```

### Model Family Comparison (`v2.0` Shipped Safe-INT8 vs `v0.3` Legacy FP32)

| Property | Voice v2.0 Pro-A SF+ (`shobdo-voice-v2-pro-int8.onnx`) | Voice v2.0 Lite (`shobdo-voice-v2-lite-int8.onnx`) | Legacy v0.3 Full (`shobdo-voice-v0.1.onnx`) | Legacy v0.3 Lite SE-FiLM (`shobdo-voice-lite-v0.1.onnx`) |
| :--- | :--- | :--- | :--- | :--- |
| **Release Status** | **Shipped v1.0.0 Flagship** (`EXP-VOICE-001b`, NVIDIA L4) | **Shipped v1.0.0 Default Edge** (`EXP-VOICE-001b`, NVIDIA L4) | Legacy v0.3.0 (24.6k GAN SWA, `bn-IN`) | Legacy v0.3.0 (warm-pruned + 6k steps, `bn-IN`) |
| **Parameters** | **4,640,469** (`4.64M`) | **3,967,933** (`3.97M`) | **4,531,531** (`4.53M`) | **3,936,571** (`3.94M`; base pruned `3.79M` + SE-FiLM) |
| **Acoustic Self-Attention** | 5 blocks (`channels=192`, `heads=4`, RoPE) | **0 blocks** (dilated DW-conv `(2,4,8,4,2)` + masked O(T) SE-FiLM) | 5 blocks (`741,120` QKV/Out params = `16.4%`) | **0 blocks** (all 5 acoustic attentions + `norm1` removed) |
| **Symbol Schema** | Schema v2 (`67` symbols: `46` v1 + `18` EN + `oi~`, `ou~`, `<br>`) | Schema v2 (`67` symbols) + 10-stage `shobdo_norm` | Schema v1 (`46` symbols, `bn-IN` only) | Schema v1 (`46` symbols, `bn-IN` only) |
| **On-Disk ONNX Size** | **9.95 MB** (`9,947,394 B`, Safe-INT8, `2,833` ops) | **9.13 MB** (`9,130,998 B`, Safe-INT8, `2,297` ops) | **22.55 MB** (`22,549,382 B`, FP32; Safe-INT8 `9.84 MB`) | **20.07 MB** (`20,070,891 B`, FP32; Safe-INT8 `9.37 MB`) |
| **Quantization Contract** | Per-channel INT8 MatMul + **6 DSP nodes pinned FP32**, **0 `ConvInteger`** | Per-channel INT8 MatMul + **6 DSP nodes pinned FP32**, **0 `ConvInteger`** | FP32 reference (Safe-INT8 keeps 5 DSP ops FP32) | FP32 reference (Safe-INT8 keeps 10 DSP ops FP32) |
| **1-Thread CPU Speed** | **29.7x real-time** (L4 host; `28.37x` T4 / `17.03x` Wave C CPU) | **43.7x real-time** (L4 host; `42.01x` T4 / `30.20x` Wave C CPU) | **34.7x real-time** (`17.78 s` in `0.513 s`; 4T `11.9x`) | **45.3x real-time** (`17.70 s` in `0.391 s`, `+31%`; 4T `15.8x`) |
| **Voices & Locales** | 4 voices (`in_female`, `in_male`, `bd_female`, `bd_male`) | 4 voices (`in_female`, `in_male`, `bd_female`, `bd_male`) | 2 voices (`female`, `male`, `bn-IN`) | 2 voices (`female`, `male`, `bn-IN`) |
| **Untruncated PER (↓)** | **5.00%** (`bn-IN 5.13%`, `bn-BD 4.92%`, `N=160`) | **6.02%** (`bn-IN 5.87%`, `bn-BD 6.12%`, `N=160`) | `7.51%` (v0.1 20k) / `8.05%` (v0.2 24.6k SWA) | `7.81%` (v0.2 71.9% test) |
| **Sample Rate / Limits** | `24,000 Hz` mono / hop `256` / max `512` tokens / `3,000` frames (`32.0 s`) | `24,000 Hz` mono / hop `256` / max `512` tokens / `3,000` frames (`32.0 s`) | `24,000 Hz` mono / hop `256` / `32.0 s` | `24,000 Hz` mono / hop `256` / `32.0 s` |

- **Developed by:** Muhib Karim (`muhib-karim`).
- **Derived from:** `n4ze3m/tiny-voca` (Apache-2.0) 4.53M source-filter architecture and English weights (`tiny-voca.pt`), adapted via cross-lingual articulatory transplant and zero-retrain DSP `Polish` inspired by `77ethers/alpa` (Apache-2.0).
- **Frontend Parity:** Deterministic Standard Colloquial Bengali phonology (`shobdo_voice/text.py`, `web/src/phonology.js`, and `android/.../BanglaPhonology.kt`) is CI-verified 100% bit-for-bit identical across Python, JavaScript, and Kotlin (v1 fingerprint `c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d`).
- **Source-Filter Head & Bangla DSP `Polish`:** Two linear projections predict `80` causal + `16` anti-causal harmonic cepstral coefficients (`synth_fft=512`, `synth_hop=128`) and `32` noise cepstral coefficients (`noise_fft=256`, `noise_hop=64`). Zero-retrain `Polish` replaces high-frequency pulse harmonics with power-matched noise per phoneme class (sibilants/affricates `শ/ষ/স/চ` full-band noise; stops `< 1000.0 Hz`; open sonorants `< 4500.0 Hz`), applies 3-frame pitch smoothing, `1.6x` cepstral detail sharpening across bins `8..40`, `-15.0 dB` vowel noise cap, and `+4.0 dB` treble shelf (`2-5 kHz`).
- **SSML-Lite & Clause Streaming:** Voice v2.0 supports `<prosody>`, `<break>`, and `<emphasis>` tags (`shobdo_voice/ssml.py`, `web/src/ssml.js`) plus low-latency clause chunking with `16 ms` raised-cosine crossfades. Both Python and JS parsers enforce red-team hardened bounds (`rate` clamped to `[0.25, 2.5]`, non-finite `NaN`/`Inf` rejected fail-closed, `break_ms <= 5000 ms`, verified across `107/107` local cases with `0` open advisories in [`eval/redteam_suite.py`](../eval/redteam_suite.py)).

---

## Evaluation & Mechanistic Interpretability

### 1. Voice v2.0 Untruncated 4-Speaker Multi-Locale Evaluation (`results/telemetry/voice_v2_reeval.json`)

Evaluated on **`N=160` unseen held-out sentences** (`40` per voice across `in_female`, `in_male`, `bd_female`, `bd_male`) using independent `bangla-speech-processing/BanglaASR` (MIT) with untruncated decoding (`max_new_tokens=440`, resolving the Wave A `max_new_tokens=160` truncation artifact on longer `SUBAK.KO` sentences):

| System (Safe-INT8 ONNX vs Human Studio) | Overall PER (↓) | `bn-IN` PER | `bn-BD` PER | `in_male` | `in_female` | `bd_female` | `bd_male` | CER (↓) | WER (↓) | `ড়` Flap Acc | `ট` Retroflex | `ড` Retroflex |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Voice v2.0 Pro-A SF+ (`9.95 MB`)** | **5.00%** | **5.13%** | **4.92%** | **4.77%** | **5.48%** | **3.17%** | 6.74% | **10.33%** | **32.40%** | 70.49% | **89.96%** | **86.27%** |
| **Voice v2.0 Lite (`9.13 MB`)** | **6.02%** | 5.87% | 6.12% | 5.41% | 6.32% | 7.29% | **4.88%** | 10.37% | **32.40%** | 68.85% | 88.76% | 78.43% |
| Human Studio Reference (`IndicTTS` + `SUBAK.KO`) | 10.54% | 6.72% | 12.84% | 5.59% | 7.83% | 14.14% | 11.49% | 13.77% | 40.23% | **75.41%** | 87.15% | **86.27%** |

- **Safe-INT8 Quantization Drift (`voice_v2.json`, matched `N=80` slice, 6 DSP ops pinned FP32):** Pro-A SF+ **`+0.03%` PER** (`22.88% -> 22.91%` under legacy 160-tok cap), Lite v2 **`+0.08%` PER** (`22.95% -> 23.03%`), proving near-lossless `-56%` compression.
- **Secondary ASR Cross-Check (`openai/whisper-large-v3-turbo`, `N=160`):** Lite v2 Safe-INT8 achieves **`36.19%` PER** (beating Human studio reference **`42.92%` PER**; Pro-A **`43.23%` PER**). Whisper-turbo frequently code-switches into Devanagari script on Bengali speech, inflating raw CER/WER across both human and synthetic audio.
- **Objective DTW Acoustic Fidelity (`voice_v2.json`, `N=120` held-out clips):** Lite v2 achieves `mcd13_sptk_db = 31.308 dB` (`mel_l1 = 0.891`, `duration_mae = 10.95%`, `f0_err = 1.457 st`); Pro-A SF+ achieves `mcd13_sptk_db = 31.421 dB` (`mel_l1 = 0.909`, `duration_mae = 10.99%`, `f0_err = 1.448 st`).
- **Phonology v2.0 + `shobdo_norm` Alignment Lift (`n=240` held-out clips):** CTC forced-alignment acceptance improves **`75.83% -> 78.75%`** (`+2.92%`, paired bootstrap 95% CI `[+0.42%, +5.83%]`), and mean token probability rises `0.6232 -> 0.6311` (`p = 0.001`).

### 1b. Live 24 kHz Audio Samples & Acoustic Spectrograms (`results/telemetry/live_showcase_v1.json`)

Every 24 kHz PCM16 `.wav` clip below was synthesized live on **1 CPU thread** by the shipped `shobdo-voice-v2-pro-int8.onnx` (`9.95 MB`, `dry_run: false`) and committed directly to the repository (full gallery and Voice->Ear round-trip transcripts in **[`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md#1-live-voice-v20-24-khz-audio--acoustic-spectrograms)**):

<p align="center">
  <img src="charts/v2_live_voice_spectrogram.svg" alt="Shobdo Voice v2.0 Live 24 kHz Waveform, Mel-Spectrogram and F0 Pitch Contours across 4 Speakers" width="100%" />
</p>

| Speaker & Locale | Playable 24 kHz `.wav` | Exact Bangla Input | Phon v2 Tokens | Duration | Size | 1T Synth | Speed (RT) | Mean F0 (Min-Max Hz) | Peak / RMS / Voiced |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **BD Female** (`bn-BD`, Dhaka) | [voice_bd_female.wav](samples/audio/voice_bd_female.wav) | ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে। | `42` | `3.541 s` | `166.04 KB` (`170,028 B`) | `82.55 ms` | **`42.9x`** (`0.0233` RTF) | `287.9 Hz` (`162.7-410.5`) | `0.552` / `-18.42 dBFS` / `60.9%` |
| **BD Male** (`bn-BD`, Dhaka) | [voice_bd_male.wav](samples/audio/voice_bd_male.wav) | বাংলা ভাষা আমাদের গর্ব আর ভালোবাসার প্রতীক। | `48` | `4.441 s` | `208.21 KB` (`213,210 B`) | `117.19 ms` | **`37.9x`** (`0.0264` RTF) | `129.1 Hz` (`107.1-170.9`) | `0.896` / `-16.42 dBFS` / `59.4%` |
| **IN Female** (`bn-IN`, Kolkata) | [voice_in_female.wav](samples/audio/voice_in_female.wav) | কলকাতার সকালে গরম চায়ের গন্ধ মন ভরে দেয়। | `50` | `3.047 s` | `142.89 KB` (`146,322 B`) | `96.40 ms` | **`31.6x`** (`0.0316` RTF) | `218.5 Hz` (`112.7-374.4`) | `1.031` / `-16.45 dBFS` / `78.1%` |
| **IN Male** (`bn-IN`, Kolkata) | [voice_in_male.wav](samples/audio/voice_in_male.wav) | শব্দ সম্পূর্ণ অফলাইনে বাংলা কথা বলতে পারে। | `49` | `3.483 s` | `163.30 KB` (`167,224 B`) | `110.20 ms` | **`31.6x`** (`0.0316` RTF) | `148.6 Hz` (`99.9-334.3`) | `0.903` / `-17.83 dBFS` / `65.6%` |

### 2. Controlled `bn-IN` Ablations & Legacy `v0.1`--`v0.3` Progression (`140` Unseen `IndicTTS` Sentences)

<p align="center">
  <img src="charts/voice_ablation.svg" alt="Controlled Bengali Voice Ablations evaluated by BanglaASR" width="96%" />
</p>

| Checkpoint / Ablation | Sentences | PER (↓) | CER (↓) | WER (↓) | `ড়` flap (`51`) | `ট` retroflex (`141`) | `ড` retroflex (`31`) | `র` alveolar (`691`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Human studio recordings (`IndicTTS_Bengali`, v0.1 split) | 140 | 8.18% | 10.46% | 40.09% | 58.82% | 92.20% | 90.32% | 93.92% |
| Step 0: Articulatory transplant (`0` steps) | 140 | 36.84% | 71.58% | 173.94% | 43.14% | 59.57% | 70.97% | 22.72% |
| Ablation: Literal grapheme G2P (`3k` steps) | 140 | 9.23% | 11.63% | 39.94% | 52.94% | 86.52% | 54.84% | 96.09% |
| Ablation: Plain English copy start (`3k` steps) | 140 | 9.50% | 13.21% | 43.02% | 56.86% | 38.30% | 12.90% | 95.51% |
| Shobdo Voice spectral raw (`10k`, no Polish) | 140 | 7.93% | 10.88% | 38.65% | 54.90% | 91.49% | 80.65% | 95.51% |
| Shobdo Voice spectral + Bangla DSP `Polish` (`10k`) | 140 | 7.80% | 10.83% | 38.58% | 56.86% | 91.49% | 74.19% | 95.95% |
| Shobdo Voice adversarial GAN raw (`20k`) | 140 | **7.50%** | **10.20%** | **37.80%** | **64.71%** | **93.62%** | **83.87%** | 95.95% |
| **Shobdo Voice adversarial GAN + `Polish` (`20k`, v0.1)** | 140 | **7.51%** | 10.37% | 38.37% | 60.78% | 91.49% | **83.87%** | **96.09%** |
| Human studio recordings (`v0.2` expanded 71.9% test) | 140 | 8.60% | 10.94% | 40.49% | 62.50% | 89.73% | 90.32% | 93.63% |
| **Shobdo Voice Full 24.6k GAN SWA + `Polish` (`v0.3`)** | 140 | 8.05% | 11.55% | 39.20% | 62.50% | **91.78%** | 80.65% | **96.15%** |
| **Shobdo Voice Lite SE-FiLM (`v0.3`, `3.94M`, `45.3x` RTF)** | 140 | **7.81%** | **10.95%** | 38.77% | **64.58%** | 90.41% | 70.97% | 95.41% |

- **Articulatory Transplant Proof:** Omitting retroflex linear mixtures (`ablation_plain_3k`: `ট = 0.70*t + 0.30*ɹ`, `ড = 0.70*d + 0.30*ɹ`, `ড় = 0.60*ɾ + 0.40*ɹ`, nasal `V~ = 0.75*V + 0.25*ŋ`) collapses `ট` to `38.30%` and `ড` to `12.90%`, versus `91.49%` and `83.87%` with articulatory seeding.
- **v0.3 80-Clip Studio DTW Acoustics:** `shobdo_lite_sefilm_v02` (`3.94M`, `20.07 MB`) achieves MCD `33.153 dB`, MR-STFT `2.790`, Mel L1 `1.600`, Duration MAE `8.81%`, Voiced F0 `0.907 st`, beating Full 24.6k GAN SWA (`33.537 dB`, `2.816`, `1.608`, `9.06%`, `0.938 st`) on all 5 metrics.
- **v0.3 Safe-INT8 Audit:** Full FP32 `22.55 MB` (`34.7x` 1T / `11.9x` 4T, PER `10.51%`) -> Safe-INT8 `9.84 MB` (`-56.4%`, `34.0x` 1T / `14.8x` 4T, PER `10.59%`, `dPER +0.08%`). Lite FP32 `20.07 MB` (`45.3x` 1T / `15.8x` 4T, PER `10.23%`) -> Safe-INT8 `9.37 MB` (`-53.3%`, `44.3x` 1T / `20.6x` 4T, PER `10.27%`, `dPER +0.04%`).
- **v0.1 Per-Voice (`shobdo_v02_gan_polish`):** `male` (`n=70`) `5.81%` PER / `8.17%` CER / `33.19%` WER (`ড়` `68.97%`, `ট` `90.67%`, `ড` `82.35%`); `female` (`n=70`) `9.12%` PER / `12.40%` CER / `43.47%` WER (`ড়` `50.00%`, `ট` `92.42%`, `ড` `85.71%`).

### 3. Mechanistic Interpretability: Acoustic Attention Paradox, Lesion Sweeps & Embedding Geometry

<p align="center">
  <img src="charts/v2_interp_lesion.svg" alt="Voice v2 Sublayer Lesion Sweep" width="48%" />
  <img src="charts/phoneme_pca.svg" alt="Learned 46-Phoneme Embedding Geometry 2D PCA" width="48%" />
</p>

<p align="center">
  <img src="charts/layer_lesion_sweep.svg" alt="22-Point Per-Block Sublayer Lesion Sweep across all 11 Transformer Blocks" width="96%" />
</p>

| Study / Intervention | Scope | Baseline PER | Lesioned PER | Delta / Key Mechanistic Finding |
| :--- | :--- | ---: | ---: | :--- |
| **v0.2 Acoustic Attention Paradox** (`inside_data.json`) | Mute ALL 5 acoustic self-attentions (`741,120` params = `16.4%`) | **10.99%** | **12.27%** | **`+1.28%`** (`CER 15.23% -> 16.32%`, `WER 42.79% -> 47.68%`) |
| **v0.2 Conv+FFN Control** (`inside_data.json`) | Mute acoustic blocks 1--3 Conv + FFN | **10.99%** | **20.22%** | **`+9.23%`** (`7.2x` asymmetry; directly motivates `acoustic_attention=False` in Lite) |
| **Voice v2.0 Encoder Attention Lesion** (`n=60`, `voice_v2.json`) | Mute token-encoder self-attentions | **6.21%** | 5.84% | Aggregate PER stays flat, but **`retroflex_d` (`ড`) plunges `-35.30 pp`** (`88.24% -> 52.94%`) |
| **Voice v2.0 Acoustic Conv+FFN Lesion** (`n=60`, `voice_v2.json`) | Mute acoustic blocks 1--3 Conv + FFN | **6.21%** | **10.93%** | **`+4.72 pp`** aggregate PER jump (`retroflex_d` drops to `47.06%`) |

- **Why Safe-INT8 Must Pin DSP, Prosody & Speaker-FiLM Nodes in FP32 (`EXP-INTERP-001` + `EXP-VOICE-004` Hardening):** Weight-spectrum profiling across all 95 matrices in Voice v2.0 Lite (`9.13 MB`, `46` FP32-retained vs `49` quantized) and 94 matrices in Voice v2.0 Pro-A SF+ (`9.95 MB`, `43` FP32-retained vs `51` quantized) in [`results/telemetry/interp_deep_v1.json`](../results/telemetry/interp_deep_v1.json) proves that the FP32-retained DSP layers peak at **`137.1 dB`** dynamic range (**`2.85x`** the theoretical `48.16 dB` 8-bit uniform quantization ceiling, `+88.94 dB` excess, max excess kurtosis `104.77`, FP32 mean dynamic range `50.75 dB` Lite / `50.43 dB` Pro). By contrast, all quantized Transformer `MatMul` layers stay cleanly bounded at `<= 45.44 dB` (Lite, mean `42.66 dB`) and `<= 45.34 dB` (Pro, mean `42.59 dB`), preserving `83.41%` (Lite) and `83.40%` (Pro) mean Roy-Vetterli effective rank. After `EXP-VOICE-004` showed Pro Safe-INT8 drifting just `+0.01 pp` while Lite INT8 drifted `+0.24 pp` (tripping the `<= 0.15 pp` gate), [`shobdo_voice/quantize.py`](../shobdo_voice/quantize.py) was hardened to pin **`prosody_head`, `prosody_projection`, `frame_position`, `speaker_film`, and `ap_head`** in FP32 alongside the DSP vocoder nodes (`harmonic`, `noise`, `flap_gate`) for all v2.1+ Safe-INT8 exports (`exp_voice_005_a100`). Multi-thread edge scaling (`1T / 2T / 4T`) confirms **`1T` is the optimal edge sweet spot** (`voice_v2_lite`: `110.54 ms` 1T vs `115.92 ms` 2T / `258.09 ms` 4T; `voice_v2_pro`: `149.02 ms` 1T vs `371.90 ms` 2T / `368.91 ms` 4T).
- **Roy-Vetterli Effective Rank Anatomy:** In v0.3 (`49` matrices `>= 4,096` params), `tokens.weight` (`46x192`) uses `36.1 / 46` (`78.5%`) and all matrices span `69.1%`--`94.7%`. In Voice v2.0 (`voice_v2.json`), `tokens.weight` (`67x192`) achieves `50.54 / 67` (`75.4%`), `vocoder.harmonic.weight` achieves `70.40 / 98` (`71.8%`), and encoder FFN expand layers achieve `92.6%`--`93.3%`.
- **Articulatory Embedding Separation (`tokens.weight`, Step 0 -> Trained `v0.2-gan`):** `ট/ত` (`w/t`) `5.541 -> 6.805`, `ড/দ` (`q/d`) `5.620 -> 6.612`, `আঁ/আ` (`a~/a`) `5.001 -> 6.167`, `অঁ/অ` (`O~/O`) `4.621 -> 5.119`, `ড়/র` (`R/r`) `7.294 -> 7.222`, `অ/ও` `16.105 -> 15.673`, `এ/অ্যা` `17.063 -> 16.420`.
- **Bangla DSP `Polish` Spectral Comb Ripple Reduction (dB, lower = less metallic buzz):** `0.1-1 kHz`: `9.22 -> 9.03 dB` (`-0.19 dB`), `1-2.5 kHz`: `7.37 -> 7.27 dB`, `2.5-5 kHz`: `6.85 -> 6.82 dB`, `5-9 kHz`: `6.92 -> 6.83 dB`.

---

## Training Data & Clean-Room Provenance

All corpora are tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`Apache-2.0`, `MIT`, `CC0-1.0`, `CC-BY-4.0` only; zero `CC-BY-SA`, `CC-BY-NC`, or YouTube scrapes).

| Corpus / Asset | License | Role & Provenance Hygiene | Volume & Splits |
| :--- | :---: | :--- | :--- |
| `SPRINGLab/IndicTTS_Bengali` | `CC-BY-4.0` | `bn-IN` studio speech (`in_female`, `in_male`). **Fixed upstream metadata bug (`shobdo_voice/indictts.py`):** all `12,852` Parquet rows have `gender='male'` in upstream metadata; true gender is recovered strictly from `utterance_id`. | `12,556` clean clips (`11,562` train / `489` val / `505` test via SHA-256 sentence hash, `0` cross-speaker text leakage) |
| `SUST-CSE-Speech/SUBAK.KO` | `CC-BY-4.0` | Clean studio `bn-BD` speech (`bd_female`, `bd_male`; 12 h YT split strictly excluded). Balanced with `IndicTTS` via `SpeakerBalancedBucketSampler`. | Voice v2.0 total accepted: **`10,582` train (`18.69 h`)**: `in_male 5,145`, `in_female 3,483`, `bd_female 1,467`, `bd_male 487`; `526` val; `540` test |
| `facebook/wav2vec2-lv-60-espeak-cv-ft` | `Apache-2.0` | Offline CTC forced aligner ONLY (pinned rev `ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4`; zero aligner weights in released models). | Raised `IndicTTS` train yield from `2,647` (`22.9%` naive grapheme) -> `7,176` (`62.1%` v0.1) -> **`8,270` (`71.5%` v0.2, `3.12x`)** |
| `n4ze3m/tiny-voca` | `Apache-2.0` | Base 4.53M English source-filter weights for articulatory transplant (`shobdo_voice/transplant.py`) and 18 appended English phones (`46..63`). | Zero-leakage cross-lingual warm start |

---

## Failure Modes, AutoResearch Trajectory & Known Limits

| Exp ID | Track | GPU / Budget | Primary Metric (`PER ↓`) | ONNX MB | Decision | Honest Finding & Lesson |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `EXP-VOICE-000` | `voice` | NVIDIA L4 (`3,600 s`) | `7.81%` | `22.55 MB` | `BASELINE` | Shobdo Voice v0.2 GAN baseline (`bn-IN`, Schema v1 FP32). |
| `EXP-VOICE-001` | `voice` | NVIDIA L4 (`10,091.5 s`) | `7.81%` (`bn-IN`) | `9.95 MB` | `KEEP` | Multi-locale 4-speaker Voice v2.0 (`18.69 h`, Lite `9.13 MB` + Pro-A `9.95 MB`, `+2.92%` alignment lift). Exposed `BanglaASR` `max_new_tokens=160` truncation on long `bn-BD` clips. |
| `EXP-VOICE-001b` | `voice` | Tesla T4 (`876.7 s`) | **`5.00%`** | **`9.95 MB`** | **`KEEP` (Frontier)** | Untruncated Dual-ASR re-eval (`max_new_tokens=440`, `N=160`): Pro-A **`5.00%`** (`bd_female 3.17%`), Lite **`6.02%`**, both beating Human studio speech (`10.54%`). |
| `EXP-VOICE-002` | `voice` | Tesla T4 (`9,577.6 s`) | `5.04%` | `9.95 MB` | **`DISCARD`** | Pure single-speaker `SUBAK.KO` (`d9`/`d1`, `f0_iqr ~ 1.0 st`, `218/227` clips) + decoupled GAN + boosted nasal/flap/margin + Tail SWA improved `bn-IN` (`5.87% -> 5.49%` Lite, `5.13% -> 5.07%` Pro) and cut `f0_err` to `0.703 st`, reaching `5.04%` Pro Safe-INT8 in 5.6k T4 steps -- but missed the `5.00%` L4 frontier due to the smaller `bn-BD` pool and `5` Whisper-turbo replacement chars; `EXP-VOICE-001b` frontier preserved. |
| `EXP-VOICE-003` | `voice` | Tesla T4 (`9,738.1 s`) | `6.95%` | `9.95 MB` | **`DISCARD`** | Multi-studio `bn-BD` expansion (`bd_female` `959` clips `d9+d12+c4+d3` + pure `bd_male` `d1` `289` clips, Tail SWA) cut Lite FP32 PER to `5.76%` (`-0.34 pp` vs `EXP-VOICE-002`; `4.98%` Lite Safe-INT8; `bd_male 3.85%`), but 4-speaker female cluster dilution regressed Pro-A Safe-INT8 (`6.95%` vs `5.00%` L4 frontier) and triggered `lite_delta_per` (`+0.29`); `EXP-VOICE-001b` frontier preserved. |
| `EXP-VOICE-004` | `voice` | NVIDIA L4 (`8,002.4 s`) | `5.15%` | `9.95 MB` | **`DISCARD`** | Pure single-speaker `d9`/`d1` (`365`/`388` clips, `9,207` Lite / `8,522` Pro L4 steps) + **RFC-3629 8-state UTF-8 `LogitsProcessor` + beam-3 loop retry** eliminated all `U+FFFD` decoding corruption (**`0` repl chars** across both ASRs, rescuing `11` loops), halved `F0` pitch error (`1.457 -> 0.679 st`), cut `MCD-13` `-2.55 dB` (`28.76 dB`), and set new Lite FP32 (`5.52%`, `44.9x` RT) & Pro `bn-IN` (`4.86%`, `+0.01 pp` Pro INT8 drift) records -- but Pro Safe-INT8 (`5.15%`) missed the `5.00%` frontier and Lite INT8 drift (`+0.24 pp`) tripped the `<= 0.15 pp` gate; `EXP-VOICE-001b` frontier preserved and FP32 prosody/FiLM Safe-INT8 guard added for `EXP-VOICE-005`. |

> **FP32 Prosody/FiLM Safe-INT8 Guard (`EXP-VOICE-004` -> `EXP-VOICE-005`):** Shipped v2.0 (`EXP-VOICE-001b`) preserves near-lossless Safe-INT8 (`+0.03 pp` Pro / `+0.08 pp` Lite) by pinning the 6 source-filter DSP nodes (`harmonic`, `noise`, `flap_gate`). Because `EXP-VOICE-004` revealed that high-step Lite quantization drift (`+0.24 pp` vs `+0.01 pp` on Pro) originates in compact prosody/conditioning projections, [`shobdo_voice/quantize.py`](../shobdo_voice/quantize.py) now excludes `prosody_head`, `prosody_projection`, `frame_position`, `speaker_film`, and `ap_head` from INT8 dynamic quantization alongside DSP ops for the full-convergence `exp_voice_005_a100` preset (`18k` Lite / `16k` Pro steps).

**Known Operational Limits:**
1. **Hard-Contrast Residual Confusions (`v0.3` 10x10 audit, `140` sentences):** High recall on `s` (`100.0%`), `a` (`99.6%`), `r` (`99.4%`), `t` (`98.7%`), `S` (`98.5%`), `d` (`98.3%`), `w` (`95.7%`), and `q` (`83.3%`), while nasal vowel `a~ -> a` (`16/23`, `69.6%`) and retroflex flap `R -> r` (`14/44`, `31.8%`) remain the primary residual confusions.
2. **Automated ASR Metrics != Human Listening MOS:** Lower ASR PER/CER verifies intelligibility and phonemic contrast fidelity, not subjective expressiveness or studio warmth.
3. **Rule-Based Schwa Exceptions & Length Cap:** Rare archaic Sanskritic compounds or foreign proper nouns can mispredict medial schwa deletion; single-pass ONNX synthesis caps at `512` phoneme tokens / `3,000` frames (`32.0 s`), requiring sentence/clause chunking for long documents.
4. **Speaker Hour Imbalance:** `IndicTTS` provides ~10.05 h male vs ~5.01 h female speech, and `SUBAK.KO` accepted `bd_female` (`1,467`) outnumbers `bd_male` (`487`).

---

## Edge Deployment Snippets (Python, Browser JS/WASM, Android Kotlin)

### Python (`shobdo` SDK & CLI)
```python
from shobdo import VoiceONNX

voice = VoiceONNX("web/models/shobdo-voice-v2-lite-int8.onnx", threads=1)
voice.speak_to_wav(
    "বাড়ি আর বারি, কাঁটা আর কাটা। আজকে ৳১,২৫০ খরচ হয়েছে।",
    "minimal_pairs.wav",
    voice="bd_female",
    speed=1.0,
)
```
```bash
pip install -e ".[onnx]"
# Verify SHA-256, <30 MB caps, 0 ConvInteger, and live shobdo_norm / Phonology v2 / SSML-Lite probes
shobdo doctor
shobdo-voice "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির।" --voice bd_female --output tagore.wav
```

*More live examples and playable `.wav` outputs: [`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md) | Research synthesis: [`docs/RESEARCH_ATLAS.md`](RESEARCH_ATLAS.md).*

### Browser WebAssembly (`onnxruntime-web`, 0 Server Calls)
```javascript
import { ShobdoVoiceEngine } from "./web/src/onnx_voice.js";

const engine = new ShobdoVoiceEngine("./web/models");
const { pcm, sampleRate } = await engine.synthesize(
  "আমি বাংলায় গান গাই।",
  { voice: "bd_female", speed: 1.0, variant: "v2-lite-int8" },
);
```

### Android / Kotlin (`onnxruntime-android`)
```kotlin
import dev.shobdo.BanglaPhonology
import dev.shobdo.VoiceEngine
import java.io.File

VoiceEngine(File(modelsDir, "shobdo-voice-v2-lite-int8.onnx"), threads = 2).use { engine ->
    val (tokenIds, weights) = BanglaPhonology.encodeV2("বাংলা ভাষায় অফলাইন কণ্ঠস্বর।")
    val voiceIdx = VoiceEngine.resolveVoiceIndex("bd_female")
    val pcm24k: FloatArray = engine.speakIds(tokenIds, weights, voiceIdx = voiceIdx, speed = 1.0f)
}
```

---

## Ethical & Dialectal Considerations

- **No Voice Cloning or Impersonation:** All released models lock onto fixed public studio speakers (`4` voices in v2.0, `2` in v0.3) with zero speaker-embedding cloning encoder, mitigating deepfake misuse.
- **Cross-Border Dialectal Equity (`bn-IN` & `bn-BD`):** Training explicitly balances Standard Indian Bengali (`IndicTTS`) and Standard Bangladeshi Bengali (`SUBAK.KO`), achieving near-identical intelligibility across locales (`5.13%` `bn-IN` vs `4.92%` `bn-BD` PER on Pro-A). Informal sub-regional prosody (e.g., Sylheti, Chittagonian, Noakhali accents) remains out of scope for neutral studio TTS.
- **Offline Accessibility:** Sub-10 MB Safe-INT8 weights enable private screen readers and Bangla educational tools on low-RAM phones and offline school Chromebooks without cloud telemetry.

---

## Artifact Manifest & SHA-256 Verification (`v2.1` Promoted `EXP-VOICE-006`)

| File | Variant | Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `shobdo-voice-v2-lite-int8.onnx` | v2.1 Lite Safe-INT8 (`EXP-VOICE-006`, `50.2x` RT, `4.52%` Matched80 / `5.43%` FP32 PER) | `8,824,154` B (`8.82 MB`) | `eac613b6acdfe2fa09bd5f997296b0ff1741e7d85c457e84338fafd04ac45cc0` |
| `shobdo-voice-v2-lite-int8.json` | v2.1 Lite Metadata | `1,804` B | `d01d70499eabf2705830f1a9e331966954d7c0324331d2692597363e034ebf00` |
| `shobdo-voice-v2-pro-int8.onnx` | v2.1 Pro-A SF+ Safe-INT8 (`EXP-VOICE-006`, `33.5x` RT, `4.45%` Matched80 / `4.61%` FP32 PER) | `9,478,200` B (`9.48 MB`) | `d7ef35a91e49db2d5f41f73839b051091c1a6dd20b8dc5e1af719ce26554d95c` |
| `shobdo-voice-v2-pro-int8.json` | v2.1 Pro-A Metadata | `1,801` B | `f8256177d7dd3366c6a2293f8aaf971f4572fefe71b52f1be74363da11d1b5c3` |
| `shobdo-voice-v0.1.onnx` | v0.3 Full FP32 (Legacy) | `22,549,382` B (`22.55 MB`) | `9c2fa63905a434b3a9507edfd9118d153f1824a89929054fc4cfd3a57121ef78` |
| `shobdo-voice-v0.1.json` | v0.3 Full Metadata | `922` B | `267117ac698b9079b28db862d7288a72b040d622561737cc1a5702ad401b0fc2` |
| `shobdo-voice-lite-v0.1.onnx` | v0.3 Lite FP32 (Legacy) | `20,070,891` B (`20.07 MB`) | `2678eba9a9b001fab2e5426828b83cdac9075a0b96c228f25984b54f18b12425` |
| `shobdo-voice-lite-v0.1.json` | v0.3 Lite Metadata | `921` B | `0de57a28e31c942d3b5643a4e4c691aa6b4dbfd94404648754816ec8cb5abbff` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Upstream Credits ([`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)):** `n4ze3m/tiny-voca` (Apache-2.0), `77ethers/alpa` (Apache-2.0), `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0), `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0, offline aligner only), `bangla-speech-processing/BanglaASR` and `openai/whisper-large-v3-turbo` (MIT, evaluation only).
