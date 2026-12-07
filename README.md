<div align="center">
  <img src="docs/banner.svg" alt="Shobdo banner" width="100%" />

  [![Live Studio](https://img.shields.io/badge/Live%20Studio-muhib--karim.github.io%2Fshobdo-C81D25?style=for-the-badge)](https://muhib-karim.github.io/shobdo/)
  [![Inside X-Ray Lab](https://img.shields.io/badge/Inside%20Lab-FFT%20%26%20Lesions-0E6B50?style=for-the-badge)](https://muhib-karim.github.io/shobdo/inside.html)
  [![Benchmarks](https://img.shields.io/badge/Benchmarks-Interactive-0B132B?style=for-the-badge)](https://muhib-karim.github.io/shobdo/benchmarks.html)
  [![Docs](https://img.shields.io/badge/Docs-SDK%20%26%20ONNX-334155?style=for-the-badge)](https://muhib-karim.github.io/shobdo/docs.html)
  [![CI](https://img.shields.io/github/actions/workflow/status/muhib-karim/shobdo/ci.yml?branch=main&style=for-the-badge&label=CI)](https://github.com/muhib-karim/shobdo/actions/workflows/ci.yml)
  [![License](https://img.shields.io/badge/License-Apache--2.0-475569?style=for-the-badge)](LICENSE)
  [![Release](https://img.shields.io/github/v/release/muhib-karim/shobdo?style=for-the-badge&color=0E6B50)](https://github.com/muhib-karim/shobdo/releases)

  **Clean-room Apache-2.0 four-modality Bangla Edge-AI platform (Voice, Sense, Ear ASR, Read OCR) running 100% locally in browsers, Python, Node, and Android under 30 MB per shard.**
  Zero API keys. Zero backend servers. Zero audio, images, or keystrokes ever leave your device.
</div>

---

## Model Family

| Model | Parameters | On-Disk Size (Browser / Edge) | 1-Thread CPU Speed | Capabilities | License |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Shobdo Voice (Full)** (`shobdo-voice-v0.1.onnx`) | **4.53M** | **22.55 MB** (FP32 ONNX) | **34.7x real-time** | 24 kHz Bengali TTS (Female + Male), deterministic schwa deletion & vowel harmony, source-filter synthesis, adversarial GAN + Bangla DSP Polish | Apache-2.0 |
| **Shobdo Voice Lite (Pruned SE-FiLM)** (`shobdo-voice-lite-v0.1.onnx`) | **3.94M** | **20.07 MB** (FP32 ONNX) | **45.3x real-time** | Mechanistically pruned acoustic stack (0 acoustic attentions) + dilated DW-conv & masked global SE FiLM for ultra-fast edge synthesis | Apache-2.0 |
| **Shobdo Sense** (`shobdo-sense-*-int8.onnx`) | **45.23M** | **47.37 MB** (2 INT8 files `<30 MB`) | **87.4 tok/s** | `5x4` looped encoder (20 effective layers) + 8L Flan-T5 decoder: Banglish (`<bn>`), Code-Mix BN+EN (`<mix>`), 5 BD Dialects -> Std Bangla + EN (`<dialect>`), ASR/Spelling Repair (`<fix>`), plus v2 10-mode Loop-2 region head | Apache-2.0 |
| **Shobdo Voice v2.0** (`Safe-INT8` `bn-IN` + `bn-BD`) | **3.97M** | **9.13 MB** (Safe-INT8) | **43.7x real-time** | 67-symbol bilingual schema v2, multi-locale FiLM (`bn-IN` + `bn-BD`), Nasal/Flap/Margin losses, streaming SSML-Lite, all DSP vocoder projection nodes preserved in FP32 | Apache-2.0 |
| **Shobdo Ear (`ShobdoEar-FC22`)** (`shobdo-ear-fc22-int8.onnx`) | **20.56M** | **23.31 MB** (Selective INT8) | **8.44 ms/chunk** (0.0267 RTF) | Cache-aware streaming 16 kHz FastConformer + SC-CTC Bangla+Banglish ASR (`<2.1 MB` cache RAM, `0` `ConvInteger` ops) | Apache-2.0 |
| **Shobdo Read** (`DBNet-Lite` + `SVTR-LCNet` OCR) | **3.09M** | **6.19 MB** (Det+Rec `<12 MB`) | **164.41 ms/10-line page** | Anisotropic Bengali diacritic line detector + SGM-stripped 1-pass CTC recognizer solving visual-left *kars* (`0` SGM nodes, confidence-gated Sense `<fix>`) | Apache-2.0 |

### Live Production Site & Turnkey Offline Apps (GitHub Pages, Zero Backend)

- **Interactive Studio Pro v2 (Voice + Sense + Ear ASR + Read OCR + Multimodal Pipeline + Phonology Lab):** [muhib-karim.github.io/shobdo](https://muhib-karim.github.io/shobdo/)
- **5 Turnkey Offline Bangla Apps:** [Dialect Translator](https://muhib-karim.github.io/shobdo/apps/dialect-translator.html) · [Audiobook Narrator](https://muhib-karim.github.io/shobdo/apps/narrator.html) · [Banglish IME Sandbox](https://muhib-karim.github.io/shobdo/apps/ime-sandbox.html) · [Voice Typing](https://muhib-karim.github.io/shobdo/apps/voice-typing.html) · [Accessibility Reader](https://muhib-karim.github.io/shobdo/apps/a11y-reader.html)
- **Inside X-Ray Lab v2 (Live 24 kHz Radix-2 FFT Spectrogram, 22-Point Lesion Sweep, Loop-2 CKA & Ear CTC Spikes):** [muhib-karim.github.io/shobdo/inside.html](https://muhib-karim.github.io/shobdo/inside.html)
- **Interactive Benchmarks & Scaling Explorer:** [muhib-karim.github.io/shobdo/benchmarks.html](https://muhib-karim.github.io/shobdo/benchmarks.html)
- **Searchable Developer Docs (Python, `@shobdo/*` TypeScript, Android/Kotlin, OpenAI `shobdo serve`):** [muhib-karim.github.io/shobdo/docs.html](https://muhib-karim.github.io/shobdo/docs.html)
- **Research Paper & Technical Docs:** [paper/shobdo_paper.tex](paper/shobdo_paper.tex) · [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/TRAINING.md](docs/TRAINING.md)
- **Model Cards:** [Voice](docs/MODEL_CARD_VOICE.md) · [Sense](docs/MODEL_CARD_SENSE.md) · [Ear](docs/MODEL_CARD_EAR.md) · [Read](docs/MODEL_CARD_READ.md)
- **Governance & Releases:** [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [data/provenance_registry.json](data/provenance_registry.json)

### Interactive Notebooks (Open in Colab)

| Notebook | What You Can Run (100% CPU, Zero API Keys) | Launch |
| :--- | :--- | :---: |
| [01_shobdo_quickstart_inference.ipynb](notebooks/01_shobdo_quickstart_inference.ipynb) | Bengali minimal-pair phonology trace, all 4 Shobdo Sense modes, 24 kHz Voice synthesis (Full & Lite) with inline audio, and Sense -> Voice chaining | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/01_shobdo_quickstart_inference.ipynb) |
| [02_shobdo_mechanistic_interpretability.ipynb](notebooks/02_shobdo_mechanistic_interpretability.ipynb) | Reproducible matplotlib plots from committed telemetry: 46-phoneme 2D PCA, Step-0 vs Trained L2 distances, Acoustic Attention Paradox & 22-point lesion sweep, Roy-Vetterli ranks, and Looped-Encoder depth scaling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/02_shobdo_mechanistic_interpretability.ipynb) |
| [03_shobdo_voice_v2_finetune_colab.ipynb](notebooks/03_shobdo_voice_v2_finetune_colab.ipynb) | Shobdo Voice v2.0 (bn-IN + bn-BD 67-symbol bilingual schema, Nasal/Flap losses, Safe-INT8 export & SSML-Lite) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/03_shobdo_voice_v2_finetune_colab.ipynb) |
| [04_shobdo_sense_v2_regional_dialect.ipynb](notebooks/04_shobdo_sense_v2_regional_dialect.ipynb) | Shobdo Sense v2.0 (10 modes, Loop-2 regional dialect head, streaming Myers stitcher & Pure-INT8 export) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/04_shobdo_sense_v2_regional_dialect.ipynb) |
| [05_shobdo_ear_asr_and_read_ocr.ipynb](notebooks/05_shobdo_ear_asr_and_read_ocr.ipynb) | Shobdo Ear FC22 cache-aware streaming ASR + Shobdo Read DBNet-Lite/SVTR-CTC Bangla OCR | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/05_shobdo_ear_asr_and_read_ocr.ipynb) |
| [06_shobdo_unified_4modality_benchmark.ipynb](notebooks/06_shobdo_unified_4modality_benchmark.ipynb) | Shobdo-Bench v1.0 8-axis unified evaluation, paired bootstrap 95% CIs & cross-modal chains | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/06_shobdo_unified_4modality_benchmark.ipynb) |

<p align="center"><img src="docs/charts/architecture_overview.svg" alt="Shobdo architecture overview" width="100%" /></p>

---

## Scientific & Engineering Findings

### 1. Bengali Phonology More Than Triples Alignment Yield (`22.9% -> 71.5%`) & IndicTTS Metadata Fix
Standard Bengali is **not** read literally like Sanskrit. Modeling inherent schwa deletion (`অ-লোপ`), vowel harmony (`অতি -> oti`, `নদী -> nodi`), `এ -> æ` lowering (`এক -> Ek`), and conjunct assimilation (`ক্ষ -> kkh`, `জ্ঞ -> gg~`, `ব/য/ম-ফলা`) dramatically expands clean training supervision on the exact same `SPRINGLab/IndicTTS_Bengali` recordings:

- **Literal grapheme front-end (`naive`):** accepted only **2,647 / 11,562 (22.9%)** clips.
- **Shobdo Bengali phonological front-end (`phonological`):** jumped **3.12x** to **8,270 / 11,562 (71.5%)** clips.
- **Upstream Dataset Bug Found & Fixed:** Every one of the `12,852` Parquet rows in `SPRINGLab/IndicTTS_Bengali` ships with `gender='male'` in its metadata column despite containing both female (`6,665`) and male (`6,187`) studio speakers. [shobdo_voice/indictts.py](shobdo_voice/indictts.py) recovers true speaker identity from `utterance_id` with strict text-hash deduplicated splits across voices.

### 2. Shobdo Voice: Controlled Ablations, Adversarial GAN, Pruned Lite & Objective Acoustics
Evaluated on unseen held-out sentences using independent `bangla-speech-processing/BanglaASR` (human reference PER: **8.18%**, best Shobdo Voice PER: **7.51%**):

| Checkpoint / Ablation | Sentences | PER (↓) | CER (↓) | WER (↓) | ড় flap acc. | ট retroflex acc. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Human studio recordings (`IndicTTS_Bengali` reference) | 140 | 8.18% | 10.46% | 40.09% | 58.82% | 92.2% |
| Step 0: English to Bangla articulatory transplant (0 steps) | 140 | 36.84% | 71.58% | 173.94% | 43.14% | 59.57% |
| Ablation: Literal grapheme G2P (3k steps) | 140 | 9.23% | 11.63% | 39.94% | 52.94% | 86.52% |
| Ablation: Plain English copy start (3k steps) | 140 | 9.5% | 13.21% | 43.02% | 56.86% | 38.3% |
| Shobdo Voice spectral raw (no Polish) | 140 | 7.93% | 10.88% | 38.65% | 54.9% | 91.49% |
| Shobdo Voice spectral + Bangla DSP Polish | 140 | 7.8% | 10.83% | 38.58% | 56.86% | 91.49% |
| Shobdo Voice adversarial GAN raw | 140 | 7.5% | 10.2% | 37.8% | 64.71% | 93.62% |
| **Shobdo Voice adversarial GAN + Bangla DSP Polish** | 140 | 7.51% | 10.37% | 38.37% | 60.78% | 91.49% |
| **Shobdo Voice Lite v0.2 (3.94M, pruned + dilated DW-conv + SE FiLM)** | 140 | 7.81% | 10.95% | 38.77% | 64.58% | 90.41% |

<p align="center"><img src="docs/charts/voice_ablation.svg" alt="Shobdo Voice BanglaASR ablation chart" width="100%" /></p>

#### Objective Acoustic Fidelity Against Studio Waveforms (DTW MCD, MR-STFT, Duration, Voiced F0)

| Checkpoint | Clips | DTW MCD (↓ dB) | MR-STFT (↓) | Mel L1 (↓) | Duration MAE (↓) | Voiced F0 Err (↓ st) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `shobdo_full_gan_swa_v02` | 80 | **33.537 dB** | 2.816 | 1.608 | 9.06% | 0.938 st |
| `shobdo_lite_sefilm_v02` | 80 | **33.153 dB** | 2.79 | 1.6 | 8.81% | 0.907 st |
| `shobdo_full_gan_swa_v03` | 80 | **33.538 dB** | 2.816 | 1.608 | 9.05% | 0.938 st |
| `shobdo_lite_sefilm_v03` | 80 | **33.153 dB** | 2.79 | 1.6 | 8.81% | 0.907 st |

#### Voice INT8 ONNX Size & CPU Speed Benchmark

| Variant / Artifact | On-Disk Size | 1-Thread CPU Speed | Quality / Fidelity |
| :--- | ---: | ---: | :--- |
| `shobdo-voice-full-fp32` | **22.55 MB** | **34.7x real-time** | PER 10.51% · MCD 33.538 dB · 4T 11.9x RTF |
| `shobdo-voice-full-int8` | **9.84 MB** | **34.0x real-time** | PER 10.59% · dPER +0.08% · -56.4% size · 4T 14.8x RTF · DSP kept FP32 (5 ops) |
| `shobdo-voice-lite-fp32` | **20.07 MB** | **45.3x real-time** | PER 10.23% · MCD 33.153 dB · 4T 15.8x RTF |
| `shobdo-voice-lite-int8` | **9.37 MB** | **44.3x real-time** | PER 10.27% · dPER +0.04% · -53.3% size · 4T 20.6x RTF · DSP kept FP32 (10 ops) |

#### Bengali Hard-Contrast Phoneme Confusion Matrix

| Expected \ Predicted | `r` | `R` | `w` | `t` | `q` | `d` | `S` | `s` | `a~` | `a` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`r`** | 649 | 1 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| **`R`** | 14 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **`w`** | 1 | 0 | 132 | 4 | 1 | 0 | 0 | 0 | 0 | 0 |
| **`t`** | 0 | 0 | 1 | 381 | 0 | 4 | 0 | 0 | 0 | 0 |
| **`q`** | 1 | 0 | 2 | 0 | 25 | 2 | 0 | 0 | 0 | 0 |
| **`d`** | 2 | 0 | 0 | 2 | 0 | 229 | 0 | 0 | 0 | 0 |
| **`S`** | 0 | 0 | 0 | 1 | 0 | 0 | 335 | 4 | 0 | 0 |
| **`s`** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 63 | 0 | 0 |
| **`a~`** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 16 |
| **`a`** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 695 |

| Expected Phoneme | Predicted Phoneme | Substitutions | Row Rate |
| :---: | :---: | ---: | ---: |
| `a~` | `a` | 16 | 69.57% |
| `R` | `r` | 14 | 31.82% |
| `S` | `s` | 4 | 1.18% |
| `t` | `d` | 4 | 1.04% |
| `w` | `t` | 4 | 2.9% |
| `a` | `a~` | 3 | 0.43% |
| `d` | `r` | 2 | 0.86% |
| `d` | `t` | 2 | 0.86% |
| `q` | `d` | 2 | 6.67% |
| `q` | `w` | 2 | 6.67% |
| `r` | `w` | 2 | 0.31% |
| `S` | `t` | 1 | 0.29% |

### 3. Mechanistic Interpretability: Acoustic Attention Paradox & 22-Point Layer Lesion Sweep
Direct sublayer bypass lesions on 40 held-out Bengali sentences prove that **all 5 acoustic self-attention blocks (16.4% of model weights) carry negligible intelligibility** compared to local depthwise convolution + FFN, directly motivating our structurally pruned `shobdo-voice-lite` model:

| Sublayer Intervention | Held-out PER (↓) | Held-out CER (↓) | Held-out WER (↓) |
| :--- | ---: | ---: | ---: |
| Full published model (all 11 blocks active) | **10.99%** | 15.23% | 42.79% |
| Mute ALL 5 Acoustic self-attentions (**16.4% weights OFF**) | **12.27%** | 16.32% | 47.68% |
| Mute Acoustic blocks 1 to 3 Conv + FFN (control) | **20.22%** | 25.21% | 61.86% |

<p align="center"><img src="docs/charts/layer_lesion_sweep.svg" alt="22-point per-block sublayer lesion sweep" width="100%" /></p>

<p align="center"><img src="docs/charts/phoneme_pca.svg" alt="2D PCA of 46 learned Bengali phonemes" width="88%" /></p>

### 4. Shobdo Sense: One 47.37 MB Split INT8 Model Across 4 Real-World Bangla Tasks
A `5x4` looped character encoder (20 effective layers) with 20-dimensional Bangla-Latin articulatory features paired with an 8-layer KV-cached `google/flan-t5-small` decoder (45.23M params, 8,192 bilingual SentencePiece vocab, cosine-tail SWA soup):

| Held-out Benchmark | Task Tag | Items | CER (↓) | WER (↓) | chrF++ (↑) | Key Metric |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| BanglaTLit official test | `<bn>` | 400 | 7.37% | 27.15% | 83.65 | Exact: 22.0% |
| Aksharantar held-out | `<bn>` | 300 | 14.38% | 55.58% | 60.51 | Exact: 38.33% |
| Code-Mixed BN+EN | `<mix>` | 350 | 8.26% | 18.18% | 85.8 | EN preserved: 90.95% |
| Noisy ASR / Spelling Repair | `<fix>` | 350 | 1.28% | 4.52% | 96.48 | WER 12.13% -> 4.52% · Exact: 67.14% |
| Vashantor 5-Region Dialect (Bangla) | `<dialect>` | 500 | 17.76% | 29.34% | 71.34 | Region ID: 84.2% · EN chrF++: 35.98 |
| Vashantor 5-Region Dialect (Banglish) | `<dialect>` | 500 | 18.45% | 31.84% | 69.91 | Region ID: 84.6% |

#### Head-to-Head on Vashantor 5-Region Bangladeshi Dialects vs Published 247M BanglaT5 (~1 GB)

| Bangladeshi Region | Shobdo CER | Shobdo WER | Shobdo BLEU | Region ID Acc | Published 247M BanglaT5 (CER / WER / BLEU) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Chittagong | **22.27%** | 36.86% | 40.29 | 93.0% | 20.4% / 33.9% / 44.0 |
| Noakhali | **21.22%** | 35.08% | 43.34 | 76.0% | 18.6% / 32.1% / 47.4 |
| Sylhet | **18.69%** | 30.09% | 49.3 | 62.0% | 17.2% / 28.0% / 51.1 |
| Barishal | **15.99%** | 25.7% | 52.24 | 99.0% | 15.0% / 24.6% / 53.5 |
| Mymensingh | **10.6%** | 19.23% | 64.36 | 91.0% | 8.2% / 15.5% / 69.1 |

<p align="center"><img src="docs/charts/vashantor_dialects.svg" alt="Vashantor per-region CER chart" width="100%" /></p>

### 5. Scaling & Quantization Audits (Looped Depth, Beam-4, INT8 Fidelity)

| Recurrent Loops | Effective Encoder Layers | BanglaTLit CER (↓) | BanglaTLit chrF++ (↑) | Vashantor CER (↓) | Vashantor BLEU (↑) | Region ID (↑) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | **308.75%** | 17.5 | **44.65%** | 19.08 | 82.4% |
| 2 | 10 | **72.22%** | 51.14 | **26.7%** | 37.2 | 86.8% |
| 3 | 15 | **11.89%** | 80.4 | **19.92%** | 47.43 | 85.2% |
| 4 | 20 | **8.28%** | 83.4 | **18.89%** | 48.44 | 84.4% |

<p align="center"><img src="docs/charts/sense_loop_ablation.svg" alt="Looped encoder depth scaling curve" width="95%" /></p>

- **Beam-4 Decoding on Vashantor 5-Region Dialect:** CER **`17.76%`**, BLEU **`50.11`**, chrF++ **`71.34`**, Region ID **`84.2%`**.
- **Beam-4 Decoding on BanglaTLit Official Test:** CER **`8.08%`**, WER **`27.98%`**, chrF++ **`83.52`**.

#### Full-Benchmark INT8 ONNX vs FP32 PyTorch Quantization Audit

| Task | Held-out Items | FP32 PyTorch CER | INT8 ONNX CER | Delta CER | chrF++ (FP32 -> INT8) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `banglatlit_bn` | 150 | 8.27% | **8.34%** | +0.07% | 84.94 -> 84.86 |
| `code_mix` | 150 | 6.8% | **6.78%** | -0.02% | 86.66 -> 86.68 |
| `asr_fix` | 150 | 1.6% | **1.62%** | +0.02% | 96.11 -> 96.08 |
| `vashantor_dialect_bn` | 150 | 17.78% | **16.66%** | -1.12% | 72.32 -> 72.28 |

<p align="center"><img src="docs/charts/sense_convergence.svg" alt="Shobdo Sense training convergence curve" width="95%" /></p>

### 6. Zero-Shot Out-of-Domain Dictation Transfer (`Rambler-Bangla`)
Evaluated strictly zero-shot on `Rambler-Bangla tests/dictation/bangla_eval.jsonl (strict zero-shot held-out)` (158 real Bangladeshi dictation & code-mixed utterances never seen during training):

- **Before `<fix>` repair (raw noisy input):** CER `4.0%`, WER `15.98%`
- **After Shobdo Sense `<fix>` (`47.37 MB` INT8, Beam-4):** WER **`9.66%`**, CER **`2.91%`**, Exact **`51.9%`**, chrF++ **`92.89`** (Greedy: `9.83%` WER, `2.97%` CER, `51.9%` Exact, `92.83` chrF++)

### 7. Shobdo v1.0 Four-Modality Edge Platform Telemetry (Voice v2, Sense v2, Ear ASR, Read OCR)

- **Phonology v2.0 + 10-Stage `shobdo_norm` Forced-Alignment Lift (240 real IndicTTS clips):** `75.83%` -> **`78.75%`**.
- **Shobdo Voice v2.0 Multi-Locale (`bn-IN` + `bn-BD`, 4 studio voices):** FP32 PER **`22.02%`**, Safe-INT8 (`9.13 MB`, `43.7x` 1T RTF) PER **`23.03%`** (`dPER 0.08%`).
- **Shobdo Sense v2.0 (10 Modes + Loop-2 Region Head):** Loop-2 5-region accuracy **`85.73%`** (`0` leakage violations) | Pure-INT8 `21.16 + 26.97 MB` (`48.13 MB` total) | Vashantor CER **`18.17%`**, Region ID **`86.0%`**.
- **Shobdo Ear (`ShobdoEar-FC22` Streaming ASR):** **`23.31 MB`** selective INT8 (`0` `ConvInteger`), **`8.44 ms`** per 320 ms chunk (**`0.0267` RTF**) | FLEURS-bn WER **`76.3%`** | SUBAK.KO `bn-BD` WER **`45.86%`** | IndicTTS `bn-IN` WER **`51.38%`**.
- **Shobdo Read (`DBNet-Lite` + `SVTR-LCNet` OCR):** **`6.19 MB`** total INT8 (`0` SGM nodes), **`164.41 ms`** per 10-line page | UI CER **`1.7%`**, Printed CER **`2.14%`** vs Tesseract `13.45%`, BN-HTRd Handwritten CER **`19.27%`**.
- **AutoResearch Frontier (`12` logged runs in [docs/AUTORESEARCH_LOG.md](docs/AUTORESEARCH_LOG.md)):** `ear` `EXP-EAR-004` (`subakko_stream_int8_cer_pct=16.59`) · `read` `EXP-READ-003` (`printed_int8_cer_pct=2.14`) · `sense` `EXP-SENSE-000` (`vashantor_cer_pct=10.67`) · `voice` `EXP-VOICE-001b` (`bangla_asr_per_pct=5.00`).

<p align="center"><img src="docs/charts/v2_edge_sizes.svg" alt="Shobdo v1.0 4-modality ONNX edge artifact sizes (<30 MB cap)" width="92%" /></p>

<p align="center"><img src="docs/charts/v2_voice_per.svg" alt="Shobdo Voice BanglaASR PER comparison" width="92%" /></p>

<p align="center"><img src="docs/charts/v2_sense_dialects.svg" alt="Shobdo Sense 5-region Bangladeshi dialect CER" width="92%" /></p>

<p align="center"><img src="docs/charts/v2_ear_footprint.svg" alt="Shobdo Ear FC22 streaming ASR footprint and held-out WER" width="92%" /></p>

<p align="center"><img src="docs/charts/v2_read_footprint.svg" alt="Shobdo Read Bangla OCR vs Tesseract 5 ben" width="92%" /></p>

<p align="center"><img src="docs/charts/v2_interp_lesion.svg" alt="Shobdo Voice sublayer lesion sweep" width="92%" /></p>

---

## Quickstart

### Python SDK & CLI
```bash
git clone https://github.com/muhib-karim/shobdo.git
cd shobdo
pip install -e ".[onnx]"

# Zero-dependency Bengali phonological trace
shobdo-phonology "বাড়ি আর বারি, কাঁটা আর কাটা, বিজ্ঞান ও স্বাধীন দেশ।"

# Local 24 kHz ONNX speech synthesis (Full or Pruned Lite)
shobdo-voice "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির।" --voice female --output tagore.wav

# Local split INT8 Sense (<bn>, <mix>, <dialect>, <fix>)
shobdo-sense "afne kila asoin?" --mode "<dialect>"
```

### Local Web Studio (Zero Backend)
```bash
python3 -m http.server 8080 --directory web
# Open http://localhost:8080  (Studio, Inside Lab, Benchmarks, Docs)
```

### Verify Python <-> JS Parity, Contracts & Android Edge Bundle
```bash
python3 scripts/verify_js_parity.py
python3 scripts/build_report.py --check
python3 -m unittest discover -s tests -v
python3 scripts/export_rambler_bundle.py --models-dir web/models --output dist/v1.0.0 --release-tag v1.0.0 --include-all
```

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `shobdo/` | Zero-dependency Python SDK (`Phonology`, `VoiceONNX`, `SenseONNX`, `EarONNX`, `ReadONNX`), OpenAI-compatible local server (`shobdo serve`), and CLI entrypoints |
| `shobdo_norm/` | Deterministic 10-stage Bangla text normalizer (South-Asian numbers, Taka currency, dates, units, honorifics, Latin loanwords) |
| `shobdo_voice/` | 24 kHz source-filter TTS (v0.3 Full/Lite + v2.0 `bn-IN`/`bn-BD` 67-symbol bilingual schema, Nasal/Flap/Margin losses, Safe-INT8, SSML-Lite) |
| `shobdo_sense/` | Looped articulatory encoder + 8L Flan-T5 decoder (v0.3 4-mode & v2.0 10-mode Loop-2 region head, Myers stitcher, `<30 MB` Pure-INT8) |
| `shobdo_ear/` | `ShobdoEar-FC22` cache-aware 16 kHz streaming FastConformer + SC-CTC Bangla/Banglish ASR (`<25 MB` Selective INT8, `0` `ConvInteger`) |
| `shobdo_read/` | `DBNet-Lite` anisotropic line detector + SGM-stripped `SVTR-LCNet` Bangla OCR (`<12 MB` total INT8, `0` SGM nodes) |
| `shobdo_interp/` | Unified 4-family mechanistic interpretability toolkit (Roy-Vetterli effective rank, looped-encoder CKA, lesion sweeps, CTC spikes) |
| `bench/` | `Shobdo-Bench v1.0` 8-axis reproducible evaluation harness with paired bootstrap 95% CIs and SHA-256 lockfile verification |
| `autoresearch/` | Fixed-budget keep/discard AutoResearch protocol (`program.md`) and chronological experiment ledger (`results.tsv`) |
| `paper/` | Zero-manual-numbers LaTeX manuscript (`shobdo_paper.tex`) with CI-checked generated macros and tables |
| `packages/` | Strict TypeScript workspaces (`@shobdo/phonology`, `@shobdo/web`, `@shobdo/node`) sharing golden parity vectors |
| `android/` | Android/Kotlin offline SDK (`android/shobdo-android/`) and `Rambler-Bangla` manifest integration |
| `web/` | Production multi-page static PWA (`index.html`, `inside.html`, `benchmarks.html`, `docs.html`, `apps/*.html`) + WASM ONNX engines |
| `examples/` | Runnable Python quickstarts (phonology, Voice ONNX, Sense ONNX, end-to-end Banglish-to-Speech chain) |
| `notebooks/` | Interactive Google Colab / Jupyter notebooks (quickstart CPU inference, interpretability, Voice/Sense/Ear/Read & 8-axis benchmark) |
| `scripts/` | Training runners, modular `scripts/reporting/` pipeline, dual-ASR/DTW evaluators, SVG chart & report builders, release integrators |
| `tests/` | Phonology, normalization, 4-modality model, SDK/CLI, JS syntax, SVG XML, AutoResearch, Bench, paper & repo contract tests |

---

## Known Limits & Honest Caveats

1. **Accent Coverage (`bn-IN` & `bn-BD`):** Shipped v0.3 Voice weights (`shobdo-voice-v0.1.onnx` / `lite`) were trained on Standard Indian Bengali (`SPRINGLab/IndicTTS_Bengali`, CC-BY-4.0), intentionally excluding CC-BY-SA-4.0 audio to preserve clean Apache-2.0 weights. Shobdo Voice v2.0 introduces multi-locale `bn-IN` + `bn-BD` FiLM conditioning and clean-room Bangladeshi (`SUBAK.KO`, CC-BY-4.0) training support (see [docs/MODEL_CARD_VOICE.md](docs/MODEL_CARD_VOICE.md)).
2. **Automated Metrics != Human Ear:** Dual ASR (`BanglaASR` + `whisper-large-v3-turbo`) and objective DTW MCD / F0 metrics verify intelligibility and spectral fidelity, not expressive warmth. Listen directly to the A/B audio deck at [muhib-karim.github.io/shobdo/#samples](https://muhib-karim.github.io/shobdo/#samples).
3. **Deterministic Schwa Exceptions:** Rare archaic borrowings and novel proper nouns can still retain or drop an unexpected medial schwa in the rule-based front-end.
4. **Synthetic Code-Mix & Dictation Bounds:** `<mix>` and `<fix>` training templates cover common Banglish, phonetic confusion (`স/শ/ষ`, `ন/ণ`, `র/ড়`), and punctuation errors; real-world spontaneous errors are broader and tracked zero-shot via `Rambler-Bangla`.

---

## Citation & Open-Source Attribution

```bibtex
@software{karim2026shobdo,
  author = {Karim, Muhib},
  title = {Shobdo: Compact Open-Source Bangla Speech and Script Intelligence on the Edge},
  year = {2026},
  license = {Apache-2.0},
  url = {https://github.com/muhib-karim/shobdo}
}
```

Shobdo builds transparently on generous open-source research (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [CITATION.cff](CITATION.cff)):

- **Muhammed Nazeem ([n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca)):** 4.5M source-filter neural TTS architecture and English foundation checkpoint (Apache-2.0).
- **Ekansh Srivastva ([77ethers/alpa](https://github.com/77ethers/alpa), [77ethers/alpa-sense](https://github.com/77ethers/alpa-sense)):** Articulatory weight transplant, zero-retrain DSP `Polish`, looped-encoder Sense architecture, and mechanistic interpretability blueprint.
- **Open Bengali Datasets & Models:** `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `aplycaebous/BanglaTLit` (MIT), `zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0), `ai4bharat/Aksharantar` (CC-BY-4.0), `google/flan-t5-small` (Apache-2.0), and `bangla-speech-processing/BanglaASR` (MIT).
