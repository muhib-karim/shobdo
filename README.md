<div align="center">
  <img src="docs/banner.svg" alt="Shobdo banner" width="100%" />

  [![Live Studio](https://img.shields.io/badge/Live%20Studio-muhib--karim.github.io%2Fshobdo-C81D25?style=for-the-badge)](https://muhib-karim.github.io/shobdo/)
  [![Inside X-Ray Lab](https://img.shields.io/badge/Inside%20Lab-FFT%20%26%20Lesions-0E6B50?style=for-the-badge)](https://muhib-karim.github.io/shobdo/inside.html)
  [![Benchmarks](https://img.shields.io/badge/Benchmarks-Interactive-0B132B?style=for-the-badge)](https://muhib-karim.github.io/shobdo/benchmarks.html)
  [![Docs](https://img.shields.io/badge/Docs-SDK%20%26%20ONNX-334155?style=for-the-badge)](https://muhib-karim.github.io/shobdo/docs.html)
  [![CI](https://img.shields.io/github/actions/workflow/status/muhib-karim/shobdo/ci.yml?branch=main&style=for-the-badge&label=CI)](https://github.com/muhib-karim/shobdo/actions/workflows/ci.yml)
  [![License](https://img.shields.io/badge/License-Apache--2.0-475569?style=for-the-badge)](LICENSE)
  [![Release](https://img.shields.io/github/v/release/muhib-karim/shobdo?style=for-the-badge&color=0E6B50)](https://github.com/muhib-karim/shobdo/releases)

  **Open-source Bangla speech and script intelligence running 100% locally in browsers, Python, and Android.**
  Zero API keys. Zero backend servers. Zero audio or keystrokes ever leave your device.
</div>

---

## Model Family

| Model | Parameters | On-Disk Size (Browser / Edge) | 1-Thread CPU Speed | Capabilities | License |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Shobdo Voice (Full)** (`shobdo-voice-v0.1.onnx`) | **4.53M** | **22.55 MB** (FP32 ONNX) | **36.1x real-time** | 24 kHz Bengali TTS (Female + Male), deterministic schwa deletion & vowel harmony, source-filter synthesis, adversarial GAN + Bangla DSP Polish | Apache-2.0 |
| **Shobdo Voice Lite (Pruned SE-FiLM)** (`shobdo-voice-lite-v0.1.onnx`) | **3.94M** | **20.07 MB** (FP32 ONNX) | **45.1x real-time** | Mechanistically pruned acoustic stack (0 acoustic attentions) + dilated DW-conv & masked global SE FiLM for ultra-fast edge synthesis | Apache-2.0 |
| **Shobdo Sense** (`shobdo-sense-*-int8.onnx`) | **45.23M** | **47.28 MB** (2 INT8 files `<30 MB`) | **70.8 tok/s** | `5x4` looped encoder (20 effective layers) + 8L Flan-T5 decoder: Banglish (`<bn>`), Code-Mix BN+EN (`<mix>`), 5 BD Dialects -> Std Bangla + EN (`<dialect>`), ASR/Spelling Repair (`<fix>`) | Apache-2.0 |

### Live Production Site (GitHub Pages, Same-Origin Zero-CORS Models)

- **Interactive Studio (Voice + Sense + Live Sense-to-Voice Chain + Phonology Lab):** [muhib-karim.github.io/shobdo](https://muhib-karim.github.io/shobdo/)
- **Inside X-Ray Lab (Live 24 kHz Radix-2 FFT Spectrogram, 22-Point Lesion Sweep & 46-Phoneme PCA):** [muhib-karim.github.io/shobdo/inside.html](https://muhib-karim.github.io/shobdo/inside.html)
- **Interactive Benchmarks & Scaling Explorer:** [muhib-karim.github.io/shobdo/benchmarks.html](https://muhib-karim.github.io/shobdo/benchmarks.html)
- **Developer SDK, Browser ESM & Android Docs:** [muhib-karim.github.io/shobdo/docs.html](https://muhib-karim.github.io/shobdo/docs.html)
- **Complete Technical Report:** [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/TRAINING.md](docs/TRAINING.md)
- **Model Cards:** [docs/MODEL_CARD_VOICE.md](docs/MODEL_CARD_VOICE.md) · [docs/MODEL_CARD_SENSE.md](docs/MODEL_CARD_SENSE.md)
- **Governance & Releases:** [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

### Interactive Notebooks (Open in Colab)

| Notebook | What You Can Run (100% CPU, Zero API Keys) | Launch |
| :--- | :--- | :---: |
| [01_shobdo_quickstart_inference.ipynb](notebooks/01_shobdo_quickstart_inference.ipynb) | Bengali minimal-pair phonology trace, all 4 Shobdo Sense modes, 24 kHz Voice synthesis (Full & Lite) with inline audio, and Sense -> Voice chaining | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/01_shobdo_quickstart_inference.ipynb) |
| [02_shobdo_mechanistic_interpretability.ipynb](notebooks/02_shobdo_mechanistic_interpretability.ipynb) | Reproducible matplotlib plots from committed telemetry: 46-phoneme 2D PCA, Step-0 vs Trained L2 distances, Acoustic Attention Paradox & 22-point lesion sweep, Roy-Vetterli ranks, and Looped-Encoder depth scaling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/02_shobdo_mechanistic_interpretability.ipynb) |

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

### 3. Mechanistic Interpretability: Acoustic Attention Paradox & 22-Point Layer Lesion Sweep
Direct sublayer bypass lesions on 40 held-out Bengali sentences prove that **all 5 acoustic self-attention blocks (16.4% of model weights) carry negligible intelligibility** compared to local depthwise convolution + FFN, directly motivating our structurally pruned `shobdo-voice-lite` model:

| Sublayer Intervention | Held-out PER (↓) | Held-out CER (↓) | Held-out WER (↓) |
| :--- | ---: | ---: | ---: |
| Full published model (all 11 blocks active) | **9.61%** | 12.6% | 40.59% |
| Mute ALL 5 Acoustic self-attentions (**16.4% weights OFF**) | **10.37%** | 13.93% | 41.34% |
| Mute Acoustic blocks 1 to 3 Conv + FFN (control) | **17.41%** | 23.17% | 59.9% |

<p align="center"><img src="docs/charts/phoneme_pca.svg" alt="2D PCA of 46 learned Bengali phonemes" width="88%" /></p>

### 4. Shobdo Sense: One 47.28 MB Split INT8 Model Across 4 Real-World Bangla Tasks
A `5x4` looped character encoder (20 effective layers) with 20-dimensional Bangla-Latin articulatory features paired with an 8-layer KV-cached `google/flan-t5-small` decoder (45.23M params, 8,192 bilingual SentencePiece vocab, cosine-tail SWA soup):

| Held-out Benchmark | Task Tag | Items | CER (↓) | WER (↓) | chrF++ (↑) | Key Metric |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| BanglaTLit official test | `<bn>` | 400 | 7.79% | 29.3% | 81.54 | Exact: 22.75% |
| Aksharantar held-out | `<bn>` | 300 | 15.43% | 58.81% | 59.5 | Exact: 33.67% |
| Code-Mixed BN+EN | `<mix>` | 350 | 5.86% | 15.22% | 87.64 | EN preserved: 91.6% |
| Noisy ASR / Spelling Repair | `<fix>` | 350 | 1.44% | 4.06% | 96.68 | WER 13.06% -> 4.06% · Exact: 75.43% |
| Vashantor 5-Region Dialect (Bangla) | `<dialect>` | 500 | 17.13% | 29.01% | 72.08 | Region ID: 84.0% · EN chrF++: 36.93 |
| Vashantor 5-Region Dialect (Banglish) | `<dialect>` | 500 | 17.62% | 29.57% | 71.1 | Region ID: 85.4% |

#### Head-to-Head on Vashantor 5-Region Bangladeshi Dialects vs Published 247M BanglaT5 (~1 GB)

| Bangladeshi Region | Shobdo CER | Shobdo WER | Shobdo BLEU | Region ID Acc | Published 247M BanglaT5 (CER / WER / BLEU) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Chittagong | **22.58%** | 37.38% | 40.49 | 92.0% | 20.4% / 33.9% / 44.0 |
| Noakhali | **19.52%** | 34.44% | 44.86 | 80.0% | 18.6% / 32.1% / 47.4 |
| Sylhet | **17.23%** | 28.23% | 48.03 | 59.0% | 17.2% / 28.0% / 51.1 |
| Barishal | **15.04%** | 24.32% | 54.76 | 94.0% | 15.0% / 24.6% / 53.5 |
| Mymensingh | **11.29%** | 20.81% | 63.16 | 95.0% | 8.2% / 15.5% / 69.1 |

<p align="center"><img src="docs/charts/vashantor_dialects.svg" alt="Vashantor per-region CER chart" width="100%" /></p>

### 5. Scaling & Quantization Audits (Looped Depth, Beam-4, INT8 Fidelity)

| Recurrent Loops | Effective Encoder Layers | BanglaTLit CER (↓) | BanglaTLit chrF++ (↑) | Vashantor CER (↓) | Vashantor BLEU (↑) | Region ID (↑) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | **291.24%** | 17.22 | **42.22%** | 19.07 | 80.0% |
| 2 | 10 | **60.86%** | 50.55 | **26.04%** | 38.09 | 84.0% |
| 3 | 15 | **13.68%** | 78.45 | **20.44%** | 46.05 | 84.0% |
| 4 | 20 | **8.65%** | 81.11 | **18.65%** | 47.73 | 84.4% |

<p align="center"><img src="docs/charts/sense_loop_ablation.svg" alt="Looped encoder depth scaling curve" width="95%" /></p>

- **Beam-4 Decoding on Vashantor 5-Region Dialect:** CER **`17.13%`**, BLEU **`50.47`**, chrF++ **`72.08`**, Region ID **`84.0%`**.
- **Beam-4 Decoding on BanglaTLit Official Test:** CER **`8.5%`**, WER **`29.33%`**, chrF++ **`81.27`**.

#### Full-Benchmark INT8 ONNX vs FP32 PyTorch Quantization Audit

| Task | Held-out Items | FP32 PyTorch CER | INT8 ONNX CER | Delta CER | chrF++ (FP32 -> INT8) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `banglatlit_bn` | 150 | 9.3% | **9.31%** | +0.01% | 81.42 -> 81.57 |
| `code_mix` | 150 | 6.98% | **6.78%** | -0.20% | 87.07 -> 87.39 |
| `asr_fix` | 150 | 1.72% | **1.92%** | +0.20% | 95.91 -> 95.65 |
| `vashantor_dialect_bn` | 150 | 17.27% | **18.45%** | +1.18% | 71.97 -> 70.25 |

### 6. Zero-Shot Out-of-Domain Dictation Transfer (`Rambler-Bangla`)
Evaluated strictly zero-shot on `Rambler-Bangla tests/dictation/bangla_eval.jsonl (strict zero-shot held-out)` (158 real Bangladeshi dictation & code-mixed utterances never seen during training):

- **Before `<fix>` repair (raw noisy input):** CER `4.0%`, WER `15.98%`
- **After Shobdo Sense `<fix>` (`47.28 MB` INT8):** WER **`10.51%`**, CER `3.25%`, Exact **`51.27%`**, chrF++ **`92.03`**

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
python3 scripts/export_rambler_bundle.py --models-dir web/models --output dist/v0.2.0 --release-tag v0.2.0
```

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `shobdo/` | Unified Python SDK (`Phonology`, `VoiceONNX`, `SenseONNX`) and CLI entrypoints |
| `shobdo_voice/` | 4.53M / 3.94M Lite source-filter TTS architecture, Bengali phonology, CTC aligner, GAN trainer, ONNX exporter |
| `shobdo_sense/` | Looped articulatory encoder + 8L Flan-T5 decoder, R-Drop/SWA trainer, Beam-4, `<30 MB` INT8 ONNX exporter |
| `web/` | Production multi-page static site (`index.html`, `inside.html`, `benchmarks.html`, `docs.html`) + WASM ONNX engines |
| `examples/` | Runnable Python quickstarts (phonology, Voice ONNX, Sense ONNX, end-to-end Banglish-to-Speech chain) |
| `notebooks/` | Interactive Google Colab / Jupyter notebooks (quickstart CPU inference & mechanistic interpretability telemetry) |
| `scripts/` | Extreme training runners, Dual-ASR + DTW MCD acoustic evaluators, SVG chart & report generators, Android bundler |
| `tests/` | Phonology, Sense front-end, SDK/CLI, JS syntax, SVG XML, and repo contract tests |

---

## Known Limits & Honest Caveats

1. **Accent of Shobdo Voice (`bn-IN`):** `SPRINGLab/IndicTTS_Bengali` is Standard Indian Bengali studio speech. Adding a CC-BY-4.0 Bangladeshi (`bn-BD`) studio voice is a planned next milestone; we intentionally excluded CC-BY-SA-4.0 audio to preserve clean Apache-2.0 weights.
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
