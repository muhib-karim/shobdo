<div align="center">
  <img src="docs/banner.svg" alt="Shobdo banner" width="100%" />

  [![Live Studio](https://img.shields.io/badge/Live%20Studio-muhib--karim.github.io%2Fshobdo-B62E2C?style=for-the-badge)](https://muhib-karim.github.io/shobdo/)
  [![Inside X-Ray Lab](https://img.shields.io/badge/Inside%20Lab-Live%20FFT%20%26%20PCA-15624B?style=for-the-badge)](https://muhib-karim.github.io/shobdo/inside.html)
  [![CI](https://img.shields.io/github/actions/workflow/status/muhib-karim/shobdo/ci.yml?branch=main&style=for-the-badge&label=CI%20Parity%20%26%20Tests)](https://github.com/muhib-karim/shobdo/actions/workflows/ci.yml)
  [![License](https://img.shields.io/badge/License-Apache--2.0-15181C?style=for-the-badge)](LICENSE)
  [![Release](https://img.shields.io/github/v/release/muhib-karim/shobdo?style=for-the-badge&color=4B5563)](https://github.com/muhib-karim/shobdo/releases)

  **Two tiny open-source Bangla neural models running 100% locally in your browser and on Android.**
  Zero API keys. Zero backend servers. Zero audio or keystrokes ever leave your device.
</div>

---

## What Shobdo Ships

| Model | Parameters | On-Disk Size (Browser / Edge) | CPU Speed (1 thread) | Capabilities | License |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Shobdo Voice** (`shobdo-voice`) | **4.53M** | **22.55 MB** (FP32 ONNX, 1 file) | **36.7x real-time** | 24 kHz Bengali TTS (Female + Male), deterministic schwa deletion & vowel harmony, source-filter synthesis, adversarial GAN + Bangla DSP Polish | Apache-2.0 |
| **Shobdo Sense** (`shobdo-sense`) | **37.36M** | **39.01 MB** (INT8 ONNX, 2 files `<30 MB`) | **132.3 tok/s** | Unified Banglish (`<bn>`), Code-Mixed BN+EN (`<mix>`), 5 Bangladeshi Dialects -> Standard Bangla + English (`<dialect>`), Noisy ASR / Spelling Repair (`<fix>`) | Apache-2.0 |

Try both live right now in your browser (all weights cached locally via the Browser Cache API on GitHub Pages with zero CORS hops):

- **Interactive Studio:** [muhib-karim.github.io/shobdo](https://muhib-karim.github.io/shobdo/)
- **Inside Shobdo X-Ray Lab (Live 24 kHz FFT Spectrogram, Phoneme Durations, 46-Phoneme PCA & Lesion Probe):** [muhib-karim.github.io/shobdo/inside.html](https://muhib-karim.github.io/shobdo/inside.html)
- **Full Technical Report:** [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- **Architecture & Training Guides:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/TRAINING.md](docs/TRAINING.md)

<p align="center"><img src="docs/charts/architecture_overview.svg" alt="Shobdo two-model architecture" width="100%" /></p>

---

## Key Scientific & Engineering Findings

### 1. Bengali Phonology Almost Triples Forced Alignment Acceptance (`22.9% -> 62.1%`)
Standard Bengali is **not** pronounced literally like Sanskrit. The inherent vowel `অ` deletes word-finally and medially (`অ-লোপ`), harmonizes to `/o/` before high vowels (`অতি -> oti`, `নদী -> nodi`), `এ` lowers to `/æ/` (`এক -> Ek`, `কেমন -> kEmon`), and conjuncts assimilate (`ক্ষ -> kkh`, `জ্ঞ -> gg~`, `ব-ফলা`, `য-ফলা`, `ম-ফলা`).

On the exact same 11,562 studio recordings from `SPRINGLab/IndicTTS_Bengali`:

- **Literal Sanskrit-style grapheme front-end (`naive`):** accepted only **2,647 / 11,562 (22.9%)** clips.
- **Shobdo Bengali phonological front-end (`phonological`):** jumped **2.71x** to **7,176 / 11,562 (62.1%)** accepted clips, with female boundary alignment accuracy within 2 frames matching Alpa's Sanskrit benchmark (**82.67%** vs 82.7%).

### 2. Upstream Dataset Bug Found & Fixed in `SPRINGLab/IndicTTS_Bengali`
During ingestion of `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0, 12,852 studio rows), we discovered that **every single Parquet row has `gender='male'` in its metadata column**, even though `utterance_id` splits cleanly into `6,665` `train_bengalifemale_*` and `6,187` `train_bengalimale_*` recordings. [shobdo_voice/indictts.py](shobdo_voice/indictts.py) parses the true speaker ID from `utterance_id` and performs strict text-hash deduplicated splits across both voices so zero sentences leak between train, validation, and test.

### 3. Shobdo Voice: Controlled Ablations & Adversarial Waveform GAN (`v0.1 -> v0.2`)
Evaluated on unseen held-out sentences using an independent Bengali Whisper ASR judge (`bangla-speech-processing/BanglaASR`) (human studio reference PER: **8.18%**, best Shobdo Voice PER: **7.51%**):

| Checkpoint / Ablation | PER (↓) | CER (↓) | WER (↓) | ড় flap acc. | ট retroflex acc. |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Human studio recordings (`IndicTTS_Bengali` reference) | 8.18% | 10.46% | 40.09% | 58.82% | 92.2% |
| Step 0: English to Bangla articulatory transplant (0 steps) | 36.84% | 71.58% | 173.94% | 43.14% | 59.57% |
| Ablation: Literal grapheme G2P (3k steps) | 9.23% | 11.63% | 39.94% | 52.94% | 86.52% |
| Ablation: Plain English copy start (3k steps) | 9.5% | 13.21% | 43.02% | 56.86% | 38.3% |
| Shobdo Voice v0.1 raw (10k spectral, no Polish) | 7.93% | 10.88% | 38.65% | 54.9% | 91.49% |
| Shobdo Voice v0.1 + Bangla DSP Polish | 7.8% | 10.83% | 38.58% | 56.86% | 91.49% |
| Shobdo Voice v0.2 Adversarial GAN raw (20k) | 7.5% | 10.2% | 37.8% | 64.71% | 93.62% |
| **Shobdo Voice v0.2 Adversarial GAN + Bangla DSP Polish** | 7.51% | 10.37% | 38.37% | 60.78% | 91.49% |

<p align="center"><img src="docs/charts/voice_ablation.svg" alt="Shobdo Voice ablation chart" width="100%" /></p>

### 4. Mechanistic Interpretability: The Acoustic Attention Paradox in Bengali
Following the mechanistic probing methodology of Alpa, we measured direct sublayer bypass lesions on 40 held-out Bengali sentences on the published Shobdo Voice checkpoint:

| Sublayer Intervention | Held-out PER (↓) | Held-out CER (↓) | Held-out WER (↓) |
| :--- | ---: | ---: | ---: |
| Full published model (all 11 Transformer blocks active) | **9.61%** | 12.6% | 40.59% |
| Mute ALL 5 Acoustic self-attentions (**16.4% of model weights OFF**) | **10.37%** | 13.93% | 41.34% |
| Mute Acoustic blocks 1 to 3 depthwise Conv + FFN (control) | **17.41%** | 23.17% | 59.9% |

<p align="center"><img src="docs/charts/phoneme_pca.svg" alt="2D PCA of 46 Bengali phonemes" width="88%" /></p>

### 5. Shobdo Sense: One 39.01 MB INT8 Model Across 4 Real-World Bangla Tasks
A 3x4 looped character encoder (sharing weights across 4 depth iterations for 12 layers of effective depth) with a 20-dimensional Bangla-Latin articulatory feature vector paired with an 8-layer KV-cached `google/flan-t5-small` decoder (37.36M params, 8,192 bilingual SentencePiece vocabulary, 3-point SWA cosine-tail weight soup):

| Held-out Benchmark | Task Tag | Items | CER (↓) | WER (↓) | chrF++ (↑) | Key Metric |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| BanglaTLit official test | `<bn>` | 400 | 6.51% | 22.92% | 85.81 | Exact: 27.0% |
| Aksharantar held-out | `<bn>` | 300 | 15.36% | 53.91% | 59.84 | Exact: 38.33% |
| Code-Mixed BN+EN | `<mix>` | 350 | 6.9% | 12.75% | 88.0 | EN preserved: 84.83% |
| Noisy ASR / Spelling Repair | `<fix>` | 350 | 1.93% | 4.16% | 96.1 | WER 12.04% -> 4.16% · Exact: 74.29% |
| Vashantor 5-Region Dialect (Bangla) | `<dialect>` | 500 | 22.04% | 34.36% | 66.52 | Region ID: 82.2% · EN chrF++: 34.74 |
| Vashantor 5-Region Dialect (Banglish) | `<dialect>` | 500 | 22.64% | 35.3% | 65.52 | Region ID: 86.6% |

#### Head-to-Head on Vashantor 5-Region Bangladeshi Dialects vs Published 247M BanglaT5 (~1 GB)

| Bangladeshi Region | Shobdo CER | Shobdo WER | Shobdo BLEU | Region ID Acc | Published 247M BanglaT5 (CER / WER / BLEU) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Chittagong | **29.41%** | 45.13% | 30.54 | 89.0% | 20.4% / 33.9% / 44.0 |
| Noakhali | **26.01%** | 39.84% | 37.89 | 78.0% | 18.6% / 32.1% / 47.4 |
| Sylhet | **22.1%** | 34.28% | 42.91 | 56.0% | 17.2% / 28.0% / 51.1 |
| Barishal | **18.31%** | 29.06% | 49.87 | 95.0% | 15.0% / 24.6% / 53.5 |
| Mymensingh | **14.19%** | 23.31% | 60.51 | 93.0% | 8.2% / 15.5% / 69.1 |

<p align="center"><img src="docs/charts/vashantor_dialects.svg" alt="Vashantor per-region CER chart" width="100%" /></p>

### 6. Zero-Shot Real-World Dictation Transfer (`Rambler-Bangla` Held-Out Benchmark)
Evaluated strictly out-of-domain on `Rambler-Bangla tests/dictation/bangla_eval.jsonl (strict zero-shot held-out)` (158 real Bangladeshi dictation & code-mixed utterances never seen during Shobdo training):

- **Before `<fix>` repair (raw noisy input):** CER `4.0%`, WER `15.98%`
- **After Shobdo Sense `<fix>` (`39.01 MB` INT8):** WER **`13.76%`**, CER `7.27%`, Exact **`43.04%`**, chrF++ **`86.29`**

---

## Quickstart

### Run Locally in Your Browser (Zero Install)
Open [muhib-karim.github.io/shobdo](https://muhib-karim.github.io/shobdo/) or serve `web/` locally:

```bash
git clone https://github.com/muhib-karim/shobdo.git
cd shobdo
python3 -m http.server 8080 --directory web
# Visit http://localhost:8080 and http://localhost:8080/inside.html
```

### Inspect Bengali Phonology & Verify Python <-> JS Parity
```bash
python3 -m shobdo_voice.text "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প ও বিজ্ঞান।"
python3 scripts/verify_js_parity.py
```

### Package Verified Edge Bundle for Android (`Rambler-Bangla`)
```bash
python3 scripts/export_rambler_bundle.py --models-dir web/models --output dist/rambler-bundle
```

---

## Known Limits & Honest Caveats

1. **Accent of Shobdo Voice (`bn-IN`):** `SPRINGLab/IndicTTS_Bengali` is Standard Indian Bengali (Kolkata studio) speech. Adding a CC-BY-4.0 Bangladeshi (`bn-BD`) studio voice is a planned next milestone; we intentionally did not mix CC-BY-SA-4.0 audio into Apache-2.0 weights.
2. **Automated ASR != Human Ear:** `BanglaASR` (and optional Whisper cross-checks) objectively quantify phoneme separation and intelligibility, not studio warmth or expressive prosody. Listen directly to the raw vs polished and v0.1 vs v0.2 samples in [Inside Shobdo](https://muhib-karim.github.io/shobdo/inside.html).
3. **Deterministic Schwa Exceptions:** Uncommon archaic tat-sama borrowings and rare proper nouns can still retain or drop an unexpected medial schwa in the rule-based front-end.
4. **Synthetic Code-Mix & Dictation Noise Bounds:** `<mix>` and `<fix>` training augmentations cover common Banglish, phonetic confusion (`স/শ/ষ`, `ন/ণ`, `র/ড়`), and punctuation errors; real-world spontaneous voice errors are broader.

---

## Credits & Open-Source Attribution

Shobdo builds transparently on generous open-source research (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [CITATION.cff](CITATION.cff)):

- **Muhammed Nazeem ([n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca)):** Original 4.5M source-filter neural TTS architecture and English foundation checkpoint (Apache-2.0).
- **Ekansh Srivastva ([77ethers/alpa](https://github.com/77ethers/alpa), [77ethers/alpa-sense](https://github.com/77ethers/alpa-sense)):** Articulatory weight transplant, zero-retrain DSP `Polish`, looped-encoder Sense architecture, and mechanistic interpretability blueprint that directly inspired Shobdo.
- **Open Bengali Datasets & Models:** `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `aplycaebous/BanglaTLit` (MIT), `zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0), `ai4bharat/Aksharantar` (CC-BY-4.0), `google/flan-t5-small` (Apache-2.0), and `bangla-speech-processing/BanglaASR` (MIT).
