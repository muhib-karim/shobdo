<div align="center">
  <img src="docs/banner.svg" alt="Shobdo banner" width="100%" />

  [![Live Studio](https://img.shields.io/badge/Live%20Studio-muhib--karim.github.io%2Fshobdo-B62E2C?style=for-the-badge)](https://muhib-karim.github.io/shobdo/)
  [![Inside X-Ray Lab](https://img.shields.io/badge/Inside%20Lab-Live%20FFT%20%26%20PCA-15624B?style=for-the-badge)](https://muhib-karim.github.io/shobdo/inside.html)
  [![CI](https://img.shields.io/github/actions/workflow/status/muhib-karim/shobdo/ci.yml?branch=main&style=for-the-badge&label=CI%20Parity%20%26%20Tests)](https://github.com/muhib-karim/shobdo/actions/workflows/ci.yml)
  [![License](https://img.shields.io/badge/License-Apache--2.0-15181C?style=for-the-badge)](LICENSE)

  **Two tiny open-source Bangla neural models designed to run 100% locally in your browser and on Android.**
  Zero API keys. Zero backend servers. Zero audio or keystrokes ever leave your device.
</div>

---

## Project Overview

| Model | Parameters | Target Edge Size | Capabilities | Status | License |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **Shobdo Voice** (`shobdo-voice`) | **4.53M** | **~19 MB** (FP32 ONNX, 1 file) | 24 kHz Bengali TTS (Female + Male), deterministic schwa deletion & vowel harmony, source-filter DSP + adversarial GAN + Bangla Polish | Alignment, 3k ablations & 6.2k/10k v0.1 validated; ready for cloud L4/A100 final run + v0.2 GAN | Apache-2.0 |
| **Shobdo Sense** (`shobdo-sense`) | **37.36M** | **~40 MB** (INT8 ONNX, 2 files `<30 MB`) | Unified Banglish (`<bn>`), Code-Mixed BN+EN (`<mix>`), 5 Bangladeshi Dialects -> Standard Bangla + English (`<dialect>`), Noisy ASR / Spelling Repair (`<fix>`) | 248k-row corpus built; T4 numerical/bucketing fixes verified (`loss 9.04 -> 2.38` by step 3.8k); ready for cloud L4/A100 24k run | Apache-2.0 |

- **Live Browser Studio:** [muhib-karim.github.io/shobdo](https://muhib-karim.github.io/shobdo/) (interactive Phonology Lab already runs live in-browser)
- **Inside Shobdo X-Ray Lab:** [muhib-karim.github.io/shobdo/inside.html](https://muhib-karim.github.io/shobdo/inside.html) (live phoneme ribbon, pure-JS Radix-2 FFT spectrogram, 46-phoneme PCA & lesion viewer)
- **Full Findings & Cloud Continuation Handoff:** [docs/FINDINGS_AND_HANDOFF.md](docs/FINDINGS_AND_HANDOFF.md)
- **Architecture & Training Guides:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/TRAINING.md](docs/TRAINING.md)

<p align="center"><img src="docs/charts/architecture_overview.svg" alt="Shobdo two-model architecture" width="100%" /></p>

---

## Verified Scientific & Engineering Findings So Far

All numbers below come directly from measured Colab runs committed in [`results/preliminary/`](results/preliminary/) (full tables & reproduction commands in [docs/FINDINGS_AND_HANDOFF.md](docs/FINDINGS_AND_HANDOFF.md)):

<p align="center"><img src="docs/charts/preliminary_findings.svg" alt="Preliminary measured alignment and ablation findings" width="100%" /></p>

### 1. Bengali Phonology Nearly Triples Forced Alignment Acceptance (`22.9% -> 62.1%`)
Standard Colloquial Bengali is **not** pronounced literally like Sanskrit: inherent `অ` deletes word-finally and medially (`অ-লোপ`), harmonizes to `/o/` before high vowels (`অতি -> oti`, `নদী -> nodi`), `এ` lowers to `/æ/` (`এক -> Ek`), and conjuncts assimilate (`ক্ষ`, `জ্ঞ`, `ব/য/ম-ফলা`).

On the exact same 12,556 studio recordings from `SPRINGLab/IndicTTS_Bengali` with identical `facebook/wav2vec2-lv-60-espeak-cv-ft` CTC QC thresholds:

| Split | Total Clips | Literal Grapheme G2P (`naive`) | Shobdo Bengali Phonology (`phonological`) | Gain |
| :--- | ---: | ---: | ---: | :---: |
| Train | 11,562 | 2,642 (22.9%) | **7,176 (62.1%)** | **2.72x** |
| Validation | 489 | 122 (24.9%) | **315 (64.4%)** | **2.58x** |
| Test | 505 | 117 (23.2%) | **317 (62.8%)** | **2.71x** |

### 2. Upstream Dataset Bug Found & Fixed in `SPRINGLab/IndicTTS_Bengali`
Every single one of the 12,852 Parquet rows in `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0) has `gender='male'` in its metadata column, even though `utterance_id` splits into `6,665` `train_bengalifemale_*` and `6,187` `train_bengalimale_*` recordings. [shobdo_voice/indictts.py](shobdo_voice/indictts.py) recovers true speaker identity from `utterance_id` and enforces SHA-256 text-hash deduplicated splits across both voices (`train: 6,000 F / 5,562 M`, `val: 237 F / 252 M`, `test: 276 F / 229 M`; 296 non-Bengali rows filtered).

### 3. Controlled Shobdo Voice Acoustic Ablations (Held-Out Validation)
Measured directly from [`ablation_naive_3k_metrics.jsonl`](results/preliminary/ablation_naive_3k_metrics.jsonl), [`ablation_plain_3k_metrics.jsonl`](results/preliminary/ablation_plain_3k_metrics.jsonl), and [`shobdo_v01_metrics.jsonl`](results/preliminary/shobdo_v01_metrics.jsonl):

| Run | Step | Val Pred Mel (↓) | Val TF Mel (↓) | Val Pred STFT (↓) | Val Duration (↓) | Val F0 (st ↓) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ablation_naive_3k` (Literal G2P) | 3,000 | 0.6836 | 0.6514 | 1.4695 | 0.0820 | 2.365 |
| `ablation_plain_3k` (Phon G2P, plain copy start) | 3,000 | 0.6104 | 0.5880 | 1.3964 | 0.0663 | 2.237 |
| **`shobdo_v01` (Phon G2P + Articulatory Seeding)** | 2,000 | 0.6201 | 0.5870 | 1.3966 | 0.0703 | **2.149** |
| **`shobdo_v01` (Phon G2P + Articulatory Seeding)** | 4,000 | **0.6109** | **0.5841** | **1.3844** | 0.0682 | 2.165 |
| **`shobdo_v01` (Phon G2P + Articulatory Seeding)** | 6,000 | 0.6121 | 0.5876 | 1.3845 | **0.0660** | 2.254 |

- Bengali phonology cuts held-out predicted mel error by **10.7%** and duration loss by **19.5%**.
- Articulatory seeding (`ট/ড = 0.70*dental + 0.30*ɹ`, `ড় = 0.60*ɾ + 0.40*ɹ`, `ঁ = 0.75*vowel + 0.25*ŋ`) achieves the lowest teacher-forced mel (`0.5841`), STFT loss (`1.3844`), and early F0 error (`2.149 st`).

### 4. Shobdo Sense Multi-Task Corpus & T4 Numerical/Throughput Fixes
- Built split-isolated **248,069-example** multi-task corpus ([`sense_dataset_summary.json`](results/preliminary/sense_dataset_summary.json)): `231,086` train / `6,963` val / `10,020` test spanning `BanglaTLit` (MIT), `Vashantor` 5 Bangladeshi dialects (Apache-2.0), `Aksharantar` (CC-BY-4.0), `<mix>` BN+EN code-mixing, and `<fix>` dictation repair.
- Diagnosed and fixed three critical Flan-T5 warm-start issues on T4 (`91ec875`, `eae61da`):
  1. Scaled copied `google/flan-t5-small` `shared.weight` rows (`std ~ 10`) to `1 / sqrt(d_model)` under tied `lm_head`, dropping step-0 loss from `194.28` (FP16 `NaN`) to exact `9.0439 ≈ ln(8192)`.
  2. Guarded only the GeGLU FFN (`wi_0 * wi_1`) in FP32 while keeping attention/encoder on FP16 Tensor Cores.
  3. Gated hardware `bf16` on `sm_80+` (avoiding PyTorch's slow T4 software emulation) and added `LengthBucketBatchSampler` + `num_workers=0`, cutting step time **3.4x** (`1.08 s -> 0.315 s/step`) with verified convergence (`train_loss 9.0439 -> 4.1409` / `val_nll 3.8931` at step 2,000 -> `2.3807` at step 3,800).

### 5. Pure-PyTorch CUDA YIN & 100% Python <-> JS Parity
- Replaced crashing `librosa.pyin` / Numba under Colab Python 3.13 with a pure-PyTorch CUDA STFT + Slaney mel + exact FFT CMND YIN extractor (`shobdo_voice/prepare.py`, 12,556 clips in 88.5 s on L4, 0 rejected).
- Verified 100% bit-for-bit Python <-> JavaScript frontend parity for both Voice phonology and Sense 20-dim articulatory features in CI (`scripts/verify_js_parity.py`, 19 passing tests).

---

## Quickstart & Continuing Training in the Cloud

See [docs/FINDINGS_AND_HANDOFF.md](docs/FINDINGS_AND_HANDOFF.md) for the complete step-by-step cloud continuation guide (Track A: Voice v0.1 + v0.2 Adversarial GAN + Dual ASR + Mechanistic Interpretability; Track B: Sense 24k steps + SWA + 6 benchmarks + `Rambler-Bangla` zero-shot eval + INT8 ONNX; Track C: `scripts/build_report.py` + `v0.1.0` Release).

```bash
# Local tests + bit-for-bit Python <-> JS frontend parity
python3 scripts/verify_js_parity.py
python3 -m shobdo_voice.text "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প ও বিজ্ঞান।"

# Local preview of Browser Studio + Inside Shobdo X-Ray Lab
python3 -m http.server 8080 --directory web
```

---

## Credits & Open-Source Attribution

Shobdo builds transparently on generous open-source work (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [CITATION.cff](CITATION.cff)):

- **Muhammed Nazeem ([n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca)):** Original 4.5M source-filter neural TTS architecture and English foundation checkpoint (Apache-2.0).
- **Ekansh Srivastva ([77ethers/alpa](https://github.com/77ethers/alpa), [77ethers/alpa-sense](https://github.com/77ethers/alpa-sense)):** Articulatory weight transplant, zero-retrain DSP `Polish`, looped-encoder Sense architecture, and mechanistic interpretability blueprint that inspired Shobdo.
- **Open Bengali Datasets & Models:** `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `aplycaebous/BanglaTLit` (MIT), `zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0), `ai4bharat/Aksharantar` (CC-BY-4.0), `google/flan-t5-small` (Apache-2.0), and `bangla-speech-processing/BanglaASR` (MIT).
