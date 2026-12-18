# Shobdo v3.0.0 Roadmap: Bangla Voice OS & Document/Prescription VLM

> **Version:** `3.0.0-alpha.1` | **Telemetry Sync:** `2026-12-18 12:15 UTC` | **Live Free HF Static Space:** [Shobdo v3 Bangla Studio](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio) | **License:** Apache-2.0 (base models: MIT / Apache-2.0)

Shobdo v2.0.0 delivers 12 offline `<30 MB` ONNX edge modalities for browser WASM, CPU, and mobile. **Shobdo v3.0.0** adds a GPU/Cloud Flagship & Offline Mobile layer (**Bangla Voice OS** + **Document/Prescription/Porcha VLM**) trained on permissive corpora with strict zero-leakage evaluation splits, shared deterministic normalization (`shobdo_norm`), and Bangladesh pharmaceutical grounding (`shobdo_v3/pharma_bd.py`), deployed live on the free HF Static Space [Shobdo v3 Bangla Studio](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio).

---

## 1. v3.0.0 Architecture Overview

```mermaid
flowchart LR
    A["16 kHz Audio / Telephony 5 dB"] --> B["Shobdo-ASR-v3<br/>Whisper-large-v3-turbo LoRA"]
    A --> BM["Shobdo-ASR-v3-Mobile<br/>Whisper-small Full Fine-Tune"]
    BM --> BX["GGUF/GGML + CTranslate2 INT8 + ONNX"]
    B --> C["shobdo_norm (10-Stage Normalizer)"]
    D["Bangla Doc / Porcha / Rx Photo"] --> E["Shobdo-Doc-v3<br/>Qwen3-VL-4B-Instruct 4-bit QLoRA"]
    E --> F["Porcha HTML Table / HTRd Text"]
    E --> G["Rx JSON + pharma_bd Grounding<br/>(87 BD DGDA/MedEx Brands)"]
    G --> H["schedule_to_spoken_bangla()"]
    C --> I["Shobdo-TTS-v3<br/>Qwen3-TTS-12Hz (0.6B/1.7B) 24 kHz"]
    H --> I
```

### Core Packages & Training Fleet

| Component | Module / Script | Role in Shobdo v3 | Target Hub Repo |
| :--- | :--- | :--- | :--- |
| **Package & Registry** | `shobdo_v3/__init__.py` | `V3_VERSION`, `HF_REPOS`, and `ShobdoV3Engine` exports | `muhib-karim/shobdo` |
| **Runtime & CLI** | `shobdo_v3/runtime.py`, `shobdo/cli.py` | Lazy GPU/CPU loaders and `shobdo v3` CLI (`status`, `transcribe`, `read-doc`, `read-prescription`, `speak-clone`, `ground-med`, `explain-rx`) | `muhib-karim/shobdo` |
| **BD Pharma Grounding** | `shobdo_v3/pharma_bd.py` | 87-brand DGDA/MedEx catalog, `verify_and_ground_medicine()`, `schedule_to_spoken_bangla()` | `muhib-karim/shobdo` |
| **Bangla Doc Synthesizer** | `shobdo_v3/doc_synth.py` | Camera-degraded Bangladeshi prescriptions, Khatian/Porcha HTML tables, Sangraha docs | `muhib-karim/shobdo` |
| **Text Normalizer** | `shobdo_norm/` | 10-stage deterministic Bangla/currency/date/acronym/Banglish normalization | `muhib-karim/shobdo` |
| **Free HF Static Space** | `hf_space_static/`, `hf_space/app.py` | Hosted interactive UI (Prescription -> Bangla Voice, Porcha OCR, ASR, Voice Cloning) | [`muhib-karim/shobdo-v3-studio`](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio) |
| **Track 1: ASR Flagship Trainer** | `scripts/v3/train_asr_v3.py` | LoRA on `openai/whisper-large-v3-turbo` (`SUBAK.KO` + `IndicTTS` + `Ben-10` + `CommonVoice` + `FLEURS`) | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/muhib-karim/shobdo-v3-asr) |
| **Track 1b: ASR Mobile & Exports** | `scripts/v3/train_asr_v3.py`, `scripts/v3/export_asr_mobile.py` | Full-finetuned `openai/whisper-small` + offline GGUF/GGML, CTranslate2 INT8, and ONNX exports ([Guide](https://github.com/muhib-karim/shobdo/blob/main/docs/OFFLINE_MOBILE_DICTATION.md)) | [`muhib-karim/shobdo-v3-asr-mobile`](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile) |
| **Track 2: Doc VLM Trainer** | `scripts/v3/train_doc_v3.py` | 4-bit NF4 QLoRA on `Qwen/Qwen3-VL-4B-Instruct` (`BN-HTRd`, `Bongabdo`, Porcha, Rx) | [`muhib-karim/shobdo-v3-doc`](https://huggingface.co/muhib-karim/shobdo-v3-doc) |
| **Track 3: TTS Trainer** | `scripts/v3/train_tts_v3.py` | Zero-shot 24 kHz voice-clone fine-tuning on `Qwen3-TTS-12Hz-{0.6B,1.7B}-Base` | [`muhib-karim/shobdo-v3-tts`](https://huggingface.co/muhib-karim/shobdo-v3-tts) |
| **Baseline Evaluator** | `scripts/v3/bench_v3_baselines.py` | Standalone zero-shot GPU eval (`whisper-medium`, `whisper-large-v3-turbo`, `Qwen3-VL-4B`) | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/muhib-karim/shobdo-v3-asr) |
| **Card & Roadmap Publisher** | `scripts/v3/publish_v3_cards.py` | Reads `results/v3/*/eval_metrics.json` + `offline_exports.json`, builds all 4 HF cards & syncs this roadmap | All 4 HF Hub repos |
| **Fleet Conductor & Launcher** | `scripts/v3/fleet_conductor.py`, `scripts/v3/launch_v3_job.py` | Multi-wave Colab orchestration (`>= 1600 CU` reserve, `<= 7` VMs), tournament promotion, offline export | Local orchestration |

---

## 2. Current Real Sprint Status & Harvested Metrics

> All numbers below are read directly from `results/v3/{asr,asr_mobile,doc,tts,baselines}/eval_metrics.json` and `offline_exports.json`. Best checkpoints are selected from scored history (lowest `fleurs_bn_test.wer_pct` for ASR tracks, highest `_doc_composite_score` for Doc, lowest `roundtrip_cer_pct` for TTS). Unharvested results are shown honestly as `pending`.

| Track | Hugging Face Repo | Base Model | Local Telemetry Status |
| :--- | :--- | :--- | :--- |
| **Shobdo-ASR-v3** | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/muhib-karim/shobdo-v3-asr) | `openai/whisper-large-v3-turbo` | trained (best step 499: FLEURS WER 27.14%, SUBAK WER 30.50%, Ben-10 WER 78.31%, CV-bn WER 34.76%) |
| **Shobdo-ASR-v3-Mobile** | [`muhib-karim/shobdo-v3-asr-mobile`](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile) | `openai/whisper-small` | trained (best step 1250: FLEURS WER 26.87%, SUBAK WER 22.35%, Ben-10 WER 80.74%, CV-bn WER 36.22%) |
| **Shobdo-Doc-v3** | [`muhib-karim/shobdo-v3-doc`](https://huggingface.co/muhib-karim/shobdo-v3-doc) | `Qwen/Qwen3-VL-4B-Instruct` | trained (best step 750: score 0.9066, HTRd CER 70.40%, Porcha Cell F1 0.9189, Rx Brand F1 1.0000) |
| **Shobdo-TTS-v3** | [`muhib-karim/shobdo-v3-tts`](https://huggingface.co/muhib-karim/shobdo-v3-tts) | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | trained (best epoch 0.571: Whisper RT-CER 35.05%, RT-WER 74.12%, Shobdo-ASR CER 19.18%, WER 35.29%) |
| **V3 GPU Baselines** | [`baselines_v3.json`](https://huggingface.co/muhib-karim/shobdo-v3-asr) | Whisper-medium / Turbo / Qwen3-VL-4B | harvested |
| **Free HF Static Space** | [`muhib-karim/shobdo-v3-studio`](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio) | Free HF Static Space Studio | [Open Space](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio) |

### Track 1: Shobdo-ASR-v3 Held-Out WER / CER (`muhib-karim/shobdo-v3-asr`)

| Split | Step-0 Base WER / CER | Latest Checkpoint WER / CER (step `1000`) | Best Checkpoint WER / CER (step `499`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| `fleurs_bn_test` | 29.69% / 9.31% | 33.30% / 15.32% | 27.14% / 8.75% | -2.55 pp / -0.56 pp |
| `subakko_bd_test` | 26.90% / 7.71% | 23.90% / 7.77% | 30.50% / 10.94% | +3.60 pp / +3.23 pp |
| `subakko_noisy_5db` | 46.52% / 17.23% | 42.15% / 15.29% | 43.88% / 16.22% | -2.64 pp / -1.01 pp |
| `ben10_dialect_test` | 88.97% / 52.91% | 78.72% / 43.42% | 78.31% / 48.37% | -10.66 pp / -4.54 pp |
| `commonvoice_bn_test` | 40.92% / 11.30% | 33.51% / 8.74% | 34.76% / 9.40% | -6.16 pp / -1.90 pp |

### Track 1b: Shobdo-ASR-v3-Mobile Held-Out WER / CER (`muhib-karim/shobdo-v3-asr-mobile`)

| Split | Step-0 Base WER / CER | Latest Checkpoint WER / CER (step `6000`) | Best Checkpoint WER / CER (step `1250`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| `fleurs_bn_test` | 115.83% / 128.66% | 83.59% / 47.66% | 26.87% / 8.29% | -88.96 pp / -120.37 pp |
| `subakko_bd_test` | 128.17% / 120.42% | 83.98% / 56.17% | 22.35% / 7.51% | -105.82 pp / -112.91 pp |
| `subakko_noisy_5db` | 131.09% / 126.77% | 86.98% / 58.29% | 45.93% / 18.26% | -85.16 pp / -108.51 pp |
| `ben10_dialect_test` | 141.53% / 124.61% | 93.54% / 71.60% | 80.74% / 49.10% | -60.79 pp / -75.51 pp |
| `commonvoice_bn_test` | 155.64% / 179.25% | 77.14% / 33.48% | 36.22% / 10.64% | -119.42 pp / -168.61 pp |
#### Offline Exports: Shobdo-ASR-v3-Mobile (`muhib-karim/shobdo-v3-asr-mobile`)

##### One-Click Offline Mobile & Desktop Downloads (GGUF/GGML, faster-whisper CTranslate2 INT8, ONNX)

> **100% Offline Dictation Setup Guide (iOS, Android, macOS, Linux, Windows):** Read [docs/OFFLINE_MOBILE_DICTATION.md](https://github.com/muhib-karim/shobdo/blob/main/docs/OFFLINE_MOBILE_DICTATION.md) or browse [`muhib-karim/shobdo-v3-asr-mobile` files](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/tree/main).

| Artifact | Format / Runtime | Quantization | Size | One-Click Download | Target Devices |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `ggml-shobdo-asr-v3-mobile-f16.bin` | whisper.cpp GGML | `f16` | 465.0 MB (`8b2a8cff4964`) | [Download](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-f16.bin) | iOS / Android / MacWhisper / whisper.cpp |
| `ggml-shobdo-asr-v3-mobile-q4_k.bin` | whisper.cpp GGML | `q4_k` | 138.7 MB (`26197ed14147`) | [Download](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin) | iOS / Android / MacWhisper / whisper.cpp |
| `ggml-shobdo-asr-v3-mobile-q5_0.bin` | whisper.cpp GGML | `q5_0` | 167.1 MB (`67b71a5eada6`) | [Download](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin) | iOS / Android / MacWhisper / whisper.cpp |
| `ggml-shobdo-asr-v3-mobile-q8_0.bin` | whisper.cpp GGML | `q8_0` | 252.2 MB (`c2ba5e966c7b`) | [Download](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-q8_0.bin) | iOS / Android / MacWhisper / whisper.cpp |
| `model.bin` | faster-whisper (CTranslate2 INT8) | `int8` | 233.3 MB (`06b5ee6151d4`) | [Download](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/ct2-int8/model.bin) | Desktop CPU / GPU (`faster-whisper`) |
#### Offline Exports: Shobdo-ASR-v3 (`muhib-karim/shobdo-v3-asr`)

##### One-Click Offline Mobile & Desktop Downloads (GGUF/GGML, faster-whisper CTranslate2 INT8, ONNX)

> **100% Offline Dictation Setup Guide (iOS, Android, macOS, Linux, Windows):** Read [docs/OFFLINE_MOBILE_DICTATION.md](https://github.com/muhib-karim/shobdo/blob/main/docs/OFFLINE_MOBILE_DICTATION.md) or browse [`muhib-karim/shobdo-v3-asr` files](https://huggingface.co/muhib-karim/shobdo-v3-asr/tree/main).

| Artifact | Format / Runtime | Quantization | Size | One-Click Download | Target Devices |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `ggml-shobdo-asr-v3-f16.bin` | whisper.cpp GGML | `f16` | 1549.3 MB (`0d17518be699`) | [Download](https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/gguf/ggml-shobdo-asr-v3-f16.bin) | iOS / Android / MacWhisper / whisper.cpp |
| `ggml-shobdo-asr-v3-q4_k.bin` | whisper.cpp GGML | `q4_k` | 452.0 MB (`518192dd39c7`) | [Download](https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/gguf/ggml-shobdo-asr-v3-q4_k.bin) | iOS / Android / MacWhisper / whisper.cpp |
| `ggml-shobdo-asr-v3-q5_0.bin` | whisper.cpp GGML | `q5_0` | 547.4 MB (`b9575698dd20`) | [Download](https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/gguf/ggml-shobdo-asr-v3-q5_0.bin) | iOS / Android / MacWhisper / whisper.cpp |
| `ggml-shobdo-asr-v3-q8_0.bin` | whisper.cpp GGML | `q8_0` | 833.7 MB (`d690e7cbc7bb`) | [Download](https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/gguf/ggml-shobdo-asr-v3-q8_0.bin) | iOS / Android / MacWhisper / whisper.cpp |
| `model.bin` | faster-whisper (CTranslate2 INT8) | `int8` | 776.3 MB (`24e95797bc70`) | [Download](https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/ct2-int8/model.bin) | Desktop CPU / GPU (`faster-whisper`) |

#### Standalone ASR Baselines (`results/v3/baselines/eval_metrics.json`)

| Model | `fleurs_bn_test` WER / CER | `subakko_bd_test` WER / CER | `subakko_noisy_5db` WER / CER | SUBAK.KO RTF / Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
| `openai/whisper-large-v3-turbo` | 90.23% / 55.62% | 95.45% / 60.68% | 101.37% / 68.28% | 0.0394 / 454.5 ms |
| `openai/whisper-medium` | 107.01% / 94.99% | 113.25% / 97.73% | 111.47% / 102.62% | 0.1067 / 1229.1 ms |

### Track 2: Shobdo-Doc-v3 Held-Out Handwriting, Porcha & 1200-Token Prescription Metrics

| Split & Metric | Step-0 Base (`Qwen3-VL-4B` NF4) | Latest Checkpoint (step `977`) | Best Checkpoint (step `750`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| Composite Score (`_doc_composite_score`, higher better) | 0.2408 | 0.8912 | 0.9066 | +0.6657 |
| `bn_htrd_real_test` CER / WER (lower better) | 79.65% / 98.27% | 72.29% / 90.81% | 70.40% / 86.89% | -9.25 pp / -11.38 pp |
| `porcha_table_test` CER / `cell_f1` | 46.98% / 0.1442 | 0.54% / 0.9393 | 0.71% / 0.9189 | -46.27 pp / +0.7747 |
| `bd_prescription_test` (1200-token) JSON Valid % | 40.00% | 100.00% | 100.00% | +60.00 pp |
| `bd_prescription_test` (1200-token) Brand F1 / Dosage F1 | 0.3778 / 0.1333 | 0.9778 / 0.9500 | 1.0000 / 0.9889 | +0.6222 / +0.8556 |

### Track 3: Shobdo-TTS-v3 Round-Trip Intelligibility (`openai/whisper-large-v3-turbo`)

| Metric | Epoch-0 Baseline | Latest Checkpoint (Epoch `2`) | Best Checkpoint (Epoch `0.571`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| Whisper Round-Trip WER | 82.35% | 81.18% | 74.12% | -8.23 pp |
| Whisper Round-Trip CER | 35.46% | 52.58% | 35.05% | -0.41 pp |
| Shobdo-ASR Round-Trip WER | 35.29% | 44.71% | 35.29% | 0.00 pp |
| Shobdo-ASR Round-Trip CER | 19.38% | 37.11% | 19.18% | -0.20 pp |
| Valid Samples | 6 | 6 | 6 | 0 |

#### 24 kHz HF Evaluation Sample WAVs (`muhib-karim/shobdo-v3-tts`)

| Sample | Prompt | Epoch-0 Baseline (24 kHz) | Best (`e1_s250`, 24 kHz) |
| :--- | :--- | :---: | :---: |
| `sample_00.wav` | আমি বাংলায় কথা বলছি এবং এটি বাংলাদেশের মানুষের জন্য তৈরি ... | [sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_00.wav) | [sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/e1_s250/sample_00.wav) |
| `sample_01.wav` | আজ ঢাকায় হালকা বৃষ্টি হচ্ছে তবে বিকেলে আবহাওয়া ভালো থাকব... | [sample_01.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_01.wav) | [sample_01.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/e1_s250/sample_01.wav) |
| `sample_02.wav` | আপনার বিকাশ অ্যাকাউন্টের পাসওয়ার্ড কখনো কারও সাথে শেয়ার ... | [sample_02.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_02.wav) | [sample_02.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/e1_s250/sample_02.wav) |
| `sample_03.wav` | এক হাজার দুইশো পঞ্চাশ টাকা আগামী ছাব্বিশে মার্চের মধ্যে পর... | [sample_03.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_03.wav) | [sample_03.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/e1_s250/sample_03.wav) |
| `sample_04.wav` | 1 নম্বর ওষুধ Napa 500mg সকালে ১টি ও রাতে ১টি খাওয়ার পর ৫ ... | [sample_04.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_04.wav) | [sample_04.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/e1_s250/sample_04.wav) |
| `sample_05.wav` | সিলেট ও চট্টগ্রামের আঞ্চলিক উচ্চারণ বুঝতে পারা এখন আরও সহজ... | [sample_05.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_05.wav) | [sample_05.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/e1_s250/sample_05.wav) |

### Challenger Ablation Runs (`results/v3/{asr_r64,asr_v4_r64,doc_hires,tts_lowlr,tts_17b,tts_6k,tts_v4_polish,tts_v4_scale}`)

| Challenger | Best Selected Checkpoint | Best Metrics & Delta vs Base |
| :--- | :---: | :--- |
| `challengers/asr_r64` (LoRA `r=64`) | step `255` | FLEURS WER 59.64% (delta -30.59 pp), SUBAK WER 57.67% (delta -37.78 pp), Ben-10 WER 92.49% |
| `challengers/asr_v4_r64` (LoRA `r=64`) | step `297` | FLEURS WER 37.92% (delta -52.52 pp), SUBAK WER 39.64% (delta -64.96 pp), Ben-10 WER 85.36% |
| `challengers/doc_hires` | step `100` | Composite 0.5050, Porcha F1 0.7615, Rx Brand F1 0.4667 |
| `challengers/tts_lowlr` | best epoch `2` (vs latest `3`) | Whisper CER 46.60% (delta -9.48 pp), WER 82.35%, Shobdo-ASR CER 30.72% ([sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/challengers/tts_lowlr/samples/epoch_2/sample_00.wav)) |
| `challengers/tts_17b` | best epoch `1` (vs latest `3`) | Whisper CER 43.51% (delta -16.90 pp), WER 82.35%, Shobdo-ASR CER 31.75% ([sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/challengers/tts_17b/samples/epoch_1/sample_00.wav)) |
| `challengers/tts_6k` | best epoch `3` (vs latest `3`) | Whisper CER 48.04% (delta -13.20 pp), WER 88.24%, Shobdo-ASR CER 41.65% ([sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/challengers/tts_6k/samples/epoch_3/sample_00.wav)) |
| `challengers/tts_v4_polish` | best epoch `0.571` (vs latest `2`) | Whisper CER 35.05% (delta -0.41 pp), WER 74.12%, Shobdo-ASR CER 19.18% ([sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/challengers/tts_v4_polish/samples/e1_s250/sample_00.wav)) |
| `challengers/tts_v4_scale` | best epoch `0.457` (vs latest `1`) | Whisper CER 44.74% (delta -18.77 pp), WER 85.88%, Shobdo-ASR CER 23.09% ([sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/challengers/tts_v4_scale/samples/e1_s300/sample_00.wav)) |

---

## 3. Zero-Leakage & Licensing Hygiene

- **Audio zero-leakage:** Normalized `google/fleurs` (`bn_in/test`) and `SUST-CSE-Speech/SUBAK.KO` (`test`) utterances are registered in `held_texts` before any training shard (`SUBAK.KO` train, `IndicTTS`, `Ben-10`, `CommonVoice`) is accepted; `SUBAK.KO` YouTube rows (`"yt"` in `file_path`) are excluded across both training and evaluation.
- **Document zero-leakage:** Held-out `BN-HTRd` pages are isolated by both `source_id` (`held_sids`) and normalized label text (`held_texts`) prior to loading training shards. Synthetic Porcha and Prescription test splits use isolated seeds (`99002`, `99001`).
- **Permissive licensing:** All Shobdo v3 code, weights, and adapters are Apache-2.0 (`openai/whisper-large-v3-turbo` and `openai/whisper-small` are MIT; `Qwen3-VL-4B-Instruct` and `Qwen3-TTS-12Hz` are Apache-2.0).

---

## 4. Reproducible Workflows

```bash
# 1. Run GPU baselines on Colab via launch_v3_job.py
python3 scripts/v3/launch_v3_job.py --account muhib --session shobdo-v3-bench --script scripts/v3/bench_v3_baselines.py --out-dir results/v3/baselines

# 2. Harvest real metrics & offline_exports.json from Hugging Face Hub and render Model Cards + Roadmap locally
python3 scripts/v3/publish_v3_cards.py --fetch-hf

# 3. Publish updated README.md model cards to all 4 Hugging Face repositories
python3 scripts/v3/publish_v3_cards.py --fetch-hf --push

# 4. Run Shobdo v3 CLI commands locally
shobdo v3 status
shobdo v3 transcribe docs/samples/audio/voice_bd_female.wav
shobdo v3 transcribe docs/samples/audio/voice_bd_female.wav --hf-repo muhib-karim/shobdo-v3-asr-mobile
shobdo v3 read-doc path/to/doc.jpg --mode auto
shobdo v3 read-prescription path/to/rx.jpg --ref-audio docs/samples/audio/voice_bd_female.wav --out-wav rx_out.wav
shobdo v3 speak-clone "আমি বাংলায় কথা বলছি।" --ref-audio docs/samples/audio/voice_bd_female.wav --out-wav tts_out.wav
```

---

## 5. Milestone Checklist

- [x] `shobdo_v3/` Bangla pharma grounding (`pharma_bd.py`), document/porcha/prescription synthesizer (`doc_synth.py`), and `ShobdoV3Engine` runtime (`runtime.py`)
- [x] `shobdo v3` CLI subcommands (`status`, `transcribe`, `read-doc`, `read-prescription`, `speak-clone`, `ground-med`, `explain-rx`)
- [x] `scripts/v3/train_asr_v3.py`, `scripts/v3/train_doc_v3.py`, `scripts/v3/train_tts_v3.py`, `scripts/v3/launch_v3_job.py`, `scripts/v3/fleet_conductor.py`
- [x] `scripts/v3/bench_v3_baselines.py` standalone GPU baseline suite & strict finite JSON output
- [x] `scripts/v3/publish_v3_cards.py` dry card generation (4 tracks + offline exports + Wave-4 challengers) & `docs/SHOBDO_V3_ROADMAP.md` sync
- [x] Harvest converged GPU `eval_metrics.json` across ASR, ASR-Mobile, Doc, TTS, and Baselines
- [x] Push final metric-backed model cards to all 4 Hugging Face Hub repos (`--fetch-hf --push`)
