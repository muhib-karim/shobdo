# Shobdo v3.0.0 Roadmap: Bangla Voice OS & Document/Prescription VLM

> **Version:** `3.0.0-alpha.1` | **Telemetry Sync:** `2026-12-17 16:10 UTC` | **Live Demo:** [Shobdo v3 Bangla Studio](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio) | **License:** Apache-2.0 (base models: MIT / Apache-2.0)

Shobdo v2.0.0 delivers 12 offline `<30 MB` ONNX edge modalities for browser WASM, CPU, and mobile. **Shobdo v3.0.0** adds a GPU/Cloud Flagship layer (**Bangla Voice OS** + **Document/Prescription/Porcha VLM**) trained on permissive corpora with strict zero-leakage evaluation splits, shared deterministic normalization (`shobdo_norm`), and Bangladesh pharmaceutical grounding (`shobdo_v3/pharma_bd.py`), deployed live on [Shobdo v3 Bangla Studio](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio).

---

## 1. v3.0.0 Architecture Overview

```mermaid
flowchart LR
    A["16 kHz Audio / Telephony 5 dB"] --> B["Shobdo-ASR-v3<br/>Whisper-large-v3-turbo LoRA"]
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
| **Live Gradio Studio** | `hf_space/app.py` | Hosted 4-tab Gradio 5 UI (Prescription -> Bangla Voice, Porcha OCR, ASR, Voice Cloning) | [`muhib-karim/shobdo-v3-studio`](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio) |
| **Track 1: ASR Trainer** | `scripts/v3/train_asr_v3.py` | LoRA on `openai/whisper-large-v3-turbo` (`SUBAK.KO` + `IndicTTS` + `Ben-10` + `CommonVoice`) | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/muhib-karim/shobdo-v3-asr) |
| **Track 2: Doc VLM Trainer** | `scripts/v3/train_doc_v3.py` | 4-bit NF4 QLoRA on `Qwen/Qwen3-VL-4B-Instruct` (`BN-HTRd`, `Bongabdo`, Porcha, Rx) | [`muhib-karim/shobdo-v3-doc`](https://huggingface.co/muhib-karim/shobdo-v3-doc) |
| **Track 3: TTS Trainer** | `scripts/v3/train_tts_v3.py` | Zero-shot 24 kHz voice-clone fine-tuning on `Qwen3-TTS-12Hz-{0.6B,1.7B}-Base` | [`muhib-karim/shobdo-v3-tts`](https://huggingface.co/muhib-karim/shobdo-v3-tts) |
| **Baseline Evaluator** | `scripts/v3/bench_v3_baselines.py` | Standalone zero-shot GPU eval (`whisper-medium`, `whisper-large-v3-turbo`, `Qwen3-VL-4B`) | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/muhib-karim/shobdo-v3-asr) |
| **Card & Roadmap Publisher** | `scripts/v3/publish_v3_cards.py` | Reads `results/v3/*/eval_metrics.json`, selects best checkpoints, builds HF cards & syncs this roadmap | All 3 HF Hub repos |
| **Colab Fleet Launcher** | `scripts/v3/launch_v3_job.py` | Safe Colab launcher enforcing `>= 1600 CU` reserve and `<= 7` active VMs | Local orchestration |

---

## 2. Current Real Sprint Status & Harvested Metrics

> All numbers below are read directly from `results/v3/{asr,doc,tts,baselines}/eval_metrics.json`. Best checkpoints are selected from scored history (lowest `fleurs_bn_test.wer_pct` for ASR, highest `_doc_composite_score` for Doc, lowest `roundtrip_cer_pct` for TTS). Unharvested results are shown honestly as `pending`.

| Track | Hugging Face Repo | Base Model | Local Telemetry Status |
| :--- | :--- | :--- | :--- |
| **Shobdo-ASR-v3** | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/muhib-karim/shobdo-v3-asr) | `openai/whisper-large-v3-turbo` | trained (best step 710: FLEURS WER 52.15%, SUBAK WER 51.52%, Ben-10 WER 91.34%, CV-bn WER 44.57%) |
| **Shobdo-Doc-v3** | [`muhib-karim/shobdo-v3-doc`](https://huggingface.co/muhib-karim/shobdo-v3-doc) | `Qwen/Qwen3-VL-4B-Instruct` | trained (best step 450: score 0.8769, HTRd CER 72.88%, Porcha Cell F1 0.8569, Rx Brand F1 1.0000) |
| **Shobdo-TTS-v3** | [`muhib-karim/shobdo-v3-tts`](https://huggingface.co/muhib-karim/shobdo-v3-tts) | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | trained (best epoch 1: Whisper RT-CER 43.51%, RT-WER 82.35%, Shobdo-ASR CER 31.75%, WER 44.71%) |
| **V3 GPU Baselines** | [`baselines_v3.json`](https://huggingface.co/muhib-karim/shobdo-v3-asr) | Whisper-medium / Turbo / Qwen3-VL-4B | harvested |
| **Live Gradio Space** | [`muhib-karim/shobdo-v3-studio`](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio) | Gradio 5 Interactive Studio | [Open Space](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio) |

### Track 1: Shobdo-ASR-v3 Held-Out WER / CER

| Split | Step-0 Base WER / CER | Latest Checkpoint WER / CER (step `710`) | Best Checkpoint WER / CER (step `710`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| `fleurs_bn_test` | 90.23% / 55.62% | 52.15% / 33.08% | 52.15% / 33.08% | -38.08 pp / -22.54 pp |
| `subakko_bd_test` | 95.45% / 60.68% | 51.52% / 37.04% | 51.52% / 37.04% | -43.93 pp / -23.64 pp |
| `subakko_noisy_5db` | 101.37% / 68.28% | 64.13% / 42.99% | 64.13% / 42.99% | -37.24 pp / -25.29 pp |
| `ben10_dialect_test` | pending | 91.34% / 70.12% | 91.34% / 70.12% | pending |
| `commonvoice_bn_test` | pending | 44.57% / 14.71% | 44.57% / 14.71% | pending |

#### Standalone ASR Baselines (`results/v3/baselines/eval_metrics.json`)

| Model | `fleurs_bn_test` WER / CER | `subakko_bd_test` WER / CER | `subakko_noisy_5db` WER / CER | SUBAK.KO RTF / Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
| `openai/whisper-large-v3-turbo` | 90.23% / 55.62% | 95.45% / 60.68% | 101.37% / 68.28% | 0.0394 / 454.5 ms |
| `openai/whisper-medium` | 107.01% / 94.99% | 113.25% / 97.73% | 111.47% / 102.62% | 0.1067 / 1229.1 ms |

### Track 2: Shobdo-Doc-v3 Held-Out Handwriting, Porcha & 1200-Token Prescription Metrics

| Split & Metric | Step-0 Base (`Qwen3-VL-4B` NF4) | Latest Checkpoint (step `547`) | Best Checkpoint (step `450`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| Composite Score (`_doc_composite_score`, higher better) | 0.2408 | 0.8618 | 0.8769 | +0.6361 |
| `bn_htrd_real_test` CER / WER (lower better) | 79.65% / 98.27% | 72.48% / 90.30% | 72.88% / 91.40% | -6.77 pp / -6.87 pp |
| `porcha_table_test` CER / `cell_f1` | 46.98% / 0.1442 | 1.23% / 0.8371 | 1.39% / 0.8569 | -45.59 pp / +0.7127 |
| `bd_prescription_test` (1200-token) JSON Valid % | 40.00% | 100.00% | 100.00% | +60.00 pp |
| `bd_prescription_test` (1200-token) Brand F1 / Dosage F1 | 0.3778 / 0.1333 | 1.0000 / 0.9000 | 1.0000 / 0.9422 | +0.6222 / +0.8089 |

### Track 3: Shobdo-TTS-v3 Round-Trip Intelligibility (`openai/whisper-large-v3-turbo`)

| Metric | Epoch-0 Baseline | Latest Checkpoint (Epoch `3`) | Best Checkpoint (Epoch `1`) | Delta (Best vs Base) |
| :--- | :---: | :---: | :---: | :---: |
| Whisper Round-Trip WER | 91.76% | 85.88% | 82.35% | -9.41 pp |
| Whisper Round-Trip CER | 60.41% | 59.38% | 43.51% | -16.90 pp |
| Shobdo-ASR Round-Trip WER | 71.76% | 57.65% | 44.71% | -27.05 pp |
| Shobdo-ASR Round-Trip CER | 39.59% | 36.91% | 31.75% | -7.84 pp |
| Valid Samples | 6 | 6 | 6 | 0 |

#### 24 kHz HF Evaluation Sample WAVs (`muhib-karim/shobdo-v3-tts`)

| Sample | Prompt | Epoch-0 Baseline (24 kHz) | Best (`epoch_1`, 24 kHz) |
| :--- | :--- | :---: | :---: |
| `sample_00.wav` | আমি বাংলায় কথা বলছি এবং এটি বাংলাদেশের মানুষের জন্য তৈরি ... | [sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_00.wav) | [sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_1/sample_00.wav) |
| `sample_01.wav` | আজ ঢাকায় হালকা বৃষ্টি হচ্ছে তবে বিকেলে আবহাওয়া ভালো থাকব... | [sample_01.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_01.wav) | [sample_01.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_1/sample_01.wav) |
| `sample_02.wav` | আপনার বিকাশ অ্যাকাউন্টের পাসওয়ার্ড কখনো কারও সাথে শেয়ার ... | [sample_02.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_02.wav) | [sample_02.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_1/sample_02.wav) |
| `sample_03.wav` | এক হাজার দুইশো পঞ্চাশ টাকা আগামী ছাব্বিশে মার্চের মধ্যে পর... | [sample_03.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_03.wav) | [sample_03.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_1/sample_03.wav) |
| `sample_04.wav` | 1 নম্বর ওষুধ Napa 500mg সকালে ১টি ও রাতে ১টি খাওয়ার পর ৫ ... | [sample_04.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_04.wav) | [sample_04.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_1/sample_04.wav) |
| `sample_05.wav` | সিলেট ও চট্টগ্রামের আঞ্চলিক উচ্চারণ বুঝতে পারা এখন আরও সহজ... | [sample_05.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_0_baseline/sample_05.wav) | [sample_05.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples/epoch_1/sample_05.wav) |

### Challenger Ablation Runs (`results/v3/{asr_r64,doc_hires,tts_lowlr,tts_17b,tts_6k}`)

| Challenger | Best Selected Checkpoint | Best Metrics & Delta vs Base |
| :--- | :---: | :--- |
| `challengers/asr_r64` (LoRA `r=64`) | step `255` | FLEURS WER 59.64% (delta -30.59 pp), SUBAK WER 57.67% (delta -37.78 pp) |
| `challengers/doc_hires` | step `100` | Composite 0.5050, Porcha F1 0.7615, Rx Brand F1 0.4667 |
| `challengers/tts_lowlr` | best epoch `2` (vs latest `3`) | Whisper CER 46.60% (delta -9.48 pp), WER 82.35%, Shobdo-ASR CER 30.72% ([sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/challengers/tts_lowlr/samples/epoch_2/sample_00.wav)) |
| `challengers/tts_17b` | best epoch `1` (vs latest `3`) | Whisper CER 43.51% (delta -16.90 pp), WER 82.35%, Shobdo-ASR CER 31.75% ([sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/challengers/tts_17b/samples/epoch_1/sample_00.wav)) |
| `challengers/tts_6k` | best epoch `3` (vs latest `3`) | Whisper CER 48.04% (delta -13.20 pp), WER 88.24%, Shobdo-ASR CER 41.65% ([sample_00.wav](https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/challengers/tts_6k/samples/epoch_3/sample_00.wav)) |

---

## 3. Zero-Leakage & Licensing Hygiene

- **Audio zero-leakage:** Normalized `google/fleurs` (`bn_in/test`) and `SUST-CSE-Speech/SUBAK.KO` (`test`) utterances are registered in `held_texts` before any training shard (`SUBAK.KO` train, `IndicTTS`, `Ben-10`, `CommonVoice`) is accepted; `SUBAK.KO` YouTube rows (`"yt"` in `file_path`) are excluded across both training and evaluation.
- **Document zero-leakage:** Held-out `BN-HTRd` pages are isolated by both `source_id` (`held_sids`) and normalized label text (`held_texts`) prior to loading training shards. Synthetic Porcha and Prescription test splits use isolated seeds (`99002`, `99001`).
- **Permissive licensing:** All Shobdo v3 code and adapters are Apache-2.0 (`openai/whisper-large-v3-turbo` is MIT; `Qwen3-VL-4B-Instruct` and `Qwen3-TTS-12Hz` are Apache-2.0).

---

## 4. Reproducible Workflows

```bash
# 1. Run GPU baselines on Colab via launch_v3_job.py
python3 scripts/v3/launch_v3_job.py --account muhib --session shobdo-v3-bench --script scripts/v3/bench_v3_baselines.py --out-dir results/v3/baselines

# 2. Harvest real metrics from Hugging Face Hub and render Model Cards + Roadmap locally
python3 scripts/v3/publish_v3_cards.py --fetch-hf

# 3. Publish updated README.md model cards to all 3 Hugging Face repositories
python3 scripts/v3/publish_v3_cards.py --fetch-hf --push

# 4. Run Shobdo v3 CLI commands locally
shobdo v3 status
shobdo v3 transcribe docs/samples/audio/voice_bd_female.wav
shobdo v3 read-doc path/to/doc.jpg --mode auto
shobdo v3 read-prescription path/to/rx.jpg --ref-audio docs/samples/audio/voice_bd_female.wav --out-wav rx_out.wav
shobdo v3 speak-clone "আমি বাংলায় কথা বলছি।" --ref-audio docs/samples/audio/voice_bd_female.wav --out-wav tts_out.wav
```

---

## 5. Milestone Checklist

- [x] `shobdo_v3/` Bangla pharma grounding (`pharma_bd.py`), document/porcha/prescription synthesizer (`doc_synth.py`), and `ShobdoV3Engine` runtime (`runtime.py`)
- [x] `shobdo v3` CLI subcommands (`status`, `transcribe`, `read-doc`, `read-prescription`, `speak-clone`, `ground-med`, `explain-rx`)
- [x] `scripts/v3/train_asr_v3.py`, `scripts/v3/train_doc_v3.py`, `scripts/v3/train_tts_v3.py`, `scripts/v3/launch_v3_job.py`
- [x] `scripts/v3/bench_v3_baselines.py` standalone GPU baseline suite & strict finite JSON output
- [x] `scripts/v3/publish_v3_cards.py` dry card generation & `docs/SHOBDO_V3_ROADMAP.md` sync
- [x] Harvest converged GPU `eval_metrics.json` across ASR, Doc, TTS, and Baselines
- [x] Push final metric-backed model cards to Hugging Face Hub (`--fetch-hf --push`)
