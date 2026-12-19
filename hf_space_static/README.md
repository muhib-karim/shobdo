---
title: Shobdo v3.5 Bangla Studio
emoji: 🎙️
colorFrom: green
colorTo: red
sdk: static
app_file: index.html
license: apache-2.0
pinned: false
short_description: 7-repo Bangla Voice OS, live SOTA board & error lab
---

# Shobdo v3.5 Bangla Studio (Static Space)

Zero-backend, mobile-first static Space (`sdk: static`) for the **Shobdo v3.5** 7-repo Bangla Voice OS, built around a **Zero-WER Offline Bangla Dictation** mission and documented under the **Shantiniketan Archival Paper & Alpona Ink** system (`DESIGN.md`):

1. **Offline Mobile & Desktop Dictation Hub**: Live fetches `offline_exports.json` from [`muhib-karim/shobdo-v3-asr-mobile`](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile) (`openai/whisper-small` 244M) and [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/muhib-karim/shobdo-v3-asr) (`openai/whisper-large-v3-turbo` 809M), providing 1-click downloads for `GGML/GGUF` (`Q4_K`, `Q5_0`, `Q8_0`), `CTranslate2 INT8`, and `ONNX INT8` along with 3-step setup instructions for Android **FUTO Voice Input**, **WhisperBoard**, **iOS / MacWhisper**, and **`shobdo v3 dictate`**, plus a client-side Bangla dictation post-processor lab.
2. **Live 7-Repo Multi-Architecture SOTA Leaderboard**: Fetches live `eval_metrics.json` from all 7 Hugging Face Hub repositories plus `baselines_v3.json` from `muhib-karim/shobdo-v3-asr`, comparing Mobile 244M, Flagship 809M, W2V-BERT 2.0 CTC 605M, Qwen3-ASR 1.7B, and the 4-arch ROVER Ensemble against external SOTA (`tugstugi`, `BanglaASR`, zero-shot Whisper/Qwen) across all 5 splits with verified numeric win badges and offline fallback snapshot.
3. **Bangla Error Anatomy & Spoken-Punctuation Dictation Lab**: Client-side pure-DOM analyzer with 1-click presets (Dhaka Banglish, Sylheti dialect, bKash fintech, Medical Rx) reporting exact Unicode canonicalization (`ড়/ঢ়/য়` nukta repair, split-kar merges), spoken punctuation conversions, repetition-loop collapse, and exact Levenshtein WER/CER/S/D/I breakdown with token diff chips.
4. **Live HF Benchmarks & Autoresearch Frontier**: Compares Step/Epoch 0 baselines against best and latest checkpoints across all tracks with responsive container-query tables (`320px-390px` mobile cards).
5. **Bangla Prescription -> Plain Bangla Voice Explainer**: Grounds medicine brands against the 334-brand Bangladesh DGDA/MedEx catalog, translates dosage codes like `1+0+1` into clear spoken Bangla, and plays browser SpeechSynthesis or 24 kHz `Shobdo-TTS-v3` evaluation WAVs.
6. **Porcha / Khatian Land Table & CLI Quickstart**: Inspects Bangladeshi *Porcha/Khatian* HTML table schemas with downloadable CSV and copyable `shobdo v3` CLI / HTTP commands.

## 7-Repo Hugging Face Hub Fleet

- Static Space: [muhib-karim/shobdo-v3-studio](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio)
- Mobile Dictation ASR (244M): [muhib-karim/shobdo-v3-asr-mobile](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile)
- Flagship ASR (809M Whisper-large-v3-turbo): [muhib-karim/shobdo-v3-asr](https://huggingface.co/muhib-karim/shobdo-v3-asr)
- Non-Autoregressive CTC ASR (605M W2V-BERT 2.0): [muhib-karim/shobdo-v3-asr-ctc](https://huggingface.co/muhib-karim/shobdo-v3-asr-ctc)
- LLM-Backbone ASR (1.7B Qwen3-ASR): [muhib-karim/shobdo-v3-asr-qwen](https://huggingface.co/muhib-karim/shobdo-v3-asr-qwen)
- 5-Gram Bengali KenLM Rescorer (6M lines): [muhib-karim/shobdo-v3-rescorer](https://huggingface.co/muhib-karim/shobdo-v3-rescorer)
- Document / Prescription / Porcha VLM (4B): [muhib-karim/shobdo-v3-doc](https://huggingface.co/muhib-karim/shobdo-v3-doc)
- Zero-Shot Voice Cloning TTS (24 kHz): [muhib-karim/shobdo-v3-tts](https://huggingface.co/muhib-karim/shobdo-v3-tts)
- GitHub Repository: [muhib-karim/shobdo](https://github.com/muhib-karim/shobdo)
- License: Apache-2.0
