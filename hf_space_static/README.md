---
title: Shobdo v3 Bangla Studio
emoji: 🎙️
colorFrom: green
colorTo: red
sdk: static
app_file: index.html
license: apache-2.0
pinned: false
short_description: Offline Bangla dictation, Rx voice & live v3 studio
---

# Shobdo v3 Bangla Studio (Static Space)

Zero-backend, mobile-first static Space (`sdk: static`) for **Shobdo v3.0.0** Bangla AI, built around a **Zero-WER Offline Bangla Dictation** mission and documented under the **Shantiniketan Archival Paper & Alpona Ink** system (`DESIGN.md`):

1. **Offline Mobile & Desktop Dictation Hub**: Live fetches `offline_exports.json` from both [`muhib-karim/shobdo-v3-asr-mobile`](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile) (`openai/whisper-small` 244M) and [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/muhib-karim/shobdo-v3-asr) (`openai/whisper-large-v3-turbo`), providing 1-click downloads for `GGML/GGUF` (`Q4_K`, `Q5_0`, `Q8_0`), `CTranslate2 INT8`, and `ONNX INT8` along with 3-step setup instructions for Android **FUTO Voice Input**, **WhisperBoard**, **iOS / MacWhisper**, and **`shobdo v3 dictate`**, plus a client-side Bangla dictation post-processor lab.
2. **Live HF Benchmarks & Autoresearch Frontier**: Fetches live `eval_metrics.json` directly from all four Hugging Face Hub repositories (`shobdo-v3-asr`, `shobdo-v3-asr-mobile`, `shobdo-v3-doc`, `shobdo-v3-tts`) and compares Step/Epoch 0 baselines against best and latest checkpoints across all splits with responsive container-query tables (`320px-390px` mobile cards).
3. **Bangla Prescription -> Plain Bangla Voice Explainer**: Grounds medicine brands against the 334-brand Bangladesh DGDA/MedEx catalog (334 DGDA entries), translates dosage codes like `1+0+1` into clear spoken Bangla, and plays browser SpeechSynthesis or 24 kHz `Shobdo-TTS-v3` evaluation WAVs.
4. **Porcha / Khatian Land Table & CLI Quickstart**: Inspects Bangladeshi *Porcha/Khatian* HTML table schemas with downloadable CSV and copyable `shobdo v3` CLI / HTTP commands.

## Hugging Face Hub Links

- Static Space: [muhib-karim/shobdo-v3-studio](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio)
- Flagship ASR: [muhib-karim/shobdo-v3-asr](https://huggingface.co/muhib-karim/shobdo-v3-asr)
- Mobile Dictation ASR: [muhib-karim/shobdo-v3-asr-mobile](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile)
- Document / Prescription / Porcha VLM: [muhib-karim/shobdo-v3-doc](https://huggingface.co/muhib-karim/shobdo-v3-doc)
- Zero-Shot Voice Cloning TTS: [muhib-karim/shobdo-v3-tts](https://huggingface.co/muhib-karim/shobdo-v3-tts)
- GitHub Repository: [muhib-karim/shobdo](https://github.com/muhib-karim/shobdo)
- License: Apache-2.0
