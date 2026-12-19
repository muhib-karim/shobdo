---
title: Shobdo v3 Bangla Studio
emoji: 🎙️
colorFrom: green
colorTo: red
sdk: gradio
sdk_version: "5.20.0"
app_file: app.py
license: apache-2.0
pinned: false
short_description: Prescription to plain Bangla voice, Porcha OCR, Bangla/Banglish ASR and voice cloning
---

# Shobdo v3 Bangla Studio

Practical Bangla AI for Bangladeshi families, clinics, and offices, uniting Shobdo v3 Voice OS (Option A) and Document/Healthcare VLM (Option B):

1. **Prescription -> Plain Bangla Voice (`Shobdo-Doc-v3` + `Shobdo-TTS-v3`)**: Upload a handwritten or printed Bangladeshi prescription photo. `muhib-karim/shobdo-v3-doc` (`Qwen3-VL-4B-Instruct` QLoRA) extracts medicines and schedules, grounds each brand against the 87-entry Bangladesh DGDA/MedEx catalog, and converts codes such as `1+0+1` into clear spoken Bangla (`"সকালে খাবার পর একটি, রাতে খাবার পর একটি করে..."`), optionally voiced with a 3-second cloned family voice (`muhib-karim/shobdo-v3-tts`).
2. **Handwriting & Porcha/Khatian Land Table (`Shobdo-Doc-v3`)**: Transcribe handwritten Bangla documents to Unicode NFC or convert *Porcha/Khatian* land tables into structured HTML `<table>` and downloadable CSV.
3. **Bangla & Banglish Voice Transcriber (`Shobdo-ASR-v3`)**: Transcribe Bangladeshi/Indian Bangla, regional dialects, and mixed Banglish speech with `muhib-karim/shobdo-v3-asr` (LoRA on `openai/whisper-large-v3-turbo`, CPU/GPU adaptive).
4. **3-Second Bangla Voice Cloning Studio (`Shobdo-TTS-v3`)**: Clone a natural 24 kHz Bangla voice from 3 to 6 seconds of reference speech (`muhib-karim/shobdo-v3-tts`) or audition live HF Hub evaluation samples.

## Hardware & Fallback Behavior

- **GPU Space (T4 / L4 / A100)**: Downloads and caches LoRA adapters and model weights from Hugging Face Hub on first request.
- **CPU-Only Space or Pre-Upload Mode**: Falls back gracefully to deterministic built-in prescription/Porcha/ASR demos and pre-generated HF Hub WAV samples when available, without crashing.

## Links

- HF Space Studio: [muhib-karim/shobdo-v3-studio](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio)
- HF Model Checkpoints: [muhib-karim/shobdo-v3-asr](https://huggingface.co/muhib-karim/shobdo-v3-asr), [muhib-karim/shobdo-v3-doc](https://huggingface.co/muhib-karim/shobdo-v3-doc), [muhib-karim/shobdo-v3-tts](https://huggingface.co/muhib-karim/shobdo-v3-tts)
- GitHub: [muhib-karim/shobdo](https://github.com/muhib-karim/shobdo)
- License: Apache-2.0
