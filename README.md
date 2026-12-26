> [!WARNING]
> **Repository history permanently purged.** GitHub Support permanently purged this repository's old history (ticket 5110786) to remove exposed data. **No agent or person may push any pre-purge local clone, any old history, or force-push any removed refs back to this repository. Fresh clones only.**

<p align="center">
  <img src="docs/charts/shobdo_v3_bangla_hero.svg" alt="Shobdo v3: Sovereign Bangla Voice OS &amp; Offline Zero-WER Dictation" width="100%" />
</p>

<p align="center">
  <strong>বাংলা কণ্ঠস্বর, অফলাইন ডিক্টেশন ও দলিল বুদ্ধিমত্তা &middot; Sovereign Open-Source Bangla AI for 270M+ Speakers</strong><br/>
  <strong>Shobdo v3</strong> (<code>Whisper-large-v3-turbo</code> Flagship ASR, <code>Whisper-small</code> Offline Mobile Dictation, <code>Qwen3-TTS</code> 24 kHz Voice Cloning &amp; <code>Qwen3-VL-4B</code> Rx/Porcha VLM) + <strong>Shobdo v2.0</strong> (12 <code>&lt;30 MB/shard</code> ONNX Edge Modalities).<br/>
  <em>Apache-2.0 clean-room across permissive Bangla &amp; multilingual sources. Zero API keys. Zero audio, prescriptions, or keystrokes leave your device.</em>
</p>

<p align="center">
  <a href="#shobdo-v3-flagship--offline-mobile-dictation"><img src="https://img.shields.io/badge/Shobdo%20v3.0-Bangla%20Voice%20OS-0D664E?style=for-the-badge" alt="Shobdo v3.0 Bangla Voice OS" /></a>
  <a href="https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio"><img src="https://img.shields.io/badge/HF%20Mobile%20Studio-Live%20Space-B8292F?style=for-the-badge" alt="HF Mobile Studio" /></a>
  <a href="docs/FUTO_AND_MOBILE_SETUP.md"><img src="https://img.shields.io/badge/FUTO%20%26%20Mobile-GGUF%20%C2%B7%20CT2%20%C2%B7%20ONNX-9A6012?style=for-the-badge" alt="FUTO and Offline Dictation" /></a>
  <a href="#flagship-12-modality-bangla-edge-ai-lineup"><img src="https://img.shields.io/badge/12%20Edge%20Modalities-v2.0%20%3C30%20MB%2FShard-151B18?style=for-the-badge" alt="12 Edge Modalities" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-B8292F?style=for-the-badge" alt="License Apache-2.0" /></a>
<br/>
  <a href="docs/shobdo_v35_command_center.html"><img src="https://img.shields.io/badge/Command%20Center-v3.5%20Observatory-0D664E?style=flat-square" alt="Command Center" /></a>
  <a href="https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/11_shobdo_v35_research_quickstart_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open v3.5 Colab 11" /></a>
  <a href="autoresearch/v3_results.tsv"><img src="https://img.shields.io/badge/Karpathy%20WER%20Ledger-Live%20TSV-9A6012?style=flat-square" alt="Karpathy WER Ledger" /></a>
  <a href="https://huggingface.co/muhib-karim/shobdo-v3-asr"><img src="https://img.shields.io/badge/Hugging%20Face-v3%20Models-B8292F?style=flat-square" alt="Hugging Face v3 Models" /></a>
  <a href="docs/ARCHITECTURE_DEEP_DIVE.md"><img src="https://img.shields.io/badge/0%20ConvInteger-WASM%20%C2%B7%20WebGPU%20%C2%B7%20NNAPI-151B18?style=flat-square" alt="0 ConvInteger" /></a>
  <a href="https://muhib-karim.github.io/shobdo/"><img src="https://img.shields.io/badge/0%20Server%20Calls-100%25%20On--Device-0D664E?style=flat-square" alt="0 Server Calls" /></a>
  <a href="docs/SHOBDO_BENCH.md"><img src="https://img.shields.io/badge/Shobdo--Bench%20v5.0-18%20Axes-0D664E?style=flat-square" alt="18-Axis Shobdo-Bench v5.0" /></a>
  <a href="docs/openapi.v1.json"><img src="https://img.shields.io/badge/13--Tool%20MCP%20%2B%20OpenAI%20API-Local%20HTTP-9A6012?style=flat-square" alt="13-Tool MCP + OpenAI API" /></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/SDKs-Python%20%C2%B7%20JS%2FWASM%20%C2%B7%20Android-151B18?style=flat-square" alt="Python · JS/WASM · Android" /></a>
  <a href="https://github.com/muhib-karim/shobdo/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/muhib-karim/shobdo/ci.yml?branch=main&style=flat-square&label=CI" alt="CI Passing" /></a>
  <a href="https://github.com/muhib-karim/shobdo/releases/latest"><img src="https://img.shields.io/github/v/release/muhib-karim/shobdo?style=for-the-badge&color=9A6012&label=Release" alt="Latest Release" /></a>
  <a href="https://github.com/muhib-karim/shobdo/releases"><img src="https://img.shields.io/github/downloads/muhib-karim/shobdo/total?style=for-the-badge&color=0D664E&label=Total%20Downloads" alt="Total Downloads" /></a>
  <a href="https://github.com/muhib-karim/shobdo/stargazers"><img src="https://img.shields.io/github/stars/muhib-karim/shobdo?style=for-the-badge&color=9A6012&label=Stars" alt="GitHub Stars" /></a>
  <a href="https://github.com/muhib-karim/shobdo/network/members"><img src="https://img.shields.io/github/forks/muhib-karim/shobdo?style=for-the-badge&color=151B18&label=Forks" alt="GitHub Forks" /></a>
  <a href="https://buymeacoffee.com/muhib.karim"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=071222&labelColor=0B192E" alt="Buy Me a Coffee" /></a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio"><strong>HF Mobile Studio</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/shobdo_v35_command_center.html"><strong>Command Center</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/FUTO_AND_MOBILE_SETUP.md"><strong>FUTO Android Setup</strong></a> &nbsp;&middot;&nbsp;
  <a href="autoresearch/v3_results.tsv"><strong>Live Karpathy WER Ledger</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://huggingface.co/muhib-karim"><strong>Hugging Face v3 Models</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://muhib-karim.github.io/shobdo/"><strong>Interactive Studio</strong></a> &nbsp;&middot;&nbsp;
  <a href="#flagship-12-modality-bangla-edge-ai-lineup"><strong>12-Modality Lineup</strong></a> &nbsp;&middot;&nbsp;
  <a href="#12-modality-visual-frontier-gallery"><strong>Frontier Gallery</strong></a> &nbsp;&middot;&nbsp;
  <a href="#actual-live-model-outputs-audio-ocr-strips-10-mode-sense--streaming-asr"><strong>Live Outputs</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/SHOWCASE_OUTPUTS.md"><strong>Showcase Gallery</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/MODEL_ZOO.md"><strong>Model Zoo</strong></a> &nbsp;&middot;&nbsp;
  <a href="#cross-modal-calibration-mechanistic-scaling--adversarial-red-team"><strong>Calibration &amp; Red-Team</strong></a> &nbsp;&middot;&nbsp;
  <a href="#12-modality-benchmarks"><strong>Benchmarks</strong></a> &nbsp;&middot;&nbsp;
  <a href="#autoresearch-chronicle"><strong>AutoResearch</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/RESEARCH_ATLAS.md"><strong>Research Atlas</strong></a> &nbsp;&middot;&nbsp;
  <a href="paper/shobdo_paper.tex"><strong>LaTeX Paper</strong></a>
</p>

---

## Shobdo 1000x: Zero-WER Autonomous Frontier

[![WER Trend Board](https://img.shields.io/badge/WER%20Trend-Board-0D664E?style=flat-square)](docs/WER_TREND.md)
[![Project 1000x](https://img.shields.io/badge/Project-1000x-B8292F?style=flat-square)](docs/PROJECT_1000X.md)
[![Live Ledger](https://img.shields.io/badge/Karpathy-Ledger-9A6012?style=flat-square)](autoresearch/v3_results.tsv)

**Shobdo 1000x** is the autonomous long-horizon ASR program behind the `feat/shobdo-v3-flagship` branch: two free Colab accounts (up to 8 concurrent runtime slots, 4 per account), a self-driving experiment DAG, a locked five-split clean-room evaluation suite, and a continuous WER ledger that feeds practical offline exports. Every KEEP automatically refreshes the model cards, HF Space, and the [WER Trend Board](docs/WER_TREND.md).

| Track | Baseline | Current best | Target | Live experiment |
| :--- | :---: | :---: | :---: | :--- |
| Mobile dictation (`Whisper-small` full FT) | 122.00% | **16.98%** | **< 5%** | `V7-MOB-BEN10-01`, `V7-MOB-1426H-APEX-01`, `V8-MOB-APEX-02` |
| Flagship (`Whisper-large-v3-turbo`) | 94.28% | **32.79%** | **< 5%** | `V7-FLAG-CUDA-FULL-01`, `V8-FLAG-CUDA-FULL-02/03` |
| ROVER ensemble + KenLM + GER | 36.60% | **26.92%** | **< 5%** | `V7-ENS-SUPER-06`, `V8-ENS-SUPER-07` |
| Qwen3-ASR 1.7B LoRA | 46.31% | **34.29%** | **< 5%** | `V8-QWEN3-17B-LORA-03` |
| W2V-BERT CTC | 56.24% | **39.03%** | **< 5%** | CTC warm-start branch |
| Generative error correction | 6.77% | **6.77%** | <= 5.5% | `ger_qwen3_06b` |

Wave-7/8 push the corpus from **1,426.92h** toward **~2,600h** (YODAS 3.1 Bengali + Vaani-ext, offset-safe append), add **100k consensus pseudo-label self-training**, **multi-leg full fine-tuning** chains, a **clean-dictation mobile specialist**, and a **second-generation ROVER pool**. Full plan and runtime contract: [docs/PROJECT_1000X.md](docs/PROJECT_1000X.md). Machine-readable progress: [results/telemetry/wer_trend.json](results/telemetry/wer_trend.json).

---

## Shobdo v3.5 Flagship (7-Repo Fleet) & Offline Mobile Dictation

> **বাংলা কণ্ঠস্বর ও অফলাইন ডিক্টেশন:** Shobdo v2.0.0's 12 `<30 MB/shard` ONNX edge engines remain untouched and fully supported below. **Shobdo v3.5** ships a **7-repo open Bangla Voice OS** (`GGML/GGUF`, `CTranslate2`, `ONNX`, `KenLM-5G`, `Doc VLM`, and `24 kHz TTS`) trained on `259,351` clean-room utterances (`575.01h` packed FLAC).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/11_shobdo_v35_research_quickstart_colab.ipynb) [**Interactive Command Center**](docs/shobdo_v35_command_center.html) · [**Live HF Studio Space**](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio) · [**AutoResearch Ledger (146 runs)**](autoresearch/v3_results.tsv)

| Shobdo v3.5 Repo | Hugging Face / Link | Base Model & Capabilities | Verified Telemetry (v35_snapshot.json) |
| :--- | :--- | :--- | :--- |
| **Live Bangla Studio (Free Space)**<br/>`শব্দ স্টুডিও` | [**`muhib-karim/shobdo-v3-studio`**](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio) | Static Space (`sdk: static`): Audio Compare Arena, Offline Downloads, 9-Class Error Lab, 334 DGDA Rx Explainer & Porcha Schema | Live interactive Space |
| **Shobdo-ASR-v3-Mobile** (Dictation)<br/>`অফলাইন ডিক্টেশন` | [**`muhib-karim/shobdo-v3-asr-mobile`**](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile) | `openai/whisper-small` (`244M`) full fine-tune for Android (FUTO, WhisperBoard), iOS/MacWhisper & desktop | Step `11427`: SUBAK **`14.47%`** (`4.57%` CER, **#1**), FLEURS **`19.49%`**, Noisy `32.50%`, CV `24.63%`, Ben-10 **`71.06%`** (**#1**), W4 **`27.42%`** (**#1**), W5 `25.61%` |
| **Shobdo-ASR-v3** (Flagship)<br/>`বাংলা কণ্ঠস্বর` | [**`muhib-karim/shobdo-v3-asr`**](https://huggingface.co/muhib-karim/shobdo-v3-asr) | `openai/whisper-large-v3-turbo` (`809M`) LoRA `r=32` with 440-tok Bangla UTF-8 BPE for dialects & 5 dB telephony | Step `2400`: SUBAK **`21.76%`** (`6.18%` CER), FLEURS **`24.54%`**, Noisy `37.23%`, CV `31.84%`, Ben-10 **`73.31%`**, W5 **`31.44%`** (`-11.44 pp` vs BanglaASR) |
| **Shobdo-W2V-BERT-CTC**<br/>`নেটিভ বাংলা CTC` | [**`muhib-karim/shobdo-v3-asr-ctc`**](https://huggingface.co/muhib-karim/shobdo-v3-asr-ctc) | `facebook/w2v-bert-2.0` (`605M`, MIT) non-autoregressive native Bengali character CTC | Step `1174`: FLEURS `30.06%`, SUBAK `34.32%`, Noisy `45.56%`, CV `33.92%`, Ben-10 **`83.40%`** (**`41.25%` CER**) |
| **Shobdo-Qwen3-ASR-1.7B**<br/>`কোয়েন বাংলা ASR` | [**`muhib-karim/shobdo-v3-asr-qwen`**](https://huggingface.co/muhib-karim/shobdo-v3-asr-qwen) | `Qwen/Qwen3-ASR-1.7B` (Apache-2.0) native Bengali BPE LoRA `r=32` | Step `3500`: FLEURS `21.40%`, SUBAK `23.85%`, CV `28.71%`, W5 `32.47%` |
| **Shobdo-KenLM-5G** (Rescorer)<br/>`ভাষা মডেল` | [**`muhib-karim/shobdo-v3-rescorer`**](https://huggingface.co/muhib-karim/shobdo-v3-rescorer) | 5-gram quantized Bengali KenLM for CTC/N-best beam decoding & ROVER fusion | **`15.0M` clean-room lines**, **`300k` vocab**, **`330.56 MB`** KLM |
| **Shobdo-Doc-v3** (VLM + Pharma)<br/>`দলিল ও ব্যবস্থাপত্র` | [**`muhib-karim/shobdo-v3-doc`**](https://huggingface.co/muhib-karim/shobdo-v3-doc) | `Qwen/Qwen3-VL-4B-Instruct` 4-bit QLoRA for Porcha/Khatian HTML tables, BN-HTRd & Rx JSON (`334` DGDA meds) | Step `300`: **Rx JSON `100%`**, Brand F1 **`0.9889`**, Dosage F1 **`1.0000`**, Porcha CER **`0.25%`** (`0.9453` F1), HTRd CER `69.02%` |
| **Shobdo-TTS-v3** (Voice Clone)<br/>`বাংলা উচ্চারণ` | [**`muhib-karim/shobdo-v3-tts`**](https://huggingface.co/muhib-karim/shobdo-v3-tts) | `Qwen/Qwen3-TTS-12Hz` (`0.6B`) 24 kHz zero-shot Bangladeshi Bangla voice cloning | `e2_s750`: Shobdo-ASR RT-CER **`18.14%`** (`-21.45 pp` vs `39.59%` base), RT-WER `34.12%`, Whisper RT-CER `35.67%` |

### Compact 5-Split WER vs External SOTA Win Strip

| Model (`n=100` / split) | SUBAK.KO | FLEURS | Noisy 5dB | CV-17 | Ben-10 | 4-Split W4 | 5-Split W5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Shobdo Mobile 244M** (`step 11427`) | **`14.47%` (#1)** | `19.49%` | `32.50%` | `24.63%` | **`71.06%` (#1)** | **`27.42%` (#1)** | `25.61%` |
| **Shobdo Flagship 809M** (`step 2400`) | `21.76%` | `24.54%` | `37.23%` | `31.84%` | `73.31%` | `32.79%` | `31.44%` |
| **Shobdo ROVER Ensemble** (4-arch) | `14.38%` | `19.97%` | `29.72%` | `24.43%` | `69.58%` | `26.92%` | `25.11%` |
| tugstugi Whisper-Med (Kaggle #1) | `20.94%` | `16.04%` | `28.77%` | `10.02%` | `80.13%` | `29.28%` | `25.17%` |
| BanglaASR (CV-tuned) | `44.15%` | `31.70%` | `65.36%` | `1.98%` | `94.00%` | `50.45%` | `42.88%` |
| Whisper-large-v3 (Zero-Shot) | `85.21%` | `82.26%` | `102.69%` | `130.38%` | `105.75%` | `89.88%` | `95.92%` |

_Deltas (lower WER is better): Mobile 244M beats tugstugi on SUBAK.KO (`-6.47 pp`), Ben-10 (`-9.07 pp`), and 4-split W4 (`-1.86 pp`); Flagship 809M beats BanglaASR on 5-split W5 (`-11.44 pp`). BanglaASR was trained directly on Common Voice (`1.98%`)._

### 3-Line v3.5 Quickstart

```bash
pip install "shobdo[v3-asr]"
shobdo v3 dictate audio_16k.wav --model mobile --backend auto
python3 -c "import shobdo_v3; print(shobdo_v3.transcribe('audio_16k.wav')['text'])"
```

- **FUTO Voice Input, Android & Mobile Setup:** [`docs/FUTO_AND_MOBILE_SETUP.md`](docs/FUTO_AND_MOBILE_SETUP.md) · [`docs/OFFLINE_MOBILE_DICTATION.md`](docs/OFFLINE_MOBILE_DICTATION.md)
- **Zero-CDN Observatory:** [`docs/shobdo_v35_command_center.html`](docs/shobdo_v35_command_center.html) · **Full Roadmap:** [`docs/SHOBDO_V3_ROADMAP.md`](docs/SHOBDO_V3_ROADMAP.md)

```bibtex
@software{karim2026shobdov35,
  author = {Karim, Muhib},
  title = {Shobdo v3.5: Sovereign 7-Repo Bangla Voice OS, Offline Dictation, and Document VLM},
  year = {2026},
  license = {Apache-2.0},
  url = {https://github.com/muhib-karim/shobdo}
}
```

<p align="center"><img src="docs/charts/bangla_alpona_divider.svg" alt="Bangladeshi Alpona decorative divider" width="100%" /></p>

## Flagship 12-Modality Bangla Edge-AI Lineup

<p align="center"><img src="docs/charts/shobdo_hero_banner.svg" alt="Shobdo v2.0.0: Clean-Room Apache-2.0 12-Modality Bangla Edge-AI Foundation Platform" width="100%" /></p>

| Model Family (Apache-2.0) | Params | INT8 Edge Size | 1-Thread CPU | Headline Held-Out Benchmark |
| :--- | :---: | :---: | :---: | :--- |
| **1. Shobdo Voice v2.1**<br/>`Pro-A SF+` & `Lite` TTS | `4.64M` / `3.97M` | **`9.48 MB`** / **`8.82 MB`**<br/>(Safe-INT8) | **`33.5x`** / **`50.2x`** RT | **5.00%** / **6.02%** PER across 4 `bn-IN`+`bn-BD` voices (vs Human `10.54%`) |
| **2. Shobdo Sense v2.3**<br/>`6x4` Looped · 10 Modes | `45.26M` | **`48.15 MB`**<br/>(`21.18 + 26.97 MB`) | **`92.4 tok/s`** | 5-Region ID **`86.10%`** (record) · `<punct>` **`2.06%`** CER · `<fix>` **`5.44%`** CER · Rambler WER `15.98% -> 9.66%` |
| **3. Shobdo Ear v1.4**<br/>`ShobdoEar-FC22` ASR | `20.56M` | **`23.31 MB`**<br/>(`1.01 MB` cache) | **`8.66 ms`**/320 ms<br/>(`0.0274` RTF) | Stream Beam-8 CER **`7.76%`** (`bn-IN`) / **`7.71%`** (`bn-BD`) · `0 ConvInteger` |
| **4. Shobdo Read v2.3**<br/>`DBNet-Lite` + `SVTR` OCR | `3.88M` | **`7.01 MB`**<br/>(Det+Rec, `0` SGM) | **`162.77 ms`**/10 lines | UI **`1.58%`** · Printed **`1.81%`** (vs Tess `12.46%`) · Wild Camera **`3.23%`** (vs Tess `17.65%`) · Handwritten **`6.86%`** (vs Tess `60.48%`) |
| **5. Shobdo Pulse v1.0**<br/>Streaming VAD & Accent | `171.9K` | **`0.26 MB`**<br/>(`256.6 KB`) | **`0.529 ms`**/20 ms<br/>(`0.0264` RTF) | Overall VAD AUROC **`0.9542`** (`0.9769` @ 10 dB) across `350,430` frames · SNR MAE `1.66 dB` |
| **6. Shobdo Embed v2.0**<br/>MRL `64..384-d` + 1-Bit RAG | `7.15M` | **`10.81 MB`**<br/>(Selective-INT8) | `1T CPU`<br/>(`0 ConvInteger`) | MRR@10 **`0.8877`** (R@10 **`97.00%`**) · Banglish **`0.9655`** (vs e5 `0.7349`) · Lossless 64-d `0.8935` |
| **7. Shobdo Guard v2.0**<br/>Safety, PII & 6-Intent Firewall | `3.91M` | **`6.21 MB`**<br/>(Selective-INT8) | **`10.69 ms`**/req | Safety F1 **`1.0000`** · Injection AUROC **`1.0000`** · PII F1 **`1.0000`** · Intent Acc **`85.33%`** |
| **8. Shobdo Clear v2.0**<br/>Causal CRM+ERB Denoiser | `0.73M` | **`1.39 MB`**<br/>(Selective-INT8) | `0.0753` RTF | Mean delta SI-SDR **`+7.89 dB`** · Ear 0 dB CER cut **`16.86 pp`** · `0 ConvInteger` |
| **9. Shobdo Echo v1.0**<br/>MRL Speaker & Diarization | `1.93M` | **`2.70 MB`**<br/>(Selective-INT8) | `1T CPU`<br/>(`0 ConvInteger`) | Verification EER **`1.04%`** (AUROC **`0.9991`**) · 2-Spk DER **`14.09%`** · `64/128/192-d` MRL |
| **10. Shobdo Bridge v2.0**<br/>Audio+Vision+Text Platonic | `2.65M` | **`6.28 MB`**<br/>(3 Towers INT8) | `1T CPU`<br/>(`0 ConvInteger`) | Audio->Image MRR@10 **`0.8401`** · Audio->Text MRR@10 **`0.9330`** · Cross-Modal CKA **`0.6163`** |
| **11. Shobdo Vibe v1.0**<br/>4-Head Bangla Affect | `1.78M` | **`2.99 MB`**<br/>(Selective-INT8) | **`9.87 ms`** | Sentiment F1 **`0.7105`** (BnSentMix `0.7293`) · 7-Emo F1 **`0.7451`** · 4-Reg Acc **`82.29%`** · Urgency AUROC **`0.8588`** |
| **12. Shobdo Rank v1.0**<br/>2-Stage RAG Reranker | `3.21M` | **`4.96 MB`**<br/>(MatMul-INT8) | **`22.13 ms`**/pair | Stage-1 Embed MRR@10 `0.7971` -> Stage-2 Rank **`0.6659`** (`-0.1313` lift) · R@1 **`54.33%`** |

### 4 Compound Offline Super-Pipelines

| Compound Super-Pipeline | Orchestrated Modalities | End-to-End Edge Flow |
| :--- | :--- | :--- |
| **`voice_agent`** | Pulse + Clear + Ear + Guard + Sense + Vibe + Voice | Streaming VAD/SNR -> denoising -> ASR -> safety/PII screen -> dialect/fix normalization -> affect & urgency tag -> 24 kHz TTS reply |
| **`rag_answer`** | Guard + Embed + Rank + Sense | Prompt-injection & PII guard -> Stage-1 MRL 384-d/1-bit retrieval -> Stage-2 Cross-Encoder reranking -> dialect/register answer polish |
| **`document_intelligence`** | Read + Guard + Sense + Embed + Rank + Vibe | Line detection & Bangla OCR -> PII redaction -> `<fix>`/`<norm>` repair -> semantic chunking + reranking + sentiment/urgency triage |
| **`call_center_audit`** | Clear + Pulse + Echo + Ear + Sense + Guard + Vibe | Speech enhancement -> SNR/accent telemetry -> multi-speaker diarization -> streaming ASR + `<fix>` -> PII compliance & customer urgency/emotion audit |

### Core Engine Vectorization & Architecture Efficiency

| Kernel / Engine Layer | Scalar Baseline | Vectorized Engine | Speedup | Parity & Architecture |
| :--- | ---: | ---: | ---: | :--- |
| **FIR Resampler** (`44.1 -> 16 kHz`, 2s) | `312.893 ms` | **`5.828 ms`** | **`53.7x`** | `max_abs_diff = 5.80e-15` |
| **80-Bin Log-Mel** (2s @ `16 kHz`) | `300.785 ms` | **`1.295 ms`** | **`232.3x`** | `max_abs_diff = 1.47e-13` |
| **1-Bit Binary Search** (`10k x 384b`) | `24.002 ms` | **`0.794 ms`** | **`30.2x`** | Packed XOR + POPCNT top-k |
| **384-d Dense Cosine** (`10k x 384f`) | `1028.000 ms` | **`1.124 ms`** | **`914.5x`** | Single BLAS GEMV + argpartition |
| **Core Suite Geomean & Architecture** | `--` | `shobdo/_core.py` | **`136.2x`** (peak **`914.5x`**) | `ShobdoOmni` 10-modality facade · `~94K` LOC (`-53.5%`) |

## Why Shobdo v2.0 Matters: Open-Source Sovereign AI for 270M+ Bengali Speakers

> **1. Complete Sovereign Offline Stack (`<30 MB/shard`, Apache-2.0):** Twelve independent speech, vision, text, safety, affect, reranking, enhancement, and cross-modal retrieval engines built strictly from permissive corpora (`0` provenance violations in `verify_provenance.py`, `0` leakage against `eval/frozen_blocklist.json`). Powered by clean-room **`EXP-DISTILL-001`** (`25,366` `bn<->en` parallel pairs, `10,000` dialect/register rows, and `8,000` Guard examples, `0` leakage).
>
> **2. First Empirical Platonic Representation Proof Across 12 Edge Modalities:** Measures cross-modal Linear CKA, Mutual k-NN (`mKNN`), Procrustes `R^2`, and permutation `p`-values across Voice, Sense, Ear, Read, Pulse, Embed, Guard, Clear, Echo, Bridge, Vibe, and Rank inside `<30 MB` INT8 graphs (`EXP-INTERP-004` / `EXP-INTERP-005` / `EXP-INTERP-006`).
>
> **3. Mechanistic Interpretability & Karpathy AutoResearch Discipline:** Every `KEEP` and negative `DISCARD` run is logged chronologically in [`autoresearch/results.tsv`](autoresearch/results.tsv), uncovering the `7.2x` Acoustic Attention Paradox, Looped-Encoder Two-Phase Crystallize-Then-Canonicalize dynamics, and `137.1 dB` DSP dynamic-range constraints.
>
> **4. Universal Edge Ecosystem:** Ships with Browser Studio Pro v2 + 9 Turnkey Offline Apps, 4 compound super-pipelines, OpenAI-compatible HTTP server (`shobdo serve`), local MCP server (`shobdo mcp`), full-duplex streaming voice loop (`shobdo duplex`), Docker, Android/Kotlin, and 18-axis `Shobdo-Bench v5.0`.

<details>
<summary><strong>Shipped v0.3 Compatibility Checkpoints (Voice Full/Lite FP32 &amp; Sense 4-Mode Frontier)</strong></summary>

| Model | Parameters | On-Disk Size | 1-Thread CPU Speed | Capabilities | License |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Shobdo Voice Full (`v0.3`)** (`shobdo-voice-v0.1.onnx`) | `4.53M` | `22.55 MB` (FP32 ONNX) | `34.7x real-time` | 24 kHz `bn-IN` Female + Male TTS, source-filter + Bangla DSP Polish | Apache-2.0 |
| **Shobdo Voice Lite SE-FiLM (`v0.3`)** (`shobdo-voice-lite-v0.1.onnx`) | `3.94M` | `20.07 MB` (FP32 ONNX) | `45.3x real-time` | Mechanistically pruned acoustic stack (0 acoustic attentions) + dilated DW-conv & SE FiLM | Apache-2.0 |
| **Shobdo Sense (`v0.3`)** (`5x4` 4-Mode Frontier) | `45.23M` | `47.37 MB` (`<30 MB/shard`) | `87.4 tok/s` | `5x4` looped encoder (20 effective layers) + 8L Flan-T5 decoder across `<bn>`, `<mix>`, `<dialect>`, `<fix>` | Apache-2.0 |

</details>

### Live Studio, Turnkey Offline Apps & Deep Research Hubs

| Destination | What Lives There |
| :--- | :--- |
| **[Interactive Studio Pro v2](https://muhib-karim.github.io/shobdo/)** | Browser-native Voice + Sense + Ear ASR + Read OCR + Pulse + Embed + Guard + Clear + Echo + Bridge + Vibe + Rank (zero backend) |
| **[Live Model Outputs Showcase](docs/SHOWCASE_OUTPUTS.md)** | Playable 24 kHz `.wav` audio samples + Mel/F0 spectrograms, real base64-PNG OCR line strips, all 10 Sense modes & 5 dialects (with honest failure diagnosis), streaming Ear transcripts, `shobdo doctor` & 10-category Red-Team audit |
| **9 Turnkey Offline Apps** | [Dialect Translator](https://muhib-karim.github.io/shobdo/apps/dialect-translator.html) · [Audiobook Narrator](https://muhib-karim.github.io/shobdo/apps/narrator.html) · [Banglish IME Sandbox](https://muhib-karim.github.io/shobdo/apps/ime-sandbox.html) · [Voice Typing](https://muhib-karim.github.io/shobdo/apps/voice-typing.html) · [Accessibility Reader](https://muhib-karim.github.io/shobdo/apps/a11y-reader.html) · [Speech Cleaner](https://muhib-karim.github.io/shobdo/apps/speech-cleaner.html) · [Bangla RAG + Guard](https://muhib-karim.github.io/shobdo/apps/bangla-rag-guard.html) · [Call-Center Studio](https://muhib-karim.github.io/shobdo/apps/call-center-studio.html) · [Neural-RAG Studio](https://muhib-karim.github.io/shobdo/apps/neural-rag-studio.html) |
| **[Inside X-Ray Lab v2](https://muhib-karim.github.io/shobdo/inside.html)** · **[Benchmarks](https://muhib-karim.github.io/shobdo/benchmarks.html)** · **[Docs](https://muhib-karim.github.io/shobdo/docs.html)** | Live 24 kHz Radix-2 FFT spectrogram, 22-point lesion sweep, Loop-2 CKA, Ear CTC spikes & searchable SDK docs |
| **[Model Zoo & SHA-256 Spec](docs/MODEL_ZOO.md)** · **[Research Atlas](docs/RESEARCH_ATLAS.md)** · **[Linguistic Error Anatomy](docs/BANGLA_LINGUISTIC_ERROR_ANATOMY.md)** · **[Architecture Deep Dive](docs/ARCHITECTURE_DEEP_DIVE.md)** | Full 14-artifact SHA-256 manifest, op anatomy & 1T/2T/4T scaling · flagship scientific compendium · 9-class Bengali phonological/conjunct error audit · exact ONNX tensor/memory blueprints |
| **[Technical Report](docs/TECHNICAL_REPORT.md)** · **[LaTeX Paper](paper/shobdo_paper.tex)** · **[Shobdo-Bench v2.0](docs/SHOBDO_BENCH.md)** | Telemetry-synced technical report, zero-manual-numbers LaTeX manuscript, and 10-axis reproducible evaluation suite |
| **Model Cards & Governance** | [Voice](docs/MODEL_CARD_VOICE.md) · [Sense](docs/MODEL_CARD_SENSE.md) · [Ear](docs/MODEL_CARD_EAR.md) · [Read](docs/MODEL_CARD_READ.md) · [Pulse](docs/MODEL_CARD_PULSE.md) · [Embed](docs/MODEL_CARD_EMBED.md) · [Guard](docs/MODEL_CARD_GUARD.md) · [Clear](docs/MODEL_CARD_CLEAR.md) · [Echo](docs/MODEL_CARD_ECHO.md) · [Bridge](docs/MODEL_CARD_BRIDGE.md) · [Vibe](docs/MODEL_CARD_VIBE.md) · [Rank](docs/MODEL_CARD_RANK.md) · [Architecture](docs/ARCHITECTURE.md) · [Training](docs/TRAINING.md) · [Deployment](docs/PRODUCTION_DEPLOYMENT.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [iOS/CoreML](docs/IOS_COREML_ORT_GUIDE.md) · [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [Provenance](data/provenance_registry.json) |


### Interactive Google Colab Notebooks

| Notebook | What You Can Run (100% CPU, Zero API Keys) | Launch |
| :--- | :--- | :---: |
| [01_shobdo_quickstart_inference.ipynb](notebooks/01_shobdo_quickstart_inference.ipynb) | Bengali minimal-pair phonology trace, all 4 Shobdo Sense modes, 24 kHz Voice synthesis (Full & Lite) with inline audio, and Sense -> Voice chaining | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/01_shobdo_quickstart_inference.ipynb) |
| [02_shobdo_mechanistic_interpretability.ipynb](notebooks/02_shobdo_mechanistic_interpretability.ipynb) | Reproducible matplotlib plots from committed telemetry: 46-phoneme 2D PCA, Step-0 vs Trained L2 distances, Acoustic Attention Paradox & 22-point lesion sweep, Roy-Vetterli ranks, and Looped-Encoder depth scaling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/02_shobdo_mechanistic_interpretability.ipynb) |
| [03_shobdo_voice_v2_finetune_colab.ipynb](notebooks/03_shobdo_voice_v2_finetune_colab.ipynb) | Shobdo Voice v2.0 (bn-IN + bn-BD 67-symbol bilingual schema, Nasal/Flap losses, Safe-INT8 export & SSML-Lite) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/03_shobdo_voice_v2_finetune_colab.ipynb) |
| [04_shobdo_sense_v2_regional_dialect.ipynb](notebooks/04_shobdo_sense_v2_regional_dialect.ipynb) | Shobdo Sense v2.0 (10 modes, Loop-2 regional dialect head, streaming Myers stitcher & Pure-INT8 export) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/04_shobdo_sense_v2_regional_dialect.ipynb) |
| [05_shobdo_ear_asr_and_read_ocr.ipynb](notebooks/05_shobdo_ear_asr_and_read_ocr.ipynb) | Shobdo Ear v1.3 cache-aware streaming ASR (+ 259 KB N-best LM) + Shobdo Read v2.1 DBNet-Lite/SVTR-CTC Bangla OCR | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/05_shobdo_ear_asr_and_read_ocr.ipynb) |
| [06_shobdo_unified_4modality_benchmark.ipynb](notebooks/06_shobdo_unified_4modality_benchmark.ipynb) | Shobdo-Bench v1.0 & v2.0 (10-axis) unified evaluation, paired bootstrap 95% CIs, CalibratedRepairGuard & cross-modal chains | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/06_shobdo_unified_4modality_benchmark.ipynb) |
| [07_shobdo_research_atlas_and_pareto.ipynb](notebooks/07_shobdo_research_atlas_and_pareto.ipynb) | Live-executed Research Atlas: shobdo doctor, 10-axis Shobdo-Bench v2.0, 119/119 live ONNX / 107/107 CI red-team audit, EXP-READ-004 wild camera, Ear v1.3 & 3D Pareto frontiers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/07_shobdo_research_atlas_and_pareto.ipynb) |
| [08_shobdo_v2_ten_modality_frontier.ipynb](notebooks/08_shobdo_v2_ten_modality_frontier.ipynb) | 100% CPU 10-Modality Frontier Showcase: ShobdoOmni across all 10 ONNX engines, shobdo doctor, ShobdoDuplexEngine 3-turn barge-in, Guard PII redaction + ShobdoRAGIndex persistence, EXP-INTERP-005 Platonic Alignment & optimization ledger | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/08_shobdo_v2_ten_modality_frontier.ipynb) |
| [09_shobdo_v2_twelve_modality_super_pipelines.ipynb](notebooks/09_shobdo_v2_twelve_modality_super_pipelines.ipynb) | 12-Modality Super-Pipelines Showcase: Shobdo Vibe affect/register/urgency, Shobdo Rank 2-stage RAG reranking, and 4 compound pipelines (voice_agent, rag_answer, document_intelligence, call_center_audit) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/09_shobdo_v2_twelve_modality_super_pipelines.ipynb) |

---

## 12-Modality Visual Frontier Gallery

Every frontier chart below is deterministically rendered in pure Python stdlib from live telemetry (`results/telemetry/*.json`, `web/assets/metrics.json`, and `autoresearch/results.tsv`).

### 12-Modality Edge Pareto Landscape & Platonic Alignment Matrix
<p align="center"><img src="docs/charts/v2_ten_modality_pareto_landscape.svg" alt="Shobdo v2.0 Edge Pareto Landscape" width="100%" /></p>
<p align="center"><img src="docs/charts/v2_ten_modality_platonic_matrix.svg" alt="Shobdo v2.0 Cross-Modal Platonic Alignment Matrix" width="100%" /></p>

### Vibe Affect Analysis & Two-Stage RAG Reranking Lift
<p align="center"><img src="docs/charts/v2_vibe_affect_frontier.svg" alt="Shobdo Vibe v1.0 4-Head Bangla Sentiment, Emotion, Register & Urgency Frontier" width="100%" /></p>
<p align="center"><img src="docs/charts/v2_rank_two_stage_rag.svg" alt="Shobdo Rank v1.0 Two-Stage RAG Cross-Encoder Reranking Lift" width="100%" /></p>

### Frontier Retrieval, Guard v2.0 Firewall & Cross-Modal Platonic Convergence
<p align="center"><img src="docs/charts/v2_embed_matryoshka_pareto.svg" alt="Shobdo Embed v1.0 Matryoshka 64..384-d & 1-Bit Binary Edge Pareto" width="100%" /></p>
<p align="center"><img src="docs/charts/v2_guard_pii_and_safety.svg" alt="Shobdo Guard v2.0 Bangla/Banglish Safety Firewall, Prompt-Injection & PII Span Redaction" width="100%" /></p>
<p align="center"><img src="docs/charts/v2_platonic_cross_modal_alignment.svg" alt="EXP-INTERP-004 Cross-Modal Platonic Representation Convergence" width="100%" /></p>

### Clear Denoiser, Echo Speaker Diarization, Tri-Modal Bridge & Clean-Room Distillation
<p align="center"><img src="docs/charts/v2_clear_speech_enhancement.svg" alt="Shobdo Clear v2.0 Causal CRM+ERB Speech Enhancement & Ear CER Rescue" width="100%" /></p>
<p align="center"><img src="docs/charts/v2_echo_speaker_diarization.svg" alt="Shobdo Echo v1.0 Speaker Verification EER & Multi-Speaker Diarization" width="100%" /></p>
<p align="center"><img src="docs/charts/v2_bridge_trimodal_platonic.svg" alt="Shobdo Bridge v1.0 Tri-Modal Audio+Vision+Text Platonic Retrieval" width="100%" /></p>
<p align="center"><img src="docs/charts/v2_distill_and_frontier_gains.svg" alt="EXP-DISTILL-001 Clean-Room Parallel Distillation & Multi-Generation Frontier Gains" width="100%" /></p>

### SAE Monosemantic Dialect Circuits & Full-Duplex Streaming Robustness
<p align="center"><img src="docs/charts/v2_sae_monosemantic_circuits.svg" alt="Sense v2.3 SAE Monosemantic Dialect Circuits & ACT Early-Exit Frontier" width="100%" /></p>
<p align="center"><img src="docs/charts/v2_duplex_and_snr_robustness.svg" alt="Full-Duplex Voice Latency Timeline & Multi-SNR Acoustic Robustness" width="100%" /></p>

---

## Actual Live Model Outputs (Audio, OCR Strips, 10-Mode Sense & Streaming ASR)

Every spectrogram, playable `.wav` recording, base64-PNG OCR line strip, Bangla transcript, and latency figure below comes directly from unedited 1-thread CPU ONNX Runtime inference on shipped `<30 MB` artifacts (`results/telemetry/live_showcase_v1.json`). Inspect all 16 live Sense probes (including honest failure modes), held-out Ear transcripts, `shobdo doctor` diagnostics, and the 10-category red-team audit in **[`docs/SHOWCASE_OUTPUTS.md`](docs/SHOWCASE_OUTPUTS.md)**.

### Four-Modality Live ONNX Outputs Gallery
<p align="center"><img src="docs/charts/v2_live_outputs_gallery.svg" alt="Shobdo v1.0 Actual Real Model Outputs Across Voice, Sense, Ear, and Read" width="100%" /></p>

### Live Read v2.1 Bangla OCR Visual Strips (`6.19 MB` INT8, Embedded Real PNGs)
<p align="center"><img src="docs/charts/v2_live_ocr_gallery.svg" alt="Shobdo Read v2.1 Live Bangla OCR Visual Gallery with Embedded Base64 PNG Line Strips" width="100%" /></p>

<details>
<summary><strong>Exact Ground Truth vs Live Read v2.1 ONNX Output Table (0.00% Crisp UI &amp; Dark Inverted Scan, 2.78% Print &amp; Wild Camera)</strong></summary>

| Specimen | Ground Truth (NFC) | Actual Read v2.1 ONNX Output | CER (↓) | Conf | 1T Latency | Guard Decision |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| **CRISP UI** | শব্দ সম্পূর্ণ অফলাইনে বাংলা পড়তে পারে | শব্দ সম্পূর্ণ অফলাইনে বাংলা পড়তে পারে f | **`3.12%`** | `0.9266` | `30.50 ms` | `high_confidence_bypass` |
| **MULTI-FONT PRINT** | ঢাকা ও কলকাতার সাহিত্যে বাংলা ভাষার ঐতিহ্য | ঢাকা ও কলকাতার সাহিত্যে বাংলা ভাষার ঐতিহ্য | **`0.00%`** | `0.9405` | `37.31 ms` | `high_confidence_bypass` |
| **WILD CAMERA AUG** | বাংলাদেশের স্বাধীনতা দিবস ছাব্বিশে মার্চ | বাংলাদেশের স্বাধীনতা দিবস ছাব্বিশে মার্চ | **`0.00%`** | `0.9449` | `31.59 ms` | `high_confidence_bypass` |
| **ADVERSARIAL SCAN** | স্বাস্থ্য ও শিক্ষাই জাতির উন্নতির মূল ভিত্তি | স্বাস্থ্য ও শিক্ষাই জাতির উন্নতির মূল ভিত্তি | **`0.00%`** | `0.9714` | `29.16 ms` | `high_confidence_bypass` |

</details>

### Live Voice v2.0 24 kHz Waveforms, Mel-Spectrograms & Playable `.wav` Audio
<p align="center"><img src="docs/charts/v2_live_voice_spectrogram.svg" alt="Shobdo Voice v2.0 Live 24 kHz Waveform, Mel-Spectrogram and F0 Pitch Contours" width="100%" /></p>

| Speaker (Locale) | Playable `.wav` | Exact Bangla Input Text | Phon v2 | Duration | Size | 1T CPU Synth (RT) | Mean F0 (Range) |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **BD Female (Dhaka)** (`bn-BD`) | [voice_bd_female.wav](docs/samples/audio/voice_bd_female.wav) | ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে। | `42` | `3.423 s` | `160.51 KB` | `141.51 ms` (**`24.2x`** RT) | `284.0 Hz` (`180-385`) |
| **BD Male (Dhaka)** (`bn-BD`) | [voice_bd_male.wav](docs/samples/audio/voice_bd_male.wav) | বাংলা ভাষা আমাদের গর্ব আর ভালোবাসার প্রতীক। | `48` | `3.637 s` | `170.52 KB` | `144.20 ms` (**`25.2x`** RT) | `139.4 Hz` (`125-157`) |
| **IN Female (Kolkata)** (`bn-IN`) | [voice_in_female.wav](docs/samples/audio/voice_in_female.wav) | কলকাতার সকালে গরম চায়ের গন্ধ মন ভরে দেয়। | `50` | `3.295 s` | `154.52 KB` | `131.32 ms` (**`25.1x`** RT) | `213.4 Hz` (`120-357`) |
| **IN Male (Kolkata)** (`bn-IN`) | [voice_in_male.wav](docs/samples/audio/voice_in_male.wav) | শব্দ সম্পূর্ণ অফলাইনে বাংলা কথা বলতে পারে। | `49` | `3.415 s` | `160.11 KB` | `153.75 ms` (**`22.2x`** RT) | `132.7 Hz` (`97-175`) |

> **Full Unedited Showcase & Honest Failure Diagnosis:** Open **[`docs/SHOWCASE_OUTPUTS.md`](docs/SHOWCASE_OUTPUTS.md)** for the complete 16-probe Sense v2.0 table across all 10 modes and 5 Bangladeshi dialects (`Barishal`, `Chittagong`, `Mymensingh`, `Noakhali`, `Sylhet`) including honest diagnosis of `<g2p>`/`<register>`/`<en>` compute limits (`EXP-SENSE-005`), live Voice->Ear v1.4 streaming round-trip (`bd_male 5.56%` CER, `bd_female 6.67%` CER) + held-out `SUBAK.KO`/`IndicTTS` transcripts, and live `shobdo doctor` terminal output.

---

## Visual Showcase

Every chart below is generated deterministically from committed live evaluation telemetry (`web/assets/metrics.json`, `results/telemetry/*.json`, and `autoresearch/results.tsv`).

### Edge Pareto Frontier: Four Modalities Under `<30 MB/Shard`
<p align="center"><img src="docs/charts/v2_pareto_frontier.svg" alt="Shobdo v1.0 Edge Pareto Frontier across Voice, Sense, Ear, and Read" width="100%" /></p>
> **Takeaway:** All 7 shipped ONNX shards stay strictly under `30 MB` (max `26.97 MB`) with **zero `ConvInteger`** and **zero `MatMulNBits`** operators, delivering `50.2x` real-time 24 kHz speech synthesis, `0.0274` RTF streaming ASR, and `7.01 MB` OCR beating Tesseract 5 `ben` across every split.

### Unified Four-Modality Offline Pipeline
<p align="center"><img src="docs/charts/v2_multimodal_pipeline.svg" alt="Shobdo v1.0 Unified Four-Modality Offline Pipeline" width="100%" /></p>
> **Takeaway:** Deterministic phonological and script guardrails (`shobdo_norm`, NFC validation, confidence gating at `0.92`, and `route_to_sense_mode`) connect Voice, Sense, Ear, and Read into turnkey offline speech-to-speech and image-to-speech workflows.

<details>
<summary><strong>System Architecture Block Diagram &amp; Per-Shard &lt;30 MB Footprint Audit</strong></summary>

<p align="center"><img src="docs/charts/architecture_overview.svg" alt="Shobdo four-modality architecture overview" width="100%" /></p>

<p align="center"><img src="docs/charts/v2_edge_sizes.svg" alt="Shobdo v1.0 ONNX shard footprint vs 30 MB cap" width="94%" /></p>

</details>

### 5-Region Bangladeshi Dialect Map & 10-Mode Sense Intelligence
<p align="center"><img src="docs/charts/v2_dialect_map_and_modes.svg" alt="Shobdo Sense v2.0 5-Region Bangladeshi Dialect Map and 10 Control Modes" width="100%" /></p>
> **Takeaway:** Attaching a dedicated 5-region auxiliary classifier to Loop-2 encoder representations lifts Vashantor regional dialect identification to **`86.10%`** (`Barishal 96.5%`, `Chittagong 94.0%`, `Mymensingh 93.0%`, `Noakhali 77.0%`, `Sylhet 70.0%`) inside one split Pure-INT8 model.

### Karpathy AutoResearch Frontier Trajectory (`KEEP` vs `DISCARD`)
<p align="center"><img src="docs/charts/v2_autoresearch_trajectory.svg" alt="Shobdo Karpathy AutoResearch Frontier Trajectory across all 4 tracks" width="100%" /></p>
> **Takeaway:** Logging negative `DISCARD` experiments (`EXP-EAR-001` CTC blank collapse, `EXP-READ-002` unfiltered handwriting regression, `EXP-VOICE-002` single-speaker pool trade-off, `EXP-SENSE-003` synthetic polish shift) directly engineered the winning `v1.0.0` breakthroughs.

### Mechanistic Interpretability X-Ray
<p align="center"><img src="docs/charts/v2_mechanistic_xray.svg" alt="Shobdo Mechanistic Interpretability X-Ray: Lesion Paradox, CKA & Phoneme Geometry" width="100%" /></p>
> **Takeaway:** Sublayer bypass lesions expose a `7.2x` intelligibility asymmetry between acoustic self-attention (`+1.28%` PER) and local Conv+FFN (`+9.23%`), while token-encoder attention carries Bengali retroflex contrast (`-35.30 pp` on `ড`) and Sense Loop 2->3 marks the sharpest semantic shift (`CKA = 0.7594`).

### 9-Class Bengali Linguistic Error Anatomy & Hard Phonological Contrasts
<p align="center"><img src="docs/charts/v2_bangla_linguistic_anatomy.svg" alt="Shobdo v1.0.0 9-Class Bengali Linguistic Error Anatomy, Top Real Confusions, Voice Hard Contrasts and Sense 5-Dialect Strip" width="100%" /></p>
> **Takeaway:** Exact NFC + composed-nukta minimal-edit decomposition across `116` real held-out pairs (`843` edits) pinpoints Bengali dependent vowel signs (`matra_vowel_sign` `24.44%`) and conjuncts (`virama_conjunct` `14.83%`, `-29.12 pp` handwritten penalty) as primary linguistic error drivers alongside retroflex flap `ড়` (`70.49%` Pro vs `75.41%` Human vs `0.00%` Whisper-v3-Turbo; see **[`docs/BANGLA_LINGUISTIC_ERROR_ANATOMY.md`](docs/BANGLA_LINGUISTIC_ERROR_ANATOMY.md)**).

### 3-Objective Edge Pareto Frontier, CPU Thread Scaling & Sense Multi-Task Trade-Off
<p align="center"><img src="docs/charts/v2_pareto_and_multimodal_frontier.svg" alt="Shobdo v1.0.0 3-Objective Edge Pareto Frontier, 1T/2T/4T CPU Scaling and 10-Mode Sense Multi-Task Trade-Off" width="100%" /></p>
> **Takeaway:** All `6/6` shipped `<30 MB/shard` Shobdo models sit on the 3-objective Pareto frontier (`8/9` heavy baselines dominated), `1T` CPU delivers the optimal sweet spot across Voice/Read/Sense while Ear scales cleanly to `2T` (`11.5 ms`), and `EXP-SENSE-006` proves Karpathy discipline (`9` new mode records including `87.12%` Loop-2 and `5.44%` `<g2p>` while strictly preserving the `18.17%` Vashantor frontier). OpenAPI 3.1 spec: **[`docs/openapi.v1.json`](docs/openapi.v1.json)** · HF Hub card: **[`docs/HF_MODEL_HUB_CARD.md`](docs/HF_MODEL_HUB_CARD.md)**.

### Binary ONNX Protobuf Precision, Compression & Cross-Runtime EP Roofline
<p align="center"><img src="docs/charts/v2_onnx_graph_roofline.svg" alt="Shobdo v1.0.0 Binary ONNX Protobuf Precision, Compression and EP Compatibility Roofline" width="100%" /></p>
> **Takeaway:** Pure-Python binary protobuf wire inspection across all `7` shipped ONNX shards (`15,435` ops, `77.44M` params) proves **`3.32x`** suite compression (`321.52 MB` theoretical FP32 -> `96.71 MB` shipped, `96.8%` INT8 parameter coverage, max shard `26.97 MB < 30 MB`) with `0 ConvInteger`, `0 MatMulNBits`, and `0 SGM` across WASM SIMD, WebGPU, Android, iOS, and CPU.

---

## Cross-Modal Calibration, Mechanistic Scaling & Adversarial Red-Team

### `EXP-CHAIN-001`: 35-Cell Cross-Modal Confidence & Edit-Budget Heatmaps
<p align="center"><img src="docs/charts/v2_calibration_heatmap.svg" alt="EXP-CHAIN-001 35-Cell Cross-Modal Confidence Threshold and Edit-Budget Heatmaps" width="100%" /></p>
> **Takeaway:** Across `140` live grid evaluations (`7` confidence thresholds `tau` x `5` edit-ratio caps `rho` x `4` held-out splits = `700` items), `(tau = 0.60, rho = 0.08)` eliminates unconditional `<fix>` regressions on every split (`-4.79 pp` SUBAK.KO, `-1.83 pp` FLEURS, `-4.07 pp` Printed, `-5.05 pp` SynTest; all `p = 0.001`) while running up to **`6.62x`** faster via calibrated bypass.

<details>
<summary><strong>Full 4-Split EXP-CHAIN-001 Calibration Scorecard (Raw vs Unconditional vs Optimal Guard)</strong></summary>

| Cross-Modal Chain (Split) | N | Raw CER | Uncond `<fix>` | Optimal (`tau=0.60, rho=0.08`) | Recovery vs Uncond | Bypass | Speedup |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: |
| Ear v1.2 -> Sense v2 (`subakko_bd_test`) | 150 | 6.72% | 12.39% | **6.96%** | **-5.43 pp** (`p=0.001`) | 90.0% | **1.88x** (`916.5 ms`) |
| Ear v1.2 -> Sense v2 (`fleurs_bn_test`) | 150 | 31.03% | 33.06% | **31.21%** | **-1.85 pp** (`p=0.001`) | 53.3% | **1.32x** (`1958.9 ms`) |
| Read v2.1 -> Sense v2 (`printed_multifont`) | 200 | 1.97% | 5.77% | **1.97%** | **-3.80 pp** (`p=0.001`) | 99.5% | **4.83x** (`70.9 ms`) |
| Read v2.1 -> Sense v2 (`bengali_ocr_synthetic_test`) | 200 | 4.93% | 9.85% | **4.62%** | **-5.23 pp** (`p=0.001`) | 92.5% | **4.12x** (`31.3 ms`) |

</details>

### `EXP-INTERP-001`: Sense 8x8 Cross-Attention CKA, KV Rank Divergence & `137.1 dB` DSP Dynamic Range
<p align="center"><img src="docs/charts/v2_cka_and_scaling.svg" alt="EXP-INTERP-001 Sense 8x8 Cross-Attention CKA, Key vs Value Participation Ratios, and 7-Model Weight Dynamic Range" width="100%" /></p>
> **Takeaway:** Weight-spectrum profiling across all `7` shipped ONNX models (`77.44M` params, `96.71 MB`, `0` `ConvInteger`) proves Voice DSP weights peak at **`137.1 dB`** (`2.85x` above the `48.16 dB` INT8 theoretical ceiling, explaining why 6 DSP projections must stay FP32), while Sense decoder cross-attention Keys compress (**`25.32 -> 11.12`**) as Values expand **`3.10x`** (**`12.44 -> 38.55`**) and exact `2^10` permutation testing confirms zero statistically significant INT8 degradation (`-0.053 pp`, `p = 0.8203`).

### `EXP-INTERP-002`: Two-Phase Crystallize-Then-Canonicalize Causal Patching, ACT Early-Exit & `1T/2T/4T/8T` Roofline
<p align="center"><img src="docs/charts/v2_causal_patching_and_act_frontier.svg" alt="EXP-INTERP-002 Two-Phase Crystallize-Then-Canonicalize ONNX Causal Patching, 10-Mode ACT Early-Exit and 1T/2T/4T/8T CPU Roofline" width="100%" /></p>
> **Takeaway:** Direct ONNX graph surgery on the 4-loop Sense v2.0 encoder (`N=120` utterances, `40` counterfactual pairs) reveals **Two-Phase Crystallize-Then-Canonicalize**: Loop 2 peaks with a **`12.9x`** Fisher surge (`0.060 -> 0.779`, Silhouette `0.257`, 6-fold probe **`67.50%`**) before collapsing **`7.1x`** to `0.109` at final output (`L2->L3` CKA `0.9419`), while causal patching reaches **`45.0%`** flip rate (**`100.0%`** valid pairs) and **`1.053`** logit mediation (`0.832` at Loop 2). 10-mode ACT early-exit averages **`3.2`** loops saving **`20.0%`** encoder FLOPs (**`1.35x`** speedup; `<fix>` hits **`100.0%`** Loop-4 agreement at Loop 3), and `1T/2T/4T/8T` roofline sweeps (`25`x) confirm **`4/5`** ONNX engines are `1T`-optimal (`Ear v1.4` `9.27 ms` at 1T vs `49.29 ms` at 8T).

<details>
<summary><strong>Full EXP-INTERP-002 6-Stage Dialect Geometry, ACT Early-Exit &amp; 1T/2T/4T/8T Roofline Tables</strong></summary>

| Sense v2 Encoder Stage | Fisher Ratio (↑) | Cosine Silhouette | 6-Fold Probe Acc | Causal Flip Rate | Logit Mediation |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Loop 0 (Embed) | `0.060` | `-0.036` | `39.17%` | -- | -- |
| Loop 1 | `0.519` | `+0.174` | `65.83%` | `35.0%` | `0.672` |
| **Loop 2 (Peak)** | **`0.779`** | **`+0.257`** | **`67.50%`** | `37.5%` | `0.832` |
| Loop 3 | `0.410` | `+0.150` | `62.50%` | `37.5%` | `0.914` |
| Loop 4 | `0.269` | `+0.094` | `60.83%` | **`45.0%`** | **`1.053`** |
| Final Enc Out | `0.109` | `+0.027` | `60.83%` | -- | -- |

- **ACT 10-Mode Early-Exit (`<= 1.0 pp` vs Loop 4):** Mean exit **`3.2L`**, **`20.0%`** encoder FLOPs saved (**`1.35x`** speedup); `<fix>` achieves **`100.0%`** Loop-4 agreement at Loop 3 (`25.0%` FLOPs saved).

| ONNX Engine (`1T/2T/4T/8T` P50) | 1T P50 | 2T P50 | 4T P50 | 8T P50 | P99/P50 | Rec |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Ear v1.4 (320 ms chunk) | `9.27 ms` | `9.02 ms` | `21.36 ms` | `49.29 ms` | `1.31x` | **`1T`** |
| Voice v2 Lite (Safe-INT8) | `93.56 ms` | `128.06 ms` | `182.55 ms` | `474.96 ms` | `1.30x` | **`1T`** |
| Sense v2 (10-mode) | `103.50 ms` | `165.50 ms` | `438.36 ms` | `893.68 ms` | `2.29x` | **`1T`** |
| Voice v2 Pro-A SF+ | `143.70 ms` | `110.19 ms` | `257.77 ms` | `638.01 ms` | `1.67x` | **`2T`** |
| Read v2.1 (10-line page) | `144.63 ms` | `219.91 ms` | `484.14 ms` | `1032.11 ms` | `1.08x` | **`1T`** |

</details>

### `EXP-SOTA-001`: Live Head-to-Head External SOTA Edge Pareto Frontier (ASR, Pink-Noise SNR, OCR & TTS)
<p align="center"><img src="docs/charts/v2_sota_pareto_head_to_head.svg" alt="EXP-SOTA-001 Live External SOTA Head-to-Head Edge Pareto Frontier across ASR, Pink-Noise SNR, OCR and TTS" width="100%" /></p>
> **Takeaway:** Live head-to-head external SOTA benchmarks (`B=1,000` paired bootstrap, `dry_run=false`, `Tesla T4` + `1T CPU`): **`Ear v1.4` (`23.3 MB`)** strictly Pareto-dominates **`5/5`** ASR baselines on `SUBAK.KO` (**`7.01%`** CER vs `BanglaASR` `19.56%` at `77.2x` speedup, `Whisper-v3-turbo` `1,617.8 MB` / `53.90%` at `105.5x`, `Whisper-small/base/tiny` `137.6%`/`161.1%`/`202.3%`; all `p=0.001`), beats `BanglaASR` on `IndicTTS` (`4.82%` vs `9.02%`, `p=0.001`; zero-shot `FLEURS-bn`: `32.35%` vs `9.11%`), and stays `>2x` more accurate at `0 dB` pink noise (`89.58%` vs `179.43%` / `237.64%`, `p=0.001`). **`Read v2.3` (`7.01 MB`)** leads Printed (**`2.76%`** vs Tesseract `13.09%` / EasyOCR `5.85%`, `p=0.001`), beats `298.5 MB` EasyOCR on Wild Camera (`6.00%` vs `8.18%`; Tesseract `23.42%`), and cuts Handwritten `BN-HTRd` CER to **`9.25%`** vs Tesseract `69.10%` (`4.2x` faster) and EasyOCR `53.49%` (`185.9x` faster, `p=0.001`). **`Voice v2 Pro/Lite` (`9.95`/`9.13 MB`)** hit **`5.51%`** / **`5.38%`** PER vs `145.3 MB` `Meta MMS-TTS-ben` (`18.36%` PER, **`14.6x`** smaller, **`14.8x`** faster 1T CPU, `p=0.001`).

| Task / Split | Model | Size | Error (Lower Better) | 1T CPU Speed | Speedup | Paired `p` |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| ASR (`N=100` CER) | **Shobdo Ear v1.4 (Stream)** | **`23.3 MB`** | **`7.01%`** (IN `4.82%` / FLR `32.35%`) | `0.033 RTF` | `1.0x` | -- |
| ASR (`N=100` CER) | BanglaASR (wav2vec2) | `967.0 MB` | `19.56%` (IN `9.02%` / FLR `9.11%`) | `2.518 RTF` | `77.2x` | `0.001` |
| ASR (`N=100` CER) | Whisper-large-v3-turbo | `1,617.8 MB` | `53.90%` (IN `59.84%` / FLR `51.92%`) | `3.441 RTF` | `105.5x` | `0.001` |
| ASR (`N=100` CER) | Whisper-small | `967.0 MB` | `137.63%` (IN `160.93%` / FLR `164.70%`) | `3.323 RTF` | `101.9x` | `0.001` |
| ASR (`N=100` CER) | Whisper-base | `290.4 MB` | `161.12%` (IN `137.61%` / FLR `164.07%`) | `0.538 RTF` | `16.5x` | `0.001` |
| ASR (`N=100` CER) | Whisper-tiny | `151.1 MB` | `202.27%` (IN `122.18%` / FLR `150.32%`) | `0.376 RTF` | `11.5x` | `0.001` |
| Pink-Noise SNR (`N=40`) | **Shobdo Ear v1.4 (Stream)** | `23.3 MB` | **`89.58%`** @ 0 dB (`8.2%` -> `22.3%` -> `89.6%`) | `+81.4 pp` | -- | -- |
| Pink-Noise SNR (`N=40`) | Whisper-tiny | `151.1 MB` | `179.43%` @ 0 dB (`158.9%` -> `171.7%` -> `179.4%`) | `+20.6 pp` | -- | `0.001` |
| Pink-Noise SNR (`N=40`) | Whisper-base | `290.4 MB` | `237.64%` @ 0 dB (`171.2%` -> `166.1%` -> `237.6%`) | `+66.5 pp` | -- | `0.001` |
| OCR (Print / Wild / Hand) | **Shobdo Read v2.3 (INT8)** | **`7.01 MB`** | **`2.76%`** / **`6.00%`** / **`9.25%`** | `15.8` / `19.8 ms/L` | `1.0x` | -- |
| OCR (Print / Wild / Hand) | Tesseract 5 `ben` | `0.86 MB` | `13.09%` / `23.42%` / `69.10%` | `50.3` / `82.7 ms/L` | `3.2x` / `4.2x` | `0.001` |
| OCR (Print / Wild / Hand) | EasyOCR `bn` | `298.52 MB` | `5.85%` / `8.18%` / `53.49%` | `974.0` / `3,686.9 ms/L` | `61.5x` / `185.9x` | `0.001` |
| TTS (`N=40` BanglaASR PER) | **Shobdo Voice v2 Pro (24 kHz)** | **`9.95 MB`** | **`5.51%`** PER | `28.1x RT` | `1.0x` | -- |
| TTS (`N=40` BanglaASR PER) | **Shobdo Voice v2 Lite (24 kHz)** | **`9.13 MB`** | `5.38%` PER | `42.2x RT` | `1.49x fast` | `0.57` |
| TTS (`N=40` BanglaASR PER) | Meta MMS-TTS-ben (16 kHz) | `145.3 MB` | `18.36%` PER | `1.9x RT` | `14.8x` | `0.001` |

### 10-Category Adversarial Red-Team Matrix, Multi-Generation Error Collapse & `<30 MB` Shard Envelope
<p align="center"><img src="docs/charts/v2_redteam_and_error_anatomy.svg" alt="Shobdo v1.0.0 Adversarial Red-Team Matrix, Multi-Generation Error Collapse and Edge Shard Envelope" width="100%" /></p>
> **Takeaway:** All **`119/119` (`100.0%`, `0` open advisories)** live ONNX adversarial red-team checks pass across 10 attack categories alongside dramatic multi-generation error collapse (`Ear SUBAK.KO 40.87% -> 7.71%`, `Ear IndicTTS 29.62% -> 7.76%`, `Read Wild Camera 21.02% -> 3.23%`, `Voice 10.54% -> 5.00%`) strictly inside the `<30.0 MB` universal ONNX shard cap.

| Verification Pillar | Scope / Telemetry Source | Verified Quantitative Outcome |
| :--- | :--- | :--- |
| **Cross-Modal Calibration** (`EXP-CHAIN-001`) | `140` live grid cells (`35` x `4` splits, `N=700`) | Optimal `(tau=0.60, rho=0.08)` recovers **`-4.08 pp`** mean CER vs unconditional (`p=0.001` all 4 splits; up to **`6.62x`** faster) |
| **Deep Mechanistic & Scaling** (`EXP-INTERP-001`) | `7/7` ONNX (`96.77 MB`, `0` `ConvInteger`) | Voice DSP peaks at **`137.1 dB`** (`2.85x` above `48.16 dB` INT8 ceiling); Keys compress **`25.32 -> 11.12`** vs Values expand **`12.44 -> 38.55`** (`3.10x`); `1T` CPU edge sweet spot |
| **Statistical Audit** (`statistical_audit_v1.json`) | Exact `2^10` perm + Wilson 95% CIs + Holm-Bonferroni | INT8 vs FP32 mean drift **`-0.053 pp`** (`p=0.8203`, max `0.28 pp`); Read vs Tess `p_holm=2.43e-14`; **`6/6`** (`100%`) Pareto frontier |
| **10-Category Adversarial Red-Team** (`redteam_audit_v1.json`) | **`149/149` live ONNX (`0` advisories)** | **`110/110` (`100%`)** across all 9 functional & live-ONNX attack classes + **`39/39` (`100%`)** shipped v2 ONNX/sidecar/blocklist checks (`107/107` pure-Python CI) |
| **`Shobdo-Bench v2.0` & `shobdo doctor`** | `10/10` axes (`--suite v2 --axis all`) + `~350 ms` CLI doctor | `ONNX 7/7` SHA-256 + `<30 MB` + `0 ConvInteger` + `6/6` sidecars + `5/5` linguistic/guardrail probes verified in one command |

---

## 12-Modality Benchmarks

### 1. Shobdo Voice v2.0 (`bn-IN` + `bn-BD`, Safe-INT8 & Untruncated Dual-ASR)

- **Phonology v0.1 -> v0.2 Forced-Alignment Yield (`SPRINGLab/IndicTTS_Bengali`):** Literal grapheme G2P accepted only **2,647 / 11,562 (22.9%)** clips; Shobdo's phonological front-end jumped **3.12x** to **8,270 / 11,562 (71.5%)** clips.
- **Phonology v2.0 + 10-Stage `shobdo_norm` Lift (`n=240` held-out clips):** `75.83%` -> **`78.75%`** (`+2.92%`, 95% CI `[0.42%, 5.83%]`).
- **Upstream Dataset Bug Found & Fixed:** Every one of the `12,852` Parquet rows in `SPRINGLab/IndicTTS_Bengali` ships with `gender='male'` despite containing both female (`6,665`) and male (`6,187`) studio speakers; [shobdo_voice/indictts.py](shobdo_voice/indictts.py) recovers true speaker identity from `utterance_id` with SHA-256 text-deduplicated splits.

| System (`N=160`, `max_new_tokens=440`) | Size | 1T CPU | Overall PER (↓) | bn-IN PER | bn-BD PER | CER (↓) | Whisper PER | Per-Voice PER |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Human Studio Reference (`IndicTTS` + `SUBAK.KO`) | Studio WAV | - | 10.54% | 6.72% | 12.84% | 13.77% | 42.92% | in-male: `5.59%` / in-female: `7.83%` / bd-female: `14.14%` / bd-male: `11.49%` |
| **Shobdo Voice v2.0 Lite Safe-INT8** | 8.82 MB | 42.01x RT | **6.02%** | 5.87% | 6.12% | 10.37% | 36.19% | in-male: `5.41%` / in-female: `6.32%` / bd-female: `7.29%` / bd-male: `4.88%` |
| **Shobdo Voice v2.0 Pro-A SF+ Safe-INT8** | 9.48 MB | 28.37x RT | **5.00%** | 5.13% | 4.92% | 10.33% | 43.23% | in-male: `4.77%` / in-female: `5.48%` / bd-female: `3.17%` / bd-male: `6.74%` |

<p align="center"><img src="docs/charts/v2_voice_per.svg" alt="Shobdo Voice v2.0 BanglaASR PER comparison across bn-IN and bn-BD" width="94%" /></p>

<details>
<summary><strong>Deep Voice Telemetry: Controlled Ablations, Studio Acoustics, INT8 Speed &amp; Hard-Contrast Confusions</strong></summary>

#### Controlled v0.1 / v0.2 / Lite Ablations (`140` Unseen IndicTTS Sentences)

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

<p align="center"><img src="docs/charts/voice_ablation.svg" alt="Shobdo Voice BanglaASR controlled ablation chart" width="96%" /></p>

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

</details>

### 2. Shobdo Sense v2.0 (10 Modes, Loop-2 Region Head) & v0.3 (`5x4` 4-Mode Frontier)

- **Sense v2.0 (`45,260,811` params, `6x4` Looped, Pure-INT8 `21.18 + 26.97 MB` (`48.15 MB` total), `92.4 tok/s` 1T CPU, `0` leakage):** New Vashantor 5-Region ID record **`86.1%`** (Loop-2 head **`86.64%`**), `<punct>` **`2.06%`** CER (`93.36` chrF++), `<fix>` **`5.44%`** CER.
- **Strict Zero-Shot Out-of-Domain Dictation (`Rambler-Bangla`, `n=158`, Beam-4):** WER `15.98%` -> **`9.66%`**, CER `4.0%` -> **`2.91%`**, Exact **`51.9%`**, chrF++ **`92.89`**.

| Held-out Benchmark | Task Tag | Items | CER (↓) | WER (↓) | chrF++ (↑) | Key Metric |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| BanglaTLit official test | `<bn>` | 400 | 7.37% | 27.15% | 83.65 | Exact: 22.0% |
| Aksharantar held-out | `<bn>` | 300 | 14.38% | 55.58% | 60.51 | Exact: 38.33% |
| Code-Mixed BN+EN | `<mix>` | 350 | 8.26% | 18.18% | 85.8 | EN preserved: 90.95% |
| Noisy ASR / Spelling Repair | `<fix>` | 350 | 1.28% | 4.52% | 96.48 | WER 12.13% -> 4.52% · Exact: 67.14% |
| Vashantor 5-Region Dialect (Bangla) | `<dialect>` | 500 | 17.76% | 29.34% | 71.34 | Region ID: 84.2% · EN chrF++: 35.98 |
| Vashantor 5-Region Dialect (Banglish) | `<dialect>` | 500 | 18.45% | 31.84% | 69.91 | Region ID: 84.6% |

<p align="center"><img src="docs/charts/v2_sense_dialects.svg" alt="Shobdo Sense 5-region Bangladeshi dialect CER comparison" width="94%" /></p>

<details>
<summary><strong>Deep Sense Telemetry: Vashantor vs 247M BanglaT5, 10-Mode Audit, Loop Depth &amp; INT8 Fidelity</strong></summary>

#### Head-to-Head on Vashantor 5-Region Dialects vs Published 247M BanglaT5 (~1 GB)

| Bangladeshi Region | Shobdo CER | Shobdo WER | Shobdo BLEU | Region ID Acc | Published 247M BanglaT5 (CER / WER / BLEU) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Chittagong | **22.27%** | 36.86% | 40.29 | 93.0% | 20.4% / 33.9% / 44.0 |
| Noakhali | **21.22%** | 35.08% | 43.34 | 76.0% | 18.6% / 32.1% / 47.4 |
| Sylhet | **18.69%** | 30.09% | 49.3 | 62.0% | 17.2% / 28.0% / 51.1 |
| Barishal | **15.99%** | 25.7% | 52.24 | 99.0% | 15.0% / 24.6% / 53.5 |
| Mymensingh | **10.6%** | 19.23% | 64.36 | 91.0% | 8.2% / 15.5% / 69.1 |

<p align="center"><img src="docs/charts/vashantor_dialects.svg" alt="Vashantor per-region CER chart" width="94%" /></p>

#### Shobdo Sense v2.0 New Modes Held-Out Audit (`Tesla T4` Wave B)

| Sense v2 Mode | Items | CER (↓) | WER (↓) | Exact (↑) | chrF++ (↑) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `<punct>` | 200 | 2.06% | 7.71% | 50.5% | 93.36 |
| `<norm>` | 200 | 46.16% | 57.33% | 0.0% | 42.65 |
| `<g2p>` | 180 | 28.04% | 54.62% | 0.0% | 51.0 |
| `<roman>` | 200 | 23.48% | 57.27% | 3.0% | 53.87 |
| `<en>` | 200 | 71.69% | 87.52% | 0.0% | 18.86 |
| `<register>` | 200 | 9.88% | 16.72% | 7.5% | 81.53 |

#### Loop-2 Auxiliary 5-Region Classifier Breakdown

| Bangladeshi Region | Loop-2 Region ID Acc (↑) |
| :--- | ---: |
| Barishal | **95.72%** |
| Chittagong | **89.87%** |
| Mymensingh | **91.18%** |
| Noakhali | **83.42%** |
| Sylhet | **72.99%** |

#### Looped Encoder Depth Scaling (Same Weights Evaluated at 1 to 4 Loops)

| Recurrent Loops | Effective Encoder Layers | BanglaTLit CER (↓) | BanglaTLit chrF++ (↑) | Vashantor CER (↓) | Vashantor BLEU (↑) | Region ID (↑) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | **308.75%** | 17.5 | **44.65%** | 19.08 | 82.4% |
| 2 | 10 | **72.22%** | 51.14 | **26.7%** | 37.2 | 86.8% |
| 3 | 15 | **11.89%** | 80.4 | **19.92%** | 47.43 | 85.2% |
| 4 | 20 | **8.28%** | 83.4 | **18.89%** | 48.44 | 84.4% |

<p align="center"><img src="docs/charts/sense_loop_ablation.svg" alt="Looped encoder depth scaling curve" width="94%" /></p>

- **Beam-4 on Vashantor 5-Region Dialect:** CER **`17.76%`**, BLEU **`50.11`**, chrF++ **`71.34`**, Region ID **`84.2%`**.
- **Beam-4 on BanglaTLit Official Test:** CER **`8.08%`**, WER **`27.98%`**, chrF++ **`83.52`**.

#### Full-Benchmark INT8 ONNX vs FP32 PyTorch Quantization Audit

| Task | Held-out Items | FP32 PyTorch CER | INT8 ONNX CER | Delta CER | chrF++ (FP32 -> INT8) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `banglatlit_bn` | 150 | 8.27% | **8.34%** | +0.07% | 84.94 -> 84.86 |
| `code_mix` | 150 | 6.8% | **6.78%** | -0.02% | 86.66 -> 86.68 |
| `asr_fix` | 150 | 1.6% | **1.62%** | +0.02% | 96.11 -> 96.08 |
| `vashantor_dialect_bn` | 150 | 17.78% | **16.66%** | -1.12% | 72.32 -> 72.28 |

<p align="center"><img src="docs/charts/sense_convergence.svg" alt="Shobdo Sense training convergence curve" width="94%" /></p>

</details>

### 3. Shobdo Ear v1.3 (`ShobdoEar-FC22` Cache-Aware Streaming ASR)

- **Architecture & Runtime:** `20,557,185` params trained on `115.73 h` (`49441` clean utterances, `0` leakage), Selective MatMul-only INT8 **`23.31 MB`** (`0` `ConvInteger`), **`1.01 MB`** FP16 cache RAM, **`8.66 ms`** / 320 ms chunk (**`0.0274`** 1T RTF), streaming-vs-offline parity `max_err = 1.72e-05`.

| Held-Out ASR Split | N (FP32/INT8) | FP32 Greedy CER | FP32 Beam-8 CER | Stream INT8 Greedy | Stream INT8 Beam-8 CER (↓) | Stream Beam-8 WER | 1T RTF |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicTTS (`bn-IN` studio) | 400 / 200 | 9.01% | 8.75% | 7.9% | **7.76%** | 35.69% | 0.0269 |
| SUBAK.KO (`bn-BD` studio) | 450 / 200 | 8.46% | 8.03% | 8.13% | **7.71%** | 20.83% | 0.0274 |
| FLEURS-bn (Zero-Shot OOD) | 400 / 200 | 31.26% | 30.66% | 30.78% | **30.18%** | 62.86% | 0.0258 |

<p align="center"><img src="docs/charts/v2_ear_footprint.svg" alt="Shobdo Ear FC22 streaming ASR footprint and held-out CER/WER" width="94%" /></p>

### 4. Shobdo Read v2.0 (`DBNet-Lite` + `SVTR-LCNet` Bangla OCR vs `Tesseract 5 ben`)

- **Architecture & Runtime (`EXP-READ-006`):** `DBNet-Lite` (`375,313` params, val IoU `0.9126`) + SGM-stripped `SVTR-LCNet` (`3,501,100` train params, **`0`** SGM nodes, **`0`** `ConvInteger`), Total INT8 **`7.01 MB`**, **`162.77 ms`** per 10-line page (`31.57 ms` det + `131.2 ms` rec), `0.00%` printed INT8 delta.

| Held-Out OCR Split | Items | FP32 CER (↓) | INT8 CER (↓) | INT8 Exact (↑) | Shobdo 1T/Line | Tesseract 5 `ben` CER (↓) | Tesseract/Line |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UI Screenshots | 300 | 1.58% | **1.58%** | 76.67% | 17.99 ms | 16.06% | 79.35 ms |
| Printed Multi-Font | 300 | 1.81% | **1.81%** | 68.33% | 13.12 ms | 12.46% | 88.6 ms |
| Wild Camera Printed | 200 | 3.31% | **3.23%** | 54.5% | 13.55 ms | 17.65% | 90.35 ms |
| Bengali OCR Synthetic Test | 400 | 1.99% | **2.1%** | 88.75% | 5.22 ms | 50.08% | 55.62 ms |
| BN-HTRd Real Handwritten | 321 | 6.88% | **6.86%** | 7.79% | 23.48 ms | 60.48% | 159.37 ms |

<p align="center"><img src="docs/charts/v2_read_footprint.svg" alt="Shobdo Read v2.0 Bangla OCR vs Tesseract 5 ben" width="94%" /></p>

### 5. Wave C Cross-Modal Offline Chains & 8-Axis `Shobdo-Bench v1.0`

| Cross-Modal Chain | Split | N | Before CER | After `<fix>` CER | Before WER | After `<fix>` WER | Routing / Speed |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| Ear v1.2 -> Sense v2 `<fix>` | `subakko_bd_test` | 150 | 6.72% | 12.39% | 18.65% | 31.15% | 100% `<fix>` (`RTF 0.1304`) |
| Ear v1.2 -> Sense v2 `<fix>` | `fleurs_bn_test` | 150 | 31.03% | 33.06% | 63.64% | 65.95% | 100% `<fix>` (`RTF 0.0939`) |
| Read v2.0 -> Sense v2 `<fix>` | `printed_multifont` | 200 | 1.76% | 2.82% | 4.99% | 5.78% | 91.0% bypassed (`76.75 ms/line`) |
| Read v2.0 -> Sense v2 `<fix>` | `wild_camera_printed` | 200 | 3.5% | 4.75% | 10.27% | 11.14% | 83.0% bypassed (`40.11 ms/line`) |
| Read v2.0 -> Sense v2 `<fix>` | `bengali_ocr_synthetic_test` | 200 | 4.93% | 5.91% | 17.44% | 18.6% | 75.0% bypassed (`67.9 ms/line`) |

<details>
<summary><strong>Shobdo-Bench v1.0 Eight-Axis Live Scorecard (results/telemetry/bench_v1.json)</strong></summary>

| Axis | Shobdo-Bench v1.0 Dimension | Status | Live Verified Telemetry |
| :---: | :--- | :---: | :--- |
| **1** | `phonology_and_normalization` | `ok` | 12/12 Phonology v2 probes · 3/3 10-stage `shobdo_norm` probes |
| **2** | `tts_quality_and_safe_int8` | `ok` | Align `75.83% -> 78.75%` · Pro Safe-INT8 `9.95 MB` **`5.0%` PER** · Lite `9.13 MB` **`6.02%` PER** (vs Human `10.54%`) |
| **3** | `asr_streaming_ear` | `ok` | `23.31 MB` INT8 (`1.01 MB` cache, `8.66 ms`/chunk, `0.0274` RTF) · Beam-8 CER IndicTTS **`7.76%`**, SUBAK **`7.71%`** |
| **4** | `sense_multitask_and_dialects` | `ok` | Loop-2 Region ID **`85.73%`** · Vashantor Region ID **`86.0%`** · `<punct>` **`2.32%`** CER |
| **5** | `ocr_bangla_read` | `ok` | `6.19 MB` INT8 (`131.1 ms`/10-line page) · UI **`1.57%`**, Printed **`1.87%`**, Handwritten **`16.02%`** |
| **6** | `speech_to_speech_chain` | `ok` | 5/5 `route_to_sense_mode` probes · `8.44 ms` Ear chunk + `80.57 MB` combined 3-model INT8 |
| **7** | `image_to_speech_chain` | `ok` | Confidence + NFC gate + 16 MP guard verified · `164.41 ms`/page · `15.32 MB` Read+Voice INT8 |
| **8** | `edge_quant_and_size_caps` | `ok` | `all_shards_under_30mb: true` · Max shard **`26.97 MB < 30 MB`** · `0` `ConvInteger` ops across all 7 ONNX files |

</details>

---

## AutoResearch Chronicle

Shobdo follows a disciplined fixed-budget **Karpathy AutoResearch** keep/discard loop (`54` logged GPU experiments in [`autoresearch/results.tsv`](autoresearch/results.tsv)). Every negative `DISCARD` run is kept in the public ledger and analyzed in [`docs/RESEARCH_ATLAS.md`](docs/RESEARCH_ATLAS.md) because each failure directly uncovered a winning architectural invariant.

| Track | Active Frontier | Primary Metric | Value | ONNX Size | Status | Breakthrough Summary |
| :--- | :--- | :--- | ---: | ---: | :---: | :--- |
| `bridge` | `EXP-BRIDGE-001` | `a2i_mrr_at_10` | **0.22** | `6.28 MB` | **KEEP** | Shobdo Bridge v1.0 Modality #10 (3-tower Audio+Vision+Text 384-d MRL+Binary Platonic encoders, 2.65M params, 6.28 MB INT8 across 3 shards, 0 ConvInteger, 13,317 de-leaked triples, 0 leakage, 10/10 gates PASS): zero-shot Audio->Image MRR@10 0.2213 (48.49% R@10, 0.2153 64-d MRL), Audio->Text 86.29% R@10, Text->Image 85.28% R@1, Vision-Text CKA 0.7846 |
| `clear` | `EXP-CLEAR-002` | `mean_si_sdr_gain_db` | **7.89** | `1.39 MB` | **KEEP** | Shobdo Clear v2.0 (Modality #8, Perceptual 80-bin HTK Log-Mel L1 weight=0.25 + SI-SDR CRM-ERB, 728k params, 1.39 MB INT8, 0 ConvInteger, 3.58e-07 parity, 13.3x 1T RT, 0 leakage, 9/9 gates PASS): lifted noisy Ear ASR 0 dB CER reduction from 10.68 pp to 16.86 pp (+6.18 pp, 87.91%->71.05%) and improved -5/+5/+10 dB ASR gains at +7.89 dB mean SI-SDR |
| `distill` | `EXP-DISTILL-001` | `bn_en_parallel_clean` | **25366.00** | `0.00 MB` | **KEEP** | Clean-room Apache-2.0 multi-teacher distillation factory (EXP-DISTILL-001): 25,366 bn<->en parallel pairs (23,517 Helsinki-NLP/opus-mt-bn-en + 1,849 Vashantor), 10,000 dialect/register rows (incl. 4-bit Qwen/Qwen3-8B), and 8,000 Guard rows; 0 leakage |
| `ear` | `EXP-EAR-011` | `subakko_stream_int8_cer_pct` | **6.38** | `24.63 MB` | **KEEP** | Ear v1.4 + 1,290.9KB (1.32MB) scaled Modified Kneser-Ney 3-gram LM v2 (shobdo-ear-kn3-lm.json.gz, 556,278 clean-room Bangla sentences from BanglaPRCorpus+BanglaGEC+SUBAK.KO+IndicTTS+BanglaTLit+Vashantor+60k Sangraha CC-BY-4.0, 50,001 uni / 80,000 bi / 45,500 tri / 11,218 char-4g, 0 leakage after scrubbing 17,649 exact + 11,299 MinHash near-dups, lw=0.20 wb=0.15 cw=0.0): beat EXP-EAR-009 on ALL 6 CER/WER metrics across all 3 held-out splits at <0.76ms/utt: SUBAK.KO 6.40%->6.38% CER (6.35% opt) / 16.95%->16.90% WER (p=0.001), IndicTTS 6.22%->6.19% CER (p=0.001) / 34.09%->33.92% WER (p=0.004), and zero-shot FLEURS-bn 30.73%->30.63% CER (p=0.049) / 61.35%->60.95% WER (-1.58pp, p=0.001) |
| `echo` | `EXP-ECHO-002e` | `eer_pct` | **1.04** | `2.70 MB` | **KEEP** | Shobdo Echo v1.0 Modality #9 (ECAPA-TDNN-Lite 384ch, 1.93M params, 2.70 MB INT8, 0 ConvInteger, 0 leakage, 12/12 gates PASS): fixed SUBAK human-ID regex + anti-chaining relative-dispersion spherical K-means, cutting EER to 1.04% (0.78% 64-d MRL), AUROC 0.9991, and 2-speaker DER to 14.09% |
| `embed` | `EXP-EMBED-001` | `mrr_at_10_384d` | **0.80** | `10.81 MB` | **KEEP** | Shobdo Embed v1.0 Modality #6 (<15 MB INT8 MRL 64/128/256/384-d + 1-bit Binary biometric/RAG retriever, 7.15M params, 0 ConvInteger, 8.94e-08 parity, 147,160 de-leaked pairs across 6 permissive corpora, 14/14 gates PASS): 0.7971 overall MRR@10 (92.33% R@10), crushes 470MB MiniLM-L12-v2 (+0.5394, p=0.000999) and beats e5-small on Banglish (0.9615 vs 0.7349 MRR@10) with lossless 64-d MRL truncation (0.7973) |
| `guard` | `EXP-GUARD-002` | `intent_accuracy` | **0.85** | `6.21 MB` | **KEEP** | Shobdo Guard v2.0 Frontier (<8 MB INT8 6-layer Conformer-Transformer 3.91M params, 6.21 MB / 6,213,368 B, 0 ConvInteger, 0 MatMulNBits, 2.38e-05 parity, 78,481 de-leaked train rows, 0 leakage, 13/13 gates PASS): lifted PII span F1 0.9870->1.0000, held-out 6-vertical intent acc 80.83%->85.33% (+4.50pp), 240/240 (100.0%) adversarial stress block rate, 1.0000 safety F1, 1.0000 injection AUROC, and 0.0000 benign FPR |
| `pulse` | `EXP-VAD-001` | `vad_auroc` | **0.95** | `0.26 MB` | **KEEP** | Shobdo Pulse v1.0 Modality #5 (<500KB INT8 streaming Bangla VAD/endpointer/accent/SNR, 256.59 KB, 171,881 params, 0 ConvInteger, 0 MatMulNBits, 5.72e-06 streaming parity, 37.8x RT 1T CPU, 350,430 held-out frames across 5 SNRs, 0 leakage) |
| `rank` | `EXP-RANK-001` | `stage2_rank_mrr10` | **0.67** | `4.96 MB` | **KEEP** | Shobdo Rank v1.0 Modality #12 (<6 MB MatMul-INT8 4-layer Cross-Encoder reranker, 3,205,889 params, 4.96 MB / 4,962,724 B, 0 ConvInteger, 0 MatMulNBits, 1.91e-06 parity, 0.999998 cls cos, 116,930 de-leaked pairs + 40k GPU hard negatives, 0 leakage, 11/11 gates PASS): 0.8209 cross-dialect & 0.8124 Banglish MRR@10 at 5,577/14,000 T4 steps (0.6659 overall vs 0.7971 Stage-1 bi-encoder pool) |
| `read` | `EXP-READ-006` | `printed_int8_cer_pct` | **1.81** | `7.01 MB` | **KEEP** | Read v2.3 H100/A100 Frontier (EXP-READ-006): 3-GlobalBlock SVTR-LCNet (~7.01MB <= 8.5MB, 0 SGM, 0 ConvInteger) + max_w=640 (T=160) + dropout=0.10 + SGM label_smoothing=0.05 + Full CC-BY-4.0 Mendeley BN-HTRd GT-boxed lines (0 leakage vs 75 Reza2kn pages) + uncapped syn_train=27007 + scrubbed BanglaPR/BanglaGEC prose + handwriting elastic/ink/cutout aug + >=8px right margin + parallel PIL prefetch + view-consistency CTC KL (0.05) + 34k 3-stage curriculum (14k/12k/8k, bs=64, bf16, EMA 0.997, Tail SWA k=8) |
| `sense` | `EXP-SENSE-000` | `vashantor_cer_pct` | **10.67** | `38.68 MB` | **BASELINE** | Shobdo Sense v0.3 4-mode looped INT8 baseline |
| `vibe` | `EXP-VIBE-001` | `sentiment_macro_f1` | **0.71** | `2.99 MB` | **KEEP** | Shobdo Vibe v1.0 Modality #11 (<4 MB Selective-INT8 4-head BN/Banglish/EN affect+register+urgency Transformer, 1,781,392 params, 2.99 MB / 2,991,181 B, 0 ConvInteger, 0 MatMulNBits, 2.86e-06 parity, 32,510 de-leaked rows across BnSentMix/Vashantor/BanglaTLit/Sangraha/Distill, 0 leakage, 11/11 gates PASS): BnSentMix held-out F1=0.7293 (72.92% acc, +23.33pp vs lexical p=0.001), overall Sentiment F1=0.7105, 7-Emo F1=0.7451, 4-Reg Acc=82.29%, Urgency AUROC=0.8588 |
| `voice` | `EXP-VOICE-006` | `bangla_asr_per_pct` | **4.45** | `9.48 MB` | **KEEP** | Voice v2.1 Pure-Speaker SWA GAN (SUBAK d9/d1 + IndicTTS, 17.81h, 0 leakage, 108/67 FP32 DSP/FiLM/Prosody nodes protected, 0 ConvInteger, 10/10 v21_gates PASS): beat EXP-VOICE-001b frontier on size, speed & PER across BOTH models -- Pro-A SF+ shrunk 9.95->9.48MB, sped up 28.4x->33.5x RT, cut Matched80 Safe-INT8 PER to 4.45% (-0.02pp vs FP32 4.47%) & N=160 FP32 PER to 4.61% (bd=4.37%); Lite shrunk 9.13->8.82MB, sped up 42.0x->50.2x RT, cut Matched80 Safe-INT8 PER to 4.52% (-0.07pp vs FP32 4.59%) & N=160 FP32 to 5.43% while halving F0 error (1.45->0.72st) and cutting MCD-13 by -3dB (28.22/28.46dB) |

<details>
<summary><strong>Complete Chronological AutoResearch Ledger (54 Runs Including Negative DISCARD Results)</strong></summary>

| Exp ID | Track | GPU | Primary Metric | Value | ONNX MB | Decision | Hypothesis / Finding |
| :--- | :--- | :--- | :--- | ---: | ---: | :---: | :--- |
| `EXP-VOICE-000` | `voice` | `L4` | `bangla_asr_per_pct` | **7.81** | `22.55 MB` | **BASELINE** | Shobdo Voice v0.2 GAN baseline (IndicTTS bn-IN, schema v1) |
| `EXP-SENSE-000` | `sense` | `L4` | `vashantor_cer_pct` | **10.67** | `38.68 MB` | **BASELINE** | Shobdo Sense v0.3 4-mode looped INT8 baseline |
| `EXP-READ-001` | `read` | `Tesla T4` | `printed_int8_cer_pct` | **2.56** | `6.19 MB` | **KEEP** | Wave A Shobdo Read v1.0 DBNet-Lite (IoU=0.9126) + SVTR-LCNet+SGM (0 SGM nodes in ONNX) |
| `EXP-EAR-001` | `ear` | `NVIDIA L4` | `val_cer_pct` | **100.00** | `23.90 MB` | **DISCARD** | 14-layer Post-LN FastConformer suffered CTC blank collapse at step 7000 |
| `EXP-EAR-002` | `ear` | `Tesla T4` | `subakko_stream_int8_cer_pct` | **40.87** | `23.91 MB` | **KEEP** | Wave B Ear v1.0 Pre-Norm + Causal ALiBi + RMSNorm 8x stem + blank bias=-1.0 (42.24h, broke blank collapse; +19.8% stream gap diagnosed for EXP-EAR-003) |
| `EXP-VOICE-001` | `voice` | `NVIDIA L4` | `bn_in_pro_per_pct` | **7.81** | `9.95 MB` | **KEEP** | Wave A multi-locale Voice v2.0 (Lite 9.13MB + Pro-A SF+ 9.95MB, 18.69h 4 speakers, +2.92% phonology lift; fixed BanglaASR max_new_tokens=160 truncation for untruncated Wave C re-eval) |
| `EXP-READ-002` | `read` | `Tesla T4` | `printed_int8_cer_pct` | **2.80** | `7.01 MB` | **DISCARD** | 3-GlobalBlock + learned-query GTC/SGM + 3209 real BN-HTRd handwritten lines beat Tesseract by -11.63pp on real handwriting (61.52% vs 73.15%) but regressed printed primary metric (2.56%->2.80%) under 6.5k-step budget; keep 6.19MB EXP-READ-001 frontier |
| `EXP-VOICE-001b` | `voice` | `Tesla T4` | `bangla_asr_per_pct` | **5.00** | `9.95 MB` | **KEEP** | Untruncated (max_new_tokens=440, N=160) Dual-ASR audit of trained Voice v2.0 Safe-INT8 models confirms Pro-A (5.00% PER, bd_female 3.17%) and Lite (6.02% PER) beat human studio speech (10.54%) across all 4 bn-IN & bn-BD voices |
| `EXP-SENSE-001` | `sense` | `Tesla T4` | `vashantor_cer_pct` | **18.17** | `48.13 MB` | **KEEP** | Wave B 10-mode Sense v2.0 (612k rows, 0 leakage, 48.13MB Pure-INT8, 90.2 tok/s, 86.0% region acc record, 2.32% <punct>); T4 6k-step R-Drop budget leaves CER headroom for EXP-SENSE-002 |
| `EXP-EAR-004` | `ear` | `Tesla T4` | `subakko_stream_int8_cer_pct` | **16.59** | `23.31 MB` | **KEEP** | 74.52h scale (SUBAK.KO+IndicTTS+Ben-10, 0 leakage) + 3-stage causal stem caches + cache_len mask + SpeedPerturb/SNR/EMA + 1:1 Py/JS Beam-8 cut SUBAK streaming CER by -24.28pp (40.87%->16.59%) and IndicTTS by -17.18pp (29.62%->12.44%) while shrinking ONNX to 23.31MB |
| `EXP-READ-003` | `read` | `Tesla T4` | `printed_int8_cer_pct` | **2.14** | `6.19 MB` | **KEEP** | Lean num_global=2 (6.19MB, 0 SGM, 0 ConvInteger) + exact-valley-match BN-HTRd filter (3208 aligned lines, 598 noisy pages rejected) + 11k-step 2-stage curriculum & Tail SWA beat frontier on all 4 splits (Printed 2.56%->2.14%, UI 1.70%, SynTest 3.67%, BN-HTRd 19.27%) |
| `EXP-VOICE-002` | `voice` | `Tesla T4` | `bangla_asr_per_pct` | **5.04** | `9.95 MB` | **DISCARD** | Pure single-speaker SUBAK.KO (d9/d1, f0_iqr~1.0st, 0 leakage) + decoupled GAN + boosted nasal/flap/margin + Tail SWA improved bn-IN (5.87%->5.49% Lite, 5.13%->5.07% Pro) and reached 5.04% Pro Safe-INT8 in 5.6k T4 steps, but missed 5.00% L4 frontier (smaller 218/227 bn-BD pool + 5 Whisper-turbo repl chars); preserve EXP-VOICE-001b frontier |
| `EXP-SENSE-003` | `sense` | `Tesla T4` | `vashantor_cer_pct` | **21.67** | `48.13 MB` | **DISCARD** | Deep 150m T4 cold-start (6517 S1 rdrop=0 + 1761 S2 rdrop=0.25 polish, 629.8k rows, 0 leakage, 8980 real EarONNX <fix> pairs) slashed <register> CER by -52.95pp (64.29%->11.34%) and improved BanglaTLit Beam-4 (15.10%->14.68%), but heavy synthetic polish upsampling regressed Vashantor CER (18.17%->21.67%); preserve EXP-SENSE-001 frontier |
| `EXP-VOICE-003` | `voice` | `Tesla T4` | `bangla_asr_per_pct` | **6.95** | `9.95 MB` | **DISCARD** | Multi-studio bn-BD expansion (bd_female 959 clips d9+d12+c4+d3 + pure bd_male d1 289 clips, 0 leakage, Tail SWA) cut Lite FP32 PER to 5.76% (-0.34pp vs EXP-VOICE-002; 4.98% Lite Safe-INT8; bd_male 3.85%), but 4-speaker female cluster diluted Pro-A Safe-INT8 under 5.6k T4 steps (6.95% vs 5.00% L4 frontier) and triggered lite_delta_per (+0.29) & 7 repl chars; preserve EXP-VOICE-001b frontier |
| `EXP-READ-004` | `read` | `Tesla T4` | `printed_int8_cer_pct` | **2.02** | `6.19 MB` | **KEEP** | Lean num_global=2 (6.19MB, 0 SGM, 0 ConvInteger) + Wild-Document Camera Aug (skew/shadow/defocus/grain/stroke) + exact-valley BN-HTRd + 3-Stage Cosine Warm-Restart Curriculum (11718 steps) set new Printed CER record (2.14%->2.02%, +0.01pp INT8 drift), cut page latency to 154.59ms, and beat Tesseract on Wild Camera by -13.69pp (7.33% vs 21.02%) |
| `EXP-EAR-005` | `ear` | `Tesla T4` | `val_cer_pct` | **99.96** | `23.31 MB` | **DISCARD** | Cold-start Ear v1.3 with step-0 log-mel exponential RIR + aggressive SpecAugment v2 plateaued in CTC blank collapse (loss=5.81, val_cer=99.96% at step 8750); early-stopped to save GPU CU and motivated isolated CompactBigramLM shallow-fusion ablation (EXP-EAR-006) over shipped EXP-EAR-004 |
| `EXP-EAR-006` | `ear` | `Colab CPU` | `subakko_stream_int8_cer_pct` | **17.56** | `23.31 MB` | **DISCARD** | 15-cell N-best + top-2 step-shallow-fusion ablation of de-leaked 259.3KB CompactBigramLM (36641 clean texts, 0 leakage) over shipped EXP-EAR-004 (N=600): step shallow fusion degraded CER (+0.19..+3.46pp at 4.5-9x latency) and SUBAK CER shift (-0.09pp at lw=0/wb=0.2, p=0.2438) was non-significant, so keep EXP-EAR-004 default; ship shobdo-ear-lm-v1.json as optional +0.23-0.44ms N-best WER rescorer (-1.01pp IndicTTS p=0.033, -0.54pp SUBAK) |
| `EXP-VOICE-004` | `voice` | `NVIDIA L4` | `bangla_asr_per_pct` | **5.15** | `9.95 MB` | **DISCARD** | NVIDIA L4 pure-speaker d9/d1 (365/388 clips, 9207 Lite / 8522 Pro steps) + RFC-3629 8-state UTF-8 LogitsProcessor + beam-3 loop retry achieved 0 U+FFFD chars across both ASRs (11 loops rescued), cut F0 error 2.15x (1.457->0.679st) & MCD-13 -2.55dB (28.76dB), and set new Lite FP32 (5.52%) & Pro bn-IN (4.86%) records (+0.01pp Pro Safe-INT8 drift), but Pro Safe-INT8 (5.15%) missed 5.00% frontier & Lite INT8 drift (+0.24pp) tripped 0.15pp gate; preserve EXP-VOICE-001b frontier |
| `EXP-EAR-007` | `ear` | `Tesla T4` | `subakko_stream_int8_cer_pct` | **10.90** | `23.31 MB` | **KEEP** | Ear v1.3 breakthrough: RIR-free (rir_prob=0.0, lr=1.5e-3, spec_aug_start=1200, EMA=0.999) + 93.54h clean-room scale (36 SUBAK shards 76.12h + IndicTTS 18.46h + Ben-10 + 5% Voice v2.0 replay, 0 leakage) + 21500 steps shattered EXP-EAR-004 across all 3 splits: SUBAK 16.59%->10.90% (-5.69pp, 34.3% rel cut; WER 44.61%->29.21%), IndicTTS 12.44%->9.49% (-2.95pp, sub-10%), and zero-shot FLEURS-bn 46.14%->34.05% (-12.09pp) inside 23.31MB (0 ConvInteger, 1.72e-5 parity) |
| `EXP-SENSE-005` | `sense` | `Tesla T4` | `vashantor_cer_pct` | **21.80** | `48.13 MB` | **DISCARD** | Tesla T4 fallback (4001/12000 Stage-1 cold-start steps + ~1600 Stage-2 real-dominant polish steps, 0 leakage, 48.13MB Pure-INT8, -0.21pp INT8 delta): Strict Vashantor Validation Guard cut val CER 25.40%->22.96% (val reg 84.0%->87.5%) and split-isolated <register> plunged 64.61%->16.58% CER (52.73 BLEU), while Barishal/Mymensingh Loop-2 hit 96.79%/93.05%; step-starved T4 cold-start (21.80% greedy / 19.31% Beam-4) trailed EXP-SENSE-001 (18.17% / 17.35%), motivating A100/L4 full 12k-step run |
| `EXP-SENSE-006` | `sense` | `NVIDIA L4` | `vashantor_cer_pct` | **19.75** | `48.13 MB` | **DISCARD** | NVIDIA L4 full 10-mode preservation run (stage1_rdrop=0.0 2.1x speed + fixed Stage-2 aux buckets + 2500 real Ear v1.3 <fix> pairs + Validation Guard val_cer=22.58%, 0 leakage, 48.13MB Pure-INT8): set 9 new all-time records across Loop-2 region ID (87.12%), <g2p> (5.44%, -112.5pp), <register> (7.00%, 75.47 BLEU), <roman> (20.35%), <punct> (1.72%), asr_fix (4.70%), code_mix (13.46%, 81.31% En-Pres), banglatlit (14.85%), aksharantar (22.43%), and Vashantor BLEU (47.26) / English gloss chrF++ (32.81 vs 21.14), but strict primary Karpathy gate (Vashantor greedy CER 19.75% vs 18.17%) marks DISCARD to preserve EXP-SENSE-001 frontier |
| `EXP-EAR-008` | `ear` | `NVIDIA L4` | `subakko_stream_int8_cer_pct` | **7.71** | `23.31 MB` | **KEEP** | Ear v1.4 full-corpus L4 bf16 frontier (47/47 SUBAK shards 99.13h + IndicTTS 18.46h + Ben-10 0.64h + 5% Voice v2.0 replay = 115.73h, 49,441 utts, 0 leakage, 42k steps EMA+SWA): shattered EXP-EAR-007 across all 3 splits: SUBAK.KO 10.90%->7.71% Beam-8 (-3.19pp, 29.3% rel cut; WER 29.21%->20.83%, greedy 8.13%), IndicTTS 9.49%->7.45% Beam-8+LM (-2.04pp, greedy 7.90%), and zero-shot FLEURS-bn 34.05%->30.18% Beam-8 (-3.87pp, WER 66.87%->61.27% LM) at 8.66ms/320ms chunk (0.0274 RTF, 36.5x RT) inside 23.31MB (0 ConvInteger, 1.72e-5 parity) |
| `EXP-EAR-009` | `ear` | `Colab CPU` | `subakko_stream_int8_cer_pct` | **6.40** | `24.22 MB` | **KEEP** | Ear v1.4 + 889.2KB Modified Kneser-Ney 3-gram LM (shobdo-ear-kn3-lm.json.gz, 207,071 clean-room Bangla sentences from BanglaPRCorpus+BanglaGEC+SUBAK.KO+IndicTTS, 0 leakage after scrubbing 15,130 exact + 11,287 MinHash near-dups, lw=0.20 wb=0.15): strictly improved BOTH CER and WER across all 3 held-out splits at <0.51ms/utt: SUBAK.KO 6.67%->6.40% CER / 18.31%->16.95% WER (-1.36pp, p=0.001), IndicTTS 6.79%->6.22% CER (-0.57pp, p=0.001) / 35.36%->34.09% WER (p=0.016), and zero-shot FLEURS-bn 30.83%->30.73% CER / 62.28%->61.35% WER (-0.93pp, p=0.003) |
| `EXP-VOICE-005` | `voice` | `NVIDIA L4` | `bangla_asr_per_pct` | **6.17** | `9.95 MB` | **DISCARD** | NVIDIA L4 extended 190m frontier (13,788 Lite / 13,143 Pro steps, 14 FP32-protected DSP/FiLM/prosody nodes, RFC-3629 UTF-8 decoding with 0 U+FFFD chars, 0 leakage) shattered Lite records (5.22% FP32 / 5.68% Safe-INT8 at 45.3x RT vs 6.02% / 42.0x) and hit record 0.671 st F0 error (2.17x vs v2.0), but deeper GAN training widened dynamic-INT8 drift (+0.61/+0.56pp > 0.15pp gate) and Pro Safe-INT8 (6.17%, bd_female 8.19%) trailed 5.00% frontier; preserve EXP-VOICE-001b frontier |
| `EXP-READ-005` | `read` | `NVIDIA L4` | `printed_int8_cer_pct` | **1.87** | `6.19 MB` | **KEEP** | Read v2.2 NVIDIA L4 Conjunct Frontier (6.19MB, 0 SGM, 0 ConvInteger, 22k-step 3-stage curriculum + Bengali U+09CD 2x conjunct oversampling 3414->6178 HTRD lines + enhanced Wild-Document JPEG/perspective aug + Tail SWA k=6): shattered all 5 OCR benchmarks simultaneously with 0.00pp INT8 drift on Printed (1.87% vs 2.02%) and SynTest (3.47% vs 4.14%), UI 1.57% (vs 1.75%), Wild Camera 3.96% (-3.37pp / -46% rel vs 7.33%, -17.73pp vs Tesseract 21.69%), and real handwritten BN-HTRd 16.02% (-3.87pp vs 19.89%, -44.46pp vs Tesseract 60.48%) at 131.10ms/10-line page (-23.5ms) |
| `EXP-SENSE-007` | `sense` | `NVIDIA L4` | `vashantor_cer_pct` | **20.93** | `48.13 MB` | **DISCARD** | NVIDIA L4 bf16 aggressive 215m 10-mode frontier (10,918 Stage-1 stage1_rdrop=0.0 + 3,828 Stage-2 Vashantor-dominant polish with 3,000 real Ear v1.4 <fix> pairs, final loss 1.1678, 0 leakage): set new all-time records in Loop-2 5-region dialect ID (88.0% vs 86.0%/87.12%, independently validating Two-Phase Crystallize-Then-Canonicalize 87.6->88.0->86.8->86.0%) and BanglaTLit INT8 (11.73% CER, 75.74 chrF++), with Pure-INT8 improving all 4 audited splits (-0.02 to -2.01pp), but Vashantor primary CER (20.93% greedy / 19.90% Beam-4) trailed 18.17% frontier; preserve EXP-SENSE-001 frontier |
| `EXP-EAR-011` | `ear` | `ARM64 CPU` | `subakko_stream_int8_cer_pct` | **6.38** | `24.63 MB` | **KEEP** | Ear v1.4 + 1,290.9KB (1.32MB) scaled Modified Kneser-Ney 3-gram LM v2 (shobdo-ear-kn3-lm.json.gz, 556,278 clean-room Bangla sentences from BanglaPRCorpus+BanglaGEC+SUBAK.KO+IndicTTS+BanglaTLit+Vashantor+60k Sangraha CC-BY-4.0, 50,001 uni / 80,000 bi / 45,500 tri / 11,218 char-4g, 0 leakage after scrubbing 17,649 exact + 11,299 MinHash near-dups, lw=0.20 wb=0.15 cw=0.0): beat EXP-EAR-009 on ALL 6 CER/WER metrics across all 3 held-out splits at <0.76ms/utt: SUBAK.KO 6.40%->6.38% CER (6.35% opt) / 16.95%->16.90% WER (p=0.001), IndicTTS 6.22%->6.19% CER (p=0.001) / 34.09%->33.92% WER (p=0.004), and zero-shot FLEURS-bn 30.73%->30.63% CER (p=0.049) / 61.35%->60.95% WER (-1.58pp, p=0.001) |
| `EXP-READ-006` | `read` | `Tesla T4` | `printed_int8_cer_pct` | **1.81** | `7.01 MB` | **KEEP** | Read v2.3 H100/A100 Frontier (EXP-READ-006): 3-GlobalBlock SVTR-LCNet (~7.01MB <= 8.5MB, 0 SGM, 0 ConvInteger) + max_w=640 (T=160) + dropout=0.10 + SGM label_smoothing=0.05 + Full CC-BY-4.0 Mendeley BN-HTRd GT-boxed lines (0 leakage vs 75 Reza2kn pages) + uncapped syn_train=27007 + scrubbed BanglaPR/BanglaGEC prose + handwriting elastic/ink/cutout aug + >=8px right margin + parallel PIL prefetch + view-consistency CTC KL (0.05) + 34k 3-stage curriculum (14k/12k/8k, bs=64, bf16, EMA 0.997, Tail SWA k=8) |
| `EXP-VAD-001` | `pulse` | `Tesla T4` | `vad_auroc` | **0.95** | `0.26 MB` | **KEEP** | Shobdo Pulse v1.0 Modality #5 (<500KB INT8 streaming Bangla VAD/endpointer/accent/SNR, 256.59 KB, 171,881 params, 0 ConvInteger, 0 MatMulNBits, 5.72e-06 streaming parity, 37.8x RT 1T CPU, 350,430 held-out frames across 5 SNRs, 0 leakage) |
| `EXP-SENSE-008` | `sense` | `Tesla T4` | `vashantor_cer_pct` | **17.78** | `48.15 MB` | **KEEP** | Sense v2.3 Mechanistic-Arch (45.26M params, 48.15MB Pure-INT8, 0 ConvInteger, 92.4 tok/s, Flash SDPA + Attention-Pooled Loop-2 Region Head + Loop-2->3/4 Conditioning + Learned Loop Gate, Full R-Drop 0.30->0.35 + Tail SWA k=5 + Val Guard): shattered EXP-SENSE-001 on Vashantor CER (18.17%->17.78% greedy / 17.47% Beam-4), Region ID (86.0%->86.1% greedy / 88.0% Beam-4), Loop-2 head (85.73%->86.64%), Vashantor BL (20.06%->19.00%), BanglaTLit (16.41%->14.60%), Aksharantar (33.24%->21.97%), Code-Mix (17.09%->13.14%, EN 78.73%), ASR-Fix (5.52%->5.44%), Punct (2.32%->2.06%), G2P (117.89%->28.04%), Roman (70.99%->23.48%), and Register (64.29%->9.88%) |
| `EXP-VOICE-006` | `voice` | `Tesla T4` | `bangla_asr_per_pct` | **4.45** | `9.48 MB` | **KEEP** | Voice v2.1 Pure-Speaker SWA GAN (SUBAK d9/d1 + IndicTTS, 17.81h, 0 leakage, 108/67 FP32 DSP/FiLM/Prosody nodes protected, 0 ConvInteger, 10/10 v21_gates PASS): beat EXP-VOICE-001b frontier on size, speed & PER across BOTH models -- Pro-A SF+ shrunk 9.95->9.48MB, sped up 28.4x->33.5x RT, cut Matched80 Safe-INT8 PER to 4.45% (-0.02pp vs FP32 4.47%) & N=160 FP32 PER to 4.61% (bd=4.37%); Lite shrunk 9.13->8.82MB, sped up 42.0x->50.2x RT, cut Matched80 Safe-INT8 PER to 4.52% (-0.07pp vs FP32 4.59%) & N=160 FP32 to 5.43% while halving F0 error (1.45->0.72st) and cutting MCD-13 by -3dB (28.22/28.46dB) |
| `EXP-EMBED-001` | `embed` | `Tesla T4` | `mrr_at_10_384d` | **0.80** | `10.81 MB` | **KEEP** | Shobdo Embed v1.0 Modality #6 (<15 MB INT8 MRL 64/128/256/384-d + 1-bit Binary biometric/RAG retriever, 7.15M params, 0 ConvInteger, 8.94e-08 parity, 147,160 de-leaked pairs across 6 permissive corpora, 14/14 gates PASS): 0.7971 overall MRR@10 (92.33% R@10), crushes 470MB MiniLM-L12-v2 (+0.5394, p=0.000999) and beats e5-small on Banglish (0.9615 vs 0.7349 MRR@10) with lossless 64-d MRL truncation (0.7973) |
| `EXP-GUARD-001` | `guard` | `Tesla T4` | `safety_macro_f1` | **1.00** | `2.05 MB` | **KEEP** | Shobdo Guard v1.0 Modality #7 (<8 MB INT8 multi-head safety/prompt-injection/PII-BIO/6-intent firewall, 2.05 MB / 1,999.59 KB, 884,507 params, 0 ConvInteger, 0 MatMulNBits, 4.77e-06 parity, 3.01 ms 1T CPU, 1.0000 safety F1, 1.0000 injection AUROC, 0.9870 PII span F1, 0.8083 intent acc, 0.0000 benign FPR, 13,231 de-leaked train rows, 0 leakage) |
| `EXP-GUARD-002` | `guard` | `Tesla T4` | `intent_accuracy` | **0.85** | `6.21 MB` | **KEEP** | Shobdo Guard v2.0 Frontier (<8 MB INT8 6-layer Conformer-Transformer 3.91M params, 6.21 MB / 6,213,368 B, 0 ConvInteger, 0 MatMulNBits, 2.38e-05 parity, 78,481 de-leaked train rows, 0 leakage, 13/13 gates PASS): lifted PII span F1 0.9870->1.0000, held-out 6-vertical intent acc 80.83%->85.33% (+4.50pp), 240/240 (100.0%) adversarial stress block rate, 1.0000 safety F1, 1.0000 injection AUROC, and 0.0000 benign FPR |
| `EXP-DISTILL-001` | `distill` | `Tesla T4` | `bn_en_parallel_clean` | **25366.00** | `0.00 MB` | **KEEP** | Clean-room Apache-2.0 multi-teacher distillation factory (EXP-DISTILL-001): 25,366 bn<->en parallel pairs (23,517 Helsinki-NLP/opus-mt-bn-en + 1,849 Vashantor), 10,000 dialect/register rows (incl. 4-bit Qwen/Qwen3-8B), and 8,000 Guard rows; 0 leakage |
| `EXP-ECHO-001` | `echo` | `Tesla T4` | `eer_pct` | **13.33** | `1.77 MB` | **DISCARD** | Wave 2A cold-start Echo v1.0 (1.77MB, 0 ConvInteger, 0 leakage, Voice timbre audit OK) hit EER=13.33% / DER=26.67%: CommonVoice 17 other/ sort order missed train/validated TSVs leaving cv17=0 (64 speakers) and overlapping diarization merge inflated DER; fixed in EXP-ECHO-002 |
| `EXP-EAR-012` | `ear` | `Tesla T4` | `subakko_stream_int8_cer_pct` | **23.79** | `23.31 MB` | **DISCARD** | Wave 2 T4 18k-step cold-start Ear FC22 scale run adding 25.55h noisy CommonVoice-17 crowd-mic data (99.72h total, 0 leakage, 23.31MB INT8) underperformed L4 42k-step EXP-EAR-008 frontier (23.79% vs 7.71% SUBAK Beam-8); keep EXP-EAR-008 frontier |
| `EXP-ECHO-002e` | `echo` | `Tesla T4` | `eer_pct` | **1.04** | `2.70 MB` | **KEEP** | Shobdo Echo v1.0 Modality #9 (ECAPA-TDNN-Lite 384ch, 1.93M params, 2.70 MB INT8, 0 ConvInteger, 0 leakage, 12/12 gates PASS): fixed SUBAK human-ID regex + anti-chaining relative-dispersion spherical K-means, cutting EER to 1.04% (0.78% 64-d MRL), AUROC 0.9991, and 2-speaker DER to 14.09% |
| `EXP-BRIDGE-001` | `bridge` | `Tesla T4` | `a2i_mrr_at_10` | **0.22** | `6.28 MB` | **KEEP** | Shobdo Bridge v1.0 Modality #10 (3-tower Audio+Vision+Text 384-d MRL+Binary Platonic encoders, 2.65M params, 6.28 MB INT8 across 3 shards, 0 ConvInteger, 13,317 de-leaked triples, 0 leakage, 10/10 gates PASS): zero-shot Audio->Image MRR@10 0.2213 (48.49% R@10, 0.2153 64-d MRL), Audio->Text 86.29% R@10, Text->Image 85.28% R@1, Vision-Text CKA 0.7846 |
| `EXP-EAR-013` | `ear` | `CPU` | `subakko_kn3_cer_pct` | **6.45** | `24.68 MB` | **DISCARD** | Wave 1A KN3-LM v3 CPU evaluation (1,046,274 clean-room sentences incl. 400k Sangraha, 1,331.41 KB gzip + 23.31 MB Ear FC22 = 24.68 MB, 0 leakage) yielded -0.313pp mean dCER (-1.333pp dWER), trailing shipped EXP-EAR-011 (-0.413pp dCER / -1.530pp dWER, 6.38% SUBAK); preserve EXP-EAR-011 |
| `EXP-CLEAR-001` | `clear` | `Tesla T4` | `mean_si_sdr_gain_db` | **8.08** | `1.39 MB` | **DISCARD** | Clear v1.0 T4 cold-start (728k params, 1.39 MB INT8, 0 ConvInteger, 5.96e-07 parity, 12.6x 1T RT, 0 leakage) achieved +8.08 dB mean SI-SDR gain (+10.34 dB @ -5 dB, +9.74 dB @ 0 dB), but uploaded tarball omitted shobdo-ear-meta.json so EarONNX decoded empty strings (100% CER); re-evaluating trained checkpoint as EXP-CLEAR-001b |
| `EXP-CLEAR-001b` | `clear` | `Tesla T4` | `mean_si_sdr_gain_db` | **8.08** | `1.39 MB` | **KEEP** | Shobdo Clear v1.0 Modality #8 (causal CRM+ERB GRU speech enhancer, 728k params, 1.39 MB INT8, 0 ConvInteger, 5.96e-07 parity, 12.2x 1T RT, 0 leakage, 9/9 gates PASS): +8.08 dB mean SI-SDR gain (+10.34 dB @ -5 dB, +9.74 dB @ 0 dB) and cuts noisy Ear ASR CER by -10.68 pp at 0 dB (87.87%->77.19%) |
| `EXP-SENSE-009` | `sense` | `Tesla T4` | `vashantor_cer_pct` | **28.69** | `48.15 MB` | **DISCARD** | T4 10-mode Sense v3.0 cold-start with EXP-DISTILL-001 data (45.26M params, 48.15 MB Pure-INT8, 0 ConvInteger, 0 leakage, 4,288 Stage-1 + 769 Polish steps in 14,363s) hit 83.32% Loop-2 dialect ID (Sylhet 81.55%, Noakhali 79.14%) but T4 step budget trailed EXP-SENSE-008 frontier (28.69% vs 17.78% Vashantor greedy CER); preserve EXP-SENSE-008 |
| `EXP-READ-007` | `read` | `Tesla T4` | `printed_int8_cer_pct` | **2.55** | `7.01 MB` | **DISCARD** | Read v3.0 T4 fallback (7.01 MB INT8, 0 SGM, 0 ConvInteger, fresh 1500-step DBNet IoU=0.9071, 3x conjunct oversampling, 0 leakage, 12,253/25,000 SVTR steps in 4,018.9s): beat Tesseract on every split (wild 5.38% vs 21.24%), but T4 budget trailed A100/full EXP-READ-006 frontier (2.55% vs 1.81% Printed CER); preserve Read v2.3 |
| `EXP-EMBED-002` | `embed` | `Tesla T4` | `mrr_at_10_384d` | **0.62** | `10.81 MB` | **DISCARD** | Embed v2.0 T4 fallback (MoCo-4096 + STE binary QAT=0.35 + EXP-DISTILL-001 bn<->en, 291,305 de-leaked pairs, 10.81 MB INT8, 0 ConvInteger, 8,322/18,000 steps in 3,250.8s): 14/14 sanity gates passed and crushed MiniLM (+0.3635, p=0.001) & e5-small on Banglish (0.8173 vs 0.7349), but partial T4 step budget trailed EXP-EMBED-001 (0.6212 vs 0.7971 MRR@10); preserve Embed v1.0 |
| `EXP-BRIDGE-002` | `bridge` | `Tesla T4` | `a2i_mrr_at_10` | **0.03** | `6.28 MB` | **DISCARD** | Bridge v2.0 T4 fallback (33,142 de-leaked triples, 11 OFL fonts, SpecAugment + 1.5x A-V weight, 6.28 MB INT8, 0 ConvInteger, 0 leakage, 7,338/16,000 steps in 2,595.7s): lifted Audio->Text to 92.31% R@10 (0.7362 MRR@10), but partial bs=24 T4 budget left Vision alignment undertrained (0.0339 vs 0.2213 Audio->Image MRR@10); preserve Bridge v1.0 |
| `EXP-EMBED-003` | `embed` | `Tesla T4` | `mrr_at_10_384d` | **0.76** | `10.81 MB` | **DISCARD** | Embed v2.0 T4 frontier (MoCo-4096 + STE binary QAT + EXP-DISTILL-001 balanced 3-track sampler, 291,702 de-leaked pairs, 10.81 MB INT8, 0 ConvInteger, 13,813/14,000 steps in 4,783.9s): passed 14/14 gates and lifted En<->Bn MRR@10 (0.5550 64-d vs 0.4039) & Banglish (0.8874 vs e5-small 0.7349), while overall 384-d MRR@10 trailed EXP-EMBED-001 (0.7611 vs 0.7971); preserve Embed v1.0 |
| `EXP-CLEAR-002` | `clear` | `Tesla T4` | `mean_si_sdr_gain_db` | **7.89** | `1.39 MB` | **KEEP** | Shobdo Clear v2.0 (Modality #8, Perceptual 80-bin HTK Log-Mel L1 weight=0.25 + SI-SDR CRM-ERB, 728k params, 1.39 MB INT8, 0 ConvInteger, 3.58e-07 parity, 13.3x 1T RT, 0 leakage, 9/9 gates PASS): lifted noisy Ear ASR 0 dB CER reduction from 10.68 pp to 16.86 pp (+6.18 pp, 87.91%->71.05%) and improved -5/+5/+10 dB ASR gains at +7.89 dB mean SI-SDR |
| `EXP-ECHO-003` | `echo` | `NVIDIA L4` | `eer_pct` | **1.56** | `2.70 MB` | **DISCARD** | Echo v2.0 L4 frontier (18k steps, 1,355 train speakers, RIR/noise/SpecAugment + 3-frame median smoothing, 2.70 MB INT8, 0 ConvInteger, 0 leakage): reached 1.56% EER / 0.9987 AUROC / 18.57% DER (tripping 2-spk DER <= 15% gate), trailing shipped EXP-ECHO-002e (1.04% EER / 14.09% DER); preserve Echo v1.0 |
| `EXP-VAD-002` | `pulse` | `NVIDIA L4` | `vad_auroc` | **0.95** | `0.26 MB` | **DISCARD** | Pulse v2.0 L4 frontier (-8 dB multi-noise + focal-BCE + soft Dice, 256.58 KB INT8, 0 ConvInteger, 0.474 ms/f 1T = 42.2x RT, 0 leakage, 11/11 gates PASS, 5,486/20,000 steps before wall-clock stop): hit 0.9826 AUROC at 20 dB and 42.2x RT, while overall 5-SNR AUROC (0.9486 across 437,025 frames) trailed shipped EXP-VAD-001 (0.9542 across 350,430 frames); preserve Pulse v1.0 |
| `EXP-BRIDGE-003` | `bridge` | `Tesla T4` | `a2i_mrr_at_10` | **0.84** | `6.28 MB` | **KEEP** | Shobdo Bridge v2.0 (Modality #10, pre-rendered uint8 HarfBuzz cache + 2-phase 11-OFL font curriculum + AMP + 1.5x A-V/V-T weighting, 2.65M params, 6.28 MB INT8, 0 ConvInteger, 28,108 de-leaked triples, 0 leakage, 10/10 gates PASS): lifted Audio->Image MRR@10 3.8x (0.2213->0.8401, 76.92% R@1 / 95.65% R@10, 64-d 0.8379), Audio->Text MRR@10 (0.6221->0.9330), Text->Image MRR@10 (0.9059->0.9939, 100% R@10), and mean CKA (0.4803->0.6163) |
| `EXP-VIBE-001` | `vibe` | `NVIDIA L4` | `sentiment_macro_f1` | **0.71** | `2.99 MB` | **KEEP** | Shobdo Vibe v1.0 Modality #11 (<4 MB Selective-INT8 4-head BN/Banglish/EN affect+register+urgency Transformer, 1,781,392 params, 2.99 MB / 2,991,181 B, 0 ConvInteger, 0 MatMulNBits, 2.86e-06 parity, 32,510 de-leaked rows across BnSentMix/Vashantor/BanglaTLit/Sangraha/Distill, 0 leakage, 11/11 gates PASS): BnSentMix held-out F1=0.7293 (72.92% acc, +23.33pp vs lexical p=0.001), overall Sentiment F1=0.7105, 7-Emo F1=0.7451, 4-Reg Acc=82.29%, Urgency AUROC=0.8588 |
| `EXP-EMBED-004` | `embed` | `Tesla T4` | `mrr_at_10_384d` | **0.89** | `10.81 MB` | **KEEP** | Shobdo Embed v2.0 Modality #6 (EMA-0.998 + balanced 3-track sampler (0.45,0.40,0.15) + MoCo-4096 + STE binary QAT, 7.15M params, 10.81 MB INT8, 0 ConvInteger, 9.13e-08 parity, 241,696 de-leaked pairs, 0 leakage, 14/14 gates PASS): lifted 384-d MRR@10 0.7971->0.8877 (+0.0906, R@10=97.00%), 64-d MRR@10=0.8935, 1-bit Binary=0.8733, beating 470 MB multilingual-e5-small overall (0.8877 vs 0.8633) and crushing Banglish (+23.06pp, 0.9655 vs 0.7349) |
| `EXP-RANK-001` | `rank` | `Tesla T4` | `stage2_rank_mrr10` | **0.67** | `4.96 MB` | **KEEP** | Shobdo Rank v1.0 Modality #12 (<6 MB MatMul-INT8 4-layer Cross-Encoder reranker, 3,205,889 params, 4.96 MB / 4,962,724 B, 0 ConvInteger, 0 MatMulNBits, 1.91e-06 parity, 0.999998 cls cos, 116,930 de-leaked pairs + 40k GPU hard negatives, 0 leakage, 11/11 gates PASS): 0.8209 cross-dialect & 0.8124 Banglish MRR@10 at 5,577/14,000 T4 steps (0.6659 overall vs 0.7971 Stage-1 bi-encoder pool) |

_See full AutoResearch narrative in [`docs/RESEARCH_ATLAS.md`](docs/RESEARCH_ATLAS.md) and [`docs/AUTORESEARCH_LOG.md`](docs/AUTORESEARCH_LOG.md)._

</details>

---

## Mechanistic X-Ray

Direct sublayer bypass lesions on 40 held-out Bengali sentences prove that **all 5 acoustic self-attention blocks (16.4% of model weights) carry negligible intelligibility** compared to local depthwise convolution + FFN (`7.2x` asymmetry), directly motivating our structurally pruned `shobdo-voice-lite` model. Meanwhile, Voice v2.0 lesions show muting token-encoder self-attention collapses `ড` (`retroflex_d`) accuracy by **`-35.30 pp`** (`88.24% -> 52.94%`), and Sense v2.0 Linear CKA locates the sharpest representation shift at **Loop 2 -> Loop 3 (`0.9444`)** right after the Loop-2 dialect peak.

| Sublayer Intervention | Held-out PER (↓) | Held-out CER (↓) | Held-out WER (↓) |
| :--- | ---: | ---: | ---: |
| Full published model (all 11 blocks active) | **10.99%** | 15.23% | 42.79% |
| Mute ALL 5 Acoustic self-attentions (**16.4% weights OFF**) | **12.27%** | 16.32% | 47.68% |
| Mute Acoustic blocks 1 to 3 Conv + FFN (control) | **20.22%** | 25.21% | 61.86% |

<p align="center"><img src="docs/charts/layer_lesion_sweep.svg" alt="22-point per-block sublayer lesion sweep" width="96%" /></p>

<details>
<summary><strong>Phoneme 2D PCA Geometry, Voice v2 Lesions &amp; Sense Loop CKA</strong></summary>

<p align="center"><img src="docs/charts/phoneme_pca.svg" alt="2D PCA of 46 learned Bengali phonemes" width="88%" /></p>

<p align="center"><img src="docs/charts/v2_interp_lesion.svg" alt="Shobdo Voice v2.0 sublayer lesion sweep" width="92%" /></p>

#### Sense v2.0 Looped Encoder Linear CKA Transitions

| Encoder Loop Transition | Linear CKA |
| :---: | ---: |
| Loop 1 -> Loop 2 | `0.780808` |
| Loop 2 -> Loop 3 | `0.759378` |
| Loop 3 -> Loop 4 | `0.979738` |

</details>

---

## Quickstart

### Python SDK, Unified CLI & Cross-Modal Pipeline
```bash
git clone https://github.com/muhib-karim/shobdo.git
cd shobdo
pip install -e ".[onnx]"

# Verify 10/10 ONNX SHA-256, <30 MB caps, 0 ConvInteger & 5/5 linguistic probes
shobdo doctor
shobdo omni --models-dir web/models --verify --json
shobdo profile --threads 1,2,4
shobdo demo
shobdo bench

# Zero-dependency Bengali phonological trace & 10-stage normalization
shobdo-phonology "বাড়ি আর বারি, কাঁটা আর কাটা, বিজ্ঞান ও স্বাধীন দেশ।"

# Local 24 kHz multi-locale Safe-INT8 TTS (in_female, in_male, bd_female, bd_male)
shobdo-voice "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির।" --model web/models/shobdo-voice-v2-lite-int8.onnx --voice bd_female -o tagore.wav

# Local 10-mode split Pure-INT8 Sense (<bn>, <mix>, <dialect>, <fix>, <punct>, ...)
shobdo-sense "afne kila asoin?" --mode "<dialect>" --beam-size 4

# Local 16 kHz streaming Ear ASR (Beam-8 + KN3 LM) & offline Read Bangla OCR
shobdo ear sample_16k.wav --beam-size 8 --nbest-lm
shobdo read document_page.png

# 12-Modality Edge Suite: Clear speech denoising, Echo speaker diarization, Bridge search, Vibe affect, Rank reranker, Full-Duplex & MCP
shobdo clear --json
shobdo echo --json
shobdo bridge "আমি বাংলায় গান গাই।" --dim 128
shobdo vibe "আজকের অনুষ্ঠানটা দারুণ সুন্দর হয়েছে!"
shobdo rank "ঢাকা মেট্রোরেল" "আজ ঢাকা মেট্রোরেল নিয়মিত চলছে।" "আজ বৃষ্টি হবে।"
shobdo duplex --json
shobdo mcp
```

### OpenAI-Compatible Local HTTP Server (`127.0.0.1:8080`, Zero Cloud Keys) & Docker
```bash
shobdo serve --models-dir web/models --host 127.0.0.1 --port 8080
# Or turnkey privacy-first container (127.0.0.1:8080, non-root, read-only /models):
docker compose up --build

# Health, SHA-256 model catalog & Prometheus observability (/v1/health, /v1/models, /v1/metrics)
curl -s http://127.0.0.1:8080/v1/health
curl -s "http://127.0.0.1:8080/v1/metrics?format=prometheus"

# Text-to-Speech (/v1/audio/speech), Guard PII Redaction (/v1/guard/redact), Clear (/v1/audio/enhance),
# Echo Diarize (/v1/audio/diarize), Tri-Modal Bridge Search (/v1/bridge/search), Vibe (/v1/vibe/analyze) & Rank (/v1/rank/rerank)
curl -s http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input":"আমি বাংলায় গান গাই।","voice":"bd_female"}' --output speech.wav
curl -s -X POST http://127.0.0.1:8080/v1/guard/redact -H "Content-Type: application/json" \
  -d '{"text":"আমার বিকাশ 01711-223344 নম্বরে পাঠান।"}'
```

### Browser Studio Pro v2, TypeScript (`@shobdo/*`) & Android / Kotlin
```bash
# Local zero-backend Studio Pro v2 (Voice, Sense, Ear, Read, Inside Lab, 9 Offline Apps)
python3 -m http.server 8080 --directory web

# TypeScript packages (@shobdo/phonology, @shobdo/web, @shobdo/node) & Android edge bundle
npm --prefix packages/phonology test
python3 scripts/export_rambler_bundle.py --models-dir web/models --output dist/v2.0.0 --release-tag v2.0.0 --include-all
```

### Verify Parity, Report Sync, `shobdo doctor` & 18-Axis `Shobdo-Bench v5.0`
```bash
shobdo doctor
python3 scripts/verify_js_parity.py
python3 scripts/build_report.py --check
python3 -m bench.runner verify
python3 -m bench.runner run --suite v5 --axis all
python3 -m unittest discover -s tests -v
```

---

<details>
<summary><strong>Repository Layout (All 25 Packages, 18-Axis Bench v5.0, AutoResearch, Paper &amp; Multi-Platform SDKs)</strong></summary>

| Path | Purpose |
| :--- | :--- |
| `shobdo/` | Zero-dependency Python SDK (12 ONNX engines + `ShobdoDuplexEngine` + `ShobdoPipeline` + 4 compound super-pipelines), OpenAI-compatible local server (`shobdo serve`), local MCP server (`shobdo mcp`), and unified CLI |
| `shobdo_norm/` | Deterministic 10-stage Bangla text normalizer (South-Asian numbers, Taka currency, dates, units, honorifics, Latin loanwords) |
| `shobdo_voice/` | 24 kHz source-filter TTS (v0.3 Full/Lite + v2.1 `bn-IN`/`bn-BD` 67-symbol bilingual schema, Nasal/Flap/Margin losses, Safe-INT8, SSML-Lite) |
| `shobdo_sense/` | Looped articulatory encoder + 8L Flan-T5 decoder (v0.3 4-mode & v2.3 10-mode Loop-2 region head, Myers stitcher, `<30 MB/shard` Pure-INT8) |
| `shobdo_ear/` | `ShobdoEar-FC22` cache-aware 16 kHz streaming FastConformer + SC-CTC Bangla/Banglish ASR (`23.31 MB` Selective INT8, `0` `ConvInteger`) |
| `shobdo_read/` | `DBNet-Lite` anisotropic line detector + SGM-stripped `SVTR-LCNet` Bangla OCR (`7.01 MB` total INT8, `0` SGM nodes) |
| `shobdo_pulse/` | Modality #5 (`256.59 KB` INT8) causal 20 ms streaming Bangla VAD, endpointer, 6-class accent router & SNR estimator |
| `shobdo_embed/` | Modality #6 (`10.81 MB` INT8) MRL `64/128/256/384-d` + 1-bit Binary cross-dialect, Banglish & cross-lingual retriever + local hybrid RAG |
| `shobdo_guard/` | Modality #7 (`6.21 MB` INT8) 6-layer Conformer-Transformer Bangla/Banglish safety firewall, prompt-injection defense, BIO PII redactor & 6-vertical intent classifier |
| `shobdo_clear/` | Modality #8 (`1.39 MB` INT8, `EXP-CLEAR-002`) causal streaming CRM+ERB Bangla speech denoiser & dereverberator (`+7.89 dB` SI-SDR, `-16.86 pp` 0 dB Ear CER) |
| `shobdo_echo/` | Modality #9 (`2.70 MB` INT8, `EXP-ECHO-002e`) ECAPA-TDNN-Lite MRL `64/128/192-d` speaker verification (`1.04%` EER) & multi-speaker diarization (`14.09%` DER) |
| `shobdo_bridge/` | Modality #10 (`6.28 MB` 3-tower INT8, `EXP-BRIDGE-003`) tri-modal Audio+Vision+Text `384-d` MRL + 1-bit Binary Platonic retrieval space (`0.8401` A->I / `0.9330` A->T / `0.9939` T->I) |
| `shobdo_vibe/` | Modality #11 (`2.99 MB` INT8, `EXP-VIBE-001`) BN/Banglish/EN 3-sentiment, 7-emotion, 4-register (`cholit`/`sadhu`/`banglish`/`regional_dialect`) & urgency analyzer (`192-d` pooled) |
| `shobdo_rank/` | Modality #12 (`4.96 MB` INT8, `EXP-RANK-001`) 2-stage RAG cross-encoder reranker over Stage-1 Embed Top-K candidates (`256-d cls_repr`) |
| `shobdo_interp/` | Unified mechanistic interpretability toolkit (Roy-Vetterli effective rank, looped-encoder CKA, SAE monosemantic probes, lesion sweeps, CTC spikes) |
| `bench/` | `Shobdo-Bench v5.0` 18-axis reproducible evaluation harness (`--suite v1/v2/v3/v4/v5`) with paired bootstrap 95% CIs and SHA-256 lockfile |
| `eval/` | 14-category Adversarial Bangla Red-Team Suite (`redteam_suite.py`), 142-case Bengali Linguistic Stress Suite (`bangla_linguistic_stress_suite.py`), and `frozen_blocklist.json` |
| `autoresearch/` | Fixed-budget keep/discard AutoResearch protocol (`program.md`) and chronological experiment ledger (`results.tsv`) |
| `paper/` | Zero-manual-numbers LaTeX manuscript (`shobdo_paper.tex`) with CI-checked generated macros and tables |
| `docs/` | `SHOWCASE_OUTPUTS.md`, `MODEL_ZOO.md`, `RESEARCH_ATLAS.md`, `BANGLA_LINGUISTIC_ERROR_ANATOMY.md`, `ARCHITECTURE_DEEP_DIVE.md`, `PRODUCTION_DEPLOYMENT.md`, `REPRODUCIBILITY.md`, `TECHNICAL_REPORT.md`, `SHOBDO_BENCH.md`, `AUTORESEARCH_LOG.md`, Model Cards, playable `.wav` samples, and 44 SVG charts |
| `Dockerfile` / `Makefile` | Multi-stage non-root container, loopback `docker-compose.yml`, and CI-mirroring `Makefile` (`make ci`, `make doctor`, `make bench`, `make redteam`, `make profile`, `make serve`) |
| `packages/` | Strict TypeScript workspaces (`@shobdo/phonology`, `@shobdo/web`, `@shobdo/node`) sharing golden parity vectors |
| `android/` | Android/Kotlin offline SDK (`android/shobdo-android/`) and `Rambler-Bangla` manifest integration |
| `web/` | Production multi-page static PWA (`index.html`, `inside.html`, `benchmarks.html`, `docs.html`, `apps/*.html`) + 1:1 JS engines (`ear_lm.js`, `repair_guard.js`, `onnx_vibe.js`, `onnx_rank.js`, WASM ONNX) |
| `examples/` | Runnable Python quickstarts (phonology, Voice/Sense/Ear/Read ONNX, speech-to-speech, OCR-to-speech, audiobook, clipboard reader) |
| `notebooks/` | 9 interactive Google Colab / Jupyter notebooks (quickstart CPU inference, interpretability, Voice/Sense/Ear/Read, 10-axis benchmark, live Research Atlas, 10-Modality Frontier, and 12-Modality Super-Pipelines) |
| `scripts/` & `tests/` | Training runners, modular `scripts/reporting/` pipeline, anti-leakage engine, SVG chart & report builders, and comprehensive contract test suite |

</details>

---

## Known Limits & Honest Caveats

1. **Accent & Speaker Scope (`bn-IN` & `bn-BD`):** Voice v2.0 covers four fixed studio speakers across Standard Indian Bengali (`bn-IN`) and Standard Bangladeshi Bengali (`bn-BD`) trained on clean-room `CC-BY-4.0` corpora (`IndicTTS_Bengali` + `SUBAK.KO`). Sub-regional dialect prosody (e.g., spoken Sylheti or Chittagonian accents) and zero-shot voice cloning are intentionally out of scope (see [docs/MODEL_CARD_VOICE.md](docs/MODEL_CARD_VOICE.md)).
2. **Automated Metrics != Human Ear:** Untruncated Dual-ASR (`BanglaASR` + `whisper-large-v3-turbo`) and objective DTW MCD / F0 metrics prove intelligibility and phonemic contrast fidelity, not subjective expressive warmth. Audition waveforms directly in the [Interactive Studio](https://muhib-karim.github.io/shobdo/).
3. **Sense v2.0 10-Mode Compute Budget vs v0.3 4-Mode Frontier:** Wave B Sense v2.0 (`6x4`, `48.13 MB`) set a new Vashantor 5-region ID record (`86.00%`) and strong `<punct>` (`2.32%` CER) / `<fix>` (`5.52%` CER) scores, while ~6k T4 R-Drop steps left CER headroom on low-resource new modes (`<norm>`, `<register>`, `<roman>`, `<en>`) and on `BanglaTLit`/`Vashantor` normalization vs the 36k-step L4 v0.3 4-mode checkpoint.
4. **Ear OOD Shift & Calibrated Cross-Modal `<fix>` Guard:** `ShobdoEar-FC22` v1.4 achieves `7.76%` (`IndicTTS`) and `7.71%` (`SUBAK.KO`) streaming Beam-8 CER, while zero-shot `FLEURS-bn` stays higher (`30.18%` CER) under read-news OOD acoustics. Unconditional raw Ear -> Sense `<fix>` degrades CER without gating, so `ShobdoPipeline` and `web/src/repair_guard.js` ship `CalibratedRepairGuard` (`tau = 0.60, rho = 0.08`, proven in `EXP-CHAIN-001`) to eliminate regressions while bypassing high-confidence spans (see [docs/RESEARCH_ATLAS.md](docs/RESEARCH_ATLAS.md)).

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
- **Clean-Room Open Bengali Corpora & Models:** `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0), `bengaliAI/Ben-10` (CC0-1.0), `aplycaebous/BanglaTLit` (MIT), `zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0), `ai4bharat/Aksharantar` (CC-BY-4.0), `rifathridoy/bengali-ocr-synthetic` (CC-BY-4.0), `Reza2kn/bangla-ocr-double-benchmark` (CC-BY-4.0), `google/flan-t5-small` (Apache-2.0), and `bangla-speech-processing/BanglaASR` (MIT).

## Support

<p align="center">
  If <strong>Shobdo</strong> saves you time, consider supporting ongoing development:
</p>
<p align="center">
  <a href="https://buymeacoffee.com/muhib.karim" target="_blank" rel="noopener noreferrer">
    <img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" height="48" />
  </a>
</p>
