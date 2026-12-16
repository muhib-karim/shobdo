# Shobdo Technical Report

Generated strictly from committed experimental telemetry (`web/assets/metrics.json` & `results/telemetry/*.json`, timestamp `2026-12-06T12:14:34Z`). See also [`SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md), [`RESEARCH_ATLAS.md`](RESEARCH_ATLAS.md), and [`ARCHITECTURE_DEEP_DIVE.md`](ARCHITECTURE_DEEP_DIVE.md).

## 1. Shobdo Voice: Bengali Acoustic Front-End, GAN, Pruned Lite & Ablations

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

### Per-Voice Breakdown (`shobdo_v02_gan_polish`)

| Voice | Sentences | PER (↓) | CER (↓) | WER (↓) | ড় flap acc. | ট retroflex acc. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| female | 70 | 9.12% | 12.4% | 43.47% | 50.0% | 92.42% |
| male | 70 | 5.81% | 8.17% | 33.19% | 68.97% | 90.67% |

### Objective Acoustic Quality Metrics

| Checkpoint | Clips | DTW MCD (↓ dB) | MR-STFT (↓) | Mel L1 (↓) | Duration MAE (↓) | Voiced F0 Err (↓ st) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `shobdo_full_gan_swa_v02` | 80 | **33.537 dB** | 2.816 | 1.608 | 9.06% | 0.938 st |
| `shobdo_lite_sefilm_v02` | 80 | **33.153 dB** | 2.79 | 1.6 | 8.81% | 0.907 st |
| `shobdo_full_gan_swa_v03` | 80 | **33.538 dB** | 2.816 | 1.608 | 9.05% | 0.938 st |
| `shobdo_lite_sefilm_v03` | 80 | **33.153 dB** | 2.79 | 1.6 | 8.81% | 0.907 st |

### Voice Extra Diagnostics (Hard-Contrast Confusions & INT8 ONNX)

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

### Secondary Independent ASR Cross-Check (`openai/whisper-large-v3-turbo`)

| System | Sentences | PER (↓) | CER (↓) | WER (↓) |
| :--- | ---: | ---: | ---: | ---: |
| `human_recordings` | 40 | 54.47% | 64.61% | 100.73% |
| `shobdo_v03_full_gan_swa_polish` | 40 | 44.08% | 54.97% | 91.2% |
| `shobdo_lite_v03_polish` | 40 | 39.35% | 49.92% | 90.95% |

## 2. Mechanistic Interpretability: 22-Point Layer Lesion Sweep, Geometry & Rank

### Full 22-Point Layer-by-Layer Sublayer Lesion Sweep

| Block | Stack | Attn Mute PER | Attn dPER | Conv+FFN Mute PER | Conv+FFN dPER |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Encoder 0` | Encoder | 11.27% | +0.28% | 10.63% | **-0.36%** |
| `Encoder 1` | Encoder | 10.99% | +0.00% | 10.23% | **-0.76%** |
| `Encoder 2` | Encoder | 11.27% | +0.28% | 9.63% | **-1.36%** |
| `Encoder 3` | Encoder | 9.67% | -1.32% | 10.19% | **-0.80%** |
| `Prosody 0` | Prosody | 10.27% | -0.72% | 11.31% | **+0.32%** |
| `Prosody 1` | Prosody | 10.27% | -0.72% | 10.35% | **-0.64%** |
| `Acoustic 0` | Acoustic | 11.11% | +0.12% | 12.03% | **+1.04%** |
| `Acoustic 1` | Acoustic | 10.91% | -0.08% | 12.15% | **+1.16%** |
| `Acoustic 2` | Acoustic | 10.43% | -0.56% | 12.15% | **+1.16%** |
| `Acoustic 3` | Acoustic | 11.67% | +0.68% | 10.75% | **-0.24%** |
| `Acoustic 4` | Acoustic | 10.11% | -0.88% | 10.71% | **-0.28%** |

### Articulatory Separation (Step 0 Transplant vs Trained Checkpoint)

| Bengali Phonemic Contrast | Step 0 L2 | Trained L2 |
| :--- | ---: | ---: |
| ট vs ত (w vs t) | 5.541 | **6.829** |
| ড vs দ (q vs d) | 5.62 | **6.559** |
| ড় vs র (R vs r) | 7.294 | **7.094** |
| ড় vs ড (R vs q) | 11.309 | **10.775** |
| আঁ vs আ (a~ vs a) | 5.001 | **6.111** |
| অঁ vs অ (O~ vs O) | 4.621 | **5.096** |
| ইঁ vs ই (i~ vs i) | 4.587 | **5.434** |
| উঁ vs উ (u~ vs u) | 4.599 | **5.61** |
| অ vs ও (O vs o) | 16.105 | **15.575** |
| এ vs অ্যা (e vs E) | 17.063 | **16.316** |

### Bangla DSP Polish: Spectral Comb Ripple Depth (dB, Lower = Less Metallic Buzz)

Probe sentence: `শান্তি, শিক্ষা, শাসন, শেষ, শিশু, শস্য ও স্বাধীন দেশের মানুষ।`

| Frequency Band | Raw Voice (dB) | After Bangla DSP Polish (dB) |
| :--- | ---: | ---: |
| 0.1-1kHz | 9.14 | **8.95** |
| 1-2.5kHz | 7.3 | **7.33** |
| 2.5-5kHz | 6.77 | **6.83** |
| 5-9kHz | 6.89 | **6.83** |

### Weight-Matrix Roy-Vetterli Effective Rank Anatomy (Top Tensors)

| Parameter Tensor | Shape | Parameters | Effective Rank | Utilization |
| :--- | :---: | ---: | :---: | ---: |
| `tokens.weight` | `46x192` | 8,832 | 36.1 / 46 | 78.4% |
| `encoder.blocks.0.attention.qkv.weight` | `576x192` | 110,592 | 150.8 / 192 | 78.5% |
| `encoder.blocks.0.attention.out.weight` | `192x192` | 36,864 | 147.9 / 192 | 77.1% |
| `encoder.blocks.0.expand.weight` | `640x192` | 122,880 | 177.9 / 192 | 92.7% |
| `encoder.blocks.0.project.weight` | `192x640` | 122,880 | 181.6 / 192 | 94.6% |
| `encoder.blocks.1.attention.qkv.weight` | `576x192` | 110,592 | 163.0 / 192 | 84.9% |
| `encoder.blocks.1.attention.out.weight` | `192x192` | 36,864 | 150.9 / 192 | 78.6% |
| `encoder.blocks.1.expand.weight` | `640x192` | 122,880 | 178.5 / 192 | 93.0% |
| `encoder.blocks.1.project.weight` | `192x640` | 122,880 | 180.8 / 192 | 94.2% |
| `encoder.blocks.2.attention.qkv.weight` | `576x192` | 110,592 | 170.9 / 192 | 89.0% |
| `encoder.blocks.2.attention.out.weight` | `192x192` | 36,864 | 151.2 / 192 | 78.7% |
| `encoder.blocks.2.expand.weight` | `640x192` | 122,880 | 179.3 / 192 | 93.4% |
| `encoder.blocks.2.project.weight` | `192x640` | 122,880 | 178.7 / 192 | 93.1% |
| `encoder.blocks.3.attention.qkv.weight` | `576x192` | 110,592 | 173.1 / 192 | 90.2% |
| `encoder.blocks.3.attention.out.weight` | `192x192` | 36,864 | 151.1 / 192 | 78.7% |
| `encoder.blocks.3.expand.weight` | `640x192` | 122,880 | 179.5 / 192 | 93.5% |

## 3. Shobdo Sense: Multi-Task Benchmarks, Scaling Ablations & INT8 Parity

| Held-out Benchmark | Task Tag | Items | CER (↓) | WER (↓) | chrF++ (↑) | Key Metric |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| BanglaTLit official test | `<bn>` | 400 | 7.37% | 27.15% | 83.65 | Exact: 22.0% |
| Aksharantar held-out | `<bn>` | 300 | 14.38% | 55.58% | 60.51 | Exact: 38.33% |
| Code-Mixed BN+EN | `<mix>` | 350 | 8.26% | 18.18% | 85.8 | EN preserved: 90.95% |
| Noisy ASR / Spelling Repair | `<fix>` | 350 | 1.28% | 4.52% | 96.48 | WER 12.13% -> 4.52% · Exact: 67.14% |
| Vashantor 5-Region Dialect (Bangla) | `<dialect>` | 500 | 17.76% | 29.34% | 71.34 | Region ID: 84.2% · EN chrF++: 35.98 |
| Vashantor 5-Region Dialect (Banglish) | `<dialect>` | 500 | 18.45% | 31.84% | 69.91 | Region ID: 84.6% |

| Bangladeshi Region | Shobdo CER | Shobdo WER | Shobdo BLEU | Region ID Acc | Published 247M BanglaT5 (CER / WER / BLEU) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Chittagong | **22.27%** | 36.86% | 40.29 | 93.0% | 20.4% / 33.9% / 44.0 |
| Noakhali | **21.22%** | 35.08% | 43.34 | 76.0% | 18.6% / 32.1% / 47.4 |
| Sylhet | **18.69%** | 30.09% | 49.3 | 62.0% | 17.2% / 28.0% / 51.1 |
| Barishal | **15.99%** | 25.7% | 52.24 | 99.0% | 15.0% / 24.6% / 53.5 |
| Mymensingh | **10.6%** | 19.23% | 64.36 | 91.0% | 8.2% / 15.5% / 69.1 |

### Looped Encoder Depth Ablation

| Recurrent Loops | Effective Encoder Layers | BanglaTLit CER (↓) | BanglaTLit chrF++ (↑) | Vashantor CER (↓) | Vashantor BLEU (↑) | Region ID (↑) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | **308.75%** | 17.5 | **44.65%** | 19.08 | 82.4% |
| 2 | 10 | **72.22%** | 51.14 | **26.7%** | 37.2 | 86.8% |
| 3 | 15 | **11.89%** | 80.4 | **19.92%** | 47.43 | 85.2% |
| 4 | 20 | **8.28%** | 83.4 | **18.89%** | 48.44 | 84.4% |

### Full-Benchmark INT8 ONNX vs FP32 PyTorch Fidelity Audit

| Task | Held-out Items | FP32 PyTorch CER | INT8 ONNX CER | Delta CER | chrF++ (FP32 -> INT8) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `banglatlit_bn` | 150 | 8.27% | **8.34%** | +0.07% | 84.94 -> 84.86 |
| `code_mix` | 150 | 6.8% | **6.78%** | -0.02% | 86.66 -> 86.68 |
| `asr_fix` | 150 | 1.6% | **1.62%** | +0.02% | 96.11 -> 96.08 |
| `vashantor_dialect_bn` | 150 | 17.78% | **16.66%** | -1.12% | 72.32 -> 72.28 |

### PyTorch FP32 vs INT8 ONNX End-to-End Parity Probes

| Task | Input | PyTorch FP32 Output | ONNX INT8 Output | 1-Thread CPU Latency |
| :---: | :--- | :--- | :--- | ---: |
| `<bn>` | `ami banglay gan gai` | আমি বাংলায় গান গাই | আমি বাংলায় গান গাই | 73.0 ms |
| `<mix>` | `kal amar office e meeting ache` | কাল আমার office-এ meeting আছে। | কাল আমার office-এ meeting আছে। | 100.4 ms |
| `<dialect>` | `তোর নাম কিতা?` | [Sylhet] তোর নাম কি? \| What do your name? | [Sylhet] তোর নাম কি? \| What do your name? | 100.4 ms |
| `<fix>` | `আমি আজ সকালে বারি যাব।` | আমি আজ সকালে বাড়ি যাব। | আমি আজ সকালে বাড়ি যাব। | 81.0 ms |

## 4. Shobdo v1.0 Live Multi-Modality Telemetry (Voice v2, Sense v2, Ear ASR, Read OCR, Wave C & AutoResearch)

### 4.1 Shobdo Voice v2.0 (`bn-IN` + `bn-BD`, Safe-INT8 & Phonology v2.0 Lift)

- **Forced-Alignment Lift (`240` IndicTTS clips):** `75.83%` -> **`78.75%`** (diff `2.9167%`, 95% CI `[0.4167, 5.8333]`, `p=0.1029`; mean token prob `0.6232 -> 0.6311`, `p=0.001`).
- **Safe-INT8 & Track Verification (`Tesla T4`):** FP32 `n/a` -> Safe-INT8 **`8.82 MB`** at **`50.2x`** 1-thread CPU RTF (108 DSP vocoder projection nodes preserved in FP32; params: `lite_v2=3,967,933`, `pro_a_sf_plus=4,640,469`).

#### Untruncated 4-Speaker Dual-ASR Re-Evaluation (`max_new_tokens=440`, `N=160`)

| System (`N=160`, `max_new_tokens=440`) | Size | 1T CPU | Overall PER (↓) | bn-IN PER | bn-BD PER | CER (↓) | Whisper PER | Per-Voice PER |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Human Studio Reference (`IndicTTS` + `SUBAK.KO`) | Studio WAV | - | 10.54% | 6.72% | 12.84% | 13.77% | 42.92% | in-male: `5.59%` / in-female: `7.83%` / bd-female: `14.14%` / bd-male: `11.49%` |
| **Shobdo Voice v2.0 Lite Safe-INT8** | 8.82 MB | 42.01x RT | **6.02%** | 5.87% | 6.12% | 10.37% | 36.19% | in-male: `5.41%` / in-female: `6.32%` / bd-female: `7.29%` / bd-male: `4.88%` |
| **Shobdo Voice v2.0 Pro-A SF+ Safe-INT8** | 9.48 MB | 28.37x RT | **5.00%** | 5.13% | 4.92% | 10.33% | 43.23% | in-male: `4.77%` / in-female: `5.48%` / bd-female: `3.17%` / bd-male: `6.74%` |

#### Safe-INT8 Parity Audit (Wave A Matched Slice)

| Voice v2 Track | FP32 PER (↓) | Safe-INT8 PER (↓) | Delta PER | Safe-INT8 Size | 1T CPU RTF |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Voice v2 Lite | 5.43% | 4.52% | -0.07% | 8.82 MB | 50.2x |
| Voice v2 Pro-A SF+ | 4.61% | 4.45% | -0.02% | 9.48 MB | 33.5x |

### 4.2 Shobdo Sense v2.0 (10-Mode Looped Seq2Seq & Loop-2 Region Peak)

- **Verified Architecture (`Tesla T4`):** `45,260,811` params, Loop-2 5-region accuracy **`86.64%`**, `0` leakage violations, Pure-INT8 `21.18 + 26.97 MB` (`48.15 MB` total), `92.4 tok/s` 1T CPU.

| Bangladeshi Region | Loop-2 Region ID Acc (↑) |
| :--- | ---: |
| Barishal | **95.72%** |
| Chittagong | **89.87%** |
| Mymensingh | **91.18%** |
| Noakhali | **83.42%** |
| Sylhet | **72.99%** |

| Encoder Loop Transition | Linear CKA |
| :---: | ---: |
| Loop 1 -> Loop 2 | `0.780808` |
| Loop 2 -> Loop 3 | `0.759378` |
| Loop 3 -> Loop 4 | `0.979738` |

| Held-out Benchmark | Task Tag | Items | CER (↓) | WER (↓) | chrF++ (↑) | Key Metric |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| BanglaTLit official test | `<bn>` | 800 | 14.6% | 38.12% | 73.2 | Exact: 12.0% |
| Aksharantar held-out | `<bn>` | 600 | 21.97% | 77.11% | 46.1 | Exact: 15.5% |
| Code-Mixed BN+EN | `<mix>` | 700 | 13.14% | 30.71% | 76.74 | EN preserved: 78.73% |
| Noisy ASR / Spelling Repair | `<fix>` | 700 | 5.44% | 11.96% | 90.71 | WER 13.12% -> 11.96% · Exact: 39.43% |
| Vashantor 5-Region Dialect (Bangla) | `<dialect>` | 1000 | 17.78% | 30.89% | 70.39 | Region ID: 86.1% · EN chrF++: 16.24 |
| Vashantor 5-Region Dialect (Banglish) | `<dialect>` | 1000 | 19.0% | 32.63% | 69.01 | Region ID: 86.8% |

| Sense v2 New Mode | Items | CER (↓) | WER (↓) | Exact (↑) | chrF++ (↑) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `<punct>` | 200 | 2.06% | 7.71% | 50.5% | 93.36 |
| `<norm>` | 200 | 46.16% | 57.33% | 0.0% | 42.65 |
| `<g2p>` | 180 | 28.04% | 54.62% | 0.0% | 51.0 |
| `<roman>` | 200 | 23.48% | 57.27% | 3.0% | 53.87 |
| `<en>` | 200 | 71.69% | 87.52% | 0.0% | 18.86 |
| `<register>` | 200 | 9.88% | 16.72% | 7.5% | 81.53 |

### 4.3 Shobdo Ear (`ShobdoEar-FC22` v1.2 Cache-Aware Streaming ASR)

- **Artifact & Runtime (`NVIDIA L4`):** `20,557,185` params, `115.73 h` (`49441` utterances, `0` leakage violations), Selective INT8 **`23.31 MB`** (`2802` ops, `0` `ConvInteger`), cache RAM `1.01 MB`, **`8.66 ms`**/320 ms chunk (**`0.0274` 1T RTF**).

| Held-Out ASR Split | N (FP32/INT8) | FP32 Greedy CER | FP32 Beam-8 CER | Stream INT8 Greedy | Stream INT8 Beam-8 CER (↓) | Stream Beam-8 WER | 1T RTF |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicTTS (`bn-IN` studio) | 400 / 200 | 9.01% | 8.75% | 7.9% | **7.76%** | 35.69% | 0.0269 |
| SUBAK.KO (`bn-BD` studio) | 450 / 200 | 8.46% | 8.03% | 8.13% | **7.71%** | 20.83% | 0.0274 |
| FLEURS-bn (Zero-Shot OOD) | 400 / 200 | 31.26% | 30.66% | 30.78% | **30.18%** | 62.86% | 0.0258 |

### 4.4 Shobdo Read v2.3 (`DBNet-Lite` + `SVTR-LCNet` Bangla OCR)

- **Artifact & Runtime (`Tesla T4`):** Detector `375,313` params (val IoU `0.9126`), Recognizer `3,501,100` params (`0` SGM nodes in ONNX), Total INT8 **`7.01 MB`**, **`162.77 ms`** per 10-line page (det `31.57 ms` + 10-line rec `131.2 ms`).

| Held-Out OCR Split | Items | FP32 CER (↓) | INT8 CER (↓) | INT8 Exact (↑) | Shobdo 1T/Line | Tesseract 5 `ben` CER (↓) | Tesseract/Line |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UI Screenshots | 300 | 1.58% | **1.58%** | 76.67% | 17.99 ms | 16.06% | 79.35 ms |
| Printed Multi-Font | 300 | 1.81% | **1.81%** | 68.33% | 13.12 ms | 12.46% | 88.6 ms |
| Wild Camera Printed | 200 | 3.31% | **3.23%** | 54.5% | 13.55 ms | 17.65% | 90.35 ms |
| Bengali OCR Synthetic Test | 400 | 1.99% | **2.1%** | 88.75% | 5.22 ms | 50.08% | 55.62 ms |
| BN-HTRd Real Handwritten | 321 | 6.88% | **6.86%** | 7.79% | 23.48 ms | 60.48% | 159.37 ms |

### 4.5 Wave C Zero-Shot & Cross-Modal Repair Evaluation


| Cross-Modal Chain | Split | N | Before CER | After `<fix>` CER | Before WER | After `<fix>` WER | Routing / Speed |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| Ear v1.2 -> Sense v2 `<fix>` | `subakko_bd_test` | 150 | 6.72% | 12.39% | 18.65% | 31.15% | 100% `<fix>` (`RTF 0.1304`) |
| Ear v1.2 -> Sense v2 `<fix>` | `fleurs_bn_test` | 150 | 31.03% | 33.06% | 63.64% | 65.95% | 100% `<fix>` (`RTF 0.0939`) |
| Read v2.0 -> Sense v2 `<fix>` | `printed_multifont` | 200 | 1.76% | 2.82% | 4.99% | 5.78% | 91.0% bypassed (`76.75 ms/line`) |
| Read v2.0 -> Sense v2 `<fix>` | `wild_camera_printed` | 200 | 3.5% | 4.75% | 10.27% | 11.14% | 83.0% bypassed (`40.11 ms/line`) |
| Read v2.0 -> Sense v2 `<fix>` | `bengali_ocr_synthetic_test` | 200 | 4.93% | 5.91% | 17.44% | 18.6% | 75.0% bypassed (`67.9 ms/line`) |

### 4.6 Shobdo-Bench v1.0 Eight-Axis Scorecard (`results/telemetry/bench_v1.json`)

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

### 4.7 AutoResearch Active Frontier (`autoresearch/results.tsv`)

| Track | Best Exp | Primary Metric | Value | ONNX Size | Status | Finding |
| :--- | :--- | :--- | ---: | ---: | :---: | :--- |
| `bridge` | `EXP-BRIDGE-001` | `a2i_mrr_at_10` | **0.22** | 6.28 MB | **KEEP** | Shobdo Bridge v1.0 Modality #10 (3-tower Audio+Vision+Text 384-d MRL+Binary Platonic encoders, 2.65M params, 6.28 MB INT8 across 3 shards, 0 ConvInteger, 13,317 de-leaked triples, 0 leakage, 10/10 gates PASS): zero-shot Audio->Image MRR@10 0.2213 (48.49% R@10, 0.2153 64-d MRL), Audio->Text 86.29% R@10, Text->Image 85.28% R@1, Vision-Text CKA 0.7846 |
| `clear` | `EXP-CLEAR-002` | `mean_si_sdr_gain_db` | **7.89** | 1.39 MB | **KEEP** | Shobdo Clear v2.0 (Modality #8, Perceptual 80-bin HTK Log-Mel L1 weight=0.25 + SI-SDR CRM-ERB, 728k params, 1.39 MB INT8, 0 ConvInteger, 3.58e-07 parity, 13.3x 1T RT, 0 leakage, 9/9 gates PASS): lifted noisy Ear ASR 0 dB CER reduction from 10.68 pp to 16.86 pp (+6.18 pp, 87.91%->71.05%) and improved -5/+5/+10 dB ASR gains at +7.89 dB mean SI-SDR |
| `distill` | `EXP-DISTILL-001` | `bn_en_parallel_clean` | **25366.00** | 0.00 MB | **KEEP** | Clean-room Apache-2.0 multi-teacher distillation factory (EXP-DISTILL-001): 25,366 bn<->en parallel pairs (23,517 Helsinki-NLP/opus-mt-bn-en + 1,849 Vashantor), 10,000 dialect/register rows (incl. 4-bit Qwen/Qwen3-8B), and 8,000 Guard rows; 0 leakage |
| `ear` | `EXP-EAR-011` | `subakko_stream_int8_cer_pct` | **6.38** | 24.63 MB | **KEEP** | Ear v1.4 + 1,290.9KB (1.32MB) scaled Modified Kneser-Ney 3-gram LM v2 (shobdo-ear-kn3-lm.json.gz, 556,278 clean-room Bangla sentences from BanglaPRCorpus+BanglaGEC+SUBAK.KO+IndicTTS+BanglaTLit+Vashantor+60k Sangraha CC-BY-4.0, 50,001 uni / 80,000 bi / 45,500 tri / 11,218 char-4g, 0 leakage after scrubbing 17,649 exact + 11,299 MinHash near-dups, lw=0.20 wb=0.15 cw=0.0): beat EXP-EAR-009 on ALL 6 CER/WER metrics across all 3 held-out splits at <0.76ms/utt: SUBAK.KO 6.40%->6.38% CER (6.35% opt) / 16.95%->16.90% WER (p=0.001), IndicTTS 6.22%->6.19% CER (p=0.001) / 34.09%->33.92% WER (p=0.004), and zero-shot FLEURS-bn 30.73%->30.63% CER (p=0.049) / 61.35%->60.95% WER (-1.58pp, p=0.001) |
| `echo` | `EXP-ECHO-002e` | `eer_pct` | **1.04** | 2.70 MB | **KEEP** | Shobdo Echo v1.0 Modality #9 (ECAPA-TDNN-Lite 384ch, 1.93M params, 2.70 MB INT8, 0 ConvInteger, 0 leakage, 12/12 gates PASS): fixed SUBAK human-ID regex + anti-chaining relative-dispersion spherical K-means, cutting EER to 1.04% (0.78% 64-d MRL), AUROC 0.9991, and 2-speaker DER to 14.09% |
| `embed` | `EXP-EMBED-001` | `mrr_at_10_384d` | **0.80** | 10.81 MB | **KEEP** | Shobdo Embed v1.0 Modality #6 (<15 MB INT8 MRL 64/128/256/384-d + 1-bit Binary biometric/RAG retriever, 7.15M params, 0 ConvInteger, 8.94e-08 parity, 147,160 de-leaked pairs across 6 permissive corpora, 14/14 gates PASS): 0.7971 overall MRR@10 (92.33% R@10), crushes 470MB MiniLM-L12-v2 (+0.5394, p=0.000999) and beats e5-small on Banglish (0.9615 vs 0.7349 MRR@10) with lossless 64-d MRL truncation (0.7973) |
| `guard` | `EXP-GUARD-002` | `intent_accuracy` | **0.85** | 6.21 MB | **KEEP** | Shobdo Guard v2.0 Frontier (<8 MB INT8 6-layer Conformer-Transformer 3.91M params, 6.21 MB / 6,213,368 B, 0 ConvInteger, 0 MatMulNBits, 2.38e-05 parity, 78,481 de-leaked train rows, 0 leakage, 13/13 gates PASS): lifted PII span F1 0.9870->1.0000, held-out 6-vertical intent acc 80.83%->85.33% (+4.50pp), 240/240 (100.0%) adversarial stress block rate, 1.0000 safety F1, 1.0000 injection AUROC, and 0.0000 benign FPR |
| `pulse` | `EXP-VAD-001` | `vad_auroc` | **0.95** | 0.26 MB | **KEEP** | Shobdo Pulse v1.0 Modality #5 (<500KB INT8 streaming Bangla VAD/endpointer/accent/SNR, 256.59 KB, 171,881 params, 0 ConvInteger, 0 MatMulNBits, 5.72e-06 streaming parity, 37.8x RT 1T CPU, 350,430 held-out frames across 5 SNRs, 0 leakage) |
| `rank` | `EXP-RANK-001` | `stage2_rank_mrr10` | **0.67** | 4.96 MB | **KEEP** | Shobdo Rank v1.0 Modality #12 (<6 MB MatMul-INT8 4-layer Cross-Encoder reranker, 3,205,889 params, 4.96 MB / 4,962,724 B, 0 ConvInteger, 0 MatMulNBits, 1.91e-06 parity, 0.999998 cls cos, 116,930 de-leaked pairs + 40k GPU hard negatives, 0 leakage, 11/11 gates PASS): 0.8209 cross-dialect & 0.8124 Banglish MRR@10 at 5,577/14,000 T4 steps (0.6659 overall vs 0.7971 Stage-1 bi-encoder pool) |
| `read` | `EXP-READ-006` | `printed_int8_cer_pct` | **1.81** | 7.01 MB | **KEEP** | Read v2.3 H100/A100 Frontier (EXP-READ-006): 3-GlobalBlock SVTR-LCNet (~7.01MB <= 8.5MB, 0 SGM, 0 ConvInteger) + max_w=640 (T=160) + dropout=0.10 + SGM label_smoothing=0.05 + Full CC-BY-4.0 Mendeley BN-HTRd GT-boxed lines (0 leakage vs 75 Reza2kn pages) + uncapped syn_train=27007 + scrubbed BanglaPR/BanglaGEC prose + handwriting elastic/ink/cutout aug + >=8px right margin + parallel PIL prefetch + view-consistency CTC KL (0.05) + 34k 3-stage curriculum (14k/12k/8k, bs=64, bf16, EMA 0.997, Tail SWA k=8) |
| `sense` | `EXP-SENSE-000` | `vashantor_cer_pct` | **10.67** | 38.68 MB | **BASELINE** | Shobdo Sense v0.3 4-mode looped INT8 baseline |
| `vibe` | `EXP-VIBE-001` | `sentiment_macro_f1` | **0.71** | 2.99 MB | **KEEP** | Shobdo Vibe v1.0 Modality #11 (<4 MB Selective-INT8 4-head BN/Banglish/EN affect+register+urgency Transformer, 1,781,392 params, 2.99 MB / 2,991,181 B, 0 ConvInteger, 0 MatMulNBits, 2.86e-06 parity, 32,510 de-leaked rows across BnSentMix/Vashantor/BanglaTLit/Sangraha/Distill, 0 leakage, 11/11 gates PASS): BnSentMix held-out F1=0.7293 (72.92% acc, +23.33pp vs lexical p=0.001), overall Sentiment F1=0.7105, 7-Emo F1=0.7451, 4-Reg Acc=82.29%, Urgency AUROC=0.8588 |
| `voice` | `EXP-VOICE-006` | `bangla_asr_per_pct` | **4.45** | 9.48 MB | **KEEP** | Voice v2.1 Pure-Speaker SWA GAN (SUBAK d9/d1 + IndicTTS, 17.81h, 0 leakage, 108/67 FP32 DSP/FiLM/Prosody nodes protected, 0 ConvInteger, 10/10 v21_gates PASS): beat EXP-VOICE-001b frontier on size, speed & PER across BOTH models -- Pro-A SF+ shrunk 9.95->9.48MB, sped up 28.4x->33.5x RT, cut Matched80 Safe-INT8 PER to 4.45% (-0.02pp vs FP32 4.47%) & N=160 FP32 PER to 4.61% (bd=4.37%); Lite shrunk 9.13->8.82MB, sped up 42.0x->50.2x RT, cut Matched80 Safe-INT8 PER to 4.52% (-0.07pp vs FP32 4.59%) & N=160 FP32 to 5.43% while halving F0 error (1.45->0.72st) and cutting MCD-13 by -3dB (28.22/28.46dB) |

_Total logged experiments: `54` (see [`docs/AUTORESEARCH_LOG.md`](AUTORESEARCH_LOG.md) and [`docs/RESEARCH_ATLAS.md`](RESEARCH_ATLAS.md))._

### 4.8 Cross-Modal Calibration, Deep Mechanistic Audit, Statistical Rigor & Red-Team (`Shobdo-Bench v2.0`)

<p align="center"><img src="charts/v2_redteam_and_error_anatomy.svg" alt="Shobdo v1.0.0 Adversarial Red-Team Matrix, Multi-Generation Error Collapse and Edge Shard Envelope" width="100%" /></p>

<p align="center"><img src="charts/v2_bangla_linguistic_anatomy.svg" alt="Shobdo v1.0.0 9-Class Bengali Linguistic Error Anatomy, Top Confusions, Voice Hard Contrasts and Sense 5-Dialect Strip" width="100%" /></p>

<p align="center"><img src="charts/v2_pareto_and_multimodal_frontier.svg" alt="Shobdo v1.0.0 3-Objective Edge Pareto Frontier, 1T/2T/4T CPU Scaling and 10-Mode Sense Multi-Task Trade-Off" width="100%" /></p>

<p align="center"><img src="charts/v2_onnx_graph_roofline.svg" alt="Shobdo v1.0.0 Binary ONNX Protobuf Precision, Compression and EP Compatibility Roofline" width="100%" /></p>

<p align="center"><img src="charts/v2_causal_patching_and_act_frontier.svg" alt="Shobdo v1.0.0 EXP-INTERP-002 Two-Phase Crystallize-Then-Canonicalize Causal Patching, 10-Mode ACT Early-Exit and 1T/2T/4T/8T CPU Roofline" width="100%" /></p>

<p align="center"><img src="charts/v2_sota_pareto_head_to_head.svg" alt="Shobdo v1.0.0 EXP-SOTA-001 Live External SOTA Head-to-Head Edge Pareto Frontier across ASR, Pink-Noise SNR, OCR and TTS" width="100%" /></p>

| Verification Pillar | Scope / Telemetry Source | Verified Quantitative Outcome |
| :--- | :--- | :--- |
| **Cross-Modal Calibration** (`EXP-CHAIN-001`) | `140` live grid cells (`35` x `4` splits, `N=700`) | Optimal `(tau=0.60, rho=0.08)` recovers **`-4.08 pp`** mean CER vs unconditional (`p=0.001` all 4 splits; up to **`6.62x`** faster) |
| **Deep Mechanistic & Scaling** (`EXP-INTERP-001`) | `7/7` ONNX (`96.77 MB`, `0` `ConvInteger`) | Voice DSP peaks at **`137.1 dB`** (`2.85x` above `48.16 dB` INT8 ceiling); Keys compress **`25.32 -> 11.12`** vs Values expand **`12.44 -> 38.55`** (`3.10x`); `1T` CPU edge sweet spot |
| **Statistical Audit** (`statistical_audit_v1.json`) | Exact `2^10` perm + Wilson 95% CIs + Holm-Bonferroni | INT8 vs FP32 mean drift **`-0.053 pp`** (`p=0.8203`, max `0.28 pp`); Read vs Tess `p_holm=2.43e-14`; **`6/6`** (`100%`) Pareto frontier |
| **10-Category Adversarial Red-Team** (`redteam_audit_v1.json`) | **`149/149` live ONNX (`0` advisories)** | **`110/110` (`100%`)** across all 9 functional & live-ONNX attack classes + **`39/39` (`100%`)** shipped v2 ONNX/sidecar/blocklist checks (`107/107` pure-Python CI) |
| **`Shobdo-Bench v2.0` & `shobdo doctor`** | `10/10` axes (`--suite v2 --axis all`) + `~350 ms` CLI doctor | `ONNX 7/7` SHA-256 + `<30 MB` + `0 ConvInteger` + `6/6` sidecars + `5/5` linguistic/guardrail probes verified in one command |

#### `EXP-CHAIN-001` 35-Cell Cross-Modal Calibration Summary (`results/telemetry/chain_calibration_v1.json`)

| Cross-Modal Chain (Split) | N | Raw CER | Uncond `<fix>` | Optimal (`tau=0.60, rho=0.08`) | Recovery vs Uncond | Bypass | Speedup |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: |
| Ear v1.2 -> Sense v2 (`subakko_bd_test`) | 150 | 6.72% | 12.39% | **6.96%** | **-5.43 pp** (`p=0.001`) | 90.0% | **1.88x** (`916.5 ms`) |
| Ear v1.2 -> Sense v2 (`fleurs_bn_test`) | 150 | 31.03% | 33.06% | **31.21%** | **-1.85 pp** (`p=0.001`) | 53.3% | **1.32x** (`1958.9 ms`) |
| Read v2.1 -> Sense v2 (`printed_multifont`) | 200 | 1.97% | 5.77% | **1.97%** | **-3.80 pp** (`p=0.001`) | 99.5% | **4.83x** (`70.9 ms`) |
| Read v2.1 -> Sense v2 (`bengali_ocr_synthetic_test`) | 200 | 4.93% | 9.85% | **4.62%** | **-5.23 pp** (`p=0.001`) | 92.5% | **4.12x** (`31.3 ms`) |

#### `EXP-INTERP-002` Two-Phase Crystallize-Then-Canonicalize, ACT Early-Exit & `1T/2T/4T/8T` Roofline (`results/telemetry/causal_interp_v2.json`)

Direct ONNX graph surgery on the 4-loop Sense v2.0 encoder (`N=120` utterances, `40` counterfactual pairs) reveals **Two-Phase Crystallize-Then-Canonicalize**: Loop 2 peaks with a **`12.9x`** Fisher surge (`0.060 -> 0.779`, Silhouette `0.257`, 6-fold probe **`67.50%`**) before collapsing **`7.1x`** to `0.109` at final output (`L2->L3` CKA `0.9419`), while causal patching reaches **`45.0%`** flip rate (**`100.0%`** valid pairs) and **`1.053`** logit mediation (`0.832` at Loop 2). 10-mode ACT early-exit averages **`3.2`** loops saving **`20.0%`** encoder FLOPs (**`1.35x`** speedup; `<fix>` hits **`100.0%`** Loop-4 agreement at Loop 3), and `1T/2T/4T/8T` roofline sweeps (`25`x) confirm **`4/5`** ONNX engines are `1T`-optimal (`Ear v1.4` `9.27 ms` at 1T vs `49.29 ms` at 8T).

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

#### `EXP-SOTA-001` Live Head-to-Head External SOTA Edge Pareto Benchmarks (`results/telemetry/sota_baselines_v1.json`)

Live head-to-head external SOTA benchmarks (`B=1,000` paired bootstrap, `dry_run=false`, `Tesla T4` + `1T CPU`): **`Ear v1.4` (`23.3 MB`)** strictly Pareto-dominates **`5/5`** ASR baselines on `SUBAK.KO` (**`7.01%`** CER vs `BanglaASR` `19.56%` at `77.2x` speedup, `Whisper-v3-turbo` `1,617.8 MB` / `53.90%` at `105.5x`, `Whisper-small/base/tiny` `137.6%`/`161.1%`/`202.3%`; all `p=0.001`), beats `BanglaASR` on `IndicTTS` (`4.82%` vs `9.02%`, `p=0.001`; zero-shot `FLEURS-bn`: `32.35%` vs `9.11%`), and stays `>2x` more accurate at `0 dB` pink noise (`89.58%` vs `179.43%` / `237.64%`, `p=0.001`). **`Read v2.3` (`7.01 MB`)** leads Printed (**`2.76%`** vs Tesseract `13.09%` / EasyOCR `5.85%`, `p=0.001`), beats `298.5 MB` EasyOCR on Wild Camera (`6.00%` vs `8.18%`; Tesseract `23.42%`), and cuts Handwritten `BN-HTRd` CER to **`9.25%`** vs Tesseract `69.10%` (`4.2x` faster) and EasyOCR `53.49%` (`185.9x` faster, `p=0.001`). **`Voice v2 Pro/Lite` (`9.95`/`9.13 MB`)** hit **`5.51%`** / **`5.38%`** PER vs `145.3 MB` `Meta MMS-TTS-ben` (`18.36%` PER, **`14.6x`** smaller, **`14.8x`** faster 1T CPU, `p=0.001`).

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

_See full unedited live model outputs, playable 24 kHz `.wav` audio, OCR strips, and 10-category red-team details in [`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md)._
