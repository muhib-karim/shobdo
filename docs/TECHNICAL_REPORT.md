# Shobdo Technical Report

Generated strictly from committed experimental telemetry (`web/assets/metrics.json`, timestamp `2026-12-06T12:14:34Z`).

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
