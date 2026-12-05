# Shobdo Technical Report

Generated strictly from committed experimental telemetry (`web/assets/metrics.json`, timestamp `2026-12-05T21:26:02Z`).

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

### Secondary Independent ASR Cross-Check (`openai/whisper-large-v3-turbo`)

| System | Sentences | PER (↓) | CER (↓) | WER (↓) |
| :--- | ---: | ---: | ---: | ---: |
| `human_recordings` | 40 | 60.11% | 69.86% | 103.22% |
| `shobdo_v01_polish` | 40 | 43.06% | 52.75% | 91.34% |
| `shobdo_v02_gan_polish` | 40 | 45.92% | 54.47% | 88.86% |

## 2. Mechanistic Interpretability: Embedding Geometry & Effective Rank

### Articulatory Separation (Step 0 Transplant vs Trained Checkpoint)

| Bengali Phonemic Contrast | Step 0 L2 | Trained L2 |
| :--- | ---: | ---: |
| ট vs ত (w vs t) | 5.541 | **6.805** |
| ড vs দ (q vs d) | 5.62 | **6.612** |
| ড় vs র (R vs r) | 7.294 | **7.222** |
| ড় vs ড (R vs q) | 11.309 | **10.982** |
| আঁ vs আ (a~ vs a) | 5.001 | **6.167** |
| অঁ vs অ (O~ vs O) | 4.621 | **5.119** |
| অ vs ও (O vs o) | 16.105 | **15.673** |
| এ vs অ্যা (e vs E) | 17.063 | **16.42** |

### Bangla DSP Polish: Spectral Comb Ripple Depth (dB, Lower = Less Metallic Buzz)

Probe sentence: `শান্তি, শিক্ষা, শাসন, শেষ, শিশু, শস্য ও স্বাধীন দেশের মানুষ।`

| Frequency Band | Raw Voice (dB) | After Bangla DSP Polish (dB) |
| :--- | ---: | ---: |
| 0.1-1kHz | 9.22 | **9.03** |
| 1-2.5kHz | 7.37 | **7.27** |
| 2.5-5kHz | 6.85 | **6.82** |
| 5-9kHz | 6.92 | **6.83** |

### Weight-Matrix Roy-Vetterli Effective Rank Anatomy (Top Tensors)

| Parameter Tensor | Shape | Parameters | Effective Rank | Utilization |
| :--- | :---: | ---: | :---: | ---: |
| `tokens.weight` | `46x192` | 8,832 | 36.1 / 46 | 78.5% |
| `encoder.blocks.0.attention.qkv.weight` | `576x192` | 110,592 | 150.9 / 192 | 78.6% |
| `encoder.blocks.0.attention.out.weight` | `192x192` | 36,864 | 147.8 / 192 | 77.0% |
| `encoder.blocks.0.expand.weight` | `640x192` | 122,880 | 177.9 / 192 | 92.7% |
| `encoder.blocks.0.project.weight` | `192x640` | 122,880 | 181.8 / 192 | 94.7% |
| `encoder.blocks.1.attention.qkv.weight` | `576x192` | 110,592 | 163.1 / 192 | 84.9% |
| `encoder.blocks.1.attention.out.weight` | `192x192` | 36,864 | 151.6 / 192 | 78.9% |
| `encoder.blocks.1.expand.weight` | `640x192` | 122,880 | 178.7 / 192 | 93.1% |
| `encoder.blocks.1.project.weight` | `192x640` | 122,880 | 180.8 / 192 | 94.2% |
| `encoder.blocks.2.attention.qkv.weight` | `576x192` | 110,592 | 171.1 / 192 | 89.1% |
| `encoder.blocks.2.attention.out.weight` | `192x192` | 36,864 | 151.4 / 192 | 78.8% |
| `encoder.blocks.2.expand.weight` | `640x192` | 122,880 | 179.3 / 192 | 93.4% |
| `encoder.blocks.2.project.weight` | `192x640` | 122,880 | 179.0 / 192 | 93.2% |
| `encoder.blocks.3.attention.qkv.weight` | `576x192` | 110,592 | 173.3 / 192 | 90.2% |
| `encoder.blocks.3.attention.out.weight` | `192x192` | 36,864 | 151.2 / 192 | 78.8% |
| `encoder.blocks.3.expand.weight` | `640x192` | 122,880 | 179.6 / 192 | 93.6% |

## 3. Shobdo Sense: Multi-Task Benchmarks, Scaling Ablations & INT8 Parity

| Held-out Benchmark | Task Tag | Items | CER (↓) | WER (↓) | chrF++ (↑) | Key Metric |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| BanglaTLit official test | `<bn>` | 400 | 7.79% | 29.3% | 81.54 | Exact: 22.75% |
| Aksharantar held-out | `<bn>` | 300 | 15.43% | 58.81% | 59.5 | Exact: 33.67% |
| Code-Mixed BN+EN | `<mix>` | 350 | 5.86% | 15.22% | 87.64 | EN preserved: 91.6% |
| Noisy ASR / Spelling Repair | `<fix>` | 350 | 1.44% | 4.06% | 96.68 | WER 13.06% -> 4.06% · Exact: 75.43% |
| Vashantor 5-Region Dialect (Bangla) | `<dialect>` | 500 | 17.13% | 29.01% | 72.08 | Region ID: 84.0% · EN chrF++: 36.93 |
| Vashantor 5-Region Dialect (Banglish) | `<dialect>` | 500 | 17.62% | 29.57% | 71.1 | Region ID: 85.4% |

| Bangladeshi Region | Shobdo CER | Shobdo WER | Shobdo BLEU | Region ID Acc | Published 247M BanglaT5 (CER / WER / BLEU) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Chittagong | **22.58%** | 37.38% | 40.49 | 92.0% | 20.4% / 33.9% / 44.0 |
| Noakhali | **19.52%** | 34.44% | 44.86 | 80.0% | 18.6% / 32.1% / 47.4 |
| Sylhet | **17.23%** | 28.23% | 48.03 | 59.0% | 17.2% / 28.0% / 51.1 |
| Barishal | **15.04%** | 24.32% | 54.76 | 94.0% | 15.0% / 24.6% / 53.5 |
| Mymensingh | **11.29%** | 20.81% | 63.16 | 95.0% | 8.2% / 15.5% / 69.1 |

### Looped Encoder Depth Ablation

| Recurrent Loops | Effective Encoder Layers | BanglaTLit CER (↓) | BanglaTLit chrF++ (↑) | Vashantor CER (↓) | Vashantor BLEU (↑) | Region ID (↑) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | **291.24%** | 17.22 | **42.22%** | 19.07 | 80.0% |
| 2 | 10 | **60.86%** | 50.55 | **26.04%** | 38.09 | 84.0% |
| 3 | 15 | **13.68%** | 78.45 | **20.44%** | 46.05 | 84.0% |
| 4 | 20 | **8.65%** | 81.11 | **18.65%** | 47.73 | 84.4% |

### Full-Benchmark INT8 ONNX vs FP32 PyTorch Fidelity Audit

| Task | Held-out Items | FP32 PyTorch CER | INT8 ONNX CER | Delta CER | chrF++ (FP32 -> INT8) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `banglatlit_bn` | 150 | 9.3% | **9.31%** | +0.01% | 81.42 -> 81.57 |
| `code_mix` | 150 | 6.98% | **6.78%** | -0.20% | 87.07 -> 87.39 |
| `asr_fix` | 150 | 1.72% | **1.92%** | +0.20% | 95.91 -> 95.65 |
| `vashantor_dialect_bn` | 150 | 17.27% | **18.45%** | +1.18% | 71.97 -> 70.25 |

### PyTorch FP32 vs INT8 ONNX End-to-End Parity Probes

| Task | Input | PyTorch FP32 Output | ONNX INT8 Output | 1-Thread CPU Latency |
| :---: | :--- | :--- | :--- | ---: |
| `<bn>` | `ami banglay gan gai` | আমি বাংলায় গান গাই | আমি বাংলায় গান গাই | 83.2 ms |
| `<mix>` | `kal amar office e meeting ache` | কাল আমার office-এ meeting আছে। | কাল আমার office-এ meeting আছে। | 137.0 ms |
| `<dialect>` | `তোর নাম কিতা?` | [Sylhet] তোর নাম কি? \| What is your name? | [Sylhet] তোর নাম কি? \| What is your name? | 118.6 ms |
| `<fix>` | `আমি আজ সকালে বারি যাব।` | আমি আজ সকালে বাড়ি যাব। | আমি আজ সকালে বাড়ি যাব। | 99.3 ms |
