# Shobdo Technical Report

Generated strictly from committed experimental telemetry (`web/assets/metrics.json`, timestamp `2026-12-05T11:28:56Z`).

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

### Per-Voice Breakdown (`shobdo_v02_gan_polish`)

| Voice | Sentences | PER (↓) | CER (↓) | WER (↓) | ড় flap acc. | ট retroflex acc. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| female | 70 | 9.12% | 12.4% | 43.47% | 50.0% | 92.42% |
| male | 70 | 5.81% | 8.17% | 33.19% | 68.97% | 90.67% |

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
| BanglaTLit official test | `<bn>` | 400 | 6.51% | 22.92% | 85.81 | Exact: 27.0% |
| Aksharantar held-out | `<bn>` | 300 | 15.36% | 53.91% | 59.84 | Exact: 38.33% |
| Code-Mixed BN+EN | `<mix>` | 350 | 6.9% | 12.75% | 88.0 | EN preserved: 84.83% |
| Noisy ASR / Spelling Repair | `<fix>` | 350 | 1.93% | 4.16% | 96.1 | WER 12.04% -> 4.16% · Exact: 74.29% |
| Vashantor 5-Region Dialect (Bangla) | `<dialect>` | 500 | 22.04% | 34.36% | 66.52 | Region ID: 82.2% · EN chrF++: 34.74 |
| Vashantor 5-Region Dialect (Banglish) | `<dialect>` | 500 | 22.64% | 35.3% | 65.52 | Region ID: 86.6% |

| Bangladeshi Region | Shobdo CER | Shobdo WER | Shobdo BLEU | Region ID Acc | Published 247M BanglaT5 (CER / WER / BLEU) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Chittagong | **29.41%** | 45.13% | 30.54 | 89.0% | 20.4% / 33.9% / 44.0 |
| Noakhali | **26.01%** | 39.84% | 37.89 | 78.0% | 18.6% / 32.1% / 47.4 |
| Sylhet | **22.1%** | 34.28% | 42.91 | 56.0% | 17.2% / 28.0% / 51.1 |
| Barishal | **18.31%** | 29.06% | 49.87 | 95.0% | 15.0% / 24.6% / 53.5 |
| Mymensingh | **14.19%** | 23.31% | 60.51 | 93.0% | 8.2% / 15.5% / 69.1 |

### PyTorch FP32 vs INT8 ONNX End-to-End Parity Probes

| Task | Input | PyTorch FP32 Output | ONNX INT8 Output | 1-Thread CPU Latency |
| :---: | :--- | :--- | :--- | ---: |
| `<bn>` | `ami banglay gan gai` | আমি বাংলায় গান গাই | আমি বাংলায় গান গাই | 48.0 ms |
| `<mix>` | `kal amar office e meeting ache` | কাল আমার office-এ meeting আছে। | কাল আমার office-এ meeting আছে। | 67.9 ms |
| `<dialect>` | `তোর নাম কিতা?` | [Barishal] তোর নাম কি ? \| What is your name? | [Barishal] তোর নাম কি ? \| What is your name? | 78.8 ms |
| `<fix>` | `আমি আজ সকালে বারি যাব।` | আমি আজ সকালে বাড়ি যাব। | আমি আজ সকালে বাড়ি যাব। | 54.7 ms |
