---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- text2text-generation
- transliteration
- bangla
- bengali
- banglish
- code-mixing
- dialect-normalization
- asr-error-correction
- punctuation-restoration
- looped-transformer
- onnx
- int8
- webassembly
- edge-ai
datasets:
- aplycaebous/BanglaTLit
- zmsali/bangla-dialect-normalization
- ai4bharat/Aksharantar
- aplycaebous/BnSentMix
- nahid-hub/BanglaGEC
- mehedihasanbijoy/BanglaPRCorpus
base_model:
- google/flan-t5-small
metrics:
- cer
- wer
- chrf
- bleu
---

# Model Card for Shobdo Sense (`v2.3` 10-Mode Pure-INT8, `v2.0` & `v0.3`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_Pure--INT8-48.15_MB_(21.18%2B26.97_MB)-1D4ED8?style=flat-square" alt="48.15 MB Pure-INT8" />
  <img src="https://img.shields.io/badge/ConvInteger-0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/5--Region_ID-86.10%25_(Beam4_88.0%25)-C81D25?style=flat-square" alt="86.10% Region ID" />
  <img src="https://img.shields.io/badge/CPU_1T_Speed-92.4_tok%2Fs-9A5B13?style=flat-square" alt="92.4 tok/s" />
</p>

**Shobdo Sense** (`v2.3` `EXP-SENSE-008 KEEP`, upgrading `v2.0` `EXP-SENSE-001` `48.13 MB` / `86.00%`) is a clean-room **Apache-2.0** multi-task neural text model for **Bengali, Banglish, code-mixed BN+EN, and 5-region Bangladeshi dialect intelligence**, engineered to run 100% locally on CPU, browser WebAssembly (`onnxruntime-web`), Android (`onnxruntime-android`), and iOS. Its split Pure-INT8 ONNX bundle keeps every shard strictly `< 30 MB` (`21.18 MB` encoder + `26.97 MB` decoder = **`48.15 MB`**) with zero `ConvInteger` operators. Every metric below matches committed telemetry verbatim ([`results/telemetry/sense_v2.json`](../results/telemetry/sense_v2.json), [`results/telemetry/live_showcase_v1.json`](../results/telemetry/live_showcase_v1.json), [`results/telemetry/chain_calibration_v1.json`](../results/telemetry/chain_calibration_v1.json), [`results/telemetry/interp_deep_v1.json`](../results/telemetry/interp_deep_v1.json), [`results/telemetry/wave_c_release_eval.json`](../results/telemetry/wave_c_release_eval.json), and [`web/assets/metrics.json`](../web/assets/metrics.json)). For all 16 unedited live probes across every mode and dialect, see **[Live Outputs Showcase](SHOWCASE_OUTPUTS.md)**.

<p align="center">
  <img src="charts/v2_sense_dialects.svg" alt="Shobdo Sense v2.0 5-Region Bangladeshi Dialect CER across Mymensingh, Barishal, Sylhet, Noakhali, and Chittagong" width="96%" />
</p>

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["Control Tag + Bangla/Banglish Text<br/>(10 Modes, max 384 chars / streamable)"] --> B["197-Symbol Canonical Char +<br/>20-Dim Articulatory Front-End"]
    B --> C["6x4 = 24L Looped Transformer Encoder<br/>(Parallel DW-Conv k=5, d_model=512)"]
    C -->|Loop 2 Mean Pool| D["Loop-2 5-Region Dialect Head<br/>(85.73% Acc) + Matryoshka halt_head"]
    C --> E["Precomputed Cross-Attn K/V<br/>shobdo-sense-encoder-int8.onnx (21.16 MB)"]
    E --> F["8-Layer KV-Cached Flan-T5 Decoder<br/>Tied INT8 tgt_emb Gather Rewrite<br/>shobdo-sense-decoder-int8.onnx (26.97 MB)"]
    F --> G["Greedy / Native Batched Beam-4<br/>+ Latin Bias (+1.5) + NFC Nukta Decode"]
```

### Architecture & Quantization Comparison (`v2.0` vs `v0.3` vs `v0.1`)

| Property | Shobdo Sense `v2.0` (`6x4` Looped, Shipped `v1.0.0`) | Shobdo Sense `v0.3.0` (`5x4` Looped) | Shobdo Sense `v0.1.0` (`3x4` Looped) |
| :--- | :--- | :--- | :--- |
| **Status** | **Shipped v1.0.0** (`EXP-SENSE-001`, 10-mode R-Drop + SWA, Tesla T4) | Verified 4-mode flagship (`19.2k` steps L4 + 50/50 SWA) | Initial release (`32k` steps + 3-pt SWA) |
| **Total Parameters** | **45,257,734** (`45.26M`) | **45,230,592** (`45.23M`) | **37,358,080** (`37.36M`) |
| **Looped Encoder** | `6` physical blocks x `4` loops = **24 effective layers** (`d_model=512`, `heads=8`, `enc_d_ff=1536`, parallel DW-conv `k=5`, Loop-2 Region Head + `halt_head`) | `5` physical blocks x `4` loops = **20 effective layers** (`d_model=512`, `heads=8`, `enc_d_ff=2048`, `conv_kernel=5`, `15,857,664` params) | `3` physical blocks x `4` loops = **12 effective layers** (`enc_d_ff=1536`, `7,985,152` params) |
| **KV-Cached Decoder** | 8-layer `google/flan-t5-small` (`dec_n_heads=6`, `dec_d_kv=64`, `dec_d_ff=1024`, GeGLU, RoPE, dynamic `{0: "beam"}`) | Same 8-layer Flan-T5-small decoder (`29,372,928` params, dynamic `{0: "beam"}`) | Same 8-layer Flan-T5-small decoder |
| **Source Front-End** | `197` canonical chars (`10` mode tags) + 20-dim articulatory features (`max_src_len=384` + `run_stream()`) | `187` canonical chars (`4` mode tags) + 20-dim articulatory features (`max_src_len=256`) | Same `187`-char v1 front-end (`max_src_len=256`) |
| **Target Tokenizer** | 8,192-token bilingual Bangla+English SentencePiece Unigram (`normalization_rule_name="identity"`, nukta-preserving) | Same 8,192-token identity SentencePiece Unigram | Same 8,192-token identity SentencePiece Unigram |
| **Pure-INT8 Split Size** | **48.13 MB** (`21.16 MB` enc + `26.97 MB` dec; `<30 MB`/shard, **0 `ConvInteger`**) | **47.37 MB** (`20.43 MB` enc + `26.94 MB` dec) | `39.01 MB` (`12.16 MB` enc + `26.85 MB` dec) |
| **ONNX Graph Ops** | `4,770` enc + `2,287` dec ops (`0 ConvInteger`, `0 MatMulNBits`, tied `tgt_emb` Gather) | Dynamic per-channel `QUInt8` + tied `tgt_emb` Gather | Dynamic per-channel `QUInt8` + tied `tgt_emb` Gather |
| **1-Thread CPU Speed** | **90.2 tok/s** (T4 host; `74.7 tok/s` Wave C CPU; `75.1-116.8 ms`/probe) | **87.4 tok/s** (`73.0-100.4 ms`/probe) | `132.3 tok/s` |

- **Developed by:** Muhib Karim (`muhib-karim`). Warm-started from `google/flan-t5-small` (Apache-2.0) with `2,114` matched embeddings rescaled by `(1 / sqrt(d_model)) / std`; looped articulatory encoder inspired by `77ethers/alpa-sense` (Apache-2.0).
- **Tied `tgt_emb` Gather Rewrite (`_tie_decoder_embedding_int8`):** Rewrites the decoder input embedding `Gather` to index directly into `lm_head`'s quantized INT8 weight (`Gather(axis=1) -> Transpose -> Cast -> Sub(zp) -> Mul(scale)`), eliminating the `16.8 MB` duplicate FP32 `model.tgt_emb.weight` tensor so every shard stays `< 30 MB`.
- **Frontend Parity & Nukta Canonicalization:** `shobdo_sense/frontend.py`, `web/src/sense_frontend.js`, and `android/.../SenseFrontend.kt` are CI-verified bit-for-bit identical (v2 fingerprint `c843a5953d5b3412dffaad48d1b9d1768d746d20c32990e9260937a6fc628246`; v1 fingerprint `5019973461fce8a224a45f4dd08b27bee636f3b1ce80202690de799ea21157d8`). Composed single-codepoint Bengali nuktas (`ড়` U+09DC, `ঢ়` U+09DD, `য়` U+09DF) are strictly preserved end-to-end.

---

## Ten Unified Control Modes (`v2.0`)

| Mode Tag | Task | Example Input | Example Shipped Output | v2.0 Held-Out Metric (`sense_v2.json`) |
| :---: | :--- | :--- | :--- | :--- |
| `<bn>` | Banglish -> Standard Bangla | `ami banglay gan gai` | `আমি বাংলায় গান গাই` | `16.41%` CER (Beam-4 `15.10%`; v0.3 `7.37%`) |
| `<mix>` | Code-Mixed BN+EN Preservation | `kal amar office e meeting ache` | `কাল আমার office-এ meeting আছে।` | `17.09%` CER (`62.19%` EN pres.; v0.3 `8.26%` / `90.95%`) |
| `<dialect>` | 5 Bangladeshi Dialects -> `[Region] Std BN \| EN` | `তোর নাম কিতা?` | `[Sylhet] তোর নাম কি? \| What is your name?` | **`86.00%`** Region ID record; `18.17%` CER (Beam-4 `17.35%`) |
| `<fix>` | ASR / OCR / Dictation Spelling Repair | `আমি আজ সকালে বারি যাব।` | `আমি আজ সকালে বাড়ি যাব।` | **`5.52%`** CER (`89.47` chrF++, `75.98` BLEU) |
| `<punct>` | Punctuation Restoration (`BanglaPR`) | `আমি কাল ঢাকা যাব তুমি কি যাবে` | `আমি কাল ঢাকা যাব তুমি কি যাবে?` | **`2.32%`** CER (`92.61` chrF++, `79.99` BLEU, `43.33%` exact) |
| `<norm>` | Written-to-Spoken Text Normalization | `আজকে খরচ হয়েছে ৳৮,৮০৭` | `আজকে খরচ হয়েছে আট হাজার আটশো সাত টাকা...` | `27.52%` CER (`61.45` chrF++, `N=150`) |
| `<register>` | Sadhu <-> Chalit Register Transfer | `তারা বিদ্যালয়ে যাচ্ছে।` | `তাহারা বিদ্যালয়ে যেতেছে।` | `64.29%` CER (`N=12`; `11.34%` in `EXP-SENSE-003`) |
| `<roman>` | Standard Bangla -> Romanized Banglish | `আমি বাংলায় গান গাই।` | `ami banglay gan gai.` | `70.99%` CER (`N=150`, T4 6k-step headroom) |
| `<en>` | Bangla -> Compact English Gloss | `আমি বাংলায় গান গাই।` | `I sing in Bangla.` | `70.67%` CER (`N=150`, T4 6k-step headroom) |
| `<g2p>` | Neural Grapheme-to-Phoneme Fallback | `বাংলা` | Phoneme sequence | `117.89%` CER (`N=150`; deterministic `shobdo_voice` G2P recommended) |

### Actual Live 10-Mode & 5-Dialect Outputs + Honest Engineering Diagnosis (`live_showcase_v1.json`)

Every row below is an **unedited live 1-thread CPU Pure-INT8 ONNX output** from [`results/telemetry/live_showcase_v1.json`](../results/telemetry/live_showcase_v1.json) (`16/16` valid NFC probes, `66.5-186.1 ms`/probe; full 16-probe table in **[`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md#3-live-sense-v20-10-mode--5-dialect-actual-outputs-4813-mb-pure-int8)**):

| Probe / Mode | Exact Input | Actual Live Pure-INT8 Output (Unedited) | 1T Latency / Speed | Production Readiness & Honest Diagnosis |
| :--- | :--- | :--- | :---: | :--- |
| `<bn>` Banglish | `ami banglay gan gai, amar desh khub sundor` | আমি বাংলায় গান গাই, আমার দেশ খুব সুন্দর | `112.6 ms` (`88.8 tok/s`) | **Production-ready:** fluent Standard Bangla transliteration |
| `<mix>` Code-Mix | `ajke office e meeting ache, pdf ta email kore dio` | আজকে office-এ meeting আছে, pdf-টা email করে দাও। | `135.1 ms` (`148.1 tok/s`) | **Production-ready:** preserves English nouns with Bengali inflections |
| `<dialect>` Barishal | মুই আইজ বাজারে যামু না, মোর শরীরডা ভালো না। | `[Barishal]` আমি আজ বাজারে যাবো না, আমার শরীরটা ভালো না \| *EN tail loops* | `161.3 ms` (`186.0 tok/s`) | **Standard Bangla ready:** exact tag + fluent BN; trim EN tail |
| `<dialect>` Chittagong | আঁই আইজকা বাইত যাইয়ুম, আঁর কাম আছে। | `[Chittagong]` আমি আজকে বাড়ীতে যাবো, আমার কাজ আছে \| *short EN gloss* | `137.8 ms` (`159.7 tok/s`) | **Standard Bangla ready:** exact tag + fluent BN |
| `<dialect>` Mymensingh | আইজকা আমরার বাড়িত মেহমান আইবো, রান্দা শেষ অইছে নি? | `[Sylhet]` আজ আমাদের বাড়ীতে মেহমান আসবে, রান্না শেষ হয়েছে? \| *EN repeats* | `180.1 ms` (`166.5 tok/s`) | **Fluent BN normalization** (tag shifted to Sylhet on shared lexemes) |
| `<dialect>` Noakhali | আঁই হেতেরে কইছি আইজকা বাজারত যাইতে অইবো। | `[Noakhali]` আমি তাকে বলেছি আজ বাজারে যেতে হবে \| *EN tail loops* | `145.5 ms` (`130.5 tok/s`) | **Standard Bangla ready:** exact tag + fluent BN; trim EN tail |
| `<dialect>` Sylhet | আমি আইজ বারিত যাইমু, তুমার লগে মাত আছে। | `[Sylhet]` আমি আজ বাড়িতে যাবো, তোমার সাথে কথা আছে \| *noisy EN tail* | `151.9 ms` (`151.5 tok/s`) | **Standard Bangla ready:** exact tag + fluent BN |
| `<fix>` Repair | আজি বাকলাদেশের আাকাশ খুর সুনদর। | আজ বাংলাদেশের আকাশ খুব সুন্দর। | `70.6 ms` (`85.0 tok/s`) | **Production-ready** when gated by `CalibratedRepairGuard` |
| `<punct>` Punct | তুমি কেমন আছ আমি ভালো আছি তুমি কোথায় যাচ্ছ | তুমি কেমন আছ আমি ভালো আছি তুমি কোথায় যাচ্ছে। | `100.4 ms` (`109.6 tok/s`) | **Strong held-out (`2.32%` CER)** on `BanglaPRCorpus` |
| `<norm>` / `<g2p>` | `৳১,২৫,০০০.৫০ ... ০৭/১২/২০২৬` / বাংলাদেশের স্বাধীনতা | *Hallucinated Taka/date* / *Repeated phoneme loop* | `132.0` / `186.1 ms` | **Route to deterministic `shobdo_norm` (`615.8k chars/s`) & `Phonology v2.0`** |
| `<roman>` / `<en>` / `<register>` | আমি বাংলায় গান গাই। / বাংলা ভাষা আমাদের মাতৃভাষা। / আমি এখন বাড়ি যাচ্ছি। | আমি banaly gan গাই। / I am very very a lot / আমি a a a U a... | `66.5-95.7 ms` | **Starved under ~6k T4 R-Drop steps** (`EXP-SENSE-003` proved extended steps cut `<register>` by `-52.95 pp`) |

*Honest Engineering Takeaway:* Shipping the unedited live outputs makes deployment boundaries unambiguous: use shipped Sense v2.0 Pure-INT8 for **`<bn>`, `<mix>`, `<fix>` (guarded), `<punct>`, and 5-region Standard Bangla `<dialect>` normalization** (`4/5` exact region tags live, `86.00%` held-out record), and **always** keep `<norm>` and `<g2p>` on Shobdo's `<1 ms` deterministic `shobdo_norm` and `Phonology v2.0` front-ends. Full multi-mode convergence for `<en>`, `<roman>`, `<register>`, and `<dialect>` English gloss tails requires longer L4/A100 warm-started schedules.

---

## Evaluation & Looped Depth Interpretability

### 1. Sense v2.0 Held-Out Benchmarks & Quantization Audit (`results/telemetry/sense_v2.json`, Tesla T4)

| Held-Out Benchmark | Mode | Items | CER (↓) | WER (↓) | Exact (↑) | chrF++ (↑) | BLEU (↑) | Pure-INT8 ΔCER vs FP32 (`n=150`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vashantor 5-Region (Bangla) | `<dialect>` | 1,000 | **18.17%** | 31.14% | 14.80% | 70.00 | 46.75 | `+0.28 pp` (`16.00% -> 16.28%`) |
| Vashantor 5-Region (Bangla, Beam-4) | `<dialect>` | 500 | **17.35%** | **30.03%** | **15.80%** | **71.33** | **49.34** | Region ID: `84.80%` (Greedy `86.00%`) |
| Vashantor 5-Region (Banglish) | `<dialect>` | 1,000 | 20.06% | 34.07% | 12.90% | 67.13 | 42.77 | Region ID: **`86.00%`** |
| BanglaPR Punctuation Restoration | `<punct>` | 150 | **2.32%** | **9.05%** | **43.33%** | **92.61** | **79.99** | Verified Pure-INT8 |
| Noisy ASR / BanglaGEC Repair | `<fix>` | 700 | **5.52%** | **13.28%** | 32.43% | **89.47** | **75.98** | `+0.01 pp` (`5.15% -> 5.16%`) |
| BanglaTLit Official Test (Greedy / Beam-4) | `<bn>` | 800 / 250 | 16.41% / **15.10%** | 41.63% / 40.37% | 8.75% / 7.20% | 68.26 / **69.32** | 43.69 / 43.77 | `-0.16 pp` (`16.27% -> 16.11%`) |
| Code-Mixed BN+EN | `<mix>` | 700 | 17.09% | 35.23% | 20.57% | 69.96 | 45.21 | `-0.11 pp` (`15.61% -> 15.50%`) |
| Aksharantar Held-Out Words | `<bn>` | 600 | 33.24% | 87.49% | 9.67% | 33.43 | 1.03 | Word-level transliteration |

**Per-Region Vashantor Dialect Breakdown (`sense_v2.json` vs `v0.3.0` vs Published 247M BanglaT5 `~1 GB`):**

| Region | Sense v2.0 BN CER | Sense v2.0 BN Region ID | Loop-2 Head Acc | Sense v0.3.0 BN CER / BLEU / ID | Published 247M BanglaT5 (CER / WER / BLEU) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **Mymensingh** | **9.86%** | 91.0% | 90.64% | `10.60%` / `64.36` / `91.0%` | `8.2%` / `15.5%` / `69.1` |
| **Barishal** | **15.69%** | **94.0%** | **95.19%** | `15.99%` / `52.24` / `99.0%` | `15.0%` / `24.6%` / `53.5` |
| **Sylhet** | 19.21% | 66.0% | 65.24% | `18.69%` / `49.30` / `62.0%` | `17.2%` / `28.0%` / `51.1` |
| **Noakhali** | 22.63% | 87.5% | 86.36% | `21.22%` / `43.34` / `76.0%` | `18.6%` / `32.1%` / `47.4` |
| **Chittagong** | 23.35% | 91.5% | 91.20% | `22.27%` / `40.29` / `93.0%` | `20.4%` / `33.9%` / `44.0` |
| **Overall (`N=1,000`)** | **18.17%** | **86.00%** (`+1.80 pp` record) | **85.73%** | `17.76%` / `50.11` / `84.20%` | `~5.5x` params, `~20x` disk size |

### 2. Sense `v0.3.0` Strictly De-Leaked 4-Mode Benchmarks & Zero-Shot `Rambler-Bangla` (`web/assets/metrics.json`)

<p align="center">
  <img src="charts/vashantor_dialects.svg" alt="Shobdo Sense v0.3 vs 247M BanglaT5 on Vashantor 5-Region Dialects" width="48%" />
  <img src="charts/sense_loop_ablation.svg" alt="Looped Encoder Depth Scaling from 1 to 4 Loops" width="48%" />
</p>

| Held-Out Benchmark (`v0.3.0` De-Leaked) | Mode | Items | CER (↓) | WER (↓) | Exact (↑) | chrF++ (↑) | BLEU (↑) | Task-Specific Metric |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| BanglaTLit official test | `<bn>` | 400 | **7.37%** | **27.15%** | 22.00% | **83.65** | **65.93** | Sentence transliteration |
| Aksharantar held-out | `<bn>` | 300 | **14.38%** | **55.58%** | **38.33%** | **60.51** | 11.89 | Word/phrase transliteration |
| Code-Mixed BN+EN | `<mix>` | 350 | 8.26% | 18.18% | 55.14% | 85.80 | 71.45 | EN preserved: **90.95%** |
| Noisy ASR / Spelling Repair | `<fix>` | 350 | **1.28%** | **4.52%** | 67.14% | **96.48** | **92.00%** | CER `2.34% -> 1.28%`; WER `12.13% -> 4.52%` |
| Vashantor 5-Region (Bangla) | `<dialect>` | 500 | **17.76%** | **29.34%** | 15.80% | **71.34** | **50.11** | Region ID: **84.20%**; EN chrF++: `35.98` |
| Vashantor 5-Region (Banglish) | `<dialect>` | 500 | **18.45%** | 31.84% | 13.20% | 69.91 | 46.69 | Region ID: **84.60%**; EN chrF++: `34.99` |

**Zero-Shot Out-of-Domain Transfer (`Rambler-Bangla`, `158` unseen real dictation utterances, `353` blocklist hashes protected):**
- Raw Dictation Input: **`15.98%` WER**, **`4.00%` CER**.
- Shobdo Sense `v0.3.0` (`47.37 MB` INT8 Beam-4): **`9.66%` WER** (`-6.32 pp`), **`2.91%` CER** (`-1.09 pp`), `51.90%` exact, `92.89` chrF++ (Greedy: `9.83%` WER, `2.97%` CER).

### 3. Four-Loop Depth Emergence & Linear CKA (`sense_v2.json`)

| Recurrent Loops | Effective Encoder Layers | BanglaTLit CER (↓) | BanglaTLit chrF++ (↑) | Vashantor CER (↓) | Vashantor BLEU (↑) | Transition Linear CKA |
| :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `1` | `6` | 155.77% | 20.37 | 53.36% | 6.32 | -- |
| `2` | `12` | 64.26% | 43.43 | 47.26% | 13.65 | `1->2: 0.9794` |
| `3` | `18` | 20.37% | 65.77 | 22.30% | 41.37 | **`2->3: 0.9444`** (sharpest shift) |
| `4` | `24` | **16.03%** | **68.51** | **18.60%** | **47.61** | `3->4: 0.9733` |

- **PyTorch FP32 == ONNX Pure-INT8 Parity (`sense_v2.json`):** 100% bit-exact match across all 4 control probes (`<bn>` `75.1 ms`, `<mix>` `116.8 ms`, `<dialect>` `109.9 ms`, `<fix>` `86.0 ms` at `90.2 tok/s` on 1 CPU thread).

### 4. Deep Cross-Attention Geometry (`EXP-INTERP-001`) & `CalibratedRepairGuard` (`EXP-CHAIN-001`)

<p align="center">
  <img src="charts/v2_cka_and_scaling.svg" alt="EXP-INTERP-001 Sense 8x8 Cross-Attention CKA, Key vs Value Participation Ratio Divergence, and 7-Model Weight Dynamic Range" width="100%" />
</p>

- **8x8 Decoder Cross-Attention CKA & Participation Ratio Divergence (`results/telemetry/interp_deep_v1.json`, `N=239` live probes):** Across the 8 Flan-T5 decoder layers, Cross-Attention Keys exhibit their sharpest CKA shift at **`L0 -> L1` (`0.921`, `L0 -> L7 = 0.749`)** and **compress in Participation Ratio by `2.29x` (`18.89 -> 8.23`)** to sharpen source-character focus. Conversely, Cross-Attention Values exhibit their sharpest shift deeper at **`L4 -> L5` (`0.909`, `L0 -> L7 = 0.738`)** and **expand in Participation Ratio by `3.13x` (`9.29 -> 29.11`)** to project rich Bangla morphology and target tokens.
- **Weight Spectrum & Edge Thread Scaling (`EXP-INTERP-001`):** Both shards stay well-conditioned for Pure-INT8 quantization (`sense_v2_encoder`: max dynamic range `51.7 dB`, mean Roy-Vetterli effective rank `87.9%`; `sense_v2_decoder`: max `61.9 dB`, effective rank `82.6%`). Multi-thread CPU scaling confirms **`1T` is optimal** (`116.19 ms` 1T vs `193.44 ms` 2T `0.60x` / `30.0%` eff vs `602.59 ms` 4T `0.19x`).

<p align="center">
  <img src="charts/v2_calibration_heatmap.svg" alt="EXP-CHAIN-001 35-Cell Cross-Modal Confidence Threshold and Edit-Budget Calibration Heatmaps" width="100%" />
</p>

- **`CalibratedRepairGuard` (`tau = 0.60, rho = 0.08`, [`results/telemetry/chain_calibration_v1.json`](../results/telemetry/chain_calibration_v1.json)):** Sweeping `35` `(tau, rho)` pairs across `4` live cross-modal splits (`140` grid cells, `700` items, `1,000`-resample paired bootstrap) proves `CalibratedRepairGuard(tau=0.60, rho=0.08)` eliminates unconditional `<fix>` over-editing on every split with **`p = 0.001`** (`-4.79 pp` on Ear `SUBAK.KO` at `1.84x` speedup, `-1.83 pp` on Ear `FLEURS-bn` at `1.26x`, `-4.07 pp` on Read Printed at `5.24x` / `99.5%` bypass, `-5.05 pp` on Read Synthetic at `6.62x` / `100.0%` bypass). In [`eval/redteam_suite.py`](../eval/redteam_suite.py), `CalibratedRepairGuard` passes **`15/15`** adversarial loop, matra/virama spam, Latin/Arabic/Devanagari injection, and leaked `<fix>`/`[Barishal]` tag defenses while cleanly accepting legitimate 2x Bengali reduplication (`ধীরে ধীরে`, `বড় বড়`, `আস্তে আস্তে`).

<p align="center">
  <img src="charts/sense_convergence.svg" alt="Shobdo Sense Convergence Trajectory with R-Drop and SWA" width="90%" />
</p>

---

## Training Data & Clean-Room Provenance

All datasets strictly isolate official train/val/test splits and enforce `assert_no_split_overlap` + salted SHA-256 `eval/frozen_blocklist.json` scrubbing (`353` unique `Rambler-Bangla` dictation strings protected).

| Dataset / Source | License | Modes Served | Sense v2.0 Volume & Anti-Leakage Hygiene |
| :--- | :---: | :---: | :--- |
| `aplycaebous/BanglaTLit` | `MIT` | `<bn>`, `<mix>`, `<roman>` | Sentence-level Banglish -> Bangla (`3,955` cross-split dups scrubbed in v0.3; global scrub in v2.0) |
| `zmsali/bangla-dialect-normalization` (`Vashantor`) | `Apache-2.0` | `<dialect>` | 5 Bangladeshi regions in both Bengali script & Banglish |
| `ai4bharat/Aksharantar` (Bengali, clean-filtered) | `CC-BY-4.0` | `<bn>` | Word/phrase pairs (non-permissive sub-sources excluded) |
| `aplycaebous/BnSentMix` + Flan-T5 English seed | `Apache-2.0` | `<mix>` | Natural + template BN+EN code-mixed pairs (`-এ`, `-এর`, `-টা`, `-গুলো` inflections) |
| `nahid-hub/BanglaGEC` + `SPRINGLab/IndicTTS_Bengali` | `CC-BY-4.0` | `<fix>`, `<norm>`, `<g2p>` | `90,000` BanglaGEC train + `12,432` real BanglaASR pairs + `14,808` OCR-fix pairs |
| `mehedihasanbijoy/BanglaPRCorpus` | `MIT` | `<punct>` | `80,000` train / `500` val / `600` test punctuation restoration pairs |
| **Total Sense v2.0 Clean Corpus** | **All Permissive** | **All 10 Modes** | **`612,000` train / `9,442` val / `12,951` test** (`7,190` exact + `259` MinHash near-dups dropped -> **`0` leakage violations**) |

---

## Failure Modes, AutoResearch Trajectory & Known Limits

| Exp ID | Track | GPU / Budget | Primary Metric (`Vashantor CER ↓`) | ONNX MB | Decision | Honest Finding & Lesson |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `EXP-SENSE-000` | `sense` | NVIDIA L4 (`5,400 s`) | `10.67%` (pre-v0.3) / `17.76%` (v0.3 de-leaked) | `38.68 / 47.37 MB` | `BASELINE` | 4-mode looped INT8 baseline (`84.2%` region ID, `7.37%` de-leaked BanglaTLit, `9.66%` Rambler WER). |
| `EXP-SENSE-001` | `sense` | Tesla T4 (`12,726.9 s`) | **`18.17%`** (Beam-4 `17.35%`) | **`48.13 MB`** | **`KEEP` (v2.0 Shipped)** | Unified 10-mode `6x4` Pure-INT8 (`90.2 tok/s`, **`86.00%`** region ID record, `2.32%` `<punct>`, `5.52%` `<fix>`). Under T4 R-Drop 2x overhead, ~6k steps left CER headroom on low-data new modes (`<norm>`, `<register>`, `<roman>`, `<en>`). |
| `EXP-SENSE-003` | `sense` | Tesla T4 (`14,070.9 s`) | `21.67%` (Beam-4 `19.98%`) | `48.13 MB` | **`DISCARD`** | Cold-start 150m T4 run (`6,517` S1 `rdrop=0` + `1,761` S2 `rdrop=0.25` polish, `629.8k` rows, `8,980` real `EarONNX` `<fix>` pairs) slashed `<register>` CER by **`-52.95 pp`** (`64.29% -> 11.34%`) and improved BanglaTLit Beam-4 (`15.10% -> 14.68%`), but heavy synthetic polish upsampling regressed Vashantor CER (`18.17% -> 21.67%`); `EXP-SENSE-001` frontier preserved. |
| `EXP-SENSE-005` | `sense` | Tesla T4 (`11,528.4 s`) | `21.80%` (Beam-4 `19.31%`) | `48.13 MB` | **`DISCARD`** | T4 fallback (`4,001/12,000` S1 steps + `~1,600` S2 real-dominant polish, `0` leakage, `-0.21 pp` INT8 drift): Vashantor Validation Guard cut val CER `25.40% -> 22.96%` and `<register>` plunged to `16.58%` CER (`52.73` BLEU), but step-starved T4 cold-start trailed `EXP-SENSE-001`; motivated full L4 run. |
| `EXP-SENSE-006` | `sense` | NVIDIA L4 (`14,025.7 s`) | `19.75%` (Beam-4 `19.43%`) | `48.13 MB` | **`DISCARD`** | Full L4 10-mode preservation run (`stage1_rdrop=0.0` `2.1x` throughput + balanced Stage-2 aux buckets + `2,500` real Ear v1.3 `<fix>` pairs + Val Guard `23.54% -> 22.58%`, `0` leakage, `48.13 MB` Pure-INT8) set **9 all-time records**: Loop-2 Region ID **`87.12%`** (`Barishal 97.59%`, `Chittagong 94.40%`, `Mymensingh 95.45%`, `Sylhet 68.18%`), `<g2p>` **`5.44%`** (`-112.45 pp`), `<register>` **`7.00%`** (`75.47` BLEU, `-57.29 pp`), `<roman>` **`20.35%`** (`-50.64 pp`), `<punct>` **`1.72%`**, `asr_fix` **`4.70%`**, `code_mix` **`13.46%`** (`81.31%` En-Pres), `BanglaTLit` **`14.85%`**, and `Aksharantar` **`22.43%`**, plus Vashantor BLEU `47.26` (`+0.51`) & English gloss chrF++ `32.81` (`+11.67` vs `21.14`) - yet strict primary Karpathy gate (`19.75% > 18.17%` Vashantor greedy CER) marks **`DISCARD`** to preserve shipped `EXP-SENSE-001` without cherry-picking. |

> **Karpathy Gate & Multi-Task Pareto Discipline (`EXP-SENSE-006`):** Under Shobdo's fixed primary-metric promotion contract (`autoresearch/program.md`), `EXP-SENSE-006` is retained as a verified `DISCARD` in [`autoresearch/results.tsv`](../autoresearch/results.tsv) (telemetry archived in [`results/telemetry/ar_sense_006/sense_v2.json`](../results/telemetry/ar_sense_006/sense_v2.json)) because its primary Vashantor greedy CER (`19.75%`) regressed `+1.58 pp` over shipped `EXP-SENSE-001` (`18.17%`), even though it dominated across 9 other modes. See the full multi-task Pareto breakdown in [`docs/charts/v2_pareto_and_multimodal_frontier.svg`](charts/v2_pareto_and_multimodal_frontier.svg).

**Known Operational Limits:**
1. **Cross-Modal `<fix>` Domain Mismatch & Calibration Guard (`EXP-CHAIN-001` & Wave C):** Applying Wave B Sense `<fix>` unconditionally to live `EarONNX` (`subakko_bd_test`: `15.71% -> 20.57%` CER) or low-confidence `ReadONNX` (`printed_multifont`: `2.16% -> 3.03%` CER at `92.0%` bypass) adds over-edit noise because Wave B `<fix>` was trained on BanglaASR + synthetic errors rather than live `Ear`/`Read` distributions. Always wrap cross-modal `<fix>` calls with **`CalibratedRepairGuard` (`tau = 0.60, rho = 0.08`)**, which recovers `-4.79 pp` (`SUBAK.KO`), `-1.83 pp` (`FLEURS-bn`), `-4.07 pp` (`printed_multifont`), and `-5.05 pp` (`bengali_ocr_synthetic_test`) at `p = 0.001` while rejecting repetition loops and script leaks.
2. **Regional Dialect Skew:** Sylhet region ID (`66.0%` BN / `67.0%` BL) trails Barishal (`94.0%`) and Mymensingh (`91.0%`), and Chittagong (`23.35%` CER) remains lexically furthest from Standard Bangla. Unseen dialects (e.g., Rangpur, Khulna) map onto the nearest of the 5 trained regions.
3. **Under-Trained Auxiliary Modes & Sequence Bound:** In shipped `EXP-SENSE-001`, `<roman>`, `<en>`, `<register>`, and `<g2p>` remained compute-starved under T4 R-Drop budgets (`EXP-SENSE-006` on L4 proved full 10-mode convergence to `<g2p> 5.44%`, `<register> 7.00%`, and `<roman> 20.35%` inside `48.13 MB`; warm-starting v1.1 from `EXP-SENSE-001` with strong Vashantor anchor weight targets beating `18.17%` while keeping all 9 mode wins). Single-pass inputs > `384` chars must use `SenseONNX.run_stream()`.

---

## Edge Deployment Snippets (Python, Browser JS/WASM, Android Kotlin)

### Python (`shobdo` SDK & CLI)
```python
from shobdo import SenseONNX

sense = SenseONNX("web/models", threads=1)
print(sense.run("kal amar office e meeting ache", mode="<mix>", beam_size=4))
print(sense.run("তোর নাম কিতা?", mode="<dialect>", beam_size=4))
print(sense.run("আমি কাল ঢাকা যাব তুমি কি যাবে", mode="<punct>"))
```
```bash
# Verify both <30 MB Sense shards (SHA-256, 0 ConvInteger), tokenizer/meta sidecars & CalibratedRepairGuard
shobdo doctor
shobdo-sense "afne kila asoin?" --mode "<dialect>"
```

*Full 16-probe unedited live showcase: [`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md) | Research Atlas: [`docs/RESEARCH_ATLAS.md`](RESEARCH_ATLAS.md).*

### Browser WebAssembly (`onnxruntime-web`)
```javascript
import { ShobdoSenseEngine } from "./web/src/onnx_sense.js";

const sense = new ShobdoSenseEngine("./web/models");
const res = await sense.run("kal amar office e meeting ache", "<mix>", {
  beamSize: 4,
  mixBias: 1.5,
});
console.log(res.text);
```

### Android / Kotlin (`onnxruntime-android`)
```kotlin
import dev.shobdo.SenseEngine
import dev.shobdo.SenseFrontend
import java.io.File

SenseEngine(
    encoderFile = File(modelsDir, "shobdo-sense-encoder-int8.onnx"),
    decoderFile = File(modelsDir, "shobdo-sense-decoder-int8.onnx"),
    pieces = tokenizerPieces,
    threads = 2,
).use { engine ->
    val (srcIds, srcFeats) = SenseFrontend.encode("ami banglay gan gai", "<bn>")
    val (_, outputText) = engine.decodeGreedy(srcIds, srcFeats, maxNewTokens = 128)
}
```

---

## Ethical & Dialectal Considerations

- **Preserving Regional Dignity:** `<dialect>` normalizes regional Bangladeshi varieties into Standard Bangla for cross-regional comprehension and TTS accessibility without framing regional varieties as "incorrect" language. Output explicitly tags `[Region]` so downstream apps can preserve speaker heritage.
- **No Unreviewed High-Stakes Edits:** Automated `<fix>` repair can occasionally alter proper nouns or rare homophones (e.g., `দেরি -> দেড়ি`); medical, legal, or financial transcription workflows require human verification.
- **Zero-Telemetry Privacy:** Running the full 48.13 MB split bundle on-device guarantees private messages, IME keystrokes, and voice dictations never leave the user's browser or phone.

---

## Artifact Manifest & SHA-256 Verification (`v1.0.0` Sense v2.3 Pure-INT8, `EXP-SENSE-008`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-sense-encoder-int8.onnx` | `21,179,183` B (`21.18 MB`) | `24667a2ef795c3f38a369c7f21d9c2bac2604b68dc628ed4bb1c49bbc85c1d80` |
| `shobdo-sense-decoder-int8.onnx` | `26,972,332` B (`26.97 MB`) | `18b816c8cab1d72fa61102a600eeb3f097b899ebf4e5e9476bad9bb9baab38cc` |
| `shobdo-sense-tokenizer.json` | `313,179` B (`0.31 MB`) | `968e2e0d562df433e5aa50b99069aa6de8ff3f3a888a7e19b9ad86e5cb4b0d10` |
| `shobdo-sense-meta.json` | `4,719` B | `808d54eb23f0d7a002923706348d24f747f18166ff296dc6867898d16ff264c6` |

*Previous `EXP-SENSE-001` `v2.0` (`48.13 MB`: `21.16` + `26.97 MB`, `86.00%` ID, `18.17%` Vashantor CER) and `v0.3.0` (`47.37 MB`: `20.43` + `26.94 MB`) baselines are superseded on `vashantor_dialect_bn` (`17.78%` / `17.47%` Beam-4 CER, `86.10%` / `88.0%` Region ID, `86.64%` Loop-2), `banglatlit_bn` (`14.60%` / `13.41%` Beam-4), `code_mix` (`13.14%`), `asr_fix` (`5.44%`), `<punct>` (`2.06%`), `<register>` (`9.88%`), `<g2p>` (`28.04%`), and `<roman>` (`23.48%`).*

*Legacy `v0.3.0` 4-mode archive (`47.37 MB`): `shobdo-sense-encoder-int8.onnx` (`20.43 MB`, `92584559...640ab`), `shobdo-sense-decoder-int8.onnx` (`26.94 MB`, `ea90edc5...1470f`), `shobdo-sense-tokenizer.json` (`0.31 MB`, `4a638f3e...d08`), `shobdo-sense-meta.json` (`d88e6af3...056`).*

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Upstream Credits ([`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)):** `google/flan-t5-small` (Apache-2.0), `77ethers/alpa-sense` (Apache-2.0), `aplycaebous/BanglaTLit` (MIT), `zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0), `ai4bharat/Aksharantar` (CC-BY-4.0), `aplycaebous/BnSentMix` (Apache-2.0), `nahid-hub/BanglaGEC` (CC-BY-4.0), `mehedihasanbijoy/BanglaPRCorpus` (MIT), and `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0).
