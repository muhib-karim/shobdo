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
- looped-transformer
- onnx
- int8
- webassembly
- edge-ai
datasets:
- aplycaebous/BanglaTLit
- zmsali/bangla-dialect-normalization
- ai4bharat/Aksharantar
base_model:
- google/flan-t5-small
metrics:
- cer
- wer
- chrf
- bleu
---

# Model Card for Shobdo Sense

Shobdo Sense is a compact, single-bundle multi-task neural text model for **Bengali & Banglish script intelligence** engineered to run 100% locally on CPU, browser WebAssembly (`onnxruntime-web`), and Android (`onnxruntime-android`). A single split INT8 ONNX bundle (`<30 MB` per file) handles four distinct tasks controlled by an explicit leading mode tag: `<bn>`, `<mix>`, `<dialect>`, and `<fix>`.

Every reported benchmark metric below matches committed telemetry verbatim ([`web/assets/metrics.json`](../web/assets/metrics.json)).

## Model Details

### Model Description & Architecture Variants

| Property | Shobdo Sense `v0.1.0` (`3x4` Looped) | Shobdo Sense `v0.3.0` (`5x4` Looped, Shipped ONNX) |
| :--- | :--- | :--- |
| **Status** | Previous release (`v0.1.0`, 32k steps + 3-pt SWA) | Released & verified (`v0.3.0`, 19.2k total steps on strictly de-leaked corpus + 50/50 SWA + dynamic-batch ONNX Beam-4) |
| **Total Parameters** | **37,358,080** (`37.36M`) | **45,230,592** (`45.23M`) |
| **Looped Encoder** | `3` physical blocks x `4` loops = **12 effective layers** (`d_model=512`, `heads=8`, `enc_d_ff=1536`, `conv_kernel=5`, `7,985,152` params) | `5` physical blocks x `4` loops = **20 effective layers** (`d_model=512`, `heads=8`, `enc_d_ff=2048`, `conv_kernel=5`, `15,857,664` params) |
| **Decoder** | 8-layer KV-cached `google/flan-t5-small` (`dec_n_heads=6`, `dec_d_kv=64`, `dec_d_ff=1024`, GeGLU FFN, RoPE, `29,372,928` params) | Same 8-layer KV-cached Flan-T5-small decoder (`29,372,928` params), exported with dynamic batch axis `{0: "beam"}` |
| **Source Front-End** | 187 canonical chars + 20-dim articulatory/script features (`max_src_len=256`) | Same 187-char + 20-dim articulatory front-end (`max_src_len=256`) |
| **Target Tokenizer** | 8,192-token bilingual Bangla+English SentencePiece Unigram (`normalization_rule_name="identity"`) | Same 8,192-token identity-normalized SentencePiece Unigram |
| **On-Disk INT8 ONNX** | `39.01 MB` (`12.16 MB` encoder + `26.85 MB` decoder) | **47.37 MB total** (`20.43 MB` encoder + `26.94 MB` decoder; each `<30 MB`) |
| **1-Thread CPU Speed** | `132.3 tok/s` | **87.4 tok/s** (`73.0-100.4 ms` per probe utterance) |
| **Regularization & Decode** | Label smoothing `0.05`, 3-point SWA, greedy | R-Drop KL (`0.4 -> 0.2`), dialect segment weighting (`4.0` region / `2.0` std / `0.8` gloss), 50/50 SWA, native ONNX batched Beam-4 + `<mix>` Latin logit bias (`+1.5`) + NFC nukta decode |
| **License** | Apache-2.0 | Apache-2.0 |

- **Developed by:** Muhib Karim (`muhib-karim`)
- **Warm-start base:** 8-layer decoder initialized from `google/flan-t5-small` (Apache-2.0) with **`2,114` matched target vocabulary embeddings** rescaled by `(1 / sqrt(d_model)) / std` to preserve cosine geometry while preventing tied `lm_head` logit explosion.
- **Architectural inspiration:** Looped character-articulatory encoder + precomputed cross-attention K/V design inspired by `77ethers/alpa-sense` (Apache-2.0), redesigned for bilingual Bengali + Latin code-mixed text and Bangladeshi regional dialects.
- **Frontend parity:** `shobdo_sense/frontend.py` and `web/src/sense_frontend.js` are verified 100% bit-for-bit identical in CI (`scripts/verify_js_parity.py`; fingerprint `5019973461fce8a224a45f4dd08b27bee636f3b1ce80202690de799ea21157d8`).

### Artifact Manifest & SHA-256 Verification (`v1.0.0` Sense v2.0 Pure-INT8, Shipped in `web/models/`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-sense-encoder-int8.onnx` | `21,157,960` B (`21.16 MB`) | `50a59fad971c9550c1cf7146dc32755a5bccb149416423161f85f98425a4858e` |
| `shobdo-sense-decoder-int8.onnx` | `26,973,260` B (`26.97 MB`) | `5967d669c41f941aef7eb874ee1397c67a7ecc0b83686743a55b3179f7a1b3a3` |
| `shobdo-sense-tokenizer.json` | `318,266` B (`0.32 MB`) | `adf28a4352b15cbd2a311264a8fad0f7a4f4be3a985ea1e9836e6228c84fa4fe` |
| `shobdo-sense-meta.json` | `4,610` B | `aa4b4bde50ffe3b8449df5da2742ff243c7913d3ae3e35f3750c38d5012b53fa` |

### Previous Artifact Manifest (`v0.3.0` 4-Mode Archive)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-sense-encoder-int8.onnx` | `20,430,574` B (`20.43 MB`) | `925845597ce957fc624a1c3a87f6e5a7d69f2dc84431c9809a8a43c0d76640ab` |
| `shobdo-sense-decoder-int8.onnx` | `26,942,646` B (`26.94 MB`) | `ea90edc59ebff74d902d318832247bb5cf325338cf0c5b959cc44be7e0b1470f` |
| `shobdo-sense-tokenizer.json` | `310,395` B (`0.31 MB`) | `4a638f3efcc81f64f19142d0c263c4cdb9a0559fb2d0517076185af0bdc08d08` |
| `shobdo-sense-meta.json` | `4,311` B | `d88e6af33baa4ff037ffcbb6971f75eacb63a2ee247fb194a32e8d4e0e1d5056` |

### Split INT8 Quantization & Tied `tgt_emb` Gather Trick (`<30 MB`/file)

Exporting a `45.23M`-parameter `5x4` looped seq2seq model (`37.36M` in `v0.1.0`) under `<30 MB`/file for zero-server GitHub Pages hosting and Android mobile bundles requires three graph-level optimizations implemented in `shobdo_sense/train.py`:

1. **Precomputed Cross-Attention Split:** `EncoderOnnxWrapper` executes the looped encoder and projects all 16 decoder cross-attention K/V tensors once per utterance (`shobdo-sense-encoder-int8.onnx`, `20.43 MB` in `v0.3.0`; `12.16 MB` in `v0.1.0`). `_canonicalize_onnx_weights` strips PyTorch `Identity` wrappers around looped layers and SHA-256 deduplicates shared initializers.
2. **Dynamic Per-Channel `QUInt8` Quantization + Dynamic Beam Batch Axis:** Both encoder and decoder `MatMul` operators are dynamically quantized (`QuantType.QUInt8`, `per_channel=True`), and `DecoderStepOnnxWrapper` exports with dynamic batch axis `{0: "beam"}` (`dummy_b=2`) so both greedy (`B=1`) and native batched Beam-4 (`B=4`) execute inside ONNX Runtime CPU and WASM.
3. **Tied `tgt_emb` Gather Rewrite (`_tie_decoder_embedding_int8`):** Standard ONNX dynamic quantization quantizes `lm_head` (`MatMulInteger`) while leaving the tied input embedding `model.tgt_emb.weight` (`8192 x 512`) as an unquantized `16.8 MB` FP32 duplicate. Shobdo rewrites the decoder's `Gather` node to index directly into `lm_head`'s quantized INT8 weight (`Gather(axis=1) -> Transpose -> Cast -> Sub(zp) -> Mul(scale)`), deleting `model.tgt_emb.weight` and keeping the complete `45.23M` `v0.3.0` INT8 bundle at **`47.37 MB`** (`20.43 MB` + `26.94 MB`, both strictly `<30 MB`).

### Shobdo Sense v2.0 Full 10-Mode Release Telemetry (`results/telemetry/sense_v2.json`)

Shobdo Sense v2.0 upgrades the shipped `5x4` 4-mode `v0.3.0` model into a unified **10-mode** (`6x4 = 24` effective encoder layers) looped articulatory seq2seq architecture without breaking backward compatibility:

- **10 Unified Control Modes & 197-Symbol Append-Only Vocabulary:** Preserves `<bn>`, `<mix>`, `<dialect>`, and `<fix>`, and appends `<roman>`, `<norm>`, `<g2p>`, `<en>`, `<register>`, and `<punct>` (frontend fingerprint `c843a5953d5b3412dffaad48d1b9d1768d746d20c32990e9260937a6fc628246`).
- **Loop-2 Regional Dialect Peak & Matryoshka Early Exit:** Attaches a dedicated 5-region classification head to mean-pooled intermediate Loop-2 encoder representations fused with the final loop (Class-Balanced Focal Loss), alongside a `halt_head` for adaptive early exit on clean `<fix>` inputs.
- **Unbounded Streaming Inference:** Pairs native batched ONNX Beam-4 with a word-level Myers overlapping stream stitcher (`shobdo_sense/streaming.py`) lifting the 256-character single-pass ceiling (`max_src_len = 384`).

| Sense v2 Property / Metric | Trained Wave B Full 10-Mode Telemetry (`Tesla T4`, `12,726.9 s`, `sense_v2.json`) | Notes & Honest Audit vs `v0.3.0` (`36k` L4) |
| :--- | :--- | :--- |
| **Parameters & Corpus** | **`45,257,734`** (`45.26M`, `6x4` Looped Encoder + Loop-2 Region Head + 8L Flan-T5 Decoder); **`612,000`** train / `9,442` val / `12,951` test rows | Anti-leakage scrubbed `7,190` exact + `259` MinHash near-dups (**`0` leakage violations**) |
| **Pure-INT8 Split Size & 1T CPU Speed** | **`21.16 MB`** enc + **`26.97 MB`** dec = **`48.13 MB`** (`bundle_gate.ok = true`, `<30 MB`/shard, `0 ConvInteger`), **`90.2 tok/s`** 1T CPU | 100% bit-exact `PyTorch == ONNX INT8` parity across `<bn>/<mix>/<dialect>/<fix>` probes (`75.1–116.8 ms`) |
| **5-Region Dialect ID Accuracy** | **`86.00%`** on `Vashantor` (`N=1,000`, **`+1.80 pp`** new record vs v0.3 `84.20%`!): Barishal `94.0%`, Chittagong `91.5%`, Mymensingh `91.0%`, Noakhali `87.5%`, Sylhet `66.0%`; Loop-2 head **`85.73%`** (Barishal `95.19%`) | Beam-4 Vashantor `17.35%` CER / `71.33` chrF++ / `49.34` BLEU |
| **`<punct>` & `<fix>` Held-Out Accuracy** | **`<punct>` (`BanglaPR`, `N=150`): `2.32%` CER**, `92.61` chrF++, `79.99` BLEU, `43.33%` exact · **`<fix>` (`N=700`): `5.52%` CER**, `89.47` chrF++, `75.98` BLEU | Pure-INT8 quantization delta vs FP32: `banglatlit -0.16 pp`, `code_mix -0.11 pp`, `asr_fix +0.01 pp`, `vashantor +0.28 pp` |
| **4-Loop Depth Emergence & Linear CKA** | Loop 1->2->3->4 `BanglaTLit` CER: `155.77% -> 64.26% -> 20.37% -> 16.03%`; Linear CKA `1->2: 0.9794`, `2->3: 0.9444`, `3->4: 0.9733` | Sharpest semantic representation shift occurs at Loop 2->3 directly after the Loop-2 dialect peak |
| **Honest T4 Compute-Budget Limitation (`EXP-SENSE-002` Target)** | `BanglaTLit` `16.41%` CER (Beam-4 `15.10%`), `Vashantor` `18.17%` CER, `<norm>` `27.52%`, `<register>` `64.29%` (`N=12`), `<roman>` `70.99%`, `<en>` `70.67%` | Under T4 R-Drop 2x overhead, Wave B completed ~6k steps across 10 modes (vs 36k L4 steps for 4-mode v0.3 `3.99%`/`10.67%`); motivates `EXP-SENSE-002` (`autoresearch_sense_v21.py`: 4,000+ `<register>` pairs, real `EarONNX` `<fix>` mining, Sylhet/Noakhali boost, higher throughput) |

---

## Four Explicit Control Modes (v0.3.0 Shipped)

| Mode Tag | Task | Input Example | Output Example |
| :---: | :--- | :--- | :--- |
| `<bn>` | Banglish -> Standard Bangla | `ami banglay gan gai` | `আমি বাংলায় গান গাই` |
| `<mix>` | Code-Mixed BN+EN Preservation | `kal amar office e meeting ache` | `কাল আমার office-এ meeting আছে।` |
| `<dialect>` | 5 Bangladeshi Regional Dialects -> Region + Std Bangla + EN Gloss | `তোর নাম কিতা?` | `[Sylhet] তোর নাম কি? \| What is your name?` |
| `<fix>` | Noisy ASR / Dictation / Spelling Repair | `আমি আজ সকালে বারি যাব।` | `আমি আজ সকালে বাড়ি যাব।` |

**Nukta Canonicalization:** Both the encoder front-end (`normalize_input`) and SentencePiece training (`normalization_rule_name="identity"`) preserve composed single-codepoint Bengali nukta letters (`ড়` U+09DC, `ঢ়` U+09DD, `য়` U+09DF) rather than decomposing them under NFKC.

---

## Uses

### Direct Use

- **On-device Banglish IME & code-mixed keyboards** (browsers, desktop Python, and Android via `scripts/export_rambler_bundle.py`).
- **Post-ASR Bengali dictation cleanup (`<fix>`)** for offline voice-typing apps such as `Rambler-Bangla`.
- **Bangladeshi regional dialect normalization & English glossing (`<dialect>`)** across Chittagong, Noakhali, Sylhet, Barishal, and Mymensingh inputs (either Bengali script or Romanized Banglish).
- **Front-end normalization before Shobdo Voice TTS** to speak Banglish or regional text locally.

### Out-of-Scope Use

- **Open-domain translation or long single-pass editing:** Single-pass input length is bounded at `max_src_len=384` characters in Sense v2.0 (`256` in v0.3.0) and `max_tgt_len=384` subword tokens; use `SenseONNX.run_stream()` for longer documents.
- **Unseen dialect regions:** `<dialect>` is trained specifically on Vashantor's 5 Bangladeshi regions and will map outside dialects (e.g., Rangpur, Khulna, Kolkata colloquial) onto the closest of those 5 tags.
- **Safety-critical medical/legal transcription without human review:** Automated repair (`<fix>`) can occasionally substitute an unintended near-homophone on out-of-domain nouns.

---

## Training Data & Procedure

### Split-Isolated Multi-Task Corpus (`shobdo_sense/data_builder.py`)

All upstream sources keep their official train/validation/test boundaries strictly isolated and verified by `assert_no_split_overlap` (`v0.3.0` scrubbed `4,245` upstream cross-split duplicate rows: `3,955` in BanglaTLit, `239` in Aksharantar, `5` in Vashantor, and `46` in `fix_clean`):

1. **`aplycaebous/BanglaTLit` (MIT):** Sentence-level Romanized Banglish -> Bangla pairs (`<bn>`).
2. **`zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0):** 5-region Bangladeshi dialect -> `[Region] Standard Bangla | English` pairs in both Bengali script and Banglish (`<dialect>`), upsampled in train only to balance against Banglish volume.
3. **`ai4bharat/Aksharantar` Bengali (CC-BY-4.0):** Human-verified word pairs and short split-isolated multi-word phrases (`<bn>`).
4. **Code-Mixed BN+EN (`<mix>`):** Templates and inline injections pairing BanglaTLit sentences with a deterministically cached 80/10/10 word-split English vocabulary derived from `google/flan-t5-small` (Apache-2.0) filtered against a frequent-Banglish blocklist so English tokens stay preserved in Latin script with Bengali inflections (`-এ`, `-এর`, `-টা`, `-গুলো`).
5. **Noisy ASR/Dictation Repair (`<fix>`):** Split-isolated clean Bangla and BN+EN sentences (plus optional train-only `SPRINGLab/IndicTTS_Bengali` CC-BY-4.0 formal sentences) corrupted via realistic homophone/orthographic confusions (`ড়/র`, `স/শ/ষ`, `ণ/ন`, `ী/ি`, `ূ/ু`, dropped `ঁ`, split suffixes like `কাল কে`, dropped trailing `।`), paired with `45%` clean identity-preservation rows in `v0.3.0` so clean dictation remains untouched.

### Training Recipe (`v0.3.0` Shipped Run)

- **Steps & Soup:** `18,000` base R-Drop steps (`batch_size=64` effective, `alpha=0.4`) on `5x4` (`45.23M`) + gentle `1,200`-step polish (`lr=8e-5 -> 1e-5`, R-Drop `0.2`, `[Region]=4.0`, `std_bn=2.0`, `gloss=0.8`) on the strictly de-leaked `v0.3` corpus, blended via 50/50 SWA weight soup (`soup_50_50`); best de-leaked validation NLL **`1.4899`** (`19,200` total steps).
- **Optimizer & Precision:** AdamW (`betas=(0.9, 0.98)`, `weight_decay=0.01`, encoder LR `1.0x`, warm-started decoder LR `0.65x`, cosine decay, grad clip `1.0`, label smoothing `0.05`, `LengthBucketBatchSampler`), with hardware `bf16` on `sm_80+` GPUs (or FP16 + GradScaler with FP32 GeGLU guard on `sm_75`), plus native ONNX batched Beam-4 (`length_penalty=1.0`), `<mix>` source-anchored Latin logit bias (`+1.5`), and composed NFC nukta decoding.

---

## Evaluation

### 1. Held-Out Multi-Task Benchmarks (`web/assets/metrics.json`, `v0.3.0` Strictly De-Leaked Test Splits)

| Held-Out Benchmark | Mode | Items | CER (↓) | WER (↓) | Exact (↑) | chrF++ (↑) | BLEU (↑) | Task-Specific Metric |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| BanglaTLit official test | `<bn>` | 400 | **7.37%** | **27.15%** | 22.00% | **83.65** | **65.93** | Sentence transliteration |
| Aksharantar held-out | `<bn>` | 300 | **14.38%** | **55.58%** | **38.33%** | **60.51** | 11.89 | Word/phrase transliteration |
| Code-Mixed BN+EN | `<mix>` | 350 | 8.26% | 18.18% | 55.14% | 85.80 | 71.45 | EN preserved: **90.95%** |
| Noisy ASR / Spelling Repair | `<fix>` | 350 | **1.28%** | **4.52%** | 67.14% | **96.48** | **92.00** | CER `2.34% -> 1.28%`; WER `12.13% -> 4.52%` |
| Vashantor 5-Region (Bangla input) | `<dialect>` | 500 | **17.76%** | **29.34%** | 15.80% | **71.34** | **50.11** | Region ID: **84.20%**; EN chrF++: `35.98` |
| Vashantor 5-Region (Banglish input) | `<dialect>` | 500 | **18.45%** | 31.84% | 13.20% | 69.91 | 46.69 | Region ID: **84.60%**; EN chrF++: `34.99` |

### 2. Vashantor 5-Region Per-Dialect Breakdown (Bangla & Banglish Input, De-Leaked `v0.3.0`)

Comparison against published 247M-parameter BanglaT5 (~1 GB weights, 5.5x more parameters, ~20x larger on disk):

| Region (`n=100` each) | Shobdo BN CER | Shobdo BN WER | Shobdo BN BLEU | BN Region ID | Shobdo BL CER | BL Region ID | Published 247M BanglaT5 (CER / WER / BLEU) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Chittagong | **22.27%** | 36.86% | 40.29 | 93.0% | 23.34% | 94.0% | 20.4% / 33.9% / 44.0 |
| Noakhali | 21.22% | 35.08% | 43.34 | 76.0% | 21.60% | 89.0% | 18.6% / 32.1% / 47.4 |
| Sylhet | 18.69% | 30.09% | 49.30 | **62.0%** | 19.76% | 52.0% | 17.2% / 28.0% / 51.1 |
| Barishal | 15.99% | 25.70% | 52.24 | **99.0%** | 16.20% | 95.0% | 15.0% / 24.6% / 53.5 |
| Mymensingh | **10.60%** | **19.23%** | **64.36** | 91.0% | 11.27% | 93.0% | 8.2% / 15.5% / 69.1 |

### 3. Zero-Shot Out-of-Domain Transfer (`Rambler-Bangla`)

Evaluated strictly zero-shot (`scripts/eval_sense_rambler.py`) on `Rambler-Bangla tests/dictation/bangla_eval.jsonl` (**158 unseen real dictation utterances**: `80` pure Bangla + `78` code-mixed BN+EN, CPU INT8):

| Metric | Raw Dictation Input (Before `<fix>`) | Shobdo Sense `v0.2.0` (`47.28 MB` Greedy) | Shobdo Sense `v0.3.0` (`47.37 MB` INT8 Greedy) | Shobdo Sense `v0.3.0` (`47.37 MB` INT8 Beam-4) |
| :--- | ---: | ---: | ---: | ---: |
| Word Error Rate (WER ↓) | 15.98% | 10.51% | 9.83% | **9.66%** (`-6.32` pp vs raw) |
| Character Error Rate (CER ↓) | 4.00% | 3.25% | 2.97% | **2.91%** (`-1.09` pp vs raw) |
| Exact Sentence Match (↑) | - | 51.27% | **51.90%** | **51.90%** |
| chrF++ (↑) | - | 92.03 | 92.83 | **92.89** |

### 4. Quantization Fidelity & PyTorch FP32 vs ONNX INT8 Parity (`87.4 tok/s`, 1 CPU Thread)

- **Fair FP32-Greedy vs INT8-Greedy Audit (`150`/task):** `banglatlit_bn` `+0.07%` CER (`8.27% -> 8.34%`), `code_mix` `-0.02%` (`6.80% -> 6.78%`), `asr_fix` `+0.02%` (`1.60% -> 1.62%`), `vashantor_dialect_bn` `-1.12%` (`17.78% -> 16.66%`).
- **Native ONNX INT8 Beam-4 vs PyTorch FP32 Beam-4 (`150` Vashantor):** `16.20%` vs `16.51%` CER (`-0.31%`), Region ID **`86.67%`** exact tie.

| Mode | Input | PyTorch FP32 Output | ONNX INT8 Output | Match | 1-Thread CPU Latency |
| :---: | :--- | :--- | :--- | :---: | ---: |
| `<bn>` | `ami banglay gan gai` | আমি বাংলায় গান গাই | আমি বাংলায় গান গাই | Exact | 73.0 ms |
| `<mix>` | `kal amar office e meeting ache` | কাল আমার office-এ meeting আছে। | কাল আমার office-এ meeting আছে। | Exact | 100.4 ms |
| `<dialect>` | `তোর নাম কিতা?` | [Sylhet] তোর নাম কি? \| What do your name? | [Sylhet] তোর নাম কি? \| What do your name? | Exact | 100.4 ms |
| `<fix>` | `আমি আজ সকালে বারি যাব।` | আমি আজ সকালে বাড়ি যাব। | আমি আজ সকালে বাড়ি যাব। | Exact | 81.0 ms |

---

## Bias, Risks, and Limitations

1. **Zero-Shot `<fix>` Residual Homophone Errors:** `v0.3.0` cut unseen `Rambler-Bangla` dictation error below 10% WER and 3% CER (raw `4.00% -> 2.91%` CER and `15.98% -> 9.66%` WER with INT8 Beam-4), but rare out-of-domain nouns or near-homophones (e.g., `দেরি -> দেড়ি`) can still occasionally trigger over-edits.
2. **Regional Dialect Skew (Sylhet & Chittagong):** Sylhet region identification (`62.0%` Bangla, `52.0%` Banglish) still trails Barishal (`99.0%`) and Mymensingh (`91.0%`), and Chittagong remains the hardest normalization dialect (`22.27%` BN CER, `23.34%` BL CER) due to strong lexical divergence from Standard Bangla.
3. **Synthetic `<mix>` & `<fix>` Coverage Bounds:** Because large-scale open-licensed natural Banglish-English code-mix and real Bangla ASR-error corpora are scarce, `<mix>` and `<fix>` training splits rely heavily on template/inline synthesis and orthographic corruption rules. Real-world spontaneous slang, unseen technical acronyms, and arbitrary punctuation noise can still slip through.
4. **Sequence Length & Beam-4 Latency Tradeoff:** Single-pass inputs beyond `max_src_len` (`384` chars in Sense v2.0, `256` in v0.3.0) are truncated unless chunked via `SenseONNX.run_stream()`. Browser (`ShobdoSenseEngine`) and `SenseONNX` support both fast greedy (`beam_size=1`, default for lowest latency) and native batched ONNX Beam-4 (`beam_size=4` / `beamSize: 4`, higher accuracy with ~25-30% longer latency) alongside `<mix>` source-anchored Latin bias (`+1.5`) and NFC nukta decoding.
5. **English Gloss Quality:** `<dialect>` English glosses (`chrF++ 35.98` BN, `34.99` BL) are compact auxiliary translations suited for quick comprehension rather than publication-grade translation.

---

## How to Get Started

```bash
pip install -e ".[onnx]"

# CLI inference
shobdo-sense "kal amar office e meeting ache" --mode "<mix>"
shobdo-sense "afne kila asoin?" --mode "<dialect>"

# Python SDK
python3 - <<'PY'
from shobdo import SenseONNX
sense = SenseONNX("web/models", threads=1)
print(sense.run("ami banglay gan gai", mode="<bn>"))
print(sense.run("আমি আজ সকালে বারি যাব।", mode="<fix>"))
PY
```

---

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Upstream Credits ([`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)):**
  - `google/flan-t5-small` (Google Research, Apache-2.0): 8-layer decoder warm-start and English vocabulary seed.
  - `77ethers/alpa-sense` (Ekansh Srivastva, Apache-2.0): looped articulatory encoder and precomputed cross-attention ONNX architecture pattern.
  - `aplycaebous/BanglaTLit` (MIT), `zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0), `ai4bharat/Aksharantar` (CC-BY-4.0), `aplycaebous/BnSentMix` (Apache-2.0), `nahid-hub/BanglaGEC` (CC-BY-4.0), `mehedihasanbijoy/BanglaPRCorpus` (MIT), and `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0).
