# Shobdo Architecture (`v1.0.0`)

Shobdo ships four compact, independently usable clean-room Apache-2.0 neural model families (**Voice v2.0**, **Sense v2.0**, **Ear v1.3**, **Read v2.1**), a deterministic 10-stage Bangla text normalizer (`shobdo_norm/`), a `259.27 KB` clean-room N-best bigram LM rescorer (`CompactBigramLM`), and a calibrated selective cross-modal repair guardrail (`CalibratedRepairGuard`, `EXP-CHAIN-001`). Every component is engineered for single-thread CPU (`1T`), browser WebAssembly (`onnxruntime-web`), Node.js (`onnxruntime-node`), Android (`onnxruntime-android`), and iOS (`CoreML` + ORT) execution.

Every shipped ONNX shard strictly enforces four universal edge deployment invariants verified by `shobdo doctor`, `eval/redteam_suite.py` (`119/119` live ONNX), and `Shobdo-Bench v2.0`:
- **`< 30 MB` per file** (`30,000,000` bytes hard cap; largest shipped shard `26.97 MB`, total 7-shard suite **`96.71 MB`** / `77,437,063` ONNX parameters).
- **`0 ConvInteger`**, **`0 MatMulNBits`**, and **`0` training-only `SGM` nodes** across all `7` shipped ONNX graphs (`15,435` ops, `777` dynamic `QUInt8` quant ops).
- **Optimal `1T` single-thread execution (`5/5` engines)** with zero browser `SharedArrayBuffer`, `COOP`, or `COEP` headers required.
- **Bit-exact cross-platform parity** across Python, browser ESM JavaScript (`web/src/`), strict TypeScript (`@shobdo/*`), and Android Kotlin (`android/shobdo-android/`).

See also: [Architecture Deep Dive](ARCHITECTURE_DEEP_DIVE.md) | [Model Zoo](MODEL_ZOO.md) | [Shobdo-Bench v2.0](SHOBDO_BENCH.md) | [Training](TRAINING.md) | [Reproducibility](REPRODUCIBILITY.md) | Model Cards: [Voice](MODEL_CARD_VOICE.md) | [Sense](MODEL_CARD_SENSE.md) | [Ear](MODEL_CARD_EAR.md) | [Read](MODEL_CARD_READ.md).

```mermaid
flowchart LR
    MIC["16 kHz Audio / Mic"] --> EAR["Shobdo Ear v1.3 (EXP-EAR-007, 23.31 MB)<br/>3-Stage Causal 8x Stem + 14L FastConformer SC-CTC<br/>320 ms chunks, 1.01 MB cache, 9.33 ms, 0.0296 RTF<br/>+ Optional 259 KB CompactBigramLM (--nbest-lm)"]
    IMG["Document / Camera Image<br/>(<= 16 MP / <= 10 MB)"] --> READ["Shobdo Read v2.1 (EXP-READ-004, 6.19 MB)<br/>DBNet-Lite (1.51 MB FP32) + SVTR-LCNet (4.69 MB INT8)<br/>0 SGM, 154.59 ms/10-line page, 188 NFC symbols"]
    TXT["User Text / Banglish / Dialect"] --> NORM["shobdo_norm (10-Stage Deterministic)<br/>NFC, Phones, Taka, Dates, Units, Abbrevs, Latin"]
    EAR --> GUARD["CalibratedRepairGuard (EXP-CHAIN-001)<br/>0 ms High-Conf Bypass + NFC / Loop / Edit Guard"]
    READ --> GUARD
    GUARD -->|"Low-conf or invalid NFC"| SFE["Sense v2 Front-End (197-char + 20-dim Articulatory)"]
    NORM --> SFE
    SFE --> SENSE["Shobdo Sense v2.0 (48.13 MB Pure-INT8, <30 MB/shard)<br/>6x4 Looped Encoder (21.16 MB) + 8L Flan-T5 (26.97 MB)<br/>Loop-2 Region Head (86.00% ID) + 10 Modes + Myers Stream"]
    GUARD -->|"Clean 0 ms bypass"| VFE
    SENSE --> VFE["Phonology v2.0 (46-sym v1 / 67-sym v2)<br/>Schwa deletion, vowel harmony, conjuncts, Hayes-Lahiri weight"]
    VFE --> VOICE["Shobdo Voice v2.0 (Safe-INT8: 9.13 MB Lite / 9.95 MB Pro)<br/>4 Voices (bn-IN + bn-BD), Multi-Locale FiLM, SSML-Lite<br/>6 FP32 DSP Nodes Preserved (137.1 dB) + Bangla DSP Polish"]
    VOICE --> WAV["24 kHz Mono Audio (100% Local)"]
```

---

## 0. Shipped `v1.0.0` Artifact Invariants (`web/models/manifest.v2.json`)

| Shipped ONNX Shard (`web/models/`) | Modality & Revision | Bytes | Size (MB) | ONNX Params | Ops (`Quant`) | `ConvInt` / `NBits` / `SGM` | Quantization Policy |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| `shobdo-voice-v2-lite-int8.onnx` | Voice v2.0 Lite (`EXP-VOICE-001b`) | `9,130,998` | **9.13** | `3,967,071` | `2,297` (`98`) | `0 / 0 / 0` | Safe-INT8 (`6` DSP ops FP32) |
| `shobdo-voice-v2-pro-int8.onnx` | Voice v2.0 Pro-A SF+ (`EXP-VOICE-001b`) | `9,947,394` | **9.95** | `4,638,067` | `2,833` (`102`) | `0 / 0 / 0` | Safe-INT8 (`6` DSP ops FP32) |
| `shobdo-sense-encoder-int8.onnx` | Sense v2.0 Encoder (`EXP-SENSE-001`) | `21,157,960` | **21.16** | `19,087,360` | `4,770` (`211`) | `0 / 0 / 0` | Pure-INT8 `6x4` looped + dedup |
| `shobdo-sense-decoder-int8.onnx` | Sense v2.0 Decoder (`EXP-SENSE-001`) | `26,973,260` | **26.97** | `26,325,505` | `2,287` (`122`) | `0 / 0 / 0` | Pure-INT8 + tied INT8 `tgt_emb` |
| `shobdo-ear-fc22-int8.onnx` | Ear v1.3 (`EXP-EAR-007 KEEP`) | `23,306,397` | **23.31** | `20,672,385` | `2,802` (`226`) | `0 / 0 / 0` | Selective MatMul-INT8 (`ctc_head` FP32) |
| `shobdo-read-det-int8.onnx` | Read v2.1 Det (`EXP-READ-004 KEEP`) | `1,505,779` | **1.51** | `372,961` | `105` (`0`) | `0 / 0 / 0` | Clean FP32 DBNet-Lite FPN |
| `shobdo-read-rec-int8.onnx` | Read v2.1 Rec (`EXP-READ-004 KEEP`) | `4,688,968` | **4.69** | `2,373,714` | `341` (`18`) | `0 / 0 / 0` | Selective MatMul-INT8 (`SGMHead` stripped) |
| **Total (7 Shipped Shards)** | **4 Modalities (`v1.0.0`)** | **`96,710,756`** | **`96.71`** | **`77,437,063`** | **`15,435` (`777`)** | **`0 / 0 / 0`** | **Max shard `26.97 MB < 30 MB`** |

Optional clean-room sidecar: `web/models/shobdo-ear-lm-v1.json` (**`265,489 B`** / **`259.27 KB`**, `< 300 KB` cap, `0` leakage, `EXP-EAR-006`).

---

## 1. Deterministic 10-Stage Bangla Text Normalizer (`shobdo_norm/`)

`shobdo_norm/rules.py` implements a strict, zero-dependency 10-stage normalization cascade mirrored bit-for-bit in JavaScript (`web/src/normalizer.js`), TypeScript (`@shobdo/phonology`), and Kotlin (`BanglaPhonology.kt`):

1. **Stage 1: Unicode NFC, Composed Nukta & ZWJ/ZWNJ Sanitation:** Normalizes to NFC, composes nukta pairs (`ড়`, `ঢ়`, `য়`), canonicalizes double danda (`।।` / `||` -> `॥`), and strips spurious zero-width floods while preserving canonical `র+ZWJ+্+য` (`র‍্য`).
2. **Stage 2: Phone Numbers:** Expands Bangladesh (`+৮৮০১...` / `01...`), international (`+...`), and long zero-prefixed numbers digit-by-digit before currency or range rules run.
3. **Stage 3: South-Asian & International Currency:** Expands prefix/postfix currency (`৳`, `Tk.`, `BDT`, `₹`, `Rs.`, `$`, `USD`, `€`, `£`) with `কোটি / লক্ষ / লাখ / হাজার` scale words and fractional sub-units (`টাকা / পয়সা`, `রুপি / পয়সা`, `ডলার / সেন্ট`).
4. **Stage 4: Times, Dates & Years:** Expands `HH:MM[:SS] [AM/PM]`, ISO `YYYY-MM-DD` dates (guarded before numeric ranges), Bengali `DD/MM/YYYY`, date ordinals (`১৬ই`, `২১শে`), and century-style years (`১৯৭১` -> `উনিশশো একাত্তর`).
5. **Stage 5: Percentages & Numeric Ranges:** Expands `%` (`শতাংশ`) and hyphen/en-dash ranges (`১০-১৫` -> `দশ থেকে বিশ`).
6. **Stage 6: SI & Digital Units:** Separates and expands temperature (`°C`, `°F`, `°সে`), metric (`কি.মি.`, `কেজি`, `মি.লি.`, `সেমি`), and storage units (`KB`, `MB`, `GB`, `TB`) ahead of abbreviation/decimal stages.
7. **Stage 7: Bengali Abbreviations & Honorifics:** Expands `ড.`, `ডা.`, `মো.`, `মোঃ`, `অধ্যা.`, `ইঞ্জি.`, `বি.দ্র.`, `খ্রি.পূ.`, `নং`, `পৃ.`, and `লি.`.
8. **Stage 8: Decimals & Fractions:** Expands decimal numbers (`দশমিক`) and ratios (`৩/৪` -> `তিন বাই চার`).
9. **Stage 9: Ordinals, Unary Negatives & Cardinals:** Expands tatsama ordinals (`১ম..২০শ`), `-তম` ordinals, unary negatives (`মাইনাস`), and comma-grouped South-Asian cardinals up to recursive `কোটি` (`10^15`).
10. **Stage 10: Latin Loanwords, Acronyms & Alphanumerics:** Runs `shobdo_norm/latin.py` (`en_bn_lexicon.json` + letter-to-sound rules) for embedded English acronyms (`BBC`, `AI`, `PDF`) and alphanumerics (`COVID-19`) ahead of final cardinal cleanup.

---

## 2. Shobdo Voice v2.0: Multi-Locale Safe-INT8 TTS (`Lite 3.97M` & `Pro-A SF+ 4.64M`)

### 2.1 Bengali Phonology v2.0 Front-End (`shobdo_voice/text.py` <-> `web/src/phonology.js`)

- **Append-Only 67-Symbol Bilingual Schema (`schemas/symbols.json`, Schema v2):** Preserves all `46` v1 Standard Colloquial Bengali symbols (`FRONTEND_VERSION = 1`, `c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d`: `5` specials, `5` punctuation, `7` oral vowels, `2` diphthongs, `7` phonemic nasalized vowels, `20` consonants with aspirates as `stop + h`) at IDs `0..45` and appends `18` English bridge phonemes (`46..63`) plus nasalized diphthongs (`oi~`, `ou~`) and `<br>` (`64..66`).
- **Morphophonological Rule Engine (`rules="v2"`, `mode="phonological"` vs ablation `mode="naive"`):** Resolves word-final and open medial schwa deletion (`অ-লোপ`) with tatsama/cluster/visarga exceptions, two-pass progressive vowel harmony (`অ -> o`), `এ/ে -> E` (`/æ/`) lowering, conjunct/phala assimilation (`ক্ষ`, `জ্ঞ`, `হ্ম`, `হ্য`, `র‍্য`, `য/ব/ম-ফলা`, `স -> s`, `ৎ`, `ঃ`), and Hayes & Lahiri (1991) 3-level prosodic prominence (`syllable_weight in {0, 1, 2}`). Phonology v2.0 lifted CTC alignment acceptance on held-out studio speech from `75.83%` to **`78.75%`** (`+2.92 pp`, token probability `p = 0.001`).
- **SSML-Lite (`shobdo_voice/ssml.py`):** Flat fail-closed parser supporting `<prosody rate pitch>`, `<break time>`, `<emphasis>`, `<lang>`, and `<phoneme>`, immune to DTD/XXE injection and clamping rates/breaks strictly.
- **100% Python <-> JS <-> TS <-> Kotlin Parity:** Enforced continuously by `scripts/verify_js_parity.py`, `@shobdo/phonology`, and `ParityV2Test.kt`.

### 2.2 Articulatory Weight Transplant (`shobdo_voice/transplant.py`)

Derived from `n4ze3m/tiny-voca` (Apache-2.0) via articulatory lookup-table transplant (`77ethers/alpa`, Apache-2.0):
- Retroflex stops `ট` (`w`), `ড` (`q`): `0.70 * dental_stop + 0.30 * ɹ`
- Retroflex flap `ড়` (`R`): `0.60 * ɾ + 0.40 * ɹ`
- Nasalized vowels (`O~..E~`): `0.75 * oral_vowel + 0.25 * ŋ`
- `syllable_weight` initialized from `tiny-voca`'s `stress.weight` indices `(0, 0, 1)`.

### 2.3 Backbone, Acoustic Attention Paradox & Pruned Lite (`Config(acoustic_attention=False)`)

- **Shared Backbone (`sample_rate=24,000 Hz`, `hop=256`, `channels=192`, `heads=4`, `feedforward=640`, `kernel=7`):**
  1. `encoder`: 4 RoPE Transformer + Depthwise Conv1d + GELU FFN blocks conditioned via Multi-Locale Speaker FiLM (`in_female`, `in_male`, `bd_female`, `bd_male`).
  2. `duration`: 2-layer Conv1d predictor (`predictor_channels=128`) emitting `log(1 + frames)` and pause logit.
  3. `expand`: deterministic length expansion with relative intra-token position features + frame voice embedding.
  4. `prosody_stack`: 2 RoPE Transformer + Depthwise Conv1d blocks predicting frame-level `log(F0 / 200 Hz)`, voicing logit, and log-RMS energy.
  5. `acoustic_stack`: 5 frame-level blocks conditioned on prosody.
- **Acoustic Attention Paradox & Pruned Lite:**
  - Direct sublayer bypass lesions on 40 held-out sentences (`web/assets/inside_data.json`) proved muting all 5 acoustic self-attentions (`741,120` QKV+Out weights = `16.4%` of v0.1 Full) raises PER by only `+0.76%` (`9.61% -> 10.37%`), whereas muting acoustic blocks 1-3 Conv+FFN spikes PER by `+7.80%` (`9.61% -> 17.41%`). On Voice v2.0 (`n=60`), muting encoder self-attention drops `retroflex_d` by `-35.30 pp` (`88.24% -> 52.94%`), while muting acoustic blocks 1-3 Conv+FFN raises PER `+4.72 pp` (`6.21% -> 10.93%`).
  - `Config(acoustic_attention=False)` (`--no-acoustic-attention` in `shobdo_voice/transplant.py`) removes all 5 acoustic self-attentions and replaces them in Lite SE-FiLM with parallel dilated depthwise convolutions `(2, 4, 8, 4, 2)` and masked global Squeeze-and-Excitation FiLM.
  - **Shipped Voice v2.0 vs Legacy v0.3:**
    - **Voice v2.0 Lite Safe-INT8 (`shobdo-voice-v2-lite-int8.onnx`):** `3,967,933` train / `3,967,071` ONNX params, **`9.13 MB`**, **`43.7x`** L4 (`42.01x` T4) 1T CPU RTF, **`6.02%`** untruncated 4-speaker PER (`bn-IN 5.87%`, `bn-BD 6.12%`).
    - **Voice v2.0 Pro-A SF+ Safe-INT8 (`shobdo-voice-v2-pro-int8.onnx`):** `4,640,469` train / `4,638,067` ONNX params (adds `excitation_net` + learned `flap_gate`), **`9.95 MB`**, **`29.7x`** L4 (`28.37x` T4) 1T CPU RTF, **`5.00%`** untruncated 4-speaker PER (`bn-IN 5.13%`, `bn-BD 4.92%`, `bd_female 3.17%`) vs Human studio speech **`10.54%`**.
    - **Legacy v0.3 FP32 (`bn-IN`, Schema v1):** Full `4,531,531` params (`22.55 MB`); Pruned Lite SE-FiLM `3,936,571` params (`20.07 MB`, `45.1x` 1T RTF; base pruned `3,788,491`).

### 2.4 Source-Filter Head, Bangla DSP `Polish` & Safe-INT8 (`6` FP32 DSP Nodes)

- **Zero Neural Vocoder:** A compact `SourceFilter` head predicts `80` causal + `16` anti-causal harmonic cepstra (`synth_fft=512`, `synth_hop=128`) and `32` noise cepstra (`noise_fft=256`, `noise_hop=64`) to filter a band-limited Dirichlet pulse train (`harmonic_limit=0.47`) and breath noise in STFT space. `Exportable._pulses` uses exact 24-bit integer cycle carry in FP32 to prevent WebAssembly float64 phase drift.
- **Zero-Retrain Bangla DSP `Polish`:** Per-phoneme harmonic/noise cutoffs (full-band sibilants `S s c`; `1000 Hz` stops; `4500 Hz` vowels/nasals/semivowels), 3-frame triangular pitch smoothing, `1.6x` cepstral sharpening (`bins 8..40`, suppressed on nasal frames), `-15 dB` vowel noise cap, and `+4 dB` treble shelf (`2-5 kHz`).
- **Safe-INT8 Dynamic-Range Proof (`shobdo_voice/quantize.py`, `EXP-INTERP-001`):** Weight dynamic-range tomography reveals that Voice DSP projections span **`137.1 dB`** (`+88.94 dB` above the `48.16 dB` uniform 8-bit quantization ceiling). Pinning all **`6`** DSP vocoder projection nodes (`/harmonic/{MatMul,Add}`, `/noise/{MatMul,Add}`, `/flap_gate/{MatMul,Add}`) in FP32 while quantizing backbone `MatMul` ops to `QUInt8` achieves `-56%` compression with only **`+0.03 pp`** (Pro) / **`+0.08 pp`** (Lite) PER drift vs FP32.
- **Mechanistic Interpretability & Objective Acoustics:** Supports both the **22-point** layer-by-layer sublayer lesion sweep (`scripts/run_voice_extreme.py::run_deep_interpretability` across 4 Encoder + 2 Prosody + 5 Acoustic blocks) and the pure-PyTorch objective acoustic evaluator (`scripts/eval_voice_acoustics.py`: DTW `mcd13_sptk_db = 31.308 dB`, `mel_l1 = 0.891`, `duration_mae = 10.95%`, `f0_err = 1.457 st`).

---

## 3. Shobdo Sense v2.0: 10-Mode `6x4` Looped Seq2Seq (`48.13 MB` Pure-INT8)

### 3.1 Character + 20-Dim Articulatory Front-End (`shobdo_sense/frontend.py` <-> `web/src/sense_frontend.js`)

- Avoids subword fragmentation on non-standard Banglish (`bhalobashi` / `valobasi`) and noisy ASR/OCR Bangla by reading raw NFC + composed-nukta characters from a **`197`-symbol v2 canonical vocabulary** (`max_src_len=384`, fingerprint `c843a5953d5b3412dffaad48d1b9d1768d746d20c32990e9260937a6fc628246`, extending v0.1's `187` symbols).
- Every character pairs with a **20-dimensional binary script & articulatory vector** (script flags, word boundaries, phonological class, place of articulation, aspiration, voicing/nasality/frication).
- **10 Explicit Control Modes:** `<bn>` (Banglish -> Bangla), `<mix>` (Code-Mixed BN+EN with `+1.5` Latin logit bias), `<dialect>` (5 Bangladeshi regions -> `[Region] Standard Bangla | English`), `<fix>` (ASR/OCR spelling repair), `<punct>` (punctuation restoration, **`2.32%` CER**), `<roman>`, `<norm>`, `<g2p>`, `<en>`, and `<register>`.

### 3.2 Looped Articulatory Encoder Evolution (`3x4` -> `5x4` -> `6x4`)

`LoopedArticulatoryEncoder` (`shobdo_sense/model.py`) sums `char_emb(src_ids) + feat_proj(src_feats)` and runs `enc_layers` blocks (`d_model=512`, `enc_n_heads=8`, RoPE, RMSNorm) across `enc_loops=4` recurrent passes with input-injection residuals (`h = 0.5 * x + 0.5 * inp`) and learned per-loop embeddings (`loop_emb`):

| Variant | Physical Blocks x Loops | Effective Encoder Layers | `enc_d_ff` | Parallel Conv / Heads | Total Params | Exported Bundle |
| :--- | :---: | :---: | ---: | :--- | ---: | :--- |
| **v0.1.0 (legacy)** | `3 x 4` | `12` | `1,536` | `k=5` DW-Conv | `37,358,080` (`37.36M`) | `39.01 MB` (`12.16 + 26.85 MB`) |
| **v0.2.0 (scaled recipe)** | `5 x 4` | `20` | `2,048` | `k=5` DW-Conv | `45,230,592` (`45.23M`) | R-Drop + 5-pt SWA + Beam-4 |
| **v2.0 (`v1.0.0` shipped)** | **`6 x 4`** | **`24`** | `1,536` | Parallel `k=5+k=3`, Loop-2 Region Head, `halt_head` | **`45,257,734`** (`45.26M`) | **`48.13 MB`** Pure-INT8 (`21.16 + 26.97 MB`) |

- **Loop-2 Auxiliary Region Head:** Pools `[pool(h_loop2); pool(enc_out)]` to classify all 5 Bangladeshi regions at **`85.73%`** accuracy (`86.00%` end-to-end Vashantor dialect ID, `+1.80 pp` record over v0.3 `84.20%`).
- **Power-Law Depth Scaling (`EXP-INTERP-001`):** Across loops `1..4` (`6 -> 12 -> 18 -> 24` effective layers) on `BanglaTLit`, CER drops `155.77% -> 64.26% -> 20.37% -> 16.03%` (`alpha = 1.729, R^2 = 0.9676`).

### 3.3 8-Layer Flan-T5 Decoder, R-Drop, SWA, Beam-4 & Split Pure-INT8 Export

- **Decoder:** 8 `T5DecoderBlock` layers (`dec_n_heads=6`, `dec_d_kv=64`, `dec_d_ff=1024`, GeGLU, RoPE) warm-started from `google/flan-t5-small` (Apache-2.0) over an `8,192`-piece bilingual SentencePiece Unigram vocabulary (`normalization_rule_name="identity"`). Mechanistic cross-attention probing (`EXP-INTERP-001`) shows Key Participation Ratio compressing `18.89 -> 8.23` while Value PR expands `3.13x` (`9.29 -> 29.11`).
- **Regularization & Decoding:** Trained with **R-Drop** symmetric KL regularization (`--rdrop-alpha`) and 5-point cosine-tail **SWA** (`--swa-points 5`). Supports exact KV-cached greedy (`beam_size=1`), dynamic-batch ONNX **Beam-4** (`{0: "beam"}`, improving Vashantor `18.17% -> 17.35%` CER and BanglaTLit `16.41% -> 15.10%` CER), and unbounded document streaming via Myers overlap stitching (`shobdo_sense/streaming.py`, `chunk_chars=220, overlap_chars=36`) with `RegionEMA(decay=0.65)`.
- **Split Pure-INT8 Graph Engineering (`shobdo_sense/export.py`):**
  1. `shobdo-sense-encoder-int8.onnx` (**`21.16 MB`**): precomputes all 16 cross-attention `cross_k_0..7` / `cross_v_0..7` tensors once per utterance with SHA-256 deduplication of looped weights.
  2. `shobdo-sense-decoder-int8.onnx` (**`26.97 MB`**): `_tie_decoder_embedding_int8` rewrites `tgt_emb` `Gather` to read directly from `lm_head`'s quantized INT8 weight, deleting `16.8 MB` of FP32 duplication (`90.2 tok/s` 1T CPU, `0 ConvInteger`, worst matched INT8 vs FP32 drift `0.28 pp`, Rambler-Bangla zero-shot WER `15.98% -> 9.66%`, CER `2.91%`).

---

## 4. Shobdo Ear v1.3 (`ShobdoEar-FC22`, `EXP-EAR-007`) & `CompactBigramLM`

### 4.1 Causal Audio Front-End & 14-Layer Cache-Aware FastConformer (`shobdo_ear/` <-> `web/src/{ear_frontend,onnx_ear}.js`)

- **Frontend Parity:** 48->16 kHz windowed-sinc FIR resampler, pre-emphasis (`0.97`), 512-pt Hann STFT (`400`-sample window, `160`-sample hop), and 80-bin Slaney log-mel locked within `<= 1e-4` max absolute error against `tests/fixtures/ear_mel_golden.bin`.
- **Architecture (`20,557,185` train / `20,672,385` ONNX params):**
  - **3-Stage Causal 8x Depthwise-Separable Conv2d Stem (`_CausalSubsampling8x`):** Carries explicit ring-buffer caches `cache_s1` (`[1,1,2,80]`), `cache_s2` (`[1,128,2,40]`), and `cache_s3` (`[1,128,2,20]`) so `320 ms` (`32` mel frames) chunks produce `4` encoder frames (`80 ms/frame`) with deterministic streaming-vs-offline max logit error **`1.72e-05`**.
  - **14 Pre-Norm Macaron FastConformer Blocks:** `d_model=256`, `heads=4`, `d_ff=896`, `conv_k=9`, Causal ALiBi attention with rolling `left_ctx=64` (`5.12 s`) and explicit `cache_len` mask blocking unpopulated slots, residual scaling $(2L)^{-1/2}$, plus Self-Conditioned Intermediate CTC at layers 5 & 10 over `V=1,025` (`1,024` bilingual BPE + `<blank>`). Total rolling cache RAM = **`1.01 MB`** (FP16).
- **Shipped Ear v1.3 (`EXP-EAR-007 KEEP`):** Trained on `93.54 h` (`40,906` clean-room utterances from `SUBAK.KO` + `IndicTTS` + `Ben-10` + `5%` Voice v2.0 replay, `0` leakage, RIR-free `rir_prob=0.0`, SpecAugment v2, EMA `0.999`). Selective MatMul-INT8 (`ctc_head`/`sc_backproj` FP32) exports to **`23.31 MB`** (`0 ConvInteger`), running at **`9.33 ms` / `320 ms` chunk** (**`0.0296` 1T RTF**) with Beam-8 CER **`10.90%`** on `SUBAK.KO` (`29.21%` WER, Greedy `11.17%`), **`9.49%`** (sub-10%) on `IndicTTS`, and **`34.05%`** on zero-shot `FLEURS-bn`.

### 4.2 Optional Clean-Room `CompactBigramLM` N-Best Rescorer (`EXP-EAR-006`, Py + JS Parity)

- **Design (`shobdo_ear/lm_rescore.py` <-> `web/src/ear_lm.js`):** Zero-dependency interpolated Kneser-Ney word bigram model (`d=0.75`, `k=0.5`, `unk=-14.0756`) exported as a **`265,489 B` (`259.27 KB`)** JSON artifact (`web/models/shobdo-ear-lm-v1.json`, `5,501` unigrams, `2,571` bigrams, trained on `36,641` clean-room sentences with `0` leakage).
- **Two-Pass Post-Beam N-Best Rescoring (`--nbest-lm` / `EarONNX(..., nbest_lm=True)`):** Runs acoustic-only CTC Prefix Beam-8 first, then rescores the top-N hypotheses in **`0.23-0.79 ms/utt`** (`lm_weight=0.10, word_bonus=0.20` default). In `EXP-EAR-006` (`N=600`), two-pass N-best rescoring cut WER across all 3 splits (`-1.01 pp` IndicTTS `p=0.033`, `-0.54 pp` SUBAK.KO, `-0.25 pp` FLEURS-bn), whereas step-wise shallow fusion was `4.5-9x` slower (`68-194 ms/utt`) and degraded CER by `+0.19` to `+3.96 pp`.
- **100% Py <-> JS Parity:** Verified bit-exact across tokenization, log-probabilities, and N-best reranking in `tests/test_js_lm_and_guard_parity.py`.

---

## 5. Shobdo Read v2.1 (`DBNet-Lite` + SGM-Stripped `SVTR-LCNet`, `EXP-READ-004`)

- **Fail-Closed Input Guardrails & Canvas Parity (`shobdo_read/` <-> `web/src/{read_canvas,read_postprocess,onnx_read}.js`):** Rejects images exceeding **`16 MP`** (`16,000,000` px) or **`10 MB`** (`10,000,000` B) before PIL/canvas decode. Half-pixel bilinear `H=48` line resizing (`[-1, 1]` CHW) is locked within `<= 1e-4` against `tests/fixtures/read_canvas_golden.bin`.
- **Detector (`DBNet-Lite`, `375,313` train / `372,961` ONNX params, `1.51 MB`):** Depthwise-separable Hardswish Light-FPN exported in clean FP32 (`105` ops, **`0 ConvInteger`**), paired with matra-safe anisotropic unclipping (`unclip_y=1.9, unclip_x=1.4`) and row-band reading-order sorting.
- **Recognizer (`SVTR-LCNet` + Stripped `SGMHead`, `2,712,108` train -> `2,373,714` ONNX params, `4.69 MB`):** 5-stage vertical-collapse CNN (`H=48 -> 1`, `W' = W/4`) + sinusoidal 1D PE + **`2` global MHSA blocks** predicting `188` canonical NFC symbols in 1 non-autoregressive CTC pass. Training-only `SGMHead` is completely removed before ONNX export (**`0` SGM nodes**, **`0 ConvInteger`**).
- **Shipped Read v2.1 (`EXP-READ-004 KEEP`):** Trained with Wild-Document Camera Augmentation (affine skew/shear, directional shadow, defocus, paper grain, stroke jitter), exact-valley-aligned `BN-HTRd` handwriting (`176/774` clean pages = `3,208` lines), and a 3-stage cosine warm-restart curriculum + Tail SWA (`k=5`). Combined bundle = **`6.19 MB`**, **`154.59 ms` / 10-line page** (`44.99 ms` det + `109.60 ms` rec), beating live `Tesseract 5 ben` across all 5 splits: UI **`1.75%`** (vs `16.20%`), Printed **`2.02%`** (`+0.01 pp` INT8 drift vs FP32; vs `12.85%`), Wild Camera **`7.33%`** (vs `21.02%`), SynTest **`4.14%`** (vs `50.08%`), and Handwritten `BN-HTRd` **`19.89%`** (vs `60.48%`).

---

## 6. Cross-Modal Chaining & `CalibratedRepairGuard` (`EXP-CHAIN-001`, Py + JS Parity)

Unconditional chaining of `Ear -> Sense <fix>` or `Read -> Sense <fix>` degrades clean upstream outputs because neural seq2seq rewriters can over-correct valid Bangla or loop on out-of-distribution tokens. **`CalibratedRepairGuard`** (`shobdo/pipeline.py` <-> `web/src/repair_guard.js`, verified bit-exact in `tests/test_js_lm_and_guard_parity.py`) enforces a six-stage pure-Python / zero-dep JS safety boundary:

1. **Confidence-Gated `0 ms` Bypass (`should_route`):** Bypasses `Sense <fix>` at zero latency whenever `is_valid_bengali_nfc(raw)` is true and `confidence >= conf_threshold`. Malformed NFC (leading kar/virama such as `িবাংলা`) always forces routing even at `conf = 0.99`.
2. **Degenerate Repetition Defense:** Rejects newly introduced `>= 3x` unigram/bigram loops, `>= 2x` trigram/4-gram loops, no-space subword loops, `>= 4x` character runs, and double matra/virama spam while explicitly **preserving legitimate 2x Bengali reduplication** (`ধীরে ধীরে`, `বড় বড়`, `আস্তে আস্তে`).
3. **Spurious Script-Switch & Control-Tag Guard:** Blocks unexpected Latin/Arabic/Devanagari script injection into pure Bangla inputs and rejects leaked Sense tags (`<fix>`, `[Barishal]`).
4. **NFC Preservation:** Rejects rewrites that corrupt valid Bengali NFC.
5. **Length-Ratio Bounds:** Enforces `min_length_ratio = 0.75 <= len(fixed) / len(raw) <= max_length_ratio = 1.30`.
6. **Levenshtein Edit-Ratio Cap:** Rejects over-edits exceeding `max_edit_ratio` and rolls back safely to the raw transcript/line.

- **Presets & `EXP-CHAIN-001` Calibration Proof (`results/telemetry/chain_calibration_v1.json`, `N=700`, `140` grid cells):** Built-in presets `for_ocr(0.92, 0.18)` and `for_asr(0.85, 0.22)` plus empirically optimal `tau=0.60, rho=0.08`, which recovers **`-4.79 pp`** CER on `SUBAK.KO` (`93.33%` bypass, `1.84x` speedup), **`-1.83 pp`** on `FLEURS-bn`, **`-4.07 pp`** on `Printed` (`99.50%` bypass, `5.24x`), and **`-5.05 pp`** on `SynTest` (`100.00%` bypass, `6.62x`, all paired bootstrap `p = 0.001`).

---

## 7. Unified SDK, Local OpenAI Server, TypeScript, Android & Browser Studio Pro v2

- **Python SDK (`shobdo==1.0.0`):** Zero-dependency core (`Phonology`, `shobdo_norm`, `CalibratedRepairGuard`, `CompactBigramLM`, `shobdo doctor`), optional `[onnx]` engines (`VoiceONNX`, `SenseONNX`, `EarONNX`, `ReadONNX`, `ShobdoPipeline`), fail-closed SHA-256 `ModelHub`, unified `shobdo` CLI (`speak|sense|ear|read|phonology|serve|models|doctor|bench|demo`), and stdlib OpenAI-compatible local server `shobdo serve` (`127.0.0.1:8080`, `25 MB` `HTTP 413` cap).
- **Browser Studio Pro v2 (`web/`):** 2-lane ES-module Web Workers (`Lane A: Voice+Ear`, `Lane B: Sense+Read`), `AudioWorklet` ring buffers, automatic `WebGPU -> 1T WASM-SIMD` fallback (zero `COOP`/`COEP` required), fail-closed `SubtleCrypto` SHA-256 verification against `web/models/manifest.v2.json`, offline Service Worker (`web/sw.js`), 4-tab Inside X-Ray Lab v2, and 5 turnkey offline Bangla apps (`web/apps/*.html`).
- **TypeScript & Mobile (`packages/`, `android/shobdo-android/`):** `@shobdo/{phonology,web,node}` strict TypeScript workspaces, Android/Kotlin SDK (`minSdk 24`, `compileSdk 35`, `ParityV2Test.kt`), iOS CoreML + ORT guide (`docs/IOS_COREML_ORT_GUIDE.md`), and `scripts/export_rambler_bundle.py --include-all` emitting `rambler_manifest.v2.json` + `SHA256SUMS.txt` under the `< 30 MB`/file cap.
