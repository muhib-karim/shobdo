# Shobdo Architecture (`v2.0.0` -- Twelve-Modality Edge-AI Platform)

Shobdo ships **twelve** compact, independently usable clean-room **Apache-2.0** neural model families (**Voice v2.1**, **Sense v2.3**, **Ear v1.4**, **Read v2.3**, **Pulse v1.0**, **Embed v1.0**, **Guard v2.0**, **Clear v2.0**, **Echo v1.0**, **Bridge v1.0**, **Vibe v1.0**, and **Rank v1.0**), a deterministic 10-stage Bangla text normalizer (`shobdo_norm/`), a `259.27 KB` clean-room N-best bigram LM (`CompactBigramLM`) + `1.29 MB` `KN3-LM v2` (`shobdo-ear-kn3-lm.json.gz`), and a calibrated selective cross-modal repair guardrail (`CalibratedRepairGuard`, `EXP-CHAIN-001`), orchestrated through four compound super-pipelines (`voice_agent`, `rag_answer`, `document_intelligence`, `call_center_audit`). Every component is engineered for single-thread CPU (`1T`), browser WebAssembly (`onnxruntime-web`), Node.js (`onnxruntime-node`), Android (`onnxruntime-android`), and iOS (`CoreML` + ORT) execution.

Every shipped ONNX shard strictly enforces four universal edge deployment invariants verified by `shobdo doctor`, `eval/redteam_suite.py`, and `Shobdo-Bench`:
- **`< 30 MB` per file** (`30,000,000` bytes hard cap; largest shipped shard `26.97 MB`, all `15` shipped v2 ONNX shards across Modalities #1-#10 total **`124.42 MB`**, with Modalities #11 Vibe `< 4 MB` and #12 Rank `< 6 MB`).
- **`0 ConvInteger`**, **`0 MatMulNBits`**, and **`0` training-only `SGM` nodes** across all shipped ONNX graphs.
- **Optimal `1T` single-thread execution** with zero browser `SharedArrayBuffer`, `COOP`, or `COEP` headers required.
- **Bit-exact cross-platform parity** across Python (`shobdo` / `shobdo_*`), browser ESM JavaScript (`web/src/onnx_*.js`), strict TypeScript (`@shobdo/*`), and Android Kotlin (`android/shobdo-android/`).

See also: [Architecture Deep Dive](ARCHITECTURE_DEEP_DIVE.md) | [Model Zoo](MODEL_ZOO.md) | [Shobdo-Bench](SHOBDO_BENCH.md) | [Training](TRAINING.md) | [Reproducibility](REPRODUCIBILITY.md) | Model Cards: [Voice](MODEL_CARD_VOICE.md) | [Sense](MODEL_CARD_SENSE.md) | [Ear](MODEL_CARD_EAR.md) | [Read](MODEL_CARD_READ.md) | [Pulse](MODEL_CARD_PULSE.md) | [Embed](MODEL_CARD_EMBED.md) | [Guard](MODEL_CARD_GUARD.md) | [Clear](MODEL_CARD_CLEAR.md) | [Echo](MODEL_CARD_ECHO.md) | [Bridge](MODEL_CARD_BRIDGE.md) | [Vibe](MODEL_CARD_VIBE.md) | [Rank](MODEL_CARD_RANK.md).

## Twelve-Modality Signal Graph & Compound Super-Pipeline Routing

```mermaid
flowchart LR
    MIC["16 kHz Audio / Mic"] --> PULSE["#5 Pulse v1.0 (0.26 MB)<br/>20ms Streaming VAD + Barge-In"]
    PULSE --> CLEAR["#8 Clear v2.0 (1.39 MB)<br/>Causal CRM+ERB Speech Denoiser"]
    CLEAR --> ECHO["#9 Echo v1.0 (2.70 MB)<br/>ECAPA-TDNN Verify & Diarize"]
    CLEAR --> EAR["#3 Ear v1.4 (23.31 MB + KN3-LM)<br/>14L FastConformer Streaming ASR"]
    IMG["Document / Camera Image<br/>(<= 16 MP / <= 10 MB)"] --> READ["#4 Read v2.3 (7.01 MB)<br/>DBNet-Lite + SVTR-LCNet OCR"]
    TXT["Bangla / Banglish / Dialect Text"] --> NORM["shobdo_norm (10-Stage Deterministic)"]
    EAR --> GUARD_R["CalibratedRepairGuard (EXP-CHAIN-001)<br/>0ms High-Conf Bypass + Loop/NFC Guard"]
    READ --> GUARD_R
    GUARD_R --> SENSE["#2 Sense v2.3 (48.15 MB Pure-INT8)<br/>6x4 Looped Enc + 8L Flan-T5, 10 Modes"]
    NORM --> SENSE
    EAR --> VIBE["#11 Vibe v1.0 (<4 MB INT8 Gate)<br/>Sentiment, 7 Emotion, 4 Register, Urgency"]
    NORM --> VIBE
    VIBE --> FW["#7 Guard v2.0 (6.21 MB)<br/>Safety, Prompt-Injection, BIO PII, Intent"]
    SENSE --> FW
    FW --> EMB["#6 Embed v1.0 (10.81 MB)<br/>384-d MRL / 48B Binary + ShobdoRAGIndex"]
    EMB --> RANK["#12 Rank v1.0 (<6 MB INT8 Gate)<br/>4L Cross-Encoder Reranker"]
    RANK --> SENSE
    MIC --> BRIDGE["#10 Bridge v1.0 (6.28 MB, 3 Towers)<br/>Audio + Vision + Text 384-d Platonic"]
    IMG --> BRIDGE
    TXT --> BRIDGE
    VIBE --> VOICE["#1 Voice v2.1 (8.82 MB Lite / 9.48 MB Pro)<br/>24 kHz Safe-INT8 TTS + Prosody Control"]
    SENSE --> VOICE
    VOICE --> WAV["24 kHz Mono Audio (100% Local)"]
```

### Four Compound Super-Pipelines (`ShobdoOmni` & Vertical Demos)

```mermaid
flowchart TB
    subgraph VA["1. voice_agent (bangla_emotional_voice_agent.py)"]
        VA1["#5 Pulse"] --> VA2["#8 Clear"] --> VA3["#3 Ear"] --> VA4["#11 Vibe"] --> VA5["#7 Guard"] --> VA6["#2 Sense"] --> VA7["#1 Voice"]
    end
    subgraph RA["2. rag_answer (bangla_two_stage_neural_rag.py)"]
        RA1["#7 Guard"] --> RA2["#6 Embed (Stage-1)"] --> RA3["#12 Rank (Stage-2)"] --> RA4["#2 Sense"]
    end
    subgraph DI["3. document_intelligence (ShobdoOmni & bd_fintech_kyc_pipeline.py)"]
        DI1["#4 Read"] --> DI2["#2 Sense"] --> DI3["#11 Vibe"] --> DI4["#7 Guard"] --> DI5["#6 Embed / Extractor"]
    end
    subgraph CC["4. call_center_audit (bangla_call_center_qa.py)"]
        CC1["#8 Clear"] --> CC2["#9 Echo"] --> CC3["#3 Ear"] --> CC4["#11 Vibe"] --> CC5["#7 Guard"]
    end
```

---

## 0. Shipped `v2.0.0` Artifact Invariants (`web/models/manifest.v2.json` & Frontier #11-#12 Targets)

| ONNX Shard / Model (`web/models/`) | Modality & Experiment | Bytes (Live / Est.) | Size (MB) | Params | `ConvInt` / `NBits` / `SGM` | Quantization Policy |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| `shobdo-voice-v2-lite-int8.onnx` | #1 Voice v2.1 Lite (`EXP-VOICE-006`) | `8,824,154` | **8.82** | `~3.97M` | `0 / 0 / 0` | Safe-INT8 (`6` DSP ops FP32) |
| `shobdo-voice-v2-pro-int8.onnx` | #1 Voice v2.1 Pro-A SF+ (`EXP-VOICE-006`) | `9,478,200` | **9.48** | `~4.64M` | `0 / 0 / 0` | Safe-INT8 (`6` DSP ops FP32) |
| `shobdo-sense-encoder-int8.onnx` | #2 Sense v2.3 Encoder (`EXP-SENSE-008`) | `21,179,183` | **21.18** | `19,087,360` | `0 / 0 / 0` | Pure-INT8 `6x4` looped + dedup |
| `shobdo-sense-decoder-int8.onnx` | #2 Sense v2.3 Decoder (`EXP-SENSE-008`) | `26,972,332` | **26.97** | `26,325,505` | `0 / 0 / 0` | Pure-INT8 + tied INT8 `tgt_emb` |
| `shobdo-ear-fc22-int8.onnx` | #3 Ear v1.4 (`EXP-EAR-008`) | `23,306,086` | **23.31** | `20,672,385` | `0 / 0 / 0` | Selective MatMul-INT8 (`ctc_head` FP32) |
| `shobdo-read-det-int8.onnx` | #4 Read v2.3 Det (`EXP-READ-006`) | `1,505,779` | **1.51** | `372,961` | `0 / 0 / 0` | Clean FP32 DBNet-Lite FPN |
| `shobdo-read-rec-int8.onnx` | #4 Read v2.3 Rec (`EXP-READ-006`) | `5,501,353` | **5.50** | `3,160,000` | `0 / 0 / 0` | Selective MatMul-INT8 (`SGMHead` stripped) |
| `shobdo-pulse-v1-int8.onnx` | #5 Pulse v1.0 (`EXP-VAD-001`) | `262,750` | **0.26** | `171,881` | `0 / 0 / 0` | Selective MatMul-INT8 (20ms TCN+GRU) |
| `shobdo-embed-v1-int8.onnx` | #6 Embed v2.0 (`EXP-EMBED-004`) | `10,810,532` | **10.81** | `7,154,048` | `0 / 0 / 0` | Selective MatMul-INT8 (384-d MRL / 48B) |
| `shobdo-guard-v1-int8.onnx` | #7 Guard v2.0 (`EXP-GUARD-002`) | `6,213,368` | **6.21** | `3,907,099` | `0 / 0 / 0` | Selective MatMul-INT8 (6L Conformer) |
| `shobdo-clear-v1-int8.onnx` | #8 Clear v2.0 (`EXP-CLEAR-002`) | `1,386,526` | **1.39** | `728,291` | `0 / 0 / 0` | Selective MatMul-INT8 (CRM+ERB GRU) |
| `shobdo-echo-v1-int8.onnx` | #9 Echo v1.0 (`EXP-ECHO-002e`) | `2,701,604` | **2.70** | `1,933,728` | `0 / 0 / 0` | Selective MatMul-INT8 (ECAPA-TDNN MRL) |
| `shobdo-bridge-audio-v1-int8.onnx` | #10 Bridge Audio (`EXP-BRIDGE-003`) | `1,804,992` | **1.80** | `745,152` | `0 / 0 / 0` | Selective MatMul-INT8 (SE-TDNN -> 384d) |
| `shobdo-bridge-vision-v1-int8.onnx` | #10 Bridge Vision (`EXP-BRIDGE-003`) | `1,812,413` | **1.81** | `692,976` | `0 / 0 / 0` | Selective MatMul-INT8 (Conv2d -> 384d) |
| `shobdo-bridge-text-v1-int8.onnx` | #10 Bridge Text (`EXP-BRIDGE-003`) | `2,664,680` | **2.66** | `1,216,672` | `0 / 0 / 0` | Selective MatMul-INT8 (DW-Conv -> 384d) |
| `shobdo-vibe-v1-int8.onnx` | #11 Vibe v1.0 (`EXP-VIBE-001`) | `2,991,181` | **2.99** | `1,781,392` | `0 / 0 / 0` | Selective MatMul-INT8 (4 heads FP32) |
| `shobdo-rank-v1-int8.onnx` | #12 Rank v1.0 (`EXP-RANK-001`) | `4,962,724` | **4.96** | `3,205,889` | `0 / 0 / 0` | Selective MatMul-INT8 (`score_head` FP32) |
| **Shipped 17 v2 Shards (#1-#12)** | **12 Modalities on Disk (`v2.0.0`)** | **`132,377,857`** | **`132.38`** | -- | **`0 / 0 / 0`** | **Max shard `26.97 MB < 30 MB`** |

Optional clean-room ASR language model sidecars: `web/models/shobdo-ear-lm-v1.json` (**`265,489 B`** / **`259.27 KB`**, `EXP-EAR-006`) and `web/models/shobdo-ear-kn3-lm.json.gz` (**`1.29 MB`**, `EXP-EAR-011`).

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

## 2. Shobdo Voice v2.0 / v2.1: Multi-Locale Safe-INT8 TTS (`Lite 3.97M` & `Pro-A SF+ 4.64M`)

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
  - **Shipped Voice v2.1 (`EXP-VOICE-006`) vs v2.0 (`EXP-VOICE-001b`):**
    - **Voice v2.1 Lite Safe-INT8 (`shobdo-voice-v2-lite-int8.onnx`):** **`8.82 MB`**, **`50.2x`** 1T CPU RT, **`4.52%`** Matched80 PER (`6.02%` untruncated v2.0 baseline, `-0.07 pp` INT8 drift).
    - **Voice v2.1 Pro-A SF+ Safe-INT8 (`shobdo-voice-v2-pro-int8.onnx`):** **`9.48 MB`**, **`33.5x`** 1T CPU RT, **`4.45%`** Matched80 PER / **`4.61%`** `N=160` PER (`bn-BD 4.37%`, vs Human studio speech `10.54%`).

### 2.4 Source-Filter Head, Bangla DSP `Polish` & Safe-INT8 (`6` FP32 DSP Nodes)

- **Zero Neural Vocoder:** A compact `SourceFilter` head predicts `80` causal + `16` anti-causal harmonic cepstra (`synth_fft=512`, `synth_hop=128`) and `32` noise cepstra (`noise_fft=256`, `noise_hop=64`) to filter a band-limited Dirichlet pulse train (`harmonic_limit=0.47`) and breath noise in STFT space. `Exportable._pulses` uses exact 24-bit integer cycle carry in FP32 to prevent WebAssembly float64 phase drift.
- **Zero-Retrain Bangla DSP `Polish`:** Per-phoneme harmonic/noise cutoffs (full-band sibilants `S s c`; `1000 Hz` stops; `4500 Hz` vowels/nasals/semivowels), 3-frame triangular pitch smoothing, `1.6x` cepstral sharpening (`bins 8..40`, suppressed on nasal frames), `-15 dB` vowel noise cap, and `+4 dB` treble shelf (`2-5 kHz`).
- **Safe-INT8 Dynamic-Range Proof (`shobdo_voice/quantize.py`, `EXP-INTERP-001`):** Weight dynamic-range tomography reveals that Voice DSP projections span **`137.1 dB`** (`+88.94 dB` above the `48.16 dB` uniform 8-bit quantization ceiling). Pinning all **`6`** DSP vocoder projection nodes (`/harmonic/{MatMul,Add}`, `/noise/{MatMul,Add}`, `/flap_gate/{MatMul,Add}`) in FP32 while quantizing backbone `MatMul` ops to `QUInt8` achieves `-56%` compression with minimal PER drift vs FP32.
- **Mechanistic Interpretability & Objective Acoustics:** Supports both the **22-point** layer-by-layer sublayer lesion sweep (`scripts/run_voice_extreme.py::run_deep_interpretability` across 4 Encoder + 2 Prosody + 5 Acoustic blocks) and the pure-PyTorch objective acoustic evaluator (`scripts/eval_voice_acoustics.py`).

---

## 3. Shobdo Sense v2.0 / v2.3: 10-Mode `6x4` Looped Seq2Seq (`48.15 MB` Pure-INT8)

### 3.1 Character + 20-Dim Articulatory Front-End (`shobdo_sense/frontend.py` <-> `web/src/sense_frontend.js`)

- Avoids subword fragmentation on non-standard Banglish (`bhalobashi` / `valobasi`) and noisy ASR/OCR Bangla by reading raw NFC + composed-nukta characters from a **`197`-symbol v2 canonical vocabulary** (`max_src_len=384`, fingerprint `c843a5953d5b3412dffaad48d1b9d1768d746d20c32990e9260937a6fc628246`, extending v0.1's `187` symbols).
- Every character pairs with a **20-dimensional binary script & articulatory vector** (script flags, word boundaries, phonological class, place of articulation, aspiration, voicing/nasality/frication).
- **10 Explicit Control Modes:** `<bn>` (Banglish -> Bangla), `<mix>` (Code-Mixed BN+EN with `+1.5` Latin logit bias), `<dialect>` (5 Bangladeshi regions -> `[Region] Standard Bangla | English`), `<fix>` (ASR/OCR spelling repair), `<punct>` (punctuation restoration), `<roman>`, `<norm>`, `<g2p>`, `<en>`, and `<register>`.

### 3.2 Looped Articulatory Encoder Evolution (`3x4` -> `5x4` -> `6x4`)

`LoopedArticulatoryEncoder` (`shobdo_sense/model.py`) sums `char_emb(src_ids) + feat_proj(src_feats)` and runs `enc_layers` blocks (`d_model=512`, `enc_n_heads=8`, RoPE, RMSNorm) across `enc_loops=4` recurrent passes with input-injection residuals (`h = 0.5 * x + 0.5 * inp`) and learned per-loop embeddings (`loop_emb`):

| Variant | Physical Blocks x Loops | Effective Encoder Layers | `enc_d_ff` | Parallel Conv / Heads | Total Params | Exported Bundle |
| :--- | :---: | :---: | ---: | :--- | ---: | :--- |
| **v0.1.0 (legacy)** | `3 x 4` | `12` | `1,536` | `k=5` DW-Conv | `37,358,080` (`37.36M`) | `39.01 MB` (`12.16 + 26.85 MB`) |
| **v0.2.0 (scaled recipe)** | `5 x 4` | `20` | `2,048` | `k=5` DW-Conv | `45,230,592` (`45.23M`) | R-Drop + 5-pt SWA + Beam-4 |
| **v2.3 (`v2.0.0` shipped)** | **`6 x 4`** | **`24`** | `1,536` | Parallel `k=5+k=3`, Loop-2 Region Head, `halt_head` | **`45,257,734`** (`45.26M`) | **`48.15 MB`** Pure-INT8 (`21.18 + 26.97 MB`) |

- **Loop-2 Auxiliary Region Head:** Pools `[pool(h_loop2); pool(enc_out)]` to classify all 5 Bangladeshi regions (**`86.10%`** greedy / **`88.00%`** Beam-4 dialect ID in `EXP-SENSE-008`, **`86.64%`** Loop-2 head).
- **Power-Law Depth Scaling (`EXP-INTERP-001` / `EXP-INTERP-002`):** Causal patching (`EXP-INTERP-002`) demonstrates Loop-2 crystallization and Adaptive Computation Time (ACT) early-exit slicing (`discover_sense_act_encoders`, `20.0%` mean encoder FLOPs saved).

### 3.3 8-Layer Flan-T5 Decoder, R-Drop, SWA, Beam-4 & Split Pure-INT8 Export

- **Decoder:** 8 `T5DecoderBlock` layers (`dec_n_heads=6`, `dec_d_kv=64`, `dec_d_ff=1024`, GeGLU, RoPE) warm-started from `google/flan-t5-small` (Apache-2.0) over an `8,192`-piece bilingual SentencePiece Unigram vocabulary (`normalization_rule_name="identity"`).
- **Regularization & Decoding:** Trained with **R-Drop** symmetric KL regularization (`--rdrop-alpha`) and 5-point cosine-tail **SWA** (`--swa-points 5`). Supports exact KV-cached greedy (`beam_size=1`), dynamic-batch ONNX **Beam-4** (`{0: "beam"}`), and unbounded document streaming via Myers overlap stitching (`shobdo_sense/streaming.py`, `chunk_chars=220, overlap_chars=36`) with `RegionEMA(decay=0.65)`.
- **Split Pure-INT8 Graph Engineering (`shobdo_sense/export.py`):**
  1. `shobdo-sense-encoder-int8.onnx` (**`21.18 MB`**): precomputes all 16 cross-attention `cross_k_0..7` / `cross_v_0..7` tensors once per utterance with SHA-256 deduplication of looped weights.
  2. `shobdo-sense-decoder-int8.onnx` (**`26.97 MB`**): `_tie_decoder_embedding_int8` rewrites `tgt_emb` `Gather` to read directly from `lm_head`'s quantized INT8 weight (`92.4 tok/s` 1T CPU, `0 ConvInteger`).

---

## 4. Shobdo Ear v1.4 (`ShobdoEar-FC22`, `EXP-EAR-008`) & Modified Kneser-Ney LM

### 4.1 Causal Audio Front-End & 14-Layer Cache-Aware FastConformer (`shobdo_ear/` <-> `web/src/{ear_frontend,onnx_ear}.js`)

- **Frontend Parity:** 48->16 kHz windowed-sinc FIR resampler, pre-emphasis (`0.97`), 512-pt Hann STFT (`400`-sample window, `160`-sample hop), and 80-bin Slaney log-mel locked within `<= 1e-4` max absolute error against `tests/fixtures/ear_mel_golden.bin`.
- **Architecture (`20,557,185` train / `20,672,385` ONNX params):**
  - **3-Stage Causal 8x Depthwise-Separable Conv2d Stem (`_CausalSubsampling8x`):** Carries explicit ring-buffer caches `cache_s1`, `cache_s2`, and `cache_s3` so `320 ms` (`32` mel frames) chunks produce `4` encoder frames (`80 ms/frame`) with deterministic streaming-vs-offline max logit error **`1.72e-05`**.
  - **14 Pre-Norm Macaron FastConformer Blocks:** `d_model=256`, `heads=4`, `d_ff=896`, `conv_k=9`, Causal ALiBi attention with rolling `left_ctx=64` (`5.12 s`), residual scaling $(2L)^{-1/2}$, plus Self-Conditioned Intermediate CTC at layers 5 & 10 over `V=1,025`. Total rolling cache RAM = **`1.01 MB`** (FP16).
- **Shipped Ear v1.4 (`EXP-EAR-008 KEEP`):** Trained on `115.73 h` (`49,441` clean-room utterances, `0` leakage). Selective MatMul-INT8 exports to **`23.31 MB`** (`0 ConvInteger`), running at **`8.66 ms` / `320 ms` chunk** (**`0.0274`** 1T RTF).

### 4.2 Clean-Room Two-Pass N-Best LM Rescorers (`CompactBigramLM` & `ModifiedKneserNeyLM`)

- **`CompactBigramLM` (`EXP-EAR-006`):** Zero-dependency bigram JSON sidecar (`259.27 KB`, `shobdo-ear-lm-v1.json`) for two-pass post-beam rescoring.
- **`ModifiedKneserNeyLM` (`KN3-LM v2`, `EXP-EAR-011`):** Compact gzipped 3-gram modified Kneser-Ney language model (`1.29 MB`, `shobdo-ear-kn3-lm.json.gz`, Py <-> JS parity).

---

## 5. Shobdo Read v2.3 (`DBNet-Lite` + SGM-Stripped `SVTR-LCNet`, `EXP-READ-006`)

- **Fail-Closed Input Guardrails & Canvas Parity (`shobdo_read/` <-> `web/src/{read_canvas,read_postprocess,onnx_read}.js`):** Rejects images exceeding **`16 MP`** (`16,000,000` px) or **`10 MB`** (`10,000,000` B) before decode. Half-pixel bilinear `H=48` line resizing (`[-1, 1]` CHW) is locked within `<= 1e-4`.
- **Detector (`DBNet-Lite`, `1.51 MB`):** Depthwise-separable Hardswish Light-FPN exported in clean FP32 (`0 ConvInteger`), paired with matra-safe anisotropic unclipping (`unclip_y=1.9, unclip_x=1.4`) and row-band reading-order sorting.
- **Recognizer (`SVTR-LCNet` + Stripped `SGMHead`, `5.50 MB`):** 5-stage vertical-collapse CNN + sinusoidal 1D PE + **`3` global MHSA blocks** predicting `188` canonical NFC symbols in 1 non-autoregressive CTC pass (`max_w=640`, **`0` SGM nodes**, **`0 ConvInteger`**).
- **Shipped Read v2.3 (`EXP-READ-006 KEEP`):** Combined bundle = **`7.01 MB`**, **`162.77 ms` / 10-line page** (`1.58%` UI, `1.81%` Printed, `3.23%` Wild Camera, `6.86%` Handwritten `BN-HTRd` CER).

---

## 6. Cross-Modal Chaining & `CalibratedRepairGuard` (`EXP-CHAIN-001`, Py + JS Parity)

**`CalibratedRepairGuard`** (`shobdo/pipeline.py` <-> `web/src/repair_guard.js`) enforces a six-stage pure-Python / zero-dep JS safety boundary between `Ear`/`Read` and `Sense <fix>`:

1. **Confidence-Gated `0 ms` Bypass (`should_route`):** Bypasses `Sense <fix>` at zero latency whenever `is_valid_bengali_nfc(raw)` is true and `confidence >= conf_threshold`.
2. **Degenerate Repetition Defense:** Rejects `>= 3x` unigram/bigram loops, `>= 2x` trigram/4-gram loops, `>= 4x` character runs, and double matra/virama spam while preserving legitimate 2x Bengali reduplication (`ধীরে ধীরে`, `বড় বড়`).
3. **Spurious Script-Switch & Control-Tag Guard:** Blocks unexpected script injection and leaked Sense tags (`<fix>`, `[Barishal]`).
4. **NFC Preservation, Length-Ratio (`0.75..1.30`), and Levenshtein Edit-Ratio Caps:** Rolls back safely to raw output on over-edits (`for_ocr(0.92, 0.18)` and `for_asr(0.85, 0.22)` presets; optimal `tau=0.60, rho=0.08`).

---

## 7. Modalities #5-#10: Pulse, Embed, Guard, Clear, Echo & Bridge

- **#5 Shobdo Pulse (`v1.0`, `EXP-VAD-001`, `256.59 KB` INT8):** Causal `20 ms` gated TCN + MatMul-GRU VAD, endpointer, 6-class accent probe, and SNR estimator (`0.9542` AUROC, `0.5286 ms`/frame) driving `StreamingEndpointer` and `ShobdoDuplexEngine` barge-in (`shobdo_pulse/`).
- **#6 Shobdo Embed (`v2.0`, `EXP-EMBED-004`, `10.81 MB` INT8):** 4-layer Pre-RMSNorm Transformer producing `64/128/256/384-d` Matryoshka + `48 B` 1-bit binary embeddings (`0.8877` MRR@10 / `0.8935` `64-d` / `0.9655` Banglish, outperforming 470 MB `e5-small` `0.8633`), powering hybrid BM25+Dense RRF retrieval in `ShobdoRAGIndex` (`shobdo_embed/`, `shobdo/rag.py`).
- **#7 Shobdo Guard (`v2.0`, `EXP-GUARD-002`, `6.21 MB` INT8):** 6-layer Conformer-Transformer (`3,907,099` params) combining 6-class safety + prompt-injection defense (`1.0000` F1 / AUROC, `240/240` stress block), 7-entity BIO PII redaction (`1.0000` F1), and 6-vertical intent routing (`shobdo_guard/`).
- **#8 Shobdo Clear (`v2.0`, `EXP-CLEAR-002`, `1.39 MB` INT8):** Causal 4-block gated TCN + MatMul-GRU CRM+ERB speech enhancer (`+7.89 dB` mean SI-SDR gain, `-16.86 pp` noisy Ear CER at `0 dB`, `0.0753` 1T RTF, `shobdo_clear/`).
- **#9 Shobdo Echo (`v1.0`, `EXP-ECHO-002e`, `2.70 MB` INT8):** ECAPA-TDNN-Lite `64/128/192-d` MRL speaker encoder (`1.04%` EER / `0.78%` `64-d`, `0.9991` AUROC) + anti-chaining spherical K-means diarizer (`14.09%` 2-speaker DER, `shobdo_echo/`).
- **#10 Shobdo Bridge (`v2.0`, `EXP-BRIDGE-003`, `6.28 MB` across 3 towers):** Shared `384-d` Matryoshka + `48 B` binary Platonic space aligning `16 kHz` speech (`1.80 MB`), `H=48` document line images (`1.81 MB`), and UTF-8 text (`2.66 MB`) (`0.9939` T->I / `100%` R@10, `0.9330` A->T, `0.8401` zero-shot A->I MRR@10, `0.6163` mean CKA, `shobdo/bridge.py`).

---

## 8. Modalities #11-#12 & Four Compound Super-Pipelines

### 8.1 #11 Shobdo Vibe (`v1.0`, `EXP-VIBE-001`, `shobdo_vibe/` <-> `web/src/onnx_vibe.js`)

- **Architecture (`ShobdoVibeNet`, `1,781,392` params):** Dual UTF-8 byte (`260 x 192`) + FNV-1a 3-byte n-gram (`8,192 x 32 -> 192`) + positional embeddings (`max_len=192`) -> `4`-layer Pre-LN Transformer (`d_model=192`, `4` heads, `d_ff=512`) -> hybrid attention + mean pooling (`192-d`) -> four protected FP32 heads: **sentiment** (`negative`, `neutral`, `positive`), **emotion** (`neutral`, `joy`, `anger`, `sadness`, `fear`, `surprise`, `disgust`), **register** (`cholit`, `sadhu`, `banglish`, `regional_dialect`), and **urgency** (`low`, `medium`, `high`).
- **Budget, Live Telemetry & Fallback:** Selective MatMul-only INT8 (`2,991,181` B / `2.99 MB`, `485` ops, `0 ConvInteger`, `0 MatMulNBits`, `2.86e-06` parity, `9.87 ms`/sample 1T CPU): Sentiment F1 **`0.7105`** (`BnSentMix` **`0.7293`**, `+23.33 pp` vs lexical `p=0.001`), 7-Emo F1 **`0.7451`**, 4-Reg Acc **`82.29%`**, Urgency AUROC **`0.8588`**, paired with zero-dependency pure-Python/JS lexical fallback (`analyze_vibe_lexical`, see [`docs/MODEL_CARD_VIBE.md`](MODEL_CARD_VIBE.md)).

### 8.2 #12 Shobdo Rank (`v1.0`, `EXP-RANK-001`, `shobdo_rank/` <-> `web/src/onnx_rank.js`)

- **Architecture (`ShobdoRankNet`, `3,205,889` params):** Pair cross-encoder (`[CLS] Q [SEP] D [SEP]`, `max_len=256`) fusing UTF-8 bytes (`260 x 256`), FNV-1a 3-byte n-grams (`8,192 x 48 -> 256`), segment type embeddings (`2 x 256`), and positional embeddings -> `4`-layer Pre-LN Transformer (`d_model=256`, `4` heads, `d_ff=768`) -> `cls_norm` -> protected FP32 `score_head` MLP (`256 -> 128 -> 1` logit + `sigmoid` probability).
- **Budget, Live Telemetry & Fallback:** Selective MatMul-only INT8 (`4,962,724` B / `4.96 MB`, `451` ops, `0 ConvInteger`, `0 MatMulNBits`, `1.91e-06` parity, `0.999998` CLS cosine, `22.13 ms`/pair 1T CPU): **`0.8209`** cross-dialect MRR@10 (`99.20%` R@10), **`0.8124`** Banglish MRR@10 (`100.00%` R@10), `0.6659` overall across `900` held-out queries / `9,000` candidates, paired with deterministic pure-Python BM25 + 3-gram + phonetic/dialect/bilingual fallback (see [`docs/MODEL_CARD_RANK.md`](MODEL_CARD_RANK.md)).

### 8.3 Compound Super-Pipeline Routing (`examples/verticals/`)

| Super-Pipeline | Modality Chain | Primary Capabilities | Reference Vertical Script |
| :--- | :--- | :--- | :--- |
| **`voice_agent`** | `Pulse -> Clear -> Ear -> Vibe -> Guard -> Sense -> Voice` | Barge-in gated streaming ASR, emotion/urgency prosody adaptation, PII redaction, empathetic 24 kHz TTS | `examples/verticals/bangla_emotional_voice_agent.py` |
| **`rag_answer`** | `Guard -> Embed -> Rank -> Sense` | Prompt-injection firewall, PII masking, Stage-1 hybrid MRL/BM25 search, Stage-2 cross-encoder rerank, grounded answer | `examples/verticals/bangla_two_stage_neural_rag.py` |
| **`document_intelligence`** | `Read -> Sense -> Vibe -> Guard -> Embed` (+ `CalibratedRepairGuard`) | Anisotropic OCR, repair, register/affect scoring, PII redaction, embedding, NID/VAT reconciliation | `examples/verticals/bd_fintech_kyc_pipeline.py` |
| **`call_center_audit`** | `Clear -> Echo -> Ear -> Vibe -> Guard` | Speech denoising, speaker diarization & verification, ASR rescoring, sentiment/urgency escalation, compliance audit | `examples/verticals/bangla_call_center_qa.py` |

---

## 9. Unified SDK, Local OpenAI Server, TypeScript, Android & Browser Studio Pro

- **Python SDK (`shobdo==2.0.0`):** Zero-dependency core (`Phonology`, `shobdo_norm`, `CalibratedRepairGuard`, `CompactBigramLM`, `BillingManager`, `ShobdoRAGIndex`, `ShobdoDocumentIntelligence`, `shobdo doctor`), optional `[onnx]` engines (`VoiceONNX`, `SenseONNX`, `EarONNX`, `ReadONNX`, `PulseONNX`, `EmbedONNX`, `GuardONNX`, `ClearONNX`, `EchoONNX`, `BridgeONNX`, `VibeONNX`, `RankONNX`, `ShobdoOmni`), fail-closed SHA-256 `ModelHub`, unified `shobdo` + `shobdo-vibe` / `shobdo-rank` CLIs, and loopback OpenAI-compatible server `shobdo serve` (`127.0.0.1:8080`, `25 MB` `HTTP 413` cap) + MCP server `shobdo mcp-serve`.
- **Browser Studio Pro PWA (`web/`):** 2-lane ES-module Web Workers, `AudioWorklet` ring buffers, automatic `WebGPU -> 1T WASM-SIMD` fallback (zero `COOP`/`COEP` required), 12 browser ONNX ESM modules (`web/src/onnx_*.js`), fail-closed `SubtleCrypto` SHA-256 verification against `web/models/manifest.v2.json`, offline Service Worker (`web/sw.js`), Inside X-Ray Lab, and **9 turnkey offline Bangla web apps** (`web/apps/*.html`, adding Call-Center QA Audit & Two-Stage Neural RAG alongside Speech Cleaner, Bangla RAG Guard, Dialect Translator, Audiobook Narrator, Banglish IME Sandbox, Voice Typing, and Accessibility Reader).
- **TypeScript, Mobile & Turnkey Notebooks/Examples:** `@shobdo/{phonology,web,node}` strict TypeScript workspaces, Android/Kotlin SDK (`minSdk 24`, `compileSdk 35`, `ParityV2Test.kt`), iOS CoreML + ORT guide (`docs/IOS_COREML_ORT_GUIDE.md`), `scripts/export_rambler_bundle.py --include-all`, 9 reproducible notebooks (`notebooks/01_...` through `notebooks/09_shobdo_v2_twelve_modality_super_pipelines.ipynb`), and 6 turnkey vertical demos (`examples/verticals/*.py`).
