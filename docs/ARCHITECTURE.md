# Shobdo Architecture

Shobdo ships two compact, independently usable Apache-2.0 neural model families engineered specifically for single-thread CPU, browser WebAssembly (`onnxruntime-web`), and Android (`onnxruntime-android`) execution. Every exported ONNX weight stays under 30 MB per file for zero-CORS, same-origin static hosting.

See also the Hugging Face-format model cards with full committed telemetry:
- [Shobdo Voice Model Card](MODEL_CARD_VOICE.md)
- [Shobdo Sense Model Card](MODEL_CARD_SENSE.md)

```mermaid
flowchart LR
    IN["User input<br/>(Banglish / Code-Mix / Regional Dialect / Noisy Bangla)"] --> SFE
    SFE["Sense Front-End (JS &amp; Python 1:1)<br/>187-char vocab + 20-dim articulatory vector"] --> ENC
    ENC["Shobdo Sense Encoder (INT8, &lt;15 MB)<br/>3x4 (v0.1.0, 12 eff. L) or 5x4 (v0.2.0, 20 eff. L)<br/>Looped Transformer+Conv + precomputed cross-attn K/V"] --> DEC
    DEC["Shobdo Sense Decoder (INT8, &lt;30 MB)<br/>8-layer KV-cached Flan-T5-small + tied tgt_emb Gather<br/>8,192 bilingual SentencePiece vocab"] --> OUT_TXT["Clean Bangla / Mixed BN+EN /<br/>Region + Standard Bangla + EN Gloss"]
    OUT_TXT --> VFE["Voice Phonology Front-End (JS &amp; Python 1:1)<br/>Schwa deletion (অ-লোপ) · Vowel harmony (অ→ও)<br/>Conjunct/Phala assimilation · Hayes-Lahiri weight"]
    VFE --> VMOD["Shobdo Voice (24 kHz Source-Filter TTS)<br/>Full: 4.53M (22.55 MB) | Lite: 3.94M (SE-FiLM, 0 Acoustic Attn)<br/>4-blk Encoder → Duration → 2-blk Prosody → 5-blk Acoustic → DSP Polish"]
    VMOD --> WAV["24 kHz Mono Audio<br/>100% local in browser / CPU"]
```

---

## 1. Shobdo Voice: Full (4.53M) & Pruned Lite (3.94M)

### 1.1 Bengali Phonology Front-End (`shobdo_voice/text.py` <-> `web/src/phonology.js`)

- **46-symbol Standard Colloquial Bengali inventory** (`FRONTEND_VERSION = 1`, fingerprint `c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d`):
  - `5` specials (`<pad>`, `<bos>`, `<eos>`, `<sp>`, `<unk>`), `5` punctuation marks (`,`, `?`, `!`, `|`, `||`).
  - `7` oral vowels (`O o a i u e E`), `2` diphthongs (`oi ou`), `7` phonemic nasalized vowels (`O~ o~ a~ i~ u~ e~ E~`), and `20` consonants (`k g N c j w q R t d n p b m y r l S s h`) with aspirates decomposed as `stop + h`.
- **Morphophonological rule engine (`mode="phonological"` vs ablation `mode="naive"`):**
  - Word-final and open medial schwa deletion (`অ-লোপ`) with cluster/visarga/lexical exceptions (`শব্দ`, `রক্ত`, `ছোট`, `বড়`, `দুঃখ`).
  - Vowel harmony (`অ -> o` before high vowels `ই/ঈ/উ/ঊ` and `ক্ষ/জ্ঞ`, initial `র-ফলা`, and raised monosyllables) and `এ/ে -> E` (`/æ/`) front-low lowering (`এক`, `এখন`, `কেন`, `দেখা`).
  - Conjunct and phala assimilation (`ক্ষ`, `জ্ঞ`, `হ্ম`, `হ্য`, `র‍্য`, `য-ফলা`, `ব-ফলা`, `ম-ফলা`, dental `স -> s`, `ৎ`, `ঃ` gemination) plus Bengali/ASCII numeral-to-word expansion and composed nukta canonicalization (`ড়/ঢ়/য়`).
  - **Prosodic prominence (Hayes & Lahiri 1991):** Word-initial primary prominence and closed/heavy syllables map into a 3-level `syllable_weight` table (`0` none, `1` light, `2` heavy).
- **100% Python <-> JavaScript Parity:** `scripts/verify_js_parity.py` asserts exact token ID and prosodic weight agreement between Python and browser JS in CI.

### 1.2 Articulatory Weight Transplant (`shobdo_voice/transplant.py`)

Derived from `n4ze3m/tiny-voca` (Apache-2.0) using the lookup-table transplant method pioneered by `77ethers/alpa` (Apache-2.0):
- Retroflex stops `ট` (`w`), `ড` (`q`): `0.70 * dental_stop + 0.30 * ɹ`
- Retroflex flap `ড়` (`R`): `0.60 * ɾ + 0.40 * ɹ`
- Nasalized vowels (`O~..E~`): `0.75 * oral_vowel + 0.25 * ŋ`
- `syllable_weight` initialized from `tiny-voca`'s `stress.weight` indices `(0, 0, 1)`.

### 1.3 Backbone & Pruned Lite Architecture (`Config(acoustic_attention=False)`)

- **Shared Backbone (`channels=192`, `heads=4`, `feedforward=640`, `kernel=7`):**
  1. `encoder`: 4 RoPE Transformer + Depthwise Conv1d + GELU FFN blocks over phoneme + prosodic weight + voice embeddings.
  2. `duration`: 2-layer Conv1d predictor (`predictor_channels=128`) emitting `log(1 + frames)` and pause-presence logit.
  3. `expand`: deterministic length expansion with relative intra-token position features + frame voice embedding.
  4. `prosody_stack`: 2 RoPE Transformer + Depthwise Conv1d blocks predicting frame-level `log(F0 / 200 Hz)`, voicing logit, and log-RMS energy.
  5. `acoustic_stack`: 5 frame-level blocks conditioned on prosody.
- **Acoustic Attention Paradox & Pruned Lite (`shobdo-voice-lite`):**
  - Direct sublayer bypass lesions on 40 held-out sentences (`web/assets/inside_data.json`) showed muting **all 5 acoustic self-attentions** (`741,120` QKV+Out weights = `16.4%` of the model) raises PER by only **`+0.76%`** (`9.61% -> 10.37%`), whereas muting just acoustic blocks 1-3 Conv+FFN spikes PER by **`+7.80%`** (`9.61% -> 17.41%`).
  - `Config(acoustic_attention=False)` (CLI flag `--no-acoustic-attention` in `shobdo_voice/transplant.py`) structurally removes `attention` and `norm1` from all 5 `acoustic_stack.blocks`, turning each acoustic block into a pure `LayerNorm -> Depthwise Conv1d (k=7) -> GELU FFN` stack with zero rotary-table allocation (`rotary_table` skipped when `use_attention=False`).
  - **Exact parameter count:** Full = **`4,531,531`** (`4.53M`, `22.55 MB` ONNX); Pruned Lite SE-FiLM = **`3,936,571`** (`3.94M`, `20.07 MB` ONNX, `45.1x` 1-thread CPU RTF; base pruned `3,788,491` + dilated DW-conv + masked global SE FiLM).

### 1.4 Source-Filter Head & Bangla DSP `Polish`

- **No neural vocoder:** A `25,862`-parameter `SourceFilter` head predicts `80` causal + `16` anti-causal harmonic cepstra (`synth_fft=512`, `synth_hop=128`) and `32` noise cepstra (`noise_fft=256`, `noise_hop=64`) to filter a band-limited harmonic pulse train (`harmonic_limit=0.47`) and breath noise in STFT space.
- **Zero-retrain Bangla DSP `Polish` (compiled into the ONNX graph by `shobdo_voice/export.py`):** Per-phoneme-class harmonic/noise frequency cutoffs (full-band noise on sibilants/affricates `S s c`; `1000 Hz` cutoff on stops; `4500 Hz` cutoff on vowels/nasals/semivowels), 3-frame triangular pitch smoothing, `1.6x` cepstral sharpening across bins `8..40` with 4-band loudness restoration, `-15 dB` vowel noise cap, and `+4 dB` treble shelf (`2-5 kHz`).
- **ONNX phase precision:** `Exportable._pulses` avoids float64 (unavailable in WebAssembly) by integrating oscillator phase in float32 within each frame and carrying exact 24-bit integer cycle fractions across frames.

### 1.5 Mechanistic Interpretability & Objective Acoustic Verification (`v0.2.0`)

- **22-Point Layer-by-Layer Sublayer Lesion Sweep (`scripts/run_voice_extreme.py::run_deep_interpretability`):** Extends the aggregate Acoustic Attention Paradox test by individually muting **Attention** and **Conv+FFN** in all **11 blocks** (`4` Encoder + `2` Prosody + `5` Acoustic = `22` targeted interventions), recording per-block `attn_delta_per` and `ffn_delta_per` into `inside_data.json["layer_lesion_sweep"]`.
- **Objective Acoustic Evaluation Suite (`scripts/eval_voice_acoustics.py`):** Pure-PyTorch (zero `librosa` dependency) evaluator measuring DTW-aligned Mel-Cepstral Distortion (`mcd_db`, 24-bin DCT-II over 80-band log-mel with Sakoe-Chiba band DTW), aligned-length Multi-Resolution STFT distance (`mr_stft_loss`), Mel L1 (`mel_l1`), utterance duration ratio and relative MAE (`duration_mae_pct`), and utterance mean voiced log-F0 error in semitones (`f0_mean_err_semitones`).
- **Embedding Geometry, Effective Rank & Ripple:** 46-phoneme 2D PCA, Step-0 vs Trained articulatory L2 distances, Roy-Vetterli SVD spectral-entropy effective rank across all 2D+ tensors (`>= 4,096` params), and 4-band spectral comb ripple depth (Raw vs `Polish`).

---

## 2. Shobdo Sense: `3x4` (`v0.1.0`) & `5x4` (`v0.2.0`) Looped Seq2Seq

### 2.1 Character + 20-Dim Articulatory Front-End (`shobdo_sense/frontend.py` <-> `web/src/sense_frontend.js`)

- Avoids subword fragmentation on non-standard Banglish (`bhalobashi` / `valobasi`) and noisy Bengali dictation by reading raw NFC + composed-nukta characters from a **187-symbol canonical vocabulary** (`4` specials + `4` task mode tags + `95` printable ASCII + `84` Bengali codepoints including `।`, `॥`, ZWNJ, ZWJ; `max_src_len=256`).
- Every character is paired with a **20-dimensional binary script & articulatory vector**: script flags (Bengali, Latin, Latin uppercase, digit, space, punctuation), word boundaries (word-start, word-end), phonological class (vowel, dependent vowel sign, consonant, hasanta, chandrabindu/anusvara/visarga), place of articulation (velar, palatal/sibilant, retroflex/rhotic, dental/alveolar, labial), aspiration, and voicing/nasality/frication.
- **Four Explicit Control Modes:** `<bn>` (Banglish -> Standard Bangla), `<mix>` (Code-Mixed BN+EN preservation), `<dialect>` (5 Bangladeshi regional dialects in Bangla or Banglish -> `[Region] Standard Bangla | English`), and `<fix>` (noisy ASR/dictation/spelling repair).

### 2.2 Looped Articulatory Encoder (`3x4` vs `5x4`)

`LoopedArticulatoryEncoder` (`shobdo_sense/model.py`) sums `char_emb(src_ids) + feat_proj(src_feats)` and runs `enc_layers` Transformer+Depthwise-Conv1d blocks (`d_model=512`, `enc_n_heads=8`, `conv_kernel=5`, RoPE, RMSNorm) across `enc_loops` recurrent passes with **input-injection residuals** (`h = 0.5 * x + 0.5 * inp` for `loop_idx > 0`) and a learned per-loop embedding (`loop_emb`):

| Variant | Physical Blocks x Loops | Effective Encoder Layers | `enc_d_ff` | Encoder Params | Total Params |
| :--- | :---: | :---: | ---: | ---: | ---: |
| **v0.1.0 (shipped ONNX)** | `3 x 4` | **12** | `1,536` | `7,985,152` | **37,358,080** (`37.36M`) |
| **v0.2.0 (scaled recipe)** | `5 x 4` | **20** | `2,048` | `15,857,664` | **45,230,592** (`45.23M`) |

At inference time, `forward(..., n_loops=k)` supports dynamic early-exit looping (`k in 1..enc_loops`) on the exact same trained weights for controlled depth-vs-latency ablations.

### 2.3 KV-Cached 8-Layer Flan-T5 Decoder & Beam-4 Decoding

- **Warm-Start:** All 8 `T5DecoderBlock` layers (`dec_n_heads=6`, `dec_d_kv=64`, `dec_d_ff=1024`, GeGLU FFN, RoPE) warm-start 1:1 from `google/flan-t5-small` (Apache-2.0) with a pruned **8,192-token bilingual Bangla+English SentencePiece unigram vocabulary** (`normalization_rule_name="identity"` preserving composed `ড়/ঢ়/য়`). Matched Flan-T5 target embeddings (`2,114` rows in `v0.1.0`) are direction-preservingly rescaled to `std = 1 / sqrt(d_model)` to prevent tied `lm_head` logit explosion; GeGLU runs in FP32 under FP16 AMP to prevent `float16` overflow.
- **Decoding Modes:**
  - `generate_greedy`: exact single-item KV-cached greedy decoding (1:1 with browser WASM and `shobdo.SenseONNX`).
  - `generate_beam(beam_size=4, length_penalty=0.7)`: KV-cached length-penalized Beam-4 search in PyTorch (`shobdo_sense/model.py`) used for `v0.2.0` Beam-4 vs Greedy evaluation.
- **v0.2.0 Regularization, SWA & Loop-Depth Ablations (`shobdo_sense/train.py`):**
  - **R-Drop Symmetric KL Consistency (`--rdrop-alpha`):** After warmup, runs doubled dropout forward passes and adds ramped symmetric KL divergence (`0.5 * (ce1 + ce2) + (alpha * ramp) * sym_kl`) to stabilize `5x4` looped representations and reduce over-correction.
  - **5-Point Cosine-Tail SWA (`--swa-points 5`):** Averages checkpoints at `80% / 85% / 90% / 95% / 100%` of training (`0.12 / 0.16 / 0.20 / 0.24 / 0.28`, extending `v0.1.0`'s 3-point SWA) and validates against the best single checkpoint before ONNX export.
  - **Loop-Depth `1..4` Ablation (`--run-ablations`):** Evaluates `n_loops = 1, 2, 3, 4` on the exact same trained weights across BanglaTLit and Vashantor to quantify accuracy gained per recurrent pass without retraining.

### 2.4 Split INT8 ONNX Graph Engineering (`<30 MB`/file)

1. **`shobdo-sense-encoder-int8.onnx` (`12.16 MB` in `v0.1.0`):** Exports `EncoderOnnxWrapper`, which runs the looped encoder and precomputes all 16 cross-attention K/V tensors (`cross_k_0..7`, `cross_v_0..7`) once per utterance. `_canonicalize_onnx_weights` strips `Identity` wrappers and SHA-256 deduplicates shared looped initializers before and after dynamic per-channel `QUInt8` `MatMul` quantization.
2. **`shobdo-sense-decoder-int8.onnx` (`26.85 MB` in `v0.1.0`):** Exports `DecoderStepOnnxWrapper` with explicit static-interface KV-cache tensors (`past_k_i`/`past_v_i` -> `present_k_i`/`present_v_i`). After dynamic per-channel `QUInt8` quantization, `_tie_decoder_embedding_int8` rewrites `tgt_emb` `Gather` to read directly from `lm_head`'s quantized INT8 weight and dequantize on the fly (`Gather(axis=1) -> Transpose -> Cast -> Sub -> Mul`), deleting the `16.8 MB` FP32 embedding duplicate and cutting total bundle size from **`86.8 MB`** to **`39.01 MB`** (`132.3 tok/s` on 1 CPU thread).
3. **Full-Benchmark INT8 vs FP32 Audit:** `run_advanced_sense_ablations` (`shobdo_sense/train.py`, `--run-ablations`) runs 150 held-out items per task across `<bn>`, `<mix>`, `<fix>`, and `<dialect>` comparing PyTorch FP32 against ONNX Runtime INT8 (`delta_cer_pct`, `fp32_chrf2` vs `int8_chrf2`).

---

## 3. Unified SDK, CLI & Browser Runtime

- **Python SDK (`shobdo/`):** Zero-dependency `Phonology`, plus local CPU `VoiceONNX` and `SenseONNX` engines and CLI entrypoints (`shobdo-phonology`, `shobdo-voice`, `shobdo-sense`) plus local 1-thread & 4-thread benchmarking (`scripts/benchmark_local_onnx.py`).
- **Browser Runtime (`web/`):** Same-origin static hosting with Browser Cache API persistence (`shobdo-models-v2`), zero backend servers, and zero telemetry leaving the user's device.
- **Android / Edge Packaging (`scripts/export_rambler_bundle.py`):** Produces fail-closed `SHA256SUMS.txt` and `rambler_manifest.json` matching `muhib-karim/Rambler-Bangla`.
