# Shobdo Architecture Deep Dive (`v1.0.0`)

> **Complete engineering, mathematical, and ONNX runtime blueprint of all four Shobdo Edge-AI engines: Voice v2.0, Sense v2.0, Ear v1.3 (`ShobdoEar-FC22`), and Read v2.1 (`DBNet-Lite` + `SVTR-LCNet`).**

Every tensor name, shape, dtype, parameter count, quantization exclusion rule, and parity threshold below is verified directly against the committed source code (`shobdo_voice/`, `shobdo_sense/`, `shobdo_ear/`, `shobdo_read/`, `shobdo/`, `web/src/`, `packages/`, `android/shobdo-android/`) and live release telemetry ([`results/telemetry/wave_c_release_eval.json`](../results/telemetry/wave_c_release_eval.json)).

---

## 1. Universal Edge Contract & System Topology

Every shipped Shobdo v1.0.0 ONNX artifact obeys five fail-closed deployment invariants enforced across CI (`tests/test_release_readiness.py`, `bench.runner verify`, `pages.yml`, `release.yml`):

1. **Hard `<30 MB` Per-Shard Ceiling:** Every file in `web/models/manifest.v2.json` is strictly `< 30,000,000` bytes (largest shipped shard: `shobdo-sense-decoder-int8.onnx` at **`26,973,260 B` / `26.97 MB`**) so GitHub Pages, browser OPFS/Cache Storage, and Android APK/asset packs load without chunk reassembly servers.
2. **Zero `ConvInteger`, Zero `MatMulNBits`, Zero Training-Only Nodes:** Only universal ONNX opset 17 operators (`MatMulInteger`, `DynamicQuantizeLinear`, `Conv`, `ConvTranspose`, `Gather`, `Softmax`) are permitted so artifacts execute identically on `onnxruntime` CPU, `onnxruntime-web` WASM-SIMD / WebGPU, `onnxruntime-node`, and `onnxruntime-android` / NNAPI.
3. **Single-Thread CPU Deterministic Execution:** Every runtime benchmark and parity probe runs on `intra_op_num_threads = 1`, eliminating `SharedArrayBuffer` / COOP / COEP hosting requirements in browsers.
4. **Fail-Closed SHA-256 Verification:** Every loader (`shobdo.ModelHub`, `web/src/model_loader.js`, `@shobdo/web`, `@shobdo/node`, `ShobdoModelManager.kt`) verifies exact SHA-256 digests before instantiating any ONNX Runtime session.
5. **Bit-Exact Frontend Parity:** Phonology v1/v2, 10-stage `shobdo_norm`, Sense character/articulatory encoding, Ear 80-bin Slaney log-mel + CTC Prefix Beam-8, and Read `H = 48` bilinear resize share locked golden vectors across Python, JavaScript/TypeScript, and Kotlin.

### Shipped v1.0.0 ONNX Artifact Audit (`results/telemetry/wave_c_release_eval.json`)

| Artifact (`web/models/`) | Size (Bytes) | Size (MB) | Op Count | `ConvInteger` | `MatMulNBits` | SGM Nodes | Quantization Policy |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| `shobdo-voice-v2-lite-int8.onnx` | `9,130,998` | **9.13** | `2,297` | `0` | `0` | `0` | Safe-INT8 (`MatMul` QUInt8; 6 DSP nodes FP32) |
| `shobdo-voice-v2-pro-int8.onnx` | `9,947,394` | **9.95** | `2,833` | `0` | `0` | `0` | Safe-INT8 (`MatMul` QUInt8; 6 DSP nodes FP32) |
| `shobdo-sense-encoder-int8.onnx` | `21,157,960` | **21.16** | `4,770` | `0` | `0` | `0` | Pure-INT8 (`MatMul` per-channel QUInt8 + dedup) |
| `shobdo-sense-decoder-int8.onnx` | `26,973,260` | **26.97** | `2,287` | `0` | `0` | `0` | Pure-INT8 (`MatMul` QUInt8 + tied `tgt_emb` rewrite) |
| `shobdo-ear-fc22-int8.onnx` | `23,306,397` | **23.31** | `2,802` | `0` | `0` | `0` | Selective INT8 (`MatMul` QUInt8; `ctc_head`/`sc_backproj` FP32) |
| `shobdo-read-det-int8.onnx` | `1,505,779` | **1.51** | `105` | `0` | `0` | `0` | Clean FP32 Conv2d FPN (universal zero-`ConvInteger`) |
| `shobdo-read-rec-int8.onnx` | `4,688,968` | **4.69** | `341` | `0` | `0` | `0` | Selective INT8 (`MatMul` QUInt8; `SGMHead` stripped) |

```mermaid
flowchart LR
    subgraph IN["Edge Inputs (100% Local)"]
        MIC["16 kHz PCM / Mic Stream"]
        IMG["RGB Page / Screenshot<br/>(<= 16 MP, <= 10 MB)"]
        TXT["Bangla / Banglish / Dialect Text"]
    end

    subgraph E1["Engine 3: Shobdo Ear v1.3 (23.31 MB)"]
        EAR_FE["Windowed-Sinc FIR + 80-Bin Log-Mel"]
        EAR_NET["8x Causal Stem (cache_s1..s3)<br/>14L FastConformer + Causal ALiBi + SC-CTC"]
        EAR_DEC["CTC Prefix Beam-8 + route_to_sense_mode()"]
        EAR_FE --> EAR_NET --> EAR_DEC
    end

    subgraph E2["Engine 4: Shobdo Read v2.0 (6.19 MB)"]
        RD_DET["DBNet-Lite (1.51 MB)<br/>Anisotropic Unclip (y=1.9, x=1.4)"]
        RD_REC["H=48 Bilinear -> SVTR-LCNet (4.69 MB)<br/>5-Stage CNN + 2 Global MHSA + 1-Pass CTC"]
        RD_GATE{"Valid NFC &<br/>conf >= 0.92?"}
        RD_DET --> RD_REC --> RD_GATE
    end

    subgraph E3["Engine 2: Shobdo Sense v2.0 (48.13 MB)"]
        SN_FE["197-Char + 20-Dim Articulatory<br/>Myers Overlap Chunks (220/36)"]
        SN_ENC["6x4 Looped Encoder (21.16 MB)<br/>Loop-2 Region Head + 16 Cross K/V"]
        SN_DEC["8L Flan-T5 Decoder (26.97 MB)<br/>Dynamic {0: beam} + Tied INT8 tgt_emb"]
        SN_FE --> SN_ENC --> SN_DEC
    end

    subgraph E4["Engine 1: Shobdo Voice v2.0 (9.13 / 9.95 MB)"]
        VC_FE["10-Stage shobdo_norm + Phonology v2.0<br/>67-Sym Bilingual Schema + SSML-Lite"]
        VC_NET["4L Enc + Dur + 2L Prosody + 5L Acoustic<br/>Multi-Locale FiLM (bn-IN / bn-BD)"]
        VC_DSP["24-Bit Phase Pulses + Source-Filter<br/>+ Zero-Retrain Bangla DSP Polish (FP32)"]
        VC_FE --> VC_NET --> VC_DSP
    end

    MIC --> EAR_FE
    IMG --> RD_DET
    TXT --> SN_FE
    EAR_DEC --> SN_FE
    RD_GATE -->|"No (10% printed)"| SN_FE
    RD_GATE -->|"Yes (90% bypass)"| VC_FE
    SN_DEC --> VC_FE
    VC_DSP --> WAV["24 kHz Mono Audio"]
```

---

## 2. Engine 1: Shobdo Voice v2.0 (Source-Filter Neural TTS + DSP Polish + Safe-INT8)

### 2.1 Linguistic Front-End & Bilingual Schema v2
1. **10-Stage Deterministic Normalizer (`shobdo_norm/`):** Normalizes South-Asian numbers (`১,২৫,০০০`), Taka currency (`৳২.৫ কোটি`), ISO & Bengali dates (`১৬ই ডিসেম্বর ১৯৭১`), phone numbers (`+৮৮০১৭১২-৩৪৫৬৭৮`), decimals/percentages/fractions, ordinals (`১ম`, `২৫তম`), honorifics (`ড.`, `মো.`), SI/digital units (`কিমি`, `GB`), and Latin loanwords/acronyms (`BBC`, `COVID-19`).
2. **Phonology v2.0 (`shobdo_voice/text.py`):** Deterministic morphophonological rule cascade applying word-final and open medial schwa deletion (`অ-লোপ`), two-pass progressive vowel harmony, `এ -> æ` lowering, conjunct/phala assimilation, and Hayes & Lahiri (1991) 3-level prosodic prominence (`weight in {0, 1, 2}`).
3. **Append-Only 67-Symbol Schema (`schemas/symbols.json`):** Preserves v1 IDs `0..45` verbatim (`5` specials, `5` punctuation, `9` oral vowels/diphthongs, `7` nasalized vowels, `20` consonants) and appends `18` English bridge phonemes (`46..63`) plus `oi~`, `ou~`, and `<br>` (`64..66`).

### 2.2 Acoustic Backbone: Pro-A SF+ (`4.64M`) vs Pruned Lite SE-FiLM (`3.97M`)
Shared configuration: `sample_rate = 24,000 Hz`, `hop = 256` (`93.75 frames/s`), `channels = 192`, `heads = 4`, `feedforward = 640`, `kernel = 7`, `max_tokens = 512`, `max_frames = 3,000` (`32.0 s`).

- **Token Conditioning & Multi-Locale FiLM:**
  $$\mathbf{x}_0 = \mathbf{E}_{\text{tok}}(\text{tokens}) + \mathbf{E}_{w}(\text{weight}) + \mathbf{E}_{\text{spk}}(\text{voice}), \qquad \mathbf{x} = \mathbf{x}_0 \odot (1 + \tanh(\boldsymbol{\gamma}_{\text{voice}})) + \boldsymbol{\beta}_{\text{voice}}$$
- **4-Block Token Encoder:** Pre-LN RoPE multi-head self-attention + Depthwise Conv1d (`k=7`) + GELU FFN.
- **Duration & Pause Predictor:** 2-layer Conv1d (`predictor_channels = 128`) predicting `log(1 + frames)` and pause-presence logit; duration scaling divides by `speed` (`frames = max(1, round((exp(d) - 1) / speed))`).
- **Deterministic Length Regulator:** Expands encoder states to frame rate `[1, T_f, 192]` summed with relative intra-phoneme position features (`frame_pos_features`) and frame-level voice embeddings.
- **2-Block Frame Prosody Stack:** Predicts frame-level `log(F0 / 200 Hz)`, voicing logit (clamped `>= 2.0` on vowels), and log-RMS energy.
- **5-Block Frame Acoustic Stack:**
  - *Pro-A SF+ (`4,640,469` params):* Full RoPE self-attention + Depthwise Conv1d (`k=7`) + FFN + enhanced source-filter excitation network (`excitation_net`) and learned retroflex flap gate (`flap_gate`).
  - *Lite v2 SE-FiLM (`3,967,933` params):* Mechanistically prunes all 5 acoustic self-attention blocks (`acoustic_attention=False`), replacing them with zero-init parallel dilated depthwise convolutions `(2, 4, 8, 4, 2)` and O(T) masked utterance-global Squeeze-and-Excitation FiLM.

### 2.3 Float32-Safe 24-Bit Phase Oscillator, Source-Filter & Bangla DSP `Polish`
WebAssembly ONNX runtimes lack fast float64 accumulators. `Exportable._pulses` (`shobdo_voice/export.py`) avoids float32 phase drift over long utterances by integrating phase inside each `256`-sample frame in float32 and carrying cross-frame cycle remainders as exact 24-bit integer steps (`phase_steps = 2^{24}`):

$$\Delta\phi_n = \frac{f_n}{24000}, \qquad s_t = \operatorname{round}\!\left(\operatorname{frac}(\Phi_{t,\text{end}}) \cdot 2^{24}\right) \in \mathbb{Z}, \qquad \Phi_{\text{carry},t} = \frac{\left(\sum_{k<t} s_k\right) \bmod 2^{24}}{2^{24}}$$

The harmonic branch shapes a band-limited Dirichlet pulse train (`harmonic_limit = 0.47`) with `80` causal + `16` anti-causal harmonic cepstra (`synth_fft = 512`, `synth_hop = 128`, 2 sub-frame gains), while the breath branch filters Gaussian noise with `32` noise cepstra (`noise_fft = 256`, `noise_hop = 64`, 4 sub-frame gains). Zero-retrain **Bangla DSP `Polish`** is compiled directly into the ONNX graph via fixed `Conv1d` / `ConvTranspose1d` STFT analysis/synthesis kernels:
- Per-phoneme harmonic/noise crossover: full-band noise on sibilants/affricates (`S s c`), `1000 Hz` cutoff on stops, `4500 Hz` on vowels/nasals/semivowels.
- Triangular 3-frame pitch smoothing (`pitch_smooth = 3`).
- `1.6x` cepstral sharpening across bins `8..40` (suppressed on nasal frames and scaled by an F0-adaptive knee in v2) with 4-band loudness restoration.
- Vowel noise floor capped `-15.0 dB` below harmonic power, plus `+4.0 dB` treble shelf (`2 - 5 kHz`).

### 2.4 Safe-INT8 Quantization & ONNX Tensor Contract
`shobdo_voice/quantize.py` scans every node against `_DSP_KEYWORDS` (`vocoder`, `stft`, `istft`, `cepstrum`, `dirichlet`, `pulse`, `treble`, `polish`, `analysis`, `synthesis`, `harmonic`, `noise`, `flap_gate`), pinning all **`6`** DSP vocoder projection nodes in FP32 while quantizing all backbone `MatMul` ops to `QUInt8`. Promotion fails closed if `size_bytes > 10,500,000` or `delta_per_pct > +0.15%`.

| Graph Direction | Tensor Name | Shape | Dtype | Semantics |
| :---: | :--- | :--- | :---: | :--- |
| Input | `tokens` | `[1, L]` (`L <= 512`) | `int64` | Schema v1 (`0..45`) or v2 (`0..66`) phoneme IDs |
| Input | `weight` | `[1, L]` | `int64` | Hayes-Lahiri prosodic weight (`0`, `1`, `2`) |
| Input | `voice` | `[1]` | `int64` | Speaker index (`0..3`: `in_female`, `in_male`, `bd_female`, `bd_male`) |
| Input | `speed`, `pitch_shift`, `pitch_range` | `[1]` each | `float32` | Speaking rate, semitone shift, pitch variance scale |
| Input (v2 streaming) | `lang`, `energy_shift`, `pause_frames`, `prev_prosody`, `init_phase` | `[1, L]` / `[1]` / state | `int64` / `float32` | Optional clause-streaming v2 contract (`INPUTS_V2`) with 16 ms crossfade |
| Output | `audio` | `[1, 256 * T_f]` | `float32` | 24 kHz mono PCM waveform (`T_f <= 3000`, max `32.0 s`) |
| Output | `durations` | `[1, L]` | `int64` | Predicted frame counts per input token (used for live Studio highlighting) |

- **Runtime Memory Budget (10 s utterance, `L = 160`, `T_f = 938`):** Weights `9.13 - 9.95 MB` + peak activations `~14 MB` (Lite) / `~22 MB` (Pro-A) + PCM buffer `0.96 MB` = **`~25 - 33 MB` total RAM**.

---

## 3. Engine 2: Shobdo Sense v2.0 (`6x4` Looped Encoder + Loop-2 Head + Beam-4 + Myers Stream)

### 3.1 Character + 20-Dim Articulatory Front-End
`shobdo_sense/frontend.py` and `web/src/sense_frontend.js` normalize input via NFC with composed-nukta preservation (`ড়`, `ঢ়`, `য়` never split to base + nukta), prepend the control mode tag (`10` v2 modes: `<bn>`, `<mix>`, `<dialect>`, `<fix>`, `<roman>`, `<norm>`, `<g2p>`, `<en>`, `<register>`, `<punct>`), and map each character to:
- `src_ids`: `[1, S]` (`int64`, `S <= 384` in v2, `256` in v1; `197` symbols in v2, fingerprint `c843a5953d5b3412dffaad48d1b9d1768d746d20c32990e9260937a6fc628246`).
- `src_feats`: `[1, S, 20]` (`float32` binary script + word-boundary + articulatory class/place/aspiration/voicing features).

### 3.2 `6x4` Looped Encoder, Loop-2 Region Head & 8L Flan-T5 Decoder
- **Looped Encoder (`d_model = 512`, `enc_n_heads = 8`, `head_dim = 64`, `enc_layers = 6`, `enc_loops = 4`, `enc_d_ff = 1536`):**
  - Each `LoopedEncoderBlock` applies `RMSNorm -> RoPE MHSA -> residual` followed by `RMSNorm -> parallel Depthwise Conv1d (k=5 + k=3) -> GELU FFN -> residual`.
  - Runs 4 recurrent passes (`24` effective layers) with `0.5 * x + 0.5 * inp + loop_emb[loop_idx]`.
  - **Loop-2 Auxiliary Dialect Head:** Captures `h_loop2` after pass `loop_idx == 1`, mean-pools `[pool(h_loop2); pool(enc_out)]` (`1024`-dim), and projects to `5` Bangladeshi region logits (`Barishal`, `Chittagong`, `Mymensingh`, `Noakhali`, `Sylhet`).
  - **Matryoshka `halt_head`:** `Linear(512, 1)` over mean-pooled loop states for adaptive early-exit monitoring.
- **8L Flan-T5 Decoder (`dec_layers = 8`, `dec_n_heads = 6`, `dec_d_kv = 64`, `dec_d_ff = 1024`, `tgt_vocab_size = 8,192`):**
  - Warm-started from `google/flan-t5-small` (Apache-2.0) with GeGLU FFN and RoPE self-attention over an 8,192-token identity-normalized bilingual SentencePiece Unigram vocabulary.

### 3.3 Split Pure-INT8 Graph Rewrites & Dynamic-Batch Beam-4
Three ONNX graph transforms in `shobdo_sense/export.py` bring the `45.26M`-parameter seq2seq model under `<30 MB/shard` (`21.16 MB` enc + `26.97 MB` dec = **`48.13 MB`**):
1. **Precomputed Cross-Attention Split:** `EncoderOnnxWrapper` runs all 4 loops once and outputs all 16 cross-attention tensors (`cross_k_0..7`, `cross_v_0..7`), avoiding redundant encoder-key projections during autoregressive decoding.
2. **Identity Bypass & SHA-256 Deduplication (`_canonicalize_onnx_weights`):** Eliminates PyTorch's unrolled-loop duplicate initializers before and after `per_channel=True` `QUInt8` dynamic `MatMul` quantization.
3. **Tied `tgt_emb` INT8 `Gather` Rewrite (`_tie_decoder_embedding_int8`):** Replaces the unquantized `16.8 MB` FP32 `model.tgt_emb.weight` (`8192 x 512`) by indexing directly into `lm_head`'s quantized `QUInt8` matrix (`Gather(axis=1) -> Transpose([1,2,0]) -> Cast(FP32) -> Sub(zp) -> Mul(scale)`).
4. **Dynamic `{0: "beam"}` Batch Axis & `<mix>` Bias:** Exporting `DecoderStepOnnxWrapper` with `dummy_b = 2` enables both greedy (`B = 1`) and native batched ONNX Beam-4 (`B = 4`, `length_penalty = 1.0`) in CPU and WASM, alongside a `+1.5` logit bias on Latin vocabulary tokens matched to the source sentence in `<mix>` mode (`mix_latin_bias_ids`).

### 3.4 Exact ONNX I/O Tensor Tables & Myers Streaming Stitcher

**Encoder (`shobdo-sense-encoder-int8.onnx`, `21.16 MB`):**

| Dir | Name | Shape | Dtype |
| :---: | :--- | :--- | :---: |
| In | `src_ids` | `[1, src_len]` | `int64` |
| In | `src_feats` | `[1, src_len, 20]` | `float32` |
| In | `src_mask` | `[1, src_len]` | `float32` |
| Out | `cross_k_0..7`, `cross_v_0..7` | `[1, 6, src_len, 64]` (16 tensors) | `float32` |

**Decoder Step (`shobdo-sense-decoder-int8.onnx`, `26.97 MB`):**

| Dir | Name | Shape | Dtype |
| :---: | :--- | :--- | :---: |
| In | `token_id` | `[beam, 1]` (`beam in {1, 4}`) | `int64` |
| In | `step_pos` | `[1]` | `int64` |
| In | `src_mask` | `[1, src_len]` | `float32` |
| In | `cross_k_0..7`, `cross_v_0..7` | `[1, 6, src_len, 64]` (16 tensors) | `float32` |
| In | `past_k_0..7`, `past_v_0..7` | `[beam, 6, past_len, 64]` (16 tensors) | `float32` |
| Out | `logits` | `[beam, 1, 8192]` | `float32` |
| Out | `present_k_0..7`, `present_v_0..7` | `[beam, 6, total_len, 64]` (16 tensors) | `float32` |

- **KV-Cache Memory Math (`beam = 4`, `src_len = 256`, `total_len = 128`, FP32):**
  - Cross K/V: $16 \times 1 \times 6 \times 256 \times 64 \times 4\,\text{B} = 6.29\,\text{MB}$
  - Self KV cache: $16 \times 4 \times 6 \times 128 \times 64 \times 4\,\text{B} = 12.58\,\text{MB}$
  - Total runtime footprint (weights + KV + activations): **`~72 MB` RAM**.
- **Unbounded Myers Streaming (`shobdo_sense/streaming.py`):** Splits arbitrary documents into overlapping windows (`chunk_chars = 220`, `overlap_chars = 36`, `max_len = 384`), reconciles boundaries via longest exact suffix-prefix word overlap (falling back to fuzzy `>= 0.67` word-agreement LCS up to `16` overlap words), and maintains a document-level `RegionEMA(decay = 0.65)` over dialect logits.

---

## 4. Engine 3: Shobdo Ear v1.3 (`ShobdoEar-FC22` Streaming FastConformer + Beam-8)

### 4.1 Causal Audio Front-End & Exact Parity
`shobdo_ear/frontend.py` and `web/src/ear_frontend.js` implement an identical DSP pipeline locked to `tests/fixtures/ear_mel_golden.bin` (`max_abs_err <= 1e-4`):
- Windowed-sinc FIR resampler (48 kHz / 44.1 kHz -> **16,000 Hz** mono).
- First-order pre-emphasis: $y[n] = x[n] - 0.97\,x[n-1]$.
- 512-point Hann-windowed STFT (`win_length = 400` / 25 ms, `hop_length = 160` / 10 ms) -> **80-bin Slaney log-mel** (`100` frames/s).
- Streaming chunks feed **`32` mel frames (`320 ms`)** per ONNX call -> **`4` encoder frames** after 8x subsampling (`80 ms/frame`, `12.5 Hz`).

### 4.2 3-Stage Causal Stem Caches & 14-Layer Causal FastConformer
`ShobdoEarFC22` (`20,557,185` params, `shobdo_ear/model.py`):
1. **8x Causal Depthwise-Separable Conv2d Stem (`_CausalSubsampling8x`):**
   - Stage 1: `Conv2d(1 -> 128, k=3, stride=2, pad=(0,1))` + causal channel `RMSNorm` + SiLU, prepending 2-frame ring buffer `cache_s1` (`[1, 1, 2, 80]`).
   - Stage 2: `DW-Conv2d(128, k=3, s=2)` + `PW-Conv2d(128->128)` + `RMSNorm` + SiLU, prepending `cache_s2` (`[1, 128, 2, 40]`).
   - Stage 3: `DW-Conv2d(128, k=3, s=2)` + `PW-Conv2d(128->256)` + `RMSNorm` + SiLU, prepending `cache_s3` (`[1, 128, 2, 20]`).
   - Frequency collapse: `256 * 10 = 2,560 -> Linear(2560, 256) -> RMSNorm`.
2. **14 Pre-Norm Macaron FastConformer Blocks (`d_model = 256`, `heads = 4`, `head_dim = 64`, `d_ff = 896`, `conv_kernel = 9`):**
   - `0.5 * FFN1` -> `Causal ALiBi MHSA` (slopes $m_h \in \{0.5, 0.25, 0.125, 0.0625\}$, rolling `left_ctx = 64` = `5.12 s`, `cache_len` mask blocking unpopulated cache slots) -> `Causal GLU + DW-Conv1d(k=9)` (prepending `k - 1 = 8` frames from `cache_conv`) -> `0.5 * FFN2`.
   - Every residual output projection (`ff1_2`, `attn_o`, `conv_pw2`, `ff2_2`) is initialized scaled by $(2L)^{-1/2} = (28)^{-1/2}$ to prevent deep-stack gradient explosion.
3. **Self-Conditioned Intermediate CTC (Layers 5 & 10) & Selective INT8 Export:**
   - Vocabulary: `1,025` tokens (`1,024` bilingual Bangla+Banglish BPE + `<blank> = 0`, initial blank bias `-1.0`).
   - `shobdo_ear/export.py` deduplicates shared `ctc_head` and `sc_backproj` initializers, pins `ctc_head` and `sc_backproj` in FP32, and applies per-channel `QUInt8` dynamic `MatMul` quantization to the 14 encoder blocks -> **`23.31 MB`**, **`0 ConvInteger`**, streaming-vs-offline parity **`max_err = 1.72e-05`**.

### 4.3 Exact ONNX I/O Tensor Contract & `1.01 MB` Cache RAM Derivation

| Dir | Tensor Name | Exact Shape | Dtype | FP16 Elements | FP16 Bytes |
| :---: | :--- | :--- | :---: | ---: | ---: |
| In | `mel` | `[1, 32, 80]` | `float32` | - | `10,240 B` (FP32) |
| In / Out | `cache_k` / `next_cache_k` | `[14, 1, 4, 64, 64]` | `float32` (FP16 store) | `229,376` | `458,752 B` |
| In / Out | `cache_v` / `next_cache_v` | `[14, 1, 4, 64, 64]` | `float32` (FP16 store) | `229,376` | `458,752 B` |
| In / Out | `cache_conv` / `next_cache_conv` | `[14, 1, 256, 8]` | `float32` (FP16 store) | `28,672` | `57,344 B` |
| In / Out | `cache_len` / `next_cache_len` | `[1]` | `float32` | `1` | `2 B` |
| In / Out | `cache_s1` / `next_cache_s1` | `[1, 1, 2, 80]` | `float32` (FP16 store) | `160` | `320 B` |
| In / Out | `cache_s2` / `next_cache_s2` | `[1, 128, 2, 40]` | `float32` (FP16 store) | `10,240` | `20,480 B` |
| In / Out | `cache_s3` / `next_cache_s3` | `[1, 128, 2, 20]` | `float32` (FP16 store) | `5,120` | `10,240 B` |
| Out | `log_probs` | `[1, 4, 1025]` | `float32` | - | `16,400 B` (FP32) |

- **Total Rolling Cache RAM (FP16 storage):** $458{,}752 + 458{,}752 + 57{,}344 + 2 + 320 + 20{,}480 + 10{,}240 = \mathbf{1{,}005{,}890\,\text{bytes} \approx 1.01\,\text{MB}}$ (`2.01 MB` in FP32).
- **1:1 Py/JS CTC Prefix Beam-8 & Sense Mode Router:** Log-space prefix beam search (`beam_size = 8`, pruning top-`K` tokens per 80 ms step) runs identically in `shobdo/ear.py` and `web/src/onnx_ear.js` (~`12-22 ms` per utterance). `route_to_sense_mode()` checks Latin letter fraction $r_{\text{latin}}$ on committed text: $r_{\text{latin}} > 0.70 \Rightarrow$ `<bn>`, $0.05 \le r_{\text{latin}} \le 0.70 \Rightarrow$ `<mix>`, $r_{\text{latin}} < 0.05 \Rightarrow$ `<fix>` (or `<dialect>` when `dialect_hint=True`).

---

## 5. Engine 4: Shobdo Read v2.0 (Anisotropic `DBNet-Lite` + SGM-Stripped `SVTR-LCNet`)

### 5.1 Fail-Closed Image Guardrails & Exact Canvas Preprocessing
Before decoding any image, `validate_image_limits()` rejects inputs exceeding **`16,000,000` pixels (16 MP)** or **`10,000,000` bytes (10 MB)**. Line crops are resized via `resize_and_normalize_line_rgb()` (`shobdo_read/postprocess.py` <-> `web/src/read_canvas.js`) to exact height `H = 48`, width `W = clamp(round(in_w * 48 / in_h), 8, 640)` with half-pixel-centered bilinear sampling and `[-1, 1]` CHW normalization, locked within `<= 1e-4` against `tests/fixtures/read_canvas_golden.bin`.

### 5.2 Anisotropic `DBNet-Lite` Detector (`375,313` params, `1.51 MB`)
- **Backbone:** `Conv2d(3->24, s=2)` stem + 4 depthwise-separable Hardswish stages (`24->48->96->192->320`) feeding a `96`-channel top-down Light-FPN (`p5 -> p4 -> p3 -> p2`) and a 2-stage `ConvTranspose2d` probability head (`Sigmoid`).
- **Export Choice:** Because `DBNet-Lite` is purely convolutional and only `1.51 MB` in FP32, `shobdo_read/export.py` keeps it in clean FP32 (`105` ops, **`0 ConvInteger`**), avoiding WASM/WebGPU/NNAPI `ConvInteger` crashes completely.
- **Anisotropic Unclipping & Reading-Order Sort:** Connected text components (`det_thresh = 0.30`, `det_box_thresh = 0.55`) are expanded asymmetrically so tall Bengali diacritics are never clipped:
  $$\Delta x = 0.5\,h\,(1.4 - 1.0) = 0.20\,h, \qquad \Delta y = 0.5\,h\,(1.9 - 1.0) = 0.45\,h$$
  Lines are sorted top-to-bottom, left-to-right via row-band bucketing with `row_band = max(4.0, 0.5 * mean_line_height)`.

### 5.3 SGM-Stripped `SVTR-LCNet` Recognizer (`4.69 MB`, `0` SGM Nodes)
- **5-Stage Vertical-Collapse CNN (`H = 48 -> 1`, `W' = W / 4`):** Strides `(2,2)`, `(2,1)`, `(2,2)`, `(2,1)`, and `(3,1)` collapse height `48 -> 24 -> 12 -> 6 -> 3 -> 1` across `48 -> 96 -> 160 -> 256 -> 256` channels while preserving 4x horizontal resolution for fine conjuncts.
- **Sinusoidal 1D PE + 2 `_GlobalBlock`s (`d_model = 256`, `heads = 4`, `d_ff = 1024`):** Each block runs full-width MHSA + `Depthwise Conv1d(k=5)` + GELU FFN, allowing every horizontal column to attend across visual-left *kars* (`ি`, `ে`, `ৈ`) and re-order them into logical NFC Unicode in **one non-autoregressive CTC pass** (`188` symbols: `<blank>` + 187 Sense v1 chars).
- **Zero-Overhead Export Strip:** During training, `SGMHead` (learned positional queries `pos_q` cross-attending visual memory) accelerates alignment convergence; `strip_sgm_for_export()` removes `SGMHead` completely (`0` SGM nodes verified by `validate_read_export_bundle`), and dynamic `QUInt8` `MatMul` quantization produces a **`4.69 MB`** recognizer (`6.19 MB` total Det+Rec, **`0.00%`** printed INT8 CER delta vs FP32).
- **Confidence & NFC Gate:** `should_route_to_sense_fix(text, mean_conf, threshold=0.92)` bypasses `Sense <fix>` whenever `is_valid_bengali_nfc(text)` is true and `mean_conf >= 0.92` (`90.0%` bypass rate on held-out printed lines, keeping amortized line latency at `57.07 ms` vs `26.62 ms` raw Read).

### 5.4 Exact ONNX I/O Tensor Contract

| Model | Dir | Tensor Name | Shape | Dtype | Latency (1T CPU) |
| :--- | :---: | :--- | :--- | :---: | :--- |
| `shobdo-read-det-int8.onnx` (`1.51 MB`) | In | `image` | `[1, 3, h, w]` (multiples of 32, max side `736`) | `float32` | `33.41 ms` (`512x512`) |
| `shobdo-read-det-int8.onnx` | Out | `prob_map` | `[1, 1, h, w]` | `float32` | |
| `shobdo-read-rec-int8.onnx` (`4.69 MB`) | In | `line_img` | `[1, 3, 48, w]` (`8 <= w <= 640`) | `float32` | `13.10 ms` / printed line |
| `shobdo-read-rec-int8.onnx` | Out | `log_probs` | `[1, t, 188]` (`t = floor(w / 4)`) | `float32` | (`164.41 ms` / 10-line page) |

---

## 6. Browser 2-Lane Worker Architecture, Parity Matrix & Security Invariants

### 6.1 Browser Studio Pro v2: Zero-Backend Dual-Worker Runtime

```mermaid
flowchart TB
    UI["Main Thread UI (web/index.html + 5 Offline Apps)<br/>Zero Heavy Compute · Canvas/AudioContext · Inside X-Ray FFT"]
    SW["Service Worker (web/sw.js) + OPFS / Cache Storage<br/>SHA-256 Verified Offline Model Store (manifest.v2.json)"]
    AW["AudioWorklet Ring Buffer<br/>16 kHz Mic Capture + 24 kHz Streaming Playback"]

    subgraph LA["Web Worker Lane A (Audio Realtime)"]
        W_V["VoiceONNX (9.13 / 9.95 MB)<br/>Safe-INT8 · 24 kHz Streaming"]
        W_E["EarONNX (23.31 MB)<br/>320 ms Chunks · 1.01 MB Cache"]
    end

    subgraph LB["Web Worker Lane B (Text & Vision)"]
        W_S["SenseONNX (21.16 + 26.97 MB)<br/>Beam-4 + Myers Stream"]
        W_R["ReadONNX (1.51 + 4.69 MB)<br/>DBNet-Lite + SVTR-LCNet"]
    end

    UI <-->|"RUN_VOICE_STREAM / RUN_EAR_CHUNK"| LA
    UI <-->|"RUN_SENSE / RUN_READ_OCR"| LB
    AW <-->|"Zero-Jank PCM"| UI
    LA -->|"crypto.subtle SHA-256"| SW
    LB -->|"crypto.subtle SHA-256"| SW
```

- **Backend Negotiation:** Automatically probes `WebGPU` and gracefully falls back to single-threaded `WASM-SIMD` (`onnxruntime-web >= 1.20.1`) with zero `COOP`/`COEP` headers required, allowing direct hosting on GitHub Pages.
- **Why Two Lanes:** Separating realtime audio (`Lane A: Voice + Ear`) from heavy sequence/image inference (`Lane B: Sense + Read`) guarantees live microphone chunking (`320 ms`) and audio playback never stall behind a Beam-4 dialect normalization or 10-line OCR pass.

### 6.2 Cross-Platform Parity Matrix (Python <-> JS/TS <-> Android/Kotlin)

| Component | Python (`shobdo*`) | Browser JS (`web/src/*`) & TS (`packages/*`) | Android / Kotlin (`android/shobdo-android/`) | Locked Golden Vector / Gate |
| :--- | :--- | :--- | :--- | :--- |
| **10-Stage `shobdo_norm`** | `shobdo_norm/` | `web/src/normalizer.js`, `@shobdo/phonology` | `BanglaPhonology.kt` | `scripts/verify_js_parity.py` (`15` cases, exact match) |
| **Phonology v1 & v2 G2P** | `shobdo_voice/text.py` | `web/src/phonology.js`, `@shobdo/phonology` | `BanglaPhonology.kt` | `tests/fixtures/parity_v2.json` + `shobdo/rules/phonology_v2.json` SHA-256 lock |
| **Sense v1/v2 Front-End & NFC** | `shobdo_sense/frontend.py`, `shobdo/sense.py` | `web/src/sense_frontend.js`, `onnx_sense.js` | `SenseFrontend.kt`, `SenseEngine.kt` | `verify_js_parity.py` (`ids`, `feats`, `mix_latin_bias_ids`, NFC decode) |
| **Ear 80-Bin Mel & Beam-8** | `shobdo_ear/frontend.py`, `shobdo/ear.py` | `web/src/ear_frontend.js`, `onnx_ear.js` | `EarEngine.kt` | `tests/fixtures/ear_mel_golden.bin` (`<= 1e-4`), `test_ear_beam_and_aug.py` |
| **Read `H=48` Resize & NFC Gate** | `shobdo_read/postprocess.py`, `shobdo/read.py` | `web/src/read_canvas.js`, `read_postprocess.js` | `ReadEngine.kt` | `tests/fixtures/read_canvas_golden.bin` (`<= 1e-4`) |

### 6.3 Fail-Closed Security & Operational Invariants
- **HTTPS Mirror Allowlist (`@shobdo/web`, `@shobdo/node`, `shobdo.hub`):** Strictly permits `https:` on port `443` with zero embedded credentials, `MAX_REDIRECTS = 5`, and exact hostnames `huggingface.co`, `github.com`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`, or validated DNS subdomains of `.hf.co` (blocking SSRF IPs, `http://`, and `file://`).
- **Local OpenAI Server (`shobdo serve`):** Binds by default to `127.0.0.1:8080` (loopback-only) and enforces a fail-closed **`25 MB` (`HTTP 413`)** request body cap across `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/shobdo/sense`, and `/v1/shobdo/read`.
- **Release Bundling (`scripts/export_rambler_bundle.py --include-all`):** Verifies every model shard `< 30,000,000` bytes and emits `rambler_manifest.v2.json` + `SHA256SUMS.txt` verified via `sha256sum -c` in GitHub Actions before publishing to GitHub Releases, PyPI (OIDC trusted publishing), and npm.
