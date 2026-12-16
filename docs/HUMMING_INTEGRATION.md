# Shobdo x Humming Keyboard Offline Integration Contract

This specification defines the exact ONNX Runtime, C-ABI, UniFFI, Android Kotlin, Rust/Tauri, and Browser/WASM integration contract for wiring **Shobdo's** clean-room **Apache-2.0** Bangla models (`< 30 MB` per shard; `~19-24 MB` core ASR/TTS edge footprint) into **`humming-keyboard`** for 100% offline Bangla dictation, transliteration, repair, and speech feedback.

---

## 1. Architecture & Target Footprint Overview

`humming-keyboard` organizes local voice engines behind a uniform synchronous interface across four hosts:
- **Android IME** (`keyboard/app/src/main/kotlin/com/humming/keyboard/LocalEngine.kt`, `VoiceModels.kt`): `LocalEngine`, `CoreLoader`, and `VoiceModel` metadata (`arm64-v8a`, `x86_64`).
- **Tauri Desktop** (`desktop/src-tauri/src/stt.rs`): 16 kHz mono `f32` STT engine with CPU thread clamping (`1..4`) and `decode_lock`.
- **Rust Core & UniFFI / C-ABI** (`core/INTERFACE.md`, `core/src/engine.rs`, `core/src/ffi.rs`): `Engine::transcribe_pcm`, `Engine::dictate`, UniFFI `#[uniffi::export]` bindings, and `tl_*` C ABI.
- **Browser / Playground WASM** (`rust/humming-core/src/wasm.rs`): `wasm_bangla_transliterate`, `wasm_vad_speech_ranges`, `WasmAutocorrect`.

Replacing or augmenting Parakeet (`104-487 MB` downloads, `500-1,300 MB` RAM) with Shobdo's Bangla INT8 ONNX suite yields:

| Shobdo Profile | Included Shards | Total Disk | Target Peak RSS | Latency Target (`1T CPU`) | Primary Humming Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Bangla Dictation Core (`Ear FC22 v1.4`)** | `shobdo-ear-fc22-int8.onnx` (`23.31 MB`) + optional `shobdo-ear-lm-v1.json` (`0.27 MB`) | `23.57 MB` | `~65 MB` | `8.66-13.14 ms` / `320 ms` chunk (`<= 1.5 s` p50 end-of-utterance) | Streaming 16 kHz Bangla + Banglish CTC ASR (`LocalEngine` / `stt.rs`) |
| **Bangla Voice Dual-Bundle (`Voice v2`)** | `shobdo-voice-v2-lite-int8.onnx` (`9.13 MB`) + `shobdo-voice-v2-pro-int8.onnx` (`9.95 MB`) | `19.08 MB` | `~45 MB` | `33.2x` / `23.4x` real-time (`61.4-85.6 ms` for 2 s audio) | Offline 24 kHz `bn-BD` / `bn-IN` TTS feedback & accessibility |
| **Bangla Voice Legacy (`v0.3.0 Lite`)** | `shobdo-voice-lite-v0.1.onnx` (`20.07 MB`) + `.json` sidecar | `20.07 MB` | `~50 MB` | `40.6x` real-time (`46.8 ms` for 1.9 s audio) | Schema-v1 compatible Bangla TTS drop-in |
| **Bangla Script & Repair (`Sense v2` / `v0.3.0`)** | `shobdo-sense-encoder-int8.onnx` (`21.16` / `20.43 MB`) + `shobdo-sense-decoder-int8.onnx` (`26.97` / `26.94 MB`) + tokenizer (`0.32 MB`) | `48.45 MB` (`47.69 MB` v0.3) | `~110 MB` | `72.8-94.8 ms` short phrase (`Beam-1`/`Beam-4`) | Banglish `<bn>`, code-mix `<mix>`, dialect `<dialect>`, ASR repair `<fix>` |

Every shipped ONNX shard passes all universal edge-runtime invariants:
- **Hard size cap:** `< 30,000,000` bytes (`26.97 MB` max shard) for browser WASM `ArrayBuffer`, Android asset packaging, and GitHub Release limits.
- **Universal operator set (IR 8, Opset 17):** `0` `ConvInteger`, `0` `MatMulNBits`, and `0` `SGM` nodes (`DynamicQuantizeLinear` + `MatMulInteger` selective quantization), guaranteeing `onnxruntime` CPU / XNNPACK / WASM parity without NPU-only kernels.

---

## 2. Audio Input & Feature Extraction Contract (`Shobdo Ear`)

`humming-keyboard` captures `16,000 Hz` mono `f32` PCM in `[-1.0, 1.0]` (`core/INTERFACE.md` section 2). To prevent acoustic feature drift against `shobdo_ear/frontend.py` and `web/src/ear_frontend.js`, clients MUST obey this DSP pipeline:

1. **Resampling (when capture rate != `16000 Hz`, e.g., `44.1 kHz` / `48 kHz`):**
   - Use deterministic Hann-windowed sinc FIR resampling (`half_taps = 8`, cutoff `min(1.0, 16000 / src_sr) * 0.95`) matching `shobdo_ear.frontend.resample_fir`.
   - Linear resampling (`humming_core::audio::resample_linear` / `stt::to_16k`) is acceptable as an emergency fallback, though sinc FIR eliminates high-frequency aliasing above 6 kHz.
2. **Silence & Empty Input Gate:**
   - Empty or all-silence buffers return `""` without error (`Engine::transcribe_pcm` semantics). Push-to-talk UX cap remains `60 s`.
3. **80-Bin HTK Log-Mel Spectrogram (`shobdo_ear/frontend.py`):**
   - Pre-emphasis: `y[t] = x[t] - 0.97 * x[t - 1]` (`preemph = 0.97`).
   - STFT framing: `n_fft = 512`, `win_length = 400` (`25 ms`, Hann window), `hop_length = 160` (`10 ms`).
   - Mel filterbank: `80` triangular HTK mel filters over `[0.0 Hz, 8000.0 Hz]`, floor `LOG_FLOOR = 1e-6`, natural log `ln(max(energy, LOG_FLOOR))`.
   - Per-bin normalization: `(mel - mel_mean[80]) * mel_inv_std[80]` loaded from `web/models/shobdo-ear-meta.json`.
   - Padding vector for trailing partial chunks: `(ln(LOG_FLOOR) - mel_mean) * mel_inv_std`.
4. **Streaming Chunk & Cache Tensors (`shobdo-ear-fc22-int8.onnx`):**
   - Chunk size: `chunk_mel_frames = 32` (`320 ms` = `5,120` samples at `16 kHz`), `left_context_frames = 64`.
   - Model inputs (all `float32`, `batch = 1`):

| Input Tensor Name | Shape | Initial Value / Carry-Over Rule |
| :--- | :--- | :--- |
| `mel` | `[1, 32, 80]` | Normalized 32-frame log-mel chunk (right-padded on final partial chunk) |
| `cache_k` | `[14, 1, 4, 64, 64]` | Zero-initialized on stream start; updated from `next_cache_k` |
| `cache_v` | `[14, 1, 4, 64, 64]` | Zero-initialized on stream start; updated from `next_cache_v` |
| `cache_conv` | `[14, 1, 256, 8]` | Zero-initialized on stream start; updated from `next_cache_conv` |
| `cache_len` | `[1]` | Zero-initialized on stream start; updated from `next_cache_len` |
| `cache_s1` | `[1, 1, 2, 80]` | Zero-initialized on stream start; updated from `next_cache_s1` |
| `cache_s2` | `[1, 128, 2, 40]` | Zero-initialized on stream start; updated from `next_cache_s2` |
| `cache_s3` | `[1, 128, 2, 20]` | Zero-initialized on stream start; updated from `next_cache_s3` |

   - Model outputs: `log_probs` (`[1, 4, 1025]`, `8x` subsampling -> `4` CTC frames per `320 ms` chunk) plus `next_cache_k`, `next_cache_v`, `next_cache_conv`, `next_cache_len`, `next_cache_s1`, `next_cache_s2`, `next_cache_s3`.
   - Total carry-over cache memory: `1.01 MB` (FP16) / `~2.02 MB` (FP32), enabling zero-recomputation streaming partials while keeping `CoreLoader` RSS under `~65 MB`.

5. **Voice TTS Output Contract (`Shobdo Voice`):**
   - Output waveform: mono `float32` PCM in `[-1.0, 1.0]` at `24,000 Hz` (`hop = 256`, `durations` frame counts output alongside `audio`).
   - Inputs: `tokens` (`int64[1, T]`), `weight` (`int64[1, T]`), `voice` (`int64[1]`), `speed` (`float32[1]`), `pitch_shift` (`float32[1]`), `pitch_range` (`float32[1]`).

---

## 3. ONNX Runtime C-ABI, UniFFI, sherpa-onnx & WASM Contracts

### 3.1 `sherpa-onnx 1.13.8` vs Direct ONNX Runtime (`ort` / ORT C-API)

`humming-keyboard` currently wraps `com.k2fsa.sherpa.onnx.OfflineRecognizer` on Android (`LocalEngine.kt`) and `sherpa_onnx::OfflineRecognizer` on Desktop (`stt.rs`):
- **Why direct ORT is primary for `shobdo-ear-fc22-int8.onnx`:** `sherpa-onnx 1.13.8`'s `OfflineNemoEncDecCtcModelConfig` requires a stateless NeMo-CTC ONNX signature (`audio_signal`, `length`), whereas `shobdo-ear-fc22-int8.onnx` exports a stateful 7-cache causal FastConformer (`mel` + `cache_*` -> `log_probs` + `next_cache_*`) for true `320 ms` incremental streaming.
- **Recommended Humming Integration Path (Direct ONNX Runtime behind `LocalEngine` / `Engine`):** Implement `ShobdoEarLocalEngine : LocalEngine` in Android Kotlin (`com.microsoft.onnxruntime:onnxruntime-android`) and a sibling `ShobdoEngine` in Rust (`ort` crate / `onnxruntime` C-API) exposing the exact `LocalEngine` / `Engine` methods (`transcribe`, `dictate`, `cleanup`, `warmup`, `close`).
- **`sherpa-onnx` Vocabulary Bridge (`tokens.txt`):** If exporting a stateless offline CTC wrapper or integrating with `sherpa-onnx` token decoders, generate `tokens.txt` deterministically from `shobdo-ear-meta.json`'s `pieces` array (`1,025` entries, `blank_id = 0`, `unk_id = 1`, 24 pinned Banglish seeds):
  ```text
  <blank> 0
  <unk> 1
  office 2
  meeting 3
  ...
  ```
  Always pass `FeatureConfig(sampleRate = 16000, featureDim = 80)` and set `VoiceModels.englishCleanup("shobdo-bn") == false` so English filler/command rules (`um`, `uh`, `period`) do not corrupt Bengali output.

### 3.2 C-ABI Contract (`core/INTERFACE.md` Compatibility)

Hosts linking `humming-core` or a shared C library wrap Shobdo ONNX Runtime sessions (`CPUExecutionProvider`, `intra_op_num_threads = clamp(cores, 1, 4)`, `inter_op_num_threads = 1`) behind an opaque handle matching `tl_*` lifecycle conventions:

```c
#include <stddef.h>
#include <stdint.h>

typedef struct shobdo_ear_engine shobdo_ear_engine_t;

// Load shobdo-ear-fc22-int8.onnx + shobdo-ear-meta.json (+ optional shobdo-ear-lm-v1.json).
// Returns NULL on SHA-256 mismatch or ORT initialization failure.
shobdo_ear_engine_t* shobdo_ear_new(
    const char* model_dir,
    const char* expected_sha256, // 64-char hex; fail closed if non-matching
    int32_t threads,             // 0 -> min(4, perf_cores); 1 is optimal on edge CPUs
    int32_t beam_size            // default 8; 1 = greedy
);

// Decode 16 kHz mono float32 PCM [-1.0, 1.0]. Thread-safe via internal mutex.
// Returns 0 on success; *out_json contains {"text", "stt_ms", "audio_ms", "beam_size"}.
int32_t shobdo_ear_transcribe_pcm(
    shobdo_ear_engine_t* engine,
    const float* samples,
    size_t num_samples,
    uint32_t sample_rate,
    char** out_json
);

// Incremental streaming API (maps to Engine::start_stream() post-M1 contract):
typedef struct shobdo_ear_stream shobdo_ear_stream_t;
shobdo_ear_stream_t* shobdo_ear_stream_new(shobdo_ear_engine_t* engine);
int32_t shobdo_ear_stream_accept_pcm(shobdo_ear_stream_t* st, const float* samples, size_t n, uint32_t sr);
int32_t shobdo_ear_stream_partial_utf8(shobdo_ear_stream_t* st, char** out_text);
int32_t shobdo_ear_stream_finish_json(shobdo_ear_stream_t* st, char** out_json);

void shobdo_string_free(char* s);
void shobdo_ear_stream_free(shobdo_ear_stream_t* st);
void shobdo_ear_free(shobdo_ear_engine_t* engine);
```

### 3.3 Android Kotlin (`LocalEngine` & `CoreLoader`) & Memory Trim

- **Model Registry Entry (`VoiceModels.kt`):**
  - `id = "shobdo-bn"`, `minRamMb = 1000`, `ramMb = 65` (fits low-RAM Android devices blocked from Parakeet 110M `minRamMb = 2500` / `ramMb = 500` and 0.6B `minRamMb = 5500`).
  - `englishCleanup(id)` returns `false` when `id == "shobdo-bn"`.
- **Thread Policy:** Call `CoreLoader.threads()` (`1..4` big cores; note `shobdo` 1T CPU benchmarks show `1` intra-op thread eliminates thread-pool contention overhead on `< 30 MB` INT8 graphs).
- **Lifecycle Trim:** Honor `CoreLoader.releaseIfIdle()` on `TRIM_MEMORY_RUNNING_LOW` (`level >= 10`) so IME memory drops back below Android keyboard extension caps immediately when idle.

### 3.4 Browser & Desktop WASM Contract (`onnxruntime-web` + `humming-core/wasm.rs`)

- **Audio & ASR in WASM:** Run `web/src/ear_frontend.js` (`resampleFir`, `extractLogMel`, `ctcPrefixBeamDecode`, `rescoreCtcBeamHypotheses`) + `web/src/onnx_ear.js` against `onnxruntime-web` WASM SIMD (`executionProviders: ["wasm"]`, `numThreads = 1`) after SHA-256 verification via `web/src/model_store.js`.
- **Bangla Transliteration & Cleanup Bridge:**
  - `rust/humming-core/src/wasm.rs` provides `wasm_bangla_transliterate(latin)` for zero-latency deterministic typing previews and `wasm_vad_speech_ranges(...)` for energy-based VAD trimming before running `EarONNX`.
  - When neural Banglish->Bangla, `<mix>` code-mixed formatting, or ASR `<fix>` correction is requested in browser/desktop JS, invoke `web/src/onnx_sense.js` (`SenseONNX`) and gate `<fix>` rewrites through `web/src/repair_guard.js` (`CalibratedRepairGuard`, `tau = 0.60`, `rho = 0.08`, length ratio `[0.75, 1.30]`) so uncertain ASR edits bypass Sense instead of hallucinating.

---

## 4. Tokenizer, Unicode NFC & Phonology Parity Contract

Cross-runtime determinism across Python (`shobdo`), JavaScript/WASM (`web/src/*`, `@shobdo/phonology`), Rust (`humming-core`), and Android Kotlin (`BanglaPhonology.kt`) relies on four fail-closed invariants:

1. **Unicode NFC & Bengali Nukta Canonicalization:**
   - Every decoded ASR (`Ear`), neural rewrite (`Sense`), and normalization output MUST apply `NFC` normalization and compose decomposed Bengali nukta pairs (`\u09a1\u09bc -> \u09dc` `ড়`, `\u09a2\u09bc -> \u09dd` `ঢ়`, `\u09af\u09bc -> \u09df` `য়`) and preserve `র\u200d\u09cdয` (`RY_SEQ`) while stripping stray ZWJ/ZWNJ and BiDi format controls.
   - Reference decoders: `SenseONNX._decode_sp` (`shobdo/__init__.py`) and `decodeSentencePiece` (`web/src/sense_frontend.js`).
2. **Ear Tokenizer (`shobdo-ear-meta.json` / `shobdo-ear-vocab.json`):**
   - `1,025`-piece Unigram SentencePiece vocabulary (`blank_id = 0`, `unk_id = 1`, `character_coverage = 0.9997`, `normalization_rule_name = "identity"`), including 24 pinned English/Banglish tokens (`office`, `meeting`, `WhatsApp`, `PDF`, `laptop`, `email`, `phone`, `project`, `deadline`, `server`, `deploy`, `browser`, `download`, `upload`, `hospital`, `doctor`, `school`, `college`, `university`, `ticket`, `bank`, `card`, `order`, `delivery`).
   - Decode with CTC Prefix Beam-8 (`beam_size = 8`) and optional two-pass N-best rescoring (`shobdo-ear-lm-v1.json`, `lm_weight = 0.10`, `word_bonus = 0.20`).
3. **Sense Tokenizer (`shobdo-sense-tokenizer.json`):**
   - `8,192`-piece SentencePiece target vocabulary (`pad_id = 0`, `bos_id = 0`, `eos_id = 1`, `unk_id = 2`), paired with source frontend `schema = 1` (`187` symbols, `v0.3.0`) or `schema = 2` (`197` symbols, `v1.0.0`, 10 modes: `<bn>`, `<mix>`, `<dialect>`, `<fix>`, `<roman>`, `<norm>`, `<g2p>`, `<en>`, `<register>`, `<punct>`).
   - For `<mix>` mode, apply `mix_latin_bias_ids(..., mix_bias = 1.5)` on decoder logits to preserve English terms verbatim.
4. **Voice Phonology Schema Fingerprints & 122-Case Golden Parity Oracle:**
   - Before opening any Voice `InferenceSession`, hosts MUST verify `frontend_fingerprint` from the model's JSON sidecar:
     - **Schema v1 (`46` symbols, `v0.3.0`):** `c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d`
     - **Schema v2 (`67` symbols, `v1.0.0`, append-only):** `ebda3248dd817da20ecc2a4d0dfe6332c6942b556e6dd67c19465d8606ae66dd`
   - Any Voice `phonemize` / normalizer change across `shobdo_voice/text.py` and `web/src/phonology.js` MUST pass:
     - `tests/fixtures/phonology_parity_golden.json` (`122` cases across 10 categories: `conjuncts`, `hasant`, `nukta`, `chandrabindu`, `khanda_ta_visarga`, `schwa_harmony_v2`, `numbers_numerals`, `banglish_codemix`, `punctuation`, `edge_strings`),
     - `python3 scripts/verify_js_parity.py`, and
     - `pytest -v tests/test_phonology_parity_golden.py` asserting byte-for-byte equality on `normalized`, `symbols`, `ids`, `weights`, `unknown`, `word_to_phonemes`, `trace_text`, and `split_utterances`.

---

## 5. Verified Model SHA-256 Checksums & Colab x86_64 Smoke Measurements

All artifacts below were cryptographically verified (SHA-256) and executed under real `onnxruntime 1.32.0` (`CPUExecutionProvider`, `threads = 1`) on Colab `x86_64` (Python `3.13.18`):

### 5.1 Artifact Checksums (`v1.0.0` Primary & `v0.3.0` GitHub Release)

| Release | Artifact File | Exact Bytes | Verified SHA-256 |
| :--- | :--- | ---: | :--- |
| `v1.0.0` | `shobdo-ear-fc22-int8.onnx` | `23,306,086` | `67e1f130f4417a85f4e35056cafd88909cab18a5b91abfa2322c40dbc92c08ca` |
| `v1.0.0` | `shobdo-voice-v2-lite-int8.onnx` | `9,130,998` | `2946f113640dabec5bfba4ae7adc8b9b9293a126f29de97d2a49a0371226ff96` |
| `v1.0.0` | `shobdo-voice-v2-pro-int8.onnx` | `9,947,394` | `6906382c533032c41e6b5534f85f6d8fd27d6657b0e0e92eff33180ced56ec2f` |
| `v1.0.0` | `shobdo-sense-encoder-int8.onnx` | `21,157,960` | `50a59fad971c9550c1cf7146dc32755a5bccb149416423161f85f98425a4858e` |
| `v1.0.0` | `shobdo-sense-decoder-int8.onnx` | `26,973,260` | `5967d669c41f941aef7eb874ee1397c67a7ecc0b83686743a55b3179f7a1b3a3` |
| `v0.3.0` | `shobdo-sense-encoder-int8.onnx` | `20,430,574` | `925845597ce957fc624a1c3a87f6e5a7d69f2dc84431c9809a8a43c0d76640ab` |
| `v0.3.0` | `shobdo-sense-decoder-int8.onnx` | `26,942,646` | `ea90edc59ebff74d902d318832247bb5cf325338cf0c5b959cc44be7e0b1470f` |
| `v0.3.0` | `shobdo-sense-tokenizer.json` | `310,395` | `4a638f3efcc81f64f19142d0c263c4cdb9a0559fb2d0517076185af0bdc08d08` |
| `v0.3.0` | `shobdo-sense-meta.json` | `4,311` | `d88e6af33baa4ff037ffcbb6971f75eacb63a2ee247fb194a32e8d4e0e1d5056` |
| `v0.3.0` | `shobdo-voice-v0.1.onnx` | `22,549,382` | `9c2fa63905a434b3a9507edfd9118d153f1824a89929054fc4cfd3a57121ef78` |
| `v0.3.0` | `shobdo-voice-v0.1.json` | `922` | `267117ac698b9079b28db862d7288a72b040d622561737cc1a5702ad401b0fc2` |
| `v0.3.0` | `shobdo-voice-lite-v0.1.onnx` | `20,070,891` | `2678eba9a9b001fab2e5426828b83cdac9075a0b96c228f25984b54f18b12425` |
| `v0.3.0` | `shobdo-voice-lite-v0.1.json` | `921` | `0de57a28e31c942d3b5643a4e4c691aa6b4dbfd94404648754816ec8cb5abbff` |

### 5.2 Measured `onnxruntime` 1T CPU Smoke Latencies & Targets

- **Ear FC22 Streaming ASR (`shobdo-ear-fc22-int8.onnx`):**
  - `[1, 32, 80]` `320 ms` mel chunk -> `[1, 4, 1025]` `log_probs`: **`14.25 ms`** cold / **`13.14 ms`** warm (5-run average, RTF `~0.041`, `~24.4x` RT on single Colab vCPU; shipped benchmark target `8.66 ms` / `36.5x` RT).
  - End-to-end 24 kHz Voice audio (`1,930.7 ms`) -> Hann-sinc FIR resample to 16 kHz -> streaming chunk loop -> Beam-8 CTC decode: `"আমি বাংলাই গান গাই"` in **`1,605.37 ms`** total (with incremental streaming during capture, finalization after hotkey release adds only the tail `<= 320 ms` chunk + beam merge, staying well inside Humming's `<= 1.5 s` p50 gate).
- **Sense INT8 Split Encoder/Decoder:**
  - `v0.3.0` encoder tensor pass (`src_ids [1, src_len]`, `src_feats [1, src_len, 20]`, `src_mask [1, src_len]`): **`49.36 ms`** (`cross_*` `[1, 6, 21, 64]`).
  - `v0.3.0` `<bn>` greedy **`72.82 ms`** / Beam-4 **`85.29 ms`** -> `"আমি বাংলায় গান গাই"`; `<mix>` greedy **`110.13 ms`** / Beam-4 **`126.47 ms`** -> `"কাল আমার office-এ meeting আছে।"`; `<dialect>` Beam-4 **`156.81 ms`** -> `"[Sylhet] আপনি কেমন আছেন? | How are you?"`; `<fix>` Beam-4 **`121.85 ms`** -> `"আমি আজ সকালে বাড়ি যাব কালকে।"`.
  - `v1.0.0` `<bn>` Beam-4 **`94.83 ms`** -> `"আমি বাংলায় গান গাই"`.
- **Voice TTS (`24,000 Hz` output on `"আমি বাংলায় গান গাই।"`):**
  - `v1.0.0` Voice v2 Lite (`9.13 MB`): `48,896` samples (`2.037 s`) in **`61.41 ms`** (**`33.18x` RT**).
  - `v1.0.0` Voice v2 Pro (`9.95 MB`): `48,128` samples (`2.005 s`) in **`85.64 ms`** (**`23.42x` RT**).
  - `v0.3.0` Voice Full (`22.55 MB`): `46,336` samples (`1.931 s`) in **`63.37 ms`** (**`30.47x` RT**).
  - `v0.3.0` Voice Lite (`20.07 MB`): `45,568` samples (`1.899 s`) in **`46.77 ms`** (**`40.59x` RT**).

### 5.3 Fail-Closed Download & Integrity Rules

Mirror `shobdo/hub.py` and `web/src/model_store.js`:
1. Allow downloads ONLY from pinned HTTPS origins (`github.com`, `huggingface.co`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`, `*.hf.co`) with redirect-hop validation.
2. Stream downloads to `<artifact>.part`, enforce `bytes <= 30,000,000`, verify `SHA-256` against `shobdo/registry.v2.json` or `SHA256SUMS.txt` before atomic rename, and reject any session load on hash or `frontend_fingerprint` mismatch.
