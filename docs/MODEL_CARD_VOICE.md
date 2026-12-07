---
language:
- bn
license: apache-2.0
library_name: onnxruntime
tags:
- text-to-speech
- tts
- bangla
- bengali
- source-filter
- onnx
- webassembly
- edge-ai
- acoustic-attention-paradox
datasets:
- SPRINGLab/IndicTTS_Bengali
base_model:
- n4ze3m/tiny-voca
metrics:
- cer
- wer
- per
---

# Model Card for Shobdo Voice (Full & Pruned Lite)

Shobdo Voice is an open-source, ultra-compact **24 kHz Bengali neural text-to-speech (TTS)** model family built for 100% local single-thread CPU, browser WebAssembly (`onnxruntime-web`), and mobile execution without a neural vocoder. Every figure below is taken verbatim from committed evaluation telemetry ([`web/assets/metrics.json`](../web/assets/metrics.json) and [`web/assets/inside_data.json`](../web/assets/inside_data.json)).

## Model Details

### Model Description

| Property | Shobdo Voice Full (`shobdo-voice-v0.1.onnx`) | Shobdo Voice Pruned Lite SE-FiLM (`shobdo-voice-lite-v0.1.onnx`) |
| :--- | :--- | :--- |
| **Status** | Released & verified (`v0.3.0`, 24.6k GAN SWA validation-gated; v0.1 20k ablations preserved) | Released & verified (`v0.3.0`, warm-pruned from 24.6k Full + 6k steps on 71.5% corpus, validation-gated) |
| **Parameters** | **4,531,531** (`4.53M`) | **3,936,571** (`3.94M`, base pruned `3.79M` + dilated DW-conv + masked global SE FiLM) |
| **Acoustic Self-Attention** | 5 blocks (`741,120` QKV/Out params = `16.4%` of total) | **0 blocks** (all 5 acoustic attentions + `norm1` removed) |
| **On-Disk ONNX Size** | **22.55 MB** (`22,549,382` bytes, FP32; Safe-INT8 `9.84 MB` `-56.4%`) | **20.07 MB** (`20,070,891` bytes, FP32; Safe-INT8 `9.37 MB` `-53.3%`) |
| **1-Thread CPU Speed** | **34.7x real-time** (`17.78 s` audio in `0.513 s`; 4T `11.9x`) | **45.3x real-time** (`17.70 s` audio in `0.391 s`, `+31%` faster; 4T `15.8x`) |
| **Sample Rate / Hop** | 24,000 Hz mono / hop 256 (93.75 frames/s) | 24,000 Hz mono / hop 256 (93.75 frames/s) |
| **Voices** | `female`, `male` (`bn-IN` studio speakers) | `female`, `male` (`bn-IN` studio speakers) |
| **Max Input / Output** | `512` phoneme tokens / `3,000` frames (`32.0 s`) | `512` phoneme tokens / `3,000` frames (`32.0 s`) |
| **License** | Apache-2.0 | Apache-2.0 |

- **Developed by:** Muhib Karim (`muhib-karim`)
- **Derived from:** `n4ze3m/tiny-voca` (Apache-2.0) architecture and English base weights (`tiny-voca.pt`), adapted via the cross-lingual articulatory transplant and zero-retrain DSP `Polish` methodology pioneered by `77ethers/alpa` (Apache-2.0).
- **Frontend:** Deterministic 46-symbol Standard Colloquial Bengali phonological front-end (`shobdo_voice/text.py` and `web/src/phonology.js`, verified 100% bit-for-bit identical in CI; fingerprint `c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d`).
- **SHA-256 (`web/models/shobdo-voice-v0.1.onnx`):** `9c2fa63905a434b3a9507edfd9118d153f1824a89929054fc4cfd3a57121ef78`
- **SHA-256 (`web/models/shobdo-voice-v0.1.json`):** `267117ac698b9079b28db862d7288a72b040d622561737cc1a5702ad401b0fc2`
- **SHA-256 (`web/models/shobdo-voice-lite-v0.1.onnx`):** `2678eba9a9b001fab2e5426828b83cdac9075a0b96c228f25984b54f18b12425`
- **SHA-256 (`web/models/shobdo-voice-lite-v0.1.json`):** `0de57a28e31c942d3b5643a4e4c691aa6b4dbfd94404648754816ec8cb5abbff`
- **SHA-256 (`web/models/shobdo-voice-v2-lite-int8.onnx`, `9.13 MB`, v2.0 Lite Safe-INT8):** `2946f113640dabec5bfba4ae7adc8b9b9293a126f29de97d2a49a0371226ff96`
- **SHA-256 (`web/models/shobdo-voice-v2-lite-int8.json`):** `d9488af5839c14865343e9c45ad14b9490eca3673c14c4c6fe5fcf4c79e2185b`
- **SHA-256 (`web/models/shobdo-voice-v2-pro-int8.onnx`, `9.95 MB`, v2.0 Pro-A SF+ Safe-INT8):** `6906382c533032c41e6b5534f85f6d8fd27d6657b0e0e92eff33180ced56ec2f`
- **SHA-256 (`web/models/shobdo-voice-v2-pro-int8.json`):** `f0b556635a6f63b7a369862e9c28937b2500457aa08e288d61f5001a29e3561c`

### Architecture & Phonological Front-End

Shobdo Voice replaces heavy neural upsampling vocoders with a compact **feed-forward RoPE Transformer + Depthwise Conv1d** backbone (`channels=192`, `heads=4`, `feedforward=640`, `kernel=7`) driving a **25,862-parameter source-filter head**:

1. **Bengali Phonology Front-End (`46` symbols):**
   - Models Standard Colloquial Bengali (`চলিৎ বাংলা`) rather than literal Sanskritic spelling: word-final and medial schwa deletion (`অ-লোপ`), progressive vowel harmony (`অ -> ও` before high vowels `ই/ঈ/উ/ঊ` and `ক্ষ/জ্ঞ`), front-low `এ -> অ্যা` (`E`) lowering, conjunct/phala assimilation (`ক্ষ`, `জ্ঞ`, `হ্ম`, `হ্য`, `য-ফলা`, `ব-ফলা`, `ম-ফলা`), Bengali/ASCII numeral expansion, and Hayes & Lahiri (1991) prosodic prominence mapped to 3-level `syllable_weight` (`0` none, `1` light, `2` heavy/word-initial/closed coda).
   - **Inventory:** `5` specials (`<pad>`, `<bos>`, `<eos>`, `<sp>`, `<unk>`), `5` punctuation tokens (`,`, `?`, `!`, `|`, `||`), `9` oral vowels/diphthongs (`O o a i u e E oi ou`), `7` phonemic nasalized vowels (`O~ o~ a~ i~ u~ e~ E~`), and `20` consonants (`k g N c j w q R t d n p b m y r l S s h`; aspirated stops decomposed as `stop + h`).
2. **Acoustic Backbone:** 4-block token encoder -> 2-layer Conv1d duration & pause predictor (`predictor_channels=128`) -> length expansion -> 2-block frame prosody stack (predicting log-F0, voicing logit, and log-RMS energy) -> 5-block frame acoustic stack (Full: RoPE attention + depthwise Conv1d + FFN; Pruned Lite SE-FiLM: depthwise Conv1d + zero-init parallel dilated depthwise Conv1d `(2,4,8,4,2)` + zero-init O(T) masked utterance-global SE FiLM + FFN, zero acoustic self-attention).
3. **Source-Filter Head & Bangla DSP `Polish`:**
   - Two linear projections predict `80` causal + `16` anti-causal harmonic cepstral coefficients (plus 2 sub-frame gains, `synth_fft=512`, `synth_hop=128`) and `32` noise cepstral coefficients (plus 4 sub-frame gains, `noise_fft=256`, `noise_hop=64`), shaping a band-limited pulse train (`harmonic_limit=0.47`) and breath noise directly in STFT space.
   - **Bangla DSP `Polish` (zero-retrain inference DSP, baked into the exported ONNX graph):** replaces high-frequency pulse harmonics with power-matched noise per phoneme class (sibilants/affricates `শ/ষ/স/চ` use full-band noise; stops use pulses below `1000.0 Hz`; open sonorants use pulses below `4500.0 Hz`), applies triangular 3-frame pitch smoothing (`pitch_smooth=3`), sharpens open-sound cepstral detail by `1.6x` across bins `8..40` with 4-band energy restoration, caps vowel noise `-15.0 dB` below the harmonic branch, and applies a `+4.0 dB` treble shelf (`2-5 kHz`).

### Shobdo Voice v2.0 Full Multi-Locale Release Telemetry (`results/telemetry/voice_v2.json`)

Shobdo Voice v2.0 extends the shipped v0.3 architecture for bilingual `BN+EN` and multi-locale (`bn-IN` + `bn-BD`) edge synthesis without breaking v0.3 compatibility:

- **Append-Only 67-Symbol Bilingual Schema (`schemas/symbols.json`) + 10-Stage `shobdo_norm`:** Freezes v1 IDs `0..45` as an exact prefix and appends `18` English phones warm-started from `n4ze3m/tiny-voca` (`46..63`) plus nasal diphthongs `oi~`, `ou~` and `<br>` (`64..66`), paired with deterministic normalization for South-Asian numbers, Taka currency, dates, units, abbreviations, and Latin loanwords.
- **Multi-Locale FiLM & Hard-Contrast Objectives:** Trained on **`10,582` accepted utterances (`18.69 h`, `4` voices: `in_male` 5,145, `in_female` 3,483, `bd_female` 1,467, `bd_male` 487)** from clean-room `SPRINGLab/IndicTTS_Bengali` + `SUBAK.KO` (`CC-BY-4.0`) on **NVIDIA L4 (`10,091.5 s`)** with `SpeakerBalancedBucketSampler`, Nasal-band (`N=2048`) and Retroflex-Flap (`256/64`) spectral losses, contrastive minimal-pair margin, streaming clause chunking with 16 ms crossfade, and SSML-Lite (`<prosody>`, `<break>`, `<emphasis>`).
- **Safe-INT8 Selective Quantization:** Pins all **`6`** DSP vocoder projection nodes in FP32 while quantizing transformer/predictor linear layers to per-channel INT8 with near-zero PER drift (`+0.03%` Pro-A, `+0.08%` Lite).

| Voice v2 Track / Metric | Trained NVIDIA L4 Full Multi-Locale Telemetry (`voice_v2.json`) | Notes & Honest Audit |
| :--- | :--- | :--- |
| **`Lite v2` (`shobdo-voice-v2-lite-int8.onnx`)** | **`3,967,933`** (`3.97M`) params · Safe-INT8 **`9.13 MB`** (`6` DSP ops FP32) · **`43.7x`** 1T CPU RTF · Safe-INT8 `ΔPER` **`+0.08%`** | `in_male` **`7.43%` PER** (`9.87%` CER), `in_female` **`9.75%` PER** (`13.07%` CER); `whisper-large-v3-turbo` (`n=64`) **`14.28%` PER**; DTW `mcd13=31.31 dB`, `mel_l1=0.891`, `dur_mae=10.95%` |
| **`Pro-A SF+` (`shobdo-voice-v2-pro-int8.onnx`)** | **`4,640,469`** (`4.64M`) params · Safe-INT8 **`9.95 MB`** (`6` DSP ops FP32) · **`29.7x`** 1T CPU RTF · Safe-INT8 `ΔPER` **`+0.03%`** | `in_male` **`6.87%` PER** (`10.05%` CER, beats v0.2!), `in_female` **`8.75%` PER** (`12.02%` CER), `bn-IN` mean **`7.81%` PER**; DTW `mcd13=31.42 dB`, `mel_l1=0.909`, `f0_err=1.45 st` |
| **Phonology v2.0 + `shobdo_norm` Alignment Lift (`n=240`)** | Acceptance **`75.83% -> 78.75%`** (`+2.92%`, 95% CI `[+0.42%, +5.83%]`); mean token prob `0.6232 -> 0.6311` (`p=0.001`) | Verified on real held-out recordings |
| **Voice v2 Mechanistic Interpretability (`n=60` lesions)** | Baseline **`6.21%` PER** (`retroflex_d 88.24%`); mute encoder attn -> `retroflex_d` drops **`-35.30 pp` (`52.94%`)**; mute acoustic 1–3 Conv+FFN -> PER **`10.93%`** (`+4.72 pp`) | Effective rank (`voice_v2_verification`): `vocoder.harmonic.weight` **`71.8%`** (`70.4/98`), encoder expand **`92.6%–93.3%`** |
| **Untruncated 4-Speaker `BanglaASR` Re-Eval (`max_new_tokens=440`, `N=160` = 40/voice, `voice_v2_reeval.json`)** | **Pro-A SF+ Safe-INT8 (`9.95 MB`): `5.00%` PER** (`bn-IN 5.13%`, **`bn-BD 4.92%`**; `bd_female 3.17%`, `in_male 4.77%`, `in_female 5.48%`, `bd_male 6.74%`) · **Lite v2 Safe-INT8 (`9.13 MB`): `6.02%` PER** (`bn-IN 5.87%`, **`bn-BD 6.12%`**; `bd_male 4.88%`, `in_male 5.41%`, `in_female 6.32%`, `bd_female 7.29%`) | **Human Studio Reference (`IndicTTS` + `SUBAK.KO`, same 160 sentences): `10.54%` PER** (`bn-IN 6.72%`, `bn-BD 12.84%`). Both Safe-INT8 models beat human speech on all 4 voices once the Wave A `max_new_tokens=160` truncation bug is fixed! On secondary `whisper-large-v3-turbo` (`N=160`), Lite v2 (`36.19%`) also outperforms Human (`42.92%`), while Whisper frequently code-switches into Devanagari script on Bengali speech. |

---

## Uses

### Direct Use

- **Offline / privacy-preserving Bengali TTS** inside static web apps (WebAssembly via `web/src/onnx_voice.js`), local Python scripts (`shobdo.VoiceONNX` / `shobdo-voice`), accessibility readers, and edge/Android deployments.
- **Chained Banglish-to-Speech pipelines** by passing `Shobdo Sense` output directly into `Shobdo Voice` (`examples/end_to_end_banglish_to_speech.py`).
- **Phonological and mechanistic interpretability research** on Bengali schwa deletion, articulatory embedding transfer, and sublayer redundancy in lightweight TTS models.

### Out-of-Scope Use

- **Voice cloning or speaker impersonation:** Legacy v0.3 models are restricted to two fixed `bn-IN` studio voices (`female`, `male`), and Voice v2.0 (`shobdo-voice-v2-{lite,pro}-int8.onnx`) is restricted to four fixed studio voices (`in_female`, `in_male`, `bd_female`, `bd_male`) from CC-BY-4.0 public corpora with no zero-shot voice cloning encoder.
- **Unseen regional dialect accent synthesis:** Voice v2.0 covers Standard Indian Bengali (`bn-IN`) and Standard Bangladeshi Bengali (`bn-BD`); informal sub-regional dialect accents (e.g., Sylheti or Chittagonian speech prosody) are outside the training distribution.
- **Real-time music singing or multi-speaker expressive audiobook acting:** Prosody is trained on neutral studio read speech.

---

## Training Data & Preprocessing

### Corpus & Upstream `gender='male'` Metadata Bug Fix

Shobdo Voice is trained exclusively on [`SPRINGLab/IndicTTS_Bengali`](https://huggingface.co/datasets/SPRINGLab/IndicTTS_Bengali) (**CC-BY-4.0**, 16 Parquet shards, 12,852 raw studio utterances; ~10.05 h male, ~5.01 h female).

- **Upstream metadata bug discovered and fixed (`shobdo_voice/indictts.py`):** Every single one of the `12,852` Parquet rows in upstream `SPRINGLab/IndicTTS_Bengali` has `gender='male'` in its metadata column even though `utterance_id` distinguishes `train_bengalifemale_*` and `train_bengalimale_*`. Shobdo recovers true speaker labels strictly from `utterance_id`.
- **Leakage-free splitting:** `296` utterances containing non-Bengali characters are filtered out, leaving `12,556` clean recordings resampled to 24 kHz (`PEAK=0.95`). Splits are assigned deterministically via SHA-256 hash of normalized sentence text (`validation_permille=40`, `test_permille=40`) so no sentence ever appears in both training and evaluation across speakers:
  - **Train:** `11,562` clips (`6,000` female, `5,562` male)
  - **Validation:** `489` clips (`237` female, `252` male)
  - **Test:** `505` clips (`276` female, `229` male)

### Forced Alignment Yield (`22.9% -> 71.5%`)

Token durations are extracted offline via CTC forced alignment using `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0, revision `ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4`; no aligner weights enter released models) under identical QC gates (`max_weak_phone_fraction=0.25`, `min_token_probability=0.5`, `max_phone_frames=70`, `min_vowel_voiced=0.5`, `4.0-30.0` phones/s):

| Split | Total Clean Clips | Literal Grapheme G2P (`naive`) | Shobdo Phonology v0.1 | Shobdo Phonology v0.2 (11 new rules) | Relative Yield vs Naive |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Train | 11,562 | 2,647 (`22.9%`) | 7,176 (`62.1%`) | **8,270 (`71.5%`)** | **3.12x** |
| Validation | 489 | 122 (`24.9%`) | 315 (`64.4%`) | **364 (`74.4%`)** | **2.98x** |
| Test | 505 | 118 (`23.4%`) | 317 (`62.8%`) | **363 (`71.9%`)** | **3.08x** |

---

## Training Procedure

### Articulatory Transplant from `n4ze3m/tiny-voca`

Rather than training from scratch, Shobdo Voice transplants `tiny-voca.pt`'s 4.53M English weights (`shobdo_voice/transplant.py`) into the 46-symbol Bengali inventory and seeds English-absent Bengali contrasts via linear articulatory mixtures:

- **Retroflex stops:** `ট` (`w`) = `0.70 * t + 0.30 * ɹ`; `ড` (`q`) = `0.70 * d + 0.30 * ɹ`
- **Retroflex flap:** `ড়` (`R`) = `0.60 * ɾ + 0.40 * ɹ`
- **Nasalized vowels (`ঁ`):** `O~..E~` = `0.75 * oral_vowel + 0.25 * ŋ`
- **Prosodic weights:** `syllable_weight` rows `(0, 1, 2)` initialized from `tiny-voca`'s `stress.weight` indices `(0, 0, 1)`.

For **Pruned Lite**, `shobdo_voice.transplant --no-acoustic-attention` drops all `acoustic_stack.blocks.*.attention.*` and `acoustic_stack.blocks.*.norm1.*` tensors at Step 0 while preserving every other transplanted tensor.

### Optimization & Adversarial GAN Stages

- **Stage 1 (Spectral + Prosody, `shobdo_v01`):** `10,000` steps (`821.5 s` elapsed; `batch_frames=8000`, `max_batch=24`, `lr=3e-4`, `warmup=150`, teacher-forcing prosody hold `300` + ramp `300`), optimizing duration, pause BCE, F0 L1 + global-variance pitch spread, voicing BCE, energy L1, auxiliary mel head, and multi-resolution STFT + Slaney log-mel losses (`shobdo_voice/train.py`).
- **Stage 2 (Adversarial Waveform GAN, `shobdo_v02_gan`):** Resumed from Stage 1 for `10,000 -> 20,000` steps (`2,060.9 s` elapsed) adding 8 training-only critics (`5` Multi-Period discriminators `periods=(2, 3, 5, 7, 11)` + `3` Multi-Resolution Spectrogram discriminators `((512, 128), (1024, 256), (2048, 512))`) with dynamic gradient-norm matching (`gan_ratio`) so adversarial gradients stay balanced against spectral reconstruction.

---

## Evaluation

### 1. Primary Independent ASR Evaluation (`bangla-speech-processing/BanglaASR`)

Evaluated strictly on **140 unseen held-out IndicTTS sentences** (`70` female + `70` male) transcribed by independent `bangla-speech-processing/BanglaASR` (MIT):

| Checkpoint / Ablation | Sentences | PER (↓) | CER (↓) | WER (↓) | ড় flap (`51`) | ট retroflex (`141`) | ড retroflex (`31`) | র alveolar (`691`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Human studio recordings (`IndicTTS_Bengali`) | 140 | 8.18% | 10.46% | 40.09% | 58.82% | 92.20% | 90.32% | 93.92% |
| Step 0: Articulatory transplant (`0` steps) | 140 | 36.84% | 71.58% | 173.94% | 43.14% | 59.57% | 70.97% | 22.72% |
| Ablation: Literal grapheme G2P (`3k` steps) | 140 | 9.23% | 11.63% | 39.94% | 52.94% | 86.52% | 54.84% | 96.09% |
| Ablation: Plain English copy start (`3k` steps) | 140 | 9.50% | 13.21% | 43.02% | 56.86% | 38.30% | 12.90% | 95.51% |
| Shobdo Voice spectral raw (`10k`, no Polish) | 140 | 7.93% | 10.88% | 38.65% | 54.90% | 91.49% | 80.65% | 95.51% |
| Shobdo Voice spectral + Bangla DSP Polish (`10k`) | 140 | 7.80% | 10.83% | 38.58% | 56.86% | 91.49% | 74.19% | 95.95% |
| Shobdo Voice adversarial GAN raw (`20k`) | 140 | **7.50%** | **10.20%** | **37.80%** | **64.71%** | **93.62%** | **83.87%** | 95.95% |
| **Shobdo Voice adversarial GAN + Polish (`20k`, v0.1 test)** | 140 | **7.51%** | 10.37% | 38.37% | 60.78% | 91.49% | **83.87%** | **96.09%** |
| Human studio recordings (`v0.2` expanded 71.9% test) | 140 | 8.60% | 10.94% | 40.49% | 62.50% | 89.73% | 90.32% | 93.63% |
| Shobdo Voice Full 24.6k GAN SWA raw (`v0.2` test) | 140 | **7.73%** | 11.24% | **38.27%** | **64.58%** | 91.10% | 83.87% | 95.85% |
| **Shobdo Voice Full 24.6k GAN SWA + Polish (`shobdo-voice-v0.1.onnx`, step `24,587`, `v0.2` test)** | 140 | 8.05% | 11.55% | 39.20% | 62.50% | **91.78%** | 80.65% | **96.15%** |
| **Shobdo Voice Lite SE-FiLM (`shobdo-voice-lite-v0.1.onnx`, `3.94M`, `45.3x` RTF, `v0.2` test)** | 140 | **7.81%** | **10.95%** | 38.77% | **64.58%** | 90.41% | 70.97% | 95.41% |

**Objective Acoustic Fidelity (`v0.2` Held-Out 80-Clip Studio Waveform Comparison):**
- `shobdo_lite_sefilm_v02` (`3.94M`, `20.07 MB`, `45.3x` RTF): DTW MCD **`33.153 dB`**, MR-STFT **`2.790`**, Mel L1 **`1.600`**, Duration MAE **`8.81%`**, Voiced F0 **`0.907 st`** (outperforming Full 24.6k GAN SWA across all 5 metrics: `33.537 dB`, `2.816`, `1.608`, `9.06%`, `0.938 st`).

**Safe-INT8 Voice Quantization & Multi-Thread Audit (`v0.3.0`, DSP STFT/cepstrum ops kept FP32):**

| Variant | On-Disk Size | 1-Thread CPU RTF | 4-Thread CPU RTF | Subset PER / Delta |
| :--- | ---: | ---: | ---: | :--- |
| `shobdo-voice-full-fp32` (shipped) | 22.55 MB | **34.7x** | 11.9x | `10.51%` (MCD `33.538 dB`) |
| `shobdo-voice-full-int8` (Safe-INT8) | **9.84 MB** (`-56.4%`) | 34.0x | **14.8x** | `10.59%` (`dPER +0.08%`, 5 DSP ops FP32) |
| `shobdo-voice-lite-fp32` (shipped) | 20.07 MB | **45.3x** | 15.8x | `10.23%` (MCD `33.153 dB`) |
| `shobdo-voice-lite-int8` (Safe-INT8) | **9.37 MB** (`-53.3%`) | 44.3x | **20.6x** | `10.27%` (`dPER +0.04%`, 10 DSP ops FP32) |

**10x10 Bengali Hard-Contrast Phoneme Confusion Audit (`140` unseen sentences, `v0.3.0`):**
- High recall on `s` (`100.0%`), `a` (`99.6%`), `r` (`99.4%`), `t` (`98.7%`), `S` (`98.5%`), `d` (`98.3%`), `w` (`95.7%`), and `q` (`83.3%`).
- Honest primary residual confusions: nasal vowel `a~ -> a` (`16` substitutions, `69.6%` row rate on `23` tokens) and retroflex flap `R -> r` (`14` substitutions, `31.8%` row rate on `44` tokens).

**Per-Voice Breakdown (`shobdo_v02_gan_polish`, v0.1 20k controlled split):**

| Speaker | Sentences | PER (↓) | CER (↓) | WER (↓) | ড় flap acc. | ট retroflex acc. | ড retroflex acc. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `female` | 70 | 9.12% | 12.40% | 43.47% | 50.00% | 92.42% | 85.71% |
| `male` | 70 | 5.81% | 8.17% | 33.19% | 68.97% | 90.67% | 82.35% |

Key ablation takeaway: omitting articulatory retroflex seeding (`ablation_plain_3k`) collapses `ট` retroflex accuracy to **`38.30%`** and `ড` retroflex accuracy to **`12.90%`**, whereas articulatory seeding maintains **`91.49%`** (`ট`) and **`83.87%`** (`ড`) on the shipped GAN + Polish checkpoint.

### 2. Secondary Independent ASR Cross-Check (`openai/whisper-large-v3-turbo`)

Measured on a 40-sentence balanced subset (note: `whisper-large-v3-turbo` has high baseline Bengali WER even on human studio speech):

| System | Sentences | PER (↓) | CER (↓) | WER (↓) |
| :--- | ---: | ---: | ---: | ---: |
| `human_recordings` | 40 | 54.47% | 64.61% | 100.73% |
| `shobdo_v03_full_gan_swa_polish` | 40 | 44.08% | 54.97% | 91.20% |
| `shobdo_lite_v03_polish` | 40 | **39.35%** | **49.92%** | **90.95%** |

### 3. Mechanistic Interpretability: Acoustic Attention Paradox, 22-Point Lesion Sweep, Polish Ripple & Embedding Geometry

**Acoustic Attention Paradox Sublayer Lesion (`40` held-out `v0.2`-aligned sentences: 20 female + 20 male, `inside_data.json`):**

| Intervention | Weights Disabled | Held-Out PER (↓) | Delta PER | Held-Out CER (↓) | Held-Out WER (↓) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Full published model (`full_v02`, all 11 blocks) | `0` (`0.0%`) | **10.99%** | `0.00%` | 15.23% | 42.79% |
| Mute ALL 5 acoustic self-attentions (`acoustic_stack.blocks[0..4].attention`) | `741,120` (`16.4%`) | **12.27%** | **`+1.28%`** | 16.32% | 47.68% |
| Mute acoustic blocks 1-3 Conv + FFN (control) | Conv+FFN control | **20.22%** | **`+9.23%`** | 25.21% | 61.86% |

Across the complete **22-point per-block sublayer lesion sweep** (`4` Encoder + `2` Prosody + `5` Acoustic blocks, muting Attention vs Conv+FFN individually in `inside_data.json` and `docs/charts/layer_lesion_sweep.svg`), muting any single acoustic self-attention block shifts PER by at most `+0.68%` (Acoustic 3), whereas muting individual Acoustic 0-2 Conv+FFN layers raises PER by `+1.04%` to `+1.16%` and muting Acoustic 1-3 Conv+FFN together causes a `+9.23%` jump (a `7.2x` asymmetry vs muting all 5 acoustic attentions at `+1.28%`). This directly motivates `Config(acoustic_attention=False)` (`shobdo-voice-lite`, base `3.79M` / SE-FiLM `3.94M` params).

**Bangla DSP `Polish` Spectral Comb Ripple Depth (dB, lower = less metallic harmonic buzz; probe: `শান্তি, শিক্ষা, শাসন, শেষ, শিশু, শস্য ও স্বাধীন দেশের মানুষ।`):**

| Frequency Band | Raw Voice (dB) | After Bangla DSP `Polish` (dB) | Delta |
| :--- | ---: | ---: | ---: |
| `0.1-1kHz` | 9.22 | **9.03** | `-0.19 dB` |
| `1-2.5kHz` | 7.37 | **7.27** | `-0.10 dB` |
| `2.5-5kHz` | 6.85 | **6.82** | `-0.03 dB` |
| `5-9kHz` | 6.92 | **6.83** | `-0.09 dB` |

**Articulatory Embedding Separation (L2 distance in 192-d `tokens.weight`, Step 0 Transplant vs Trained `v0.2-gan`):**

| Bengali Contrast | Step 0 L2 | Trained L2 |
| :--- | ---: | ---: |
| ট vs ত (`w` vs `t`) | 5.541 | **6.805** |
| ড vs দ (`q` vs `d`) | 5.620 | **6.612** |
| ড় vs র (`R` vs `r`) | 7.294 | **7.222** |
| ড় vs ড (`R` vs `q`) | 11.309 | **10.982** |
| আঁ vs আ (`a~` vs `a`) | 5.001 | **6.167** |
| অঁ vs অ (`O~` vs `O`) | 4.621 | **5.119** |
| অ vs ও (`O` vs `o`) | 16.105 | **15.673** |
| এ vs অ্যা (`e` vs `E`) | 17.063 | **16.420** |

**Roy-Vetterli Effective Rank Anatomy (`49` weight matrices >= 4,096 params):** `tokens.weight` (`46x192`) achieves effective rank **`36.1 / 46` (`78.5%`)**; across all 49 tensors, utilization spans **`69.1%`** (`acoustic_stack.blocks.4.project.weight`) to **`94.7%`** (`encoder.blocks.0.project.weight`).

---

## Bias, Risks, and Limitations

1. **Accent Coverage (`bn-IN` v0.3 vs Multi-Locale `bn-IN` + `bn-BD` v2.0):** Shipped v0.3 weights (`shobdo-voice-v0.1.onnx` and `lite`) cover `SPRINGLab/IndicTTS_Bengali` (`bn-IN`), while Voice v2.0 (`shobdo-voice-v2-{lite,pro}-int8.onnx`) adds clean-room `SUBAK.KO` (`CC-BY-4.0`) Bangladeshi (`bd_female`, `bd_male`) FiLM speakers (`1,954` accepted train clips vs `8,628` `bn-IN` clips, balanced via `SpeakerBalancedBucketSampler`). Under untruncated `BanglaASR` (`max_new_tokens=440`, `N=160`, `voice_v2_reeval.json`), Pro-A SF+ Safe-INT8 achieves **`4.92%` `bn-BD` PER** (`5.00%` overall) and Lite v2 achieves **`6.12%` `bn-BD` PER** (`6.02%` overall), compared to `12.84%` (`10.54%` overall) on the held-out human studio recordings.
2. **Speaker Hour Imbalance:** IndicTTS provides ~10.05 h male vs ~5.01 h female speech, reflected in stronger male ASR scores (`5.81%` PER vs `9.12%` female PER on `shobdo_v02_gan_polish`).
3. **Automated ASR Metrics != Human Listening MOS:** Lower ASR PER/CER confirms intelligibility and phonemic contrast preservation, not subjective warmth or expressiveness. Inspect waveforms directly in the Studio A/B audio deck.
4. **Rule-Based Schwa & Proper-Noun Exceptions:** Rare archaic Sanskritic compounds, foreign proper nouns, or novel loanwords can retain or drop an unexpected medial schwa in `shobdo_voice/text.py`.
5. **Utterance Length Bound:** Single-pass ONNX synthesis supports up to `512` phoneme tokens and `3,000` frames (`32.0 s` at 24 kHz). Longer passages must be split on sentence boundaries (`।`, `?`, `!`).

---

## How to Get Started

```bash
pip install -e ".[onnx]"

# CLI synthesis (24 kHz PCM16 WAV)
shobdo-voice "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির।" --voice female --output tagore.wav

# Python SDK (Voice v2.0 Multi-Locale Safe-INT8: in_female, in_male, bd_female, bd_male)
python3 - <<'PY'
from shobdo import VoiceONNX
voice = VoiceONNX("web/models/shobdo-voice-v2-lite-int8.onnx", threads=1)
voice.speak_to_wav("বাড়ি আর বারি, কাঁটা আর কাটা।", "minimal_pairs.wav", voice="bd_female", speed=1.0)
PY
```

---

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Upstream Credits ([`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)):**
  - `n4ze3m/tiny-voca` (Muhammed Nazeem, Apache-2.0): base 4.5M source-filter architecture and English starting weights.
  - `77ethers/alpa` (Ekansh Srivastva, Apache-2.0): cross-lingual lookup-table transplant methodology and zero-retrain `Polish` DSP.
  - `SPRINGLab/IndicTTS_Bengali` (IIT Madras / SPRINGLab, CC-BY-4.0) and `SUST-CSE-Speech/SUBAK.KO` (SUST CSE Speech, CC-BY-4.0): Bengali `bn-IN` and `bn-BD` studio speech corpora.
  - `facebook/wav2vec2-lv-60-espeak-cv-ft` (Meta AI, Apache-2.0): offline CTC aligner only (no weights in released model).
  - `bangla-speech-processing/BanglaASR` and `openai/whisper-large-v3-turbo` (MIT): independent automated ASR evaluation only.
