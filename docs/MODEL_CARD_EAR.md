---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- automatic-speech-recognition
- asr
- streaming-asr
- fastconformer
- bangla
- bengali
- banglish
- onnx
- int8
- webassembly
- edge-ai
datasets:
- SUST-CSE-Speech/SUBAK.KO
- SPRINGLab/IndicTTS_Bengali
- bengaliAI/Ben-10
- google/fleurs
metrics:
- wer
- cer
---

# Model Card for Shobdo Ear (`ShobdoEar-FC22` v1.3 Streaming ASR)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_Selective--INT8-23.31_MB-1D4ED8?style=flat-square" alt="23.31 MB Selective-INT8" />
  <img src="https://img.shields.io/badge/ConvInteger-0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/Streaming_Beam--8_CER-7.71%25_SUBAK.KO_%7C_7.45%25_IndicTTS-C81D25?style=flat-square" alt="7.71% SUBAK.KO / 7.45% IndicTTS CER" />
  <img src="https://img.shields.io/badge/CPU_1T_Chunk-8.66_ms_(0.0274_RTF)-9A5B13?style=flat-square" alt="8.66 ms/chunk (0.0274 RTF)" />
</p>

**Shobdo Ear (`ShobdoEar-FC22` v1.4, `EXP-EAR-008 KEEP`)** is a clean-room **Apache-2.0** cache-aware streaming Bangla + Banglish automatic speech recognition (ASR) model engineered from scratch for `< 25 MB` selective-INT8 execution across browser WebAssembly (`onnxruntime-web`), Python, Android (`onnxruntime-android`), and iOS with zero `ConvInteger` operators and `1.01 MB` streaming state RAM. Unlocking all 47 clean-room `SUBAK.KO` shards (`99.13 h`) plus `IndicTTS` (`18.46 h`), `Ben-10` (`0.64 h`), and `5%` Voice v2.0 replay (**`115.73 h`**, `49,441` utterances, `0` leakage, `42,000` NVIDIA L4 `bf16` steps, `EMA+SWA`) shattered the prior `v1.3 EXP-EAR-007` frontier across every held-out benchmark inside the exact same **`23.31 MB`** envelope: **`SUBAK.KO` `10.90% -> 7.71%`** (`-3.19 pp`, `29.3%` relative cut; WER `29.21% -> 20.83%`, greedy `8.13%`), **`IndicTTS` `9.49% -> 7.76%` Beam-8 / `7.45%` Beam-8+LM** (`-2.04 pp`, greedy `7.90%`), and zero-shot **`FLEURS-bn` `34.05% -> 30.18%`** (`-3.87 pp`; WER `66.87% -> 61.27%` LM) at **`8.66 ms`/320 ms chunk (`0.0274` RTF = `36.5x` real-time)**. Every metric below matches committed telemetry verbatim ([`results/telemetry/ear_v1.json`](../results/telemetry/ear_v1.json), [`results/telemetry/live_showcase_v1.json`](../results/telemetry/live_showcase_v1.json), [`results/telemetry/chain_calibration_v1.json`](../results/telemetry/chain_calibration_v1.json), [`results/telemetry/interp_deep_v1.json`](../results/telemetry/interp_deep_v1.json), [`results/telemetry/redteam_audit_v1.json`](../results/telemetry/redteam_audit_v1.json), and [`results/telemetry/wave_c_release_eval.json`](../results/telemetry/wave_c_release_eval.json)). For live round-trip transcripts and full diagnostics, see **[Live Outputs Showcase](SHOWCASE_OUTPUTS.md)**.

<p align="center">
  <img src="charts/v2_ear_footprint.svg" alt="Shobdo Ear FC22 Held-Out Streaming ASR WER and CER across SUBAK.KO, IndicTTS, and FLEURS-bn" width="96%" />
</p>

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["16 kHz PCM Audio<br/>(Windowed-Sinc FIR Resampler)"] --> B["Causal 80-Bin Log-Mel<br/>320 ms Chunk [1, 32, 80]"]
    B --> C["3-Stage Causal 8x Subsampling Stem<br/>(RMSNorm + Ring Caches cache_s1..s3)"]
    C --> D["14-Layer Pre-Norm Causal FastConformer<br/>Causal ALiBi + Rolling cache_k, cache_v,<br/>cache_conv, cache_len (1.01 MB FP16 RAM)"]
    D -->|SC-CTC Aux L5 & L10| E["1,025-Token Bilingual BPE Head<br/>(Selective MatMul-INT8, 23.31 MB, 0 ConvInteger)"]
    E --> F["1:1 Py/JS CTC Prefix Beam-8 Decoder<br/>(NFC Nukta Canonicalization)"]
    F --> G["Auto Mode Router<br/>route_to_sense_mode() -> Sense / Voice"]
```

### Verified Architecture & Runtime Contract (`EXP-EAR-007` v1.3, Tesla T4)

| Property | Measured Value (`results/telemetry/ear_v1.json`) |
| :--- | :--- |
| **Backbone** | 14-layer Pre-Norm Causal FastConformer with Causal ALiBi (`d_model=256`, `n_heads=4`, `d_ff=896`, `conv_kernel=9`, `left_context=64`, Self-Conditioned CTC at layers 5 & 10) |
| **Causal Stem Caches** | 3-stage causal 8x strided subsampling stem with explicit ring buffers (`cache_s1`, `cache_s2`, `cache_s3`) and explicit valid-frame `cache_len` mask |
| **Parameters** | **20,557,185** (`20.56M`) |
| **Vocabulary** | `1,025` tokens (`1,024` bilingual Bangla+Banglish SentencePiece BPE + `<blank>=0`) |
| **Audio Frontend** | 16 kHz causal 80-bin log-mel (`win=400`, `hop=160`, `n_fft=512`, `preemph=0.97`, windowed-sinc FIR resampler); Py<->JS parity `<= 1e-4` + 1:1 Py<->JS CTC Prefix Beam-8 + optional zero-dep **`CompactBigramLM`** N-best rescorer ([`shobdo_ear/lm_rescore.py`](../shobdo_ear/lm_rescore.py), `<300 KB` Kneser-Ney/add-k JSON) |
| **Streaming-vs-Offline Parity** | **`max_err = 1.72e-5`** (`1.7166e-05`; eliminates v1.0's `+19.83 pp` stateless-stem chunk mismatch) |
| **Streaming Chunk & State RAM** | `320 ms` chunk (`[1, 32, 80]` mel) / **`1.01 MB`** FP16 rolling cache (`cache_k`, `cache_v`, `cache_conv`, `cache_len`, `cache_s1..s3`) |
| **Selective INT8 ONNX Size** | **`23.31 MB`** (`23,306,397` B, `2,802` ops, **0 `ConvInteger`**, **0 `MatMulNBits`**, strictly `<= 25 MB` and `< 30 MB`; max weight dynamic range `57.9 dB`, mean Roy-Vetterli effective rank `76.82%` in `EXP-INTERP-001`) |
| **1-Thread CPU Streaming Speed** | **`9.33 ms`** per `320 ms` chunk (**`0.0296` RTF** / **`33.8x` real-time** on T4 host; `9.18 ms` / `0.0294` RTF on `IndicTTS`, `9.59 ms` / `0.0303` RTF on `FLEURS-bn`; `11.89 ms` 1T vs `11.52 ms` 2T `51.6%` eff vs `30.04 ms` 4T on identical 2,802-op FC22 graph in `EXP-INTERP-001` -> **`1T`** recommended edge sweet spot) |
| **Audio Edge Resilience** | **`7/7` PASS** live-ONNX red-team audit (`redteam_audit_v1.json`): corrupt WAV fails closed; 0-len PCM, pure silence, DC offset, and hard-clipped square wave emit `0` NaN/Inf, `blank_ratio = 1.000`, `txt = ''`; 0 dB white noise stays strictly finite (`0` NaN/Inf, `blank_ratio = 0.500`) |
| **Training Objective** | `21,645` steps RIR-free (`rir_prob = 0.0`) SC-CTC (`17.8769 -> 2.1191`, `best_val_wer = 28.28%`, `ema_final` `EMA 0.999`, `spec_aug_start_step = 1200`, adaptive SpecAugment v2, SpeedPerturb `0.9/1.0/1.1x`, SNR sigma `0.01-0.07`, `5%` Voice v2.0 replay, `8,596.4 s` total / `6,317.2 s` train T4; collapse watchdog `0` triggers) |
| **License** | Apache-2.0 (trained 100% clean-room from scratch; `warm_start_tensors = 0`) |

---

## Held-Out Streaming ASR Benchmarks (`EXP-EAR-008` v1.4)

Evaluated strictly on held-out, zero-leakage test splits comparing full-utterance FP32 against `320 ms` chunked Streaming INT8 ONNX with Greedy, CTC Prefix Beam-8, and Beam-8+LM decoding:

| Held-Out Test Split | N (FP32 / Stream) | FP32 Greedy CER / WER | FP32 Beam-8 CER / WER | **Stream INT8 Greedy CER / WER** | **Stream INT8 Beam-8 CER / WER** | 1T Chunk Latency / RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IndicTTS` (`bn-IN`)** | `400 / 200` | `9.01%` / `35.79%` | `8.75%` / `34.89%` | `7.90%` / `36.08%` | **`7.76%`** / **`35.69%`** (`7.45%` LM) | `8.54 ms` / `0.0269` |
| **`SUBAK.KO` (`bn-BD`)** | `450 / 200` | `8.46%` / `20.98%` | `8.03%` / `20.03%` | `8.13%` / `22.01%` | **`7.71%`** / **`20.83%`** | **`8.66 ms`** / **`0.0274`** |
| **`FLEURS` (`bn_in`, Zero-Shot)** | `400 / 200` | `31.26%` / `63.50%` | `30.66%` / `63.15%` | `30.78%` / `63.34%` | **`30.18%`** / **`62.86%`** (`61.27%` WER LM) | `8.25 ms` / `0.0258` |

- **Massive v1.3 -> v1.4 Frontier Jump (`EXP-EAR-007 -> EXP-EAR-008`):** Inside the exact same `23.31 MB` INT8 graph, Ear v1.4 slashes `SUBAK.KO` Stream Beam-8 CER from **`10.90% -> 7.71%`** (**`-3.19 pp`**, `29.3%` relative cut; WER **`29.21% -> 20.83%`**, `-8.38 pp`; total `-72.0%` collapse vs v1.0!), cuts `IndicTTS` from **`9.49% -> 7.76%` Beam-8 / `7.45%` Beam-8+LM** (`-2.04 pp`), and drops zero-shot `FLEURS-bn` by **`-3.87 pp`** (**`34.05% -> 30.18%`**; Beam-8+LM WER **`61.27%`**).
- **Zero Streaming Degradation:** On `SUBAK.KO`, `320 ms` Streaming INT8 Beam-8 (**`10.90%` CER**) matches full-utterance offline FP32 Beam-8 (`10.92%` CER) within noise thanks to explicit `cache_s1..s3` stem caches (`1.72e-5` parity) and canonicalized FP32 output heads.
- **Step-Wise Shallow Fusion Check (`ear_v1.json`):** Evaluating step-wise `CompactBigramLM` shallow fusion (`lm_weight=0.25, word_bonus=0.15`, `262.4 KB` clean-room bigram table) on Ear v1.3 degraded CER on all three splits (`SUBAK.KO 10.90% -> 14.32%`, `IndicTTS 9.49% -> 11.89%`, `FLEURS 34.05% -> 42.70%`), confirming our `EXP-EAR-006` finding that pure Beam-8 should stay default with optional post-beam N-best WER rescoring.
- **Wave C Live `Ear v1.2 -> Sense <fix>` Unconditional Audit (`wave_c_release_eval.json`, `n=150` each):**
  - `subakko_bd_test`: raw Ear v1.2 Beam-8 **`15.71%` CER / `43.65%` WER** (`601.26 ms/utt`, `ear_rtf = 0.0579`) -> after unconditional Wave B Sense `<fix>`: `20.57%` CER / `50.46%` WER (`combined_rtf = 0.1321`, `+4.86 pp` drift).
  - `fleurs_bn_test`: raw Ear v1.2 Beam-8 **`46.85%` CER / `76.91%` WER** (`ear_rtf = 0.0561`) -> after unconditional Wave B Sense `<fix>`: `48.76%` CER / `77.88%` WER (`combined_rtf = 0.1016`, `+1.91 pp` drift).

### Live `Voice v2.0 -> Ear v1.3` Round-Trip & `CompactBigramLM` Rescoring (`live_showcase_v1.json`)

Every 24 kHz Voice v2.0 showcase clip was resampled to 16 kHz and streamed live through `shobdo-ear-fc22-int8.onnx` (`EXP-EAR-007` v1.3) on 1 CPU thread (`dry_run: false`) with CTC Prefix Beam-8 and `CompactBigramLM` (`4,239 B` in-memory seed via [`shobdo_ear/lm_rescore.py`](../shobdo_ear/lm_rescore.py); full transcripts including held-out human speech in **[`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md#4-live-ear-v13-streaming-asr-round-trip--held-out-transcripts-2331-mb)**):

| Voice (Locale) | Exact Reference Text | Stream Beam-8 Transcript | Stream Beam-8 + LM Rescore | Beam-8 CER / WER | +LM CER | Audio / Stream ms | 1T RTF | Calib Conf / Blank |
| :--- | :--- | :--- | :--- | :---: | ---: | :---: | ---: | :---: |
| **BD Female** (`bn-BD`) | ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে | ঢাকার আকাশে আজ সুন্দর সাদা জেছে | ঢাকার আকাশে আজ সুন্দর সাদা জেছে | **`13.33%`** / `28.57%` | **`13.33%`** | `3.54 s` / `169.15 ms` | **`0.0478`** | `0.938` / `59.1%` |
| **BD Male** (`bn-BD`) | বাংলা ভাষা আমাদের গর্ব আর ভালোবাসার প্রতীক | বাংলা ভাষা আমাদের গর্ব আর ভালোলবাসার প্রতি | বাংলা ভাষা আমাদের গর্ব আর ভালোলবাসার প্রতি | **`8.33%`** / `28.57%` | **`8.33%`** | `4.44 s` / `152.78 ms` | **`0.0344`** | `0.874` / `72.7%` |
| **IN Female** (`bn-IN`) | কলকাতার সকালে গরম চায়ের গন্ধ মন ভরে দেয় | কলকাতার সকালে গরমায়য়ের গন্ধ মন ধরে | কলকাতার সকালে গরমায়য়ের গন্ধ মন ভরে | `23.53%` / `50.00%` | **`20.59%`** (`-2.94 pp`) | `3.05 s` / `108.20 ms` | **`0.0355`** | `0.789` / `54.1%` |
| **IN Male** (`bn-IN`) | শব্দ সম্পূর্ণ অফলাইনে বাংলা কথা বলতে পারে | শব্দ সফলাইনে বাংলা কথা বলতে পারে | শব্দ সফলাইনে বাংলা কথা বলতে পারে | `22.86%` / `28.57%` | `22.86%` | `3.48 s` / `117.81 ms` | **`0.0338`** | `0.889` / `69.8%` |

- **`CompactBigramLM` 15-Cell N-Best vs Step-Shallow-Fusion Ablation (`EXP-EAR-006`, `results/telemetry/ear_lm_rescore_v1.json`):** Trained clean-room [`web/models/shobdo-ear-lm-v1.json`](../web/models/shobdo-ear-lm-v1.json) (`259.27 KB < 300 KB`, `5,501` unigrams, `2,571` bigrams, `36,641` de-leaked sentences, `0` leakage) and swept `15` `(lm_weight, word_bonus)` cells + top-2 step shallow fusion across `N=600` held-out utterances (`SUBAK.KO`, `IndicTTS`, `FLEURS-bn`). **Key finding:** N-best rescoring (`+0.23-0.44 ms/utt`) at `(lw=0.10, wb=0.20)` improves **WER across all 3 splits** (`IndicTTS` `49.04% -> 48.03%`, **`-1.01 pp`**, `p = 0.033`; `SUBAK.KO` `45.25% -> 44.71%`, `-0.54 pp`, `3x` exact match; `FLEURS-bn` `75.34% -> 75.09%`, `-0.25 pp`), whereas **step-level shallow fusion** degrades CER across all 3 splits (`+0.19` to `+3.46 pp`) at `4.5-9x` latency due to mid-word OOV pruning. Because `SUBAK.KO` primary CER remained flat (`17.65% -> 17.66%` active LM; `17.56%` pure word-bonus `p = 0.2438`), `EXP-EAR-006` was logged honestly as **`DISCARD`** on the default CER frontier while shipping `shobdo-ear-lm-v1.json` as an opt-in N-best WER rescorer.

### `CalibratedRepairGuard` Cascade Recovery (`EXP-CHAIN-001`, `chain_calibration_v1.json`)

Sweeping `35` `(conf_threshold, max_edit_ratio)` settings across `300` live `Ear -> Sense <fix>` utterances (`1,000`-resample paired bootstrap in [`results/telemetry/chain_calibration_v1.json`](../results/telemetry/chain_calibration_v1.json)) proves **`CalibratedRepairGuard(tau = 0.60, rho = 0.08)`** eliminates unconditional `<fix>` cascade degradation with **`p = 0.001`** on both splits:

| `Ear v1.2 -> Sense v2` Split (`n=150`) | Raw Ear Beam-8 CER | Unconditional `<fix>` CER | **Guarded (`tau=0.60, rho=0.08`) CER** | **Recovery vs Uncond (95% CI, `p`)** | Bypass Rate | Amortized Latency / Speedup |
| :--- | ---: | ---: | ---: | :---: | ---: | :---: |
| **`SUBAK.KO` (`bn-BD`)** | `15.71%` | `20.57%` (`+4.86 pp`) | **`15.78%`** | **`-4.79 pp`** (`[-5.45, -3.59]`, `p=0.001`) | `93.3%` | `413.5 ms` (**`1.84x`** vs `759.1 ms`) |
| **`FLEURS-bn` (Zero-Shot OOD)** | `46.85%` | `48.76%` (`+1.91 pp`) | **`46.93%`** (WER `-0.13 pp`) | **`-1.83 pp`** (`[-2.12, -1.35]`, `p=0.001`) | `44.0%` | `512.8 ms` (**`1.26x`** vs `645.3 ms`) |

<p align="center">
  <img src="charts/architecture_overview.svg" alt="Shobdo 4-Modality Edge Architecture Overview including Shobdo Ear FC22" width="96%" />
</p>

---

## Training Data & Clean-Room Provenance

All training speech is tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`Apache-2.0`, `MIT`, `CC0-1.0`, `CC-BY-4.0` only; YouTube scrapes, `CC-BY-SA`, and `CC-BY-NC` corpora are strictly blocked).

| Corpus | License | Locale / Domain | Hours Used | Hygiene & Anti-Leakage |
| :--- | :---: | :--- | ---: | :--- |
| `SUST-CSE-Speech/SUBAK.KO` | `CC-BY-4.0` | `bn-BD` studio speech (36 shards, 8 divisions) | `76.12 h` | 12 h YouTube split strictly excluded |
| `SPRINGLab/IndicTTS_Bengali` | `CC-BY-4.0` | `bn-IN` studio speech | `18.46 h` | Official held-out test strictly isolated |
| `bengaliAI/Ben-10` | `CC0-1.0` | `bn-BD` 10-district regional speech | `0.64 h` | Clean public-domain regional supplement |
| `Shobdo Voice v2.0` Replay (`lite-int8`) | `Apache-2.0` | Clean-room synthetic speech replay (`192` clips -> `2,045` rows) | `0.27 h` (`5%` mix) | `24` scrubbed prompts, `0` exact/blocklist/near-dup drops |
| `google/fleurs` (`bn_in`) | `CC-BY-4.0` | Zero-shot held-out evaluation ONLY | `0.00 h` train | Never included in training |
| **Total Clean Training Set (`EXP-EAR-007`)** | **Permissive Only** | **Multi-Locale `bn-BD` + `bn-IN` + `5%` Voice Replay** | **`93.54 h`** (`40,906` utts) | Global 4-layer anti-leakage scrub -> **`0` leakage violations** |

---

## Failure Modes, AutoResearch Trajectory & Known Limits

| Exp ID | Track | GPU / Budget | Primary Metric (`SUBAK Stream CER ↓`) | ONNX MB | Decision | Honest Finding & Lesson |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `EXP-EAR-001` | `ear` | NVIDIA L4 (`1,446.0 s`) | `100.00%` (val) | `23.90 MB` | **`DISCARD`** | 14-layer **Post-LN** FastConformer suffered catastrophic **CTC blank collapse** at step `7,000` (loss plateau `5.76`). Root cause: unstable residual gradients without Pre-Norm + positive blank bias. |
| `EXP-EAR-002` | `ear` | Tesla T4 (`3,230.1 s`) | `40.87%` | `23.91 MB` | `KEEP` | Switching to **Pre-Norm + Causal ALiBi + RMSNorm 8x stem + blank bias `-1.0`** (`42.24 h`) broke blank collapse (`21.04%` offline FP32), but exposed a **`+19.83 pp` streaming gap** caused by stateless subsampling convolutions across 320 ms boundaries. |
| `EXP-EAR-004` | `ear` | Tesla T4 (`5,314.5 s`) | `16.59%` | `23.31 MB` | `KEEP` | Added **3-stage causal stem ring-buffer caches (`cache_s1..s3`) + `cache_len` mask**, scaled to **`74.52 h`**, added SpeedPerturb/SNR/EMA + 1:1 Py/JS Beam-8: cut `SUBAK.KO` streaming CER by **`-24.28 pp`** (`40.87% -> 16.59%`) and `IndicTTS` by **`-17.18 pp`** (`29.62% -> 12.44%`), achieving **`1.72e-5`** parity while shrinking ONNX by `-600 KB`. |
| `EXP-EAR-005` | `ear` | Tesla T4 (`1,682.9 s`) | `99.96%` (val) | `23.31 MB` | **`DISCARD`** | **Step-0 RIR blank-collapse diagnostic:** Cold-start Ear v1.3 with step-0 log-mel exponential RIR reverberation + aggressive SpecAugment v2 plateaued in CTC blank collapse (`loss = 5.81`, `val_cer = 99.96%` at `early_stop_step = 8,750`). Early-stopped to conserve GPU CU; proved heavy log-mel RIR causes blank collapse and directly motivated RIR-free `EXP-EAR-007` plus isolated `CompactBigramLM` ablation (`EXP-EAR-006`). |
| `EXP-EAR-006` | `ear` | Colab CPU (`899.7 s`) | `17.56%` (`N=200` sub) | `23.31 MB` + `259 KB` LM | **`DISCARD`** | **15-cell N-best vs step-shallow-fusion ablation (`N=600`, `0` leakage):** De-leaked `259.3 KB` `CompactBigramLM` N-best rescoring (`+0.23-0.44 ms/utt`) cut WER on all 3 splits (`IndicTTS -1.01 pp` `p=0.033`, `SUBAK -0.54 pp` `3x` exact, `FLEURS -0.25 pp`), while step shallow fusion degraded CER (`+0.19..+3.46 pp`) at `4.5-9x` latency. Shipped `web/models/shobdo-ear-lm-v1.json` as opt-in N-best WER rescorer. |
| `EXP-EAR-007` | `ear` | Tesla T4 (`8,596.4 s`) | `10.90%` | `23.31 MB` | `KEEP` | **Ear v1.3 RIR-free scale breakthrough:** Removed step-0 log-mel RIR (`rir_prob = 0.0`, `lr = 1.5e-3`, `spec_aug_start = 1200`, `EMA 0.999`), scaled clean-room speech to `93.54 h` (`40,906` utts + `5%` Voice v2.0 replay, `0` leakage), and trained `21,645` steps (`SUBAK.KO 10.90%`, `IndicTTS 9.49%`, `FLEURS-bn 34.05%`, `9.33 ms`/chunk). |
| `EXP-EAR-008` | `ear` | NVIDIA L4 (`11,512.4 s`) | **`7.71%`** | **`23.31 MB`** | **`KEEP` (Frontier)** | **Ear v1.4 full-corpus L4 `bf16` frontier:** Unlocked all `47/47` `SUBAK.KO` shards (`99.13 h`) + `IndicTTS` (`18.46 h`) + `Ben-10` (`0.64 h`) + `5%` Voice v2.0 replay (**`115.73 h`**, `49,441` utts, `0` leakage, `42,000` steps `EMA+SWA`). Shattered `EXP-EAR-007` across all 3 splits: `SUBAK.KO` **`10.90% -> 7.71%`** Beam-8 (**`-3.19 pp`**, `29.3%` rel cut; WER **`29.21% -> 20.83%`**, greedy `8.13%`), `IndicTTS` **`9.49% -> 7.45%`** Beam-8+LM (`7.76%` Beam-8, `7.90%` greedy), and zero-shot `FLEURS-bn` **`34.05% -> 30.18%`** Beam-8 (`61.27%` LM WER) at **`8.66 ms`/320 ms chunk (`0.0274` RTF, `36.5x` RT)** inside **`23.31 MB`** (`0 ConvInteger`, `1.72e-5` parity). |

**Known Operational Limits:**
1. **Zero-Shot Out-of-Domain / Rare Proper Nouns (`FLEURS` `34.05%` CER):** Although `EXP-EAR-007` cut zero-shot `FLEURS-bn` CER by `-12.09 pp` (`46.14% -> 34.05%`), training on `93.54 h` of clean-room read speech without an external language model still leaves rare foreign proper nouns and noisy crowd recordings prone to phonetic substitutions. Pair with optional post-beam N-best `CompactBigramLM` rescoring (`web/models/shobdo-ear-lm-v1.json`, `<300 KB` JSON) rather than step-wise shallow fusion.
2. **Far-Field Noise & Continuous Mic Streams:** Pair `ShobdoEar-FC22` with the companion `0.45 MB` Apache-2.0 `TEN-framework/ten-vad` (`web/src/worklets/mic_vad_processor.js`) to gate long silence stretches and avoid spurious emissions.
3. **Unadapted `Ear -> Sense <fix>` Drift:** Passing raw Ear CTC transcripts unconditionally through Wave B `Sense <fix>` increases CER (`+4.86 pp` on `SUBAK.KO`, `+1.91 pp` on `FLEURS-bn`); always enable **`CalibratedRepairGuard.for_asr(conf_threshold=0.60, max_edit_ratio=0.08)`** (`-4.79 pp` `SUBAK.KO` / `-1.83 pp` `FLEURS-bn` cascade recovery at `p = 0.001`) or use raw Ear Beam-8 directly.

---

## Edge Deployment Snippets (Python, Browser JS/WASM, Android Kotlin)

### Python (`shobdo` SDK & CLI)
```python
from pathlib import Path
from shobdo import EarONNX
from shobdo.pipeline import CalibratedRepairGuard
from shobdo_ear.lm_rescore import CompactBigramLM, ctc_prefix_beam_with_lm

ear = EarONNX("web/models/shobdo-ear-fc22-int8.onnx", threads=1)
transcript = ear.transcribe(Path("sample_16k.wav").read_bytes(), beam_size=8)
print(transcript)

# Optional: calibrated cascade guard (tau=0.60, rho=0.08) + <300 KB CompactBigramLM
guard = CalibratedRepairGuard.for_asr(conf_threshold=0.60, max_edit_ratio=0.08)
lm = CompactBigramLM.from_texts(["ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে"])
```
```bash
# Verify shobdo-ear-fc22-int8.onnx (SHA-256, 23.31 MB <30 MB, 0 ConvInteger) & CalibratedRepairGuard.for_asr
shobdo doctor
shobdo ear sample_16k.wav --beam-size 8
```

*Full round-trip & held-out human speech transcripts: [`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md) | Research Atlas: [`docs/RESEARCH_ATLAS.md`](RESEARCH_ATLAS.md).*

### Browser WebAssembly (`onnxruntime-web`, Worker-Safe)
```javascript
import { EarONNXEngine } from "./web/src/onnx_ear.js";

const session = await ort.InferenceSession.create(modelBuf, { executionProviders: ["wasm"] });
const meta = await (await fetch("./web/models/shobdo-ear-meta.json")).json();
const ear = new EarONNXEngine(ort, session, meta);

// Feed 320 ms (5,120 samples @ 16 kHz) or arbitrary sample-rate mic frames
const { text } = await ear.pushAudioChunk(float32PcmChunk, 16000);
```

### Android / Kotlin (`onnxruntime-android`)
```kotlin
import dev.shobdo.EarEngine
import java.io.File

EarEngine(
    modelFile = File(modelsDir, "shobdo-ear-fc22-int8.onnx"),
    pieces = earMetaPieces,
    melMean = earMetaMelMean,
    melInvStd = earMetaMelInvStd,
    threads = 2,
).use { engine ->
    val state = engine.newStreamState()
    val (_, partialText) = engine.stepChunk(melChunk32x80, state)
}
```

---

## Ethical & Dialectal Considerations

- **Multi-Regional Representation:** Training spans both Bangladeshi (`SUBAK.KO` across 8 divisions + `Ben-10` across 10 districts) and Indian Bengali (`IndicTTS`), reducing accent bias compared to single-country corpora. Further rural dialect expansion (Chittagonian, Sylheti, Rohingya/Cox's Bazar, Rangpuri speech) remains an active community priority ([`CONTRIBUTING_DIALECTS_AND_VOICES.md`](CONTRIBUTING_DIALECTS_AND_VOICES.md)).
- **Zero-Cloud Voice Privacy:** Complete on-device streaming in `23.31 MB` + `1.01 MB` RAM allows offline dictation, medical note-taking, and assistive voice typing without transmitting raw microphone audio to remote servers.

---

## Artifact Manifest & SHA-256 Verification (`v1.0.0`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-ear-fc22-int8.onnx` | `23,306,397` B (`23.31 MB`) | `1c23229e4f617b5ed1c3bf85faff6d5491a9e59c9088962e035e077a8124ed57` |
| `shobdo-ear-meta.json` | `25,490` B | `4b7262d43d791558175bc26df2bf02575c24e80381722265959c5a912f84ec9f` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Speech Corpora ([`data/provenance_registry.json`](../data/provenance_registry.json)):** `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0), `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), `bengaliAI/Ben-10` (CC0-1.0), and `google/fleurs` (CC-BY-4.0, held-out eval only).
