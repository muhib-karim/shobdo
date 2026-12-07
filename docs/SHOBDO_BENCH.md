# Shobdo-Bench v1.0: Eight-Axis Reproducible Bangla Edge-AI Suite

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/Axes-8%2F8_Passing_(ok)-0E6B50?style=flat-square" alt="8/8 Axes Passing" />
  <img src="https://img.shields.io/badge/Max_ONNX_Shard-26.97_MB_(%3C30_MB_Gate)-1D4ED8?style=flat-square" alt="Max ONNX Shard 26.97 MB" />
  <img src="https://img.shields.io/badge/ConvInteger-0_Across_7_ONNX_Files-0E6B50?style=flat-square" alt="0 ConvInteger" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations_(353_Blocklist_Hashes)-0E6B50?style=flat-square" alt="0 Leakage Violations" />
  <img src="https://img.shields.io/badge/AutoResearch_Ledger-13_Experiments_(KEEP_%2B_DISCARD)-9A5B13?style=flat-square" alt="13 Logged AutoResearch Experiments" />
</p>

**Shobdo-Bench v1.0** (`bench/`) is Shobdo's reproducible, fail-closed evaluation suite covering all four clean-room Apache-2.0 model families (**Shobdo Voice v2.0**, **Shobdo Sense v2.0**, **Shobdo Ear FC22 v1.2**, and **Shobdo Read v2.0**), cross-modal offline chains, mechanistic interpretability diagnostics, and `< 30 MB` edge deployment invariants.

Every figure in this specification matches committed live telemetry verbatim in [`results/telemetry/bench_v1.json`](../results/telemetry/bench_v1.json), [`results/telemetry/wave_c_release_eval.json`](../results/telemetry/wave_c_release_eval.json), [`autoresearch/results.tsv`](../autoresearch/results.tsv), and the underlying family JSONs (`voice_v2.json`, `voice_v2_reeval.json`, `sense_v2.json`, `ear_v1.json`, `read_v1.json`, `edge_quant.json`).

<p align="center">
  <img src="charts/architecture_overview.svg" alt="Shobdo 4-Modality Edge Architecture Overview" width="96%" />
</p>

---

## Fail-Closed Verification & Evaluation Architecture

```mermaid
flowchart TB
    L["bench/lockfile.json (SHA-256)<br/>5 Locked Schemas, Blocklist & Golden Tensors"] --> V["python3 -m bench.runner verify<br/>(Fail-Closed Tamper Check)"]
    P["data/provenance_registry.json<br/>Clean-Room SPDX Allowlist + 353 Rambler Hashes"] --> V
    V --> R["bench/runner.py (Axes 1-8)"]
    R --> A1["Axis 1: Phonology v2 + shobdo_norm"]
    R --> A2["Axis 2: Voice v2.0 Safe-INT8 (5.00% / 6.02% PER)"]
    R --> A3["Axis 3: Ear FC22 v1.2 Streaming (16.59% / 12.44% CER)"]
    R --> A4["Axis 4: Sense v2.0 10-Mode (86.00% ID, 48.13 MB)"]
    R --> A5["Axis 5: Read v2.0 EXP-READ-003 (2.14% Print, 19.27% HTR)"]
    R --> A6["Axis 6-7: Offline Cross-Modal Chains (Wave C)"]
    R --> A8["Axis 8: Edge Quantization & <30 MB Shard Cap"]
    A1 & A2 & A3 & A4 & A5 & A6 & A8 --> OUT["results/telemetry/bench_v1.json<br/>+ Zero-Manual-Numbers Paper / Charts"]
```

---

## Quickstart CLI Commands

```bash
# 1. Fail-closed SHA-256 verification of locked schemas, blocklist, and golden tensors
python3 -m bench.runner verify

# 2. Execute all 8 benchmark axes and refresh results/telemetry/bench_v1.json
python3 -m bench.runner run --axis all --output results/telemetry/bench_v1.json

# 3. Execute selected axes (e.g., deterministic local phonology, chains, and shard caps)
python3 -m bench.runner run --axis 1,6,7,8

# 4. Validate a community Shobdo-Bench v2 submission JSON (enforces SPDX, <30 MB, 0 leakage)
python3 scripts/validate_bench_submission.py path/to/submission.json

# 5. Verify zero-manual-numbers LaTeX/paper and AutoResearch ledger sync against live telemetry
python3 -m scripts.reporting.cli --target all --check
python3 scripts/autoresearch_ledger.py --check
```

---

## Reproducibility, Statistical Core, and Anti-Leakage Guarantees

| Mechanism | Implementation | Guarantee |
| :--- | :--- | :--- |
| **SHA-256 Asset Lockfile** | [`bench/lockfile.json`](../bench/lockfile.json) + `bench/schema.py` | Fails closed on any 1-byte tamper across 5 locked assets: `schemas/symbols.json`, `eval/frozen_blocklist.json`, `shobdo/rules/phonology_v2.json`, `tests/fixtures/ear_mel_golden.bin`, and `tests/fixtures/read_canvas_golden.bin`. |
| **Statistical Engine** | [`bench/metrics_core.py`](../bench/metrics_core.py) | Deterministic paired bootstrap 95% confidence intervals (`n_resamples=1000`, `seed=20261206`) and two-sided paired permutation p-values over sentence-level CER/WER/PER deltas. |
| **Zero-Leakage Enforcement** | [`bench/antileak.py`](../bench/antileak.py) -> `scripts/antileak_global.py` | Blocks exact and 13-gram MinHash collisions against official test splits and the salted SHA-256 evaluation blocklist (`eval/frozen_blocklist.json`, protecting all `353` unique `Rambler-Bangla` dictation strings). |
| **Clean-Room Governance** | [`data/provenance_registry.json`](../data/provenance_registry.json) + `scripts/verify_provenance.py` | Permits strictly `Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, and `OFL-1.1`; blocks `CC-BY-SA`, `CC-BY-NC`, and YouTube scrapes. |
| **AutoResearch Ledger** | [`autoresearch/program.md`](../autoresearch/program.md) + [`autoresearch/results.tsv`](../autoresearch/results.tsv) | Every `KEEP` and `DISCARD` run logs exact commit SHA, GPU budget, edge gates, and real telemetry JSON (`examples/autoresearch_quickstart.py`). |

---

## Eight-Axis Live Scoreboard (`results/telemetry/bench_v1.json`)

| Axis | Name (`bench_v1.json`) | Status | Hardware / Run | Key Live Measurements & Gate Status |
| :---: | :--- | :---: | :--- | :--- |
| **1** | `phonology_and_normalization` | `ok` | Local CPU (zero-dep) | **12/12** Phonology v2.0 probes; **3/3** 10-stage `shobdo_norm` probes |
| **2** | `tts_quality_and_safe_int8` | `ok` | NVIDIA L4 + T4 Re-Eval (`EXP-VOICE-001b`) | Align lift **`75.83% -> 78.75%`** (`n=240`); Lite Safe-INT8 **`9.13 MB`** (`43.7x` 1T RTF, **`6.02%`** untruncated PER); Pro-A Safe-INT8 **`9.95 MB`** (**`5.00%`** untruncated PER vs Human `10.54%`); 6 DSP nodes FP32; all 4 gates `true` |
| **3** | `asr_streaming_ear` | `ok` | Tesla T4 (`EXP-EAR-004` v1.2, `74.52 h`) | **`23.31 MB`** INT8 (`0 ConvInteger`), **`1.01 MB`** cache RAM, **`8.44 ms`** / 320 ms chunk (**`0.0267`** 1T RTF), **`1.72e-5`** parity; Stream INT8 Beam-8 CER: IndicTTS **`12.44%`**, SUBAK.KO **`16.59%`** (Greedy `17.25%`), FLEURS **`46.14%`**; all 4 gates `true` |
| **4** | `sense_multitask_and_dialects` | `ok` | Tesla T4 (`EXP-SENSE-001`, 10-mode) | **`48.13 MB`** Pure-INT8 (`21.16 MB` enc + `26.97 MB` dec, `90.2 tok/s`); Vashantor 5-region ID **`86.00%`** (`+1.80 pp` record), Loop-2 head **`85.73%`** (`loop2_region_acc_ge_80: true`); `<punct>` **`2.32%`** CER; `<fix>` **`5.52%`** CER; Vashantor CER **`18.17%`** (Beam-4 `17.35%`); Rambler zero-shot WER **`15.98% -> 9.66%`** (`2.91%` CER) |
| **5** | `ocr_bangla_read` | `ok` | Tesla T4 (`EXP-READ-004` v2.1) | **`6.19 MB`** INT8 total (`1.51 + 4.69 MB`, `0` SGM, `0 ConvInteger`), **`154.59 ms`** / 10-line page; INT8 CER: UI **`1.75%`** (vs Tesseract `16.20%`), Printed **`2.02%`** (`+0.01%` delta vs FP32; vs Tesseract `12.85%`), Wild Camera **`7.33%`** (vs Tesseract `21.02%`), SynTest **`4.14%`** (vs Tesseract `50.08%`), Handwritten `BN-HTRd` **`19.89%`** (vs Tesseract `60.48%`); all baseline-win gates `true` |
| **6** | `speech_to_speech_chain` | `ok` | Local + Wave C live telemetry | **`5/5`** `route_to_sense_mode()` checks; **`8.44 ms`** Ear chunk + **`22.9 ms`** est. 1 s Voice Lite synth; **`80.57 MB`** combined 3-model INT8; live Wave C `Ear -> Sense <fix>` (`SUBAK.KO` `combined_rtf = 0.1209`, `FLEURS` `0.1010`) |
| **7** | `image_to_speech_chain` | `ok` | Local + Wave C live telemetry | Confidence + NFC gate `true`; 16 MP safety cap `true`; **`164.41 ms`** 10-line page; **`15.32 MB`** combined Read + Voice Lite; live Wave C `Read v2.0 -> Sense <fix>` (`printed_multifont` raw **`2.08%` CER / `6.72%` WER**, `26.62 ms/line`, **`90.0%` bypass**, `57.07 ms/line` amortized) |
| **8** | `edge_quant_and_size_caps` | `ok` | Manifest + Wave C 7-file ONNX audit | `all_shards_under_30mb: true`, `zero_conv_integer: true`; max ONNX shard **`26,973,260 B`** (`26.97 MB < 30 MB`); Voice **`9.13 / 9.95 MB`**, Sense **`48.13 MB`** (`21.16` + `26.97 MB`), Ear **`23.31 MB`**, Read **`6.19 MB`** (`1.51` + `4.69 MB`) |

<p align="center">
  <img src="charts/v2_edge_sizes.svg" alt="Shobdo 4-Modality Edge Artifact Sizes strictly under 30 MB Cap" width="96%" />
</p>

---

## Visual Modality Scorecards (`docs/charts/`)

<p align="center">
  <img src="charts/v2_voice_per.svg" alt="Shobdo Voice BanglaASR PER Comparison" width="48%" />
  <img src="charts/v2_ear_footprint.svg" alt="Shobdo Ear FC22 Held-Out Streaming ASR" width="48%" />
</p>

<p align="center">
  <img src="charts/v2_sense_dialects.svg" alt="Shobdo Sense v2.0 5-Region Dialect CER" width="48%" />
  <img src="charts/v2_read_footprint.svg" alt="Shobdo Read v2.0 Bangla OCR vs Tesseract 5 ben" width="48%" />
</p>

<p align="center">
  <img src="charts/v2_interp_lesion.svg" alt="Voice v2 Sublayer Lesion Sweep" width="76%" />
</p>

---

## Axis-by-Axis Specifications & Honest Telemetry Notes

### Axis 1: `phonology_and_normalization` (`bench/axes/axis_01_phonology.py`)
- Executes `12` deterministic Bengali Phonology v2.0 probes (`word_to_phonemes(..., rules="v2", schema=1)`) testing tatsama schwa retention, two-pass verb vowel harmony, loanword coda clusters, and compound boundaries, plus `3` end-to-end 10-stage `shobdo_norm.normalize_text()` probes (South-Asian Taka currency, honorifics/decimals/units, Bengali and ISO dates).
- **Result:** `12/12` phonology probes and `3/3` normalization probes pass deterministically with zero third-party dependencies.

### Axis 2: `tts_quality_and_safe_int8` (`bench/axes/axis_02_tts.py`)
- Aggregates NVIDIA L4 Voice v2.0 telemetry (`voice_v2.json`) and untruncated `BanglaASR` re-eval (`voice_v2_reeval.json`, `max_new_tokens=440`, `N=160` = 40/voice across `in_male`, `in_female`, `bd_female`, `bd_male`):
  - **Phonology v2.0 alignment lift (`n=240`):** `75.83% -> 78.75%` (`+2.92%`, 95% CI `[+0.42%, +5.83%]`, `p = 0.1029`; token prob `0.6232 -> 0.6311`, `p = 0.001`).
  - **Safe-INT8 preservation (`6` DSP nodes pinned FP32):** Lite v2 `9.13 MB` (`43.7x` 1T RTF, `dPER +0.08%`), Pro-A SF+ `9.95 MB` (`29.7x` 1T RTF, `dPER +0.03%`).
  - **Untruncated 4-Speaker PER (`beats_human_multi_locale_per: true`):** Pro-A SF+ Safe-INT8 **`5.00%`** (`bn-IN 5.13%`, `bn-BD 4.92%`, `bd_female 3.17%`), Lite v2 Safe-INT8 **`6.02%`** (`bn-IN 5.87%`, `bn-BD 6.12%`, `bd_male 4.88%`) vs Human studio reference **`10.54%`** (`bn-IN 6.72%`, `bn-BD 12.84%`).
  - **DTW acoustics (`n=120`, Lite v2):** `mcd13_sptk_db = 31.308 dB`, `mel_l1 = 0.891`, `duration_mae = 10.95%`, `f0_err = 1.457 st`.
  - **Mechanistic lesion (`n=60`):** Muting encoder self-attention drops `retroflex_d` by `-35.30 pp` (`88.24% -> 52.94%`); muting acoustic blocks 1--3 Conv+FFN increases PER by `+4.72 pp` (`6.21% -> 10.93%`).

### Axis 3: `asr_streaming_ear` (`bench/axes/axis_03_asr.py`)
- Verifies `ShobdoEar-FC22` v1.2 (`EXP-EAR-004`, `20,557,185` params, `74.52 h` clean-room `SUBAK.KO` + `IndicTTS` + `Ben-10`, `0` leakage, `23.31 MB` selective MatMul-INT8 with `0 ConvInteger`, `1.01 MB` cache RAM, `8.44 ms`/320 ms chunk, `0.0267` 1T RTF, streaming-vs-offline parity `max_err = 1.72e-5`).
- **Held-out accuracy (Offline FP32 vs 320 ms Streaming INT8 Greedy / Beam-8):**
  - `indictts_in_test`: `14.67%` / `14.20%` CER (FP32 `n=400`) vs **`12.93%` / `12.44%`** CER (`51.38%` / `50.33%` WER, Streaming INT8 `n=200`).
  - `subakko_bd_test`: `17.20%` / `16.62%` CER (FP32 `n=450`) vs **`17.25%` / `16.59%`** CER (`45.86%` / `44.61%` WER, Streaming INT8 `n=200`).
  - `fleurs_bn_test` (zero-shot): `47.72%` / `46.94%` CER (FP32 `n=400`) vs **`46.84%` / `46.14%`** CER (`76.30%` / `75.86%` WER, Streaming INT8 `n=200`).

### Axis 4: `sense_multitask_and_dialects` (`bench/axes/axis_04_sense.py`)
- Evaluates Sense v2.0 (`EXP-SENSE-001`, `45,257,734` params, `6x4` Looped Encoder, `612,000` train / `9,442` val / `12,951` test rows, `0` leakage violations, `48.13 MB` Pure-INT8 = `21.16 + 26.97 MB`, `90.2 tok/s` 1T CPU):
  - **5-Region Dialect ID:** End-to-end Vashantor **`86.00%`** (`+1.80 pp` record over v0.3 `84.20%`) and Loop-2 auxiliary head **`85.73%`** (`Barishal 95.19%`, `Chittagong 91.20%`, `Mymensingh 90.64%`, `Noakhali 86.36%`, `Sylhet 65.24%`; `loop2_region_acc_ge_80: true`).
  - **10-Mode Benchmarks & Zero-Shot `Rambler-Bangla`:** `<punct>` **`2.32%` CER** (`92.61` chrF++, `79.99` BLEU), `<fix>` **`5.52%` CER**, `Vashantor` `18.17%` CER (Beam-4 `17.35%`), `BanglaTLit` `16.41%` CER (Beam-4 `15.10%`); zero-shot `Rambler-Bangla` WER **`15.98% -> 9.66%`**, CER **`2.91%`**.
  - **Honest Compute-Budget Audit:** Under T4 R-Drop 2x overhead, Wave B completed ~6k steps across 10 modes (`beats_banglat5_regions` all `false`; low-data modes `<norm>` `27.52%`, `<register>` `64.29%`, `<roman>` `70.99%`, `<en>` `70.67%`).

### Axis 5: `ocr_bangla_read` (`bench/axes/axis_05_ocr.py`)
- Evaluates `Shobdo Read` v2.0 (`EXP-READ-003`, `DBNet-Lite` `375,313` params + `SVTR-LCNet` `2,712,108` training params with 2 `_GlobalBlock`s, `0` SGM nodes and `0 ConvInteger` in ONNX, **`6.19 MB`** total INT8, **`164.41 ms`** / 10-line page = `33.41 ms` det + `131.00 ms` rec).
- **INT8 ONNX vs `Tesseract 5 ben` (all 4 `beats_tesseract_ben` gates `true`):**
  - `ui_screenshots` (`n=300`): **`1.70%`** CER (`73.00%` exact, `10.89 ms/line`) vs Tesseract `16.39%` (`76.85 ms/line`).
  - `printed_multifont` (`n=300`): **`2.14%`** CER (`0.00%` INT8 drift, `69.33%` exact, `13.10 ms/line`) vs Tesseract `13.45%` (`84.22 ms/line`).
  - `bengali_ocr_synthetic_test` (`n=400`): **`3.67%`** CER (`80.50%` exact, `4.49 ms/line`) vs Tesseract `50.08%` (`54.17 ms/line`).
  - `bn_htrd_handwritten` (`n=221` exact-valley-aligned): **`19.27%`** CER (`19.10%` FP32, `14.87 ms/line`) vs Tesseract `73.15%` (`159.76 ms/line`).

### Axis 6: `speech_to_speech_chain` (`bench/axes/axis_06_s2s_chain.py`)
- Verifies `5/5` deterministic `shobdo_ear.route_to_sense_mode()` routing probes (`<fix>`, `<bn>`, `<mix>`, `<dialect>`) and tracks **`80.57 MB`** combined 3-model INT8 footprint (`Voice Lite 9.13 + Sense 48.13 + Ear 23.31 MB`).
- **Live Wave C `Ear -> Sense <fix>` telemetry (`wave_c_release_eval.json`, `n=150` each):** `subakko_bd_test` `15.71% -> 20.57%` CER (`+4.86 pp`, `combined_rtf = 0.1209`); `fleurs_bn_test` `46.85% -> 48.76%` CER (`+1.91 pp`, `combined_rtf = 0.1010`). Honestly reported: Wave B Sense `<fix>` was trained on BanglaASR + synthetic noise rather than live `EarONNX` outputs. See [`examples/speech_to_speech_offline.py`](../examples/speech_to_speech_offline.py).

### Axis 7: `image_to_speech_chain` (`bench/axes/axis_07_i2s_chain.py`)
- Verifies deterministic confidence + NFC gating (`should_route_to_sense_fix` bypasses valid NFC at `0.96`, routes `0.80` and malformed leading-kar `\u09bfবাংলা` at `0.99`), `16 MP` / `10 MB` fail-closed caps, and **`15.32 MB`** combined `Read + Voice Lite` INT8 footprint.
- **Live Wave C `Read v2.0 -> Sense v2.0 <fix>` telemetry (`wave_c_release_eval.json`, `n=200` each, `conf_threshold=0.92`):**
  - `printed_multifont`: raw Read v2.0 **`2.08%` CER / `6.72%` WER / `70.5%` exact** (`26.62 ms/line`), **`90.0%` bypassed** (`180/200`), after `<fix>` `3.08%` CER / `7.59%` WER (`57.07 ms/line` amortized).
  - `bengali_ocr_synthetic_test`: raw Read v2.0 **`4.37%` CER / `16.28%` WER / `80.0%` exact** (`15.70 ms/line`), **`77.5%` bypassed** (`155/200`), after `<fix>` `5.23%` CER / `18.60%` WER (`60.84 ms/line` amortized). See [`examples/ocr_to_speech_offline.py`](../examples/ocr_to_speech_offline.py).

### Axis 8: `edge_quant_and_size_caps` (`bench/axes/axis_08_edge_quant.py`)
- Enforces the universal browser/mobile hosting invariant across all `7` shipped v1.0.0 INT8 ONNX files (`wave_c_release_eval.json`):

| Shipped v1.0.0 ONNX Artifact | Size (Bytes) | Size (MB) | `< 30 MB` Gate | Op Count | `ConvInteger` | `MatMulNBits` | SGM Nodes |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | :---: |
| `shobdo-read-det-int8.onnx` | `1,505,779` | `1.51 MB` | PASS | `105` | `0` | `0` | `0` |
| `shobdo-read-rec-int8.onnx` | `4,688,970` | `4.69 MB` | PASS | `341` | `0` | `0` | `0` |
| `shobdo-voice-v2-lite-int8.onnx` | `9,130,998` | `9.13 MB` | PASS | `2,297` | `0` | `0` | `0` |
| `shobdo-voice-v2-pro-int8.onnx` | `9,947,394` | `9.95 MB` | PASS | `2,833` | `0` | `0` | `0` |
| `shobdo-sense-encoder-int8.onnx` | `21,157,960` | `21.16 MB` | PASS | `4,770` | `0` | `0` | `0` |
| `shobdo-ear-fc22-int8.onnx` | `23,305,558` | `23.31 MB` | PASS | `2,802` | `0` | `0` | `0` |
| `shobdo-sense-decoder-int8.onnx` | `26,973,260` | `26.97 MB` | PASS | `2,287` | `0` | `0` | `0` |
| **Total (7 Shipped Shards; Max = `26.97 MB`)** | **`96,709,819`** | **`96.71 MB`** | **7/7 PASS** | **`15,435`** | **`0`** | **`0`** | **`0`** |

---

## Complete AutoResearch Ledger (`autoresearch/results.tsv`, Honest Keep & Discard Log)

Shobdo follows a strict fixed-budget Karpathy AutoResearch protocol: improvements are promoted (`KEEP`) only when the primary metric beats the active frontier under all edge size, `0 ConvInteger`, and `0 leakage` gates; regressions are preserved verbatim as `DISCARD` scientific evidence.

| Exp ID | Track | GPU (`s`) | Primary Metric | Value | ONNX MB | Decision | Outcome Summary |
| :--- | :---: | :--- | :--- | ---: | ---: | :---: | :--- |
| `EXP-VOICE-000` | `voice` | L4 (`3,600`) | `bangla_asr_per_pct` | `7.81` | `22.55` | `BASELINE` | Voice v0.2 GAN baseline (`bn-IN`, Schema v1). |
| `EXP-SENSE-000` | `sense` | L4 (`5,400`) | `vashantor_cer_pct` | `10.67` | `38.68` | `BASELINE` | Sense v0.3 4-mode looped INT8 baseline. |
| `EXP-READ-001` | `read` | T4 (`1,835`) | `printed_int8_cer_pct` | `2.56` | `6.19` | `KEEP` | Wave A Read v1.0 (`DBNet-Lite` IoU `0.9126` + `SVTR-LCNet` `0` SGM). |
| `EXP-EAR-001` | `ear` | L4 (`1,446`) | `val_cer_pct` | `100.00` | `23.90` | **`DISCARD`** | 14L Post-LN FastConformer suffered CTC blank collapse at step `7,000`. |
| `EXP-EAR-002` | `ear` | T4 (`3,230`) | `subakko_stream_int8_cer_pct` | `40.87` | `23.91` | `KEEP` | Pre-Norm + Causal ALiBi + blank bias `-1.0` broke collapse (`+19.8 pp` stream gap diagnosed). |
| `EXP-VOICE-001` | `voice` | L4 (`10,092`) | `bn_in_pro_per_pct` | `7.81` | `9.95` | `KEEP` | Multi-locale 4-speaker Voice v2.0 (`18.69 h`, Safe-INT8 `9.13`/`9.95 MB`). |
| `EXP-READ-002` | `read` | T4 (`2,001`) | `printed_int8_cer_pct` | `2.80` | `7.01` | **`DISCARD`** | 3-GlobalBlock + unfiltered `BN-HTRd` beat Tesseract (`61.52%` vs `73.15%`) but regressed Print `2.56% -> 2.80%`. |
| `EXP-VOICE-001b` | `voice` | T4 (`877`) | `bangla_asr_per_pct` | **`5.00`** | **`9.95`** | **`KEEP`** | Untruncated (`440` tok, `N=160`) audit: Pro **`5.00%`**, Lite **`6.02%`** vs Human `10.54%`. |
| `EXP-SENSE-001` | `sense` | T4 (`12,727`) | `vashantor_cer_pct` | **`18.17`** | **`48.13`** | **`KEEP`** | 10-mode Sense v2.0 Pure-INT8 (`86.00%` region ID record, `2.32%` `<punct>`, `90.2 tok/s`). |
| `EXP-EAR-004` | `ear` | T4 (`5,315`) | `subakko_stream_int8_cer_pct` | **`16.59`** | **`23.31`** | **`KEEP`** | `74.52 h` + 3-stage stem caches + `cache_len` + Beam-8 cut SUBAK `-24.28 pp` (`1.72e-5` parity). |
| `EXP-READ-003` | `read` | T4 (`2,621`) | `printed_int8_cer_pct` | **`2.14`** | **`6.19`** | **`KEEP`** | Lean `num_global=2` + exact-valley `BN-HTRd` filter + 2-stage SWA beat all 4 splits (`19.27%` HTR). |
| `EXP-VOICE-002` | `voice` | T4 (`9,578`) | `bangla_asr_per_pct` | `5.04` | `9.95` | **`DISCARD`** | Single-speaker `d9/d1` `SUBAK.KO` + decoupled GAN hit `5.04%` Pro (`f0_err 0.703 st`), narrowly missing `5.00%` L4 frontier. |
| `EXP-SENSE-003` | `sense` | T4 (`14,071`) | `vashantor_cer_pct` | `21.67` | `48.13` | **`DISCARD`** | 150m T4 cold-start + `8,980` real Ear `<fix>` cut `<register>` `-52.95 pp` (`11.34%`), but polish upsampling regressed Vashantor `18.17% -> 21.67%`. |
| `EXP-VOICE-003` | `voice` | T4 (`9,738`) | `bangla_asr_per_pct` | `6.95` | `9.95` | **`DISCARD`** | Multi-studio `bn-BD` (`959` clips) cut Lite FP32 PER to `5.76%` (`-0.34 pp`), but 4-speaker female cluster diluted Pro-A (`6.95%` vs `5.00%`). |
| `EXP-READ-004` | `read` | T4 (`3,217`) | `printed_int8_cer_pct` | **`2.02`** | **`6.19`** | **`KEEP`** | Wild-Document Camera Aug + 3-stage warm-restart (`6.19 MB`, `154.59 ms`/page): new Printed record **`2.02%`** + Wild Camera **`7.33%`** vs Tesseract `21.02%`. |
| `EXP-EAR-005` | `ear` | T4 (`1,683`) | `val_cer_pct` | `99.96` | `23.31` | **`DISCARD`** | Step-0 log-mel RIR + SpecAugment v2 caused CTC blank plateau at step `8,750` (`loss=5.81`); early-stopped to save GPU CU. |

---

## Live Telemetry Schema & Community Submissions

Running `python3 -m bench.runner run --axis all --output results/telemetry/bench_v1.json` emits `schema_version: 1` with an ordered 8-element `axes` array where each axis reports `"status": "ok"` (or `"degraded"` on any gate violation), typed boolean `gates`, and raw `metrics`.

External researchers contributing Bangla edge models can validate submissions against [`benchmarks/schema/submission_v2.schema.json`](../benchmarks/schema/submission_v2.schema.json) using `python3 scripts/validate_bench_submission.py <submission.json>` (rejects non-permissive licenses such as `CC-BY-SA`, shards `>= 30 MB`, or `leakage_violations > 0`) and open a PR via [`.github/PULL_REQUEST_TEMPLATE/shobdo_bench_submission.md`](../.github/PULL_REQUEST_TEMPLATE/shobdo_bench_submission.md).
