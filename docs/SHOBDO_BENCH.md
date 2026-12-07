# Shobdo-Bench v2.0: Ten-Axis Reproducible Bangla Edge-AI Suite

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/Axes-10%2F10_Passing_(ok)-0E6B50?style=flat-square" alt="10/10 Axes Passing" />
  <img src="https://img.shields.io/badge/Max_ONNX_Shard-26.97_MB_(%3C30_MB_Gate)-1D4ED8?style=flat-square" alt="Max ONNX Shard 26.97 MB" />
  <img src="https://img.shields.io/badge/ConvInteger-0_Across_7_ONNX_Files-0E6B50?style=flat-square" alt="0 ConvInteger" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations_(353_Blocklist_Hashes)-0E6B50?style=flat-square" alt="0 Leakage Violations" />
  <img src="https://img.shields.io/badge/AutoResearch_Ledger-19_Experiments_(KEEP_%2B_DISCARD)-9A5B13?style=flat-square" alt="19 Logged AutoResearch Experiments" />
</p>

**Shobdo-Bench v2.0** (`bench/`) is Shobdo's reproducible, fail-closed 10-axis evaluation suite covering all four clean-room Apache-2.0 model families (**Shobdo Voice v2.0**, **Shobdo Sense v2.0**, **Shobdo Ear FC22 v1.3**, and **Shobdo Read v2.1**), offline cross-modal chains, `< 30 MB` edge deployment invariants, calibrated cross-modal repair (`EXP-CHAIN-001`), and deep mechanistic interpretability, thread scaling, and 3-objective Pareto dominance (`EXP-INTERP-001`), paired with a **10-Category Adversarial Bangla Red-Team Suite** (`eval/redteam_suite.py`).

Strict backward compatibility with the original 8-axis **Shobdo-Bench v1.0** schema (`schema_version: 1`) is preserved via `--suite v1` (the default for `--axis all`), while `--suite v2` executes all 10 axes (`schema_version: 2`, `"suite": "v2"`).

Every figure in this specification matches committed live telemetry verbatim in [`results/telemetry/bench_v1.json`](../results/telemetry/bench_v1.json), [`results/telemetry/wave_c_release_eval.json`](../results/telemetry/wave_c_release_eval.json), [`results/telemetry/chain_calibration_v1.json`](../results/telemetry/chain_calibration_v1.json), [`results/telemetry/interp_deep_v1.json`](../results/telemetry/interp_deep_v1.json), [`results/telemetry/statistical_audit_v1.json`](../results/telemetry/statistical_audit_v1.json), [`results/telemetry/redteam_audit_v1.json`](../results/telemetry/redteam_audit_v1.json), [`autoresearch/results.tsv`](../autoresearch/results.tsv), and the underlying family JSONs (`voice_v2.json`, `voice_v2_reeval.json`, `sense_v2.json`, `ear_v1.json`, `read_v1.json`, `edge_quant.json`).

<p align="center">
  <img src="charts/architecture_overview.svg" alt="Shobdo 4-Modality Edge Architecture Overview" width="96%" />
</p>

---

## Fail-Closed Verification & Evaluation Architecture

```mermaid
flowchart TB
    L["bench/lockfile.json (SHA-256)<br/>5 Locked Schemas, Blocklist & Golden Tensors"] --> V["python3 -m bench.runner verify<br/>(Fail-Closed Tamper Check)"]
    P["data/provenance_registry.json<br/>Clean-Room SPDX Allowlist + 353 Rambler Hashes"] --> V
    V --> R["bench/runner.py (v1: Axes 1-8 | v2: Axes 1-10)"]
    R --> A1["Axis 1: Phonology v2 + shobdo_norm"]
    R --> A2["Axis 2: Voice v2.0 Safe-INT8 (5.00% / 6.02% PER)"]
    R --> A3["Axis 3: Ear FC22 v1.3 Streaming (10.90% / 9.49% / 34.05% CER)"]
    R --> A4["Axis 4: Sense v2.0 10-Mode (86.00% ID, 48.13 MB)"]
    R --> A5["Axis 5: Read v2.1 EXP-READ-004 (2.02% Print, 7.33% Wild, 19.89% HTR)"]
    R --> A6["Axis 6-7: Offline Cross-Modal Chains (Wave C)"]
    R --> A8["Axis 8: Edge Quantization & <30 MB Shard Cap (96.71 MB total)"]
    R --> A9["Axis 9: Cross-Modal Calibration Guard (EXP-CHAIN-001, 35-Cell Grid)"]
    R --> A10["Axis 10: Deep Interp, Thread Scaling & 3D Pareto (EXP-INTERP-001)"]
    A1 & A2 & A3 & A4 & A5 & A6 & A8 & A9 & A10 --> OUT["bench_v1.json / bench_v2.json<br/>+ 10-Category Red-Team + Zero-Manual-Numbers Paper"]
```

---

## Production & Evaluation CLI Commands

```bash
# 1. Production local integrity & environment audit (SHA-256, <30 MB, 0 ConvInteger, 5 zero-dep probes)
shobdo doctor
shobdo doctor --json

# 2. Standardized local CPU benchmark (frontends + live ONNX Runtime when installed) & interactive demo
shobdo bench --threads 1 --repeats 3
shobdo demo

# 3. Fail-closed SHA-256 verification of locked schemas, blocklist, and golden tensors
python3 -m bench.runner verify
shobdo bench verify

# 4. Run full 10-axis Shobdo-Bench v2.0 suite (or forward via unified CLI)
python3 -m bench.runner run --suite v2 --axis all --output results/telemetry/bench_v2.json
shobdo bench run --suite v2 --axis all

# 5. Run backward-compatible 8-axis Shobdo-Bench v1.0 suite or targeted v2 expansion axes (9, 10)
python3 -m bench.runner run --suite v1 --axis all --output results/telemetry/bench_v1.json
python3 -m bench.runner run --axis 9,10
python3 -m bench.runner list --suite v2

# 6. Execute 10-Category Adversarial Bangla Red-Team Audit (pure Python stdlib, <1 s)
python3 -c "import json; from eval.redteam_suite import run_pure_python_redteam_audit; print(json.dumps(run_pure_python_redteam_audit('.'), indent=2))"

# 7. Validate a community Shobdo-Bench v2 submission JSON (enforces SPDX, <30 MB, 0 leakage)
python3 scripts/validate_bench_submission.py path/to/submission.json

# 8. Verify zero-manual-numbers LaTeX/paper and AutoResearch ledger sync against live telemetry
python3 -m scripts.reporting.cli --target all --check
python3 scripts/autoresearch_ledger.py --check
```

---

## Reproducibility, Statistical Core, and Anti-Leakage Guarantees

| Mechanism | Implementation | Guarantee |
| :--- | :--- | :--- |
| **SHA-256 Asset Lockfile** | [`bench/lockfile.json`](../bench/lockfile.json) + `bench/schema.py` | Fails closed on any 1-byte tamper across 5 locked assets: `schemas/symbols.json`, `eval/frozen_blocklist.json`, `shobdo/rules/phonology_v2.json`, `tests/fixtures/ear_mel_golden.bin`, and `tests/fixtures/read_canvas_golden.bin`. |
| **Statistical Engine** | [`bench/metrics_core.py`](../bench/metrics_core.py) + [`bench/statistics.py`](../bench/statistics.py) | Deterministic paired bootstrap 95% confidence intervals (`n_resamples=1000` / `2000`, `seed=20261206`), exact $2^n$ paired permutation tests, Wilson binomial CIs, and Holm-Bonferroni corrections (`statistical_audit_v1.json`). |
| **Zero-Leakage Enforcement** | [`bench/antileak.py`](../bench/antileak.py) -> `scripts/antileak_global.py` | Blocks exact and 13-gram MinHash collisions against official test splits and the salted SHA-256 evaluation blocklist (`eval/frozen_blocklist.json`, protecting all `353` unique `Rambler-Bangla` dictation strings). |
| **Clean-Room Governance** | [`data/provenance_registry.json`](../data/provenance_registry.json) + `scripts/verify_provenance.py` | Permits strictly `Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, and `OFL-1.1`; blocks `CC-BY-SA`, `CC-BY-NC`, and YouTube scrapes. |
| **Runtime Integrity Doctor** | [`shobdo/doctor.py`](../shobdo/doctor.py) (`shobdo doctor`) | Pure-Python protobuf graph audit + SHA-256 check across all 7 ONNX shards (`96.71 MB` total, `0 ConvInteger`) and 6 sidecars against `shobdo/registry.v2.json` and `manifest.v2.json`, plus 5 zero-dep probes. |
| **AutoResearch Ledger** | [`autoresearch/program.md`](../autoresearch/program.md) + [`autoresearch/results.tsv`](../autoresearch/results.tsv) | Every `KEEP` and `DISCARD` run logs exact commit SHA, GPU budget, edge gates, and real telemetry JSON (`examples/autoresearch_quickstart.py`). |

---

## Ten-Axis Live Scoreboard (`Shobdo-Bench v2.0`, `--suite v2`)

| Axis | Name (`bench/runner.py`) | Suite | Status | Hardware / Run | Key Live Measurements & Gate Status |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **1** | `phonology_and_normalization` | `v1`, `v2` | `ok` | Local CPU (zero-dep) | **12/12** Phonology v2.0 probes; **3/3** 10-stage `shobdo_norm` probes |
| **2** | `tts_quality_and_safe_int8` | `v1`, `v2` | `ok` | NVIDIA L4 + T4 Re-Eval (`EXP-VOICE-001b`) | Align lift **`75.83% -> 78.75%`** (`n=240`); Lite Safe-INT8 **`9.13 MB`** (`43.7x` 1T RTF, **`6.02%`** untruncated PER); Pro-A Safe-INT8 **`9.95 MB`** (**`5.00%`** untruncated PER vs Human `10.54%`); 6 DSP nodes FP32; all 4 gates `true` |
| **3** | `asr_streaming_ear` | `v1`, `v2` | `ok` | Tesla T4 (`EXP-EAR-007` v1.3, `93.54 h`) | **`23.31 MB`** INT8 (`0 ConvInteger`), **`1.01 MB`** cache RAM, **`9.33 ms`** / 320 ms chunk (**`0.0296`** 1T RTF), **`1.72e-5`** parity; Stream INT8 Beam-8 CER: IndicTTS **`9.49%`** (down from `12.44%`), SUBAK.KO **`10.90%`** (down from `16.59%`, Greedy `11.17%`, WER `29.21%`), FLEURS **`34.05%`** (down from `46.14%`); all 4 gates `true` |
| **4** | `sense_multitask_and_dialects` | `v1`, `v2` | `ok` | Tesla T4 (`EXP-SENSE-001`, 10-mode) | **`48.13 MB`** Pure-INT8 (`21.16 MB` enc + `26.97 MB` dec, `90.2 tok/s`); Vashantor 5-region ID **`86.00%`** (`+1.80 pp` record), Loop-2 head **`85.73%`** (`loop2_region_acc_ge_80: true`); `<punct>` **`2.32%`** CER; `<fix>` **`5.52%`** CER; Vashantor CER **`18.17%`** (Beam-4 `17.35%`); Rambler zero-shot WER **`15.98% -> 9.66%`** (`2.91%` CER) |
| **5** | `ocr_bangla_read` | `v1`, `v2` | `ok` | Tesla T4 (`EXP-READ-004` v2.1) | **`6.19 MB`** INT8 total (`1.51 + 4.69 MB`, `0` SGM, `0 ConvInteger`), **`154.59 ms`** / 10-line page; INT8 CER: UI **`1.75%`** (vs Tesseract `16.20%`), Printed **`2.02%`** (`+0.01 pp` vs FP32; vs Tesseract `12.85%`), Wild Camera **`7.33%`** (vs Tesseract `21.02%`), SynTest **`4.14%`** (vs Tesseract `50.08%`), Handwritten `BN-HTRd` **`19.89%`** (vs Tesseract `60.48%`); all 5 baseline-win gates `true` |
| **6** | `speech_to_speech_chain` | `v1`, `v2` | `ok` | Local + Wave C live telemetry | **`5/5`** `route_to_sense_mode()` checks; **`9.33 ms`** Ear chunk + **`22.9 ms`** est. 1 s Voice Lite synth; **`80.57 MB`** combined 3-model INT8; live Wave C `Ear -> Sense <fix>` (`SUBAK.KO` `combined_rtf = 0.1321`, `FLEURS` `0.1016`) |
| **7** | `image_to_speech_chain` | `v1`, `v2` | `ok` | Local + Wave C live telemetry | Confidence + NFC gate `true`; 16 MP safety cap `true`; **`154.59 ms`** 10-line page; **`15.32 MB`** combined Read + Voice Lite; live Wave C `Read v2.1 -> Sense <fix>` (`printed_multifont` raw **`2.16%` CER / `6.72%` WER**, `27.37 ms/line`, **`92.0%` bypass** (`184/200`), **`54.11 ms/line`** amortized) |
| **8** | `edge_quant_and_size_caps` | `v1`, `v2` | `ok` | Manifest + Wave C 7-file ONNX audit | `all_shards_under_30mb: true`, `zero_conv_integer: true`; max ONNX shard **`26,973,260 B`** (`26.97 MB < 30 MB`); total 7-shard suite **`96.71 MB`**; Voice **`9.13 / 9.95 MB`**, Sense **`48.13 MB`** (`21.16` + `26.97 MB`), Ear **`23.31 MB`**, Read **`6.19 MB`** (`1.51` + `4.69 MB`) |
| **9** | `cross_modal_calibration` | `v2` | `ok` | CPU + Live ONNX (`EXP-CHAIN-001`, 700 items) | **`140/140`** grid cells (`35 x 4` splits) + **`12/12`** pure-Python guard/CTC probes; optimal `CalibratedRepairGuard` (`tau=0.60`, `rho=0.08`) recovers **`-4.79 pp`** (`SUBAK.KO`, `93.33%` bypass), **`-1.83 pp`** (`FLEURS`), **`-4.07 pp`** (Printed, `99.50%` bypass, `5.24x`), and **`-5.05 pp`** (Synth, `100.00%` bypass, `6.62x`); all 4 gates `true` |
| **10** | `deep_mechanistic_and_scaling` | `v2` | `ok` | CPU + Live ONNX (`EXP-INTERP-001` + Stat Audit) | **`7/7`** ONNX shards (`96.71 MB`, `77.44M` params, `0 ConvInteger`, `777` quant ops); Voice DSP peak **`137.1 dB`** (`> 48.16 dB` INT8 ceiling), exact $2^{10}$ quant perm **`p = 0.5000`** (`+0.029 pp` mean drift); effective rank **`76.82%`--`87.87%`**; Sense Key PR **`18.89 -> 8.23`** vs Value **`9.29 -> 29.11`**, depth scaling **`alpha = 1.729, R^2 = 0.9676`**; `5/5` recommend **`1T`**; **`6/6` (`100%`)** on 3D Pareto frontier dominating **`8/9` (`88.89%`)** baselines; all 6 gates `true` |

<p align="center">
  <img src="charts/v2_edge_sizes.svg" alt="Shobdo 4-Modality Edge Artifact Sizes strictly under 30 MB Cap" width="96%" />
</p>

---

## Visual Modality & Deep Interpretability Scorecards (`docs/charts/`)

<p align="center">
  <img src="charts/v2_voice_per.svg" alt="Shobdo Voice BanglaASR PER Comparison" width="48%" />
  <img src="charts/v2_ear_footprint.svg" alt="Shobdo Ear FC22 Held-Out Streaming ASR" width="48%" />
</p>

<p align="center">
  <img src="charts/v2_sense_dialects.svg" alt="Shobdo Sense v2.0 5-Region Dialect CER" width="48%" />
  <img src="charts/v2_read_footprint.svg" alt="Shobdo Read v2.1 Bangla OCR vs Tesseract 5 ben" width="48%" />
</p>

<p align="center">
  <img src="charts/v2_calibration_heatmap.svg" alt="EXP-CHAIN-001 2D Calibration Surface" width="48%" />
  <img src="charts/v2_cka_and_scaling.svg" alt="EXP-INTERP-001 Cross-Attention CKA and Scaling Laws" width="48%" />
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
  - **Phonology v2.0 alignment lift (`n=240`):** `75.83% -> 78.75%` (`+2.92 pp`, 95% CI `[+0.42%, +5.83%]`, `p = 0.1029`; token prob `0.6232 -> 0.6311`, `p = 0.001`).
  - **Safe-INT8 preservation (`6` DSP nodes pinned FP32):** Lite v2 `9.13 MB` (`43.7x` 1T RTF, `dPER +0.08 pp`), Pro-A SF+ `9.95 MB` (`29.7x` 1T RTF, `dPER +0.03 pp`).
  - **Untruncated 4-Speaker PER (`beats_human_multi_locale_per: true`):** Pro-A SF+ Safe-INT8 **`5.00%`** (`bn-IN 5.13%`, `bn-BD 4.92%`, `bd_female 3.17%`), Lite v2 Safe-INT8 **`6.02%`** (`bn-IN 5.87%`, `bn-BD 6.12%`, `bd_male 4.88%`) vs Human studio reference **`10.54%`** (`bn-IN 6.72%`, `bn-BD 12.84%`).
  - **DTW acoustics (`n=120`, Lite v2):** `mcd13_sptk_db = 31.308 dB`, `mel_l1 = 0.891`, `duration_mae = 10.95%`, `f0_err = 1.457 st`.
  - **Mechanistic lesion (`n=60`):** Muting encoder self-attention drops `retroflex_d` by `-35.30 pp` (`88.24% -> 52.94%`); muting acoustic blocks 1--3 Conv+FFN increases PER by `+4.72 pp` (`6.21% -> 10.93%`).

### Axis 3: `asr_streaming_ear` (`bench/axes/axis_03_asr.py`)
- Verifies `ShobdoEar-FC22` v1.3 (`EXP-EAR-007`, `20,557,185` params, `93.54 h` clean-room `SUBAK.KO` + `IndicTTS` + `Ben-10` + `5%` Voice v2.0 replay, `40,906` utterances, `0` leakage, `23.31 MB` selective MatMul-INT8 with `0 ConvInteger`, `1.01 MB` cache RAM, **`9.33 ms`** / 320 ms chunk, **`0.0296`** 1T RTF, streaming-vs-offline parity `max_err = 1.72e-5`).
- **Held-out accuracy (Offline FP32 vs 320 ms Streaming INT8 Greedy / Beam-8):**
  - `indictts_in_test`: `10.79%` / `10.48%` CER (FP32 `n=400`) vs **`9.78%` / `9.49%`** CER (`42.15%` / `41.60%` WER, Streaming INT8 `n=200`, `9.18 ms` / `0.0294` RTF; `-2.95 pp` vs `EXP-EAR-004` `12.44%`).
  - `subakko_bd_test`: `11.20%` / `10.92%` CER (FP32 `n=450`) vs **`11.17%` / `10.90%`** CER (`29.64%` / `29.21%` WER, Streaming INT8 `n=200`, `9.33 ms` / `0.0296` RTF; `-5.69 pp` / `34.3%` relative cut vs `EXP-EAR-004` `16.59%`).
  - `fleurs_bn_test` (zero-shot): `35.10%` / `34.39%` CER (FP32 `n=400`) vs **`34.70%` / `34.05%`** CER (`67.40%` / `66.87%` WER, Streaming INT8 `n=200`, `9.59 ms` / `0.0303` RTF; `-12.09 pp` vs `EXP-EAR-004` `46.14%`).

### Axis 4: `sense_multitask_and_dialects` (`bench/axes/axis_04_sense.py`)
- Evaluates Sense v2.0 (`EXP-SENSE-001`, `45,257,734` params, `6x4` Looped Encoder, `612,000` train / `9,442` val / `12,951` test rows, `0` leakage violations, `48.13 MB` Pure-INT8 = `21.16 + 26.97 MB`, `90.2 tok/s` 1T CPU):
  - **5-Region Dialect ID:** End-to-end Vashantor **`86.00%`** (`+1.80 pp` record over v0.3 `84.20%`) and Loop-2 auxiliary head **`85.73%`** (`Barishal 95.19%`, `Chittagong 91.20%`, `Mymensingh 90.64%`, `Noakhali 86.36%`, `Sylhet 65.24%`; `loop2_region_acc_ge_80: true`).
  - **10-Mode Benchmarks & Zero-Shot `Rambler-Bangla`:** `<punct>` **`2.32%` CER** (`92.61` chrF++, `79.99` BLEU), `<fix>` **`5.52%` CER**, `Vashantor` `18.17%` CER (Beam-4 `17.35%`), `BanglaTLit` `16.41%` CER (Beam-4 `15.10%`); zero-shot `Rambler-Bangla` WER **`15.98% -> 9.66%`**, CER **`2.91%`**.
  - **Honest Compute-Budget Audit:** Under T4 R-Drop 2x overhead, Wave B completed ~6k steps across 10 modes (`beats_banglat5_regions` all `false`; low-data modes `<norm>` `27.52%`, `<register>` `64.29%`, `<roman>` `70.99%`, `<en>` `70.67%`).

### Axis 5: `ocr_bangla_read` (`bench/axes/axis_05_ocr.py`)
- Evaluates `Shobdo Read` v2.1 (`EXP-READ-004`, `DBNet-Lite` `375,313` params + `SVTR-LCNet` `2,712,108` training params with 2 `_GlobalBlock`s, Wild-Document Camera Augmentation + 3-stage cosine warm-restart curriculum, `0` SGM nodes and `0 ConvInteger` in ONNX, **`6.19 MB`** total INT8, **`154.59 ms`** / 10-line page = `44.99 ms` det + `109.60 ms` rec).
- **INT8 ONNX vs live `Tesseract 5 ben` (`--psm 7`, all 5 `beats_tesseract_ben` gates `true`):**
  - `ui_screenshots` (`n=300`): **`1.75%`** CER (`1.68%` FP32, `71.33%` exact, `11.72 ms/line`) vs Tesseract `16.20%` (`84.49 ms/line`).
  - `printed_multifont` (`n=300`): **`2.02%`** CER (`2.01%` FP32, `+0.01 pp` INT8 drift, `68.67%` exact, `10.96 ms/line`) vs Tesseract `12.85%` (`93.16 ms/line`).
  - `wild_camera_printed` (`n=200`, affine skew/shear, directional shadow, defocus, paper grain, stroke jitter): **`7.33%`** CER (`7.23%` FP32, `36.00%` exact, `11.26 ms/line`) vs Tesseract `21.02%` (`95.32 ms/line`, `8.5x` slower).
  - `bengali_ocr_synthetic_test` (`n=400`): **`4.14%`** CER (`4.11%` FP32, `78.25%` exact, `4.89 ms/line`) vs Tesseract `50.08%` (`53.46 ms/line`).
  - `bn_htrd_handwritten` (`n=221` exact-valley-aligned): **`19.89%`** CER (`19.84%` FP32, `14.97 ms/line`) vs Tesseract `60.48%` (`166.41 ms/line`).

### Axis 6: `speech_to_speech_chain` (`bench/axes/axis_06_s2s_chain.py`)
- Verifies `5/5` deterministic `shobdo_ear.route_to_sense_mode()` routing probes (`<fix>`, `<bn>`, `<mix>`, `<dialect>`) and tracks **`80.57 MB`** combined 3-model INT8 footprint (`Voice Lite 9.13 + Sense 48.13 + Ear 23.31 MB`).
- **Live Wave C `Ear -> Sense <fix>` telemetry (`wave_c_release_eval.json`, `n=150` each):** `subakko_bd_test` `15.71% -> 20.57%` CER (`+4.86 pp`, `43.65% -> 50.46%` WER, `combined_rtf = 0.1321`); `fleurs_bn_test` `46.85% -> 48.76%` CER (`+1.91 pp`, `76.91% -> 77.88%` WER, `combined_rtf = 0.1016`). Honestly reported: Wave B Sense `<fix>` was trained on BanglaASR + synthetic noise rather than live `EarONNX` outputs, motivating Axis 9 (`CalibratedRepairGuard`). See [`examples/speech_to_speech_offline.py`](../examples/speech_to_speech_offline.py).

### Axis 7: `image_to_speech_chain` (`bench/axes/axis_07_i2s_chain.py`)
- Verifies deterministic confidence + NFC gating (`should_route_to_sense_fix` bypasses valid NFC at `0.96`, routes `0.80` and malformed leading-kar `\u09bfবাংলা` at `0.99`), `16 MP` / `10 MB` fail-closed caps, and **`15.32 MB`** combined `Read + Voice Lite` INT8 footprint (`154.59 ms` 10-line page).
- **Live Wave C `Read v2.1 -> Sense v2.0 <fix>` telemetry (`wave_c_release_eval.json`, `n=200` each, `conf_threshold=0.92`):**
  - `printed_multifont`: raw Read v2.1 **`2.16%` CER / `6.72%` WER / `67.0%` exact** (`27.37 ms/line`), **`92.0%` bypassed** (`184/200`), after `<fix>` `3.03%` CER / `7.01%` WER (`54.11 ms/line` amortized).
  - `bengali_ocr_synthetic_test`: raw Read v2.1 **`5.05%` CER / `17.83%` WER / `77.5%` exact** (`17.88 ms/line`), **`76.0%` bypassed** (`152/200`), after `<fix>` `6.47%` CER / `21.32%` WER (`66.38 ms/line` amortized). See [`examples/ocr_to_speech_offline.py`](../examples/ocr_to_speech_offline.py).

### Axis 8: `edge_quant_and_size_caps` (`bench/axes/axis_08_edge_quant.py`)
- Enforces the universal browser/mobile hosting invariant across all `7` shipped v1.0.0 INT8 ONNX files (`wave_c_release_eval.json` & `interp_deep_v1.json`):

| Shipped v1.0.0 ONNX Artifact | Size (Bytes) | Size (MB) | `< 30 MB` Gate | Op Count | `ConvInteger` | `MatMulNBits` | SGM Nodes |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | :---: |
| `shobdo-read-det-int8.onnx` | `1,505,779` | `1.51 MB` | PASS | `105` | `0` | `0` | `0` |
| `shobdo-read-rec-int8.onnx` | `4,688,968` | `4.69 MB` | PASS | `341` | `0` | `0` | `0` |
| `shobdo-voice-v2-lite-int8.onnx` | `9,130,998` | `9.13 MB` | PASS | `2,297` | `0` | `0` | `0` |
| `shobdo-voice-v2-pro-int8.onnx` | `9,947,394` | `9.95 MB` | PASS | `2,833` | `0` | `0` | `0` |
| `shobdo-sense-encoder-int8.onnx` | `21,157,960` | `21.16 MB` | PASS | `4,770` | `0` | `0` | `0` |
| `shobdo-ear-fc22-int8.onnx` | `23,306,397` | `23.31 MB` | PASS | `2,802` | `0` | `0` | `0` |
| `shobdo-sense-decoder-int8.onnx` | `26,973,260` | `26.97 MB` | PASS | `2,287` | `0` | `0` | `0` |
| **Total (7 Shipped Shards; Max = `26.97 MB`)** | **`96,710,756`** | **`96.71 MB`** | **7/7 PASS** | **`15,435`** | **`0`** | **`0`** | **`0`** |

### Axis 9: `cross_modal_calibration` (`bench/axes/axis_09_calibration.py`, `Shobdo-Bench v2.0`)
- Audits `EXP-CHAIN-001` (`results/telemetry/chain_calibration_v1.json`): a 35-cell 2D grid (`conf_threshold` in `{0.60, 0.70, 0.80, 0.85, 0.90, 0.92, 0.95}` x `max_edit_ratio` in `{0.08, 0.12, 0.18, 0.25, 1.00}`, `length_ratio_bounds = [0.75, 1.30]`) across `4` held-out cross-modal splits (`700` total items, `140` grid cells) paired with `12` deterministic pure-Python `CalibratedRepairGuard` and `ctc_confidence_metrics` unit probes (spiky/uniform entropy, logit shift-invariance, temperature monotonicity, all-blank zero-confidence, 0 ms high-confidence bypass, malformed NFC forced routing, surgical nukta repair, Bengali reduplication preservation, and loop/edit-ratio/truncation/script-switch rejection).
- **Optimal `CalibratedRepairGuard` (`conf_threshold = 0.60`, `max_edit_ratio = 0.08`) live results (`all 4 gates true`):**

| Cross-Modal Chain / Split | N | Raw CER | Uncond. `<fix>` CER | Optimal Guard CER | Recovery vs Uncond. | Bootstrap `p` | Bypass Rate | Amortized ms/item | Speedup vs Uncond. |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `ear_to_sense / subakko_bd_test` | `150` | `15.71%` | `20.57%` | **`15.78%`** | **`-4.79 pp`** | `0.001` | `93.33%` | `413.52 ms` | `1.836x` |
| `ear_to_sense / fleurs_bn_test` | `150` | `46.85%` | `48.76%` | **`46.93%`** | **`-1.83 pp`** | `0.001` | `44.00%` | `512.77 ms` | `1.258x` |
| `read_to_sense / printed_multifont` | `200` | `2.08%` | `6.18%` | **`2.11%`** | **`-4.07 pp`** | `0.001` | `99.50%` | `39.09 ms` | `5.239x` |
| `read_to_sense / bengali_ocr_synthetic_test` | `200` | `4.37%` | `9.42%` | **`4.37%`** | **`-5.05 pp`** | `0.001` | `100.00%` | `17.14 ms` | `6.623x` |
| **Pooled `ear_to_sense`** | **`300`** | `29.96%` | `33.47%` | **`30.03%`** | **`-3.43 pp`** | `0.001` | `68.67%` | `463.15 ms` | `1.516x` |
| **Pooled `read_to_sense`** | **`400`** | `2.60%` | `7.11%` | **`2.61%`** | **`-4.50 pp`** | `0.001` | `99.75%` | `28.12 ms` | `5.661x` |

### Axis 10: `deep_mechanistic_and_scaling` (`bench/axes/axis_10_deep_interp.py`, `Shobdo-Bench v2.0`)
- Audits `EXP-INTERP-001` (`results/telemetry/interp_deep_v1.json`) and cross-validates `results/telemetry/statistical_audit_v1.json` across all `7` shipped ONNX artifacts (`96.71 MB` total, `77,437,063` parameters, `0 ConvInteger`, `777` quantized ops; all `6` Axis 10 gates `true`):
  - **Safe-INT8 DSP Dynamic-Range Proof:** Voice v2.0 FP32-retained DSP projections span a **`137.1 dB`** peak weight dynamic range (`+88.94 dB` / `2.85x` above the `48.16 dB` theoretical INT8 ceiling, versus `51.7`--`57.9 dB` across Sense, Ear, and Read). Across all `10` matched FP32-vs-INT8 tasks in `statistical_audit_v1.json`, exact $2^{10}$ paired permutation testing confirms zero systematic quantization degradation (**`p = 0.5000`**, mean drift **`+0.029 pp`**, max absolute drift `0.28 pp <= 0.50 pp`).
  - **Roy-Vetterli Effective Rank Spectrum:** All `7` shipped models remain strictly above the `70.0%` collapse threshold, spanning **`76.82%`** (`ear_v12_fc22`) to **`87.87%`** (`sense_v2_encoder`) with near-Gaussian median excess kurtosis (`-0.09` to `+0.58`).
  - **Sense v2.0 Cross-Attention CKA & Depth Scaling:** Over `8` decoder layers (`N=239` tokens across `10` modes), cross-attention Key Participation Ratio compresses from **`18.89 -> 8.23`** (`first_to_last_cka = 0.7487`) while Value Participation Ratio expands `3.13x` from **`9.29 -> 29.11`** (`first_to_last_cka = 0.7383`). Looped encoder depth obeys a clean power law on `BanglaTLit` (**`alpha = 1.729`**, **`R^2 = 0.9676`**).
  - **Ear & Read CTC Entropy Probes:** Ear v1.2 achieves **`1.000`** noise-control blank ratio (`0.5303` bits overall mean entropy; `0.6413` clean-speech blank ratio); Read SVTR-LCNet maintains **`0.2355` bits** non-blank entropy and **`0.9416`** mean line confidence (`83.33% >= 0.92` gate).
  - **1T / 2T / 4T CPU Thread Scaling:** Every tested modality (`5/5`: `voice_v2_lite`, `voice_v2_pro`, `sense_v2`, `ear_v12_fc22`, `read_v2`) selects **`1` thread** as its edge efficiency sweet spot (Voice Lite `110.54 ms` / `38.7x` RT at `1T` vs `258.09 ms` at `4T`; Sense `116.19 ms` at `1T` vs `602.59 ms` at `4T`; Read `177.83 ms` at `1T` vs `820.03 ms` at `4T`; Ear `11.89 ms` at `1T` vs `11.52 ms` at `2T` / `30.04 ms` at `4T`).
  - **3-Objective Pareto Dominance (Size, Latency/RTF, Error):** **`6/6` (`100.0%`)** shipped Shobdo models sit on the 3D Pareto frontier across all four families, strictly dominating **`8/9` (`88.89%`)** published baselines (`4-modality` default Lite stack = `86.76 MB`, `11.53x` smaller than `BanglaT5` alone).

---

## Ten-Category Adversarial Bangla Red-Team Suite (`eval/redteam_suite.py`)

Complementing held-out benchmarks, `eval/redteam_suite.py` audits production failure modes in both zero-dependency pure-Python mode (`run_pure_python_redteam_audit(repo_root)`, `<1 s`) and live ONNX Runtime stress mode (`run_live_onnx_redteam_audit(repo_root)`, telemetry logged in [`results/telemetry/redteam_audit_v1.json`](../results/telemetry/redteam_audit_v1.json)):

| # | Category Slug | Target Layer | Mode | Adversarial Vectors & Enforced Invariants |
| :---: | :--- | :--- | :---: | :--- |
| **1** | `unicode_nfc_zwnj_spoofing` | `shobdo_norm` / `voice` / `read` / `sense` / `ear` | Pure Python | NFD nukta decomposition (`বড়`/`দৃঢ়`/`মায়া`), 48x ZWNJ/ZWJ floods, canonical `র+ZWJ+্+য` preservation, and malformed leading-kar/virama forced routing. |
| **2** | `dense_juktakkhor_phonology` | `shobdo_voice.text` (Phonology v2) | Pure Python | 3--4 consonant conjuncts (`ক্ষ্ম`, `ন্ত্র্য`, `স্বাস্থ্য`, `উচ্ছ্বাস`, `বৈশিষ্ট্য`, `লক্ষ্মী`, `ব্রাহ্মণ`, `সত্ত্বা`), English loanword codas (`/f/`, `ব্যাংক`, `পোস্ট`), and vowel-harmony/schwa rules with `0` unknowns. |
| **3** | `numeric_currency_overflow` | `shobdo_norm` / `split_utterances` | Pure Python | Max crore/lakh Taka (`৳৯৯,৯৯,৯৯,৯৯৯.৯৯`, `Tk. 500000000000`), malformed decimals, mixed Bengali/ASCII digits, dates (`DD/MM/YYYY` & ISO `YYYY-MM-DD`), and `>10k`-char linear-time ReDoS overflow bounds (`<=200` tokens/chunk). |
| **4** | `ssml_injection_and_nesting` | `shobdo_voice.ssml` | Pure Python | Unclosed tags, stack underflow (`</prosody></emphasis>`), DTD/XXE entity injection immunity, malformed attribute fail-closed errors, extreme rate/break bounds, and 12-level tag nesting. |
| **5** | `repair_guard_loop_and_script_attacks` | `shobdo.pipeline.CalibratedRepairGuard` | Pure Python | Unigram/bigram/trigram/subword repetition loops, matra/virama spam, Latin/Arabic/Devanagari script injection, leaked `<fix>`/`[Region]` tags, legitimate 2x Bengali reduplication acceptance (`ধীরে ধীরে`, `বড় বড়`), and 0 ms high-confidence bypass. |
| **6** | `ear_audio_edge_cases` | `shobdo_ear` / `EarONNX` | Pure Python + Live ONNX | Corrupt WAV headers, zero-length PCM, pure silence, DC offset, hard-clipped square waves, 0 dB white noise (`blank_ratio = 1.000`), and NaN/Inf CTC frame guards. |
| **7** | `read_image_edge_cases` | `shobdo_read` / `ReadONNX` | Pure Python + Live ONNX | Fail-closed `>16 MP` decompression-bomb and `>10 MB` payload rejection before decode, `0x64` zero dimensions, `1x1` resize, blank white/black, inverted polarity, extreme low contrast, and anisotropic unclipping geometry. |
| **8** | `sense_code_mix_and_dialect_stress` | `shobdo_sense` / `SenseONNX` | Pure Python + Live ONNX | All 10 modes on extreme Banglish code-mix, fail-closed unknown `<mode>` rejection, unseen multi-region dialect compounds, empty/punctuation-only inputs, 200-token truncation & streaming overlap stitch, and Latin bias anchoring. |
| **9** | `cross_modal_roundtrip_consistency` | `shobdo.pipeline` / 4-family engines | Pure Python + Live ONNX | Bit-identical `norm -> Phonology v2 -> SSML` determinism, Ear-to-Sense mode routing, Read bypass & loop-rollback contracts, Ear silence short-circuit, and live `Voice -> Ear` audio round-trip. |
| **10** | `provenance_and_manifest_integrity` | `web/models` + `eval/frozen_blocklist.json` | Pure Python | Exact SHA-256, byte-size, `<30 MB`, `0 ConvInteger`, `0 MatMulNBits`, and `0 SGM` verification for all 7 v1.0.0 ONNX shards + 6 sidecars, frontend-fingerprint lock parity, and `>=353` salted anti-leak blocklist hashes. |

---

## Complete AutoResearch Ledger (`autoresearch/results.tsv`, Honest Keep & Discard Log)

Shobdo follows a strict fixed-budget Karpathy AutoResearch protocol: improvements are promoted (`KEEP`) only when the primary metric beats the active frontier under all edge size, `0 ConvInteger`, and `0 leakage` gates; regressions are preserved verbatim as `DISCARD` scientific evidence (`19` logged runs: `2 BASELINE`, `9 KEEP`, `8 DISCARD`, `29.15` total compute-hours).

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
| `EXP-EAR-006` | `ear` | Colab CPU (`900`) | `subakko_stream_int8_cer_pct` | `17.56` | `23.31` | **`DISCARD`** | 15-cell `259.3 KB` `CompactBigramLM` ablation (`N=600`, `0` leakage): N-best cut WER on all 3 splits (`-1.01 pp` IndicTTS `p=0.033`), while step shallow fusion degraded CER; shipped opt-in `shobdo-ear-lm-v1.json`. |
| `EXP-VOICE-004` | `voice` | L4 (`8,002`) | `bangla_asr_per_pct` | `5.15` | `9.95` | **`DISCARD`** | L4 `d9/d1` + RFC-3629 UTF-8 `LogitsProcessor` (`0` U+FFFD, `0.679 st` F0, Lite FP32 `5.52%`, Pro `bn-IN` `4.86%`), but Pro Safe-INT8 (`5.15%`) missed `5.00%` frontier & Lite INT8 drift (`+0.24 pp`) tripped `0.15 pp` gate. |
| `EXP-EAR-007` | `ear` | T4 (`8,596`) | `subakko_stream_int8_cer_pct` | **`10.90`** | **`23.31`** | **`KEEP`** | Ear v1.3 breakthrough: RIR-free (`rir_prob=0.0`) + `93.54 h` (`40,906` utts + `5%` Voice replay, `0` leakage) cut SUBAK `16.59% -> 10.90%` (`-5.69 pp`, WER `29.21%`), IndicTTS `9.49%`, FLEURS `34.05%` (`9.33 ms`, `0.0296` RTF). |

---

## Live Telemetry Schema & Community Submissions

- Running `python3 -m bench.runner run --suite v1 --axis all --output results/telemetry/bench_v1.json` emits `schema_version: 1` with an ordered `8`-element `axes` array for strict v1.0 compatibility.
- Running `python3 -m bench.runner run --suite v2 --axis all --output results/telemetry/bench_v2.json` emits `schema_version: 2`, `"suite": "v2"`, and an ordered `10`-element `axes` array where every axis reports `"status": "ok"` (or `"degraded"` on any gate violation), typed boolean `gates`, and strictly finite RFC-8259 JSON `metrics`.

External researchers contributing Bangla edge models can validate submissions against [`benchmarks/schema/submission_v2.schema.json`](../benchmarks/schema/submission_v2.schema.json) using `python3 scripts/validate_bench_submission.py <submission.json>` (rejects non-permissive licenses such as `CC-BY-SA`, shards `>= 30 MB`, or `leakage_violations > 0`) and open a PR via [`.github/PULL_REQUEST_TEMPLATE/shobdo_bench_submission.md`](../.github/PULL_REQUEST_TEMPLATE/shobdo_bench_submission.md).
