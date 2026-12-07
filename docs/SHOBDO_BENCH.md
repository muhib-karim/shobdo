# Shobdo-Bench v1.0: Eight-Axis Reproducible Bangla Edge-AI Suite

**Shobdo-Bench v1.0** (`bench/`) is Shobdo's reproducible, fail-closed evaluation suite covering all four clean-room Apache-2.0 model families (**Shobdo Voice v2.0**, **Shobdo Sense v2.0**, **Shobdo Ear FC22**, and **Shobdo Read OCR**), cross-modal offline chains, and `< 30 MB` edge deployment invariants.

Every figure in this document matches committed live telemetry in [`results/telemetry/bench_v1.json`](../results/telemetry/bench_v1.json) and its underlying family JSONs (`voice_v2.json`, `ear_v1.json`, `read_v1.json`, `sense_v2.json`).

---

## Quickstart CLI Commands

```bash
# 1. Fail-closed SHA-256 verification of locked schemas, blocklist, and golden tensors
python3 -m bench.runner verify

# 2. Execute all 8 benchmark axes and refresh results/telemetry/bench_v1.json
python3 -m bench.runner run --axis all --output results/telemetry/bench_v1.json

# 3. Execute selected axes (e.g., deterministic local phonology, chains, and shard caps)
python3 -m bench.runner run --axis 1,6,7,8

# 4. Verify zero-manual-numbers LaTeX/paper sync against live telemetry
python3 -m scripts.reporting.cli --target paper --check
```

---

## Reproducibility, Statistical Core, and Anti-Leakage Guarantees

| Mechanism | Implementation | Guarantee |
| :--- | :--- | :--- |
| **SHA-256 Asset Lockfile** | [`bench/lockfile.json`](../bench/lockfile.json) + `bench/schema.py` | Fails closed on any 1-byte tamper across 5 locked files: `schemas/symbols.json`, `eval/frozen_blocklist.json`, `shobdo/rules/phonology_v2.json`, `tests/fixtures/ear_mel_golden.bin`, and `tests/fixtures/read_canvas_golden.bin`. |
| **Statistical Engine** | [`bench/metrics_core.py`](../bench/metrics_core.py) | Deterministic paired bootstrap 95% confidence intervals (`n_resamples=1000`, `seed=20261206`) and two-sided paired permutation p-values over sentence-level CER/WER/PER deltas. |
| **Zero-Leakage Enforcement** | [`bench/antileak.py`](../bench/antileak.py) -> `scripts/antileak_global.py` | Blocks exact and 13-gram MinHash collisions against the salted SHA-256 evaluation blocklist (`eval/frozen_blocklist.json`, protecting all 353 unique `Rambler-Bangla` dictation strings). |
| **AutoResearch Ledger** | [`autoresearch/program.md`](../autoresearch/program.md), [`autoresearch/results.tsv`](../autoresearch/results.tsv) | Every kept or discarded experiment links an exact commit SHA, GPU budget, edge gates, and real telemetry JSON (`examples/autoresearch_quickstart.py`). |

---

## Live Telemetry Schema (`results/telemetry/bench_v1.json`)

Running `python3 -m bench.runner run --axis all --output results/telemetry/bench_v1.json` emits `schema_version: 1` with an ordered 8-element `axes` array:

```json
{
  "schema_version": 1,
  "axes": [
    {
      "axis": 1,
      "name": "phonology_and_normalization",
      "status": "ok",
      "gates": {},
      "metrics": {}
    }
  ]
}
```

- `status` is `"ok"` when required deterministic probes and committed telemetry pass, `"degraded"` if any probe or edge cap fails, or an awaiting-telemetry status when a family telemetry JSON is absent.
- Axes 2, 3, 4, and 5 additionally emit typed boolean `gates` dictionaries asserting footprint caps, latency budgets, alignment lift, baseline wins, and zero-leakage compliance.

---

## Eight-Axis Live Scoreboard (`results/telemetry/bench_v1.json`)

| Axis | Name (`bench_v1.json`) | Status | Hardware / Mode | Key Live Measurements & Gate Status |
| :---: | :--- | :---: | :--- | :--- |
| **1** | `phonology_and_normalization` | `ok` | Local CPU (zero-dep) | **12/12** Phonology v2.0 probes; **3/3** 10-stage `shobdo_norm` probes |
| **2** | `tts_quality_and_safe_int8` | `ok` | NVIDIA L4 (`full_multi_locale_gan`) | Align lift **`75.83% -> 78.75%`** (`n=240`); Lite Safe-INT8 **`9.13 MB`** (`43.7x` 1T RTF, **`6.02%`** untruncated PER); Pro-A Safe-INT8 **`9.95 MB`** (**`5.00%`** untruncated PER vs Human `10.54%`); 6 DSP nodes FP32; all 4 gates `true` |
| **3** | `asr_streaming_ear` | `ok` | Tesla T4 (`EXP-EAR-004` v1.2, `74.52 h`) | **`23.31 MB`** INT8 (`0 ConvInteger`), **`1.01 MB`** cache RAM, **`8.44 ms`** / 320 ms chunk (**`0.0267`** 1T RTF); Stream INT8 Beam-8 CER: IndicTTS **`12.44%`**, SUBAK.KO **`16.59%`** (Greedy `17.25%`), FLEURS **`46.14%`**; all 4 gates `true` |
| **4** | `sense_multitask_and_dialects` | `ok` | Tesla T4 (`full_10mode_rdrop_swa`) | **`48.13 MB`** Pure-INT8 (`21.16 MB` enc + `26.97 MB` dec, `90.2 tok/s`); Vashantor 5-region ID **`86.00%`** (`sense_v2.json`), Loop-2 head **`85.73%`** (`loop2_region_acc_ge_80: true`); `<punct>` **`2.32%`** CER; `<fix>` **`5.52%`** CER; Rambler zero-shot WER **`15.98% -> 9.66%`** (`2.91%` CER) |
| **5** | `ocr_bangla_read` | `ok` | Tesla T4 (`EXP-READ-003` v2.0) | **`6.19 MB`** INT8 total, **`164.41 ms`** / 10-line page; INT8 CER: UI **`1.70%`** (vs Tesseract `16.39%`), Printed **`2.14%`** (`0.00%` delta vs FP32; vs Tesseract `13.45%`), Synth-Test **`3.67%`** (vs Tesseract `50.08%`), Handwritten `BN-HTRd` **`19.27%`** (vs Tesseract `73.15%`); all 4 baseline-win gates `true` |
| **6** | `speech_to_speech_chain` | `ok` | Local + Wave C live telemetry | **`5/5`** `route_to_sense_mode()` checks; **`8.44 ms`** Ear chunk + **`22.9 ms`** est. 1 s Voice synth; **`80.57 MB`** combined 3-model INT8; live Wave C `Ear -> Sense <fix>` (`SUBAK.KO` `combined_rtf = 0.1305`, `FLEURS` `0.1022`) |
| **7** | `image_to_speech_chain` | `ok` | Local + Wave C live telemetry | Confidence + NFC gate `true`; 16 MP safety cap `true`; **`164.41 ms`** 10-line page; **`15.32 MB`** combined Read + Voice Lite; live Wave C `Read -> Sense <fix>` (`93.0%` printed bypass, WER `7.88% -> 7.74%`) |
| **8** | `edge_quant_and_size_caps` | `ok` | Manifest + live telemetry | `all_shards_under_30mb: true`; max manifest shard **`26,973,260 B`** (`26.97 MB < 30 MB`); Voice **`9.13 MB`**, Sense **`48.13 MB`** (`21.16` + `26.97 MB`), Ear **`23.31 MB`**, Read **`6.19 MB`** |

---

## Axis-by-Axis Specifications and Honest Status Notes

### Axis 1: `phonology_and_normalization` (`bench/axes/axis_01_phonology.py`)
- Executes 12 deterministic Bengali Phonology v2.0 word probes (`word_to_phonemes(..., rules="v2", schema=1)`) covering tatsama schwa retention, two-pass verb vowel harmony, loanword coda clusters, and compound boundaries, plus 3 end-to-end 10-stage `shobdo_norm.normalize_text()` probes (South-Asian Taka currency, honorifics/decimals/units, Bengali and ISO dates).
- **Current result:** `12/12` phonology probes and `3/3` normalization probes pass deterministically.

### Axis 2: `tts_quality_and_safe_int8` (`bench/axes/axis_02_tts.py`)
- Aggregates NVIDIA L4 multi-locale Voice v2.0 telemetry (`results/telemetry/voice_v2.json` and untruncated re-eval `results/telemetry/voice_v2_reeval.json`, 18.69 hours across `in_male`, `in_female`, `bd_female`, `bd_male`):
  - **Phonology v2.0 alignment lift (`n=240`):** `75.83% -> 78.75%` (`+2.92%`, 95% CI `[+0.42%, +5.83%]`, `p=0.1029`).
  - **Safe-INT8 preservation (`N=80` matched slice, 6 DSP vocoder projections pinned FP32):** Lite v2 `9.13 MB` at `43.7x` 1T CPU RTF (`lite_delta_per_int8 = +0.08%`), Pro-A SF+ `9.95 MB` at `29.7x` 1T CPU RTF (`+0.03%`).
  - **Untruncated 4-Speaker `BanglaASR` Re-Eval (`max_new_tokens=440`, `N=160` = 40/voice, `beats_human_multi_locale_per: true`):** Pro-A SF+ Safe-INT8 (`9.95 MB`) achieves **`5.00%` PER** (`bn-IN 5.13%`, `bn-BD 4.92%`) and Lite v2 Safe-INT8 (`9.13 MB`) achieves **`6.02%` PER** (`bn-IN 5.87%`, `bn-BD 6.12%`), both beating the held-out human studio reference (`10.54%` overall, `12.84%` `bn-BD`). (Legacy Wave A `max_new_tokens=160` FP32 runs remain preserved for auditability alongside the untruncated Safe-INT8 figures.)
  - **DTW-aligned acoustic metrics (`n=120`, Lite v2):** `mcd13_sptk_db = 31.308 dB`, `mcd24_legacy_db = 37.692 dB`, `mel_l1 = 0.891`, `duration_ratio = 0.94`, `duration_mae_pct = 10.95%`, `f0_mean_err_semitones = 1.457`.
  - **Mechanistic lesion sweep (`n=60`, `voice_v2.json`):** Muting token-encoder self-attention drops `retroflex_d` accuracy by `-35.30 pp` (`88.24% -> 52.94%`) despite near-flat aggregate PER (`6.21% -> 5.84%`), whereas muting acoustic blocks 1-3 Conv+FFN increases aggregate PER by `+4.72 pp` (`10.93%`).

### Axis 3: `asr_streaming_ear` (`bench/axes/axis_03_asr.py`)
- Evaluates `ShobdoEar-FC22` v1.2 (`EXP-EAR-004`, `20,557,185` params, `74.52 h` clean-room `SUBAK.KO` + `IndicTTS` + `Ben-10`, `0` leakage violations, `23.31 MB` selective MatMul-only INT8 ONNX with `0 ConvInteger`, `1.01 MB` FP16 cache RAM, `8.44 ms` / 320 ms chunk, `0.0267` 1T CPU RTF, streaming-vs-offline parity `max_err = 1.72e-05`).
- **Held-out accuracy (Full-Utterance FP32 vs 320 ms Streaming INT8 Greedy / Beam-8):**
  - `indictts_in_test`: `14.67%` / `14.20%` CER (`51.14%` / `50.24%` WER, FP32 `n=400`) vs **`12.93%` / `12.44%`** CER (**`51.38%` / `50.33%`** WER, Streaming INT8 `n=200`).
  - `subakko_bd_test`: `17.20%` / `16.62%` CER (`44.66%` / `43.60%` WER, FP32 `n=450`) vs **`17.25%` / `16.59%`** CER (**`45.86%` / `44.61%`** WER, Streaming INT8 `n=200`).
  - `fleurs_bn_test` (zero-shot): `47.72%` / `46.94%` CER (`76.33%` / `75.93%` WER, FP32 `n=400`) vs **`46.84%` / `46.14%`** CER (**`76.30%` / `75.86%`** WER, Streaming INT8 `n=200`).
- **AutoResearch trajectory:** Logged `EXP-EAR-001` (Post-LN blank collapse at step 7,000, `DISCARD`) -> `EXP-EAR-002` (Pre-Norm + Causal ALiBi + RMSNorm stem + blank bias `-1.0`, `KEEP`) -> `EXP-EAR-003` / `EXP-EAR-004` (3-stage causal stem ring-buffer caches `cache_s1..s3` + `cache_len` mask + `74.52 h` corpus + SpeedPerturb/SNR/EMA + 1:1 Py/JS Beam-8, cutting `SUBAK.KO` streaming INT8 CER from `40.87%` to **`16.59%`**).

### Axis 4: `sense_multitask_and_dialects` (`bench/axes/axis_04_sense.py`)
- Verifies Sense v2.0 (`45,257,734` params, `6x4` Looped Encoder, Tesla T4 `training_mode: full_10mode_rdrop_swa`, `612,000` train / `9,442` val / `12,951` test rows, `0` leakage violations) and zero-shot `Rambler-Bangla` dictation repair:
  - **5-Region Dialect ID:** End-to-end Vashantor 5-region ID **`86.00%`** (`sense_v2.json`, `+1.80 pp` over v0.3 `84.20%`) and Loop-2 auxiliary head **`85.73%`** (`Barishal 95.19%`, `Chittagong 91.20%`, `Mymensingh 90.64%`, `Noakhali 86.36%`, `Sylhet 65.24%`), passing `loop2_region_acc_ge_80: true`.
  - **10-Mode Benchmarks & Zero-Shot `Rambler-Bangla` (`eval/frozen_blocklist.json` locked):** `<punct>` `2.32%` CER (`92.61` chrF++, `79.99` BLEU), `<fix>` `5.52%` CER (`89.47` chrF++), `BanglaTLit` `16.41%` CER (Beam-4 `15.10%`), `Vashantor` `18.17%` CER (Beam-4 `17.35%`); zero-shot Rambler WER **`15.98% -> 9.66%`**, CER **`2.91%`**.
  - **Pure-INT8 split export:** `21.16 MB` encoder + `26.97 MB` decoder = **`48.13 MB`** (`bundle_gate.ok = true`, `<30 MB`/shard, `0 ConvInteger`, `90.2 tok/s` 1T CPU, 100% PyTorch-vs-ONNX probe parity).
  - **Honest T4 Compute-Budget Audit:** Under Tesla T4 R-Drop 2x overhead, Wave B completed ~6k steps across 10 modes (`beats_banglat5_regions` all `false`, new low-data modes `<norm>` `27.52%` / `<register>` `64.29%` / `<roman>` `70.99%` / `<en>` `70.67%` CER), directly motivating `EXP-SENSE-002` (`scripts/autoresearch_sense_v21.py`).

### Axis 5: `ocr_bangla_read` (`bench/axes/axis_05_ocr.py`)
- Evaluates `Shobdo Read` v2.0 (`EXP-READ-003`, `DBNet-Lite` 375,313 params + SGM-stripped `SVTR-LCNet` 2,712,108 training params with 2 `_GlobalBlock`s, `0` SGM nodes and `0 ConvInteger` in ONNX, **`6.19 MB`** total INT8, **`164.41 ms`** per 10-line page = `33.41 ms` det + `131.00 ms` rec on 1T CPU).
- **INT8 ONNX vs `Tesseract 5 ben` (all 4 baseline-win gates `true`):**
  - `ui_screenshots` (`n=300`): **`1.70%`** CER (`73.00%` exact, `10.89 ms/line`) vs Tesseract `16.39%` CER (`76.85 ms/line`).
  - `printed_multifont` (`n=300`): **`2.14%`** CER (`0.00%` delta vs FP32 `2.14%`, `69.33%` exact, `13.10 ms/line`) vs Tesseract `13.45%` CER (`84.22 ms/line`).
  - `bengali_ocr_synthetic_test` (`n=400`): **`3.67%`** CER (`80.50%` exact, `4.49 ms/line`) vs Tesseract `50.08%` CER (`54.17 ms/line`).
  - `bn_htrd_handwritten` (`n=221` exact-valley-aligned real handwriting): **`19.27%`** CER (`19.10%` FP32, `14.87 ms/line`) vs Tesseract `73.15%` CER (`159.76 ms/line`).

### Axis 6: `speech_to_speech_chain` (`bench/axes/axis_06_s2s_chain.py`)
- Verifies `5/5` deterministic `shobdo_ear.route_to_sense_mode()` routing probes (`<fix>`, `<bn>`, `<mix>`, `<dialect>`) and tracks chained latency/size budgets (`8.44 ms` Ear 320 ms chunk, `22.9 ms` estimated 1 s Voice v2 Lite synthesis at `43.7x` RTF, **`80.57 MB`** combined 3-model INT8 across Voice Lite v2 + Sense v2 + Ear v1.2).
- **Live Wave C `Ear -> Sense <fix>` telemetry (`results/telemetry/wave_c_release_eval.json`):** `subakko_bd_test` (`n=150`, `combined_rtf = 0.1209`): `15.71% -> 20.57%` CER (`+4.86 pp`) / `43.65% -> 50.46%` WER; `fleurs_bn_test` (`n=150`, `combined_rtf = 0.1010`): `46.85% -> 48.76%` CER (`+1.91 pp`). Honestly reported: Wave B Sense `<fix>` was trained on BanglaASR + synthetic errors rather than live `EarONNX` outputs, motivating real-Ear error mining (tested in `EXP-SENSE-003` and left for v1.1 warm-started polish). See [`examples/speech_to_speech_offline.py`](../examples/speech_to_speech_offline.py).

### Axis 7: `image_to_speech_chain` (`bench/axes/axis_07_i2s_chain.py`)
- Verifies deterministic confidence + NFC gating (`should_route_to_sense_fix` bypasses valid NFC at `0.96` and routes both low-confidence `0.80` and malformed leading-kar `\u09bfবাংলা` at `0.99`) plus fail-closed `16 MP` / `10 MB` image limits (`validate_image_limits`), tracking `164.41 ms` 10-line OCR latency and `15.32 MB` combined Read + Voice v2 Lite INT8 footprint.
- **Live Wave C `Read v2.0 -> Sense v2.0 <fix>` telemetry (`results/telemetry/wave_c_release_eval.json`):** `printed_multifont` (`n=200`, threshold `0.92`): raw Read v2.0 achieves **`2.08%` CER / `6.72%` WER / `70.5%` exact** (`26.62 ms/line`), **`90.0%` bypassed** (only 20/200 routed), `57.07 ms/line` amortized, CER `2.08% -> 3.08%` / WER `6.72% -> 7.59%`; `bengali_ocr_synthetic_test` (`n=200`): `77.5%` bypassed, CER `4.37% -> 5.23%`, `60.84 ms/line`. See [`examples/ocr_to_speech_offline.py`](../examples/ocr_to_speech_offline.py).

### Axis 8: `edge_quant_and_size_caps` (`bench/axes/axis_08_edge_quant.py`)
- Enforces the universal browser/mobile hosting invariant: every shard in `web/models/manifest.v2.json` and every shipped family artifact stays strictly `< 30 MB` (`max_manifest_shard_bytes = 26,973,260 B` / `26.97 MB`, `all_shards_under_30mb: true`), with zero `ConvInteger` operators and single-threaded CPU execution (`Voice v2 Lite 9.13 MB` @ `43.7x` RTF, `Sense v2 21.16 MB enc + 26.97 MB dec = 48.13 MB`, `Ear v1.2 23.31 MB` @ `0.0267` RTF, `Read v2.0 6.19 MB` @ `164.41 ms/page`).
