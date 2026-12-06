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

- `status` is `"ok"` when required deterministic probes and committed telemetry pass, `"degraded"` if any probe or edge cap fails, or `"pending_colab_telemetry"` if a family telemetry JSON is absent.
- Axes 2, 3, 4, and 5 additionally emit typed boolean `gates` dictionaries asserting footprint caps, latency budgets, alignment lift, baseline wins, and zero-leakage compliance.

---

## Eight-Axis Live Scoreboard (`results/telemetry/bench_v1.json`)

| Axis | Name (`bench_v1.json`) | Status | Hardware / Mode | Key Live Measurements & Gate Status |
| :---: | :--- | :---: | :--- | :--- |
| **1** | `phonology_and_normalization` | `ok` | Local CPU (zero-dep) | **12/12** Phonology v2.0 probes; **3/3** 10-stage `shobdo_norm` probes |
| **2** | `tts_quality_and_safe_int8` | `ok` | NVIDIA L4 (`full_multi_locale_gan`) | Align lift **`75.83% -> 78.75%`** (`n=240`); Lite Safe-INT8 **`9.13 MB`**, **`43.7x`** 1T RTF (`ΔPER +0.08%`); Pro-A Safe-INT8 **`9.95 MB`** (`ΔPER +0.03%`); 6 DSP nodes FP32; all 3 gates `true` |
| **3** | `asr_streaming_ear` | `ok` | Tesla T4 (`full_subakko_indictts_sc_ctc_swa`) | **`23.91 MB`** INT8 (`0 ConvInteger`), **`0.97 MB`** cache RAM, **`8.26 ms`** / 320 ms chunk (**`0.0261`** 1T RTF); Stream INT8 CER: IndicTTS **`29.62%`**, SUBAK.KO **`40.87%`**, FLEURS **`60.38%`**; all 4 gates `true` |
| **4** | `sense_multitask_and_dialects` | `ok` | Tesla T4 (`region_head`) | Loop-2 5-region ID **`82.13%`** (Barishal `85.60%`, Mymensingh `85.33%`, Chittagong `85.07%`, Noakhali `80.27%`, Sylhet `74.40%`); Pure-INT8 enc **`17.17 MB`** (`50.63 ms` 4-loop); Rambler zero-shot WER **`15.98% -> 9.66%`** (`2.91%` CER); full 10-mode Wave B seq2seq pending |
| **5** | `ocr_bangla_read` | `ok` | Tesla T4 (`full_harfbuzz_and_real_ocr`) | **`6.19 MB`** INT8 total, **`141.82 ms`** / 10-line page; INT8 CER: UI **`1.74%`** (vs Tesseract `16.39%`), Printed **`2.56%`** (`+0.02%` vs FP32; vs Tesseract `13.45%`), Synth-Test **`4.28%`** (vs Tesseract `50.08%`); all gates `true` |
| **6** | `speech_to_speech_chain` | `ok` | Local + live telemetry | **`5/5`** `route_to_sense_mode()` checks; **`8.26 ms`** Ear chunk + **`22.9 ms`** est. 1 s Voice synth; **`50.21 MB`** combined 3-model INT8; Wave C `cross_modal_ear_to_sense` pending (`{}`) |
| **7** | `image_to_speech_chain` | `ok` | Local + live telemetry | Confidence + NFC gate `true`; 16 MP safety cap `true`; **`141.82 ms`** 10-line page; **`15.32 MB`** combined Read + Voice Lite; Wave C `cross_modal_read_to_sense` pending (`{}`) |
| **8** | `edge_quant_and_size_caps` | `ok` | Manifest + live telemetry | `all_shards_under_30mb: true`; max manifest shard **`26,942,646 B`** (`26.94 MB < 30 MB`); Voice `9.13 MB`, Sense enc `17.17 MB` (`dec_mb: null`), Ear `23.91 MB`, Read `6.19 MB` |

---

## Axis-by-Axis Specifications and Honest Status Notes

### Axis 1: `phonology_and_normalization` (`bench/axes/axis_01_phonology.py`)
- Executes 12 deterministic Bengali Phonology v2.0 word probes (`word_to_phonemes(..., rules="v2", schema=1)`) covering tatsama schwa retention, two-pass verb vowel harmony, loanword coda clusters, and compound boundaries, plus 3 end-to-end 10-stage `shobdo_norm.normalize_text()` probes (South-Asian Taka currency, honorifics/decimals/units, Bengali and ISO dates).
- **Current result:** `12/12` phonology probes and `3/3` normalization probes pass deterministically.

### Axis 2: `tts_quality_and_safe_int8` (`bench/axes/axis_02_tts.py`)
- Aggregates NVIDIA L4 multi-locale Voice v2.0 telemetry (`results/telemetry/voice_v2.json`, 18.69 hours across `in_male`, `in_female`, `bd_female`, `bd_male`):
  - **Phonology v2.0 alignment lift (`n=240`):** `75.83% -> 78.75%` (`+2.92%`, 95% CI `[+0.42%, +5.83%]`, `p=0.1029`).
  - **Safe-INT8 preservation (`N=80` matched slice, 6 DSP vocoder projections pinned FP32):** Lite v2 `9.13 MB` at `43.7x` 1T CPU RTF (`lite_delta_per_int8 = +0.08%`), Pro-A SF+ `9.95 MB` at `29.7x` 1T CPU RTF (`+0.03%`).
  - **DTW-aligned acoustic metrics (`n=120`, Lite v2):** `mcd13_sptk_db = 31.308 dB`, `mcd24_legacy_db = 37.692 dB`, `mel_l1 = 0.891`, `duration_ratio = 0.94`, `duration_mae_pct = 10.95%`, `f0_mean_err_semitones = 1.457`.
  - **Honest BanglaASR truncation audit:** Aggregate 4-voice `bench_v1.json` PER (`22.02%` Lite FP32 `N=160`, `23.03%` Lite Safe-INT8 `N=80`, `21.78%` Pro-A FP32 `N=160`) includes an evaluation-side artifact discovered after Wave A: `BanglaASR` ran with `max_new_tokens=160`, truncating long `SUBAK.KO` (`bn-BD`, 100–135 Bengali chars) hypotheses mid-UTF-8 byte sequence (`bd_*` ~29.4%–31.5% PER vs `bn-IN` Pro-A `in_male 6.87%` / `in_female 8.75%`). Raising the decoding ceiling to `max_new_tokens=440` in `scripts/eval_voice_asr.py` and `scripts/colab_voice_v2_reeval.py` fixes this for untruncated re-evaluation of the frozen weights.
  - **Mechanistic lesion sweep (`n=60`, `voice_v2.json`):** Muting token-encoder self-attention drops `retroflex_d` accuracy by `-35.30 pp` (`88.24% -> 52.94%`) despite near-flat aggregate PER (`6.21% -> 5.84%`), whereas muting acoustic blocks 1–3 Conv+FFN increases aggregate PER by `+4.72 pp` (`10.93%`).

### Axis 3: `asr_streaming_ear` (`bench/axes/axis_03_asr.py`)
- Evaluates `ShobdoEar-FC22` (`20,557,185` params, 42.24 h clean-room `SUBAK.KO` + `IndicTTS`, `0` leakage violations, `23.91 MB` selective MatMul-only INT8 ONNX with `0 ConvInteger`, `0.97 MB` FP16 cache RAM, `8.26 ms` / 320 ms chunk, `0.0261` 1T CPU RTF).
- **Held-out accuracy (Full-Utterance FP32 vs 320 ms Streaming INT8):**
  - `indictts_in_test`: `16.51%` CER / `55.29%` WER (FP32, `n=400`) vs **`29.62%`** CER / **`79.06%`** WER (Streaming INT8, `n=200`).
  - `subakko_bd_test`: `21.04%` CER / `54.24%` WER (FP32, `n=450`) vs **`40.87%`** CER / **`77.00%`** WER (Streaming INT8, `n=200`).
  - `fleurs_bn_test` (zero-shot): `43.82%` CER / `80.24%` WER (FP32, `n=400`) vs **`60.38%`** CER / **`89.15%`** WER (Streaming INT8, `n=200`).
- **AutoResearch trajectory:** Logged `EXP-EAR-001` (Post-LN blank collapse at step 7,000, `DISCARD`) -> `EXP-EAR-002` (Pre-Norm + Causal ALiBi + RMSNorm stem + blank bias `-1.0`, `KEEP`) -> `EXP-EAR-003` (causal 3-stage stem ring-buffer caches `cache_s1..s3` closing the stateless stem chunk-boundary gap).

### Axis 4: `sense_multitask_and_dialects` (`bench/axes/axis_04_sense.py`)
- Verifies Sense v2.0 (`45,257,734` params, Tesla T4 `training_mode: region_head`, `0` leakage violations) and zero-shot `Rambler-Bangla` dictation repair:
  - **Loop-2 5-region dialect ID:** **`82.13%`** overall (`Barishal 85.60%`, `Mymensingh 85.33%`, `Chittagong 85.07%`, `Noakhali 80.27%`, `Sylhet 74.40%`), passing `loop2_region_acc_ge_80: true`.
  - **Zero-shot `Rambler-Bangla` (`eval/frozen_blocklist.json` locked):** WER **`15.98% -> 9.66%`**, CER **`2.91%`**.
  - **Pure-INT8 split encoder export:** `0.42 MB` I/O + `16.75 MB` step = **`17.17 MB`** (`bundle_gate.ok = true`), `50.63 ms` 4-loop 1T CPU latency.
  - **Honest Wave B status:** `benchmarks`, `new_modes_v2_benchmarks`, and `beats_banglat5_regions` are currently `{}` in `bench_v1.json` pending the full 10-mode Wave B seq2seq training and decoder export; shipped 4-mode v0.3 benchmarks (`BanglaTLit 7.37%` CER, `Vashantor 17.76%` CER / `84.20%` RegID, `ASR Repair 1.28%` CER) remain tracked in `results/sense_summary.json`.

### Axis 5: `ocr_bangla_read` (`bench/axes/axis_05_ocr.py`)
- Evaluates `Shobdo Read` (`DBNet-Lite` 375,313 params + SGM-stripped `SVTR-LCNet` 2,488,620 training params, `0` SGM nodes and `0 ConvInteger` in ONNX, **`6.19 MB`** total INT8, **`141.82 ms`** per 10-line page = `41.32 ms` det + `100.50 ms` rec on 1T CPU).
- **INT8 ONNX vs `Tesseract 5 ben` (all 3 baseline-win gates `true`):**
  - `ui_screenshots` (`n=300`): **`1.74%`** CER (`71.67%` exact, `14.04 ms/line`) vs Tesseract `16.39%` CER (`76.85 ms/line`).
  - `printed_multifont` (`n=300`): **`2.56%`** CER (`+0.02%` vs FP32 `2.54%`, `66.33%` exact, `10.05 ms/line`) vs Tesseract `13.45%` CER (`84.22 ms/line`).
  - `bengali_ocr_synthetic_test` (`n=400`): **`4.28%`** CER (`76.75%` exact, `4.36 ms/line`) vs Tesseract `50.08%` CER (`54.17 ms/line`).
- **Honest status:** `bn_htrd_handwritten` benchmark evaluation is pending (`n/a`).

### Axis 6: `speech_to_speech_chain` (`bench/axes/axis_06_s2s_chain.py`)
- Verifies `5/5` deterministic `shobdo_ear.route_to_sense_mode()` routing probes (`<fix>`, `<bn>`, `<mix>`, `<dialect>`) and tracks chained latency/size budgets (`8.26 ms` Ear 320 ms chunk, `22.9 ms` estimated 1 s Voice v2 Lite synthesis at `43.7x` RTF, `50.21 MB` combined 3-model INT8).
- End-to-end `cross_modal_ear_to_sense` accuracy deltas populate automatically from `results/telemetry/wave_c_release_eval.json` once Wave C finishes (`{}` currently). See [`examples/speech_to_speech_offline.py`](../examples/speech_to_speech_offline.py).

### Axis 7: `image_to_speech_chain` (`bench/axes/axis_07_i2s_chain.py`)
- Verifies deterministic confidence + NFC gating (`should_route_to_sense_fix` bypasses valid NFC at `0.96` and routes both low-confidence `0.80` and malformed leading-kar `\u09bfবাংলা` at `0.99`) plus fail-closed `16 MP` / `10 MB` image limits (`validate_image_limits`).
- Tracks `141.82 ms` 10-line OCR latency and `15.32 MB` combined Read + Voice v2 Lite INT8 footprint (`cross_modal_read_to_sense: {}` awaiting Wave C). See [`examples/ocr_to_speech_offline.py`](../examples/ocr_to_speech_offline.py).

### Axis 8: `edge_quant_and_size_caps` (`bench/axes/axis_08_edge_quant.py`)
- Enforces the universal browser/mobile hosting invariant: every shard in `web/models/manifest.v2.json` and every reported family artifact stays strictly `< 30 MB` (`max_manifest_shard_bytes = 26,942,646 B`, `all_shards_under_30mb: true`), with zero `ConvInteger` operators and single-threaded CPU execution (`Voice 43.7x RTF`, `Ear 0.0261 RTF`, `Read 141.82 ms/page`).
- `sense_v2_dec_mb` is reported honestly as `null` until full Wave B Sense v2 decoder export completes (`sense_v2_enc_mb = 17.17 MB`).
