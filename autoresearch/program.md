# Shobdo 1000x Autonomous Research Program (`autoresearch`)

Adapted from Andrej Karpathy's `autoresearch` methodology for multi-modality Bengali Edge-AI (`Shobdo Voice v2`, `Shobdo Sense v2`, `Shobdo Ear FC22`, `Shobdo Read OCR`).

## Immutable Rules & Invariants

1. **Zero Fabricated Metrics:** Every row in `autoresearch/results.tsv` MUST come verbatim from a real executed evaluation JSON in `results/telemetry/` tied to an exact git commit SHA.
2. **Clean-Room Apache-2.0 Provenance:** Every dataset and teacher model MUST pass `python3 scripts/verify_provenance.py` (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `OFL-1.1` only; zero `CC-BY-SA`, `GPL`, `NC`, or YouTube scrapes).
3. **Zero Anti-Leakage Violations:** Every training split MUST pass `scripts/antileak_global.py` against `eval/frozen_blocklist.json` (`violations == 0`).
4. **Hard Edge Deployment Caps:**
   - Every single `.onnx` file strictly `< 30 MB` (`Ear <= 25 MB`, `Voice Lite Safe-INT8 <= 10.5 MB`, `Read total <= 12 MB`, `Sense Pure-INT8 total <= 49 MB`).
   - Zero `ConvInteger` operators across all browser/WASM models (`MatMul`-only INT8 or Safe-INT8 DSP-excluded).
   - 1-thread CPU latency budgets: `Ear <= 14 ms` per `320 ms` chunk (`RTF <= 0.05`), `Read <= 150 ms` per 10-line page.
5. **Zero Colab Idle Burn:** Every GPU experiment runs under `ops/colab_templates/run_wave_slot.sh` with unconditional `trap 'cleanup_session' EXIT INT TERM HUP`, `<= 2` concurrent GPUs, and strict wall-clock budgets (`--max-minutes`). Never call `schedule(...)` while background tasks run.

## Primary Scalar Metrics (Lower is Better)

| Track | Primary Objective (`primary_metric`) | Secondary Guardrails | Baseline | 1000x Target |
| :--- | :--- | :--- | :--- | :--- |
| **`ear`** | `subakko_stream_int8_cer_pct` | `indictts_stream_int8_cer_pct`, `fleurs_stream_int8_cer_pct`, `onnx_mb <= 25`, `rtf <= 0.05` | `40.87%` (FP32 full `21.04%`) | `< 14.0%` stream (`< 0.5%` stream-vs-offline gap) |
| **`read`** | `printed_multifont_int8_cer_pct` | `ui_screenshots_cer_pct`, `bn_htrd_cer_pct`, `onnx_mb <= 12`, `page_ms <= 150` | `2.56%` (`1.74%` UI) | `< 1.8%` printed, `< 10%` BN-HTRd |
| **`voice`** | `bangla_asr_safe_int8_per_pct` | `delta_per_int8 <= 0.5%`, `dtw_mcd`, `onnx_mb <= 10.5`, 4-locale parity | `7.81%` (v0.2 FP32) | `< 6.5%` Safe-INT8 multi-locale |
| **`sense`** | `vashantor_dialect_bn_cer_pct` | `region_acc_pct`, `loop2_acc_pct`, `rambler_zero_shot_cer_pct`, `total_mb <= 49` | `10.67%` (v0.3) | `< 8.0%` CER, `> 90%` RegID |

## The Experiment Loop

For each research cycle on an open GPU slot:
1. **Diagnose:** Inspect `autoresearch/results.tsv` and concrete error examples in `results/telemetry/<family>.json`.
2. **Hypothesize:** Pick ONE high-leverage architectural, training, or inference hypothesis (e.g., causal 8x stem cache to close Ear's `+19.8%` chunk boundary streaming gap, Dual-Teacher Whisper+BanglaASR CTC distillation, CTC beam + Sense `<fix>` rescoring, real handwritten augmentation for Read).
3. **Implement & Verify Locally:** Edit code cleanly, run `python3 scripts/verify_provenance.py` + `python3 -m unittest discover -s tests -q`, commit with a clear hypothesis message.
4. **Measure on Fixed GPU Budget:** Run the experiment on Colab L4/T4 (`<= 30–60 min` budget), harvest telemetry + bundle, and auto-stop the VM immediately.
5. **Keep or Discard:**
   - **KEEP** iff `primary_metric` improves strictly over the track's best `KEEP` row AND all edge/parity/leakage gates pass. Integrate weights via `python3 scripts/integrate_trained_release.py`, update `autoresearch/results.tsv`, regenerate `docs/AUTORESEARCH_LOG.md`, `README.md`, charts, and `paper/generated/*`, and commit.
   - **DISCARD** if the metric regresses or violates any gate: log the honest negative result in `autoresearch/results.tsv` (and `docs/AUTORESEARCH_LOG.md`) and revert the experimental code change.
6. **Iterate:** Advance immediately to the next highest-leverage hypothesis while compute budget allows (`>= 1,500 CU` reserve floor strictly respected).
