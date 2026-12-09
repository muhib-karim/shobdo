# Training & AutoResearch Reproduction Guide (`v1.0.0`)

Every command below reproduces all four shipped **Shobdo `v1.0.0`** clean-room Apache-2.0 model families (**Voice v2.0**, **Sense v2.0**, **Ear v1.3**, **Read v2.1**), the optional `259.27 KB` `CompactBigramLM` (`EXP-EAR-006`), the Karpathy AutoResearch frontier GPU presets (`exp_ear_007_a100`, `exp_read_004`, `exp_sense_005_a100`, `exp_voice_004_a100`), and the historical `v0.1`/`v0.2` ablations from scratch on a single NVIDIA GPU (T4, L4, A100, or H100) using only permissively licensed public datasets and base checkpoints.

For post-training verification, `shobdo doctor`, 10-axis `Shobdo-Bench v2.0`, 10-category Red-Team auditing, SHA-256 checksums, and full Colab Compute Unit (CU) cost tables, see [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

---

## 1. Environment Setup & Clean-Room Provenance Pre-Flight

```bash
# Lightweight local SDK + ONNX inference + benchmarking (CPU only)
pip install -e ".[onnx]"

# Full GPU training, evaluation & ONNX export environment
pip install -e ".[train]"

# Mandatory clean-room SPDX provenance audit (37 allowed entries, 25 blocked sources, 0 violations)
python3 scripts/verify_provenance.py
```

Key training invariants enforced by every script:
- **Clean-Room SPDX Gate (`data/provenance_registry.json` + `scripts/verify_provenance.py`):** Permits strictly `Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, and `OFL-1.1`; blocks `CC-BY-SA`, `CC-BY-NC`, `GPL`, and YouTube scrapes via AST scanning of all `shobdo*/` and `scripts/*.py` fetches.
- **Global Anti-Leakage (`scripts/antileak_global.py` + `eval/frozen_blocklist.json`):** Every training corpus is scrubbed against held-out splits and `353` salted SHA-256 + 13-gram MinHash hashes (`Jaccard >= 0.80`) before a single gradient step (`leakage_violations == 0`).
- **Hardware Precision:** `shobdo_voice/prepare.py` executes pure-PyTorch CUDA STFT + Slaney mel + exact FFT CMND YIN pitch tracking directly on GPU (~90 s for 12,556 studio clips on L4). `shobdo_sense/train.py` auto-selects hardware `bf16` on `sm_80+` GPUs (L4 / A100 / H100) and FP16 Tensor Cores + `GradScaler` with an FP32 GeGLU guard on Turing T4 (`sm_75`).

---

## 2. Modality 1: Shobdo Voice (`v2.0` Multi-Locale & `exp_voice_004_a100`)

### 2.1 Shipped `v1.0.0` Multi-Locale Voice v2.0 (`EXP-VOICE-001` + `EXP-VOICE-001b KEEP`)

Trains both **Voice v2.0 Lite Safe-INT8** (`9.13 MB`, `3.97M` params, `acoustic_attention=False`, `43.7x` L4 1T RTF, `6.02%` untruncated PER) and **Voice v2.0 Pro-A SF+ Safe-INT8** (`9.95 MB`, `4.64M` params, `29.7x` L4 1T RTF, `5.00%` untruncated PER vs Human `10.54%`) across 4 `bn-IN` + `bn-BD` studio voices (`IndicTTS_Bengali` + `SUBAK.KO`, `18.69 h` accepted, 67-sym Schema v2, Nasal/Flap/Margin losses, `6` FP32 DSP nodes preserved):

```bash
# Wave A: Multi-locale Voice v2.0 training, Safe-INT8 quantization & initial eval (NVIDIA L4, ~168 min)
PYTHONPATH=. python3 scripts/colab_wave_a_voice_v2.py

# Untruncated Dual-ASR re-evaluation (max_new_tokens=440, N=160 across all 4 voices, Tesla T4, ~15 min)
PYTHONPATH=. python3 scripts/colab_voice_v2_reeval.py
```

### 2.2 AutoResearch Frontier Preset: `exp_voice_004_a100` (`EXP-VOICE-004`)

Pure single-speaker studio `bn-BD` (`d9`/`d1`, `target_bd_clips=0`), `16,000` Lite / `14,000` Pro-A SF+ steps, decoupled prosody/GAN schedule, Tail **SWA** (`k=5`), and RFC-3629 8-state UTF-8 byte-BPE `LogitsProcessor` (`0` `U+FFFD` replacement chars across both ASRs, `max_new_tokens=440`, `105 min` budget):

```bash
# Zero-GPU / zero-network dry-run self-check (validates preset schedule, UTF-8 automaton & gates)
python3 scripts/autoresearch_voice_v21.py --preset exp_voice_004_a100 --dry-run

# Full GPU training run on A100 or L4 (105 min cap)
PYTHONPATH=. python3 scripts/autoresearch_voice_v21.py --preset exp_voice_004_a100
```

*Honest AutoResearch note:* On NVIDIA L4 (`8,002.4 s`), `EXP-VOICE-004` achieved `0` `U+FFFD` chars (11 loops rescued), cut F0 error `2.15x` (`1.457 -> 0.679 st`), cut MCD-13 to `28.76 dB`, and set new Lite FP32 (`5.52%`) and Pro `bn-IN` (`4.86%`) records, but Pro Safe-INT8 (`5.15%`) missed the `5.00%` `EXP-VOICE-001b` frontier and Lite INT8 drift (`+0.24 pp`) tripped the `0.15 pp` gate (`DISCARD`), preserving `EXP-VOICE-001b` as shipped `v1.0.0`.

### 2.3 Historical `v0.1` / `v0.2` Foundations, Pruned Lite Transplant, Acoustics & 22-Point Lesion Sweep

```bash
# Download open-licensed base weights & IndicTTS Bengali audio
hf download n4ze3m/tiny-voca tiny-voca.pt --local-dir /content/shobdo/tiny-voca
hf download SPRINGLab/IndicTTS_Bengali --repo-type dataset \
  --include "data/*.parquet" --local-dir /content/shobdo/indictts

# v0.1/v0.2 two-stage pipeline (spectral + 8-critic adversarial GAN + interpretability)
PYTHONPATH=. python3 scripts/run_voice_pipeline.py
PYTHONPATH=. python3 scripts/run_voice_v02_gan_and_interp.py

# Full v0.2 experimental suite: 50k GAN + 3-pt SWA, Pruned Lite (acoustic_attention=False),
# objective acoustics & 22-point layer-by-layer sublayer lesion sweep (4 Enc + 2 Pros + 5 Ac)
PYTHONPATH=. python3 scripts/run_voice_extreme.py

# Standalone Step-0 Pruned Lite articulatory transplant (Config(acoustic_attention=False))
PYTHONPATH=. python3 -m shobdo_voice.transplant \
  --source /content/shobdo/tiny-voca/tiny-voca.pt \
  --output work/start_lite.pt \
  --mode articulatory \
  --no-acoustic-attention

# Standalone Objective Acoustic Quality suite (DTW MCD dB, MR-STFT, Mel L1, Duration MAE, Voiced F0)
PYTHONPATH=. python3 scripts/eval_voice_acoustics.py \
  --checkpoint work/voice/inference.pt \
  --test-manifest work/voice/ann_phon/test.jsonl \
  --acoustic-root work/voice/features \
  --limit 100 \
  --device cuda \
  --output work/voice/acoustics.json
```

Note: `shobdo_voice/indictts.py` automatically corrects the upstream `SPRINGLab/IndicTTS_Bengali` metadata bug (where all `12,852` Parquet rows report `gender='male'`) by recovering true `female`/`male` identity from `utterance_id` and assigning zero-leakage SHA-256 splits.

---

## 3. Modality 2: Shobdo Sense (`v2.0` 10-Mode `6x4` & `exp_sense_005_a100`)

### 3.1 Shipped `v1.0.0` 10-Mode Sense v2.0 (`EXP-SENSE-001 KEEP`)

Trains the `45.26M`-parameter `6x4` looped encoder (`24` effective layers, Loop-2 5-region auxiliary head, `8L` Flan-T5 decoder) on `612,000` de-leaked rows (`0` leakage) with **R-Drop** symmetric KL consistency and 5-point cosine-tail **SWA**, exporting the **`48.13 MB`** split Pure-INT8 bundle (`21.16 MB` encoder + `26.97 MB` decoder with tied INT8 `tgt_emb`, `90.2 tok/s`, **`86.00%`** 5-region dialect ID, `<punct>` `2.32%` CER):

```bash
# Wave B: 10-Mode Sense v2.0 full corpus build, training, ablations & Pure-INT8 export (Tesla T4, ~212 min)
PYTHONPATH=. python3 scripts/colab_wave_b_sense_v2.py
```

### 3.2 AutoResearch Frontier Preset: `exp_sense_005_a100` (`EXP-SENSE-005`)

Real-corpus-dominant A100/L4 frontier schedule (`bf16`, `batch_size=64` A100 / `32 x grad_accum=2` L4): Stage-1 `12,000` steps (`rdrop=0.10`) with `2,500` real EarONNX `<fix>` pairs -> Stage-2 `3,500` low-LR polish (`<= 8e-5`, `rdrop=0.20`) guarded by a strict Vashantor validation rollback check + Tail **SWA** (`k=4`) inside `105 min` and `< 49 MB` Pure-INT8:

```bash
# Zero-GPU / zero-network dry-run self-check (validates A100/L4 schedules, split isolation & val guard)
python3 scripts/autoresearch_sense_v21.py --preset exp_sense_005_a100 --dry-run

# Full GPU training run on A100 or L4 (105 min cap)
PYTHONPATH=. python3 scripts/autoresearch_sense_v21.py --preset exp_sense_005_a100
```

### 3.3 Standalone `3x4` (`v0.1`) & `5x4` (`v0.2`) Looped Recipes, Beam-4 & Zero-Shot `Rambler-Bangla` Eval

```bash
# Build split-isolated multi-task corpus
PYTHONPATH=. python3 -m shobdo_sense.data_builder \
  --work-dir work/sense_raw \
  --output work/sense_data

# Train v0.1 (3x4 Looped Encoder, 37.36M params, 3-point SWA)
PYTHONPATH=. python3 -m shobdo_sense.train \
  --data-dir work/sense_data \
  --output work/sense_v01 \
  --steps 32000 --batch-size 64 --grad-accum 1 --lr 6e-4 --warmup 800 \
  --enc-layers 3 --enc-loops 4 --enc-d-ff 1536 --swa-points 3

# Train v0.2 (5x4 20-Effective-Layer Encoder, R-Drop KL, 5-point SWA, Beam-4 & INT8 vs FP32 ablations)
PYTHONPATH=. python3 -m shobdo_sense.train \
  --data-dir work/sense_data \
  --output work/sense_v02 \
  --steps 40000 --batch-size 64 --grad-accum 1 --lr 6e-4 --warmup 1000 \
  --enc-layers 5 --enc-loops 4 --enc-d-ff 2048 \
  --rdrop-alpha 0.4 --swa-points 5 --eval-scale 2 --run-ablations

# Zero-shot out-of-domain Rambler-Bangla dictation evaluation (WER 15.98% -> 9.66%, CER 2.91%)
PYTHONPATH=. python3 scripts/eval_sense_rambler.py \
  --models-dir web/models \
  --eval-jsonl /path/to/Rambler-Bangla/tests/dictation/bangla_eval.jsonl \
  --output results/rambler_eval.json
```

---

## 4. Modality 3: Shobdo Ear v1.3 (`exp_ear_007_a100`) & `CompactBigramLM` (`EXP-EAR-006`)

### 4.1 Shipped `v1.0.0` Ear v1.3 (`EXP-EAR-007 KEEP` via `exp_ear_007_a100`)

Reproduces the shipped **`23.31 MB`** `ShobdoEar-FC22` v1.3 streaming ASR model (`20.56M` params, `1.01 MB` FP16 cache RAM, `0 ConvInteger`, `1.72e-5` streaming parity, **`10.90%`** SUBAK.KO / **`9.49%`** IndicTTS sub-10% / **`34.05%`** FLEURS-bn Beam-8 CER, `9.33 ms` / `320 ms` chunk, `0.0296` 1T RTF). Trains on `93.54 h` (`40,906` clean-room utterances from `36` `SUBAK.KO` shards + `IndicTTS` + `Ben-10` + `5%` Voice v2.0 synthetic replay, `0` leakage) with hardened RIR-free defaults (`rir_prob=0.0`, `lr=1.5e-3`, `spec_aug_start_step=1200`, `ema_decay=0.999`) and the Early Blank-Collapse Watchdog (`step >= 4500`, `val_cer >= 98%` x2):

```bash
# Zero-GPU / zero-network dry-run self-check (validates preset plan & blank-collapse watchdog)
python3 scripts/autoresearch_ear_v13.py --preset exp_ear_007_a100 --dry-run

# Full GPU training run (shipped EXP-EAR-007 KEEP ran 21,645 steps in 8,596.4 s on T4; 105 min cap on A100)
PYTHONPATH=. python3 scripts/autoresearch_ear_v13.py --preset exp_ear_007_a100
```

Historical progression scripts (preserved for full auditability):
- Wave B Ear v1.0 (`EXP-EAR-002`): `PYTHONPATH=. python3 scripts/colab_wave_b_ear_asr.py`
- Ear v1.2 74.52h scale (`EXP-EAR-004`): `PYTHONPATH=. python3 scripts/autoresearch_ear_scale.py`

### 4.2 Optional `259.27 KB` `CompactBigramLM` Training & 15-Cell N-Best Ablation (`EXP-EAR-006`)

Builds the clean-room, de-leaked Kneser-Ney word bigram LM (`web/models/shobdo-ear-lm-v1.json`, `265,489 B` / `259.27 KB`, `5,501` unigrams, `2,571` bigrams, `36,641` clean sentences, `0` leakage) and evaluates the full 15-cell `(lm_weight, word_bonus)` post-beam N-best grid plus top-2 step-level shallow fusion controls across `SUBAK.KO`, `IndicTTS`, and `FLEURS-bn` (`N=600`) on CPU (~15 min):

```bash
# Zero-network dry-run self-check
python3 scripts/colab_exp_ear_lm_rescore.py --dry-run

# Full CPU LM build + 15-cell N-best & shallow-fusion evaluation
PYTHONPATH=. python3 scripts/colab_exp_ear_lm_rescore.py --models-dir web/models
```

---

## 5. Modality 4: Shobdo Read v2.1 (`exp_read_004` / `EXP-READ-004 KEEP`)

Reproduces the shipped **`6.19 MB`** Read v2.1 Bangla OCR pair (`1.51 MB` FP32 `DBNet-Lite` + `4.69 MB` selective-INT8 `SVTR-LCNet`, `num_global_blocks=2`, `0` SGM nodes, `0 ConvInteger`, `154.59 ms` / 10-line page, **`1.75%`** UI, **`2.02%`** Printed, **`7.33%`** Wild Camera vs Tesseract `21.02%`, **`19.89%`** Handwritten `BN-HTRd` vs Tesseract `60.48%`). Applies Wild-Document Camera Augmentation (`apply_wild_document_aug`), exact-valley-aligned `BN-HTRd` filtering (`176/774` pages = `3,208` lines), and a 3-stage cosine warm-restart curriculum (`7,500 -> 3,500 -> 2,500`, `11,718` executed steps in `3,217.4 s` on T4) with printed-guarded Tail **SWA** (`k=5`):

```bash
# Zero-GPU / zero-network dry-run self-check (validates camera aug, 3-stage schedule & gates)
python3 scripts/autoresearch_read_v21.py --dry-run

# Full GPU training run (`exp_read_004` default experiment EXP-READ-004; ~54 min on Tesla T4)
PYTHONPATH=. python3 scripts/autoresearch_read_v21.py --exp-id EXP-READ-004 --max-minutes 60
```

Historical progression scripts:
- Wave A Read v1.0 (`EXP-READ-001`): `PYTHONPATH=. python3 scripts/colab_wave_a_read_ocr.py`
- Read v2.0 (`EXP-READ-003`): `PYTHONPATH=. python3 scripts/autoresearch_read_v2.py`

---

## 6. Cross-Modal Calibration, Deep Interpretability, Release Integration & Bundles

```bash
# 1. EXP-CHAIN-001: 35-cell 2D CalibratedRepairGuard sweep across Ear->Sense & Read->Sense (CPU, ~6 min)
python3 scripts/colab_exp_chain_calibration.py --dry-run --out /tmp/chain_calibration_dry.json
PYTHONPATH=. python3 scripts/colab_exp_chain_calibration.py --models-dir web/models --out /tmp/chain_calibration_v1.json

# 2. EXP-INTERP-001: All-7 ONNX weight tomography, CKA, 1T/2T/4T scaling & 3D Pareto (CPU, ~2 min)
python3 scripts/colab_exp_deep_interp.py --dry-run
PYTHONPATH=. python3 scripts/colab_exp_deep_interp.py --models-dir web/models --out /tmp/interp_deep_v1.json

# 3. Integrate trained ONNX bundles into web/models/manifest.v2.json & shobdo/registry.v2.json
python3 scripts/integrate_trained_release.py --release-tag v1.0.0

# 4. Run full verification gates (provenance, parity, 10-axis Shobdo-Bench v2.0, reporting, tests)
python3 scripts/verify_provenance.py
python3 scripts/verify_js_parity.py
python3 -m bench.runner verify
python3 -m bench.runner run --suite v2 --axis all --output results/telemetry/bench_v2.json
python3 -m scripts.reporting.cli --target all --check
python3 scripts/build_report.py --check
python3 scripts/autoresearch_ledger.py --check
python3 -m unittest discover -s tests -v

# 5. Benchmark local CPU 1-thread & 4-thread ONNX latency / RTF / tok-s
python3 scripts/benchmark_local_onnx.py --models-dir web/models --threads 1 4

# 6. Package SHA-256 verified Android/Edge release bundle (<30 MB/file enforced)
python3 scripts/export_rambler_bundle.py \
  --models-dir web/models \
  --output dist/v1.0.0 \
  --release-tag v1.0.0 \
  --include-all
```
