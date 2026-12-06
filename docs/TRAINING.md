# Reproducing Shobdo Voice & Shobdo Sense

Every command below reproduces both model families from scratch on a single NVIDIA GPU (T4, L4, A100, or H100) using only publicly available, permissively licensed datasets and base checkpoints.

## 1. Environment Setup

```bash
# Lightweight local SDK + ONNX inference + benchmarking (CPU only)
pip install -e ".[onnx]"

# Full GPU training, evaluation & ONNX export environment
pip install -e ".[train]"
```

Notes:
- `shobdo_voice/prepare.py` implements pure-PyTorch CUDA STFT + Slaney mel + exact FFT CMND YIN pitch tracking directly on GPU (zero `librosa` / Numba dependency; processes all 12,556 studio recordings in ~90 s on L4).
- `shobdo_sense/train.py` auto-selects hardware `bf16` on `sm_80+` GPUs (L4 / A100 / H100) and native FP16 Tensor Cores + `GradScaler` with an FP32 GeGLU guard on Turing T4 (`sm_75`).

---

## 2. Shobdo Voice (Full 4.53M & Pruned Lite 3.94M)

### 2.1 Download Open-Licensed Base Weights & Audio

```bash
hf download n4ze3m/tiny-voca tiny-voca.pt --local-dir /content/shobdo/tiny-voca
hf download SPRINGLab/IndicTTS_Bengali --repo-type dataset \
  --include "data/*.parquet" --local-dir /content/shobdo/indictts
```

Note: `shobdo_voice/indictts.py` automatically corrects the upstream `SPRINGLab/IndicTTS_Bengali` metadata bug (where all 12,852 Parquet rows report `gender='male'`) by recovering true `female`/`male` identity from `utterance_id` and assigning zero-leakage splits via SHA-256 hash of normalized text.

### 2.2 Standard Two-Stage Pipeline (`v0.1.0` Reproduction, L4 / T4)

```bash
# Stage 1: Import, CUDA acoustic features, phonological vs naive CTC alignment,
#          articulatory vs plain transplants, 3k ablations, 10k spectral run,
#          independent BanglaASR eval, ONNX export & 1-thread CPU RTF
PYTHONPATH=. python3 scripts/run_voice_pipeline.py

# Stage 2: 10k -> 20k Adversarial Waveform GAN (8 critics: 5 MPD + 3 MR-Spec),
#          dual ASR (BanglaASR + openai/whisper-large-v3-turbo),
#          and mechanistic interpretability -> inside_data.json
PYTHONPATH=. python3 scripts/run_voice_v02_gan_and_interp.py
```

### 2.3 Scaled `v0.2.0` Pipeline: Full 50k GAN + SWA, Pruned Lite (`3.94M`), Objective Acoustics & 22-Point Lesion Sweep (A100 / H100)

`scripts/run_voice_extreme.py` runs the full `v0.2.0` experimental suite end-to-end:
1. Imports `IndicTTS_Bengali`, extracts CUDA features, and runs phonological vs naive CTC alignment.
2. Builds three Step-0 transplants: `articulatory`, `plain`, and **Pruned Lite** (`shobdo_voice.transplant --mode articulatory --no-acoustic-attention`, generating `Config(acoustic_attention=False)` with `3,788,491` params and zero acoustic self-attention).
3. Trains `3k` ablations (`naive` G2P, `plain` copy start), **Full Flagship** (`15k` spectral -> `50k` 8-critic Adversarial GAN + 3-point SWA averaging steps `40k/45k/50k` with weights `0.25/0.35/0.40`), and **Pruned Lite** (`10k` spectral -> `30k` GAN).
4. Evaluates all checkpoints on the full 317-sentence unseen test set (`BanglaASR`), 100-sentence `whisper-large-v3-turbo` cross-check, **Objective Acoustic Quality** (`scripts/eval_voice_acoustics.py`), **22-point Layer-by-Layer Sublayer Lesion Sweep** (muting Attention vs Conv+FFN individually across all 11 blocks: 4 Encoder + 2 Prosody + 5 Acoustic), and exports both Full and Pruned Lite ONNX models.

```bash
PYTHONPATH=. python3 scripts/run_voice_extreme.py
```

#### Standalone Pruned Lite Transplant & Objective Acoustic Evaluation

```bash
# Create a Step-0 Pruned Lite checkpoint (3.94M params with SE-FiLM, acoustic_attention=False)
PYTHONPATH=. python3 -m shobdo_voice.transplant \
  --source /content/shobdo/tiny-voca/tiny-voca.pt \
  --output work/start_lite.pt \
  --mode articulatory \
  --no-acoustic-attention

# Run standalone Objective Acoustic Quality suite (DTW MCD dB, MR-STFT, Mel L1, Duration MAE, Voiced F0 error)
PYTHONPATH=. python3 scripts/eval_voice_acoustics.py \
  --checkpoint work/voice/inference.pt \
  --test-manifest work/voice/ann_phon/test.jsonl \
  --acoustic-root work/voice/features \
  --limit 100 \
  --device cuda \
  --output work/voice/acoustics.json
```

---

## 3. Shobdo Sense (`3x4` `v0.1.0` & `5x4` `v0.2.0`)

### 3.1 Build Split-Isolated Multi-Task Corpus

Curates `BanglaTLit` (MIT) + `zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0) + `ai4bharat/Aksharantar` (CC-BY-4.0) + split-isolated `<mix>` (using an 80/10/10 split of `flan-t5-small` English vocab) + `<fix>` (including train-only `IndicTTS_Bengali` formal sentences and ~25% clean identity rows):

```bash
PYTHONPATH=. python3 -m shobdo_sense.data_builder \
  --work-dir work/sense_raw \
  --output work/sense_data
```

### 3.2 Train `v0.1.0` (`3x4` Looped Encoder, 37.36M params, 3-Point SWA)

```bash
PYTHONPATH=. python3 -m shobdo_sense.train \
  --data-dir work/sense_data \
  --output work/sense_v01 \
  --steps 32000 --batch-size 64 --grad-accum 1 --lr 6e-4 --warmup 800 \
  --enc-layers 3 --enc-loops 4 --enc-d-ff 1536 --swa-points 3
```

### 3.3 Train `v0.2.0` (`5x4` 20-Effective-Layer Encoder, R-Drop KL, 5-Point SWA & Full Ablations)

`shobdo_sense/train.py` includes RAM pre-encoding (`SenseDataset`), `LengthBucketBatchSampler`, R-Drop symmetric KL regularization (`--rdrop-alpha`, ramped linearly after warmup over doubled forward passes), 5-point cosine-tail SWA (`--swa-points 5` at 80%/85%/90%/95%/100% with weights `0.12/0.16/0.20/0.24/0.28`), and `--run-ablations` executing:
- **Looped Encoder Depth Ablation (`1..K`):** evaluates `n_loops=1, 2, 3, 4` on the exact same trained weights across BanglaTLit (250 items) and Vashantor (250 balanced items).
- **KV-Cached Beam-4 vs Greedy Decoding:** runs `generate_beam(beam_size=4, length_penalty=0.7)` on Vashantor (500 items) and BanglaTLit (250 items).
- **Full-Benchmark INT8 ONNX vs FP32 PyTorch Fidelity Audit:** evaluates 150 held-out items per task (`banglatlit_bn`, `code_mix`, `asr_fix`, `vashantor_dialect_bn`) directly comparing PyTorch FP32 against the exported split INT8 ONNX models (`delta_cer_pct` and `chrF++`).

```bash
PYTHONPATH=. python3 -m shobdo_sense.train \
  --data-dir work/sense_data \
  --output work/sense_v02 \
  --steps 40000 --batch-size 64 --grad-accum 1 --lr 6e-4 --warmup 1000 \
  --enc-layers 5 --enc-loops 4 --enc-d-ff 2048 \
  --rdrop-alpha 0.4 --swa-points 5 --eval-scale 2 --run-ablations
```

## 4. Shobdo v1.0 Four-Modality Reproduction (Waves A & B)

Every training script enforces clean-room Apache-2.0 provenance via `data/provenance_registry.json` (`python3 scripts/verify_provenance.py`) and global anti-leakage (`scripts/antileak_global.py` + `eval/frozen_blocklist.json`).

### 4.1 Wave A: Multi-Locale Voice v2.0 (`bn-IN` + `bn-BD`) & Shobdo Read OCR

```bash
# Slot 0: Multi-locale Voice v2.0 (IndicTTS bn-IN + SUBAK.KO bn-BD, 4 voices, 67-sym Schema v2,
#         Nasal/Flap/Margin losses, SpeakerBalancedBucketSampler, GAN, Safe-INT8 & Dual-ASR eval)
PYTHONPATH=. python3 scripts/colab_wave_a_voice_v2.py

# Slot 1: Shobdo Read OCR (16 SIL OFL HarfBuzz Bengali fonts + bengali-ocr-synthetic + BN-HTRd,
#         DBNet-Lite Dice+BCE + SVTR-LCNet+SGM CTC, SGM-stripped export & Tesseract 5 ben baseline)
PYTHONPATH=. python3 scripts/colab_wave_a_read_ocr.py
```

### 4.2 Wave B: 10-Mode Sense v2.0 & Shobdo Ear FC22 Streaming ASR

```bash
# Slot 0: 10-Mode Sense v2.0 (BanglaTLit + filtered Aksharantar + Vashantor + BnSentMix +
#         BanglaGEC + BanglaPRCorpus + Real-ASR mined <fix>, Loop-2 Focal Region Head, R-Drop, 5-pt SWA)
PYTHONPATH=. python3 scripts/colab_wave_b_sense_v2.py

# Slot 1: ShobdoEar-FC22 Streaming ASR (SUBAK.KO bn-BD + IndicTTS bn-IN, BPE-1024 vocab,
#         SpecAugment + SC-CTC + SWA, selective INT8 <=25 MB, FLEURS-bn + SUBAK + IndicTTS eval)
PYTHONPATH=. python3 scripts/colab_wave_b_ear_asr.py
```

### 4.3 Release Integration, 8-Axis `Shobdo-Bench v1.0` & Paper Verification

```bash
python3 scripts/integrate_trained_release.py --release-tag v1.0.0
python3 -m bench.runner verify
python3 -m bench.runner run --axis all --output results/telemetry/bench_v1.json
python3 -m scripts.reporting.cli --target all --check
python3 scripts/build_report.py --check
python3 scripts/verify_provenance.py
python3 scripts/verify_js_parity.py
python3 -m unittest discover -s tests -v
```

---

## 3.4 Zero-Shot Out-of-Domain Evaluation (`Rambler-Bangla`)

```bash
PYTHONPATH=. python3 scripts/eval_sense_rambler.py \
  --models-dir web/models \
  --eval-jsonl /path/to/Rambler-Bangla/tests/dictation/bangla_eval.jsonl \
  --output results/rambler_eval.json
```

---

## 4. Verification, Local CPU Benchmarking, Reports & Edge Bundles

```bash
# 1. Verify 100% bit-for-bit Python <-> JS frontend parity
python3 scripts/verify_js_parity.py

# 2. Rebuild / verify charts, README.md, and docs/TECHNICAL_REPORT.md against metrics.json
python3 scripts/build_report.py \
  --voice-summary results/voice_summary.json \
  --sense-summary results/sense_summary.json \
  --rambler-eval results/rambler_eval.json
python3 scripts/build_report.py --check

# 3. Benchmark local CPU 1-thread & 4-thread ONNX latency / RTF / tok-s
python3 scripts/benchmark_local_onnx.py --models-dir web/models --threads 1 4

# 4. Package SHA-256 verified Android/Edge bundle (Rambler-Bangla contract)
python3 scripts/export_rambler_bundle.py \
  --models-dir web/models \
  --output dist/v0.3.0 \
  --release-tag v0.3.0 \
  --include-voice
```
