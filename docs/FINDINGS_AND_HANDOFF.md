# Shobdo Engineering Findings & Cloud Agent Handoff

This document captures **every verified scientific finding, dataset bug, numerical stability fix, and preliminary training curve** measured so far on Google Colab GPUs, along with exact copy-paste continuation commands so cloud agents can finish full training, ASR/benchmark evaluation, mechanistic interpretability, and `v0.1.0` Release publishing without repeating a single debugging cycle.

Raw telemetry files from these experiments are committed under [`results/preliminary/`](../results/preliminary/).

---

## 1. Current Repository State (Verified & Tested)

All architecture, training, evaluation, browser runtime, chart/report generation, and packaging code is implemented, verified, and green on GitHub Actions (`CI` + `Deploy GitHub Pages`):

- **Shobdo Voice (`shobdo_voice/`):**
  - 46-symbol Standard Colloquial Bengali phonological front-end (`text.py`) with schwa deletion (`অ-লোপ`), vowel harmony (`অ -> ও`), `এ -> অ্যা` lowering, `ক্ষ/জ্ঞ/হ্ম/হ্য` & `য/ব/ম-ফলা` assimilation, and Hayes-Lahiri (1991) prosodic prominence weights.
  - Pure-PyTorch CUDA STFT + Slaney mel + FFT CMND YIN feature extractor (`prepare.py`), GPU CTC forced aligner (`annotate.py`), articulatory vs plain weight transplant from `n4ze3m/tiny-voca` (`transplant.py`), training loop with 8 multi-period/multi-resolution waveform GAN critics (`train.py`), zero-retrain Bangla DSP `Polish` (`model.py`), and ONNX exporter (`export.py`).
  - End-to-end pipelines: `scripts/run_voice_pipeline.py` (Stage 1: v0.1 + ablations + `BanglaASR` + ONNX + samples) and `scripts/run_voice_v02_gan_and_interp.py` (Stage 2: 10k -> 20k Adversarial GAN + Dual ASR `BanglaASR` & `openai/whisper-large-v3-turbo` + Mechanistic Interpretability suite outputting `inside_data.json`).
- **Shobdo Sense (`shobdo_sense/`):**
  - Canonical character + 20-dim Bangla-Latin articulatory encoder frontend (`frontend.py`), `3x4` Looped Encoder + 8-layer KV-cached `google/flan-t5-small` decoder (`model.py`, exact measured **37,358,080 parameters**), split-isolated 4-task dataset builder (`data_builder.py`), and length-bucketed AMP trainer with 3-point SWA cosine-tail soup + split INT8 ONNX exporter (`train.py`).
  - Zero-shot out-of-domain dictation evaluator (`scripts/eval_sense_rambler.py`) and SHA-256 Android/edge release bundler (`scripts/export_rambler_bundle.py`).
- **Browser Studio & Inside Shobdo X-Ray Lab (`web/`):**
  - Live on GitHub Pages: [muhib-karim.github.io/shobdo](https://muhib-karim.github.io/shobdo/) and [muhib-karim.github.io/shobdo/inside.html](https://muhib-karim.github.io/shobdo/inside.html).
  - 100% bit-for-bit Python <-> JavaScript frontend parity verified in CI (`scripts/verify_js_parity.py`) plus 19 unit/contract tests (`tests/test_phonology.py`, `tests/test_sense_frontend.py`, `tests/test_repo_contracts.py`).
- **Automated Showcase Pipeline (`scripts/`):**
  - `scripts/generate_charts.py` + `scripts/build_report.py` automatically merge final `voice_summary.json` + `sense_summary.json` + optional `rambler_eval.json` into `web/assets/metrics.json`, regenerate all SVG data charts (`docs/charts/*.svg`), and rebuild `README.md` + `docs/TECHNICAL_REPORT.md` with `--check` CI enforcement.

---

## 2. Verified Scientific & Data Findings So Far

### Finding A: Upstream Metadata Bug in `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0)
- **Bug discovered:** Every single one of the 12,852 Parquet rows in `SPRINGLab/IndicTTS_Bengali` has `gender='male'` in its Hugging Face metadata column, even though `utterance_id` splits cleanly into `6,665` `train_bengalifemale_*` and `6,187` `train_bengalimale_*` recordings.
- **Fix implemented (`shobdo_voice/indictts.py`):** Speaker identity is parsed strictly from `utterance_id`, 296 clips containing non-Bengali characters are excluded, and deterministic SHA-256 text-hash splitting enforces zero sentence leakage across female and male voices ([`results/preliminary/indictts.json`](../results/preliminary/indictts.json)):
  - `train`: **11,562** clips (`6,000` female, `5,562` male)
  - `validation`: **489** clips (`237` female, `252` male)
  - `test`: **505** clips (`276` female, `229` male)
  - Total clean studio Bengali clips: **12,556** (all 12,556 extracted cleanly on GPU with **0 rejected** in 88.5 s on NVIDIA L4).

### Finding B: Bengali Phonology Nearly Triples Forced Alignment Acceptance (`22.9% -> 62.1%`)
Using `facebook/wav2vec2-lv-60-espeak-cv-ft` (`rev ae45363bf3`) with identical QC limits (`max_weak_phone_fraction=0.25`, `min_token_probability=0.5`, `min_vowel_voiced=0.5`, `min_phones_per_second=4.0`, `max_phones_per_second=30.0`), measured in [`results/preliminary/ann_phon.json`](../results/preliminary/ann_phon.json) vs [`results/preliminary/ann_naive.json`](../results/preliminary/ann_naive.json):

| Split | Total Clips | Literal Grapheme G2P (`naive`) | Shobdo Bengali Phonology (`phonological`) | Gain |
| :--- | ---: | ---: | ---: | :---: |
| Train | 11,562 | 2,642 (22.9%) | **7,176 (62.1%)** | **2.72x** |
| Validation | 489 | 122 (24.9%) | **315 (64.4%)** | **2.58x** |
| Test | 505 | 117 (23.2%) | **317 (62.8%)** | **2.71x** |

On our prior L4 probe of the same aligner output, female 2-frame boundary alignment accuracy improved from **78.15%** (`naive`) to **82.67%** (`phonological`), matching Alpa's Sanskrit benchmark (`82.7%`).

### Finding C: Controlled Shobdo Voice Acoustic Ablations (Held-Out Validation Curves)
Measured on held-out validation splits from [`ablation_naive_3k_metrics.jsonl`](../results/preliminary/ablation_naive_3k_metrics.jsonl), [`ablation_plain_3k_metrics.jsonl`](../results/preliminary/ablation_plain_3k_metrics.jsonl), and [`shobdo_v01_metrics.jsonl`](../results/preliminary/shobdo_v01_metrics.jsonl) (reached step 6,200 / 10,000 on T4 before handoff):

| Run | Step | Val Pred Mel (↓) | Val TF Mel (↓) | Val Pred STFT (↓) | Val Duration (↓) | Val F0 Error (st ↓) | Val Voicing Acc (↑) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ablation_naive_3k` (Literal G2P) | 1,500 | 0.7016 | 0.6685 | 1.4851 | 0.0825 | 2.386 | 95.88% |
| `ablation_naive_3k` (Literal G2P) | 3,000 | 0.6836 | 0.6514 | 1.4695 | 0.0820 | 2.365 | 96.11% |
| `ablation_plain_3k` (Phon G2P, plain copy start) | 1,500 | 0.6297 | 0.5959 | 1.4137 | 0.0706 | 2.320 | 95.16% |
| `ablation_plain_3k` (Phon G2P, plain copy start) | 3,000 | 0.6104 | 0.5880 | 1.3964 | 0.0663 | 2.237 | 95.38% |
| **`shobdo_v01` (Phon G2P + Articulatory Seeding)** | 2,000 | 0.6201 | 0.5870 | 1.3966 | 0.0703 | **2.149** | 95.27% |
| **`shobdo_v01` (Phon G2P + Articulatory Seeding)** | 4,000 | **0.6109** | **0.5841** | **1.3844** | 0.0682 | 2.165 | 95.53% |
| **`shobdo_v01` (Phon G2P + Articulatory Seeding)** | 6,000 | 0.6121 | 0.5876 | 1.3845 | **0.0660** | 2.254 | 95.58% |

**Takeaways for cloud agents:**
- Bengali phonology cuts held-out predicted mel error by **10.7%** (`0.6836 -> 0.6104`) and duration loss by **19.5%** (`0.0820 -> 0.0660`).
- Articulatory seeding (`ট/ড/ড়/ঁ`) yields lower teacher-forced mel (`0.5841`), lower STFT loss (`1.3844`), and stronger early F0 tracking (`2.149 st` at step 2k vs `2.320 st`).
- Pure spectral validation mel flattens around step 4,000-6,000 (`0.6109 -> 0.6121`), confirming that Stage 2 (`scripts/run_voice_v02_gan_and_interp.py`, 10k -> 20k Adversarial Multi-Period + Multi-Resolution Spectrogram GAN) is essential for perceptual crispness.

### Finding D: Shobdo Sense Multi-Task Dataset & Verified Convergence Curve
Curated split-isolated corpus ([`results/preliminary/sense_dataset_summary.json`](../results/preliminary/sense_dataset_summary.json)):

| Split | Total Examples | BanglaTLit (`<bn>`) | Vashantor (`<dialect>`) | Aksharantar (`<bn>`) | Code-Mix (`<mix>`) | Dictation Repair (`<fix>`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | **231,086** | 42,146 | 9,375 (weighted) | 80,000 (of 1,231,428) | 44,000 | 15,404 |
| Validation | **6,963** | 1,480 | 1,250 | 1,500 | 1,000 | 483 |
| Test | **10,020** | 2,460 | 1,871 | 2,000 | 1,100 | 718 |

Measured convergence of `ShobdoSenseModel` (**37,358,080 params**, 8 Flan-T5-small decoder layers, 1,178 matched vocabulary embeddings) on T4 (`effective_batch_size=64`) after applying our fixes ([`results/preliminary/sense_train_curve.json`](../results/preliminary/sense_train_curve.json)):

| Step | Train Loss | Val NLL | LR | Elapsed (T4) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 9.0439 | - | 2.00e-6 | 10 s |
| 600 | 6.4938 | - | 6.00e-4 | 201 s |
| 1,400 | 5.3469 | - | 5.97e-4 | 454 s |
| 2,000 | 4.1409 | **3.8931** | 5.91e-4 | 643 s |
| 3,000 | 2.9015 | - | 5.74e-4 | 978 s |
| 3,800 | **2.3807** | - | 5.55e-4 | 1,235 s |

---

## 3. Critical Engineering Pitfalls Already Solved (Do Not Re-Introduce!)

1. **Flan-T5 `shared.weight` Norm Explosion (`loss = 194.28` / FP16 `NaN`):** `google/flan-t5-small` stores `shared.weight` with `std ~ 10` (because T5's LM head is untied/scaled by `d_model^-0.5`). Under tied `lm_head`, raw copying caused step-0 FP32 loss `194.2839` and instant FP16 `NaN`. **Fixed in `shobdo_sense/model.py` (`91ec875`):** copied rows are scaled by `(1 / sqrt(d_model)) / std`, preserving cosine geometry and restoring exact theoretical step-1 loss `9.0439 ≈ ln(8192)`.
2. **Flan-T5 GeGLU FP16 Overflow:** `gelu(wi_0(x)) * wi_1(x)` overflows `float16` (`max 65,504`). **Fixed in `shobdo_sense/model.py` (`91ec875`):** only the GeGLU FFN runs inside `autocast(enabled=False)` in FP32 while all attention/encoder matmuls stay on Tensor Cores.
3. **PyTorch `is_bf16_supported()` Emulation Trap on T4 (`sm_75`):** PyTorch 2.x returns `True` on Turing T4 via slow software emulation (`100s / 200 steps`). **Fixed in `shobdo_sense/train.py` (`eae61da`):** `use_bf16` is gated on `torch.cuda.get_device_capability(device)[0] >= 8` (hardware `bf16` on L4/A100/H100; native FP16 Tensor Cores + GradScaler on T4 -> `65s / 200 steps`).
4. **Random-Shuffle Padding Waste + Swig `SentencePieceProcessor` Fork Overhead:** Random batches padded short Banglish/Aksharantar items to 200+ char outliers (`542 ms/microbatch`). **Fixed in `shobdo_sense/train.py` (`91ec875`):** added `LengthBucketBatchSampler` + `num_workers=0`, speeding up T4 **3.4x** (`1.08s/step -> 0.315s/step`).
5. **`librosa.pyin` / Numba Segfault under Colab Python 3.13:** Both process and thread pools crashed under `librosa.pyin`. **Fixed in `shobdo_voice/prepare.py`:** replaced with pure-PyTorch CUDA STFT + Slaney mel + exact FFT CMND YIN (~40x faster, 0 crashes).
6. **Bengali Nukta NFC & `<sp>` Regex Bugs:** Fixed explicit `\u09dc`/`\u09dd`/`\u09df` handling (`ড়/ঢ়/য়`), visarga final schwa (`দুঃখ`), and capturing `\s+` in `_PIECE_RE` across Python and JS; locked down by CI (`scripts/verify_js_parity.py`).
7. **Colab Idle-Kernel Pruning:** Detached `nohup` jobs leave Jupyter reporting `IDLE` and get pruned after ~15 min. Always run long pipelines inside an active foreground kernel execution (or with live `Popen` stdout streaming) and bank checkpoints/bundles incrementally.

---

## 4. Cloud Agent Continuation Blueprint (Recommended: L4 / A100 / H100)

All previous T4 sessions have been stopped cleanly so your full Google AI Ultra GPU quota (**A100 / L4 / H100**) is available immediately.

### Track A: Complete Shobdo Voice v0.1 + v0.2 Adversarial GAN + Dual ASR + Interpretability
On a single **A100 (40/80 GB)** or **L4 (24 GB)** (~30-45 min total):

```bash
git clone https://github.com/muhib-karim/shobdo.git /content/shobdo/repo
cd /content/shobdo/repo
pip install -q onnx onnxruntime onnxscript soundfile scipy pyarrow huggingface_hub transformers accelerate sentencepiece

python3 - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download("SPRINGLab/IndicTTS_Bengali", repo_type="dataset", local_dir="/content/shobdo/indictts", allow_patterns=["data/*.parquet"])
hf_hub_download("n4ze3m/tiny-voca", "tiny-voca.pt", local_dir="/content/shobdo/tiny-voca")
PY

# Stage 1: Import, CUDA features, phon vs naive alignment, 3k ablations, 10k flagship, BanglaASR, ONNX, samples
PYTHONPATH=/content/shobdo/repo python3 scripts/run_voice_pipeline.py

# Stage 2: 10k -> 20k Adversarial GAN (8 critics), BanglaASR + Whisper-Large-v3-Turbo dual ASR,
# Mechanistic Interpretability (46-phoneme 2D PCA, L2 distances, SVD effective ranks, Acoustic Attention Paradox lesion)
PYTHONPATH=/content/shobdo/repo python3 scripts/run_voice_v02_gan_and_interp.py
```

**Artifacts to bring back into the repo:**
- `/content/shobdo/voice_run/voice_summary.json` -> `results/voice_summary.json`
- `/content/shobdo/voice_run/export/shobdo-voice-v0.1.onnx` + `.json` -> `web/models/`
- `/content/shobdo/voice_run/export/inside_data.json` -> `web/assets/inside_data.json`
- `/content/shobdo/voice_run/export/samples/*.wav` -> `web/assets/samples/`

### Track B: Complete Shobdo Sense (18k-24k Steps + 3-Point SWA + 6 Benchmarks + INT8 ONNX)
On a single **L4 (24 GB)** or **A100 (40/80 GB)** (`bf16` hardware Tensor Cores, ~20-30 min total):

```bash
cd /content/shobdo/repo
pip install -q datasets sentencepiece sacrebleu onnx onnxruntime onnxscript transformers huggingface_hub

PYTHONPATH=. python3 -m shobdo_sense.data_builder \
  --work-dir /content/shobdo/sense_raw \
  --output /content/shobdo/sense_data

# On L4/A100: native bf16 auto-enabled via sm_80+; batch-size 64, grad-accum 1 is fast and fits comfortably in 24 GB
PYTHONPATH=. python3 -m shobdo_sense.train \
  --data-dir /content/shobdo/sense_data \
  --output /content/shobdo/sense_run \
  --steps 24000 \
  --batch-size 64 \
  --grad-accum 1 \
  --lr 6e-4 \
  --warmup 800
```

**Optional Zero-Shot Cross-Project Benchmark (`Rambler-Bangla`):**
If `tests/dictation/bangla_eval.jsonl` from `Rambler-Bangla` is available:
```bash
python3 scripts/eval_sense_rambler.py \
  --models-dir /content/shobdo/sense_run/export \
  --eval-jsonl /path/to/Rambler-Bangla/tests/dictation/bangla_eval.jsonl \
  --output results/rambler_eval.json
```

**Artifacts to bring back into the repo:**
- `/content/shobdo/sense_run/sense_summary.json` -> `results/sense_summary.json`
- `/content/shobdo/sense_run/export/shobdo-sense-encoder-int8.onnx` (<15 MB) -> `web/models/`
- `/content/shobdo/sense_run/export/shobdo-sense-decoder-int8.onnx` (<30 MB) -> `web/models/`
- `/content/shobdo/sense_run/export/shobdo-sense-tokenizer.json` -> `web/models/`
- `/content/shobdo/sense_run/export/shobdo-sense-meta.json` -> `web/models/`

### Track C: Regenerate Showcase Charts, README, Report, Tests & GitHub Release `v0.1.0`
Once Track A + Track B artifacts are placed in `results/`, `web/models/`, and `web/assets/`:

```bash
python3 scripts/build_report.py \
  --voice-summary results/voice_summary.json \
  --sense-summary results/sense_summary.json \
  --rambler-eval results/rambler_eval.json   # omit if not run

python3 scripts/build_report.py --check
python3 scripts/verify_js_parity.py
python3 -c 'import inspect; from tests import test_phonology, test_sense_frontend, test_repo_contracts; [fn() for m in (test_phonology, test_sense_frontend, test_repo_contracts) for n, fn in inspect.getmembers(m, inspect.isfunction) if n.startswith("test_")]; print("ALL TESTS PASSED")'

# Package SHA-256 verified Android/Edge release bundle for Rambler-Bangla & GitHub Release v0.1.0
python3 scripts/export_rambler_bundle.py \
  --models-dir web/models \
  --output dist/v0.1.0 \
  --release-tag v0.1.0
```

Push to `main`, verify both `CI` and `Deploy GitHub Pages` are green, publish GitHub Release `v0.1.0` with `dist/v0.1.0/*` + `web/models/shobdo-voice-v0.1.onnx`, and confirm HTTP 200 on all live model URLs on `https://muhib-karim.github.io/shobdo/`.
