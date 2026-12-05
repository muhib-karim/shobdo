# Reproducing Shobdo Voice & Shobdo Sense

Every command below reproduces both models from scratch on a single NVIDIA GPU (L4 or T4) in Google Colab, using only publicly available open-licensed datasets and base checkpoints.

## 1. Environment

```bash
pip install "torch>=2.4" soundfile scipy "pyarrow>=15" \
  "transformers>=4.44" huggingface_hub datasets sentencepiece \
  onnx onnxruntime onnxscript sacrebleu
```

Note: `shobdo_voice/prepare.py` implements pure-PyTorch CUDA STFT + Slaney mel + exact FFT CMND YIN pitch tracking directly on GPU (zero `librosa` / Numba dependency; processes all 12,556 studio recordings in ~90 seconds).

## 2. Shobdo Voice (4.53M-parameter Bangla TTS, ~19 MB ONNX)

1. Download the Apache-2.0 English base weights (`n4ze3m/tiny-voca`) and `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0):

```bash
hf download n4ze3m/tiny-voca tiny-voca.pt --local-dir work/tiny-voca
hf download SPRINGLab/IndicTTS_Bengali --repo-type dataset --local-dir work/indictts
```

2. Run Stage 1 (import with IndicTTS metadata gender fix, CUDA acoustic extraction, phonological vs naive forced alignment, articulatory vs plain weight transplants, controlled 3k-step ablations, 10k-step flagship run, independent `BanglaASR` evaluation, and ONNX export):

```bash
PYTHONPATH=. python scripts/run_voice_pipeline.py
```

3. Run Stage 2 (10k -> 20k Adversarial Multi-Period + Multi-Resolution Spectrogram GAN fine-tuning, dual independent ASR evaluation with `BanglaASR` + `openai/whisper-large-v3-turbo`, and the mechanistic interpretability suite outputting `inside_data.json`):

```bash
PYTHONPATH=. python scripts/run_voice_v02_gan_and_interp.py
```

## 3. Shobdo Sense (~39M params, ~40 MB INT8 ONNX)

1. Curate the split-isolated multi-task corpus (`BanglaTLit` MIT + `zmsali/bangla-dialect-normalization` Apache-2.0 + `ai4bharat/Aksharantar` CC-BY-4.0 + `<mix>` + `<fix>`):

```bash
PYTHONPATH=. python -m shobdo_sense.data_builder \
  --work-dir work/sense_raw \
  --output work/sense_data
```

2. Train the 3x4 Looped Articulatory Encoder + 8-layer `google/flan-t5-small` decoder with 3-point SWA cosine-tail soup (auto-selects `bf16` on L4/A100 or `fp16 + GradScaler` on T4), evaluate all held-out benchmarks, and export split INT8 ONNX:

```bash
PYTHONPATH=. python -m shobdo_sense.train \
  --data-dir work/sense_data \
  --output work/sense_run \
  --steps 20000 --batch-size 32 --grad-accum 2 --lr 6e-4 --warmup 800
```

## 4. Verify Parity, Charts, Reports & Edge Bundle

```bash
python3 scripts/verify_js_parity.py
python3 scripts/build_report.py --voice-summary results/voice_summary.json --sense-summary results/sense_summary.json
python3 scripts/build_report.py --check
python3 scripts/export_rambler_bundle.py --models-dir web/models --output dist/rambler-bundle
```
