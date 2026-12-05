# Reproducing Shobdo Voice & Shobdo Sense

Every command below reproduces both models from scratch on a single NVIDIA L4 (24 GB) GPU in Google Colab, using only publicly available open-licensed datasets and base checkpoints.

## 1. Environment

```bash
pip install "torch>=2.4" soundfile "librosa>=0.10.2" scipy "pyarrow>=15" \
  "transformers>=4.44" huggingface_hub datasets sentencepiece onnx onnxruntime sacrebleu
```

## 2. Shobdo Voice (4.5M-parameter Bangla TTS, ~18–22 MB ONNX)

1. Download the Apache-2.0 English base weights (`n4ze3m/tiny-voca`) and `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0):

```bash
hf download n4ze3m/tiny-voca tiny-voca.pt --local-dir work/tiny-voca
hf download SPRINGLab/IndicTTS_Bengali --repo-type dataset --local-dir work/indictts
```

2. Run the end-to-end voice pipeline (import, acoustic extraction, phonological vs naive forced alignment, articulatory vs plain weight transplants, controlled 3k-step ablations, 10k-step flagship run, independent `BanglaASR` evaluation, and ONNX export):

```bash
PYTHONPATH=. python scripts/run_voice_pipeline.py
```

## 3. Shobdo Sense (~38–40 MiB INT8 ONNX Banglish / Code-Mix / Dialect / Repair)

1. Curate the split-isolated multi-task corpus (`BanglaTLit` MIT + `zmsali/bangla-dialect-normalization` Apache-2.0 + `ai4bharat/Aksharantar` CC-BY-4.0 + `<mix>` + `<fix>`):

```bash
PYTHONPATH=. python -m shobdo_sense.data_builder \
  --work-dir work/sense_raw \
  --output work/sense_data
```

2. Train the 3×4 Looped Articulatory Encoder + 8-layer `google/flan-t5-small` decoder with 3-point SWA cosine-tail soup, evaluate all 4 held-out benchmarks, and export INT8 ONNX:

```bash
PYTHONPATH=. python -m shobdo_sense.train \
  --data-dir work/sense_data \
  --output work/sense_run \
  --steps 24000 --batch-size 64 --lr 6e-4 --warmup 800
```

## 4. Verify Local Frontend Parity

```bash
python3 scripts/verify_js_parity.py
```
