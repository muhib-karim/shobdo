# Changelog

All notable changes to **Shobdo** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) with synchronized releases across `shobdo/_version.py`, `pyproject.toml`, `CITATION.cff`, ONNX metadata sidecars, and GitHub Releases.

## [Unreleased]

### Added
- **Unified Python SDK & CLI (`shobdo/`):** Added `Phonology`, `VoiceONNX`, `SenseONNX`, `write_pcm16_wav`, and CLI entrypoints (`shobdo-phonology`, `shobdo-voice`, `shobdo-sense`) with runnable quickstart examples in `examples/`.
- **Production 4-Page Web Application (`web/`):** Re-architected the static site into four routes (`index.html` Studio, `inside.html` X-Ray Lab, `benchmarks.html` Scaling Explorer, `docs.html` SDK/ONNX Guide) with full-to-lite Voice variant switching, live Sense-to-Voice chaining, 10-sample A/B filter deck, and Browser Cache API manager.
- **Pruned Shobdo Voice Lite Architecture (`shobdo_voice/`):** Added `Config(acoustic_attention=False)` (`--no-acoustic-attention` in `shobdo_voice.transplant`) removing all 5 acoustic self-attentions (`3.79M` params, `-16.4%` weights) based on the Acoustic Attention Paradox lesion finding.
- **Scaled Looped Sense & Advanced Evaluation (`shobdo_sense/`, `scripts/`):** Added configurable `5x4` (20 effective layers, `enc_d_ff=2048`) looped encoder, R-Drop symmetric KL consistency regularization, 5-point cosine-tail SWA, RAM pre-encoded dataset, KV-cached Beam-4 decoding, Loop-Depth `1..K` ablation, full-benchmark INT8 vs FP32 fidelity audit, objective voice acoustics (`eval_voice_acoustics.py`: DTW MCD dB, MR-STFT, Mel L1, Duration MAE, voiced F0 error), and 22-point layer-by-layer sublayer lesion sweep.
- **Expanded Telemetry Charts & Contracts:** Upgraded `scripts/generate_charts.py` to support 7 deterministic SVG charts (adding `layer_lesion_sweep.svg`, `sense_loop_ablation.svg`, and `sense_convergence.svg`), redesigned `docs/banner.svg`, and added CI enforcement for cross-file version sync and multi-page web contracts.

### Changed
- Single-sourced package versioning in `shobdo/_version.py` (PEP 621 dynamic version in `pyproject.toml`), moving development `main` to `0.2.0.dev0` until trained `v0.2.0` model artifacts are verified and tagged.
- Bumped browser Cache API namespace from `shobdo-models-v1` to `shobdo-models-v2` to prevent stale weight caching across model upgrades.

## [0.1.0] - 2026-12-05

### Added
- **Shobdo Voice (`shobdo-voice-v0.1.onnx`, 4.53M params, 22.55 MB, 36.7x 1-thread CPU RTF):** First trained Bengali 24 kHz source-filter neural TTS checkpoint (Stage 1 10k spectral + Stage 2 20k 8-critic Adversarial Waveform GAN + Bangla DSP Polish; `PER 7.51%` vs Human `8.18%` on 140 unseen IndicTTS sentences).
- **Shobdo Sense (`shobdo-sense-*-int8.onnx`, 37.36M params, 39.01 MB split `<30 MB`/file, 132.3 tok/s 1-thread CPU):** First trained unified 4-task Banglish (`<bn>`), Code-Mix BN+EN (`<mix>`), 5 Bangladeshi Regional Dialects (`<dialect>`), and ASR/Spelling Repair (`<fix>`) model (32k steps, 3-point SWA; Vashantor `44.53` BLEU, `86.6%` Banglish region ID; zero-shot `Rambler-Bangla` WER `15.98% -> 13.76%`).
- **Deterministic Bengali Phonology & 100% Python <-> JS Parity:** Schwa deletion (`অ-লোপ`), vowel harmony, conjunct phala rules, and Hayes-Lahiri prosodic weight, nearly tripling forced alignment acceptance (`22.9% -> 62.1%`).
- **Mechanistic Interpretability Suite:** 46-phoneme 2D PCA, Step-0 vs Trained articulatory L2 separation, Roy-Vetterli SVD effective ranks, Bangla DSP Polish harmonic ripple measurement, and Acoustic Attention Paradox sublayer lesion test (`+0.76%` PER muting all 5 acoustic attentions vs `+7.80%` Conv+FFN control).
- **Android / Edge Packaging (`scripts/export_rambler_bundle.py`):** SHA-256 verified release manifest and `SHA256SUMS.txt` attached to GitHub Release `v0.1.0`.

### Fixed
- **Upstream `SPRINGLab/IndicTTS_Bengali` Gender Metadata Bug (`shobdo_voice/indictts.py`):** Recovered true male/female speaker labels from `utterance_id` where all 12,852 upstream Parquet rows shipped with `gender='male'`.
- **Bengali Nukta NFKC Decomposition (`shobdo_sense/train.py`):** Switched SentencePiece to `normalization_rule_name="identity"` so `ড়/ঢ়/য়` stay composed single codepoints.
- **PyTorch 2.9 ONNX Export & Weight Tying (`shobdo_sense/model.py`, `shobdo_sense/train.py`):** Added FP32 fast-paths in `RMSNorm`/`apply_rope`, canonicalized looped `Identity` wrappers, and tied INT8 `tgt_emb` Gather to `lm_head` to cut total INT8 bundle from `86.8 MB` to `39.01 MB`.

[Unreleased]: https://github.com/muhib-karim/shobdo/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/muhib-karim/shobdo/releases/tag/v0.1.0
