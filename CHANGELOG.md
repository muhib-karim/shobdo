# Changelog

All notable changes to **Shobdo** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) with synchronized releases across `shobdo/_version.py`, `pyproject.toml`, `CITATION.cff`, ONNX metadata sidecars, and GitHub Releases.

## [Unreleased]

## [0.2.0] - 2026-12-05

### Added
- **Shobdo Sense v0.2 (`5x4` Looped Encoder, `45.23M` params, `47.28 MB` split `<30 MB`/file INT8 ONNX, `70.8 tok/s` 1-thread CPU):**
  - Scaled from `3x4` (`37.36M`) to `5x4` (`20` effective layers, `enc_d_ff=2048`) with R-Drop symmetric KL regularization (`alpha=0.4`), dialect segment token loss weighting (`[Region]=3.0`, `std_bn=2.0`, `gloss=0.5`), per-region Vashantor upsampling, and 50/50 SWA weight soup (`val_nll 1.4887 -> 1.4667`).
  - **Vashantor 5-Region Dialect Breakthrough:** Slashed held-out BN dialect CER **`22.04% -> 17.13%`** (`+5.94` BLEU to **`50.47`**, Region ID `84.0%`), slashing Chittagong **`29.41% -> 22.58%`**, Noakhali **`26.01% -> 19.52%`**, Sylhet **`22.10% -> 17.23%`** (matching 247M BanglaT5 `17.2%`), and Barishal **`18.31% -> 15.04%` / `24.32%` WER / `54.76` BLEU** (beating 247M BanglaT5 on WER & BLEU at `5.5x` fewer parameters). Banglish dialect CER dropped **`22.64% -> 17.62%`**.
  - **Zero-Shot `Rambler-Bangla` Dictation Breakthrough (`158` unseen utterances, INT8 ONNX):** Cut CER **`7.27% -> 3.25%`** (strictly beating raw `4.00%` input), WER **`13.76% -> 10.51%`** (down from `15.98%` raw), Exact Match **`43.04% -> 51.27%`**, and chrF++ **`86.29 -> 92.03`**.
  - **Zero-Retrain Batched Beam-4 + `<mix>` Source-Anchored Latin Logit Bias (`+1.5`) & NFC Nukta Decoding:** Lifted held-out `<mix>` English preservation **`84.83% -> 91.60%`** while cutting `<mix>` CER **`6.90% -> 5.86%`** and `<fix>` CER **`1.93% -> 1.44%`**. Ported `<mix>` bias + composed NFC nukta decoding (and fixed `id==3` `[Barishal]` drop) across `shobdo.SenseONNX` and `web/src/onnx_sense.js` with 100% Python <-> JS parity.
- **Shobdo Voice v0.2 Full (24.6k GAN SWA, `22.55 MB`, `36.1x` RTF) & Pruned Lite SE-FiLM (`shobdo-voice-lite-v0.1.onnx`, `3.94M` params, `20.07 MB`, `45.1x` 1-thread CPU RTF):**
  - Added 11 general Standard Colloquial Bengali phonological rules (`shobdo_voice/text.py` & `web/src/phonology.js`, zero lexical additions, frozen `46`-symbol inventory, 100% Py <-> JS parity) expanding IndicTTS CTC alignment yield **`62.1% -> 71.5%`** train (`8,270 / 11,562`, `+1,094` clean clips), **`64.4% -> 74.4%`** val, and **`62.8% -> 71.9%`** unseen test (`3.10x` over naive).
  - Upgraded pruned `Config(acoustic_attention=False)` acoustic blocks (`shobdo_voice/model.py`) with zero-init parallel dilated depthwise convolutions `(2,4,8,4,2)` and O(T) masked utterance-global SE FiLM context (`3,936,571` params). Warm-pruned from 24.6k Full GAN SWA and trained 6k steps on the expanded `71.5%` corpus, Lite v0.2 achieved **`45.1x` real-time**, **`7.81%` BanglaASR PER / `10.95%` CER** (beating human `8.60%` PER), and beat Full `4.53M` on all 5 objective acoustics (`MCD 33.153 vs 33.537 dB`, `MR-STFT 2.790 vs 2.816`, `Mel L1 1.600 vs 1.608`, `Dur MAE 8.81% vs 9.06%`, `F0 0.907 vs 0.938 st`).
- **Unified Python SDK, CLI, Model Cards, Interactive Notebooks & 4-Page Web App:**
  - Added `shobdo/` SDK (`Phonology`, `VoiceONNX`, `SenseONNX`, `write_pcm16_wav`) + CLIs (`shobdo-phonology`, `shobdo-voice`, `shobdo-sense`), 4-page GitHub Pages Studio (`index.html`, `inside.html`, `benchmarks.html`, `docs.html`) with live Full-to-Lite voice switching, `docs/MODEL_CARD_{VOICE,SENSE}.md`, Colab quickstart & interpretability notebooks (`notebooks/`), 7 deterministic SVG charts, and repo governance files.

### Changed
- Slimmed codebase by `-5,885` net lines while expanding CI coverage to `42` automated tests + extended Python <-> JS parity (8 voice sentences, 5 sense probes, 3 `<mix>` bias probes, NFC decode).
- Bumped browser Cache API namespace from `shobdo-models-v2` to `shobdo-models-v3` and synchronized package SemVer to `0.2.0` (`shobdo/_version.py`, `CITATION.cff`, `pyproject.toml`).
- Fixed `shobdo_voice/transplant.py --no-acoustic-attention` to allow zero-initialized Lite `depthwise_wide` and `se` submodules.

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

[Unreleased]: https://github.com/muhib-karim/shobdo/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/muhib-karim/shobdo/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/muhib-karim/shobdo/releases/tag/v0.1.0
