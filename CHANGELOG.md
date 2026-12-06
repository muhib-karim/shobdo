# Changelog

All notable changes to **Shobdo** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) with synchronized releases across `shobdo/_version.py`, `pyproject.toml`, `CITATION.cff`, ONNX metadata sidecars, and GitHub Releases.

## [Unreleased]

## [1.0.0] - 2026-12-06

### Added
- **4-Modality Clean-Room Apache-2.0 Bangla Edge-AI Platform (`Voice v2`, `Sense v2`, `Ear FC22`, `Read OCR`):**
  - **Unified Zero-Dependency Core SDK (`shobdo==1.0.0`, schema v2):** `dependencies = []`, optional extras `[onnx]`, `[ocr]`, `[serve]`, `[all]`, `[train]`, fail-closed `ModelHub` (HTTPS allowlist + atomic `.part` SHA-256 verification), `EarONNX`, `ReadONNX`, `ShobdoPipeline`, unified `shobdo` CLI, and zero-bloat OpenAI-compatible local HTTP server (`shobdo serve`, `127.0.0.1:8080`, 25 MB `413` cap).
  - **10-Stage Bangla Text Normalizer (`shobdo_norm/`) & Phonology v2.0:** Complete 1:1 Python and JavaScript parity (`shobdo_norm/` <-> `web/src/normalizer.js`), 67-symbol bilingual Schema v2, 6 general phonological rules (nasal, flap, `/æ/`, cluster assimilation, compounds, `হ্র`/`হ্ম`), and dual-target CTC alignment upgrades.
  - **Shobdo Voice v2.0, Sense v2.0, Ear (`ShobdoEar-FC22`), and Read (`DBNet-Lite` + `SVTR-LCNet`):** Safe-INT8 quantization preserving DSP/STFT ops, 10-mode Sense v2 with Loop-2 `region_head` + Matryoshka `halt_head` + Myers word-overlap streaming, streaming 22.48M SC-CTC Bangla ASR (`<=25 MB` selective INT8, 16 kHz causal log-mel Py/JS parity `<=1e-4`), and SGM-stripped Bangla OCR (`<=12 MB` INT8, `H=48` Canvas Py/JS parity `<=1e-4`).
  - **Browser Studio Pro v2 & 4-Tab Mechanistic X-Ray Lab:** 2-lane Web Workers, AudioWorklet ring-buffered TTS + mic VAD streaming, fail-closed SHA-256 OPFS/Cache Airplane-Mode PWA (`web/sw.js`), 8-axis `Shobdo-Bench v1.0` with bootstrap CIs, and 4-family `shobdo_interp/`.
  - **Governance, Anti-Leakage & Colab Ops:** Machine-enforced clean-room license registry (`data/provenance_registry.json`), global MinHash/ECAPA/pHash anti-leakage gate (`scripts/antileak_global.py`), and trap-protected 2-slot Colab fleet with CU ledger kill-switches.

## [0.3.0] - 2026-12-06

### Added
- **Native Dynamic-Batch ONNX Beam-4 Across SDK, CLI, Browser Studio & Android (`shobdo-sense-decoder-int8.onnx`, `26.94 MB`, `87.4 tok/s` 1-thread CPU):**
  - Exported `DecoderStepOnnxWrapper` with dynamic batch axis `{0: "beam"}` (`encoder=20.43 MB`, `decoder=26.94 MB`, total **`47.37 MB`**, both strictly `<30 MB`) while maintaining backward compatibility with legacy batch-1 decoders.
  - Added batched Beam-4 decoding (`beam_size=4` / `--beam-size 4` / Studio `Decode: Fast (Greedy) | Quality (Beam-4)` toggle) with `pad_id` + step-0 `eos_id` masking, cached `piece_to_id` lookups, `<mix>` source-anchored Latin bias (`+1.5`), and NFC nukta decoding across `shobdo.SenseONNX`, `shobdo-sense`, and `web/src/onnx_sense.js`.
  - **Zero-Shot `Rambler-Bangla` Dictation Sub-10% WER / Sub-3% CER (`158` unseen utterances, CPU INT8):** Cut raw `4.00%` CER / `15.98%` WER down to **`2.91%` CER / `9.66%` WER / `51.90%` Exact / `92.89` chrF++** with INT8 Beam-4 (`17.2 s`) and **`2.97%` CER / `9.83%` WER / `51.90%` Exact / `92.83` chrF++** with INT8 Greedy (`13.4 s`).
  - **Fair Quantization Fidelity Audits (`150`/task):** INT8 Greedy vs FP32 Greedy deltas stay within `-1.12%` to `+0.07%` CER (`banglatlit +0.07%`, `code_mix -0.02%`, `asr_fix +0.02%`, `vashantor -1.12%`); native INT8 Beam-4 vs FP32 Beam-4 on Vashantor scores `16.20%` vs `16.51%` CER (`-0.31%`) with `86.67%` exact Region ID parity.
- **Strict Upstream Dataset De-Leaking (`4,245` Cross-Split Leaks Scrubbed) & Split-Overlap Assertions:**
  - Added `assert_no_split_overlap` in both `shobdo_sense/data_builder.py` and `shobdo_voice/indictts.py`, scrubbed `4,245` upstream train/val/test leaks (`BanglaTLit 3,955`, `Aksharantar 239`, `Vashantor 5`, `fix_clean 46`), added deterministic `flan_t5_en_vocab.txt` caching, and removed silent network fallbacks.
  - Gentle 1,200-step polish (`lr=8e-5 -> 1e-5`, R-Drop `0.2`, `_DIALECT_REG_W=4.0`, `_DIALECT_GLOSS_W=0.8`) + 50/50 SWA soup (`soup_50_50`) on the strictly de-leaked `v0.3` corpus reached `val_nll=1.4899` (`19,200` total steps, full 12-point convergence curve in `docs/charts/sense_convergence.svg`), de-leaked test `banglatlit_bn` **`7.37%` CER / `65.93` BLEU**, `aksharantar_bn` **`14.38%` CER / `38.33%` Exact**, `asr_fix` **`1.28%` CER**, and `vashantor_dialect_bn` **`17.76%` CER / `50.11` BLEU / `84.2%` Region ID** (Barishal `99.0%` ID, Chittagong `93.0%` ID / `22.27%` CER, Mymensingh `10.60%` CER / `64.36` BLEU, Sylhet `62.0%` ID / `49.30` BLEU).
- **Shobdo Voice `v0.3` Mechanistic Diagnostics, Safe-INT8 Audit, Dual ASR & Full 10-Sample Audio Deck:**
  - **22-Point Per-Block Sublayer Lesion Sweep (`web/assets/inside_data.json` & `docs/charts/layer_lesion_sweep.svg`):** Audited all 11 blocks (4 Encoder, 2 Prosody, 5 Acoustic) for both Attention-mute and Conv+FFN-mute on 40 unseen `v0.2`-aligned sentences (`full_v02` `10.99%` PER; muting all 5 acoustic attentions `12.27%` PER [`+1.28%`] vs Acoustic 1-3 Conv+FFN control `20.22%` PER [`+9.23%`]).
  - **Safe-INT8 Voice Quantization Audit (DSP STFT/cepstrum ops preserved in FP32):** Cuts Voice Full `22.55 -> 9.84 MB` (`-56.4%`, `34.0x` 1T / `14.8x` 4T, `dPER +0.08%`) and Voice Lite `20.07 -> 9.37 MB` (`-53.3%`, `44.3x` 1T / `20.6x` 4T, `dPER +0.04%`); FP32 browser models remain default (`34.7x` Full / `45.3x` Lite 1T CPU RTF) for zero-compromise acoustic quality.
  - **10x10 Bengali Hard-Contrast Phoneme Confusion Matrix (`140` unseen sentences):** Verifies high recall on `s` (`100.0%`), `a` (`99.6%`), `r` (`99.4%`), `t` (`98.7%`), `S` (`98.5%`), `d` (`98.3%`), `w` (`95.7%`), and documents primary residual confusions (`a~ -> a` `16` subs, `R -> r` `14` subs).
  - **Dual ASR (`openai/whisper-large-v3-turbo`, 40 unseen) & 10 Showcase WAVs:** Pruned Lite achieved **`39.35%` PER / `49.92%` CER** vs Full `44.08%` PER and Human `54.47%` PER; shipped all 10 Studio showcase WAVs including Lite `08`/`09` and `10_conjuncts_female.wav`.

### Fixed
- **Silent `unittest` Discovery Bug (`tests/test_unittest_bridge.py`):** Added `load_tests` bridge so `python3 -m unittest discover -s tests -v` discovers and executes all `51` tests across all 7 test modules instead of exiting with `Ran 0 tests`.
- **Checkpoint Resume & Phonology Trace:** Added `SenseConfig.from_dict` (`shobdo_sense/model.py`), fixed missing hasanta trace label (`হ\u09cd${cons[1]} -> /nnʰ/`) in `web/src/phonology.js`, and deduplicated `scripts/eval_sense_rambler.py` to invoke `shobdo.SenseONNX`.
- **Cache & SemVer Sync:** Bumped browser Cache API namespace to `shobdo-models-v4` (clearing `v1`/`v2`/`v3` on reset) and synchronized SemVer to `0.3.0`.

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

[Unreleased]: https://github.com/muhib-karim/shobdo/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/muhib-karim/shobdo/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/muhib-karim/shobdo/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/muhib-karim/shobdo/releases/tag/v0.1.0
