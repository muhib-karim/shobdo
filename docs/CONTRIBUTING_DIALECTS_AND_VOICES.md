# Contributing New Regional Bangla Dialects & Open Voices to Shobdo

Thank you for helping expand clean-room **Apache-2.0** Bangla Edge-AI! Every new dialect, speaker voice, or benchmark dataset must pass four machine-enforced gates before merging:

## 1. Strict License Hygiene (Clean-Room Apache-2.0)
- **Allowed upstream licenses only:** `Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, and `OFL-1.1` (fonts).
- **Strictly rejected:** `CC-BY-SA`, `CC-BY-NC`, `GPL/AGPL`, YouTube-scraped corpora, and unverified proprietary outputs.
- Register every source in `data/provenance_registry.json` and pass `python3 scripts/verify_provenance.py`.

## 2. Speaker Consent & Privacy (Voices / Speech)
- Include signed/documented speaker release under `CC-BY-4.0` or `CC0-1.0`.
- Minimum recommended clean studio speech: `>= 30 minutes` at `24 kHz` mono WAV/FLAC for a new Voice v2 speaker LoRA/FiLM head.

## 3. Zero Benchmark Leakage
- Run `scripts/antileak_global.py` against `eval/frozen_blocklist.json` (`0` exact hash, MinHash-64, or speaker overlaps allowed).

## 4. Edge Artifact Caps & Parity
- Every ONNX file must stay strictly `< 30,000,000` bytes (`< 30 MB`) with SHA-256 checksums and matching `frontend_fingerprint`.
- Submit your Shobdo-Bench v1.0 JSON via `python3 scripts/validate_bench_submission.py <file.json>`.
