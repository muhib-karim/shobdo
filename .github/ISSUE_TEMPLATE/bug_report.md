---
name: Bug report
about: Report a bug in Shobdo Voice, Shobdo Sense, phonology rules, Python SDK, or the browser Studio
title: "[bug] "
labels: bug
assignees: ""
---

## Summary
A clear and concise description of what broke or behaved unexpectedly.

## Component
- [ ] Bengali phonology (`shobdo_voice/text.py` / `web/src/phonology.js`)
- [ ] Shobdo Voice ONNX / TTS (`shobdo_voice/` / `VoiceONNX`)
- [ ] Shobdo Sense ONNX / Frontend (`shobdo_sense/` / `SenseONNX`)
- [ ] Unified Python SDK / CLI (`shobdo/`)
- [ ] Browser Studio / Inside Lab / Benchmarks (`web/`)
- [ ] Training / Evaluation / Packaging scripts (`scripts/`)

## Reproduction Steps
1. Command, code snippet, or browser URL:
2. Exact input text (please include raw Bengali/Banglish Unicode if applicable):
3. Expected output:
4. Actual output / stack trace:

## Environment
- **OS:** (e.g., Ubuntu 24.04, macOS 15, Windows 11, Android 14)
- **Python / Node / Browser version:** (e.g., Python 3.12, Chrome 131)
- **Shobdo version or commit SHA:** (output of `python3 -c "import shobdo; print(shobdo.__version__)"`)
- **ONNX Runtime version (if applicable):**

## Parity / Verification Check
- [ ] Confirmed whether `python3 scripts/verify_js_parity.py` passes or fails
- [ ] Verified ONNX artifact SHA-256 checksums (if model inference bug)
