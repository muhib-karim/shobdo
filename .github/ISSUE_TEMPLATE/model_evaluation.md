---
name: Model evaluation / linguistic error report
about: Report a Bengali pronunciation error, Banglish/dialect/repair mistake, or share independent evaluation results
title: "[eval] "
labels: evaluation
assignees: ""
---

## Model & Mode
- **Model:** (e.g., `shobdo-voice-v0.1.onnx` Full, `shobdo-voice-lite`, `shobdo-sense` v0.1.0 INT8)
- **Task / Voice:** (`female` / `male` or `<bn>` / `<mix>` / `<dialect>` / `<fix>`)
- **Runtime:** (`web/` WASM, `shobdo` Python SDK CPU, Android `onnxruntime-android`, or PyTorch)

## Input & Observed Output
- **Input text:**
- **Model output (text or phoneme trace from `shobdo-phonology`):**
- **Expected Standard Bengali / pronunciation:**

## Linguistic Category (check all that apply)
- [ ] Schwa deletion (`অ-লোপ`) or unexpected final/medial `/o/` vs `/ɔ/`
- [ ] Vowel harmony (`স্বরসঙ্গতি`) or `এ -> অ্যা` lowering
- [ ] Conjunct / phala assimilation (`ক্ষ`, `জ্ঞ`, `য/ব/ম-ফলা`, `হ্ম`, `হ্য`)
- [ ] Retroflex / nasal minimal pair (`ড়/র`, `ট/ত`, `ড/দ`, `ঁ`)
- [ ] Code-mix English preservation (`<mix>`)
- [ ] Regional dialect ID or normalization (`<dialect>`)
- [ ] Over-correction or missed error in `<fix>`
- [ ] Acoustic artifact (buzz, pitch glitch, duration error)

## Quantitative Telemetry (optional, for benchmark submissions)
If submitting an evaluation run, please attach exact commands, dataset license (must be clean-room compatible if proposed for training), sample size `n`, and raw JSON metrics.
