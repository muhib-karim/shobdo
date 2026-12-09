# Shobdo Offline Bangla Accessibility Reader (Chrome MV3 Extension, v1.0.0)

Zero-cloud Chrome Manifest V3 Side Panel extension that extracts Bangla webpage paragraphs/selections with Stage-1 Unicode sanitization and synthesizes 24 kHz Voice v2.0 speech or scans Bangla images via Read v2.1 OCR + `CalibratedRepairGuard` locally.

## Security & MV3 CSP Compliance

- **Manifest V3** (`manifest_version: 3`), **zero `host_permissions`**, and **zero cloud calls**.
- **Strict CSP compliance**: zero `innerHTML`, `outerHTML`, `eval`, `new Function`, or inline `on*=` event handlers across all HTML and JS assets (`sidepanel.js` uses `textContent` and `addEventListener` exclusively).
- **Fail-closed image safety**: enforces the `10 MB` (`10,000,000` B) byte cap before reading any local image file for OCR.
- **Stage-1 Unicode hygiene**: `reader_content.js` strips bidi/ZWSP/BOM controls while preserving Bengali rya-phala (`র‍্য`) and recomposing Bengali nuktas (`ড+়->ড়`, `ঢ+়->ঢ়`, `য+়->য়`).

## Local Server Integration (`shobdo serve`)

Start the local loopback server (`127.0.0.1:8080`, zero external traffic):

```bash
shobdo serve --host 127.0.0.1 --port 8080
```

| Local Endpoint | Purpose in `shobdo-a11y` |
| :--- | :--- |
| `GET http://127.0.0.1:8080/v1/health` | Verifies local daemon version, loopback-only guard, loaded modalities, and on-disk ONNX artifact count |
| `GET http://127.0.0.1:8080/v1/models` | Lists available v1.0.0 modalities (`shobdo-voice`, `shobdo-sense`, `shobdo-ear`, `shobdo-read`) and SHA-256 artifacts |
| `POST http://127.0.0.1:8080/v1/audio/speech` | Synthesizes 24 kHz Bangla WAV audio via Shobdo Voice v2.0 (`bd_female`, `bd_male`, `in_female`, `in_male`) |
| `POST http://127.0.0.1:8080/v1/pipeline/ocr-to-speech` | Chains Shobdo Read v2.1 OCR -> `CalibratedRepairGuard` -> Sense `<fix>` -> Voice v2.0 locally |

## Shobdo v1.0.0 Modality Metrics

- **Shobdo Read v2.1 (`EXP-READ-004`)**: `6.19 MB` INT8 (`1.51 MB` DBNet-Lite + `4.69 MB` SVTR-LCNet, `0` ConvInteger, `0` SGM nodes), **`2.02%` Print** / **`7.33%` Wild Cam** / `1.75%` UI / `19.89%` `BN-HTRd` CER, **`154.6 ms/page`** (1T CPU).
- **Shobdo Ear v1.3 (`EXP-EAR-007`)**: `23.31 MB` INT8 streaming ASR, **`10.90%` BD** (`SUBAK.KO`) / **`9.49%` IN** (`IndicTTS`), **`9.33 ms/chunk`** (`0.0296` RTF, 1T CPU), optional `shobdo-ear-lm-v1.json` (`259.3 KB` N-best WER rescorer).
- **Shobdo Voice v2.0**: `9.13 MB` Lite / `9.95 MB` Pro INT8, 24 kHz 4-speaker TTS (`bn-BD` + `bn-IN`), Phonology v2.0.
- **CalibratedRepairGuard (`EXP-CHAIN-001`)**: `tau = 0.60`, `rho = 0.08` selective cascade guard blocking repetition loops, tag/script leaks, deleted Latin tokens, and malformed Bengali NFC.

## Load Unpacked in Chrome

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select `extensions/shobdo-a11y/`.
3. Open the Side Panel on any Bangla webpage, pick a Voice v2.0 speaker, and click **Read Selection Aloud** or upload a Bangla image for offline OCR-to-speech.
