# Shobdo Offline Banglish IME (Chrome MV3 Extension, v1.0.0)

Zero-cloud Chrome Manifest V3 extension for instant Banglish (`<bn>`), code-mix (`<mix>`), and guarded repair (`<fix>`) typing across any input or textarea via `Alt+Shift+B`.

## Security & MV3 CSP Compliance

- **Manifest V3** (`manifest_version: 3`), **zero `host_permissions`**, and **zero cloud calls**.
- **Strict CSP compliance**: zero `innerHTML`, `outerHTML`, `eval`, `new Function`, or inline `on*=` event handlers across all HTML and JS assets (`popup.js` uses `textContent` and `addEventListener` exclusively).
- **Stage-1 Unicode & Repair Safety**: strips invisible bidi/ZWSP/BOM controls (`\ufeff`, `\u200b`, `\u200e-\u200f`, `\u202a-\u202e`, `\u2066-\u2069`) while preserving Bengali rya-phala (`র‍্য`), recomposes Bengali nuktas (`ড+়->ড়`, `ঢ+়->ঢ়`, `য+়->য়`), and applies fail-safe `CalibratedRepairGuard` checks in `<fix>` mode.

## Local Server Integration (`shobdo serve`)

Start the local loopback server (`127.0.0.1:8080`, zero external traffic):

```bash
shobdo serve --host 127.0.0.1 --port 8080
```

| Local Endpoint | Purpose in `shobdo-ime` |
| :--- | :--- |
| `GET http://127.0.0.1:8080/v1/health` | Verifies daemon version, loopback-only status, uptime, loaded modalities, and available on-disk ONNX artifacts |
| `GET http://127.0.0.1:8080/v1/models` | Enumerates shipped v1.0.0 modalities (`shobdo-voice`, `shobdo-sense`, `shobdo-ear`, `shobdo-read`) and verified SHA-256 artifacts |
| `POST http://127.0.0.1:8080/v1/sense` | Runs Shobdo Sense v2 (10 modes: `<mix>`, `<bn>`, `<fix>`, `<dialect>`, `<roman>`, `<norm>`, `<g2p>`, `<en>`, `<register>`, `<punct>`) |

## Shobdo v1.0.0 Ecosystem Parity

- **Shobdo Sense v2.0**: split-INT8 (`21.16 MB` encoder + `26.97 MB` decoder, `< 30 MB`/file), 10 unified modes.
- **Shobdo Ear v1.3 (`EXP-EAR-007`)**: `23.31 MB` INT8 streaming ASR, **`10.90%` BD** (`SUBAK.KO`) / **`9.49%` IN** (`IndicTTS`), **`9.33 ms/chunk`** (`0.0296` RTF, 1T CPU), optional `shobdo-ear-lm-v1.json` (`259.3 KB` N-best WER rescorer).
- **Shobdo Read v2.1 (`EXP-READ-004`)**: `6.19 MB` INT8 OCR, **`2.02%` Print** / **`7.33%` Wild Cam**, **`154.6 ms/page`** (1T CPU).
- **CalibratedRepairGuard (`EXP-CHAIN-001`)**: `tau = 0.60`, `rho = 0.08` cascade protection for `Ear -> Sense` and `Read -> Sense`.

## Load Unpacked in Chrome

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select `extensions/shobdo-ime/`.
3. Open the extension popup to pick a Sense v2 mode and verify `/v1/health`.
4. Focus any input/textarea and press `Alt+Shift+B`.
