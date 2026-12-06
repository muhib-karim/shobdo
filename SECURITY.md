# Security Policy

## 1. Offline-First Privacy & Threat Model

**Shobdo (শব্দ)** is designed around an offline-first, zero-backend architecture:

- **Zero Server Telemetry:** The browser Studio (`web/`), Python SDK (`shobdo/`), and Android bundles (`dist/`) run inference 100% locally via ONNX Runtime (`onnxruntime-web` WASM or `onnxruntime` CPU/NNAPI). No user text, audio waveforms, keystrokes, or API keys are transmitted to any Shobdo server.
- **Same-Origin Static Delivery:** Browser model binaries are fetched exclusively from the site's own origin (GitHub Pages) and cached locally via the Browser Cache API (`shobdo-models-v4`). No external CDN model downloads or third-party analytics scripts are executed.
- **Primary Security Boundaries:**
  1. **Artifact Supply-Chain Integrity:** Preventing tampered or corrupted `.onnx`, `.json`, or release bundle files from being loaded by browsers, Python scripts, or Android apps (such as `Rambler-Bangla`).
  2. **Untrusted Input Handling:** Ensuring malformed Unicode, extremely long strings, or corrupted audio/manifest inputs fail safely without unbounded memory allocation (`max_tokens=512`, `max_frames=3000`, `max_src_len=256`, `max_tgt_len=256`).
  3. **Safe Serialization:** All PyTorch checkpoint loading in repository scripts enforces `weights_only=True` to avoid arbitrary pickle code execution during training and evaluation.

## 2. Verifying ONNX Model Integrity (SHA-256)

Before deploying Shobdo models into production Python services, browsers, or Android applications, always verify cryptographic SHA-256 digests against the release manifest (`dist/v0.3.0/SHA256SUMS.txt` and `dist/v0.3.0/rambler_manifest.json`) or the tables below.

### Verified `v0.3.0` SHA-256 Checksums

| File | Bytes | SHA-256 Digest |
| :--- | ---: | :--- |
| `web/models/shobdo-voice-v0.1.onnx` | `22,549,382` | `9c2fa63905a434b3a9507edfd9118d153f1824a89929054fc4cfd3a57121ef78` |
| `web/models/shobdo-voice-v0.1.json` | `922` | `267117ac698b9079b28db862d7288a72b040d622561737cc1a5702ad401b0fc2` |
| `web/models/shobdo-voice-lite-v0.1.onnx` | `20,070,891` | `2678eba9a9b001fab2e5426828b83cdac9075a0b96c228f25984b54f18b12425` |
| `web/models/shobdo-voice-lite-v0.1.json` | `921` | `0de57a28e31c942d3b5643a4e4c691aa6b4dbfd94404648754816ec8cb5abbff` |
| `web/models/shobdo-sense-encoder-int8.onnx` | `20,430,574` | `925845597ce957fc624a1c3a87f6e5a7d69f2dc84431c9809a8a43c0d76640ab` |
| `web/models/shobdo-sense-decoder-int8.onnx` | `26,942,646` | `ea90edc59ebff74d902d318832247bb5cf325338cf0c5b959cc44be7e0b1470f` |
| `web/models/shobdo-sense-tokenizer.json` | `310,395` | `4a638f3efcc81f64f19142d0c263c4cdb9a0559fb2d0517076185af0bdc08d08` |
| `web/models/shobdo-sense-meta.json` | `4,311` | `d88e6af33baa4ff037ffcbb6971f75eacb63a2ee247fb194a32e8d4e0e1d5056` |

### Verified `v0.2.0` SHA-256 Checksums

| File | Bytes | SHA-256 Digest |
| :--- | ---: | :--- |
| `web/models/shobdo-voice-v0.1.onnx` | `22,549,382` | `9c2fa63905a434b3a9507edfd9118d153f1824a89929054fc4cfd3a57121ef78` |
| `web/models/shobdo-voice-v0.1.json` | `922` | `267117ac698b9079b28db862d7288a72b040d622561737cc1a5702ad401b0fc2` |
| `web/models/shobdo-voice-lite-v0.1.onnx` | `20,070,891` | `2678eba9a9b001fab2e5426828b83cdac9075a0b96c228f25984b54f18b12425` |
| `web/models/shobdo-voice-lite-v0.1.json` | `921` | `0de57a28e31c942d3b5643a4e4c691aa6b4dbfd94404648754816ec8cb5abbff` |
| `web/models/shobdo-sense-encoder-int8.onnx` | `20,430,598` | `0f2408616766e6d03c5a8eed565587b2937e9cabd4986fb3e34d356de346aeef` |
| `web/models/shobdo-sense-decoder-int8.onnx` | `26,849,575` | `3d0febc3883c6079444f8128199f0cf0341b5d547677cd442fdee772071b9b81` |
| `web/models/shobdo-sense-tokenizer.json` | `310,395` | `4a638f3efcc81f64f19142d0c263c4cdb9a0559fb2d0517076185af0bdc08d08` |
| `web/models/shobdo-sense-meta.json` | `4,311` | `3306fd3e3d9f0044f0a65ef8735823b167e384b824ff39c5d673d588653b1a7a` |

### Verified `v0.1.0` SHA-256 Checksums

| File | Bytes | SHA-256 Digest |
| :--- | ---: | :--- |
| `web/models/shobdo-voice-v0.1.onnx` | `22,549,311` | `9c9c99a3243507ea41f1703282e4e087b6b950c6419c57966f04214c7fcffb27` |
| `web/models/shobdo-voice-v0.1.json` | `922` | `395319aacc5c1a72beee5857f411808344ea49ccba7b11aff681c4d9f45d6d88` |
| `web/models/shobdo-sense-encoder-int8.onnx` | `12,157,915` | `fb8dfe22f6c49b05be17838a164c834fd97fd380f0908a15daf767d831579fee` |
| `web/models/shobdo-sense-decoder-int8.onnx` | `26,851,206` | `e788fe75ea2b56e652f812cbb5758d9a25b883063f7de13b9c794cea329df709` |
| `web/models/shobdo-sense-tokenizer.json` | `310,200` | `393aaa5a819e1ac62642bea372ec1336e84d6791782fa59b331c434e93e0d893` |
| `web/models/shobdo-sense-meta.json` | `4,316` | `4ab47fdea2fb9223f4bba40c61e735cea015c69829581c5f19c0a0dcf4e0cd83` |

### Local Verification Commands

```bash
# Verify Android / Edge Shobdo Sense + Voice bundle (fail-closed)
(cd dist/v0.3.0 && sha256sum -c SHA256SUMS.txt)

# Verify all committed browser models in web/models/
sha256sum web/models/shobdo-voice-v0.1.onnx web/models/shobdo-voice-v0.1.json \
  web/models/shobdo-voice-lite-v0.1.onnx web/models/shobdo-voice-lite-v0.1.json \
  web/models/shobdo-sense-encoder-int8.onnx web/models/shobdo-sense-decoder-int8.onnx \
  web/models/shobdo-sense-tokenizer.json web/models/shobdo-sense-meta.json
```

When packaging new releases for Android or edge clients, always use `scripts/export_rambler_bundle.py`, which regenerates `SHA256SUMS.txt` and `rambler_manifest.json` with exact byte counts, SHA-256 hashes, and `frontend_fingerprint`. Downstream clients should fail closed if any hash or `frontend_fingerprint` mismatches.

## 3. Supported Versions

| Version | Supported |
| :--- | :---: |
| `main` (`0.3.0`) | Yes |
| `0.2.x` / `0.1.x` | Security & integrity fixes |

## 4. Reporting a Vulnerability

If you discover a security vulnerability (for example: XSS in `web/`, unsafe deserialization, supply-chain hash mismatch, or denial-of-service in input parsers/ONNX wrappers), please report it responsibly **without opening a public GitHub issue**:

1. **Preferred Channel:** Use GitHub Security Advisories ([Report a vulnerability](https://github.com/muhib-karim/shobdo/security/advisories/new)).
2. **Information to Include:**
   - Affected file(s), component (`shobdo/`, `web/`, `scripts/`, or model bundle), and version/commit hash.
   - Minimal reproduction steps or proof-of-concept payload.
   - Potential impact and any suggested remediation.
3. **Response Targets:**
   - Initial acknowledgement within **72 hours**.
   - Triage and remediation timeline within **7 days** for confirmed issues.
   - Coordinated public disclosure once a fix and updated checksums are available.
