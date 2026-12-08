# Shobdo Android SDK (`dev.shobdo`, v1.0.0)

Offline-first Apache-2.0 Kotlin SDK (`minSdk 24`, `compileSdk 35`, `onnxruntime-android:1.20.1`) delivering all 4 Shobdo Bangla modalities on-device with strict `< 30 MB` per-file ONNX budgets, fail-closed SHA-256 verification, and 1:1 parity with Python (`shobdo`), Browser ESM (`web/src/`), and TypeScript (`@shobdo/*`).

## Shipped v1.0.0 Modality Parity

| Component | Kotlin Class | v1.0.0 ONNX Budget & Verified Metrics |
| :--- | :--- | :--- |
| **Shobdo Voice v2.0** | `VoiceEngine.kt` | `9.13 MB` Lite / `9.95 MB` Pro INT8, 24 kHz 4-speaker TTS (`in_female`, `in_male`, `bd_female`, `bd_male`), Phonology v2.0 (`SCHEMA_V2_VOCAB = 67`) |
| **Shobdo Sense v2.0** | `SenseEngine.kt`, `SenseFrontend.kt` | `21.16 MB` encoder + `26.97 MB` decoder INT8 (`< 30 MB`/file), 10 unified modes (`<bn>`, `<mix>`, `<dialect>`, `<fix>`, `<roman>`, `<norm>`, `<g2p>`, `<en>`, `<register>`, `<punct>`), 197-symbol vocab |
| **Shobdo Ear v1.3** (`EXP-EAR-007`) | `EarEngine.kt` | `23.31 MB` selective-INT8 (`0` ConvInteger), Streaming Beam-8 CER **`10.90%` BD** (`SUBAK.KO`) / **`9.49%` IN** (`IndicTTS`) / `34.05%` `FLEURS-bn`, **`9.33 ms/chunk`** (`0.0296` RTF, 1T CPU); optional post-beam N-best WER rescorer `shobdo-ear-lm-v1.json` (`259.3 KB`, default `lmWeight = 0.10`, `wordBonus = 0.20`) |
| **Shobdo Read v2.1** (`EXP-READ-004`) | `ReadEngine.kt` | `6.19 MB` total INT8 (`1.51 MB` DBNet-Lite + `4.69 MB` SVTR-LCNet, `0` ConvInteger, `0` SGM nodes), INT8 CER **`2.02%` Print** / **`7.33%` Wild Cam** / `1.75%` UI / `19.89%` `BN-HTRd`, **`154.6 ms/page`** (1T CPU), fail-closed `16 MP` / `10 MB` cap |
| **10-Stage Normalizer & Phonology** | `BanglaPhonology.kt`, `BanglaNormalizer.kt` | Stage-1 bidi/ZWSP/BOM stripping (preserving Bengali rya-phala), composed-nukta idempotency (`ড+়->ড়`, `ঢ+়->ঢ়`, `য+়->য়`), `২য়`->`দ্বিতীয়` & `৩য়`->`তৃতীয়`, negative decimals/percentages/currency (`-12.5%`, `-42.5`, `-৳50`), recursive `কোটি` cardinals |
| **Cascade Repair Guard** | `CalibratedRepairGuard.kt` | `EXP-CHAIN-001` calibrated operating point (`tau = 0.60`, `rho = 0.08`) + `forOcr` (`0.92`, `0.18`) / `forAsr` (`0.85`, `0.22`); blocks repetition loops, tag/script leaks, deleted code-mixed Latin tokens, and malformed Bengali NFC (including duplicate kars and `\u09c4`) |
| **Fail-Closed Artifact Manager** | `ShobdoModelManager.kt` | HTTPS-only allowlist with per-hop redirect validation (`*.hf.co`, GitHub release assets), `< 30 MB` cap, atomic `.part` writes, and mandatory 64-hex SHA-256 verification |

## Running the Parity Contract Suite

```bash
cd android/shobdo-android
gradle test
```

The JUnit suite in `src/test/kotlin/dev/shobdo/ParityV2Test.kt` validates all 4 ONNX engine contracts, `BanglaPhonology`, `BanglaNormalizer` idempotency, `CalibratedRepairGuard`, and `ShobdoModelManager` fail-closed security invariants.
