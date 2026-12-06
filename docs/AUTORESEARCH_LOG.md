# Shobdo 1000x AutoResearch Experiment Log

Generated deterministically from [`autoresearch/results.tsv`](../autoresearch/results.tsv) following the fixed-budget keep/discard protocol in [`autoresearch/program.md`](../autoresearch/program.md).

## Best Active Frontier by Modality Track

| Track | Best Exp | Commit | Primary Metric | Value | ONNX MB | Secondary Summary |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| `ear` | `EXP-EAR-002` | `c0b7528` | `subakko_stream_int8_cer_pct` | **40.87** | 23.91 | fp32_full_subak=21.04%;fp32_indictts=16.51%;stream_indictts=29.62%;rtf=0.0261 |
| `read` | `EXP-READ-001` | `fb96a8c` | `printed_int8_cer_pct` | **2.56** | 6.19 | ui_cer=1.74%;syntest_cer=4.28%;vs_tess=13.45%;page_ms=141.82 |
| `sense` | `EXP-SENSE-000` | `6a9eeda` | `vashantor_cer_pct` | **10.67** | 38.68 | reg_acc=84.2%;banglatlit_cer=3.99%;rambler_zero_shot=4.95% |
| `voice` | `EXP-VOICE-000` | `6a9eeda` | `bangla_asr_per_pct` | **7.81** | 22.55 | v0.2_gan_fp32_cer=4.68%;lite_per=10.17% |

## Complete Chronological Ledger (Including Negative Results)

| Exp ID | Track | Commit | GPU | Time (s) | Primary Metric | Value | ONNX MB | Decision | Hypothesis / Finding |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | :---: | :--- |
| `EXP-VOICE-000` | `voice` | `6a9eeda` | L4 | 3600.0 | `bangla_asr_per_pct` | 7.81 | 22.55 | **BASELINE** | Shobdo Voice v0.2 GAN baseline (IndicTTS bn-IN, schema v1) |
| `EXP-SENSE-000` | `sense` | `6a9eeda` | L4 | 5400.0 | `vashantor_cer_pct` | 10.67 | 38.68 | **BASELINE** | Shobdo Sense v0.3 4-mode looped INT8 baseline |
| `EXP-READ-001` | `read` | `fb96a8c` | Tesla T4 | 1835.3 | `printed_int8_cer_pct` | 2.56 | 6.19 | **KEEP** | Wave A Shobdo Read v1.0 DBNet-Lite (IoU=0.9126) + SVTR-LCNet+SGM (0 SGM nodes in ONNX) |
| `EXP-EAR-001` | `ear` | `cfd7de6` | NVIDIA L4 | 1446.0 | `val_cer_pct` | 100.00 | 23.90 | **DISCARD** | 14-layer Post-LN FastConformer suffered CTC blank collapse at step 7000 |
| `EXP-EAR-002` | `ear` | `c0b7528` | Tesla T4 | 3230.1 | `subakko_stream_int8_cer_pct` | 40.87 | 23.91 | **KEEP** | Wave B Ear v1.0 Pre-Norm + Causal ALiBi + RMSNorm 8x stem + blank bias=-1.0 (42.24h, broke blank collapse; +19.8% stream gap diagnosed for EXP-EAR-003) |
