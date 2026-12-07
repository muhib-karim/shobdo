# Shobdo 1000x AutoResearch Experiment Log

Generated deterministically from [`autoresearch/results.tsv`](../autoresearch/results.tsv) following the fixed-budget keep/discard protocol in [`autoresearch/program.md`](../autoresearch/program.md).

## Best Active Frontier by Modality Track

| Track | Best Exp | Commit | Primary Metric | Value | ONNX MB | Secondary Summary |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| `ear` | `EXP-EAR-004` | `1cc0ac9` | `subakko_stream_int8_cer_pct` | **16.59** | 23.31 | greedy=17.25%;indictts_beam8=12.44%;fleurs_beam8=46.14%;parity=1.72e-5;train=74.52h;rtf=0.0267;8.44ms/chunk |
| `read` | `EXP-READ-003` | `6e27dce` | `printed_int8_cer_pct` | **2.14** | 6.19 | ui_cer=1.70%;syntest_cer=3.67%;bn_htrd_int8=19.27%_vs_tess_73.15%;int8_delta=0.00%;page_ms=164.41 |
| `sense` | `EXP-SENSE-000` | `6a9eeda` | `vashantor_cer_pct` | **10.67** | 38.68 | reg_acc=84.2%;banglatlit_cer=3.99%;rambler_zero_shot=4.95% |
| `voice` | `EXP-VOICE-001b` | `99bc5e9` | `bangla_asr_per_pct` | **5.00** | 9.95 | pro_bd=4.92%;pro_in=5.13%;lite_overall=6.02%;lite_bd=6.12%;human_ref=10.54%(bd=12.84%);lite_42x_rt;pro_28x_rt |

## Complete Chronological Ledger (Including Negative Results)

| Exp ID | Track | Commit | GPU | Time (s) | Primary Metric | Value | ONNX MB | Decision | Hypothesis / Finding |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | :---: | :--- |
| `EXP-VOICE-000` | `voice` | `6a9eeda` | L4 | 3600.0 | `bangla_asr_per_pct` | 7.81 | 22.55 | **BASELINE** | Shobdo Voice v0.2 GAN baseline (IndicTTS bn-IN, schema v1) |
| `EXP-SENSE-000` | `sense` | `6a9eeda` | L4 | 5400.0 | `vashantor_cer_pct` | 10.67 | 38.68 | **BASELINE** | Shobdo Sense v0.3 4-mode looped INT8 baseline |
| `EXP-READ-001` | `read` | `fb96a8c` | Tesla T4 | 1835.3 | `printed_int8_cer_pct` | 2.56 | 6.19 | **KEEP** | Wave A Shobdo Read v1.0 DBNet-Lite (IoU=0.9126) + SVTR-LCNet+SGM (0 SGM nodes in ONNX) |
| `EXP-EAR-001` | `ear` | `cfd7de6` | NVIDIA L4 | 1446.0 | `val_cer_pct` | 100.00 | 23.90 | **DISCARD** | 14-layer Post-LN FastConformer suffered CTC blank collapse at step 7000 |
| `EXP-EAR-002` | `ear` | `c0b7528` | Tesla T4 | 3230.1 | `subakko_stream_int8_cer_pct` | 40.87 | 23.91 | **KEEP** | Wave B Ear v1.0 Pre-Norm + Causal ALiBi + RMSNorm 8x stem + blank bias=-1.0 (42.24h, broke blank collapse; +19.8% stream gap diagnosed for EXP-EAR-003) |
| `EXP-VOICE-001` | `voice` | `f3ff610` | NVIDIA L4 | 10091.5 | `bn_in_pro_per_pct` | 7.81 | 9.95 | **KEEP** | Wave A multi-locale Voice v2.0 (Lite 9.13MB + Pro-A SF+ 9.95MB, 18.69h 4 speakers, +2.92% phonology lift; fixed BanglaASR max_new_tokens=160 truncation for untruncated Wave C re-eval) |
| `EXP-READ-002` | `read` | `f3ff610` | Tesla T4 | 2000.6 | `printed_int8_cer_pct` | 2.80 | 7.01 | **DISCARD** | 3-GlobalBlock + learned-query GTC/SGM + 3209 real BN-HTRd handwritten lines beat Tesseract by -11.63pp on real handwriting (61.52% vs 73.15%) but regressed printed primary metric (2.56%->2.80%) under 6.5k-step budget; keep 6.19MB EXP-READ-001 frontier |
| `EXP-VOICE-001b` | `voice` | `99bc5e9` | Tesla T4 | 876.7 | `bangla_asr_per_pct` | 5.00 | 9.95 | **KEEP** | Untruncated (max_new_tokens=440, N=160) Dual-ASR audit of trained Voice v2.0 Safe-INT8 models confirms Pro-A (5.00% PER, bd_female 3.17%) and Lite (6.02% PER) beat human studio speech (10.54%) across all 4 bn-IN & bn-BD voices |
| `EXP-SENSE-001` | `sense` | `a74239a` | Tesla T4 | 12726.9 | `vashantor_cer_pct` | 18.17 | 48.13 | **KEEP** | Wave B 10-mode Sense v2.0 (612k rows, 0 leakage, 48.13MB Pure-INT8, 90.2 tok/s, 86.0% region acc record, 2.32% <punct>); T4 6k-step R-Drop budget leaves CER headroom for EXP-SENSE-002 |
| `EXP-EAR-004` | `ear` | `1cc0ac9` | Tesla T4 | 5314.5 | `subakko_stream_int8_cer_pct` | 16.59 | 23.31 | **KEEP** | 74.52h scale (SUBAK.KO+IndicTTS+Ben-10, 0 leakage) + 3-stage causal stem caches + cache_len mask + SpeedPerturb/SNR/EMA + 1:1 Py/JS Beam-8 cut SUBAK streaming CER by -24.28pp (40.87%->16.59%) and IndicTTS by -17.18pp (29.62%->12.44%) while shrinking ONNX to 23.31MB |
| `EXP-READ-003` | `read` | `6e27dce` | Tesla T4 | 2621.0 | `printed_int8_cer_pct` | 2.14 | 6.19 | **KEEP** | Lean num_global=2 (6.19MB, 0 SGM, 0 ConvInteger) + exact-valley-match BN-HTRd filter (3208 aligned lines, 598 noisy pages rejected) + 11k-step 2-stage curriculum & Tail SWA beat frontier on all 4 splits (Printed 2.56%->2.14%, UI 1.70%, SynTest 3.67%, BN-HTRd 19.27%) |
| `EXP-VOICE-002` | `voice` | `80182a8` | Tesla T4 | 9577.6 | `bangla_asr_per_pct` | 5.04 | 9.95 | **DISCARD** | Pure single-speaker SUBAK.KO (d9/d1, f0_iqr~1.0st, 0 leakage) + decoupled GAN + boosted nasal/flap/margin + Tail SWA improved bn-IN (5.87%->5.49% Lite, 5.13%->5.07% Pro) and reached 5.04% Pro Safe-INT8 in 5.6k T4 steps, but missed 5.00% L4 frontier (smaller 218/227 bn-BD pool + 5 Whisper-turbo repl chars); preserve EXP-VOICE-001b frontier |
| `EXP-SENSE-003` | `sense` | `09c8db7` | Tesla T4 | 14070.9 | `vashantor_cer_pct` | 21.67 | 48.13 | **DISCARD** | Deep 150m T4 cold-start (6517 S1 rdrop=0 + 1761 S2 rdrop=0.25 polish, 629.8k rows, 0 leakage, 8980 real EarONNX <fix> pairs) slashed <register> CER by -52.95pp (64.29%->11.34%) and improved BanglaTLit Beam-4 (15.10%->14.68%), but heavy synthetic polish upsampling regressed Vashantor CER (18.17%->21.67%); preserve EXP-SENSE-001 frontier |
| `EXP-VOICE-003` | `voice` | `12fa1f3` | Tesla T4 | 9738.1 | `bangla_asr_per_pct` | 6.95 | 9.95 | **DISCARD** | Multi-studio bn-BD expansion (bd_female 959 clips d9+d12+c4+d3 + pure bd_male d1 289 clips, 0 leakage, Tail SWA) cut Lite FP32 PER to 5.76% (-0.34pp vs EXP-VOICE-002; 4.98% Lite Safe-INT8; bd_male 3.85%), but 4-speaker female cluster diluted Pro-A Safe-INT8 under 5.6k T4 steps (6.95% vs 5.00% L4 frontier) and triggered lite_delta_per (+0.29) & 7 repl chars; preserve EXP-VOICE-001b frontier |
