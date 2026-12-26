# Shobdo WER Trend Board

Generated from `autoresearch/v3_results.tsv` by `scripts/v3/build_wer_trend.py`. Do not edit by hand.

**North-star target: < 5.0% WER** on the shared locked benchmark. The gap column is the remaining WER reduction needed.

Lower is better. Composite columns follow the training harness: flagship and ensemble use
`0.35*FLEURS + 0.35*SUBAK + 0.15*Noisy5dB + 0.15*Ben10`; mobile uses `0.50*FLEURS + 0.50*SUBAK`.
The 4-split mean below is an equal-weight sanity check across all four hard splits.

## Frontier by track

| Track | First logged | Best | Gap to <5% (pp) | Delta vs first (pp) | Relative reduction | KEEPs | Best experiment | Step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| Mobile dictation (Whisper-small full FT) | 122.00, baseline | **16.98** | +11.98 | -105.02 | 86.1% | 6 | `V5-MOB-1300H-PUSH-M7` | step_11427 |
| Flagship (Whisper-large-v3-turbo) | 94.28, baseline | **32.79** | +27.79 | -61.49 | 65.2% | 9 | `V3-ASR-ROOT-V6-M1-M2-M1` | step_2400 |
| ROVER ensemble + KenLM + GER | 36.60, first row | **26.92** | +21.92 | -9.68 | 26.4% | 4 | `V5-ENS-EVAL-04` | step_1 |
| N-best KenLM rescoring | 47.10, first row | **44.45** | +39.45 | -2.65 | 5.6% | 3 | `V5-NBEST-KENLM-ROVER-1300H` | rescore |
| Qwen3-ASR family | 46.31, first row | **34.29** | +29.29 | -12.02 | 26.0% | 8 | `V3-QWEN3-ASR-17B-01-M5-M1-M2-M1-M1-M1-M1` | step_3500 |
| W2V-BERT CTC | 56.24, first row | **39.03** | +34.03 | -17.21 | 30.6% | 4 | `V3-W2VBERT-01-M3-M12-M2` | step_2401 |
| Flagship dialect branch | 36.65, first row | **36.65** | +31.65 | +0.00 | 0.0% | 1 | `V3-ASR-003` | step_450 |
| Generative error correction | 6.77, first row | **6.77** | +1.77 | +0.00 | 0.0% | 1 | `V4-GER-QWEN06B-01` | step_3500 |

## Best observed WER by held-out split

| Split | Best WER | Experiment | Track | Step |
| :--- | ---: | :--- | :--- | :--- |
| FLEURS bn | **19.49%** | `V5-MOB-1300H-PUSH-M7` | asr_mobile | step_11427 |
| SUBAK.KO | **14.38%** | `V5-ENS-EVAL-04` | asr_ensemble | step_1 |
| Noisy 5 dB | **29.72%** | `V5-ENS-EVAL-04` | asr_ensemble | step_1 |
| Ben-10 dialect | **69.58%** | `V5-ENS-EVAL-04` | asr_ensemble | step_1 |
| CommonVoice 17 | **24.43%** | `V5-ENS-EVAL-04` | asr_ensemble | step_1 |

## Holistic 4-split leaderboard (equal weight, top 12)

| Rank | 4-split mean | FLEURS / SUBAK / Noisy / Ben10 | Track | Experiment | Step |
| ---: | ---: | :--- | :--- | :--- | :--- |
| 1 | **33.41%** | 19.97 / 14.38 / 29.72 / 69.58 | asr_ensemble | `V5-ENS-EVAL-04` | step_1 |
| 2 | **34.38%** | 19.49 / 14.47 / 32.50 / 71.06 | asr_mobile | `V5-MOB-1300H-PUSH-M7` | step_11427 |
| 3 | **34.55%** | 19.86 / 14.47 / 31.77 / 72.11 | asr_mobile | `V5-MOB-1300H-PUSH` | step_9600 |
| 4 | **36.03%** | 21.19 / 16.66 / 33.50 / 72.77 | asr_mobile | `V3-MOB-V6-02` | step_7750 |
| 5 | **36.20%** | 20.66 / 19.98 / 33.23 / 70.93 | asr_ensemble | `V4-ENS-EVAL-03` | step_1 |
| 6 | **37.89%** | 23.05 / 22.26 / 34.87 / 71.39 | asr_ensemble | `V3-ENS-EVAL-02` | step_1 |
| 7 | **39.18%** | 24.80 / 21.80 / 37.28 / 72.85 | asr_flagship | `V3-ASR-ROOT-V6-M3` | step_2000 |
| 8 | **39.21%** | 24.54 / 21.76 / 37.23 / 73.31 | asr_flagship | `V3-ASR-ROOT-V6-M1-M2-M1` | step_2400 |
| 9 | **39.38%** | 24.64 / 21.80 / 37.32 / 73.77 | asr_flagship | `V3-ASR-ROOT-V6-M1-M2` | step_1800 |
| 10 | **40.22%** | 25.33 / 22.94 / 38.14 / 74.48 | asr_flagship | `V3-ASR-ROOT-V6-M1` | step_1597 |
| 11 | **41.70%** | 22.41 / 24.99 / 41.74 / 77.65 | asr_qwen3 | `V3-QWEN3-ASR-17B-01-M5-M1-M2-M1-M1-M1` | step_2750 |
| 12 | **42.07%** | 21.40 / 25.35 / 42.24 / 79.28 | asr_qwen3 | `V3-QWEN3-ASR-17B-01-M5-M1-M2-M1-M1` | step_2500 |

## Recent improving KEEP milestones

| # | Experiment | Track | New best | Previous | Delta (pp) | Step |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | `V5-MOB-1300H-PUSH-M7` | asr_mobile | **16.98** | 17.16 | -0.18 | step_11427 |
| 2 | `V5-ENS-EVAL-04` | asr_ensemble | **26.92** | 29.85 | -2.93 | step_1 |
| 3 | `V3-QWEN3-ASR-17B-01-M5-M1-M2-M1-M1-M1-M1` | asr_qwen3 | **34.29** | 34.50 | -0.21 | step_3500 |
| 4 | `V3-QWEN3-ASR-17B-01-M5-M1-M2-M1-M1-M1` | asr_qwen3 | **34.50** | 34.59 | -0.09 | step_2750 |
| 5 | `V3-W2VBERT-01-M3-M12-M2` | asr_w2vbert | **39.03** | 41.80 | -2.77 | step_2401 |
| 6 | `V3-QWEN3-ASR-17B-01-M5-M1-M2-M1-M1` | asr_qwen3 | **34.59** | 35.58 | -0.99 | step_2500 |
| 7 | `V3-QWEN3-ASR-17B-01-M5-M1-M2-M1` | asr_qwen3 | **35.58** | 36.21 | -0.63 | step_2000 |
| 8 | `V4-GER-QWEN06B-01` | asr_ger | **6.77** | n/a | new | step_3500 |
| 9 | `V4-ENS-EVAL-03` | asr_ensemble | **29.85** | 31.80 | -1.95 | step_1 |
| 10 | `V3-QWEN3-ASR-17B-01-M5-M1-M2` | asr_qwen3 | **36.21** | 38.55 | -2.34 | step_1500 |
| 11 | `V5-NBEST-KENLM-ROVER-1300H` | asr_rescore | **44.45** | 45.23 | -0.78 | rescore |
| 12 | `V3-W2VBERT-01-M3-M12` | asr_w2vbert | **41.80** | 41.88 | -0.08 | step_1250 |
| 13 | `V5-MOB-1300H-PUSH` | asr_mobile | **17.16** | 18.93 | -1.77 | step_9600 |
| 14 | `V3-QWEN3-ASR-17B-01-M5-M1` | asr_qwen3 | **38.55** | 39.33 | -0.78 | step_1000 |
| 15 | `V4-NBEST-KENLM-ROVER-03` | asr_rescore | **45.23** | 47.10 | -1.87 | rescore |
| 16 | `V3-ENS-EVAL-02` | asr_ensemble | **31.80** | 36.60 | -4.80 | step_1 |
| 17 | `V3-QWEN3-ASR-17B-01-M5` | asr_qwen3 | **39.33** | 46.31 | -6.98 | step_750 |
| 18 | `V3-NBEST-KENLM-ROVER-02` | asr_rescore | **47.10** | n/a | new | rescore |
| 19 | `V3-MOB-V6-02` | asr_mobile | **18.93** | 24.61 | -5.68 | step_7750 |
| 20 | `V3-ASR-ROOT-V6-M1-M2-M1` | asr_flagship | **32.79** | 32.83 | -0.04 | step_2400 |

## How to read this board

- Every row comes from the append-only Karpathy ledger; CRASH rows are excluded from WER bests.
- Split-level bests may come from specialists, so compare them with the composite and 4-split frontier.
- The daemon regenerates this board after each KEEP and commits it with the ledger.
