# Shobdo v3 Continuous Autonomous Research Program (`autoresearch`)

Adapted from Andrej Karpathy's `autoresearch` loop for WER-to-Zero Bangla ASR convergence, Offline Mobile Dictation, and Document/Prescription VLM (`muhib-karim/shobdo`).

## Invariants & Guardrails

1. **Zero Fabricated Metrics:** Every row in `autoresearch/v3_results.tsv` MUST come verbatim from a real Hugging Face Hub `eval_metrics.json` or `offline_exports.json` produced by an executed run, tied to an exact git commit SHA.
2. **Clean-Room Provenance & Anti-Leakage:** Every dataset and model MUST pass `python3 scripts/verify_provenance.py` (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `OFL-1.1` only; zero `eval_only` leakage).
3. **Colab Compute & Concurrency Guardrails:**
   - Strictly `<= 6` concurrent `shobdo-*` Colab VMs across `muhib` + `karim` (`<= 3` per account), always leaving 3-4 slots free for other threads.
   - Never touch, inspect, or stop any non-`shobdo-*` Colab VM.
   - Hard CU reserve floor: never launch new jobs below `1,000.0 CU` combined (`MIN_CU_RESERVE = 1000.0`, `MIN_RESERVE_FLOOR_CU = 1000.0`).
   - Low-CU alert: write `/tmp/shobdo-fleet/v3/LOW_CU_ALERT.json` atomically whenever `total_cu <= 1050.0`.
   - Always stop every VM unconditionally on completion/exit via `launch_v3_job.py`.
   - Zero paid compute (`$0` Static Space on Hugging Face; free Colab CU reserves only).
4. **Repository Hygiene:** Zero Unicode em-dashes (`\u2014`) in new/edited files, strict finite JSON (`allow_nan=False`), strict CSP in `hf_space_static/`.

## WER-to-Zero ASR Strategy & Clean-Room Corpora

All open GPU slots in `scripts/v3/autoresearch_v3.py` are dedicated 100% to pushing Bangla ASR Word Error Rate toward zero (no new Doc or TTS runs queued):

- **Model Challengers:**
  - `openai/whisper-large-v3-turbo` full fine-tuning (`challengers/asr_v5_turbo_full`) and flagship LoRA (`root`, `challengers/asr_v5_dialect_telecom` with trainable embeddings `embed_tokens` + `proj_out`).
  - `openai/whisper-large-v3` (1.55B) LoRA `r=64` with `--lora-train-embeddings` (`challengers/asr_v5_largev3_emb`).
  - `openai/whisper-medium` (769M) full fine-tuning (`challengers/asr_v5_medium_full`).
  - `openai/whisper-small` (244M) full fine-tuning (`muhib-karim/shobdo-v3-asr-mobile`) for offline mobile dictation.
- **Expanded Clean-Room Training Data:**
  - `SUST-CSE-Speech/SUBAK.KO` (47 shards), `bengaliAI/Ben-10` (up to 10k regional BD clips), `SPRINGLab/IndicTTS_Bengali` (up to 10k), `google/fleurs` `bn_in` train+val (zero-leakage vs held-out test).
  - `fsicoli/common_voice_17_0` expanded `other` split tar cap (`25` tars, `--max-cv 25000`).
  - `kawshikbuet17/bengali-telecom-customer-care-speech` and `kawshikbuet17/bengali-telecom-customer-care-speech-v2` (`CC-BY-4.0`, `--max-telecom 12000`) for noisy telephony customer-care domain robustness.
  - `akhikhan123/BanglaEnglishMixedAsrDataset` (`MIT`, `--max-banglish 5500`) for Bangla-English code-mixed speech.
- **Training & Decoding Upgrades:**
  - Speaking-rate (`1.2 <= chars/sec <= 38.0`) and token-length (`2 <= tokens <= 430`) outlier filtering (`_filter_asr_outliers`).
  - On-the-fly speed perturbation (`0.9x` / `1.1x`, `--speed-perturb-prob 0.25-0.30`) before telephony/mic noise and SpecAugment.
  - Beam-search decoding (`--eval-beams 2`, `no_repeat_ngram_size=4`) and 5-split composite WER checkpoint selection (`_asr_weighted_wer`: `0.35*subakko_bd_test + 0.25*fleurs_bn_test + 0.15*subakko_noisy_5db + 0.15*commonvoice_bn_test + 0.10*ben10_dialect_test`).

## Primary Scalar Objectives & Keep/Discard Rules

| Track | Repo / Target | Primary Objective | Direction | Promotion / Keep Rule |
| :--- | :--- | :--- | :--- | :--- |
| **`asr_flagship`** | `muhib-karim/shobdo-v3-asr` | `0.35*fleurs_wer + 0.35*subakko_wer + 0.15*noisy_wer + 0.15*ben10_wer` | Lower is better | Root updates on strictly lower WER; LoRA challenger promotes server-side if composite beats root by `>= 0.15 pp` |
| **`asr_mobile`** | `muhib-karim/shobdo-v3-asr-mobile` | `0.50*fleurs_wer + 0.50*subakko_wer` | Lower is better | `Whisper-small` full fine-tune; KEEP when strictly improved over previous best |
| **`asr_full` / `asr_largev3` / `asr_medium`** | `muhib-karim/shobdo-v3-asr` subdirs | `0.35*fleurs_wer + 0.35*subakko_wer + 0.15*noisy_wer + 0.15*ben10_wer` | Lower is better | Separate architecture/full-FT challengers; KEEP when beating root by `>= 0.15 pp` without overwriting LoRA root |
| **`doc_v3`** | `muhib-karim/shobdo-v3-doc` | `_doc_composite_score` (Handwriting + Porcha + Rx) | Higher is better | Guardrails: `rx_brand_f1 >= 0.90` and `porcha_cer <= 5.0%`; existing active runs adopted and scored normally |
| **`tts`** | `muhib-karim/shobdo-v3-tts` | `0.50*roundtrip_cer_pct + 0.50*shobdo_asr_cer_pct` | Lower is better | Existing active runs adopted and scored normally |

## Continuous Asynchronous Loop (`scripts/v3/autoresearch_v3.py`)

1. **Adopt & Poll Asynchronously:** Monitor all active `shobdo-*` Colab VMs without wave barriers (carrying forward prior `track_bests`, `exports`, and `experiments_completed` across restarts). As soon as ANY single GPU finishes, evaluate its HF metrics immediately and free that account slot.
2. **Decide KEEP / DISCARD / CRASH:** Compute the track's scalar score against the live HF root incumbent, append a verified row to `autoresearch/v3_results.tsv`, and promote winning compatible challenger weights server-side via Hugging Face `CommitOperationCopy` (zero multi-GB local transfers).
3. **Auto-Export Offline Mobile Dictation Artifacts:** Whenever `exports[k]["done"]` is False or FLEURS WER improves by `>= 1.5 pp` since the last export, automatically enqueue `scripts/v3/export_asr_mobile.py` on Colab (`GGUF q4_k/q5_0/q8_0`, `CTranslate2 INT8`, `ONNX INT8`) and verify Bangla UTF-8 inference before publishing `offline_exports.json`.
4. **Sync Cards, Optional Git Sync & Infinite Convergence:** Run best-effort `scripts/v3/publish_v3_cards.py --fetch-hf --push` (and best-effort TSV/roadmap git sync when `GITHUB_TOKEN` is set and index is clean) on every `KEEP`, then dispatch the next queued hypothesis or dynamically scaled continuous convergence round (`_build_continuous_asr_round`) while `total_cu >= 1,000.0`.
