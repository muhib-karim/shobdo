# Shobdo v3 Continuous Autonomous Research Program (`autoresearch`)

Adapted from Andrej Karpathy's `autoresearch` loop for flagship Bangla Voice OS, Offline Mobile Dictation, and Document/Prescription VLM (`muhib-karim/shobdo`).

## Invariants & Guardrails

1. **Zero Fabricated Metrics:** Every row in `autoresearch/v3_results.tsv` MUST come verbatim from a real Hugging Face Hub `eval_metrics.json` or `offline_exports.json` produced by an executed run, tied to an exact git commit SHA.
2. **Clean-Room Provenance & Anti-Leakage:** Every dataset and model MUST pass `python3 scripts/verify_provenance.py` (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `OFL-1.1` only; zero `eval_only` leakage).
3. **Colab Compute & Concurrency Guardrails:**
   - Strictly `<= 6` concurrent `shobdo-*` Colab VMs across `muhib` + `karim` (`<= 3` per account), always leaving 3-4 slots free for other threads.
   - Never touch, inspect, or stop any non-`shobdo-*` Colab VM.
   - Hard CU reserve floor: never launch new jobs below `1,800.0 CU` combined.
   - Always stop every VM unconditionally on completion/exit via `launch_v3_job.py`.
   - Zero paid compute (`$0` Static Space on Hugging Face; free Colab CU reserves only).
4. **Repository Hygiene:** Zero Unicode em-dashes (`\u2014`) in new/edited files, strict finite JSON (`allow_nan=False`), strict CSP in `hf_space_static/`.

## Primary Scalar Objectives & Keep/Discard Rules

| Track | Repo / Target | Primary Objective | Direction | Promotion / Keep Rule |
| :--- | :--- | :--- | :--- | :--- |
| **`asr_flagship`** | `muhib-karim/shobdo-v3-asr` | `0.35*fleurs_wer + 0.35*subakko_wer + 0.15*noisy_wer + 0.15*ben10_wer` | Lower is better | Root updates on strictly lower WER; challenger promotes server-side if composite beats root by `>= 0.15 pp` |
| **`asr_mobile`** | `muhib-karim/shobdo-v3-asr-mobile` | `0.50*fleurs_wer + 0.50*subakko_wer` | Lower is better | `Whisper-small` full fine-tune; KEEP when strictly improved over previous best |
| **`doc_v3`** | `muhib-karim/shobdo-v3-doc` | `_doc_composite_score` (Handwriting + Porcha + Rx) | Higher is better | Guardrails: `rx_brand_f1 >= 0.90` and `porcha_cer <= 5.0%`; challenger promotes when strictly higher |
| **`tts`** | `muhib-karim/shobdo-v3-tts` | `0.50*roundtrip_cer_pct + 0.50*shobdo_asr_cer_pct` | Lower is better | Challenger promotes server-side when Whisper RT-CER improves and Shobdo-ASR RT-CER stays within guardrail |

## Continuous Asynchronous Loop (`scripts/v3/autoresearch_v3.py`)

1. **Adopt & Poll Asynchronously:** Monitor all active `shobdo-*` Colab VMs without wave barriers. As soon as ANY single GPU finishes, evaluate its HF metrics immediately and free that account slot.
2. **Decide KEEP / DISCARD / CRASH:** Compute the track's scalar score against the live HF root incumbent, append a verified row to `autoresearch/v3_results.tsv`, and promote winning challenger weights server-side via Hugging Face `CommitOperationCopy` (zero multi-GB local transfers).
3. **Auto-Export Offline Mobile Dictation Artifacts:** Whenever `asr_mobile` hits `<= 32%` FLEURS WER (or improves `>= 2.0 pp` since last export) or `asr_flagship` hits `<= 25%` FLEURS WER (or improves `>= 2.0 pp`), automatically enqueue `scripts/v3/export_asr_mobile.py` on Colab (`GGUF q4_k/q5_0/q8_0`, `CTranslate2 INT8`, `ONNX INT8`) and verify Bangla UTF-8 inference before publishing `offline_exports.json`.
4. **Sync Cards & Dispatch Immediately:** Run best-effort `scripts/v3/publish_v3_cards.py --fetch-hf --push` on every `KEEP` or completed export, then immediately dispatch the next queued hypothesis onto the freed Colab slot while `total_cu >= 1,800.0`.
