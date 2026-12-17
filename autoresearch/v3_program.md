# Shobdo v3.5 Continuous Autonomous Research Program (`autoresearch`)

Adapted from Andrej Karpathy's evolutionary `autoresearch` loop for WER-to-Zero Bangla ASR convergence, Offline Mobile Dictation, Multi-Architecture Ensembles, and Document/Prescription VLM (`muhib-karim/shobdo`).

## Invariants & Guardrails

1. **Zero Fabricated Metrics:** Every row in `autoresearch/v3_results.tsv` and every node in `autoresearch/v3_graph.json` MUST come verbatim from a real Hugging Face Hub or runner `eval_metrics.json`, `corpus_manifest.json`, `ensemble_eval_metrics.json`, `baselines_v3.json`, or `offline_exports.json` produced by an executed run tied to an exact git commit SHA.
2. **Clean-Room Provenance & Anti-Leakage:** Every dataset and model MUST pass `python3 scripts/verify_provenance.py` (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `OFL-1.1` only; zero `eval_only` leakage into training splits).
3. **Colab Compute & Concurrency Guardrails (8-GPU Warm Worker Pool):**
   - Strictly `<= 8` concurrent `shobdo-*` Colab VMs across `muhib` + `karim` (`<= 4` per account), always leaving >=2 slots free per account for other threads.
   - At most `<= 1` concurrent non-ASR job (`doc_v3` or `tts`); >=85% of Colab GPU hours target WER-to-Zero Bangla ASR convergence.
   - **Warm VM Pool (`--keep-warm` / `--reuse-existing`):** VMs exiting cleanly (`rc=0`) stay warm for immediate reuse up to `WARM_IDLE_TTL_S = 180s` (with remote `/content/v3_out/eval_metrics.json` wiped before each fresh launch) and are always stopped on idle expiry, reserve floor trigger, or daemon exit.
   - **Allocation Resilience & Adaptive Tier Backoff:** Pre-launch Colab capacity refusals (`Allocation refused`, HTTP `503`) re-queue cleanly onto the sibling account without writing false `CRASH` rows, apply `ALLOC_BACKOFF_S = 300s`, and temporarily mask unavailable `H100/A100/G4` tiers (`DEAD_TIER_TTL_S = 1800s`) so `L4/T4-HM/T4` provision immediately.
   - **Hard CU Reserve Floor:** Never launch new jobs or keep warm VMs alive below `1,000.0 CU` combined (`MIN_CU_RESERVE = 1000.0`, `MIN_RESERVE_FLOOR_CU = 1000.0`); write `/tmp/shobdo-fleet/v3/LOW_CU_ALERT.json` atomically at `<= 1050.0 CU`.
   - Zero paid compute (`$0` Static Space on Hugging Face; free Colab CU reserves only).
4. **Repository Hygiene:** Zero Unicode em-dashes (`\u2014`) in new/edited files, strict finite JSON (`allow_nan=False`), strict CSP in `hf_space_static/`.

## Karpathy Evolutionary Experiment DAG (`scripts/v3/research_graph.py`)

`scripts/v3/autoresearch_v3.py` orchestrates an adaptive DAG persisted to `autoresearch/v3_graph.json` and rendered to `autoresearch/v3_graph.svg`:

1. **Speed & LM Infra Multipliers:**
   - `V3-CORPUS-PACK` (`scripts/v3/pack_asr_corpus_v3.py` -> `muhib-karim/shobdo-v3-asr-corpus`): Pre-packs ~750h clean-room 16 kHz FLAC Parquet shards from `SUST-CSE-Speech/SUBAK.KO`, `amithm3/shrutilipi` (`Apache-2.0`), `fsicoli/common_voice_22_0` (`CC0-1.0`), `bengaliAI/Ben-10`, `SPRINGLab/IndicTTS_Bengali`, `google/fleurs`, `kawshikbuet17/bengali-telecom-customer-care-speech{,-v2}`, and `akhikhan123/BanglaEnglishMixedAsrDataset` with held-out anti-leakage verification.
   - `V3-KENLM-5G` (`scripts/v3/build_bangla_kenlm_v3.py` -> `muhib-karim/shobdo-v3-rescorer`): Builds a 5-gram quantized Bengali KenLM over clean-room `ai4bharat/sangraha`, IndicCorp, and BanglaGEC prose for CTC beam decoding and N-best LM rescoring.
2. **Multi-Architecture WER-to-Zero Tournament (Non-Whisper + Whisper):**
   - `V3-W2VBERT-01` (`scripts/v3/train_w2vbert_ctc_v3.py` -> `muhib-karim/shobdo-v3-asr-ctc`): Meta `facebook/w2v-bert-2.0` (`MIT`) non-autoregressive native Bengali CTC with `pyctcdecode` 5-gram KenLM decoding + ONNX INT8 export.
   - `V3-QWEN3-ASR-06B-01` & `V3-QWEN3-ASR-17B-01` (`scripts/v3/train_qwen3_asr_v3.py` -> `muhib-karim/shobdo-v3-asr-qwen`): `Qwen/Qwen3-ASR-0.6B` and `1.7B` (`Apache-2.0`) native Bengali BPE LoRA + EMA.
   - `V3-ASR-FULL-02`, `V3-ASR-LV3-02` (`1.55B` LoRA `r=64` + trainable embeddings), `V3-ASR-MED-02` (`769M` full FT), `V3-MOB-V6-01` (`244M` mobile full FT), and `V3-ASR-ROOT-V6` via `scripts/v3/train_asr_v3.py` with the 29.5s/60s decoding truncation fix, Bengali Unicode canonicalization (`canonicalize_bangla_unicode`), chunked eval windows (`--chunk-eval-sec 11.0`), EMA shadow weights (`--ema-decay`), TF32 + SDPA, and short-clip audio packing (`--pack-audio-prob`).
3. **Evolutionary Branch Mutations, Pruning, Ensembling & SOTA Benchmarks:**
   - **Auto-Pruning (`prune_stalled_branches`):** Branches hitting `>= 2` consecutive `DISCARD` outcomes are automatically pruned.
   - **Targeted Curriculum Mutation:** Winning `KEEP` ASR nodes spawn mutated child nodes (`-M1`, `-M2`, ...) boosting `--source-weights` on each model's highest-error eval split and decaying LR.
   - **Weight-Space Model Soup (`V3-SOUP-01`), Consensus Pseudo-Labeling (`V3-PSEUDO-01` -> `V3-MOB-DISTILL-01`), Multi-Architecture ROVER Ensemble (`V3-ENS-EVAL-01`), and External SOTA Head-to-Head Proof (`V3-SOTA-BENCH-01` via `scripts/v3/bench_v3_baselines.py --extra-sota-baselines`):** Automated via `scripts/v3/model_soup_v3.py` and `shobdo_v3/ensemble.py`.
4. **Expanded Multi-Task Track Quality:**
   - **Doc Handwriting (`V3-DOC-HTRD-V6` via `scripts/v3/train_doc_v3.py`):** Adds real cropped line images from `shaoncsecu/BN-HTRd_Splitted` (`BN-HTRd_Split.zip`, `CC-BY-4.0`) at 784k px (`--max-htrd-lines 8000`) while preserving `rx_brand_f1 >= 0.90` and `porcha_cer <= 5.0%`.
   - **TTS Polish (`V3-TTS-V6-01` via `scripts/v3/train_tts_v3.py`):** Low-LR round-trip speech polish constrained by the `<= 1` non-ASR slot cap.

## Primary Scalar Objectives & Keep/Discard Rules

| Track | Repo / Target | Primary Objective | Direction | Promotion / Keep Rule |
| :--- | :--- | :--- | :--- | :--- |
| **`asr_flagship` / `asr_dialects`** | `muhib-karim/shobdo-v3-asr` | `0.35*fleurs + 0.35*subakko + 0.15*noisy + 0.15*ben10` | Lower is better | Root updates on strictly lower WER; compatible LoRA challengers promote server-side on `>= 0.15 pp` gain |
| **`asr_mobile`** | `muhib-karim/shobdo-v3-asr-mobile` | `0.50*fleurs_wer + 0.50*subakko_wer` | Lower is better | `Whisper-small` full fine-tune; KEEP on strictly lower composite WER; auto-exports GGUF/CT2/ONNX |
| **`asr_full` / `asr_largev3` / `asr_medium` / `asr_soup`** | `muhib-karim/shobdo-v3-asr` subdirs | `0.35*fleurs + 0.35*subakko + 0.15*noisy + 0.15*ben10` | Lower is better | Evaluated against root without overwriting LoRA root (`>= 0.15 pp` margin) |
| **`asr_w2vbert` / `asr_qwen3` / `asr_ensemble`** | Dedicated HF repos / `ensemble_eval_metrics.json` | `0.35*fleurs + 0.35*subakko + 0.15*noisy + 0.15*ben10` | Lower is better | Pareto-tracked by model footprint vs composite WER |
| **`asr_corpus` / `asr_kenlm` / `asr_pseudo` / `asr_sota_bench`** | Dataset / rescorer / SOTA harness | `total_utts`, `perplexity`, `kept_clips`, `sota_models_ok` | Infra | `KEEP` on clean `rc=0` verified outputs (`> 0` artifacts/clips) |
| **`doc_v3`** | `muhib-karim/shobdo-v3-doc` | `_doc_composite_score` (Handwriting + Porcha + Rx) | Higher is better | Guardrails: `rx_brand_f1 >= 0.90` and `porcha_cer <= 5.0%` |
| **`tts`** | `muhib-karim/shobdo-v3-tts` | `0.50*roundtrip_cer_pct + 0.50*shobdo_asr_cer_pct` | Lower is better | Promotes winning challenger weights server-side on `>= 0.15 pp` CER gain |

## Continuous Asynchronous Loop (`scripts/v3/autoresearch_v3.py`)

1. **Adopt & Sync DAG:** Attach non-disruptively to active `shobdo-*` Colab VMs (`--adopt-active`, carrying forward `track_bests`, `exports`, and `experiments_completed`), probe HF Hub for `corpus_ready` & `kenlm_ready`, and seed the DAG via `propose_next_experiments`.
2. **Harvest & Mutate Without Idle Gaps:** On each completed VM, detect alloc refusals before scoring, park clean VMs into the warm pool (up to 8 total VMs), record metrics to `autoresearch/v3_results.tsv` + `autoresearch/v3_graph.{json,svg}`, prune stalled branches, promote compatible challengers, sync HF model cards via `publish_v3_cards.py`, and push tracked telemetry (`v3_results.tsv`, `SHOBDO_V3_ROADMAP.md`, `v3_graph.{json,svg}`) when `GITHUB_TOKEN` is present.
3. **Auto-Export Offline Mobile Artifacts:** Whenever `exports[k]["done"]` is False or FLEURS WER improves by `>= 1.5 pp`, automatically schedule `scripts/v3/export_asr_mobile.py` (`GGUF q4_k/q5_0/q8_0`, `CTranslate2 INT8`, `ONNX INT8`) and publish `offline_exports.json`.
