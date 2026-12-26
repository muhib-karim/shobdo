# Shobdo 1000x: The Zero-WER Autonomous Frontier

Shobdo 1000x is the long-horizon ASR research program for the `feat/shobdo-v3-flagship`
branch. It turns the existing Karpathy-style experiment DAG into a self-driving,
budget-aware fleet that runs on two free Google Colab accounts (up to 8 concurrent
runtime slots, 4 per account), writes every outcome to the append-only ledger, and converts new
track bests into practical offline models.

## North star

| Track | Baseline | Current best | Target | Practical artifact |
| :--- | ---: | ---: | ---: | :--- |
| Mobile dictation (`Whisper-small` full FT) | 122.00% | **16.98%** | **< 5%** | GGUF q4_k/q5_0/q8_0, CTranslate2 INT8, ONNX INT8 |
| Flagship (`Whisper-large-v3-turbo`) | 94.28% | **32.79%** | **< 5%** | HF root + CTranslate2 / GGUF export |
| ROVER ensemble + KenLM + GER | 36.60% | **26.92%** | **< 5%** | N-best / ROVER reference pipeline |
| Qwen3-ASR 1.7B LoRA | 46.31% | **34.29%** | **< 5%** | HF LoRA adapter |
| W2V-BERT CTC | 56.24% | **39.03%** | **< 5%** | CTC ONNX / INT8 path |
| Generative error correction (GER) | 6.77% | **6.77%** | <= 5.5% | Qwen3-0.6B LoRA rescorer |

**North star: sub-5% WER.** Every production ASR track ultimately has to land
under 5% WER on the shared locked benchmark (the same evaluation used for the
Rambler comparison). The current 5-split composite includes 5 dB noisy and
Ben-10 dialect slices, so intermediate milestones are mobile <= 10%, ensemble
<= 15%, flagship <= 20% before both the clean-shared benchmark and hard-slice
composites are driven below 5%.

## Rambler current Bangla model (target to beat)

Rambler v44.x Offline Voice uses `SayedShaun/bangla-zipformer-onnx` INT8
(`zipformer-bn-v2-int8`, CC BY-SA 4.0): a 65.5M-parameter non-streaming
Zipformer2 transducer, 71 MB INT8, 62 ms/clip on 4 CPU threads. Its model card
reports on its own held-out test set (10,485 utterances, 16.4 h):

| Variant | Test WER | Test CER | Strip-punctuation WER |
| :--- | ---: | ---: | ---: |
| int8 + beam (Rambler default) | **14.44%** | **4.32%** | **13.89%** |
| int8 + greedy | 14.73% | 4.49% | 14.17% |
| fp32 + beam | 14.40% | 4.32% | 13.85% |

Per-source test WER from that card: IndicVoices 11.7%, OpenSLR-53 11.1%, Vaani
24.7%, Kathbath 10.0%, Common Voice 14.4%, Shrutilipi 20.2%, FLEURS 14.6%,
BEN10 78.4% (only 16 test utts / 6 train hours), OpenSLR-37 15.7%. Caveats:
train/dev/test speaker separation was not verified, and the test mixture
weights easy sources (IndicVoices 52% of training) heavily. Shobdo's locked
five-split suite uses 100 utterances per split with fixed text normalization,
so the headline numbers are not directly comparable. Two CPU jobs,
`V8-RAMBLER-ZIPFORMER-01` (int8 beam) and `V8-RAMBLER-ZIPFORMER-02` (fp32
beam), run the exact Rambler model on Shobdo's locked splits for an
apples-to-apples WER target. The integration bar is to beat the Rambler
baseline on the shared splits while keeping a practical export size.

All values are read from the Karpathy ledger (`autoresearch/v3_results.tsv`) and
rendered continuously to [`docs/WER_TREND.md`](WER_TREND.md) and
[`results/telemetry/wer_trend.json`](../results/telemetry/wer_trend.json). Composite formulas:
flagship/ensemble use `0.35*FLEURS + 0.35*SUBAK + 0.15*Noisy5dB + 0.15*Ben10`;
mobile uses `0.50*FLEURS + 0.50*SUBAK`. The WER board also tracks an equal-weight
4-split mean (FLEURS, SUBAK, Noisy 5 dB, Ben-10) so specialists cannot score well
while silently regressing hard slices.

## The five multipliers

1. **Corpus scale (1.0x -> ~2,000h -> ~2,600h+).**
   Wave-6 packed 1,426.92h / 726,804 utterances from 15 permissive sources.
   Wave-7 appends YODAS 3.1 Bengali shards (shard offset aware, no duplicates),
   remaining Vaani-ext shards, and finishes at roughly 2,500h. The corpus remains
   clean-room, leak-guarded, and locked to five fixed evaluation splits.
2. **Self-training at 100k scale.**
   Wave-8 introduces `V8-PSEUDO-100K-01`: cross-architecture consensus
   pseudo-labeling over the unlabeled CommonVoice 22 other split using the
   flagship Whisper and W2V-BERT CTC teachers, filtered at <= 12% teacher WER.
   Accepted clips feed mobile noisy-student and flagship LoRA runs through
   `--pseudo-manifest` with a dedicated parquet path so the legacy 25k artifact
   stays untouched.
3. **Long-horizon full fine-tuning.**
   The fleet now carries multi-leg continuations instead of one-shot runs:
   `V7-MOB-1426H-APEX-01 -> V8-MOB-APEX-02 -> V8-MOB-ULTIMATE-07` (36k -> 42k
   -> 50k steps for Whisper-small) and
   `V7-FLAG-CUDA-FULL-01 -> V8-FLAG-CUDA-FULL-02 -> V8-FLAG-CUDA-FULL-03`
   (16k -> 32k -> 48k steps for Whisper-large-v3-turbo full FT on CUDA).
   Each leg is gated on a KEEP, cools the learning rate, runs in 200-minute
   checkpointed Colab sessions, and resumes from the uploaded state.
4. **Architecture and specialization portfolio.**
   Mobile clean-dictation specialist (`V8-MOB-CLEAN-DICTATION-06`), flagship
   dialect and YODAS LoRA specialists, Qwen3-ASR 1.7B continuation
   (`V8-QWEN3-17B-LORA-03`), and a second-generation ROVER pool
   (`V8-ENS-SUPER-07`) that adds V7/V8 Whisper challengers via the new
   `--extra-candidates` hook.
5. **Practical delivery loop.**
   On every new mobile or flagship track best the daemon now automatically
   (a) promotes a winning challenger subdirectory to the HF root,
   (b) queues the offline export job (GGUF, CTranslate2 INT8, ONNX INT8),
   (c) refreshes model cards and the static HF Space, and
   (d) regenerates the WER board and commits it with the ledger. There is no
   threshold wait for a full 1.0 FLEURS point before refreshing artifacts.

## Wave-8 experiment DAG

| Experiment | Track | Gate | Tiers | Max hours | Purpose |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `V8-PSEUDO-100K-01` | `asr_pseudo` | always queued | L4,G4,A100,T4-HM,T4 | 5.0 | 100k consensus pseudo-labels from CV22 other split |
| `V8-MOB-PSEUDO-04` | `asr_mobile` | `V8-PSEUDO-100K-01` KEEP | T4-HM,T4,L4 | 4.0 | Noisy-student Whisper-small on 100k pseudo-labels |
| `V8-FLAG-PSEUDO-05` | `asr_flagship` | `V8-PSEUDO-100K-01` KEEP | T4-HM,T4,L4,G4,A100 | 4.0 | Flagship LoRA r=64 on 100k pseudo-labels |
| `V8-MOB-APEX-02` | `asr_mobile` | corpus 2500h KEEP and V7 apex done | T4-HM,T4,L4 | 4.0 | Mobile full FT to 42k on ~2,600h |
| `V8-MOB-CLEAN-DICTATION-06` | `asr_mobile` | corpus 2500h KEEP | T4-HM,T4,L4 | 4.0 | Clean-dictation specialist, low noise augmentation |
| `V8-MOB-ULTIMATE-07` | `asr_mobile` | `V8-MOB-APEX-02` KEEP | T4-HM,T4,L4 | 4.0 | Final mobile full FT leg to 50k steps |
| `V8-FLAG-CUDA-FULL-02` | `asr_flagship` | CUDA full KEEP and corpus 2500h KEEP | A100,G4,L4 | 4.0 | Flagship full FT leg 2 to 32k steps |
| `V8-FLAG-CUDA-FULL-03` | `asr_flagship` | `V8-FLAG-CUDA-FULL-02` KEEP | A100,G4,L4 | 4.0 | Flagship full FT leg 3 to 48k steps |
| `V8-QWEN3-17B-LORA-03` | `asr_qwen3` | always queued | H100,A100,G4,L4 | 4.0 | Qwen3-ASR 1.7B continuation on expanded corpus |
| `V8-ENS-SUPER-07` | `asr_ensemble` | V7 ensemble done and a V7/V8 KEEP exists | L4,G4,A100,T4-HM | 4.5 | Second-generation ROVER + KenLM + GER pool |
| `V8-RAMBLER-ZIPFORMER-01` | `asr_sota_bench` | always queued | CPU-HM,CPU | 1.5 | Exact Rambler int8 Zipformer baseline on Shobdo splits |
| `V8-RAMBLER-ZIPFORMER-02` | `asr_sota_bench` | always queued | CPU-HM,CPU | 1.5 | Exact Rambler fp32 Zipformer baseline on Shobdo splits |

## Wave-9: Sub-5% WER frontier

The hard target is under **5% WER** on the shared locked benchmark, beating
Rambler's 14.44% baseline first and then pushing every production track below
5%. Wave-9 adds the biggest remaining model-capacity and self-training levers
on the existing compute:

| Experiment | Track | Gate | Tiers | Max hours | Purpose |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `V9-FLAG-LARGEV3-FULL-01` | `asr_largev3` | corpus 2500h KEEP | A100 | 4.0 | Full fine-tune Whisper-large-v3 (1.55B) instead of a LoRA adapter |
| `V9-QWEN3-17B-FULL-01` | `asr_qwen3` | corpus 2500h KEEP | A100,G4 | 4.0 | Full fine-tune Qwen3-ASR-1.7B with 8-bit AdamW |
| `V9-MOB-PSEUDO-ITER2-01` | `asr_mobile` | `V8-MOB-PSEUDO-04` KEEP | T4-HM,T4,L4 | 4.0 | Second-generation mobile self-training to 48k steps |

The full path to sub-5% WER: (1) finish the 2,600h corpus, (2) run the Wave-8
full-FT chains and Wave-9 larger backbones, (3) 100k-scale pseudo-label
self-training on mobile and flagship, (4) ROVER ensemble + KenLM + GER on the
strongest checkpoints, and (5) distill the best ensemble back into the
Whisper-small / Qwen3 edge targets while retaining GGUF, CTranslate2 and ONNX
exports for Rambler integration.

## Runtime contract

- Daemon: `scripts/v3/autoresearch_v3.py --adopt-active --max-experiments 9999`.
- Supervisor: `scripts/v3/fleet_supervisor.sh` runs the daemon in a restart loop, drops stale local pollers on exit, and re-adopts live `shobdo-*` sessions automatically.
- Account caps: `SHOBDO_MAX_CONCURRENT_VMS=8`, `SHOBDO_MAX_PER_ACCOUNT=4` (7-8 concurrent sessions target across the two accounts, with two accelerators per account plus CPU workers).
- Credit guard: `SHOBDO_MIN_CU_RESERVE=90`, `SHOBDO_LOW_CU_ALERT=150`.
- Lanes: GPU (T4/L4/A100/G4), TPU (V5E1/V6E1) and CPU (corpus, KenLM, exports).
- No foreign Colab sessions are touched; adoption uses only `shobdo-*` sessions.
- Every proposal carries explicit `tiers`, `max_hours`, `local_dir`, and a
  `hypothesis`; every completed run appends one sanitized ledger row.

## Monitoring

```bash
tail -f /tmp/shobdo-fleet/v3/autoresearch_v3_daemon.log
colab accounts
python3 scripts/v3/autoresearch_v3.py --status
python3 scripts/v3/build_wer_trend.py --check
```

Live artifacts:

- [WER Trend Board](WER_TREND.md)
- [Karpathy Ledger](../autoresearch/v3_results.tsv)
- [Experiment Graph](../autoresearch/v3_graph.json)
- [Mobile model](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile)
- [Flagship model](https://huggingface.co/muhib-karim/shobdo-v3-asr)
- [Interactive HF Studio](https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio)

## Non-negotiables

- Zero evaluation leakage: the five eval parquet shards are reused verbatim on
  every corpus append; held-out normalized text is excluded from pseudo-labels.
- Clean-room provenance: only permissive Apache-2.0 / CC-BY-4.0 / MIT sources.
- Reproducibility: every experiment stores its full argument list; seeds are
  fixed; model cards and ledger rows carry exact step, GPU, and metrics.
- Long-running honesty: a run is KEEP only when it beats the track's recorded
  best composite WER; crashes and regressions remain in the ledger.
