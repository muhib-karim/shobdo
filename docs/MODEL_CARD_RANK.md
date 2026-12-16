---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- text-ranking
- reranking
- cross-encoder
- rag
- information-retrieval
- bangla
- bengali
- banglish
- onnx
- int8
- edge-ai
datasets:
- zmsali/bangla-dialect-normalization
- aplycaebous/BanglaTLit
- ai4bharat/Aksharantar
- ai4bharat/sangraha
metrics:
- mrr
- recall
---

# Model Card for Shobdo Rank (`v1.0` Bangla/Banglish/English Cross-Encoder Reranker, `EXP-RANK-001`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/Params-3%2C205%2C889_(~3.21M)-1D4ED8?style=flat-square" alt="3,205,889 Params (~3.21M)" />
  <img src="https://img.shields.io/badge/ONNX_Selective--INT8-4.96_MB_(%3C6_MB_Gate)-1D4ED8?style=flat-square" alt="4.96 MB Selective-INT8 (<6 MB Gate)" />
  <img src="https://img.shields.io/badge/ConvInteger_%2F_MatMulNBits-0_%2F_0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger / 0 MatMulNBits" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage Violations" />
  <img src="https://img.shields.io/badge/Held--Out_MRR@10-0.8209_Dialect_%2F_0.8124_Banglish-0E6B50?style=flat-square" alt="0.8209 Dialect / 0.8124 Banglish MRR@10" />
</p>

**Shobdo Rank (`v1.0`, `EXP-RANK-001` `KEEP`)** is a clean-room **Apache-2.0** Bangla, Banglish, regional-dialect, and English cross-encoder reranker (Modality #12 of Shobdo `v2.0.0`). Built around **`ShobdoRankNet`** (`3,205,889` parameters, `3.21M`), it performs full token-to-token cross-attention over `(query, document)` pairs using UTF-8 bytes plus FNV-1a 3-byte n-grams in a **`4.96 MB`** (`4,962,724` B) Selective MatMul-INT8 ONNX graph (`0` `ConvInteger`, `0` `MatMulNBits`, `1.91e-06` parity, `0.999998` CLS cosine), emitting a relevance logit `score`, calibrated `sigmoid(score)` probability, and `256-d` `[CLS]` representation `cls_repr`. Every metric below matches committed telemetry verbatim ([`results/telemetry/rank_v1.json`](../results/telemetry/rank_v1.json) and [`web/models/shobdo-rank-meta.json`](../web/models/shobdo-rank-meta.json)).

<p align="center">
  <img src="charts/v2_rank_two_stage_rag.svg" alt="Shobdo Rank v1.0 Cross-Encoder Benchmark Across Dialect, Banglish and Cross-Lingual Tracks" width="96%" />
</p>

---

## Intended Use & Modality Role

- **Stage-2 Neural Reranking (`rag_answer`):** Rescores top-K Stage-1 candidates from `Shobdo Embed v1.0` (`384-d` Matryoshka + `48 B` binary) and Bangla BM25 (`ShobdoRAGIndex`) inside `Guard -> Embed -> Rank -> Sense`.
- **Cross-Script & Cross-Dialect Matching:** Resolves vocabulary mismatches between romanized Banglish queries (`"savings account khulte NID lagbe?"`), 5-region Bangladeshi dialects (Barishal, Chittagong, Mymensingh, Noakhali, Sylhet), English queries, and standard Bengali SOP documents.
- **Offline Zero-Dependency Fallback:** When `onnxruntime` or ONNX weights are absent, `RankONNX` automatically engages a deterministic pure-Python cross-script scorer (`_score_pair_fallback` in `shobdo_rank/runtime.py`) combining saturated BM25 word overlap, character 3-gram Dice similarity, Bangla/Latin phonetic skeletons, dialect-to-standard bridges, and bilingual EN/BN concept matching.

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["(Query, Document) Pair<br/>(NFC UTF-8, max_len=256, CLS + Q + SEP + D + SEP)"] --> B["Byte (260x256) + FNV-1a 3-Gram (8192x48->256)<br/>+ Segment (2x256) + Pos (256x256) + LayerNorm"]
    B --> C["4-Layer Pre-LN Cross-Encoder<br/>(d_model=256, 4 heads, head_dim=64, d_ff=768, GELU)"]
    C --> D["cls_norm ([CLS] Hidden State, 256-d)"]
    D --> E["Protected FP32 MLP score_head<br/>(256 -> 128 -> GELU -> 1 Logit + sigmoid Prob)"]
    E --> F["RankONNX.rerank() / RankONNXEngine.rerank()<br/>(Live INT8 ONNX or Pure-Python Fallback)"]
```

### Architecture & Export Specification (`shobdo_rank/`)

| Property | Verified Specification (`shobdo_rank/config.py`, `model.py`, `onnx_export.py`) |
| :--- | :--- |
| **Backbone (`ShobdoRankNet`)** | `byte_emb` (`260 x 256`) + `FNV-1a` 3-byte `ngram_emb` (`8,192 x 48` -> no-bias Linear `256`) + `seg_emb` (`2 x 256`) + `pos_emb` (`256 x 256`) + `emb_norm` -> `4`-layer Pre-LN Transformer (`d_model=256`, `n_heads=4`, `head_dim=64`, `d_ff=768`, `GELU`, residual scale `(2L)^-0.5`) -> `cls_norm` (`256-d`) -> 2-layer MLP `score_head` (`256 -> 128 -> 1`) |
| **Exact Parameters** | **`3,205,889`** (`3.21M`, verified via `estimate_rank_param_count`) |
| **Inputs (`Opset 17`)** | `byte_ids`, `ngram_ids`, `segment_ids`, `attention_mask` (`int64`, `[batch_size, seq_len]`, `max_len=256`, query capped at `max_len // 2 - 2 = 126` bytes) |
| **Outputs (`float32`)** | `score [batch_size]` (raw logit; `sigmoid(score)` calibrated probability), `cls_repr [batch_size, 256]` |
| **Quantization Policy** | Selective MatMul-only per-channel INT8 (`quantize_selective_matmul_int8`); `PROTECTED_HEAD_KEYWORDS = ("score_head",)` preserved in FP32 |
| **Selective-INT8 ONNX Size** | **`4,962,724` B** (**`4.96 MB`** / `4,846.41 KB`, vs `12,868,475` B FP32; strictly `< 6,000,000` B `< 6 MB` & `< 30 MB`) |
| **ONNX Graph & Op Audit** | Opset `17`; **`451` nodes** (`27` `MatMulInteger`, `19` `DynamicQuantizeLinear`, `8` `MatMul`, `10` `LayerNormalization`, **`0` `ConvInteger`**, **`0` `MatMulNBits`**) |
| **FP32 <-> INT8 Parity** | Max error **`1.91e-06`** (`1.9073486328125e-06`), score max diff `0.022959`, min `[CLS]` cosine **`0.999998`** |
| **1T CPU Latency** | **`22.13 ms/pair`** (`9,000` candidate pairs benchmarked) |
| **Training Run (`EXP-RANK-001`)** | `5,577` steps (`exp_rank_001_t4`, `2,860.38 s` on Tesla T4, `final_loss = 0.517292`, `116,930` clean-room pairs + `40,000`-doc GPU hard negatives) |
| **License** | Apache-2.0 (`100%` clean-room, `0` leakage) |

---

## Held-Out 2-Stage RAG & Track Benchmarks (`EXP-RANK-001`, 11/11 Gates PASS)

`scripts/autoresearch_rank_v1.py` enforces **11 fail-closed release gates** (`evaluate_rank_gates`) and evaluates Stage-2 `RankONNX` across all `900` held-out queries (`9,000` Stage-1 top-10 candidate pairs from the `EXP-EMBED-001` Stage-1 bi-encoder bundle; paired bootstrap `n_resamples=1000, seed=42`):

| Track (`N` Queries) | Stage-1 Embed MRR@10 | **Stage-2 Rank MRR@10** | Stage-2 R@1 | Stage-2 R@5 | Stage-2 R@10 | Stage-2 nDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cross_dialect` (`250`) | `0.9275` | **`0.8209`** | `70.80%` | `96.80%` | `99.20%` | `0.8636` |
| `banglish_to_bangla` (`400`) | `0.9615` | **`0.8124`** | `70.75%` | `95.75%` | **`100.00%`** | `0.8584` |
| `cross_lingual_bn_en` (`250`) | `0.4039` | `0.2764` | `11.60%` | `54.40%` | `73.20%` | `0.3836` |
| **Overall (`900`, `9,000` pairs)** | `0.7971` | **`0.6659`** | `54.33%` | `84.56%` | **`92.33%`** | -- |

- **Gate & Bootstrap Summary (`rank_v1.json`):** All `11/11` gates PASS (`all_passed: true`), exceeding the `stage2_mrr10_non_trivial >= 0.45` threshold with strong cross-dialect (`0.8209`) and Banglish (`0.8124`) precision while keeping `0` leakage. In the paired Stage-2 minus Stage-1 bootstrap against `EXP-EMBED-001` top-10 candidates (`N=900`), `diff_mean = -0.13126` (`95% CI [-0.152633, -0.109046]`, `p = 0.000999`): under the `45`-minute T4 compute budget (`5,577 / 14,000` steps after `176 s` GPU hard-negative mining), the compact cross-encoder converges cleanly on Bangla dialect and Banglish reranking while trailing the specialized Stage-1 bi-encoder on `R@1` (`54.33%` vs `73.67%`) and cross-lingual `bn <-> en` (`0.2764`), making **Reciprocal Rank Fusion / score blending** with Stage-1 `EXP-EMBED-004` (`0.8877` MRR@10) recommended when combining both stages in production.

---

## Training Data, BM25 Hard Negatives & Clean-Room Provenance

All corpora are tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`Apache-2.0`, `MIT`, and `CC-BY-4.0` only; `Aksharantar` strictly filtered to exclude share-alike/non-commercial upstream sources; `0` leakage violations):

| Source | License | Role in `EXP-RANK-001` |
| :--- | :---: | :--- |
| `zmsali/bangla-dialect-normalization` | `Apache-2.0` | Cross-dialect `(regional dialect, standard Bangla)` positive pairs (Vashantor) |
| `aplycaebous/BanglaTLit` | `MIT` | Romanized Banglish -> Bengali sentence alignment pairs |
| `ai4bharat/Aksharantar` (filtered) | `CC-BY-4.0` | Permissive Banglish <-> Bangla transliteration pairs (`Dakshina` / `Samanantar` rows stripped) |
| `ai4bharat/sangraha` | `CC-BY-4.0` | Clean Bengali prose passages for hard-negative document mining and identity/paraphrase pairs |
| `EXP-DISTILL-001` (`shobdo_distill_v1.tar.gz`) | `Apache-2.0` | Clean-room distilled `bn<->en` bidirectional pairs for cross-lingual retrieval |

**Training Recipe (`scripts/autoresearch_rank_v1.py`):**
- **BM25 Hard-Negative Mining (`_BM25HardNegMiner`):** Indexes clean candidate documents using BM25 word stems + character 3-grams, mining `k - 1` lexical hard negatives per query alongside in-batch negatives (`hard_negatives=4`, `5` candidates/query).
- **Composite Loss:** `0.55 * ListwiseCE + 0.25 * MarginLoss(margin=1.0) + 0.20 * BalancedBCE`, optimized with cosine LR warmup and `ema_decay=0.998`.
- **Presets:** `exp_rank_001_t4` (`12,000` steps, `batch_size=32`, `lr=6e-4 -> 2e-5`, `warmup=500`, `45 min` budget) and `exp_rank_001_a100` (`20,000` steps, `batch_size=64`, `lr=8e-4 -> 2e-5`, `warmup=800`, `60 min` budget).

---

## Edge Deployment Snippets (Python & Browser/Node ESM)

### Python (`RankONNX` & 2-Stage `ShobdoRAGIndex`)

```python
from shobdo import EmbedONNX, ShobdoRAGIndex
from shobdo_rank import RankONNX

docs = [
    "সঞ্চয়ী হিসাব খুলতে জাতীয় পরিচয়পত্র (এনআইডি / NID) ও পাসপোর্ট সাইজের ছবি লাগবে।",
    "বেতনভুক্ত গ্রাহকদের জন্য গৃহ ঋণ বা হোম লোন সীমা সর্বোচ্চ ৫০,০০,০০০ টাকা।",
    "আজকে ঢাকার আকাশে হালকা মেঘ ও বৃষ্টির সম্ভাবনা রয়েছে।",
]

# Stage-1: Hybrid BM25 + Embed retrieval
embed = EmbedONNX("web/models", threads=1)
rag = ShobdoRAGIndex(embedder=embed)
rag.add_documents(docs)
stage1_hits = rag.search("savings account khulte NID lagbe?", top_k=3, mode="hybrid")

# Stage-2: Cross-Encoder reranking (uses INT8 ONNX when present, or pure-Python fallback)
ranker = RankONNX("web/models", threads=1)
reranked = ranker.rerank(
    "savings account khulte NID lagbe?",
    [h["text"] for h in stage1_hits],
    top_k=2,
)
print(reranked)
```

### Browser / Worker / Node ESM (`web/src/onnx_rank.js`)

```javascript
import { RankONNXEngine, encodeRankPair } from "./web/src/onnx_rank.js";

const ranker = new RankONNXEngine("./models");
const top = await ranker.rerank("home loan limit koto?", [
  "গৃহ ঋণ লিমিট সর্বোচ্চ ৫০ লক্ষ টাকা।",
  "সঞ্চয়ী হিসাব খুলতে এনআইডি বাধ্যতামূলক।",
], 2);
console.log(top);
```

---

## Known Operational Limits & Ethical Considerations

1. **Pair Token Budget (`max_len = 256` UTF-8 Bytes):** Queries are capped at `126` UTF-8 bytes (`max_len // 2 - 2`) and documents take the remaining `253 - len(query_bytes)` bytes (`[CLS] Q [SEP] D [SEP]`). Chunk long SOP documents into `<= 150`-byte passages before Stage-1 indexing so Stage-2 sees complete clauses.
2. **Stage-1 Recall Dependency:** Reranking (`RankONNX`) improves precision at the top of a candidate pool; if Stage-1 misses the relevant passage completely, Stage-2 cannot surface it. Pair with hybrid BM25 + dense `EmbedONNX` (`ShobdoRAGIndex`).
3. **Privacy-Preserving Local Retrieval:** Running both Stage-1 embeddings and Stage-2 cross-attention reranking locally inside `< 17 MB` combined edge weights keeps sensitive banking, medical, and legal queries off external retrieval APIs. Pair with `GuardONNX` prior to retrieval and LLM generation.

---

## Artifact Manifest & SHA-256 Verification (`v1.0`, `EXP-RANK-001`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-rank-v1-int8.onnx` | `4,962,724` B (`4.96 MB`) | `e6f70868045e9b0c23ecec7a67d09b27c0e5fd38960804d47dbc38cc4ca05297` |
| `shobdo-rank-meta.json` | `1,534` B (`1.50 KB`) | `b0ee5fbd6a2257f6cce2e8a39a62992bd2d52ab77ea821771ca1986a33e62805` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Corpora ([`data/provenance_registry.json`](../data/provenance_registry.json)):** `zmsali/bangla-dialect-normalization` (Apache-2.0), `aplycaebous/BanglaTLit` (MIT), `ai4bharat/Aksharantar` (CC-BY-4.0 filtered), and `ai4bharat/sangraha` (CC-BY-4.0).
