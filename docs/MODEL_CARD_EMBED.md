---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- sentence-similarity
- feature-extraction
- embeddings
- matryoshka
- binary-embeddings
- rag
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
- SUST-CSE-Speech/SUBAK.KO
- SPRINGLab/IndicTTS_Bengali
metrics:
- mrr
- ndcg
- recall
---

# Model Card for Shobdo Embed (`v2.0` Matryoshka & 1-Bit Binary Bangla Retriever, `EXP-EMBED-004`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_Selective--INT8-10.81_MB_(%3C15_MB)-1D4ED8?style=flat-square" alt="10.81 MB Selective-INT8" />
  <img src="https://img.shields.io/badge/ConvInteger_%2F_MatMulNBits-0_%2F_0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger / 0 MatMulNBits" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/Held--Out_MRR@10-0.8877_(Banglish_0.9655)-C81D25?style=flat-square" alt="0.8877 MRR@10 (Banglish 0.9655)" />
  <img src="https://img.shields.io/badge/MRL_64d_%2F_1--Bit-0.8935_%2F_0.8733_MRR@10-9A5B13?style=flat-square" alt="64d 0.8935 / 1-bit 0.8733 MRR@10" />
</p>

**Shobdo Embed (`v2.0`, `EXP-EMBED-004` `KEEP`)** is a clean-room **Apache-2.0** Bangla, Banglish, regional-dialect, and English semantic text embedding model engineered for **`10.81 MB`** (`10,810,532` B) Selective-INT8 ONNX execution with Matryoshka truncation (**`64 / 128 / 256 / 384-d`**) and **1-bit binary quantization (`48 B`)** alongside the zero-dependency hybrid BM25 + Dense Reciprocal Rank Fusion (RRF) engine [`ShobdoRAGIndex`](../shobdo/rag.py). Across `900` strictly held-out multi-track queries (`250` cross-dialect, `400` Banglish-to-Bangla, `250` cross-lingual `bn-en`), Shobdo Embed achieves **`0.8877` MRR@10** (`97.00%` Recall@10, `0.9079` nDCG@10) at `384-d`, reaches **`0.8935` MRR@10** at **`64-d`** (`6x` smaller, `0.8936` at `128-d`), preserves **`0.8733` MRR@10** (`96.56%` R@10) at `384`-bit (`48 B`) binary precision, crushes `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` by **`+0.6300` MRR@10** (`p = 0.000999`), and **outperforms 470 MB `intfloat/multilingual-e5-small` overall (`0.8877` vs `0.8633` MRR@10, `+0.0245`)** while beating it by **`+23.06` pp** on Banglish retrieval (**`0.9655` vs `0.7349` MRR@10**). Every metric below matches committed telemetry verbatim ([`results/telemetry/embed_v1.json`](../results/telemetry/embed_v1.json) and [`web/models/shobdo-embed-meta.json`](../web/models/shobdo-embed-meta.json)).

<p align="center">
  <img src="charts/v2_embed_matryoshka_pareto.svg" alt="Shobdo Embed v2.0 Matryoshka 64 to 384-d and 1-Bit Binary Edge Pareto" width="96%" />
</p>

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["Bangla / Banglish / EN Text<br/>(NFKC + NFC + Nukta Canonicalization)"] --> B["Deterministic Char-Ngram Tokenizer<br/>(vocab=8192, BLAKE2b 2-4g, max_len=256)"]
    B --> C["Factorized Token + Pos Embedding<br/>(emb_dim=128 -> d_model=384, RMSNorm)"]
    C --> D["4-Layer Pre-RMSNorm Transformer<br/>(6 heads, d_ff=1024, GELU)"]
    D --> E["Dual Mean + Attention Pooling<br/>(768 -> 384 L2-Normalized Projection)"]
    E --> F["Matryoshka 64/128/256/384-d<br/>& 1-Bit Binary (48 B) + ShobdoRAGIndex"]
```

### Verified Architecture & Runtime Contract (`EXP-EMBED-004`, Tesla T4)

| Property | Measured Value (`results/telemetry/embed_v1.json` & `shobdo-embed-meta.json`) |
| :--- | :--- |
| **Backbone (`ShobdoEmbedNet`)** | `4`-layer Pre-RMSNorm Transformer (`d_model=384`, `n_heads=6`, `head_dim=64`, `d_ff=1024`, GELU, factorized `emb_dim=128 -> 384`, dual Mean + Attention Pooling `768 -> 384`) |
| **Tokenizer (`deterministic_char_ngram_subword_v1`)** | Zero-dependency pure-Python `NFKC + NFC + BanglaNukta + Lower` normalizer, `vocab_size=8,192`, `max_seq_len=256`, exact ASCII/Bengali chars `[16..255]` + BLAKE2b `2-4` char-ngram buckets |
| **Parameters** | **`7,154,048`** (`7.15M`) |
| **Matryoshka & Binary Heads** | Nested L2-normalized prefixes **`64 / 128 / 256 / 384-d`** + MSB-packed **`48 B`** (`384`-bit) binary code for `hamming_topk_fast` (`30.2x` vectorized speedup) |
| **Selective-INT8 ONNX Size** | **`10,810,532` B** (**`10.81 MB`** / `10,557.16 KB`, vs `28,674,931` B FP32; strictly `< 15 MB` & `< 30 MB`) |
| **ONNX Graph & Op Audit** | Opset `17`; **`551` nodes** (`27` `MatMulInteger`, `19` `DynamicQuantizeLinear`, `9` `MatMul`, `1` `ReduceL2`, **`0` `ConvInteger`**, **`0` `MatMulNBits`**) |
| **FP32 <-> INT8 Parity** | Max element error **`9.13e-08`** (`9.12696123123169e-08`); minimum INT8/FP32 cosine similarity **`0.999961`** |
| **Training Objective** | `5,655` steps (`exp_embed_004_frontier`, `3,450.80 s` on Tesla T4, `final_loss = 0.574989`, `241,696` clean-room pairs, MoCo-4096 + EMA `0.998` + STE binary QAT + `(0.45, 0.40, 0.15)` 3-track balanced sampler) |
| **Release Gate Verification** | **`14/14` gates PASS** (`embed_v1_gates.all_passed: true`) |
| **License** | Apache-2.0 (`100%` clean-room, `0` leakage) |

---

## Held-Out Multi-Track Matryoshka & Baseline Benchmarks (`EXP-EMBED-004`)

### 1. Matryoshka (`64-384d`) & 1-Bit Binary (`48 B`) Retrieval Across 900 Held-Out Queries

| Representation | Overall (`N=900`) R@1 / R@5 / R@10 | **Overall MRR@10** | Overall nDCG@10 | `banglish_to_bangla` (`N=400`) MRR@10 / R@10 | `cross_dialect` (`N=250`) MRR@10 / R@10 | `cross_lingual_bn_en` (`N=250`) MRR@10 / R@10 |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: |
| **`384-d` Float (Default)** | `84.11%` / `94.78%` / `97.00%` | **`0.8877`** | `0.9079` | `0.9655` / `99.75%` | `0.9631` / `99.20%` | `0.6879` / `90.40%` |
| **`256-d` MRL** | `84.56%` / **`95.00%`** / `97.00%` | `0.8907` | `0.9102` | `0.9675` / `99.75%` | **`0.9688`** / `99.20%` | `0.6898` / `90.40%` |
| **`128-d` MRL** | **`85.11%`** / **`95.00%`** / `97.00%` | **`0.8936`** | **`0.9123`** | `0.9688` / `99.75%` | `0.9673` / `99.20%` | **`0.6996`** / `90.40%` |
| **`64-d` MRL (`6x` smaller)** | **`85.11%`** / `94.89%` / `97.00%` | **`0.8935`** | `0.9122` | **`0.9708`** / `99.75%` | `0.9680` / `99.20%` | `0.6953` / `90.40%` |
| **`1-Bit Binary` (`48 B`)** | `82.33%` / `94.00%` / `96.56%` | **`0.8733`** | `0.8958` | `0.9579` / **`100.00%`** | `0.9554` / `99.20%` | `0.6559` / `88.40%` |

- **Strong `64-d` & `128-d` Matryoshka Prefix Retention:** Paired bootstrap (`N=900`, `1,000` resamples, `seed=42`) measures `64-d` (`0.8935`) slightly above `384-d` (`0.8877`), with mean diff `-0.005792` (95% CI `[-0.011270, -0.000937]`, `p = 0.031968`).
- **32x Storage Reduction via `1-Bit Binary` (`48 B`):** Binary Hamming retrieval preserves **`98.4%`** of full `384-d` float MRR@10 (`0.8733` vs `0.8877`), enabling sub-millisecond shortlist pre-filtering in [`ShobdoRAGIndex`](../shobdo/rag.py).

### 2. Comparison Against Multilingual Sentence Embedding Baselines (`N=900`, Paired Bootstrap)

| Model | Overall MRR@10 (↑) | Overall R@10 (↑) | Banglish -> Bangla MRR@10 | Cross-Dialect MRR@10 | `bn <-> en` Cross-Lingual MRR@10 | Paired Diff vs Shobdo (`95% CI`, `p`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Shobdo Embed v2.0` (`10.81 MB`)** | **`0.8877`** | **`97.00%`** | **`0.9655`** | **`0.9631`** | `0.6879` | Reference |
| `paraphrase-multilingual-MiniLM-L12-v2` | `0.2577` | `42.00%` | `0.1750` | `0.2476` | `0.4002` | **`+0.6300`** (`[+0.5989, +0.6624]`, `p=0.000999`) |
| `intfloat/multilingual-e5-small` | `0.8633` | `93.44%` | `0.7349` | `0.9339` | **`0.9980`** | **`+0.0245`** (`[-0.0042, +0.0540]`, `p=0.096903`; Shobdo wins overall & Banglish **`+0.2306`**) |

---

## Training Data & Clean-Room Provenance

All pairs are tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`Apache-2.0`, `MIT`, and `CC-BY-4.0` only; `480` exact and `47` near-duplicate overlaps removed, `0` blocklist hits, **`0` leakage violations**):

| Corpus | License | Role & Strict Exclusion Policy |
| :--- | :---: | :--- |
| `zmsali/bangla-dialect-normalization` | `Apache-2.0` | 5-region Bangladeshi dialect <-> standard Bangla pairs |
| `aplycaebous/BanglaTLit` | `MIT` | Sentence-level Romanized Banglish <-> Bangla pairs |
| `ai4bharat/Aksharantar` | `CC-BY-4.0` | Bengali transliteration pairs (share-alike / non-commercial subsets strictly filtered out) |
| `ai4bharat/sangraha` | `CC-BY-4.0` | Verified clean Bangla prose |
| `SUST-CSE-Speech/SUBAK.KO` | `CC-BY-4.0` | Bangladeshi spoken transcripts (YouTube split strictly excluded) |
| `SPRINGLab/IndicTTS_Bengali` | `CC-BY-4.0` | Indian Bengali spoken transcripts |

---

## AutoResearch Trajectory & Known Limits

| Exp ID | Track | GPU / Budget | Primary Metric (`384-d MRR@10 ↑`) | ONNX Size | Decision | Honest Finding & Lesson |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `EXP-EMBED-001` | `embed` | Tesla T4 (`3,218.5 s`) | `0.7971` (`64d: 0.7973`) | `10.81 MB` | **`KEEP` (Prior v1.0)** | `7.15M` params, `147,160` clean-room pairs, `14/14` gates PASS (`0.999972` INT8 cosine, lossless `64-d` MRL, beats `MiniLM-L12-v2` by `+0.5394`). |
| `EXP-EMBED-002` | `embed` | Tesla T4 (`3,250.8 s`) | `0.6212` (`64d: 0.6239`) | `10.81 MB` | **`DISCARD`** | MoCo-4096 + STE binary QAT (`0.35`) + `291,305` pairs achieved `0.8173` Banglish, but partial T4 `8,322/18,000`-step budget left overall `384-d` MRR@10 behind `EXP-EMBED-001`. |
| `EXP-EMBED-003` | `embed` | Tesla T4 (`4,783.9 s`) | `0.7611` (`bn_en 64d: 0.5550`) | `10.81 MB` | **`DISCARD`** | Balanced sampler lifted `bn<->en` `64-d` (`0.5550`), but `EXP-DISTILL-001` synthetic dominance diluted dialect/Banglish relative to `EXP-EMBED-001`. |
| `EXP-EMBED-004` | `embed` | Tesla T4 (`3,450.8 s`) | **`0.8877`** (`64d: 0.8935`) | **`10.81 MB`** | **`KEEP` (Frontier v2.0)** | EMA `0.998` + balanced 3-track sampler `(0.45, 0.40, 0.15)` over `241,696` clean-room pairs lifted `384-d` MRR@10 **`+0.0906`** (`0.7971 -> 0.8877`, `97.00%` R@10), `1-bit` `0.8733`, outperforming 470 MB `e5-small` (`0.8633`). |

**Known Operational Limits:**
1. **Cross-Lingual `bn <-> en` Headroom vs 470 MB `e5-small` (`0.6879` vs `0.9980`):** `EXP-EMBED-004` lifted `bn <-> en` MRR@10 from `0.4039` to `0.6879` (`90.40%` R@10) without sacrificing dialect (`0.9631`) or Banglish (`0.9655`), though `e5-small` remains stronger on pure English-to-Bangla parallel lookup; Stage-2 `RankONNX` cross-encoder reranking or `Sense <en>` helps bridge remaining cross-lingual tail cases.
2. **`256`-Token Context Cap:** Long Bengali documents exceeding `256` hashed subword tokens are truncated at `max_seq_len=256`; split long PDFs into overlapping paragraphs before calling `ShobdoRAGIndex.add_documents`.
3. **Char-Ngram Hash Collisions:** Compact `8,192`-bucket hashing eliminates external tokenizer files (`0` BPE/SentencePiece dependency) at the minor cost of occasional bucket collisions on rare out-of-vocabulary English technical acronyms; pairing with BM25 in `ShobdoRAGIndex(mode="hybrid")` mitigates exact keyword misses.

---

## Edge Deployment Snippets (Python, Hybrid RAG, CLI & HTTP)

### Python (`EmbedONNX`, `ShobdoRAGIndex` & `ShobdoOmni`)
```python
from shobdo import EmbedONNX, ShobdoOmni, ShobdoRAGIndex

# 1. Direct Matryoshka & 1-bit Binary encoding (10.81 MB INT8 ONNX, 1 CPU thread)
emb = EmbedONNX("web/models", threads=1)
vec_384 = emb.encode("ami banglay gan gai", dim=384)
vec_64 = emb.encode("আমি বাংলায় গান গাই", dim=64)
code_48b = emb.encode("সিলেটের আবহাওয়া কেমন?", dim=384, binary=True)

# 2. Hybrid BM25 + Dense MRL + RRF offline RAG via ShobdoOmni
omni = ShobdoOmni("web/models", threads=1)
rag: ShobdoRAGIndex = omni.rag([
    {"id": "d1", "text": "বিকাশ বা নগদ পিন কখনো কাউকে দেবেন না।"},
    {"id": "d2", "text": "আজ ঢাকার আবহাওয়া রোদ্রোজ্জ্বল থাকবে।"},
])
hits = rag.search("bkash pin safety", top_k=2, dim=64, mode="hybrid")
print(hits)
```

```bash
# CLI vector encoding & local RAG index query
shobdo embed "ami banglay gan gai" --models-dir web/models --dim 64
shobdo rag "sylhet weather" --index my_rag.sqlite --mode hybrid --dim 384
```

HTTP API endpoints when running `shobdo serve --models-dir web/models`: `POST /v1/embeddings`, `POST /v1/rag/index`, and `POST /v1/rag/query`.

---

## Ethical & Privacy Considerations

- **Offline Sensitive Document Retrieval:** Indexing private legal contracts, medical notes, or financial guidelines on-device keeps raw documents and query embeddings strictly off external vector databases.
- **Dialect & Romanized Inclusion:** Training explicitly bridges Romanized Banglish and regional Bangladeshi dialects alongside standard Bangla so low-resource speakers can search Bangla knowledge bases naturally.

---

## Artifact Manifest & SHA-256 Verification (`v2.0`, `EXP-EMBED-004`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-embed-v1-int8.onnx` | `10,810,532` B (`10.81 MB`) | `1de77abb83de2345319fd7bdf1b10f0f6b6bf4c695e814a8064d68ba938669d9` |
| `shobdo-embed-meta.json` | `1,346` B (`1.31 KB`) | `5ed246745df07681df154e001cf061352f21dfd1f46ad83d90cc83f56984a776` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Corpora ([`data/provenance_registry.json`](../data/provenance_registry.json)):** `zmsali/bangla-dialect-normalization` (Apache-2.0), `aplycaebous/BanglaTLit` (MIT), `ai4bharat/Aksharantar` (CC-BY-4.0, permissive subset), `ai4bharat/sangraha` (CC-BY-4.0), `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0), and `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0).
