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

# Model Card for Shobdo Embed (`v1.0` Matryoshka & 1-Bit Binary Bangla Retriever, `EXP-EMBED-001`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_Selective--INT8-10.81_MB_(%3C15_MB)-1D4ED8?style=flat-square" alt="10.81 MB Selective-INT8" />
  <img src="https://img.shields.io/badge/ConvInteger_%2F_MatMulNBits-0_%2F_0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger / 0 MatMulNBits" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/Held--Out_MRR@10-0.7971_(Banglish_0.9615)-C81D25?style=flat-square" alt="0.7971 MRR@10 (Banglish 0.9615)" />
  <img src="https://img.shields.io/badge/MRL_64d_%2F_1--Bit-0.7973_%2F_0.7825_MRR@10-9A5B13?style=flat-square" alt="64d 0.7973 / 1-bit 0.7825 MRR@10" />
</p>

**Shobdo Embed (`v1.0`, `EXP-EMBED-001` `KEEP`)** is a clean-room **Apache-2.0** Bangla, Banglish, regional-dialect, and English semantic text embedding model engineered for **`10.81 MB`** (`10,810,489` B) Selective-INT8 ONNX execution with Matryoshka truncation (**`64 / 128 / 256 / 384-d`**) and **1-bit binary quantization (`48 B`)** alongside the zero-dependency hybrid BM25 + Dense Reciprocal Rank Fusion (RRF) engine [`ShobdoRAGIndex`](../shobdo/rag.py). Across `900` strictly held-out multi-track queries (`250` cross-dialect, `400` Banglish-to-Bangla, `250` cross-lingual `bn-en`), Shobdo Embed achieves **`0.7971` MRR@10** (`92.33%` Recall@10, `0.8275` nDCG@10) at `384-d`, retains lossless **`0.7973` MRR@10** when truncated 6x to **`64-d`** (`p = 0.8991`), preserves **`0.7825` MRR@10** at `384`-bit (`48 B`) binary precision, crushes `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` by **`+0.5394` MRR@10** (`p = 0.000999`), and outperforms `intfloat/multilingual-e5-small` on Banglish-to-Bangla retrieval (**`0.9615` vs `0.7349` MRR@10**). Every metric below matches committed telemetry verbatim ([`results/telemetry/embed_v1.json`](../results/telemetry/embed_v1.json) and [`web/models/shobdo-embed-meta.json`](../web/models/shobdo-embed-meta.json)).

<p align="center">
  <img src="charts/v2_embed_matryoshka_pareto.svg" alt="Shobdo Embed v1.0 Matryoshka 64 to 384-d and 1-Bit Binary Edge Pareto" width="96%" />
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

### Verified Architecture & Runtime Contract (`EXP-EMBED-001`, Tesla T4)

| Property | Measured Value (`results/telemetry/embed_v1.json` & `shobdo-embed-meta.json`) |
| :--- | :--- |
| **Backbone (`ShobdoEmbedNet`)** | `4`-layer Pre-RMSNorm Transformer (`d_model=384`, `n_heads=6`, `head_dim=64`, `d_ff=1024`, GELU, factorized `emb_dim=128 -> 384`, dual Mean + Attention Pooling `768 -> 384`) |
| **Tokenizer (`deterministic_char_ngram_subword_v1`)** | Zero-dependency pure-Python `NFKC + NFC + BanglaNukta + Lower` normalizer, `vocab_size=8,192`, `max_seq_len=256`, exact ASCII/Bengali chars `[16..255]` + BLAKE2b `2-4` char-ngram buckets |
| **Parameters** | **`7,154,048`** (`7.15M`) |
| **Matryoshka & Binary Heads** | Nested L2-normalized prefixes **`64 / 128 / 256 / 384-d`** + MSB-packed **`48 B`** (`384`-bit) binary code for `hamming_topk_fast` (`30.2x` vectorized speedup) |
| **Selective-INT8 ONNX Size** | **`10,810,489` B** (**`10.81 MB`** / `10,557.12 KB`, vs `28,674,931` B FP32; strictly `< 15 MB` & `< 30 MB`) |
| **ONNX Graph & Op Audit** | Opset `17`; **`551` nodes** (`27` `MatMulInteger`, `19` `DynamicQuantizeLinear`, `9` `MatMul`, `1` `ReduceL2`, **`0` `ConvInteger`**, **`0` `MatMulNBits`**) |
| **FP32 <-> INT8 Parity** | Max element error **`8.94e-08`** (`8.940696716308594e-08`); minimum INT8/FP32 cosine similarity **`0.999972`** |
| **Training Objective** | `7,107` steps (`exp_embed_001_t4`, `3,218.52 s` on Tesla T4, `final_loss = 0.748771`, `147,160` clean-room pairs) |
| **Release Gate Verification** | **`14/14` gates PASS** (`embed_v1_gates.all_passed: true`) |
| **License** | Apache-2.0 (`100%` clean-room, `0` leakage) |

---

## Held-Out Multi-Track Matryoshka & Baseline Benchmarks (`EXP-EMBED-001`)

### 1. Matryoshka (`64-384d`) & 1-Bit Binary (`48 B`) Retrieval Across 900 Held-Out Queries

| Representation | Overall (`N=900`) R@1 / R@5 / R@10 | **Overall MRR@10** | Overall nDCG@10 | `banglish_to_bangla` (`N=400`) MRR@10 / R@10 | `cross_dialect` (`N=250`) MRR@10 / R@10 | `cross_lingual_bn_en` (`N=250`) MRR@10 / R@10 |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: |
| **`384-d` Float (Default)** | `73.67%` / `88.00%` / `92.33%` | **`0.7971`** | `0.8275` | **`0.9615`** / `100.00%` | `0.9275` / `99.20%` | `0.4039` / `73.20%` |
| **`256-d` MRL** | **`74.11%`** / `87.89%` / `92.22%` | **`0.7993`** | **`0.8289`** | **`0.9625`** / `100.00%` | **`0.9315`** / `99.20%` | `0.4061` / `72.80%` |
| **`128-d` MRL** | `74.00%` / `87.67%` / `92.33%` | `0.7984` | `0.8284` | `0.9616` / `100.00%` | `0.9278` / **`99.60%`** | **`0.4080`** / `72.80%` |
| **`64-d` MRL (`6x` smaller)** | `73.78%` / `87.89%` / `92.33%` | **`0.7973`** | `0.8277` | `0.9611` / `100.00%` | `0.9259` / `99.20%` | `0.4068` / `73.20%` |
| **`1-Bit Binary` (`48 B`)** | `72.56%` / `85.44%` / `91.33%` | **`0.7825`** | `0.8137` | `0.9446` / `100.00%` | `0.9059` / `99.20%` | `0.3998` / `69.60%` |

- **Lossless `384-d -> 64-d` Matryoshka Compression:** Paired bootstrap (`N=900`, `1,000` resamples, `seed=42`) confirms zero degradation between `384-d` (`0.7971`) and `64-d` (`0.7973`), with mean diff `-0.000201` (95% CI `[-0.002889, +0.002374]`, `p = 0.8991`).
- **32x Storage Reduction via `1-Bit Binary` (`48 B`):** Binary Hamming retrieval preserves **`98.2%`** of full `384-d` float MRR@10 (`0.7825` vs `0.7971`), enabling sub-millisecond shortlist pre-filtering in [`ShobdoRAGIndex`](../shobdo/rag.py).

### 2. Comparison Against Multilingual Sentence Embedding Baselines (`N=900`, Paired Bootstrap)

| Model | Overall MRR@10 (↑) | Overall R@10 (↑) | Banglish -> Bangla MRR@10 | Cross-Dialect MRR@10 | `bn <-> en` Cross-Lingual MRR@10 | Paired Diff vs Shobdo (`95% CI`, `p`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Shobdo Embed v1.0` (`10.81 MB`)** | **`0.7971`** | `92.33%` | **`0.9615`** | `0.9275` | `0.4039` | Reference |
| `paraphrase-multilingual-MiniLM-L12-v2` | `0.2577` | `42.00%` | `0.1750` | `0.2476` | `0.4002` | **`+0.5394`** (`[+0.5029, +0.5771]`, `p=0.000999`) |
| `intfloat/multilingual-e5-small` | `0.8633` | `93.44%` | `0.7349` | `0.9339` | `0.9980` | `-0.0661` (`[-0.1006, -0.0310]`, `p=0.000999`; Shobdo wins Banglish **`+0.2266`**) |

---

## Training Data & Clean-Room Provenance

All pairs are tracked in [`data/provenance_registry.json`](../data/provenance_registry.json) (`Apache-2.0`, `MIT`, and `CC-BY-4.0` only; `477` exact and `47` near-duplicate overlaps removed, `0` blocklist hits, **`0` leakage violations**):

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
| `EXP-EMBED-001` | `embed` | Tesla T4 (`3,218.5 s`) | **`0.7971`** (`64d: 0.7973`) | **`10.81 MB`** | **`KEEP` (Frontier)** | `7.15M` params, `147,160` clean-room pairs, `14/14` gates PASS (`0.999972` INT8 cosine, lossless `64-d` MRL, beats `MiniLM-L12-v2` by `+0.5394` and `e5-small` on Banglish). |
| `EXP-EMBED-002` | `embed` | Tesla T4 (`3,250.8 s`) | `0.6212` (`64d: 0.6239`) | `10.81 MB` | **`DISCARD`** | MoCo-4096 + STE binary QAT (`0.35`) + `291,305` pairs (`EXP-DISTILL-001` `bn<->en`) achieved `0.8173` Banglish (`0.999989` cos), but partial T4 `8,322/18,000`-step budget trailed `EXP-EMBED-001`; frontier preserved. |

**Known Operational Limits:**
1. **Cross-Lingual `bn <-> en` Headroom (`0.4039` vs `e5-small` `0.9980`):** `EXP-EMBED-001` focused heavily on Banglish transliteration and Bangladeshi dialects, so semantic retrieval across pure English-to-Bangla parallel queries remains weaker than `e5-small`; pair with `Sense <en>` normalization or `EXP-DISTILL-001` bilingual training in future full-epoch runs.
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

## Artifact Manifest & SHA-256 Verification (`v1.0`, `EXP-EMBED-001`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-embed-v1-int8.onnx` | `10,810,489` B (`10.81 MB`) | `ef7abebd66b5166d99b9563b556af3dfc529b663fd0b18329055743db73669a7` |
| `shobdo-embed-meta.json` | `1,341` B (`1.31 KB`) | `aeba22372f33d0922405f78d3d5cecd6fc6a7b2c2ffc06f9d8452dcc65165530` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Corpora ([`data/provenance_registry.json`](../data/provenance_registry.json)):** `zmsali/bangla-dialect-normalization` (Apache-2.0), `aplycaebous/BanglaTLit` (MIT), `ai4bharat/Aksharantar` (CC-BY-4.0, permissive subset), `ai4bharat/sangraha` (CC-BY-4.0), `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0), and `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0).
