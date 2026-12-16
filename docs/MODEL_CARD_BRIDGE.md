---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- multimodal
- cross-modal-retrieval
- feature-extraction
- platonic-representation
- matryoshka
- binary-embeddings
- bangla
- bengali
- onnx
- int8
- edge-ai
datasets:
- SUST-CSE-Speech/SUBAK.KO
- SPRINGLab/IndicTTS_Bengali
metrics:
- mrr
- recall
---

# Model Card for Shobdo Bridge (`v1.0` Tri-Modal Audio+Vision+Text Platonic Encoder, `EXP-BRIDGE-001`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_3--Tower_INT8-6.28_MB_(1.80%2B1.81%2B2.66_MB)-1D4ED8?style=flat-square" alt="6.28 MB 3-Tower INT8" />
  <img src="https://img.shields.io/badge/ConvInteger_%2F_MatMulNBits-0_%2F_0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger / 0 MatMulNBits" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage" />
  <img src="https://img.shields.io/badge/Cross--Modal_MRR@10-0.9059_T2I_%7C_0.6221_A2T_%7C_0.2213_A2I-C81D25?style=flat-square" alt="0.9059 T2I / 0.6221 A2T / 0.2213 A2I" />
  <img src="https://img.shields.io/badge/Mean_Platonic_CKA-0.4803_(V--T_0.7846)-9A5B13?style=flat-square" alt="0.4803 Mean CKA (V-T 0.7846)" />
</p>

**Shobdo Bridge (`v1.0`, `EXP-BRIDGE-001` `KEEP`)** is a clean-room **Apache-2.0** tri-modal **Audio + Document/Scene Vision + Bangla/Banglish Text** Platonic embedding suite aligning spoken audio, rendered Bengali document images, and UTF-8 text into one shared **`384-d`** Matryoshka (`64/128/256/384-d`) + **`48 B`** 1-bit binary space across **`6.28 MB` total INT8 ONNX** (`1.80 MB` audio + `1.81 MB` vision + `2.66 MB` text = `6,282,031` B; `0` `ConvInteger`, `0` `MatMulNBits`, **`0.999970-0.999999`** FP32<->INT8 cosine similarity). Trained on `13,317` de-leaked clean-room audio-vision-text triples (`0` leakage), Bridge delivers **`0.9059` MRR@10** (`99.33%` R@10, `85.28%` R@1) on Text-to-Image matching, **`0.6221` MRR@10** (`86.29%` R@10) on Audio-to-Text retrieval, zero-shot **`0.2213` MRR@10** (`48.49%` R@10; `0.2153` at `64-d`) on Audio-to-Image retrieval without OCR or ASR intermediaries, and **`0.4803` mean cross-modal Linear CKA** (`0.7846` Vision-Text, `0.4016` Audio-Text, `0.2546` Audio-Vision). Every metric below matches committed telemetry verbatim ([`results/telemetry/bridge_v1.json`](../results/telemetry/bridge_v1.json) and [`web/models/shobdo-bridge-meta.json`](../web/models/shobdo-bridge-meta.json)).

<p align="center">
  <img src="charts/v2_bridge_trimodal_platonic.svg" alt="Shobdo Bridge v1.0 Tri-Modal Audio, Vision and Text Platonic Retrieval and CKA" width="96%" />
</p>

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["16 kHz Speech<br/>(40-Bin CMVN Log-Mel)"] --> A1["BridgeAudioEncoder<br/>SE-TDNN 192ch + ASP (1.80 MB)"]
    V["Grayscale Line Image<br/>(H=48, max_w=512)"] --> V1["BridgeVisionEncoder<br/>3-Stage Conv2d + Attn/Max (1.81 MB)"]
    T["Bangla / Banglish Text<br/>(Byte + FNV-1a Ngram, L<=128)"] --> T1["BridgeTextEncoder<br/>3L Gated DW-Conv + FFN (2.66 MB)"]
    A1 --> S["Shared 384-d L2 Platonic Space<br/>MRL 64/128/256/384-d & 48 B 1-Bit Binary"]
    V1 --> S
    T1 --> S
```

### Verified 3-Tower Contract (`EXP-BRIDGE-001`, Tesla T4)

| ONNX Tower (`web/models/`) | Architecture & Input Shape | Params | Bytes / Size (MB) | Ops (`DQL`+`MMI` / `ConvInt` / `NBits`) | FP32 Err / INT8 Cosine |
| :--- | :--- | ---: | ---: | :---: | :---: |
| **`shobdo-bridge-audio-v1-int8.onnx`** | `40`-bin log-mel -> Conv1d `192ch` + `2` SE-TDNN (`dil=[1,2]`) + MFA + ASP -> `384-d` | `745,152` | `1,804,932` (**`1.80 MB`**) | `224` (`11`+`11` / `0` / `0`) | `1.19e-07` / **`0.999991`** |
| **`shobdo-bridge-vision-v1-int8.onnx`** | `[B, 1, 48, W]` (`max_w=512`) -> Conv2d `[48,96,192]` + `2` DW-Conv+FFN + Attn/Max -> `384-d` | `692,976` | `1,812,418` (**`1.81 MB`**) | `219` (`6`+`6` / `0` / `0`) | `1.34e-07` / **`0.999999`** |
| **`shobdo-bridge-text-v1-int8.onnx`** | `byte=260`, `ngram=4096`, `L<=128` -> `emb=64->192`, `3` DW-Conv+FFN (`d_ff=512`) -> `384-d` | `1,216,672` | `2,664,681` (**`2.66 MB`**) | `262` (`12`+`12` / `0` / `0`) | `8.94e-08` / **`0.999970`** |
| **Combined 3-Tower Suite** | Shared `384-d` MRL (`64/128/256/384`) + `48 B` Binary | **`2,654,800`** | **`6,282,031` (`6.28 MB`)** | **`705` (`29`+`29` / `0` / `0`)** | **All `< 1.35e-07` / `>= 0.99997`** |

- **Training & Release Gates:** `6,500` steps (`batch_size=24`, `lr=0.001 -> 3e-5`, `warmup=350`, `ema=0.997`, loss `3.0577 -> 0.8412`, `2,142.66 s` on Tesla T4), **`10/10` gates PASS** (`bridge_v1_gates.all_passed: true`), opset `17`, strictly `< 15 MB` combined and `< 30 MB`/shard.

---

## Held-Out Tri-Modal Retrieval & Platonic CKA Alignment (`EXP-BRIDGE-001`)

Evaluated across **`299` strictly held-out `(audio, image, text)` triples** (`0` leakage after scrubbing `62` exact and `67` near-duplicate overlaps from `13,317` training triples):

### 1. Cross-Modal Retrieval (`N = 299` Held-Out Triples)

| Retrieval Pair & Representation | Recall@1 (↑) | Recall@5 (↑) | Recall@10 (↑) | **MRR@10 (↑)** | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`text_to_image` (`384-d`)** | **`85.28%`** | **`96.66%`** | **`99.33%`** | **`0.9059`** | Near-exact Bangla visual document line matching |
| **`audio_to_text` (`384-d`)** | **`51.84%`** | **`76.25%`** | **`86.29%`** | **`0.6221`** | Direct speech-to-text retrieval without CTC decoding |
| **`audio_to_image` (`384-d`, Zero-Shot)** | **`12.37%`** | **`35.79%`** | **`48.49%`** | **`0.2213`** | Direct spoken query to visual document line matching |
| **`audio_to_image_64d` (`64-d` MRL)** | `12.04%` | `35.45%` | `48.16%` | `0.2153` | `97.3%` of `384-d` MRR@10 at `6x` smaller vectors |
| **`audio_to_image_binary384` (`48 B`)** | `8.70%` | `22.41%` | `34.11%` | `0.1478` | `48`-byte bitwise Hamming cross-modal index |

### 2. Cross-Modal Platonic Linear CKA Alignment (`bridge_v1.json`)

| Tower Pair | Centered Linear CKA | Interpretation |
| :--- | ---: | :--- |
| **Vision <-> Text (`cka_vision_text`)** | **`0.7846`** | Strongest structural alignment across rendered Bengali glyphs and UTF-8 bytes |
| **Audio <-> Text (`cka_audio_text`)** | **`0.4016`** | Direct acoustic-to-orthographic alignment across 14k triples |
| **Audio <-> Vision (`cka_audio_vision`)** | **`0.2546`** | Emergent zero-shot bridge across speech spectrograms and page images |
| **Mean Cross-Modal CKA (`mean_cross_modal_cka`)** | **`0.4803`** | Passes `platonic_cka_aligned` gate across all three towers |

---

## Training Data & Clean-Room Provenance

All tri-modal training triples are synthesized strictly from [`data/provenance_registry.json`](../data/provenance_registry.json) (`CC-BY-4.0` speech + `OFL-1.1` Bengali fonts rendered via HarfBuzz; `0` leakage):

| Source | License | Role & Limits |
| :--- | :---: | :--- |
| `SUST-CSE-Speech/SUBAK.KO` | `CC-BY-4.0` | `bn-BD` speech + paired Bengali transcripts (`8` shards, YouTube excluded) |
| `SPRINGLab/IndicTTS_Bengali` | `CC-BY-4.0` | `bn-IN` speech + paired Bengali transcripts |
| `google-fonts/bengali-ofl-12` | `OFL-1.1` | SIL Open Font License Bengali font renders for `BridgeVisionEncoder` |

---

## AutoResearch Trajectory & Known Limits

| Exp ID | Track | GPU / Budget | Primary Metric (`Audio->Img MRR@10 ↑`) | Combined ONNX | Decision | Honest Finding & Lesson |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `EXP-BRIDGE-001` | `bridge` | Tesla T4 (`2,142.7 s`) | **`0.2213`** (`T->I: 0.9059`, `A->T: 0.6221`) | **`6.28 MB`** (`3` shards) | **`KEEP` (Frontier)** | First sub-`7 MB` Bangla tri-modal Platonic encoder (`10/10` gates PASS, `0 ConvInteger`, `0.7846` V-T CKA, `99.33%` T->I R@10). |

**Known Operational Limits:**
1. **Zero-Shot Audio-to-Image vs Text-to-Image Gap (`0.2213` vs `0.9059` MRR@10):** Direct cross-modal acoustic-to-pixel alignment (`cka_audio_vision = 0.2546`) is inherently harder than orthography-to-pixel matching; for maximum recall on noisy audio queries, fuse `Bridge` scores with `Ear + Embed` or `Read + Embed`.
2. **Line-Crop Vision Scope (`H = 48`, `max_w = 512`):** `BridgeVisionEncoder` is specialized for `H=48` Bengali text/document strips and UI lines rather than text-free natural object photography.
3. **`128`-Character Text Cap:** `BridgeTextEncoder` encodes up to `126` UTF-8 bytes (`max_seq_len=128`); chunk multi-sentence passages before indexing.

---

## Edge Deployment Snippets (Python, `ShobdoOmni`, CLI, HTTP & MCP)

### Python (`BridgeONNX` & `ShobdoOmni`)
```python
from shobdo import BridgeONNX, ShobdoOmni

bridge = BridgeONNX("web/models", threads=1)
doc_vecs = bridge.encode_text(
    ["ঢাকার আকাশে মেঘ জমেছে", "কলকাতায় গরম চা"],
    dim=384,
)
audio_q = bridge.encode_audio([pcm_16k], sample_rate=16000, dim=384)[0]
hits = bridge.cross_modal_search(audio_q, doc_vecs, top_k=2)
binary_48b = bridge.binarize(audio_q)
print(hits, len(binary_48b))

# Via unified 10-modality facade
omni = ShobdoOmni("web/models", threads=1)
print(omni.bridge_search(audio_q, doc_vecs, top_k=2))
```

```bash
# CLI text / audio / image encoding into shared 384-d MRL or 48B binary space
shobdo bridge "আমি বাংলায় গান গাই" --models-dir web/models --dim 384
shobdo bridge --audio sample_16k.wav --models-dir web/models --dim 64 --binary
```

HTTP API endpoints (`shobdo serve`): `POST /v1/bridge/embed`, `POST /v1/bridge/search`. MCP tools (`shobdo mcp`): `shobdo_bridge_embed`, `shobdo_bridge_search`.

---

## Ethical & Privacy Considerations

- **On-Device Cross-Modal Search:** Matching voice queries, scanned ID/receipt snippets, and local notes strictly inside `6.28 MB` offline ONNX shards removes the need to transmit sensitive personal media to cloud multimodal APIs.

---

## Artifact Manifest & SHA-256 Verification (`v1.0`, `EXP-BRIDGE-001`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `shobdo-bridge-audio-v1-int8.onnx` | `1,804,932` B (`1.80 MB`) | `f2ea8aac918d591c13b07af40f917561c81a7cd32d422b8b5d3134813b42ac1d` |
| `shobdo-bridge-vision-v1-int8.onnx` | `1,812,418` B (`1.81 MB`) | `d79587d2378019316f83b0e7a1aaf286b9dcf7dcd2acc551d073defca25b8601` |
| `shobdo-bridge-text-v1-int8.onnx` | `2,664,681` B (`2.66 MB`) | `c0ab2c1ba7fe6b06da5662794a2f9af1ba6a231568d43f9e93ad3b323bd6e846` |
| `shobdo-bridge-meta.json` | `2,299` B (`2.25 KB`) | `0ca221339a77a9872014bd370238ac99f18913c7792cfc0b1b020d9baf5cd98c` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Corpora & Fonts ([`data/provenance_registry.json`](../data/provenance_registry.json)):** `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0), `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0), and `google-fonts/bengali-ofl-12` (OFL-1.1).
