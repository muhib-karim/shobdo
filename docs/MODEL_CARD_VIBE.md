---
language:
- bn
- en
license: apache-2.0
library_name: onnxruntime
tags:
- text-classification
- sentiment-analysis
- emotion-classification
- register-classification
- urgency-detection
- bangla
- bengali
- banglish
- onnx
- int8
- edge-ai
datasets:
- aplycaebous/BnSentMix
- zmsali/bangla-dialect-normalization
- aplycaebous/BanglaTLit
- ai4bharat/sangraha
metrics:
- f1
- accuracy
- roc_auc
---

# Model Card for Shobdo Vibe (`v1.0` Bangla/Banglish Sentiment, Emotion, Register & Urgency Analyzer, `EXP-VIBE-001`)

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-0E6B50?style=flat-square" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/ONNX_INT8-2.99_MB_(2%2C991%2C181_B)-1D4ED8?style=flat-square" alt="2.99 MB INT8" />
  <img src="https://img.shields.io/badge/ConvInteger_%2F_MatMulNBits-0_%2F_0_Nodes-0E6B50?style=flat-square" alt="0 ConvInteger / 0 MatMulNBits" />
  <img src="https://img.shields.io/badge/Data_Leakage-0_Violations-0E6B50?style=flat-square" alt="0 Leakage Violations" />
  <img src="https://img.shields.io/badge/BnSentMix_F1-0.7293_(%2B23.33pp_p%3D0.001)-C81D25?style=flat-square" alt="BnSentMix F1 0.7293" />
  <img src="https://img.shields.io/badge/Emotion_F1_%7C_Register_%7C_Urgency-0.7451_%7C_82.29%25_%7C_0.8588-9A5B13?style=flat-square" alt="0.7451 Emo F1 / 82.29% Reg / 0.8588 Urgency" />
</p>

**Shobdo Vibe (`v1.0`, `EXP-VIBE-001` `KEEP`)** is a clean-room **Apache-2.0** multi-head Bangla, Banglish, and English edge affect and register analyzer (Modality #11 of Shobdo `v2.0.0`). Built around **`ShobdoVibeNet`** (`1,781,392` parameters, `~1.78M`), it jointly predicts **3-class sentiment** (`negative`, `neutral`, `positive`), **7-class emotion** (`neutral`, `joy`, `anger`, `sadness`, `fear`, `surprise`, `disgust`), **4-class linguistic register** (`cholit`, `sadhu`, `banglish`, `regional_dialect`), and **continuous urgency** (`sigmoid` score mapped to `low`, `medium`, `high`), plus a **`192-d`** pooled utterance embedding inside **`2,991,181` B (`2.99 MB < 4 MB`)** Selective-INT8 ONNX (`485` ops, `0` `ConvInteger`, `0` `MatMulNBits`, `parity_max_err = 2.86e-06`, **`9.87 ms`/sample** 1T CPU).

Trained on **`32,510`** strictly de-leaked rows (`0` leakage after scrubbing `2` exact + `3` near-duplicates across `aplycaebous/BnSentMix` `18,055`, Vashantor `2,400`, `BanglaTLit` `2,400`, `Sangraha` `1,500`, `EXP-DISTILL-001` `1,200`, and compositional anchors; `9,000` steps, `batch_size=64` on NVIDIA L4), Shobdo Vibe passes **`11/11`** release gates ([`results/telemetry/vibe_v1.json`](../results/telemetry/vibe_v1.json)): **`0.7293` Macro-F1** (`72.92%` accuracy, `+23.33 pp` vs pure-Python lexical fallback `p = 0.000999`) on `240` balanced held-out `BnSentMix` code-mixed comments, **`0.7105`** overall Sentiment Macro-F1 (`N=432`, `p = 0.002997`), **`0.7451`** 7-Emotion Macro-F1, **`82.29%`** 4-Register Accuracy, and **`0.8588`** Urgency AUROC.

---

## Intended Use & Modality Role

- **Call-Center QA Escalation (`call_center_audit`):** Scores transcribed customer and agent turns in `Clear -> Echo -> Ear -> Vibe -> Guard` to flag anger, fear, high urgency, and register shifts.
- **Empathetic Voice Agent Conditioning (`voice_agent`):** Conditions downstream `VoiceONNX` rate and pitch prosody inside `Pulse -> Clear -> Ear -> Vibe -> Guard -> Sense -> Voice` when detecting distressed or urgent callers.
- **Register-Aware Routing & Triage:** Separates literary `sadhu`, standard `cholit`, romanized `banglish`, and `regional_dialect` text in a single forward pass for downstream `SenseONNX` mode selection and support triage.
- **Offline Zero-Dependency Fallback:** When `onnxruntime` or ONNX weights are absent, `VibeONNX` automatically invokes `analyze_vibe_lexical()` (`shobdo_vibe/runtime.py`), combining Bangla/Banglish/English sentiment and emotion cues, local 2-token negation windows, Sadhu suffix regexes, regional lexicon matches, and urgency triggers in pure Python.

---

## Architecture & Quantization Contract

```mermaid
flowchart LR
    A["Bangla / Banglish / EN Text<br/>(NFC UTF-8, max_len=192, CLS/SEP)"] --> B["Dual Byte (260x192) + FNV-1a 3-Byte N-Gram (8192x32->192)<br/>+ Positional Emb + LayerNorm"]
    B --> C["4-Layer Pre-LN Transformer<br/>(d_model=192, 4 heads, d_ff=512, GELU-tanh, (2L)^-0.5 scale)"]
    C --> D["Hybrid Attention + Mean Pool<br/>(0.5*(attn_pool + mean_pool) -> Linear 192->192 -> LayerNorm)"]
    D --> E["4 Protected FP32 Task Heads<br/>(3 Sentiment, 7 Emotion, 4 Register, 1 Urgency + 192-d Pooled)"]
    E --> F["VibeONNX / VibeONNXEngine<br/>(Live INT8 ONNX or Pure-Python/JS Lexical Fallback)"]
```

### Architecture & Export Specification (`shobdo_vibe/`)

| Property | Verified Specification (`shobdo_vibe/config.py`, `model.py`, `onnx_export.py`) |
| :--- | :--- |
| **Backbone (`ShobdoVibeNet`)** | `byte_emb` (`260 x 192`) + `FNV-1a` 3-byte `ngram_emb` (`8,192 x 32` -> Linear `192`) + `pos_emb` (`192 x 192`) + `in_norm` -> `4`-layer Pre-LN Transformer (`d_model=192`, `n_heads=4`, `d_ff=512`, `GELU(approximate="tanh")`, residual scale `(2L)^-0.5`) -> hybrid `0.5 * (attn_pool + mean_pool)` -> `pool_proj` (`192 -> 192`) + `out_norm` |
| **Exact Parameters** | **`1,781,392`** (`~1.78M`, verified via `estimate_vibe_param_count`) |
| **Inputs (`Opset 17`)** | `byte_ids [batch, seq_len]`, `ngram_ids [batch, seq_len]`, `attention_mask [batch, seq_len]` (`int64`, `max_len=192`) |
| **Outputs (`float32`)** | `sentiment_logits [batch, 3]`, `emotion_logits [batch, 7]`, `register_logits [batch, 4]`, `urgency_logit [batch, 1]`, `pooled [batch, 192]` |
| **Task Label Inventories** | Sentiment: `negative, neutral, positive`; Emotion: `neutral, joy, anger, sadness, fear, surprise, disgust`; Register: `cholit, sadhu, banglish, regional_dialect`; Urgency: `low (<0.35), medium (0.35..0.65), high (>=0.65)` |
| **Quantization Policy** | Selective MatMul-only per-channel INT8 (`quantize_selective_matmul_int8`); `PROTECTED_HEAD_KEYWORDS = ("sentiment_head", "emotion_head", "register_head", "urgency_head", "attn_pool_score")` preserved in FP32 |
| **Measured INT8 ONNX Size** | **`2,991,181` B** (`2.99 MB` / `2,921.08 KB`; `485` ops: `19` DQL + `30` MMI; `7,172,448` B FP32); strictly `< 4,000,000` B (`< 4 MB`) & `< 30 MB` shard cap |
| **ONNX Graph & Parity** | **`0` `ConvInteger`**, **`0` `MatMulNBits`**, PyTorch <-> FP32 ONNX max error **`2.86e-06` `<= 1e-4`**, `int8_fp32_max_err = 0.1226` |
| **Live Telemetry (`EXP-VIBE-001`)** | Verified live in [`results/telemetry/vibe_v1.json`](../results/telemetry/vibe_v1.json) & [`web/models/shobdo-vibe-meta.json`](../web/models/shobdo-vibe-meta.json) (`11/11` gates PASS) |
| **License** | Apache-2.0 (`100%` clean-room, `0` leakage) |

---

## Live Held-Out Release Gate Results (`EXP-VIBE-001`, NVIDIA L4)

`scripts/autoresearch_vibe_v1.py` enforces **11 fail-closed release gates** (`evaluate_vibe_gates`). All 11 gates pass verbatim in [`results/telemetry/vibe_v1.json`](../results/telemetry/vibe_v1.json):

| Gate (`evaluate_vibe_gates`) | Threshold / Invariant | Measured Value (`EXP-VIBE-001`) | Status |
| :--- | :--- | :--- | :---: |
| `clean_room_provenance` | All sources registered in `data/provenance_registry.json`; blocked sources rejected | `4` verified corpora + `csebuetnlp/banglat5` blocked | **PASS** |
| `zero_leakage` | `leakage_violations == 0` via `scripts/antileak_global.py` | **`0` violations** (`2` exact + `3` near-dup scrubbed from `32,510` rows) | **PASS** |
| `onnx_size_under_4mb` | `0 < size_bytes < 4,000,000` (`< 4 MB`, strictly `< 30 MB`) | **`2,991,181` B** (`2.99 MB`) | **PASS** |
| `zero_conv_integer` | `conv_integer_nodes == 0` | **`0` nodes** | **PASS** |
| `zero_matmul_nbits` | `matmul_nbits_nodes == 0` | **`0` nodes** | **PASS** |
| `parity_le_1e4` | `parity_max_err <= 1e-4` | **`2.86e-06`** | **PASS** |
| `sentiment_macro_f1_ok` | `sentiment_macro_f1 >= 0.70` | **`0.7105`** (`BnSentMix` `N=240`: **`0.7293` F1** / `72.92%` acc, `p = 0.000999`) | **PASS** |
| `register_accuracy_ok` | `register_accuracy >= 0.80` | **`82.29%`** (`0.8229`, `N=192`) | **PASS** |
| `emotion_macro_f1_ok` | `emotion_macro_f1 >= 0.70` | **`0.7451`** (`N=192`, 7 classes) | **PASS** |
| `urgency_auroc_ok` | `urgency_auroc >= 0.80` | **`0.8588`** (`N=192`) | **PASS** |
| `cpu_1t_fast` | `cpu_1t_ms <= 15.0` ms/sample on 1 CPU thread | **`9.8744 ms`/sample** | **PASS** |

- **Paired Bootstrap Significance (`N = 432` overall / `N = 240` `BnSentMix`):** Shobdo Vibe v1.0 beats deterministic lexical fallback on overall accuracy (`72.92%` vs `63.66%`, `+9.26 pp`, `p = 0.002997`, 95% CI `[+3.01, +14.81] pp`) and surges **`+23.33 pp`** on noisy held-out `BnSentMix` (`72.92%` vs `49.58%`, `p = 0.000999`, 95% CI `[+15.00, +31.67] pp`).

---

## Training Data, Objective & Clean-Room Provenance

All training corpora are verified against [`data/provenance_registry.json`](../data/provenance_registry.json) (`Apache-2.0`, `MIT`, and `CC-BY-4.0` only; zero leaked evaluation overlaps):

| Source | License | Role in `EXP-VIBE-001` |
| :--- | :---: | :--- |
| `aplycaebous/BnSentMix` | `Apache-2.0` | Natural Bangla-English code-mixed sentiment supervision + isolated held-out split |
| `zmsali/bangla-dialect-normalization` | `Apache-2.0` | Vashantor 5-region Bangladeshi dialect examples for `regional_dialect` register training |
| `aplycaebous/BanglaTLit` | `MIT` | Romanized Banglish phrasing for `banglish` register classification |
| `ai4bharat/sangraha` | `CC-BY-4.0` | Clean standard Bangla prose (`cholit` register grounding) |
| `EXP-DISTILL-001` (`shobdo_distill_v1.tar.gz`) | `Apache-2.0` | Clean-room distilled `bn<->en` affect/register/urgency supervision (when present) |
| Split-Disjoint Clean-Room Anchors | `Apache-2.0` | Multi-head emotion, Sadhu register, negation-flip, and urgency calibration rows |

**Training Recipe (`scripts/autoresearch_vibe_v1.py`):** `9,000` steps (`batch_size=64` task-balanced across `28` `BnSentMix` + `24` compositional 4-head + `12` register corpus samples, `lr=1.4e-3 -> 3e-5` cosine decay with `450`-step warmup, `ema_decay=0.9985`, gradient clip `1.0`, `463.82 s` on NVIDIA L4), optimizing weighted multi-task cross-entropy (`1.2 * sentiment` + `1.6 * emotion` + `1.1 * register`, label smoothing `0.04`/`0.02`) plus masked `1.5 *` binary cross-entropy for continuous urgency (`urgency_logit`).

---

## Edge Deployment Snippets (Python & Browser/Node ESM)

### Python (`VibeONNX`)

```python
from shobdo_vibe import VibeONNX

# Uses web/models/shobdo-vibe-v1-int8.onnx when present + onnxruntime installed,
# or deterministic pure-Python lexical fallback otherwise.
vibe = VibeONNX("web/models", threads=1)

res = vibe.analyze("জরুরি সাহায্য দরকার! আমার বিকাশ অ্যাকাউন্ট হোল্ড হয়ে গেছে, খুব রাগ লাগছে!")
print(res["sentiment"], res["emotion"], res["register"], res["urgency_label"], res["fallback_mode"])

# Explicit pure-Python zero-dependency fallback mode
vibe_fb = VibeONNX(None, fallback_mode=True)
batch = vibe_fb.analyze_batch([
    "তাহারা প্রাতে গৃহে গমন করিয়া দুগ্ধ পান করিলেন।",
    "Ajke khub bhalo lagche, dhonnobad bhai!",
])
print([(r["register"], r["sentiment"]) for r in batch])
```

### Browser / Worker / Node ESM (`web/src/onnx_vibe.js`)

```javascript
import { VibeONNXEngine, encodeVibeText } from "./web/src/onnx_vibe.js";

const vibe = new VibeONNXEngine("./models", { allowFallback: true });
const out = await vibe.analyze("এই বাজে সেবা দেখে খুব রাগ হচ্ছে!");
console.log(out.sentiment, out.emotion, out.register, out.urgency_label);
```

HTTP / MCP integration follows the unified `ShobdoOmni` / `shobdo` serving architecture in `shobdo_vibe/runtime.py` and `web/src/onnx_vibe.js`.

---

## Known Operational Limits & Ethical Considerations

1. **Sequence Truncation (`max_len = 192` UTF-8 Bytes):** Inputs exceeding `190` UTF-8 bytes after NFC normalization are truncated before `[CLS]`/`[SEP]` wrapping (~55-65 Bengali script characters or ~180 ASCII characters); split multi-sentence call transcripts turn-by-turn before calling `VibeONNX`.
2. **Lexical Fallback vs Neural ONNX Calibration:** Pure-Python `analyze_vibe_lexical` provides deterministic zero-dependency triage for sarcasm-free Bangla, Banglish, Sadhu, and urgent messages, whereas subtle multi-clause irony or domain-specific dialect affect requires the trained INT8 ONNX checkpoint (`EXP-VIBE-001`).
3. **Human-in-the-Loop Escalation:** Emotion and urgency scores are intended to prioritize human support queues and soften automated TTS prosody, never for punitive automated credit, employment, or law-enforcement decisions.

---

## Artifact Manifest & SHA-256 Verification (`v1.0`, `EXP-VIBE-001`)

| File | Exact Size | Full SHA-256 Digest |
| :--- | ---: | :--- |
| `shobdo-vibe-v1-int8.onnx` | `2,991,181` B (`2.99 MB`) | `8baa068a12f2092bc32a707c415db3981c4b9fd5df4af646b8b66558f6e970b4` |
| `shobdo-vibe-meta.json` | `1,963` B (`1.92 KB`) | `994e532a2c7fc70a0d61e0e23f3c4ac3a75c20dcb5dd477a3c1b10154729498a` |

## License & Attribution

- **Model Weights & Code:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Clean-Room Corpora ([`data/provenance_registry.json`](../data/provenance_registry.json)):** `aplycaebous/BnSentMix` (Apache-2.0), `zmsali/bangla-dialect-normalization` (Apache-2.0), `aplycaebous/BanglaTLit` (MIT), and `ai4bharat/sangraha` (CC-BY-4.0).
