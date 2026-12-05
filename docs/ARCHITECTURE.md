# Shobdo Architecture

Shobdo ships two compact, independently usable Apache-2.0 neural models engineered specifically for single-thread CPU / WebAssembly execution inside a browser tab (and on Android mobile CPUs).

```mermaid
flowchart LR
    IN["User input<br/>(Banglish / Code-Mix / Regional Dialect / Noisy Bangla)"] --> SFE
    SFE["Sense Front-End (JS &amp; Python 1:1)<br/>187-char vocab + 20-dim articulatory vector"] --> ENC
    ENC["Shobdo Sense Encoder (~10 MiB INT8)<br/>3x4 Looped Transformer+Conv (12 eff. layers)<br/>+ precomputed cross-attn K/V"] --> DEC
    DEC["Shobdo Sense Decoder (~28 MiB INT8)<br/>8-layer KV-cached Flan-T5-small<br/>8,192 bilingual SentencePiece vocab"] --> OUT_TXT["Clean Bangla / Mixed BN+EN /<br/>Region + Standard Bangla + EN Gloss"]
    OUT_TXT --> VFE["Voice Phonology Front-End (JS &amp; Python 1:1)<br/>Schwa deletion (অ-লোপ) · Vowel harmony (অ→ও)<br/>Conjunct/Phala assimilation · Hayes-Lahiri weight"]
    VFE --> VMOD["Shobdo Voice (~19 MB ONNX, 4.53M params)<br/>4-blk Encoder → Duration → 2-blk Prosody<br/>→ 5-blk Acoustic → Source-Filter DSP + Bangla Polish"]
    VMOD --> WAV["24 kHz Mono Audio<br/>100% local in browser"]
```

## 1. Shobdo Voice (4.53M params, ~19 MB ONNX)

- **Origin & Transplant:** Derived from `n4ze3m/tiny-voca` (Apache-2.0) using the lookup-table transplant method pioneered by `77ethers/alpa` (Apache-2.0), redesigned for Standard Colloquial Bengali:
  - **46-symbol Bengali phoneme inventory** (`7` oral vowels `O o a i u e E`, `2` diphthongs `oi ou`, `7` nasalized vowels `O~..E~`, `20` consonants with aspirates decomposed as `stop + h`).
  - **Articulatory seeding for English-absent contrasts:**
    - Retroflex stops `ট` (`w`), `ড` (`q`): `0.70 × dental + 0.30 × ɹ`
    - Retroflex flap `ড়` (`R`): `0.60 × ɾ + 0.40 × ɹ`
    - Nasalized vowels (`ঁ`): `0.75 × oral_vowel + 0.25 × ŋ`
  - **Prosodic prominence (Hayes & Lahiri 1991):** Word-initial syllable prominence + closed-syllable weight mapped directly into `tiny-voca`'s 3-level stress table.
  - **No neural vocoder:** A 25,862-parameter source-filter head predicts complex cepstra shaping a band-limited pulse train and breath noise, paired with zero-retrain **Bangla DSP `Polish`** to remove metallic harmonic buzz from sibilants (`শ/ষ/স`) and affricates (`চ`).
- **Bit-for-bit Python ↔ JS Parity:** `shobdo_voice/text.py` and `web/src/phonology.js` are verified in CI (`scripts/verify_js_parity.py`) to produce identical token IDs and prosodic weights.

## 2. Shobdo Sense (~39M params, ~38–40 MiB INT8 ONNX)

- **Character + Articulatory Looped Encoder:** Avoids subword fragmentation on messy Banglish (`bhalobashi` / `valobasi`) and noisy Bengali ASR output by reading raw canonical characters augmented with 20 binary script & articulatory features through 3 Transformer+Conv layers looped 4 times (12 effective layers, input-injection residual, RoPE).
- **Precomputed Cross-Attention + KV-Cached Flan-T5 Decoder:** `shobdo-sense-encoder-int8.onnx` precomputes all 8 decoder layers' cross-attention K/V projections once per utterance; `shobdo-sense-decoder-int8.onnx` runs single-step KV-cached greedy decoding with an 8,192-token bilingual Bangla+English SentencePiece vocabulary.
- **Four Explicit Control Modes:** `<bn>` (Banglish → Standard Bangla), `<mix>` (Code-Mixed BN+EN preservation, aligned with `Rambler-Bangla`), `<dialect>` (5 Bangladeshi regional dialects → Region + Standard Bangla + English gloss), and `<fix>` (noisy dictation/spelling repair).
- **Zero-Server Browser Hosting:** Every exported `.onnx` file stays under 30 MB, served directly from GitHub Pages with browser Cache API persistence and zero CORS issues.
