---
license: apache-2.0
language:
  - bn
  - en
library_name: onnx
pipeline_tag: audio-to-audio
tags:
  - bangla
  - bengali
  - onnx
  - int8
  - edge-ai
  - wasm
  - tts
  - asr
  - ocr
  - clean-room
  - text-to-speech
  - automatic-speech-recognition
  - text2text-generation
  - onnxruntime
base_model:
  - n4ze3m/tiny-voca
  - google/flan-t5-small
datasets:
  - SPRINGLab/IndicTTS_Bengali
  - SUST-CSE-Speech/SUBAK.KO
  - psdn-ai/bangla-10k
  - bengaliAI/Ben-10
  - fsicoli/common_voice_17_0
  - ai4bharat/Rasa
  - ai4bharat/indicvoices_r
  - ai4bharat/Shrutilipi
  - ai4bharat/Kathbath
  - ARTPARK-IISc/Vaani
  - google/fleurs
  - blabble-io/libritts_r
  - aplycaebous/BanglaTLit
  - zmsali/bangla-dialect-normalization
  - ai4bharat/Aksharantar
  - aplycaebous/BnSentMix
  - nahid-hub/BanglaGEC
  - mehedihasanbijoy/BanglaPRCorpus
  - ai4bharat/sangraha
  - ai4bharat/IndicCorpV2
  - HPLT/HPLT2.0_cleaned
  - shaoncsecu/BN-HTRd_Splitted
  - rifathridoy/bengali-ocr-synthetic
  - Reza2kn/bangla-ocr-double-benchmark
  - kawshikbuet17/bengali-telecom-customer-care-speech
  - kawshikbuet17/bengali-telecom-customer-care-speech-v2
  - akhikhan123/BanglaEnglishMixedAsrDataset
  - amithm3/shrutilipi
  - fsicoli/common_voice_22_0
  - google/fleurs-r
  - muhib-karim/shobdo-v3-asr-corpus
  - espnet/yodas3.1
  - ai4bharat/IndicVoices
metrics:
  - per
  - cer
  - wer
  - accuracy
  - chrf
  - bleu
model-index:
  - name: Shobdo v2.0.0
    results:
      - task:
          type: text-to-speech
          name: Bangla Multi-Locale TTS (Voice v2.0 Safe-INT8)
        dataset:
          name: IndicTTS_Bengali + SUBAK.KO Held-Out Test
          type: SPRINGLab/IndicTTS_Bengali
          split: test
        metrics:
          - name: "Voice v2.0 Pro-A Safe-INT8 BanglaASR PER (%)"
            type: per
            value: 5.0
          - name: "Voice v2.0 Lite Safe-INT8 BanglaASR PER (%)"
            type: per
            value: 6.02
          - name: "Human Studio Reference BanglaASR PER (%)"
            type: per
            value: 10.54
          - name: "Voice v2.0 Pro-A Matched-80 Safe-INT8 PER (%)"
            type: per
            value: 4.45
          - name: "Voice v2.0 Lite Matched-80 Safe-INT8 PER (%)"
            type: per
            value: 4.52
          - name: Voice v2.0 Pro-A INT8 minus FP32 PER Drift (pp)
            type: per_delta_pp
            value: -0.02
          - name: Voice v2.0 Lite CPU 1T Real-Time Factor
            type: rtf
            value: 50.2
          - name: Voice v2.0 Pro-A CPU 1T Real-Time Factor
            type: rtf
            value: 33.5
      - task:
          type: text2text-generation
          name: "Bangla 10-Mode Transliteration, Dialect & Repair (Sense v2.0 Pure-INT8)"
        dataset:
          name: "Vashantor 5-Region Dialect, BanglaTLit, BnSentMix & BanglaPR"
          type: zmsali/bangla-dialect-normalization
          split: test
        metrics:
          - name: "Vashantor 5-Region ID Accuracy (%)"
            type: accuracy
            value: 86.1
          - name: "Vashantor Dialect Normalization CER (%)"
            type: cer
            value: 17.78
          - name: "BanglaTLit Transliteration CER (%)"
            type: cer
            value: 14.6
          - name: "Code-Mix (<mix>) CER (%)"
            type: cer
            value: 13.14
          - name: "ASR Error Repair (<fix>) CER (%)"
            type: cer
            value: 5.44
          - name: "Punctuation Restoration (<punct>) CER (%)"
            type: cer
            value: 2.06
          - name: CPU 1T Decode Throughput (tok/s)
            type: throughput_tok_s
            value: 92.4
      - task:
          type: automatic-speech-recognition
          name: Streaming Bangla ASR (Ear FC22 v1.4 EXP-EAR-008)
        dataset:
          name: "SUBAK.KO (bn-BD), IndicTTS (bn-IN) & FLEURS-bn (320ms Streaming INT8)"
          type: SUST-CSE-Speech/SUBAK.KO
          split: test
        metrics:
          - name: "SUBAK.KO (bn-BD) Streaming Beam-8 CER (%)"
            type: cer
            value: 7.71
          - name: "SUBAK.KO (bn-BD) Streaming Beam-8 WER (%)"
            type: wer
            value: 20.83
          - name: "IndicTTS (bn-IN) Streaming Beam-8 CER (%)"
            type: cer
            value: 7.76
          - name: "FLEURS-bn Zero-Shot Streaming Beam-8 CER (%)"
            type: cer
            value: 30.18
          - name: CPU 1T 320ms Chunk Latency (ms)
            type: latency_ms
            value: 8.66
          - name: CPU 1T Real-Time Factor
            type: rtf
            value: 0.0274
      - task:
          type: image-to-text
          name: "Bangla Document & Wild-Camera OCR (Read v2.3 EXP-READ-006)"
        dataset:
          name: "UI, Multi-Font Printed, Synthetic, Wild Camera & BN-HTRd Handwritten"
          type: Reza2kn/bangla-ocr-double-benchmark
          split: test
        metrics:
          - name: "UI Screenshots INT8 CER (%)"
            type: cer
            value: 1.58
          - name: "Printed Multi-Font INT8 CER (%)"
            type: cer
            value: 1.81
          - name: "Synthetic Bangla OCR INT8 CER (%)"
            type: cer
            value: 2.1
          - name: "Wild Camera Printed INT8 CER (%)"
            type: cer
            value: 3.23
          - name: "BN-HTRd Real Handwritten INT8 CER (%)"
            type: cer
            value: 6.86
          - name: CPU 1T 10-Line Page Latency (ms)
            type: latency_ms
            value: 162.77
      - task:
          type: other
          name: "Cross-Modal Quantization & Adversarial Red-Team Audit"
        dataset:
          name: "Shobdo v2.0.0 10-Task Matched Quantization & 14-Category Red-Team Suite"
          type: shobdo-bench-v2
          split: audit
        metrics:
          - name: Matched 10-Task INT8 vs FP32 Permutation p-value
            type: p_value
            value: 0.820312
          - name: Matched 10-Task Mean INT8 minus FP32 Drift (pp)
            type: delta_pp
            value: -0.053
          - name: "Live ONNX Red-Team Pass Rate (%)"
            type: pass_rate_pct
            value: 100.0
---

# Shobdo `v2.0.0` - Clean-Room Apache-2.0 Bangla Edge-AI ONNX Suite

**Shobdo `v2.0.0`** is a unified, 100% clean-room **Apache-2.0** four-modality Bangla + Banglish Edge-AI ONNX suite covering **Voice TTS**, **Sense 10-Mode NLP**, **Ear Streaming ASR**, and **Read OCR** in **`7` universal INT8 ONNX shards (`96.77 MB` total; largest shard `26.97 MB < 30.00 MB`)** plus **`6` required metadata sidecars** (`341.22 KB`) + optional `shobdo-ear-lm-v1.json` (`259.27 KB`, `5,501` unigrams / `2,571` bigrams, `-1.01 pp` IndicTTS WER at `0.23 ms/utt`).

Every shipped shard uses standard ONNX opset 17 with **`0` `ConvInteger`**, **`0` `MatMulNBits`**, and **`0` SGM** training-only nodes across **`15,465` total graph ops** (`747` quant ops: `354` `DynamicQuantizeLinear` + `393` `MatMulInteger`), enabling identical binary execution on Python CPU, single-thread Browser WebAssembly (no `SharedArrayBuffer` / COOP / COEP headers required), Node.js, Android, and iOS.

- **Repository & Source:** [https://github.com/muhib-karim/shobdo](https://github.com/muhib-karim/shobdo)
- **Interactive Zero-Backend Browser Studio:** [https://muhib-karim.github.io/shobdo/](https://muhib-karim.github.io/shobdo/)
- **Hugging Face Hub Mirror:** [https://huggingface.co/muhib-karim/shobdo](https://huggingface.co/muhib-karim/shobdo)
- **Default 4-Modality Lite Bundle:** **`87.29 MB`** (`11.46x` smaller than `247M` BanglaT5 alone; `87.94 MB` with Pro-A Voice)

---

## 1. Four-Modality Model Suite (Live Telemetry)

| Modality | Shipped ONNX Shard(s) | Exact Size | CPU 1T Speed | Verified Held-Out Quality (`results/telemetry/*.json`) |
| :--- | :--- | ---: | :--- | :--- |
| **Voice v2.0 TTS**<br/>4 voices (`bn-IN` / `bn-BD`), 24 kHz | `shobdo-voice-v2-lite-int8.onnx`<br/>`shobdo-voice-v2-pro-int8.onnx` | **`8.82` / `9.48 MB`** | **`50.2x` / `33.5x`** RT | Pro **`5.00%`** / Lite **`6.02%`** PER (Human `10.54%`, `N=160`); matched-80 INT8 drift `+-0.02` / `+-0.07 pp` |
| **Sense v2.0 10-Mode NLP**<br/>`6x4` looped enc + 8L dec | `shobdo-sense-encoder-int8.onnx`<br/>`shobdo-sense-decoder-int8.onnx` | **`48.15 MB`**<br/>(`21.18` + `26.97`) | **`92.4 tok/s`** | 5-Region ID **`86.10%`** (record), `<punct>` **`2.06%`** CER, `<fix>` **`5.44%`** CER, BanglaTLit `14.60%`, Vashantor `17.78%` CER |
| **Ear FC22 `v1.4` Streaming ASR**<br/>`EXP-EAR-008`, `320 ms` chunks | `shobdo-ear-fc22-int8.onnx` | **`23.31 MB`**<br/>(`1.01 MB` cache RAM) | **`8.66 ms`** / chunk<br/>(**`0.0274`** RTF) | Beam-8 CER: SUBAK.KO **`7.71%`** (WER `20.83%`), IndicTTS **`7.76%`**, FLEURS-bn **`30.18%`**; stream parity `1.72e-05` |
| **Read `v2.3` Bangla OCR**<br/>`EXP-READ-006`, DBNet-Lite + SVTR | `shobdo-read-det-int8.onnx`<br/>`shobdo-read-rec-int8.onnx` | **`7.01 MB`**<br/>(`1.51` + `5.50`) | **`162.77 ms`** / 10-line page | CER: UI **`1.58%`**, Printed **`1.81%`** (Tess `12.46%`), Wild Camera **`3.23%`** (Tess `17.65%`), BN-HTRd **`6.86%`** (Tess `60.48%`) |

---

## 2. Quickstart

### Python SDK (Single-Thread Edge CPU)

```python
from pathlib import Path
from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX

models_dir = Path("web/models")  # or local snapshot of this Hugging Face repo
voice = VoiceONNX(models_dir / "shobdo-voice-v2-pro-int8.onnx", threads=1)
voice.speak_to_wav("ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে।", "out_bd.wav", voice="bd_female")

sense = SenseONNX(models_dir, threads=1)
print(sense.run("ami banglay gan gai", mode="<bn>"))
print(sense.run("তোর নাম কিতা?", mode="<dialect>"))

ear = EarONNX(models_dir / "shobdo-ear-fc22-int8.onnx", threads=1)
print(ear.transcribe(Path("out_bd.wav").read_bytes(), beam_size=8))

reader = ReadONNX(models_dir, threads=1)
print(reader.read_image("bangla_page.png"))
```

### JavaScript / TypeScript (`@shobdo/web` & `@shobdo/node`)

```ts
import { fetchAllowedMirror, parseManifestV2, resolveManifestVariant } from "@shobdo/web";
import { ShobdoLocalClient } from "@shobdo/node";

// 1. Fail-closed manifest parsing + SHA-256 verified Hugging Face Hub fetch (Browser / Node)
const manifestResp = await fetch("https://huggingface.co/muhib-karim/shobdo/resolve/main/manifest.v2.json");
const manifest = parseManifestV2(await manifestResp.json());
const voice = resolveManifestVariant(manifest, "voice", "v2-lite-int8");
for (const file of voice.files) {
  const url = voice.mirrorsByFile[file.filename][0];
  await fetchAllowedMirror(url, { expectedSha256: file.sha256 });
}

// 2. Or talk to the local OpenAI-compatible Shobdo daemon (zero cloud keys)
const client = new ShobdoLocalClient({ baseUrl: "http://127.0.0.1:8080" });
const wavBuf = await client.speakWav("আমি বাংলায় গান গাই।", "bd_female");
const bangla = await client.runSense("ami banglay gan gai", "<bn>");
```

### Docker & OpenAI-Compatible Local HTTP Server

```bash
# Launch the local non-root container (loopback 127.0.0.1:8080, read-only /models)
docker compose up --build
# Or start directly with Python:
shobdo serve --models-dir web/models --host 127.0.0.1 --port 8080

# Health check & OpenAI-compatible TTS (/v1/audio/speech) + ASR (/v1/audio/transcriptions)
curl -s http://127.0.0.1:8080/v1/health
curl -s http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"আমি বাংলায় গান গাই।","voice":"bd_female"}' \
  --output speech.wav
curl -s -X POST http://127.0.0.1:8080/v1/audio/transcriptions \
  -H "Content-Type: application/octet-stream" \
  -H "X-Shobdo-Language: bn" \
  --data-binary @speech.wav
```

---

## 3. Cryptographic SHA-256 & Universal ONNX Artifact Table

Verify every downloaded file with `sha256sum -c SHA256SUMS.txt`:

| Filename | Family (Type) | Exact Bytes | Size | Graph Ops (`ConvInt / NBits / SGM`) | Full SHA-256 Digest |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `shobdo-voice-v2-lite-int8.onnx` | `voice` (`ONNX`) | `8,824,154` | `8.82 MB` | `2,233` (`0 / 0 / 0`) | `eac613b6acdfe2fa09bd5f997296b0ff1741e7d85c457e84338fafd04ac45cc0` |
| `shobdo-voice-v2-pro-int8.onnx` | `voice` (`ONNX`) | `9,478,200` | `9.48 MB` | `2,801` (`0 / 0 / 0`) | `d7ef35a91e49db2d5f41f73839b051091c1a6dd20b8dc5e1af719ce26554d95c` |
| `shobdo-sense-encoder-int8.onnx` | `sense` (`ONNX`) | `21,179,183` | `21.18 MB` | `4,824` (`0 / 0 / 0`) | `24667a2ef795c3f38a369c7f21d9c2bac2604b68dc628ed4bb1c49bbc85c1d80` |
| `shobdo-sense-decoder-int8.onnx` | `sense` (`ONNX`) | `26,972,332` | `26.97 MB` | `2,287` (`0 / 0 / 0`) | `18b816c8cab1d72fa61102a600eeb3f097b899ebf4e5e9476bad9bb9baab38cc` |
| `shobdo-ear-fc22-int8.onnx` | `ear` (`ONNX`) | `23,306,086` | `23.31 MB` | `2,802` (`0 / 0 / 0`) | `67e1f130f4417a85f4e35056cafd88909cab18a5b91abfa2322c40dbc92c08ca` |
| `shobdo-read-det-int8.onnx` | `read` (`ONNX`) | `1,505,779` | `1.51 MB` | `105` (`0 / 0 / 0`) | `62b66c7526c632538c66fff6af61fb3c0a976dba0bb7e0781b16b6eecdba5e43` |
| `shobdo-read-rec-int8.onnx` | `read` (`ONNX`) | `5,501,353` | `5.50 MB` | `413` (`0 / 0 / 0`) | `46a7440f0abb2ee1fdeaa9fda6ff9b6a999b8f555ea4b2cd1ae729a532cf9387` |
| `shobdo-voice-v2-lite-int8.json` | `voice` (`JSON`) | `1,804` | `1.76 KB` | `metadata` | `d01d70499eabf2705830f1a9e331966954d7c0324331d2692597363e034ebf00` |
| `shobdo-voice-v2-pro-int8.json` | `voice` (`JSON`) | `1,801` | `1.76 KB` | `metadata` | `f8256177d7dd3366c6a2293f8aaf971f4572fefe71b52f1be74363da11d1b5c3` |
| `shobdo-sense-tokenizer.json` | `sense` (`JSON`) | `313,179` | `305.84 KB` | `metadata` | `968e2e0d562df433e5aa50b99069aa6de8ff3f3a888a7e19b9ad86e5cb4b0d10` |
| `shobdo-sense-meta.json` | `sense` (`JSON`) | `4,719` | `4.61 KB` | `metadata` | `808d54eb23f0d7a002923706348d24f747f18166ff296dc6867898d16ff264c6` |
| `shobdo-ear-meta.json` | `ear` (`JSON`) | `25,652` | `25.05 KB` | `metadata` | `a3f263d3f0618f6073ac6d27fc8e0cc236534129a4aae90cf858f6cd1350d1a9` |
| `shobdo-read-meta.json` | `read` (`JSON`) | `2,256` | `2.20 KB` | `metadata` | `73bf94d4f51cf7860fa87d55cc5b1637661015ad07f60dff8c34635310dbb7b7` |
| `shobdo-ear-lm-v1.json` | `ear` (`optional LM`) | `265,489` | `259.27 KB` | `bigram LM` | `66b027e1ae03ece2b1ef4834469746b452307a802002b8d5537c358d4b6dd7d8` |

---

## 4. Red-Team Audit, Quantization Fidelity & Clean-Room Provenance

- **10-Category Adversarial Bangla Red-Team Suite (`results/telemetry/redteam_audit_v1.json`):** **`149/149`** cases passed (**`100.0%`** across `14/14` categories, mode `live_onnx`, **`0` advisories**).
- **Matched FP32-vs-INT8 Statistical Audit (`results/telemetry/statistical_audit_v1.json`):** Across **`10` matched tasks**, exact permutation **`p = 0.8203`**, mean INT8 - FP32 delta **`-0.053 pp`** (95% bootstrap CI `[-0.274, +0.105] pp`), worst-case drift **`0.94 pp <= 0.50 pp`**.
- **54-Experiment AutoResearch Provenance (`autoresearch/results.tsv`):** **`54` fixed-budget experiments** (`29 KEEP`, `23 DISCARD`, `2 BASELINE`, `0 CRASH`; `80.427` GPU-hours), producing the shipped frontiers including Ear `v1.4` (`EXP-EAR-008`) and Read `v2.3` (`EXP-READ-006`).
- **Clean-Room SPDX Provenance (`data/provenance_registry.json`):** Strict allowlist (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `OFL-1.1`) covering **`35` verified datasets**, **`33` verified base/teacher/eval models**, and **`1` OFL font pack**, with **`25` blocked non-commercial / copyleft sources** and **`0` data leakage violations**.

---

## 5. Citation

```bibtex
@software{karim2026shobdo,
  author = {Karim, Muhib},
  title = {Shobdo: Compact Open-Source Bangla Speech and Script Intelligence on the Edge},
  year = {2026},
  license = {Apache-2.0},
  url = {https://github.com/muhib-karim/shobdo}
}
```
