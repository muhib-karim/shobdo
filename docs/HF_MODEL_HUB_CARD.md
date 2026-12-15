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
metrics:
  - per
  - cer
  - wer
  - accuracy
  - chrf
  - bleu
model-index:
  - name: Shobdo v1.0.0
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
            value: 22.91
          - name: "Voice v2.0 Lite Matched-80 Safe-INT8 PER (%)"
            type: per
            value: 23.03
          - name: Voice v2.0 Pro-A INT8 minus FP32 PER Drift (pp)
            type: per_delta_pp
            value: 0.03
          - name: Voice v2.0 Lite CPU 1T Real-Time Factor
            type: rtf
            value: 43.7
          - name: Voice v2.0 Pro-A CPU 1T Real-Time Factor
            type: rtf
            value: 29.7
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
            value: 86.0
          - name: "Vashantor Dialect Normalization CER (%)"
            type: cer
            value: 18.17
          - name: "BanglaTLit Transliteration CER (%)"
            type: cer
            value: 16.41
          - name: "Code-Mix (<mix>) CER (%)"
            type: cer
            value: 17.09
          - name: "ASR Error Repair (<fix>) CER (%)"
            type: cer
            value: 5.52
          - name: "Punctuation Restoration (<punct>) CER (%)"
            type: cer
            value: 2.32
          - name: CPU 1T Decode Throughput (tok/s)
            type: throughput_tok_s
            value: 90.2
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
          name: "Bangla Document & Wild-Camera OCR (Read v2.2 EXP-READ-005)"
        dataset:
          name: "UI, Multi-Font Printed, Synthetic, Wild Camera & BN-HTRd Handwritten"
          type: Reza2kn/bangla-ocr-double-benchmark
          split: test
        metrics:
          - name: "UI Screenshots INT8 CER (%)"
            type: cer
            value: 1.57
          - name: "Printed Multi-Font INT8 CER (%)"
            type: cer
            value: 1.87
          - name: "Synthetic Bangla OCR INT8 CER (%)"
            type: cer
            value: 3.47
          - name: "Wild Camera Printed INT8 CER (%)"
            type: cer
            value: 3.96
          - name: "BN-HTRd Real Handwritten INT8 CER (%)"
            type: cer
            value: 16.02
          - name: CPU 1T 10-Line Page Latency (ms)
            type: latency_ms
            value: 131.1
      - task:
          type: other
          name: "Cross-Modal Quantization & Adversarial Red-Team Audit"
        dataset:
          name: "Shobdo v1.0.0 10-Task Matched Quantization & 10-Category Red-Team Suite"
          type: shobdo-bench-v2
          split: audit
        metrics:
          - name: Matched 10-Task INT8 vs FP32 Permutation p-value
            type: p_value
            value: 0.476562
          - name: Matched 10-Task Mean INT8 minus FP32 Drift (pp)
            type: delta_pp
            value: 0.031
          - name: "Live ONNX Red-Team Pass Rate (%)"
            type: pass_rate_pct
            value: 100.0
---

# Shobdo `v1.0.0` - Clean-Room Apache-2.0 Bangla Edge-AI ONNX Suite

**Shobdo `v1.0.0`** is a unified, 100% clean-room **Apache-2.0** four-modality Bangla + Banglish Edge-AI ONNX suite covering **Voice TTS**, **Sense 10-Mode NLP**, **Ear Streaming ASR**, and **Read OCR** in **`7` universal INT8 ONNX shards (`96.71 MB` total; largest shard `26.97 MB < 30.00 MB`)** plus **`6` required metadata sidecars** (`345.83 KB`) + optional `shobdo-ear-lm-v1.json` (`259.27 KB`, `5,501` unigrams / `2,571` bigrams, `-1.01 pp` IndicTTS WER at `0.23 ms/utt`).

Every shipped shard uses standard ONNX opset 17 with **`0` `ConvInteger`**, **`0` `MatMulNBits`**, and **`0` SGM** training-only nodes across **`15,435` total graph ops** (`777` quant ops: `369` `DynamicQuantizeLinear` + `408` `MatMulInteger`), enabling identical binary execution on Python CPU, single-thread Browser WebAssembly (no `SharedArrayBuffer` / COOP / COEP headers required), Node.js, Android, and iOS.

- **Repository & Source:** [https://github.com/muhib-karim/shobdo](https://github.com/muhib-karim/shobdo)
- **Interactive Zero-Backend Browser Studio:** [https://muhib-karim.github.io/shobdo/](https://muhib-karim.github.io/shobdo/)
- **Hugging Face Hub Mirror:** [https://huggingface.co/muhib-karim/shobdo](https://huggingface.co/muhib-karim/shobdo)
- **Default 4-Modality Lite Bundle:** **`86.76 MB`** (`11.53x` smaller than `247M` BanglaT5 alone; `87.58 MB` with Pro-A Voice)

---

## 1. Four-Modality Model Suite (Live Telemetry)

| Modality | Shipped ONNX Shard(s) | Exact Size | CPU 1T Speed | Verified Held-Out Quality (`results/telemetry/*.json`) |
| :--- | :--- | ---: | :--- | :--- |
| **Voice v2.0 TTS**<br/>4 voices (`bn-IN` / `bn-BD`), 24 kHz | `shobdo-voice-v2-lite-int8.onnx`<br/>`shobdo-voice-v2-pro-int8.onnx` | **`9.13` / `9.95 MB`** | **`43.7x` / `29.7x`** RT | Pro **`5.00%`** / Lite **`6.02%`** PER (Human `10.54%`, `N=160`); matched-80 INT8 drift `+0.03` / `+0.08 pp` |
| **Sense v2.0 10-Mode NLP**<br/>`6x4` looped enc + 8L dec | `shobdo-sense-encoder-int8.onnx`<br/>`shobdo-sense-decoder-int8.onnx` | **`48.13 MB`**<br/>(`21.16` + `26.97`) | **`90.2 tok/s`** | 5-Region ID **`86.00%`** (record), `<punct>` **`2.32%`** CER, `<fix>` **`5.52%`** CER, BanglaTLit `16.41%`, Vashantor `18.17%` CER |
| **Ear FC22 `v1.4` Streaming ASR**<br/>`EXP-EAR-008`, `320 ms` chunks | `shobdo-ear-fc22-int8.onnx` | **`23.31 MB`**<br/>(`1.01 MB` cache RAM) | **`8.66 ms`** / chunk<br/>(**`0.0274`** RTF) | Beam-8 CER: SUBAK.KO **`7.71%`** (WER `20.83%`), IndicTTS **`7.76%`**, FLEURS-bn **`30.18%`**; stream parity `1.72e-05` |
| **Read `v2.2` Bangla OCR**<br/>`EXP-READ-005`, DBNet-Lite + SVTR | `shobdo-read-det-int8.onnx`<br/>`shobdo-read-rec-int8.onnx` | **`6.19 MB`**<br/>(`1.51` + `4.69`) | **`131.10 ms`** / 10-line page | CER: UI **`1.57%`**, Printed **`1.87%`** (Tess `14.91%`), Wild Camera **`3.96%`** (Tess `21.69%`), BN-HTRd **`16.02%`** (Tess `60.48%`) |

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
| `shobdo-voice-v2-lite-int8.onnx` | `voice` (`ONNX`) | `9,130,998` | `9.13 MB` | `2,297` (`0 / 0 / 0`) | `2946f113640dabec5bfba4ae7adc8b9b9293a126f29de97d2a49a0371226ff96` |
| `shobdo-voice-v2-pro-int8.onnx` | `voice` (`ONNX`) | `9,947,394` | `9.95 MB` | `2,833` (`0 / 0 / 0`) | `6906382c533032c41e6b5534f85f6d8fd27d6657b0e0e92eff33180ced56ec2f` |
| `shobdo-sense-encoder-int8.onnx` | `sense` (`ONNX`) | `21,157,960` | `21.16 MB` | `4,770` (`0 / 0 / 0`) | `50a59fad971c9550c1cf7146dc32755a5bccb149416423161f85f98425a4858e` |
| `shobdo-sense-decoder-int8.onnx` | `sense` (`ONNX`) | `26,973,260` | `26.97 MB` | `2,287` (`0 / 0 / 0`) | `5967d669c41f941aef7eb874ee1397c67a7ecc0b83686743a55b3179f7a1b3a3` |
| `shobdo-ear-fc22-int8.onnx` | `ear` (`ONNX`) | `23,306,086` | `23.31 MB` | `2,802` (`0 / 0 / 0`) | `67e1f130f4417a85f4e35056cafd88909cab18a5b91abfa2322c40dbc92c08ca` |
| `shobdo-read-det-int8.onnx` | `read` (`ONNX`) | `1,505,779` | `1.51 MB` | `105` (`0 / 0 / 0`) | `62b66c7526c632538c66fff6af61fb3c0a976dba0bb7e0781b16b6eecdba5e43` |
| `shobdo-read-rec-int8.onnx` | `read` (`ONNX`) | `4,688,969` | `4.69 MB` | `341` (`0 / 0 / 0`) | `79b642540b5da74a0ac39317363162976df8af7785beb37677c0ebf6fdab5457` |
| `shobdo-voice-v2-lite-int8.json` | `voice` (`JSON`) | `1,694` | `1.65 KB` | `metadata` | `d9488af5839c14865343e9c45ad14b9490eca3673c14c4c6fe5fcf4c79e2185b` |
| `shobdo-voice-v2-pro-int8.json` | `voice` (`JSON`) | `1,692` | `1.65 KB` | `metadata` | `f0b556635a6f63b7a369862e9c28937b2500457aa08e288d61f5001a29e3561c` |
| `shobdo-sense-tokenizer.json` | `sense` (`JSON`) | `318,266` | `310.81 KB` | `metadata` | `adf28a4352b15cbd2a311264a8fad0f7a4f4be3a985ea1e9836e6228c84fa4fe` |
| `shobdo-sense-meta.json` | `sense` (`JSON`) | `4,610` | `4.50 KB` | `metadata` | `aa4b4bde50ffe3b8449df5da2742ff243c7913d3ae3e35f3750c38d5012b53fa` |
| `shobdo-ear-meta.json` | `ear` (`JSON`) | `25,652` | `25.05 KB` | `metadata` | `a3f263d3f0618f6073ac6d27fc8e0cc236534129a4aae90cf858f6cd1350d1a9` |
| `shobdo-read-meta.json` | `read` (`JSON`) | `2,214` | `2.16 KB` | `metadata` | `6190edcddd4155180e3b81731b852613d85da16e53eebe8f7208a6d73a2a1ff6` |
| `shobdo-ear-lm-v1.json` | `ear` (`optional LM`) | `265,489` | `259.27 KB` | `bigram LM` | `66b027e1ae03ece2b1ef4834469746b452307a802002b8d5537c358d4b6dd7d8` |

---

## 4. Red-Team Audit, Quantization Fidelity & Clean-Room Provenance

- **10-Category Adversarial Bangla Red-Team Suite (`results/telemetry/redteam_audit_v1.json`):** **`119/119`** cases passed (**`100.0%`** across `10/10` categories, mode `live_onnx`, **`0` advisories**).
- **Matched FP32-vs-INT8 Statistical Audit (`results/telemetry/statistical_audit_v1.json`):** Across **`10` matched tasks**, exact permutation **`p = 0.4766`**, mean INT8 - FP32 delta **`+0.031 pp`** (95% bootstrap CI `[-0.038, +0.107] pp`), worst-case drift **`0.28 pp <= 0.50 pp`**.
- **27-Experiment AutoResearch Provenance (`autoresearch/results.tsv`):** **`27` fixed-budget experiments** (`13 KEEP`, `12 DISCARD`, `2 BASELINE`, `0 CRASH`; `49.791` GPU-hours), producing the shipped frontiers including Ear `v1.4` (`EXP-EAR-008`) and Read `v2.2` (`EXP-READ-005`).
- **Clean-Room SPDX Provenance (`data/provenance_registry.json`):** Strict allowlist (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `OFL-1.1`) covering **`26` verified datasets**, **`11` verified base/teacher/eval models**, and **`1` OFL font pack**, with **`25` blocked non-commercial / copyleft sources** and **`0` data leakage violations**.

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
