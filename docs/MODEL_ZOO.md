# Shobdo v1.0.0 Model Zoo & Production Artifact Specification

<p align="center">
  <img src="https://img.shields.io/badge/Release-v1.0.0_(Schema_v2)-0E6B50?style=flat-square" alt="Release v1.0.0 Schema v2" />
  <img src="https://img.shields.io/badge/License-Apache--2.0_(Clean--Room)-0E6B50?style=flat-square" alt="Apache-2.0 Clean-Room" />
  <img src="https://img.shields.io/badge/Shipped_ONNX_Suite-7_Shards_%7C_97.52_MB_Total-1D4ED8?style=flat-square" alt="7 Shards 97.52 MB Total" />
  <img src="https://img.shields.io/badge/Max_Shard-26.97_MB_(%3C30_MB_Gate)-1D4ED8?style=flat-square" alt="Max Shard 26.97 MB" />
  <img src="https://img.shields.io/badge/Universal_Ops-0_ConvInteger_%7C_0_MatMulNBits_%7C_0_SGM-0E6B50?style=flat-square" alt="0 ConvInteger 0 MatMulNBits 0 SGM" />
  <img src="https://img.shields.io/badge/INT8_vs_FP32_Perm-p_%3D_0.6172_(%2B0.022_pp)-9A5B13?style=flat-square" alt="INT8 vs FP32 Perm p = 0.6172" />
  <img src="https://img.shields.io/badge/Red--Team_Audit-119%2F119_Live_%7C_0_Advisories-0E6B50?style=flat-square" alt="Red-Team 119/119 Live 0 Advisories" />
</p>

**Shobdo Model Zoo** is the authoritative cryptographic artifact specification, quantization fidelity audit, CPU thread-scaling profile, and deployment budget guide for **Shobdo `v1.0.0`** (four clean-room **Apache-2.0** Bangla Edge-AI engines: **Voice v2.0 TTS**, **Sense v2.0 10-Mode NLP**, **Ear FC22 v1.4 Streaming ASR** + optional `KN3-LM v2`, and **Read v2.3 Bangla OCR**, plus optional Modality #5 **Shobdo Pulse v1.0** `256.59 KB` streaming VAD). All shipped frontiers are backed by our **`29`-experiment** fixed-budget AutoResearch ledger ([`autoresearch/results.tsv`](../autoresearch/results.tsv) / [`docs/AUTORESEARCH_LOG.md`](AUTORESEARCH_LOG.md): `15 KEEP`, `12 DISCARD`, `2 BASELINE`, `0 CRASH`), capturing **Ear FC22 v1.4 (`EXP-EAR-008` + `EXP-EAR-011`)**, **Read v2.3 (`EXP-READ-006`)**, and **Pulse v1.0 (`EXP-VAD-001`)** inside the strict `< 30 MB` universal ONNX shard cap.

Every SHA-256 digest, byte count, operator count, spectral weight statistic, thread-scaling latency, and held-out benchmark figure below is grounded 100% in live committed manifests and telemetry:
[`web/models/manifest.v2.json`](../web/models/manifest.v2.json),
[`shobdo/registry.v2.json`](../shobdo/registry.v2.json),
[`results/telemetry/interp_deep_v1.json`](../results/telemetry/interp_deep_v1.json),
[`results/telemetry/statistical_audit_v1.json`](../results/telemetry/statistical_audit_v1.json),
[`results/telemetry/ear_lm_rescore_v1.json`](../results/telemetry/ear_lm_rescore_v1.json),
[`results/telemetry/ear_kn_lm_eval_v1.json`](../results/telemetry/ear_kn_lm_eval_v1.json),
[`results/telemetry/redteam_audit_v1.json`](../results/telemetry/redteam_audit_v1.json),
[`results/telemetry/voice_v2.json`](../results/telemetry/voice_v2.json),
[`results/telemetry/voice_v2_reeval.json`](../results/telemetry/voice_v2_reeval.json),
[`results/telemetry/sense_v2.json`](../results/telemetry/sense_v2.json),
[`results/telemetry/ear_v1.json`](../results/telemetry/ear_v1.json), and
[`results/telemetry/read_v1.json`](../results/telemetry/read_v1.json).
Drift against any SHA-256 hash, byte size, `< 30 MB` cap, or telemetry number fails closed in CI via [`tests/test_model_zoo.py`](../tests/test_model_zoo.py).

---

## 1. Complete Artifact Registry & Cryptographic SHA-256 Manifest

### 1.1 Release-Wide Edge & Operator Invariants

Every shipped `v1.0.0` ONNX shard satisfies six fail-closed deployment gates enforced by `shobdo doctor`, `shobdo.ModelHub`, `web/src/model_store.js`, `ShobdoModelManager.kt`, and [`eval/redteam_suite.py`](../eval/redteam_suite.py):

| Release Invariant | Verified Live Value | Source Telemetry / Gate |
| :--- | :--- | :--- |
| **Shipped v1.0.0 ONNX Shards** | **7 shards** (`97,522,830 B` / **`97.52 MB`** / `93.01 MiB`) | `manifest.v2.json`, `registry.v2.json`, `interp_deep_v1.json` |
| **Hard Per-File Edge Cap** | **`< 30,000,000 B`** (`30.00 MB`); largest shard **`26,973,260 B`** (**`26.97 MB`**, `3.03 MB` headroom) | `all_under_30mb: true` |
| **Universal ONNX Runtime Ops** | IR `8`, Opset `17`; **`15,507`** graph ops; **`785`** quant ops (`373` `DynamicQuantizeLinear` + `412` `MatMulInteger`) | `interp_deep_v1.json`, `redteam_audit_v1.json` |
| **Forbidden Legacy / NPU-Locked Ops** | **`0` `ConvInteger`**, **`0` `MatMulNBits`**, **`0` SGM** training-only nodes across all 7 shards | `zero_conv_integer: true`, `sgm_nodes: 0` |
| **Total ONNX Initializer Parameters** | **`78,226,063`** (`78.23M`) across all 7 shipped graphs | `interp_deep_v1.json` (`total_parameters`) |
| **Spectral & Dynamic Range Profile** | Mean effective rank **`80.40%-87.87%`** (`80.4%-87.9%`); peak FP32-retained DSP dynamic range **`137.1 dB`** | `interp_deep_v1.json` (8-bit ceiling `48.16 dB`) |
| **Required Metadata Sidecars** | **6 JSON files** (`354,170 B` / `0.35 MB`) with locked `frontend_fingerprint` hashes | `manifest.v2.json`, `registry.v2.json` |
| **Optional Clean-Room Ear LM Sidecars** | **2 files:** `shobdo-ear-kn3-lm.json.gz` (**`1,321,901 B`** / **`1,290.92 KB`** / `1.29 MB`, `EXP-EAR-011` `KN3-LM v2`) + `shobdo-ear-lm-v1.json` (**`265,489 B`** / **`259.27 KB`** `< 300 KB`, `EXP-EAR-006` compact bigram); both **`0` leakage** | `ear_kn_lm_eval_v1.json` (`EXP-EAR-011`), `ear_lm_rescore_v1.json` (`EXP-EAR-006`) |
| **Mirrors & Integrity Verification** | Dual HTTPS allowlist (`github.com` release `v1.0.0` + `huggingface.co/muhib-karim/shobdo`) with atomic `.part` + SHA-256 | [`shobdo/hub.py`](../shobdo/hub.py) |

### 1.2 Shipped `v1.0.0` ONNX Shards (7 Files)

All 7 ONNX shards are verified bit-for-bit on disk (`web/models/`), in [`web/models/manifest.v2.json`](../web/models/manifest.v2.json), and in [`shobdo/registry.v2.json`](../shobdo/registry.v2.json). Parameter counts list exact ONNX initializer parameters from `interp_deep_v1.json` (notes below reconcile training-graph parameter counts where training-only heads such as Read `SGMHead` are stripped at export).

| Shard Filename (`web/models/`) | Family / Variant | Exact Bytes | Size (MB) | ONNX Params | Graph Ops | Quant Ops (`DQL`+`MMI`) | `ConvInt` / `NBits` / `SGM` | Mean Eff. Rank | Peak Weight DR (dB) | SHA-256 Prefix (`16` hex) & Quant Policy |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :--- |
| `shobdo-voice-v2-lite-int8.onnx` | `voice:v2-lite-int8` | `9,130,998` | **9.13** | `3,967,071` | `2,297` | `98` (`49`+`49`) | `0 / 0 / 0` | `83.41%` | **`137.1 dB`** | `2946f113640dabec` (Safe-INT8; 6 DSP ops FP32) |
| `shobdo-voice-v2-pro-int8.onnx` | `voice:v2-pro-int8` | `9,947,394` | **9.95** | `4,638,067` | `2,833` | `102` (`51`+`51`) | `0 / 0 / 0` | `83.40%` | **`137.1 dB`** | `6906382c533032c4` (Safe-INT8; 6 DSP ops FP32) |
| `shobdo-sense-encoder-int8.onnx` | `sense:v2-pure-int8` | `21,157,960` | **21.16** | `19,087,360` | `4,770` | `211` (`98`+`113`) | `0 / 0 / 0` | **`87.87%`** | `51.74 dB` | `50a59fad971c9550` (Pure-INT8 6x4 looped enc) |
| `shobdo-sense-decoder-int8.onnx` | `sense:v2-pure-int8` | `26,973,260` | **26.97** | `26,325,505` | `2,287` | `122` (`49`+`73`) | `0 / 0 / 0` | `81.93%` | `61.93 dB` | `5967d669c41f941a` (Pure-INT8 + tied `tgt_emb`) |
| `shobdo-ear-fc22-int8.onnx` | `ear:fc22-int8` | `23,306,086` | **23.31** | `20,672,385` | `2,802` | `226` (`113`+`113`) | `0 / 0 / 0` | **`80.40%`** | `65.20 dB` | `67e1f130f4417a85` (Selective INT8; FP32 CTC/conv) |
| `shobdo-read-det-int8.onnx` | `read:v1-int8` / `default` | `1,505,779` | **1.51** | `372,961` | `105` | `0` (`0`+`0`) | `0 / 0 / 0` | `86.18%` | `59.27 dB` | `62b66c7526c63253` (FP32 DBNet-Lite Conv2d FPN) |
| `shobdo-read-rec-int8.onnx` | `read:v1-int8` / `default` | `5,501,353` | **5.50** | `3,162,714` | `413` | `26` (`13`+`13`) | `0 / 0 / 0` | `82.06%` | `59.57 dB` | `46a7440f0abb2ee1` (Selective INT8; `SGMHead` stripped) |
| **Total / Envelope (All 7 Shards)** | **4 Modalities (`v1.0.0`)** | **`97,522,830`** | **`97.52`** | **`78,226,063`** | **`15,507`** | **`785` (`373`+`412`)** | **`0 / 0 / 0`** | **`80.4%-87.9%`** | **`137.1 dB`** | **Max shard `26.97 MB < 30.00 MB` cap** |

*Parameter count provenance notes:* PyTorch training checkpoints report `3,967,933` (Voice Lite), `4,640,469` (Voice Pro-A SF+), `45,257,734` (combined Sense v2.0 before encoder/decoder ONNX split + quantization scale initializers), `20,557,185` (Ear FC22), `375,313` (Read Det), and `2,712,108` (Read Rec including the training-only `SGMHead` stripped before ONNX export, leaving `2,373,714` inference parameters in `shobdo-read-rec-int8.onnx`).

### 1.3 Required `v1.0.0` JSON Metadata Sidecars (6 Files)

Every ONNX runtime loader requires its paired metadata JSON sidecar(s) verified against exact byte size, SHA-256 digest, and `frontend_fingerprint`:

| Sidecar Filename (`web/models/`) | Family | Exact Bytes | Size (KB) | Schema / Contract Contents | Full SHA-256 Digest |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `shobdo-voice-v2-lite-int8.json` | `voice` | `1,694` | `1.65` | 67-sym schema v2, 4 voices (`bn-IN`/`bn-BD`), DSP Polish, `fp=ebda3248...` | `d9488af5839c14865343e9c45ad14b9490eca3673c14c4c6fe5fcf4c79e2185b` |
| `shobdo-voice-v2-pro-int8.json` | `voice` | `1,692` | `1.65` | 67-sym schema v2, 4 voices (`bn-IN`/`bn-BD`), DSP Polish, `fp=ebda3248...` | `f0b556635a6f63b7a369862e9c28937b2500457aa08e288d61f5001a29e3561c` |
| `shobdo-sense-tokenizer.json` | `sense` | `318,266` | `310.81` | 8,192-piece SentencePiece target subword vocabulary | `adf28a4352b15cbd2a311264a8fad0f7a4f4be3a985ea1e9836e6228c84fa4fe` |
| `shobdo-sense-meta.json` | `sense` | `4,610` | `4.50` | 197-char + 20-dim articulatory frontend, 10 modes, `fp=c843a595...` | `aa4b4bde50ffe3b8449df5da2742ff243c7913d3ae3e35f3750c38d5012b53fa` |
| `shobdo-ear-meta.json` | `ear` | `25,652` | `25.05` | 1,025-piece CTC vocab, 16 kHz 80-bin mel / 32-frame streaming config, `EXP-EAR-008` v1.4 | `a3f263d3f0618f6073ac6d27fc8e0cc236534129a4aae90cf858f6cd1350d1a9` |
| `shobdo-read-meta.json` | `read` | `2,256` | `2.20` | 188-symbol Bangla+Latin CTC vocab, `EXP-READ-006` v2.3 metadata | `73bf94d4f51cf7860fa87d55cc5b1637661015ad07f60dff8c34635310dbb7b7` |
| **Total (6 Required Sidecars)** | **All 4** | **`354,170`** | **`345.87`** | **Required by `shobdo doctor` & `manifest.v2.json` (`13/13` files)** | **All 6 hashes CI-locked** |

### 1.4 Optional Clean-Room Ear N-Best Rescorers (`EXP-EAR-011` `KN3-LM v2` & `EXP-EAR-006` Compact Bigram)

Two zero-dependency, clean-room post-beam N-best language models ship under `web/models/` for sub-millisecond CTC Prefix Beam-8 rescoring across Python (`shobdo/kn_lm.py`, `shobdo_ear/lm_rescore.py`), Browser JS (`web/src/kn_lm.js`, `web/src/ear_lm.js`), and Android Kotlin (`ModifiedKneserNeyLM.kt`):

#### 1.4a Flagship `KN3-LM v2` (`shobdo-ear-kn3-lm.json.gz`, `EXP-EAR-011` `KEEP`)

[`web/models/shobdo-ear-kn3-lm.json.gz`](../web/models/shobdo-ear-kn3-lm.json.gz) is a gzipped Modified Kneser-Ney 3-gram + char-4gram backoff language model (`results/telemetry/ear_kn_lm_eval_v1.json`) that strictly improves **both CER and WER across all 3 held-out Ear v1.4 splits** at `< 0.76 ms/utt`:

| Property | Verified Live Value (`ear_kn_lm_eval_v1.json` + disk) |
| :--- | :--- |
| **Artifact Path** | `web/models/shobdo-ear-kn3-lm.json.gz` |
| **Exact Byte Size / KB / MB** | **`1,321,901` bytes** (**`1,290.92 KB`** / `1.29 MB` / `1.32 MB` decimal, strictly `< 1.45 MB` budget) |
| **Full SHA-256 Digest** | `d0853b0999dcc066e7d334859eb04a239d149f3fe04ea8bf7460aa07407a0255` |
| **Vocabulary & N-Grams** | `schema_version: 2`, `50,001` unigrams, `80,000` bigrams, `45,500` trigrams, `11,218` char-4grams |
| **Clean-Room Corpus & Leakage** | `556,278` scrubbed sentences across 7 permissive corpora (incl. `60,000` `ai4bharat/sangraha` `CC-BY-4.0`), **`0` leakage violations** (`17,649` exact + `11,299` MinHash near-dups removed) |
| **Global Operating Point** | `lm_weight = 0.20, word_bonus = 0.15, char_backoff_weight = 0.0` (`-0.413 pp` mean CER, `-1.53 pp` mean WER) |
| **SUBAK.KO (`bn-BD`, `n=200`)** | Beam-8 `6.66%` / `18.31%` -> **`6.38%` CER** (`6.35%` opt) / **`16.90%` WER** (`-1.41 pp`, `p = 0.001`), `0.44 ms/utt` rescore |
| **IndicTTS (`bn-IN`, `n=200`)** | Beam-8 `6.84%` / `35.52%` -> **`6.19%` CER** (`-0.65 pp`, `p = 0.001`) / **`33.92%` WER** (`-1.60 pp`, `p = 0.004`), `0.35 ms/utt` rescore |
| **FLEURS (`bn` OOD, `n=200`)** | Beam-8 `30.94%` / `62.53%` -> **`30.63%` CER** (`-0.31 pp`, `p = 0.049`) / **`60.95%` WER** (`-1.58 pp`, `p = 0.001`), `0.76 ms/utt` rescore |

#### 1.4b Ultra-Compact Bigram LM (`shobdo-ear-lm-v1.json`, `EXP-EAR-006`)

[`web/models/shobdo-ear-lm-v1.json`](../web/models/shobdo-ear-lm-v1.json) is an optional, zero-dependency `< 300 KB` Kneser-Ney word bigram language model (`shobdo_ear.lm_rescore.CompactBigramLM`) retained for ultra-constrained environments (`results/telemetry/ear_lm_rescore_v1.json`):

| Property | Verified Live Value (`ear_lm_rescore_v1.json` + disk) |
| :--- | :--- |
| **Artifact Path** | `web/models/shobdo-ear-lm-v1.json` |
| **Exact Byte Size / KB / MB** | **`265,489` bytes** (**`259.27 KB`** / `~0.26 MB`, strictly `< 300 KB` budget) |
| **Full SHA-256 Digest** | `66b027e1ae03ece2b1ef4834469746b452307a802002b8d5537c358d4b6dd7d8` |
| **Vocabulary & Smoothing** | `5,501` unigrams, `2,571` bigrams (`1,195` context keys), `d = 0.75`, `k = 0.5`, `unk = -14.0756` |
| **Clean-Room Corpus & Leakage** | Trained on `36,641` clean-room sentences (`645,787` tokens), **`0` leakage violations** |
| **IndicTTS (`bn-IN`, `n=200`)** | N-best rescore (`lm_weight=0.1, word_bonus=0.2`): WER **`49.04% -> 48.03%`** (**`-1.01 pp`**, paired bootstrap `p = 0.033`), CER `10.74% -> 10.56%` (`-0.18 pp`), **`0.23 ms/utt`** overhead |
| **SUBAK.KO (`bn-BD`, `n=200`)** | At `lm_weight=0.1, word_bonus=0.2`: WER **`45.25% -> 44.71%`** (`-0.54 pp`, `0.44 ms/utt`); at CER-opt (`lm_weight=0.0, word_bonus=0.2`): CER `17.65% -> 17.56%` (`-0.09 pp`, `0.79 ms/utt`) |
| **FLEURS (`bn` OOD, `n=200`)** | CER-opt (`lm_weight=0.0, word_bonus=0.2`): CER `44.76% -> 44.58%` (`-0.18 pp`, `0.49 ms/utt`); `lm_weight=0.1, word_bonus=0.2` lowers WER `-0.25 pp` (`75.34% -> 75.09%`) |
| **Why N-Best over Shallow Fusion** | Post-beam N-best rescoring adds **`0.23-0.79 ms/utt`** (`22.16 ms` total on SUBAK.KO) vs step-wise shallow fusion (`68.37-194.17 ms/utt`), which degraded CER by `+0.19` to `+3.96 pp`. |

### 1.5 Full `sha256sum` Checksum Block (Copy-Paste Verification)

Run `sha256sum -c` inside `web/models/` against the exact 64-character SHA-256 digests below:

```text
# --- 7 Shipped v1.0.0 ONNX Shards (97,522,830 bytes / 97.52 MB total) ---
2946f113640dabec5bfba4ae7adc8b9b9293a126f29de97d2a49a0371226ff96  shobdo-voice-v2-lite-int8.onnx
6906382c533032c41e6b5534f85f6d8fd27d6657b0e0e92eff33180ced56ec2f  shobdo-voice-v2-pro-int8.onnx
50a59fad971c9550c1cf7146dc32755a5bccb149416423161f85f98425a4858e  shobdo-sense-encoder-int8.onnx
5967d669c41f941aef7eb874ee1397c67a7ecc0b83686743a55b3179f7a1b3a3  shobdo-sense-decoder-int8.onnx
67e1f130f4417a85f4e35056cafd88909cab18a5b91abfa2322c40dbc92c08ca  shobdo-ear-fc22-int8.onnx
62b66c7526c632538c66fff6af61fb3c0a976dba0bb7e0781b16b6eecdba5e43  shobdo-read-det-int8.onnx
46a7440f0abb2ee1fdeaa9fda6ff9b6a999b8f555ea4b2cd1ae729a532cf9387  shobdo-read-rec-int8.onnx

# --- 6 Required v1.0.0 JSON Metadata Sidecars (354,170 bytes / 0.35 MB total) ---
d9488af5839c14865343e9c45ad14b9490eca3673c14c4c6fe5fcf4c79e2185b  shobdo-voice-v2-lite-int8.json
f0b556635a6f63b7a369862e9c28937b2500457aa08e288d61f5001a29e3561c  shobdo-voice-v2-pro-int8.json
adf28a4352b15cbd2a311264a8fad0f7a4f4be3a985ea1e9836e6228c84fa4fe  shobdo-sense-tokenizer.json
aa4b4bde50ffe3b8449df5da2742ff243c7913d3ae3e35f3750c38d5012b53fa  shobdo-sense-meta.json
a3f263d3f0618f6073ac6d27fc8e0cc236534129a4aae90cf858f6cd1350d1a9  shobdo-ear-meta.json
73bf94d4f51cf7860fa87d55cc5b1637661015ad07f60dff8c34635310dbb7b7  shobdo-read-meta.json

# --- 2 Optional Clean-Room Ear N-Best LM Sidecars ---
d0853b0999dcc066e7d334859eb04a239d149f3fe04ea8bf7460aa07407a0255  shobdo-ear-kn3-lm.json.gz
66b027e1ae03ece2b1ef4834469746b452307a802002b8d5537c358d4b6dd7d8  shobdo-ear-lm-v1.json

# --- Optional Modality #5: Shobdo Pulse v1.0 (<500 KB INT8 Streaming VAD, EXP-VAD-001 KEEP) ---
1074826a5ee7d7b77bc2962c3bd803af5999cdce6d843a471910e469e52605f1  shobdo-pulse-v1-int8.onnx
6d54944b9374e36eafbc0d699a43ce9e2d62e15f337dda14e18d1b070ec6b151  shobdo-pulse-meta.json
```

### 1.5b Optional Modality #5: Shobdo Pulse v1.0 (`EXP-VAD-001 KEEP`, `256.59 KB` INT8)

Auto-discovered via `PulseONNX("web/models")` for causal 20 ms full-duplex VAD, endpointing, 6-class accent probing, and live SNR estimation (`results/telemetry/pulse_v1.json`, `0` leakage across `350,430` held-out frames):

| File | Bytes | Size | Ops (`DQL`+`MMI` / `ConvInteger`) | Runtime & Quality (`results/telemetry/pulse_v1.json`) | Full SHA-256 Digest |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `shobdo-pulse-v1-int8.onnx` | `262,750` | **`256.59 KB`** (`0.26 MB`) | `402` (`17`+`17` / `0`) | **`0.5286 ms/frame`** (**`37.8x` RT**), streaming parity `5.72e-06`, **`0.9542` AUROC** (`+10 dB: 0.9769`, `0 dB: 0.9362`, `-5 dB: 0.8953`, F1 `0.8922`) | `1074826a5ee7d7b77bc2962c3bd803af5999cdce6d843a471910e469e52605f1` |
| `shobdo-pulse-meta.json` | `2,618` | `2.56 KB` | JSON | `171,881` params, `40`-bin log-mel frontend, `6` accent labels | `6d54944b9374e36eafbc0d699a43ce9e2d62e15f337dda14e18d1b070ec6b151` |

### 1.6 Optional Legacy `v0.3.0` Voice Artifacts (Backward Compatibility Only)

Legacy FP32 `bn-IN` Schema v1 voice models remain registered in `manifest.v2.json` and `shobdo/registry.v2.json` for strict backward compatibility with `v0.3.0` integrations (`frontend_fingerprint: c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d`). They are **optional** and excluded from the `97.52 MB` `v1.0.0` 7-shard suite:

| Legacy Artifact (`v0.3.0`) | Exact Bytes | Size (MB) | Full SHA-256 Digest |
| :--- | ---: | ---: | :--- |
| `shobdo-voice-v0.1.onnx` | `22,549,382` | `22.55` | `9c2fa63905a434b3a9507edfd9118d153f1824a89929054fc4cfd3a57121ef78` |
| `shobdo-voice-v0.1.json` | `922` | `0.001` | `267117ac698b9079b28db862d7288a72b040d622561737cc1a5702ad401b0fc2` |
| `shobdo-voice-lite-v0.1.onnx` | `20,070,891` | `20.07` | `2678eba9a9b001fab2e5426828b83cdac9075a0b96c228f25984b54f18b12425` |
| `shobdo-voice-lite-v0.1.json` | `921` | `0.001` | `0de57a28e31c942d3b5643a4e4c691aa6b4dbfd94404648754816ec8cb5abbff` |

---

## 2. Quantization Fidelity & 1T/2T/4T Edge CPU Thread Scaling

### 2.1 Matched FP32-vs-INT8 Statistical Audit (`statistical_audit_v1.json`)

Across all **`10` matched FP32-vs-INT8 tasks** spanning Voice v2.0, Sense v2.0, and Read v2.3, an exact **`2^10` paired permutation test** (`paired_bootstrap_analyses.quantization_int8_minus_fp32_10matched_tasks`, `2,000` bootstrap resamples, `seed=20261206`) confirms **zero statistically significant quantization degradation**:

- **Exact `2^10` Permutation p-value:** **`p = 0.6172`**
- **Mean INT8 - FP32 Drift:** **`+0.022 pp`** (median **`+0.005 pp`**, bootstrap SE `0.0357 pp`, Cohen's $d_z = 0.1822$)
- **95% Paired Bootstrap CI:** **`[-0.045, +0.095] pp`** (straddles zero; `excludes_zero: false`)
- **Worst-Case Single-Task Drift:** **`0.28 pp`** (strictly inside the `<= 0.50 pp` release gate; `shipped_v1_all_within_0_5pp: true`)

| # | Modality & Model | Matched Eval Split (`N`) | Metric (Lower is Better) | FP32 | Shipped INT8 | Delta (`INT8 - FP32`) | Quantization Strategy |
| :-: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | Voice v2.0 Lite | `bangla_asr_matched80` (`80`) | PER (`%`) | `22.95%` | `23.03%` | `+0.08 pp` | Safe-INT8 (`6` DSP ops FP32) |
| 2 | Voice v2.0 Pro-A SF+ | `bangla_asr_matched80` (`80`) | PER (`%`) | `22.88%` | `22.91%` | `+0.03 pp` | Safe-INT8 (`6` DSP ops FP32) |
| 3 | Sense v2.0 Pure-INT8 | `asr_fix` (`150`) | CER (`%`) | `5.15%` | `5.16%` | `+0.01 pp` | Pure-INT8 + tied `tgt_emb` |
| 4 | Sense v2.0 Pure-INT8 | `banglatlit_bn` (`150`) | CER (`%`) | `16.27%` | `16.11%` | `-0.16 pp` | Pure-INT8 + tied `tgt_emb` |
| 5 | Sense v2.0 Pure-INT8 | `code_mix` (`150`) | CER (`%`) | `15.61%` | `15.50%` | `-0.11 pp` | Pure-INT8 + tied `tgt_emb` |
| 6 | Sense v2.0 Pure-INT8 | `vashantor_dialect_bn` (`150`) | CER (`%`) | `16.00%` | `16.28%` | `+0.28 pp` | Pure-INT8 + tied `tgt_emb` |
| 7 | Read v2.3 (`EXP-READ-006`) | `ui_screenshots` (`300`) | CER (`%`) | `1.58%` | `1.58%` | `+0.00 pp` | Universal INT8 (`0` SGM) |
| 8 | Read v2.3 (`EXP-READ-006`) | `printed_multifont` (`300`) | CER (`%`) | `1.81%` | `1.81%` | `+0.00 pp` | Universal INT8 (`0` SGM) |
| 9 | Read v2.3 (`EXP-READ-006`) | `bengali_ocr_synthetic_test` (`400`) | CER (`%`) | `1.99%` | `2.10%` | `+0.11 pp` | Universal INT8 (`0` SGM) |
| 10 | Read v2.3 (`EXP-READ-006`) | `bn_htrd_handwritten` (`321`) | CER (`%`) | `6.88%` | `6.86%` | `-0.02 pp` | Universal INT8 (`0` SGM) |

*Additional modality transparency notes:*
- **Why Safe-INT8 pins 6 Voice DSP nodes to FP32:** Weight dynamic-range tomography (`interp_deep_v1.json`) reveals that Voice v2.0 FP32-retained DSP layers reach **`137.1 dB`** peak dynamic range (excess kurtosis **`104.77`**), far exceeding the `48.16 dB` (`20 * log10(256)`) 8-bit uniform quantization ceiling (`23` Lite / `20` Pro layers exceed `48.16 dB`). Pinning `/harmonic/{MatMul,Add}`, `/noise/{MatMul,Add}`, and `/flap_gate/{MatMul,Add}` in FP32 while quantizing backbone `MatMul` ops to `QUInt8` achieves `-56%` compression with `+0.03` / `+0.08 pp` PER drift.
- **Read v2.3 Wild-Camera Stress Split (`read_v1.json`, `n=200`):** `3.31%` FP32 -> `3.23%` INT8 (`-0.08 pp` drift, beating live `Tesseract 5 ben` `17.65%` by `-14.42 pp`).
- **Ear FC22 v1.4 Streaming-INT8 (`EXP-EAR-008`, `ear_v1.json`):** Excluded from the 10-task matched test because FP32 evaluated full-utterance (`n=400..450`) while Selective-INT8 evaluated `320 ms` chunked streaming (`n=200` subset: SUBAK.KO **`7.71%`** Beam-8 CER vs `8.03%` FP32; IndicTTS **`7.76%`** Beam-8 / **`7.45%`** Beam-8+LM vs `8.75%` FP32; FLEURS-bn **`30.18%`** Beam-8 vs `30.66%` FP32), with deterministic streaming-vs-offline max absolute logit parity error **`1.72e-05`** (`1.7166e-05`).

### 2.2 1T / 2T / 4T Edge CPU Thread Scaling (`interp_deep_v1.json`)

Measured live on `onnxruntime` CPU (`repeats = 3`, `Linux aarch64`, `cpu_count = 2`) across all **5 shipped inference engines** (`thread_scaling.modalities`):

| Inference Engine | ONNX Artifact(s) | `1T` Latency | `2T` Latency (`Speedup` / `Eff.`) | `4T` Latency (`Speedup` / `Eff.`) | Recommended Edge Threads | Engineering Diagnosis |
| :--- | :--- | ---: | :---: | :---: | :---: | :--- |
| **Voice v2.0 Lite** | `shobdo-voice-v2-lite-int8.onnx` | `126.58 ms` | **`88.84 ms`** (`1.42x` / `71.2%`) | `215.29 ms` (`0.59x` / `14.7%`) | **`2T`** (`1T` single-thread WASM safe) | `2T` accelerates HiFi-GAN/ISTFT on native dual-core CPU (`4T` oversubscribes) |
| **Voice v2.0 Pro-A SF+** | `shobdo-voice-v2-pro-int8.onnx` | `180.09 ms` | **`132.97 ms`** (`1.35x` / `67.7%`) | `267.94 ms` (`0.67x` / `16.8%`) | **`2T`** (`1T` single-thread WASM safe) | `2T` speeds up Matcha-Lite flow + DSP blocks by `+35.4%` (`4T` degrades) |
| **Sense v2.0 (10-Mode)** | `shobdo-sense-{encoder,decoder}-int8.onnx` | **`89.60 ms`** | `96.46 ms` (`0.93x` / `46.4%`) | `234.06 ms` (`0.38x` / `9.6%`) | **`1T`** | Autoregressive token-by-token KV decode is barrier-bound on `>1T` |
| **Ear FC22 v1.4 (320 ms)** | `shobdo-ear-fc22-int8.onnx` | `8.84 ms` | **`7.42 ms`** (`1.19x` / `59.6%`) | `18.47 ms` (`0.48x` / `12.0%`) | **`2T`** (`1T` single-thread WASM safe) | `2T` reduces 320 ms chunk latency by `19.1%`; `1T` remains lock-free for WASM |
| **Read v2.3 (DBNet+SVTR)** | `shobdo-read-{det,rec}-int8.onnx` | `325.85 ms` | **`223.84 ms`** (`1.46x` / `72.8%`) | `510.11 ms` (`0.64x` / `16.0%`) | **`2T`** (`1T` single-thread WASM safe) | `2T` speeds up `7.01 MB` DBNet+3L SVTR by `+45.6%`; `4T` oversubscribes 2 cores |

**Architectural Takeaway (`1T` browser WASM / `2T` native dual-core):** Single-thread execution (`intra_op_num_threads = 1, inter_op_num_threads = 1`) requires zero `SharedArrayBuffer`, `Cross-Origin-Opener-Policy`, or `Cross-Origin-Embedder-Policy` headers in static browsers and remains optimal for autoregressive `Sense v2.0`, while `2T` achieves `1.19x-1.46x` speedups on Voice, Ear, and Read on 2-core native `Linux aarch64` (`4T` consistently degrades on 2 physical cores).

### 2.3 Visual Evidence: 3D Edge Pareto Frontier & CKA / Thread Scaling

Across all four modalities (`interp_deep_v1.json#pareto_dominance`), **`6/6` (`100%`)** shipped Shobdo models sit on the 3D Size-Latency-Error Pareto frontier while strictly dominating **`8/9` (`88.89%`)** published external baselines (including `BanglaT5-247M`, `mT5-base-580M`, `MMS-TTS-ben`, `XTTS-v2`, `Whisper-tiny`, `Whisper-small`, `Tesseract 5 ben`, and `EasyOCR-bn`).

<p align="center">
  <img src="charts/v2_pareto_frontier.svg" alt="Shobdo v1.0.0 3D Edge Pareto Frontier across Voice, Sense, Ear, and Read" width="100%" />
</p>

<p align="center">
  <img src="charts/v2_cka_and_scaling.svg" alt="Shobdo EXP-INTERP-001 Cross-Attention CKA, Looped Depth Scaling Law, and 1T/2T/4T Edge CPU Thread Scaling" width="100%" />
</p>

---

## 3. Deployment Profiles & Footprint Budgets

### 3.1 Composable On-Device Bundle Profiles

Ship only the shards your target application needs. All bundle sizes below are computed from exact `manifest.v2.json` / disk byte counts (`1 MB = 1,000,000 B`):

| Deployment Profile | Included ONNX Shards (Count) | ONNX Bytes | ONNX Size (MB) | Required JSON Sidecars | Key Verified Runtime & Quality Specs |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Lite 4-Modality (Default Edge)** | Voice Lite + Sense Enc/Dec + Ear + Read Det/Rec (`6`) | `87,575,436` | **`87.58 MB`** (`83.52 MiB`) | `352,478 B` (`0.35 MB`) | **`11.42x` smaller than `247M` BanglaT5 (`~1 GB`) alone**; full 4-modality offline stack |
| **Pro 4-Modality (Flagship TTS)** | Voice Pro + Sense Enc/Dec + Ear + Read Det/Rec (`6`) | `88,391,832` | **`88.39 MB`** | `352,476 B` (`0.35 MB`) | Upgrades Voice TTS from `6.02%` to **`5.00%` PER** (`+0.82 MB` over Lite 4-Modality) |
| **Full All-7 Suite (Complete Zoo)** | Voice Lite + Pro + Sense Enc/Dec + Ear + Read Det/Rec (`7`) | `97,522,830` | **`97.52 MB`** (`93.01 MiB`) | `354,170 B` (`0.35 MB`) | Ships every v1.0.0 ONNX shard (`97.88 MB` with 6 sidecars; `99.20 MB` with `KN3-LM v2`; `99.46 MB` with both optional LMs) |
| **Voice-Only (Offline TTS)** | `shobdo-voice-v2-lite-int8.onnx` or `pro` (`1`) | `9,130,998` / `9,947,394` | **`9.13` / `9.95 MB`** | `1,694` / `1,692 B` | `24 kHz` 4-voice (`bn-IN`+`bn-BD`), **`43.7x` / `29.7x`** 1T RT (L4; `42.01x` / `28.37x` T4), **`6.02%` / `5.00%`** PER |
| **OCR-Only (Read v2.3)** | `shobdo-read-{det,rec}-int8.onnx` (`2`) | `7,007,132` | **`7.01 MB`** (`1.51 + 5.50`) | `2,256 B` | **`162.77 ms`** / 10-line page (**`16.14 MB`** with Voice Lite `9.13 MB` for offline narration); **`1.81%`** Printed, **`1.58%`** UI, **`3.23%`** Wild Camera, **`6.86%`** HTR CER |
| **Streaming ASR-Only (Ear v1.4)** | `shobdo-ear-fc22-int8.onnx` (`1`) | `23,306,086` | **`23.31 MB`** (+ `1.29 MB` `KN3-LM v2` / `0.26 MB` bigram) | `25,652 B` (+ `1,321,901 B` KN3 / `265,489 B` bigram) | `1.01 MB` cache RAM, **`8.66 ms`** / 320 ms chunk (**`0.0274`** RTF), **`6.38%`** `bn-BD` / **`6.19%`** `bn-IN` / **`30.63%`** `FLEURS-bn` with `KN3-LM v2` (`7.71%` / `7.76%` / `30.18%` Beam-8) |
| **Dialect / Sense-Only (10-Mode)** | `shobdo-sense-{encoder,decoder}-int8.onnx` (`2`) | `48,131,220` | **`48.13 MB`** (`21.16 + 26.97`) | `322,876 B` (`0.32 MB`) | **`90.2 tok/s`** 1T CPU, **`86.00%`** 5-region ID, `20.78x` smaller than BanglaT5-247M, `<punct>` `2.32%` CER |
| **Offline Speech-to-Speech Chain** | Ear + Sense Enc/Dec + Voice Lite (`4`) | `80,568,304` | **`80.57 MB`** | `350,222 B` (`0.35 MB`) | Full offline `Mic -> Ear -> Sense (<dialect>/<fix>) -> Voice` pipeline |
| **Offline Image-to-Speech Chain** | Read Det/Rec + Voice Lite (`3`) | `15,325,746` | **`15.33 MB`** | `3,908 B` | Offline camera/PDF accessibility reader (`Read -> Voice`) with `91.0%` clean Wave C bypass |
| **Full-Duplex VAD Gate (Pulse v1.0 Optional)** | `shobdo-pulse-v1-int8.onnx` (`1`) | `262,750` | **`0.26 MB`** (`256.59 KB`) | `2,618 B` | **`0.5286 ms`/20ms frame (`37.8x` RT)**, **`0.9542` AUROC** (`0.9769` @ 10 dB / `0.8953` @ -5 dB), `0` `ConvInteger` |

### 3.2 Hardware & Runtime Execution Matrix

Because every artifact enforces `< 30 MB` per file, ONNX opset 17, `0 ConvInteger`, `0 MatMulNBits`, and `1T` optimality, identical binary shards deploy across all five target runtimes without conversion or per-platform re-quantization:

| Target Runtime | Package / Entrypoint | ONNX Runtime & EP | Threading & Hosting Contract | Integrity & Storage Layer |
| :--- | :--- | :--- | :--- | :--- |
| **Python CPU (Server / Desktop / CLI)** | `shobdo` (`pyproject.toml`, Python `>= 3.10`) | `onnxruntime >= 1.19` (`CPUExecutionProvider`) | `intra_op = 1`, `inter_op = 1`; zero-dep pure-Python frontends (`shobdo_norm`, `Phonology`) | `shobdo.ModelHub` (`~/.cache/shobdo/models`, HTTPS allowlist, atomic `.part`, SHA-256) |
| **Browser WASM (Static PWA, No-SAB)** | `@shobdo/web` (`packages/web/`, `web/src/`) | `onnxruntime-web >= 1.20.1` (`wasm` SIMD) | **Single-thread WASM (`numThreads = 1`)**; **zero `SharedArrayBuffer` / COOP / COEP** headers needed; WebWorker + AudioWorklet | `web/src/model_store.js` (OPFS / Cache Storage + fail-closed `SubtleCrypto` SHA-256) |
| **Node.js CPU (Backend / Edge)** | `@shobdo/node` (`packages/node/`) | `onnxruntime-node >= 1.20.1` (`cpu`) | `intra_op = 1`, `inter_op = 1`; shares bit-exact `@shobdo/phonology` | Fail-closed SHA-256 disk ModelHub against `manifest.v2.json` |
| **Android (Kotlin / Offline Mobile)** | `dev.shobdo` (`android/shobdo-android/`, `minSdk 24`, `compileSdk 35`) | `onnxruntime-android:1.20.1` (`CPU` / XNNPACK / NNAPI) | `intra_op = 1` (or `2` on big.LITTLE); Kotlin `BanglaPhonology.kt` CI-verified bit-exact (`ParityV2Test.kt`) | `ShobdoModelManager.kt` (`MessageDigest("SHA-256")`, `< 30 MB` shard guard) |
| **iOS / iPadOS (Swift / CoreML + ORT)** | SwiftPM (`iOS 16+`, [`IOS_COREML_ORT_GUIDE.md`](IOS_COREML_ORT_GUIDE.md)) | `onnxruntime-swift-package-manager >= 1.20.1` (CoreML EP + XNNPACK) | CoreML EP for static-shape Ear (`[1,32,80]`) & Read Det (`512x512`); XNNPACK CPU for Voice DSP (`~45 MB` RSS) & dynamic Sense (`~110 MB` RSS) | `CryptoKit.SHA256` + atomic `FileManager.replaceItemAt` |

---

## 4. Copy-Paste Verification, Quickstart & Documentation Index

### 4.1 Production Verification & Benchmark Commands

```bash
# 1. Verify all 7 ONNX shards (SHA-256, <30 MB, 0 ConvInteger, 0 MatMulNBits), 6 sidecars & 5 probes
shobdo doctor
shobdo doctor --json

# 2. Run standardized single-thread local CPU benchmark across installed engines
shobdo bench
shobdo bench --threads 1 --repeats 3

# 3. Inspect or fetch SHA-256 verified bundles via fail-closed ModelHub
shobdo models
shobdo models --fetch voice:v2-lite-int8

# 4. Run 10-Category Adversarial Bangla Red-Team Suite
#    Live ONNX audit: 119/119 passed, 10/10 categories, 0 advisories (results/telemetry/redteam_audit_v1.json)
#    Pure-Python audit: 107/107 passed, 10/10 categories, 0 advisories (zero heavy deps, <1 s)
python3 -m eval.redteam_suite
python3 -c "import json; from eval.redteam_suite import run_pure_python_redteam_audit; print(json.dumps(run_pure_python_redteam_audit('.'), indent=2))"
python3 -c "import json; from eval.redteam_suite import run_live_onnx_redteam_audit; print(json.dumps(run_live_onnx_redteam_audit('.', models_dir='web/models'), indent=2))"

# 5. Fail-closed lockfile verification + full 10-axis Shobdo-Bench v2.0 evaluation
python3 -m bench.runner verify
python3 -m bench.runner run --suite v2 --axis all

# 6. Run Model Zoo cryptographic & telemetry drift unit test (fails closed on any mismatch)
python3 -m unittest tests/test_model_zoo.py -v
```

### 4.2 Minimal Offline Python SDK Quickstart

```python
from pathlib import Path
from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX
from shobdo_ear.lm_rescore import CompactBigramLM

# 1. Voice v2.0 Safe-INT8 TTS (9.13 MB Lite / 9.95 MB Pro, 24 kHz mono WAV, 1T CPU)
voice = VoiceONNX("web/models/shobdo-voice-v2-pro-int8.onnx", threads=1)
voice.speak_to_wav("ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে।", "out_bd.wav", voice="bd_female")

# 2. Sense v2.0 10-Mode Pure-INT8 NLP (48.13 MB split enc/dec, 1T CPU)
sense = SenseONNX("web/models", threads=1)
print(sense.run("ami banglay gan gai", mode="<bn>"))
print(sense.run("তোর নাম কিতা?", mode="<dialect>"))

# 3. Ear FC22 v1.4 Streaming ASR (23.31 MB + optional 1.29 MB KN3-LM v2 / 259.27 KB Bigram LM)
ear = EarONNX("web/models/shobdo-ear-fc22-int8.onnx", threads=1)
lm = CompactBigramLM.load("web/models/shobdo-ear-lm-v1.json")
print(ear.transcribe(Path("out_bd.wav").read_bytes(), beam_size=8))

# 4. Read v2.3 Bangla OCR (7.01 MB DBNet-Lite + SVTR-LCNet, 1T CPU)
reader = ReadONNX("web/models", threads=1)
print(reader.read_image("path/to/bangla_page.png"))
```

### 4.3 Hugging Face Hub Export Pack

Use the zero-dependency pure-Python packager [`scripts/export_hf_release_pack.py`](../scripts/export_hf_release_pack.py) to verify every shipped artifact (`7` ONNX shards + `6` required sidecars + optional `shobdo-ear-lm-v1.json`: exact `SHA-256`, `< 30,000,000` bytes, `0 ConvInteger`, `0 MatMulNBits`, `0 SGM`), keep [`docs/HF_MODEL_HUB_CARD.md`](HF_MODEL_HUB_CARD.md) synced with live telemetry, and assemble a complete upload-ready Hugging Face Hub repository (`README.md`, `config.json`, `manifest.v2.json`, `SHA256SUMS.txt`, and verified weights):

```bash
# 1. Verify all manifest artifacts & byte-for-byte sync of docs/HF_MODEL_HUB_CARD.md
python3 scripts/export_hf_release_pack.py --check
python3 scripts/export_hf_release_pack.py --dry-run

# 2. Export an upload-ready Hugging Face Hub directory & verify SHA256SUMS.txt
python3 scripts/export_hf_release_pack.py --out-dir dist/hf-shobdo-v1
(cd dist/hf-shobdo-v1 && sha256sum -c SHA256SUMS.txt)
```

### 4.4 Model Cards, Deep Specifications & Registries

| Document | Scope |
| :--- | :--- |
| **[Hugging Face Hub Model Card](HF_MODEL_HUB_CARD.md)** | Deterministic YAML frontmatter (`model-index`, clean-room SPDX datasets), quickstarts & SHA-256 table |
| **[AutoResearch Experiment Log](AUTORESEARCH_LOG.md)** | Complete 29-experiment (`15 KEEP` / `12 DISCARD` / `2 BASELINE`) fixed-budget ledger (`Ear v1.4 + KN3-LM v2`, `Read v2.3`, `Pulse v1.0`) |
| **[Model Card: Shobdo Voice v2.0](MODEL_CARD_VOICE.md)** | 4-voice `bn-IN`/`bn-BD` Safe-INT8 TTS (`9.13 / 9.95 MB`), `5.00%` PER, DSP Polish & lesion sweep |
| **[Model Card: Shobdo Sense v2.0](MODEL_CARD_SENSE.md)** | 10-mode `6x4` looped Pure-INT8 NLP (`48.13 MB`), `86.00%` 5-region ID & Rambler zero-shot WER |
| **[Model Card: Shobdo Ear FC22 v1.4](MODEL_CARD_EAR.md)** | `320 ms` causal FastConformer ASR (`EXP-EAR-008` + `EXP-EAR-011`, `23.31 MB` + `1.29 MB` `KN3-LM v2`), `6.38%` SUBAK / `6.19%` IndicTTS / `30.63%` FLEURS CER (`7.71%` / `7.76%` / `30.18%` Beam-8) |
| **[Model Card: Shobdo Read v2.3](MODEL_CARD_READ.md)** | `7.01 MB` DBNet-Lite + SVTR-LCNet Bangla OCR (`EXP-READ-006`), `1.81%` Printed, `3.23%` Wild Camera & `6.86%` BN-HTRd CER (`162.77 ms`/page) |
| **[Live Outputs Showcase](SHOWCASE_OUTPUTS.md)** | Unedited 1T CPU outputs across all 4 modalities, playable `.wav` clips & OCR visual crops |
| **[Research Atlas](RESEARCH_ATLAS.md)** | Complete visual scientific compendium, equations, ablation curves & mechanistic X-ray |
| **[Architecture Deep Dive](ARCHITECTURE_DEEP_DIVE.md)** | Exact ONNX tensor contracts, phase oscillator math, KV-cache shapes & parity guarantees |
| **[Shobdo-Bench v2.0](SHOBDO_BENCH.md)** | Ten-axis reproducible evaluation protocol, lockfile verification & community submission gates |
| **[iOS CoreML + ORT Guide](IOS_COREML_ORT_GUIDE.md)** | SwiftPM integration, CoreML vs XNNPACK EP routing & `AVAudioEngine` real-time streaming |
| **[Technical Report](TECHNICAL_REPORT.md)** | Full engineering narrative, dataset provenance & cross-modal design rationale |
| **[Web Manifest v2](../web/models/manifest.v2.json)** / **[Python Registry v2](../shobdo/registry.v2.json)** | Machine-readable cryptographic manifests (`schema_version: 2`, `max_file_bytes: 30000000`) |
| **[Clean-Room Provenance Registry](../data/provenance_registry.json)** | Fail-closed SPDX allowlist (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `OFL-1.1`) |
