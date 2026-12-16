# Shobdo v1.0.0 Model Zoo & Production Artifact Specification

<p align="center">
  <img src="https://img.shields.io/badge/Release-v1.0.0_(Schema_v2)-0E6B50?style=flat-square" alt="Release v1.0.0 Schema v2" />
  <img src="https://img.shields.io/badge/License-Apache--2.0_(Clean--Room)-0E6B50?style=flat-square" alt="Apache-2.0 Clean-Room" />
  <img src="https://img.shields.io/badge/Shipped_ONNX_Suite-7_Shards_%7C_96.77_MB_Total-1D4ED8?style=flat-square" alt="7 Shards 96.77 MB Total" />
  <img src="https://img.shields.io/badge/Max_Shard-26.97_MB_(%3C30_MB_Gate)-1D4ED8?style=flat-square" alt="Max Shard 26.97 MB" />
  <img src="https://img.shields.io/badge/Universal_Ops-0_ConvInteger_%7C_0_MatMulNBits_%7C_0_SGM-0E6B50?style=flat-square" alt="0 ConvInteger 0 MatMulNBits 0 SGM" />
  <img src="https://img.shields.io/badge/INT8_vs_FP32_Perm-p_%3D_0.8203_(-0.053_pp)-9A5B13?style=flat-square" alt="INT8 vs FP32 Perm p = 0.8203" />
  <img src="https://img.shields.io/badge/Red--Team_Audit-149%2F149_Live_%7C_0_Advisories-0E6B50?style=flat-square" alt="Red-Team 149/149 Live 0 Advisories" />
</p>

**Shobdo Model Zoo** is the authoritative cryptographic artifact specification, quantization fidelity audit, CPU thread-scaling profile, and deployment budget guide for **Shobdo `v1.0.0`** (four clean-room **Apache-2.0** Bangla Edge-AI engines: **Voice v2.1 TTS**, **Sense v2.3 10-Mode NLP**, **Ear FC22 v1.4 Streaming ASR** + optional `KN3-LM v2`, and **Read v2.3 Bangla OCR**, plus optional **Shobdo Pulse v1.0** `256.59 KB` streaming VAD, **Shobdo Embed v1.0** `10.81 MB` MRL/binary retriever, and **Shobdo Guard v1.0** `2.05 MB` Bangla/Banglish safety & PII firewall). All shipped frontiers are backed by our **`33`-experiment** fixed-budget AutoResearch ledger ([`autoresearch/results.tsv`](../autoresearch/results.tsv) / [`docs/AUTORESEARCH_LOG.md`](AUTORESEARCH_LOG.md): `19 KEEP`, `12 DISCARD`, `2 BASELINE`, `0 CRASH`), capturing **Voice v2.1 (`EXP-VOICE-006`)**, **Sense v2.3 (`EXP-SENSE-008`)**, **Ear FC22 v1.4 (`EXP-EAR-008` + `EXP-EAR-011`)**, **Read v2.3 (`EXP-READ-006`)**, **Pulse v1.0 (`EXP-VAD-001`)**, **Embed v1.0 (`EXP-EMBED-001`)**, and **Guard v1.0 (`EXP-GUARD-001`)** inside the strict `< 30 MB` universal ONNX shard cap.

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
| **Shipped v1.0.0 ONNX Shards** | **7 shards** (`96,767,087 B` / **`96.77 MB`** / `92.28 MiB`) | `manifest.v2.json`, `registry.v2.json`, `interp_deep_v1.json` |
| **Hard Per-File Edge Cap** | **`< 30,000,000 B`** (`30.00 MB`); largest shard **`26,972,332 B`** (**`26.97 MB`**, `3.03 MB` headroom) | `all_under_30mb: true` |
| **Universal ONNX Runtime Ops** | IR `8`, Opset `17`; **`15,465`** graph ops; **`747`** quant ops (`354` `DynamicQuantizeLinear` + `393` `MatMulInteger`) | `interp_deep_v1.json`, `redteam_audit_v1.json` |
| **Forbidden Legacy / NPU-Locked Ops** | **`0` `ConvInteger`**, **`0` `MatMulNBits`**, **`0` SGM** training-only nodes across all 7 shards | `zero_conv_integer: true`, `sgm_nodes: 0` |
| **Total ONNX Initializer Parameters** | **`78,298,588`** (`78.30M`) across all 7 shipped graphs | `interp_deep_v1.json` (`total_parameters`) |
| **Spectral & Dynamic Range Profile** | Mean effective rank **`80.40%-87.73%`** (`80.4%-87.7%`); peak FP32-retained DSP dynamic range **`137.1 dB`** | `interp_deep_v1.json` (8-bit ceiling `48.16 dB`) |
| **Required Metadata Sidecars** | **6 JSON files** (`349,411 B` / `0.35 MB` / `341.22 KB`) with locked `frontend_fingerprint` hashes | `manifest.v2.json`, `registry.v2.json` |
| **Optional Clean-Room Ear LM Sidecars** | **2 files:** `shobdo-ear-kn3-lm.json.gz` (**`1,321,901 B`** / **`1,290.92 KB`** / `1.29 MB`, `EXP-EAR-011` `KN3-LM v2`) + `shobdo-ear-lm-v1.json` (**`265,489 B`** / **`259.27 KB`** `< 300 KB`, `EXP-EAR-006` compact bigram); both **`0` leakage** | `ear_kn_lm_eval_v1.json` (`EXP-EAR-011`), `ear_lm_rescore_v1.json` (`EXP-EAR-006`) |
| **Mirrors & Integrity Verification** | Dual HTTPS allowlist (`github.com` release `v1.0.0` + `huggingface.co/muhib-karim/shobdo`) with atomic `.part` + SHA-256 | [`shobdo/hub.py`](../shobdo/hub.py) |

### 1.2 Shipped `v1.0.0` ONNX Shards (7 Files)

All 7 ONNX shards are verified bit-for-bit on disk (`web/models/`), in [`web/models/manifest.v2.json`](../web/models/manifest.v2.json), and in [`shobdo/registry.v2.json`](../shobdo/registry.v2.json). Parameter counts list exact ONNX initializer parameters from `interp_deep_v1.json` (notes below reconcile training-graph parameter counts where training-only heads such as Read `SGMHead` are stripped at export).

| Shard Filename (`web/models/`) | Family / Variant | Exact Bytes | Size (MB) | ONNX Params | Graph Ops | Quant Ops (`DQL`+`MMI`) | `ConvInt` / `NBits` / `SGM` | Mean Eff. Rank | Peak Weight DR (dB) | SHA-256 Prefix (`16` hex) & Quant Policy |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :--- |
| `shobdo-voice-v2-lite-int8.onnx` | `voice:v2-lite-int8` | `8,824,154` | **8.82** | `3,994,877` | `2,233` | `68` (`34`+`34`) | `0 / 0 / 0` | `83.40%` | **`137.1 dB`** | `eac613b6acdfe2fa` (Safe-INT8; 108 DSP/FiLM ops FP32) |
| `shobdo-voice-v2-pro-int8.onnx` | `voice:v2-pro-int8` | `9,478,200` | **9.48** | `4,673,549` | `2,801` | `88` (`44`+`44`) | `0 / 0 / 0` | `83.54%` | **`137.1 dB`** | `d7ef35a91e49db2d` (Safe-INT8; 67 DSP/FiLM ops FP32) |
| `shobdo-sense-encoder-int8.onnx` | `sense:v2-pure-int8` | `21,179,183` | **21.18** | `19,096,597` | `4,824` | `217` (`101`+`116`) | `0 / 0 / 0` | **`87.73%`** | `56.04 dB` | `24667a2ef795c3f3` (Pure-INT8 6x4 looped enc + Loop-2 cond) |
| `shobdo-sense-decoder-int8.onnx` | `sense:v2-pure-int8` | `26,972,332` | **26.97** | `26,325,505` | `2,287` | `122` (`49`+`73`) | `0 / 0 / 0` | `81.84%` | `61.94 dB` | `18b816c8cab1d72f` (Pure-INT8 + tied `tgt_emb`) |
| `shobdo-ear-fc22-int8.onnx` | `ear:fc22-int8` | `23,306,086` | **23.31** | `20,672,385` | `2,802` | `226` (`113`+`113`) | `0 / 0 / 0` | **`80.40%`** | `65.20 dB` | `67e1f130f4417a85` (Selective INT8; FP32 CTC/conv) |
| `shobdo-read-det-int8.onnx` | `read:v1-int8` / `default` | `1,505,779` | **1.51** | `372,961` | `105` | `0` (`0`+`0`) | `0 / 0 / 0` | `86.18%` | `59.27 dB` | `62b66c7526c63253` (FP32 DBNet-Lite Conv2d FPN) |
| `shobdo-read-rec-int8.onnx` | `read:v1-int8` / `default` | `5,501,353` | **5.50** | `3,162,714` | `413` | `26` (`13`+`13`) | `0 / 0 / 0` | `82.06%` | `59.57 dB` | `46a7440f0abb2ee1` (Selective INT8; `SGMHead` stripped) |
| **Total / Envelope (All 7 Shards)** | **4 Modalities (`v1.0.0`)** | **`96,767,087`** | **`96.77`** | **`78,298,588`** | **`15,465`** | **`747` (`354`+`393`)** | **`0 / 0 / 0`** | **`80.4%-87.7%`** | **`137.1 dB`** | **Max shard `26.97 MB < 30.00 MB` cap** |

*Parameter count provenance notes:* PyTorch training checkpoints report `3,967,933` (Voice v2.1 Lite), `4,640,469` (Voice v2.1 Pro-A SF+), `45,260,811` (combined Sense v2.3 before encoder/decoder ONNX split + quantization scale initializers), `20,557,185` (Ear FC22), `375,313` (Read Det), and `2,712,108` (Read Rec v2.1; `3,503,722` training params in Read v2.3 before stripping `SGMHead`, leaving `3,162,714` inference parameters in `shobdo-read-rec-int8.onnx`).

### 1.3 Required `v1.0.0` JSON Metadata Sidecars (6 Files)

Every ONNX runtime loader requires its paired metadata JSON sidecar(s) verified against exact byte size, SHA-256 digest, and `frontend_fingerprint`:

| Sidecar Filename (`web/models/`) | Family | Exact Bytes | Size (KB) | Schema / Contract Contents | Full SHA-256 Digest |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `shobdo-voice-v2-lite-int8.json` | `voice` | `1,804` | `1.76` | 67-sym schema v2, 4 voices (`bn-IN`/`bn-BD`), DSP Polish, `EXP-VOICE-006`, `fp=ebda3248...` | `d01d70499eabf2705830f1a9e331966954d7c0324331d2692597363e034ebf00` |
| `shobdo-voice-v2-pro-int8.json` | `voice` | `1,801` | `1.76` | 67-sym schema v2, 4 voices (`bn-IN`/`bn-BD`), DSP Polish, `EXP-VOICE-006`, `fp=ebda3248...` | `f8256177d7dd3366c6a2293f8aaf971f4572fefe71b52f1be74363da11d1b5c3` |
| `shobdo-sense-tokenizer.json` | `sense` | `313,179` | `305.84` | 8,192-piece SentencePiece target subword vocabulary (`EXP-SENSE-008`) | `968e2e0d562df433e5aa50b99069aa6de8ff3f3a888a7e19b9ad86e5cb4b0d10` |
| `shobdo-sense-meta.json` | `sense` | `4,719` | `4.61` | 197-char + 20-dim articulatory frontend, 10 modes, `EXP-SENSE-008`, `fp=c843a595...` | `808d54eb23f0d7a002923706348d24f747f18166ff296dc6867898d16ff264c6` |
| `shobdo-ear-meta.json` | `ear` | `25,652` | `25.05` | 1,025-piece CTC vocab, 16 kHz 80-bin mel / 32-frame streaming config, `EXP-EAR-008` v1.4 | `a3f263d3f0618f6073ac6d27fc8e0cc236534129a4aae90cf858f6cd1350d1a9` |
| `shobdo-read-meta.json` | `read` | `2,256` | `2.20` | 188-symbol Bangla+Latin CTC vocab, `EXP-READ-006` v2.3 metadata | `73bf94d4f51cf7860fa87d55cc5b1637661015ad07f60dff8c34635310dbb7b7` |
| **Total (6 Required Sidecars)** | **All 4** | **`349,411`** | **`341.22`** | **Required by `shobdo doctor` & `manifest.v2.json` (`13/13` files)** | **All 6 hashes CI-locked** |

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
# --- 7 Shipped v1.0.0 ONNX Shards (96,767,087 bytes / 96.77 MB total) ---
eac613b6acdfe2fa09bd5f997296b0ff1741e7d85c457e84338fafd04ac45cc0  shobdo-voice-v2-lite-int8.onnx
d7ef35a91e49db2d5f41f73839b051091c1a6dd20b8dc5e1af719ce26554d95c  shobdo-voice-v2-pro-int8.onnx
24667a2ef795c3f38a369c7f21d9c2bac2604b68dc628ed4bb1c49bbc85c1d80  shobdo-sense-encoder-int8.onnx
18b816c8cab1d72fa61102a600eeb3f097b899ebf4e5e9476bad9bb9baab38cc  shobdo-sense-decoder-int8.onnx
67e1f130f4417a85f4e35056cafd88909cab18a5b91abfa2322c40dbc92c08ca  shobdo-ear-fc22-int8.onnx
62b66c7526c632538c66fff6af61fb3c0a976dba0bb7e0781b16b6eecdba5e43  shobdo-read-det-int8.onnx
46a7440f0abb2ee1fdeaa9fda6ff9b6a999b8f555ea4b2cd1ae729a532cf9387  shobdo-read-rec-int8.onnx

# --- 6 Required v1.0.0 JSON Metadata Sidecars (349,411 bytes / 0.35 MB total) ---
d01d70499eabf2705830f1a9e331966954d7c0324331d2692597363e034ebf00  shobdo-voice-v2-lite-int8.json
f8256177d7dd3366c6a2293f8aaf971f4572fefe71b52f1be74363da11d1b5c3  shobdo-voice-v2-pro-int8.json
968e2e0d562df433e5aa50b99069aa6de8ff3f3a888a7e19b9ad86e5cb4b0d10  shobdo-sense-tokenizer.json
808d54eb23f0d7a002923706348d24f747f18166ff296dc6867898d16ff264c6  shobdo-sense-meta.json
a3f263d3f0618f6073ac6d27fc8e0cc236534129a4aae90cf858f6cd1350d1a9  shobdo-ear-meta.json
73bf94d4f51cf7860fa87d55cc5b1637661015ad07f60dff8c34635310dbb7b7  shobdo-read-meta.json

# --- 2 Optional Clean-Room Ear N-Best LM Sidecars ---
d0853b0999dcc066e7d334859eb04a239d149f3fe04ea8bf7460aa07407a0255  shobdo-ear-kn3-lm.json.gz
66b027e1ae03ece2b1ef4834469746b452307a802002b8d5537c358d4b6dd7d8  shobdo-ear-lm-v1.json

# --- Optional Modality #5: Shobdo Pulse v1.0 (<500 KB INT8 Streaming VAD, EXP-VAD-001 KEEP) ---
1074826a5ee7d7b77bc2962c3bd803af5999cdce6d843a471910e469e52605f1  shobdo-pulse-v1-int8.onnx
6d54944b9374e36eafbc0d699a43ce9e2d62e15f337dda14e18d1b070ec6b151  shobdo-pulse-meta.json

# --- Optional Modality #6: Shobdo Embed v2.0 (<15 MB INT8 MRL/Binary Embeddings, EXP-EMBED-004 KEEP) ---
1de77abb83de2345319fd7bdf1b10f0f6b6bf4c695e814a8064d68ba938669d9  shobdo-embed-v1-int8.onnx
5ed246745df07681df154e001cf061352f21dfd1f46ad83d90cc83f56984a776  shobdo-embed-meta.json

# --- Optional Modality #7: Shobdo Guard v2.0 (<8 MB INT8 Safety/PII/Intent Firewall, EXP-GUARD-002 KEEP) ---
23f78129179f1ca470554ebf1061cb21e6242e9291a476b07aacff5fbdc769cf  shobdo-guard-v1-int8.onnx
ade1db43dfafa15c613db16c500adbfce10be0221d55619f390c6c67b618e3f5  shobdo-guard-meta.json

# --- Optional Modality #8: Shobdo Clear v2.0 (<2.5 MB INT8 Speech Enhancement, EXP-CLEAR-002 KEEP) ---
47e012c65554c67591a76f387c819dc3a009c13cede464f96ed68d6152948f49  shobdo-clear-v1-int8.onnx
027b997fa2be8719936232dfa7d3d82e4d81f2d8761153e0858779bfb0539c1c  shobdo-clear-meta.json

# --- Optional Modality #9: Shobdo Echo v1.0 (<6.5 MB INT8 Speaker ID & Diarization, EXP-ECHO-002e KEEP) ---
02419627154f5b4f6e6c5495a8f7c0313a0d5a463a7ffdf2f60a7d7d95a73f95  shobdo-echo-v1-int8.onnx
b5994db1d24ddc00dace46ed07a1563a9df09b7ed5d3e49803d24009502ca871  shobdo-echo-meta.json

# --- Optional Modality #10: Shobdo Bridge v2.0 (<15 MB Tri-Modal Audio/Vision/Text, EXP-BRIDGE-003 KEEP) ---
4193e78da85906180ff75a685c99d4f5089b4afffd642f1e2e4d3ba80fbdbcac  shobdo-bridge-audio-v1-int8.onnx
fd539659128a31e0207d9388d54646936b335061c7793489cfd5b9cb866c385c  shobdo-bridge-vision-v1-int8.onnx
52208f307002c8c8fc483d1f780f5fa054103702d4a96569e8f9e8805e780779  shobdo-bridge-text-v1-int8.onnx
cc3b304f3491cc551b9d3c1cb91140c8a056ec557b2bf6c5f1f95a5ede3191ee  shobdo-bridge-meta.json

# --- Optional Modality #11: Shobdo Vibe v1.0 (<4 MB INT8 Sentiment/Emotion/Register/Urgency, EXP-VIBE-001 KEEP) ---
8baa068a12f2092bc32a707c415db3981c4b9fd5df4af646b8b66558f6e970b4  shobdo-vibe-v1-int8.onnx
994e532a2c7fc70a0d61e0e23f3c4ac3a75c20dcb5dd477a3c1b10154729498a  shobdo-vibe-meta.json

# --- Optional Modality #12: Shobdo Rank v1.0 (<6 MB INT8 Cross-Encoder Reranker, EXP-RANK-001 KEEP) ---
e6f70868045e9b0c23ecec7a67d09b27c0e5fd38960804d47dbc38cc4ca05297  shobdo-rank-v1-int8.onnx
b0ee5fbd6a2257f6cce2e8a39a62992bd2d52ab77ea821771ca1986a33e62805  shobdo-rank-meta.json
```

### 1.5b Optional Modality #5: Shobdo Pulse v1.0 (`EXP-VAD-001 KEEP`, `256.59 KB` INT8)

Auto-discovered via `PulseONNX("web/models")` for causal 20 ms full-duplex VAD, endpointing, 6-class accent probing, and live SNR estimation (`results/telemetry/pulse_v1.json`, `0` leakage across `350,430` held-out frames):

| File | Bytes | Size | Ops (`DQL`+`MMI` / `ConvInteger`) | Runtime & Quality (`results/telemetry/pulse_v1.json`) | Full SHA-256 Digest |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `shobdo-pulse-v1-int8.onnx` | `262,750` | **`256.59 KB`** (`0.26 MB`) | `402` (`17`+`17` / `0`) | **`0.5286 ms/frame`** (**`37.8x` RT**), streaming parity `5.72e-06`, **`0.9542` AUROC** (`+10 dB: 0.9769`, `0 dB: 0.9362`, `-5 dB: 0.8953`, F1 `0.8922`) | `1074826a5ee7d7b77bc2962c3bd803af5999cdce6d843a471910e469e52605f1` |
| `shobdo-pulse-meta.json` | `2,618` | `2.56 KB` | JSON | `171,881` params, `40`-bin log-mel frontend, `6` accent labels | `6d54944b9374e36eafbc0d699a43ce9e2d62e15f337dda14e18d1b070ec6b151` |

### 1.5c Optional Modality #6: Shobdo Embed v2.0 (`EXP-EMBED-004 KEEP`, `10.81 MB` INT8)

Auto-discovered via `EmbedONNX("web/models")` for Bangla/Banglish/dialect/English Matryoshka (`64/128/256/384-d`) + 1-bit Binary (`48 B`) semantic retrieval and Hybrid BM25+Dense `ShobdoRAGIndex` (`results/telemetry/embed_v1.json`, `0` leakage across `241,696` clean-room training pairs):

| File | Bytes | Size | Ops (`DQL`+`MMI` / `ConvInteger`) | Runtime & Quality (`results/telemetry/embed_v1.json`) | Full SHA-256 Digest |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `shobdo-embed-v1-int8.onnx` | `10,810,532` | **`10.81 MB`** | `551` (`19`+`27` / `0`) | Parity `9.13e-08`, min INT8/FP32 cosine **`0.999961`**, **`0.8877` MRR@10** (`97.00%` R@10, **`0.9079` nDCG@10**; beats `e5-small` `0.8633` overall and Banglish **`0.9655` vs `0.7349`**; beats `MiniLM-L12-v2` `+0.6300`, `p=0.000999`), `64-d` **`0.8935`**, 1-bit Binary **`0.8733`** | `1de77abb83de2345319fd7bdf1b10f0f6b6bf4c695e814a8064d68ba938669d9` |
| `shobdo-embed-meta.json` | `1,346` | `1.31 KB` | JSON | `7,154,048` params, MRL dims `(64, 128, 256, 384)`, EMA `0.998`, hybrid BM25+RRF config | `5ed246745df07681df154e001cf061352f21dfd1f46ad83d90cc83f56984a776` |

### 1.5d Optional Modality #7: Shobdo Guard v2.0 (`EXP-GUARD-002 KEEP`, `6.21 MB` INT8)

Auto-discovered via `GuardONNX("web/models")` for Bangla/Banglish/English multi-head safety moderation, prompt-injection detection, 7-entity BIO PII redaction, and 6-class commercial vertical intent routing (`results/telemetry/guard_v1.json`, `0` leakage across `78,481` clean-room training rows and `600` held-out evaluation rows, `13/13` gates passing, `240/240` adversarial stress cases blocked):

| File | Bytes | Size | Ops (`DQL`+`MMI` / `ConvInteger`) | Runtime & Quality (`results/telemetry/guard_v1.json`) | Full SHA-256 Digest |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `shobdo-guard-v1-int8.onnx` | `6,213,368` | **`6.21 MB`** (`6,067.74 KB`) | `852` (`26`+`39` / `0`) | Parity `2.38e-05`, `10.69 ms`/sample 1T CPU, Safety Macro-F1 **`1.0000`**, Injection AUROC **`1.0000`**, PII Span F1 **`1.0000`** (Precision `1.0000`, Recall `1.0000`), Intent Acc **`0.8533`**, Benign FPR **`0.0000`** | `23f78129179f1ca470554ebf1061cb21e6242e9291a476b07aacff5fbdc769cf` |
| `shobdo-guard-meta.json` | `2,281` | `2.23 KB` | JSON | `3,907,099` params, `6` safety classes, `6` commercial intents, `15` BIO PII tags | `ade1db43dfafa15c613db16c500adbfce10be0221d55619f390c6c67b618e3f5` |

### 1.5e Optional Modality #8: Shobdo Clear v2.0 (`EXP-CLEAR-002 KEEP`, `1.39 MB` INT8)

Auto-discovered via `ClearONNX("web/models")` for causal ERB+CRM streaming speech enhancement ahead of Ear/Echo (`results/telemetry/clear_v1.json`, `0` leakage after scrubbing `88` exact + `81` near-duplicate overlaps, `9,899` steps with Perceptual 80-bin HTK Log-Mel L1 `weight=0.25`, `80` held-out test clips/SNR, `9/9` gates passing):

| File | Bytes | Size | `ConvInteger` / `MatMulNBits` | Runtime & Quality (`results/telemetry/clear_v1.json`) | Full SHA-256 Digest |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `shobdo-clear-v1-int8.onnx` | `1,386,526` | **`1.39 MB`** (`1,354.03 KB`) | `0` / `0` | Parity `3.58e-07`, `0.0753` 1T CPU RTF (**`13.3x` RT**), mean SI-SDR gain **`+7.89 dB`**, `0 dB` `+9.55 dB` / **`-16.86 pp`** Ear CER (`87.91% -> 71.05%`), `-5 dB` `+10.05 dB` / `-10.27 pp`, `+5 dB` `+8.52 dB` / `-12.02 pp` | `47e012c65554c67591a76f387c819dc3a009c13cede464f96ed68d6152948f49` |
| `shobdo-clear-meta.json` | `1,229` | `1.20 KB` | JSON | `728,291` params, causal ERB+CRM front-end (`16 kHz`) | `027b997fa2be8719936232dfa7d3d82e4d81f2d8761153e0858779bfb0539c1c` |

### 1.5f Optional Modality #9: Shobdo Echo v1.0 (`EXP-ECHO-002e KEEP`, `2.70 MB` INT8)

Auto-discovered via `EchoONNX("web/models")` for speaker verification and multi-speaker diarization (`results/telemetry/echo_v1.json`, `0` leakage across `1,284` training speakers and `64` disjoint test speakers / `768` trials, `11/11` gates passing):

| File | Bytes | Size | `ConvInteger` / `MatMulNBits` | Runtime & Quality (`results/telemetry/echo_v1.json`) | Full SHA-256 Digest |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `shobdo-echo-v1-int8.onnx` | `2,701,604` | **`2.70 MB`** (`2,638.29 KB`) | `0` / `0` | Parity `1.83e-07`, INT8 cos `0.999501`, EER **`1.04%`**, `64-d` MRL EER **`0.78%`**, AUROC **`0.9991`**, minDCF `0.0417`, 2-speaker DER **`14.09%`** | `02419627154f5b4f6e6c5495a8f7c0313a0d5a463a7ffdf2f60a7d7d95a73f95` |
| `shobdo-echo-meta.json` | `1,084` | `1.06 KB` | JSON | `1,933,728` params, ECAPA-TDNN-Lite (`384` ch, `128-d`/`64-d` MRL) | `b5994db1d24ddc00dace46ed07a1563a9df09b7ed5d3e49803d24009502ca871` |

### 1.5g Optional Modality #10: Shobdo Bridge v2.0 (`EXP-BRIDGE-003 KEEP`, `6.28 MB` INT8)

Auto-discovered via `BridgeONNX("web/models")` for tri-modal Audio/Vision/Text `384-d` MRL + Binary Platonic representations (`results/telemetry/bridge_v1.json`, `0` leakage across `28,108` training triples and `299` held-out triples, `10/10` gates passing):

| File | Bytes | Size | Ops (`DQL`+`MMI` / `ConvInteger`) | Runtime & Quality (`results/telemetry/bridge_v1.json`) | Full SHA-256 Digest |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `shobdo-bridge-audio-v1-int8.onnx` | `1,804,992` | **`1.80 MB`** (`1,762.69 KB`) | `224` (`11`+`11` / `0`) | `745,152` params, parity `1.79e-07`, cos `0.999933`, `A->I` MRR@10 **`0.8401`** (`R@10 95.65%`), `A->T` MRR@10 **`0.9330`** (`R@10 98.66%`) | `4193e78da85906180ff75a685c99d4f5089b4afffd642f1e2e4d3ba80fbdbcac` |
| `shobdo-bridge-vision-v1-int8.onnx` | `1,812,413` | **`1.81 MB`** (`1,769.93 KB`) | `219` (`6`+`6` / `0`) | `692,976` params, parity `2.09e-07`, cos `0.999970`, mean cross-modal CKA **`0.6163`** (`V-T` `0.7242`, `A-T` `0.5847`, `A-V` `0.5400`) | `fd539659128a31e0207d9388d54646936b335061c7793489cfd5b9cb866c385c` |
| `shobdo-bridge-text-v1-int8.onnx` | `2,664,680` | **`2.66 MB`** (`2,602.23 KB`) | `262` (`12`+`12` / `0`) | `1,216,672` params, parity `7.45e-08`, cos `0.999922`, `T->I` MRR@10 **`0.9939`** (`R@10 100.00%`) | `52208f307002c8c8fc483d1f780f5fa054103702d4a96569e8f9e8805e780779` |
| `shobdo-bridge-meta.json` | `2,299` | `2.25 KB` | JSON | `2,654,800` combined params (`6.28 MB` / `6,282,085` B total across all 3 towers) | `cc3b304f3491cc551b9d3c1cb91140c8a056ec557b2bf6c5f1f95a5ede3191ee` |

### 1.5h Optional Modality #11: Shobdo Vibe v1.0 (`EXP-VIBE-001 KEEP`, `2.99 MB` INT8)

Auto-discovered via `VibeONNX("web/models")` for Bangla/Banglish/English 3-sentiment, 7-emotion, 4-register, and urgency analysis (`results/telemetry/vibe_v1.json`, `0` leakage across `32,510` clean-room training rows, `432` held-out rows incl. `240` balanced `aplycaebous/BnSentMix` test rows, `11/11` gates passing):

| File | Bytes | Size | Ops (`DQL`+`MMI` / `ConvInteger`) | Runtime & Quality (`results/telemetry/vibe_v1.json`) | Full SHA-256 Digest |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `shobdo-vibe-v1-int8.onnx` | `2,991,181` | **`2.99 MB`** (`2,921.08 KB`) | `485` (`19`+`30` / `0`) | `1,781,392` params, parity `2.86e-06`, `9.87 ms`/sample 1T CPU, Sentiment F1 **`0.7105`** (`BnSentMix` `0.7293`, `+23.33 pp` vs lexical `p=0.001`), 7-Emo F1 **`0.7451`**, 4-Reg Acc **`82.29%`**, Urgency AUROC **`0.8588`** | `8baa068a12f2092bc32a707c415db3981c4b9fd5df4af646b8b66558f6e970b4` |
| `shobdo-vibe-meta.json` | `1,963` | `1.92 KB` | JSON | Selective MatMul-INT8 (`4` task heads FP32), opset `17`, `0` `MatMulNBits` | `994e532a2c7fc70a0d61e0e23f3c4ac3a75c20dcb5dd477a3c1b10154729498a` |

### 1.5i Optional Modality #12: Shobdo Rank v1.0 (`EXP-RANK-001 KEEP`, `4.96 MB` INT8)

Auto-discovered via `RankONNX("web/models")` for Bangla/Banglish/dialect/English Stage-2 cross-encoder reranking (`results/telemetry/rank_v1.json`, `0` leakage across `116,930` clean-room training pairs + `40,000`-doc GPU hard negatives and `900` held-out queries / `9,000` top-10 candidate pairs, `11/11` gates passing):

| File | Bytes | Size | Ops (`DQL`+`MMI` / `ConvInteger`) | Runtime & Quality (`results/telemetry/rank_v1.json`) | Full SHA-256 Digest |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `shobdo-rank-v1-int8.onnx` | `4,962,724` | **`4.96 MB`** (`4,846.41 KB`) | `451` (`19`+`27` / `0`) | `3,205,889` params, parity `1.91e-06`, CLS cos `0.999998`, `22.13 ms`/pair 1T CPU, Stage-2 MRR@10 **`0.6659`** (`cross_dialect` **`0.8209`**, `banglish_to_bangla` **`0.8124`** / `100.00%` R@10; vs `0.7971` Stage-1 `EXP-EMBED-001` pool) | `e6f70868045e9b0c23ecec7a67d09b27c0e5fd38960804d47dbc38cc4ca05297` |
| `shobdo-rank-meta.json` | `1,534` | `1.50 KB` | JSON | Selective MatMul-INT8 (`score_head` FP32), opset `17`, `0` `MatMulNBits` | `b0ee5fbd6a2257f6cce2e8a39a62992bd2d52ab77ea821771ca1986a33e62805` |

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

Across all **`10` matched FP32-vs-INT8 tasks** spanning Voice v2.1, Sense v2.3, and Read v2.3, an exact **`2^10` paired permutation test** (`paired_bootstrap_analyses.quantization_int8_minus_fp32_10matched_tasks`, `2,000` bootstrap resamples, `seed=20261206`) confirms **zero statistically significant quantization degradation**:

- **Exact `2^10` Permutation p-value:** **`p = 0.8203`**
- **Mean INT8 - FP32 Drift:** **`-0.053 pp`** (median **`-0.010 pp`**, bootstrap SE `0.1000 pp`, Cohen's $d_z = -0.1576$)
- **95% Paired Bootstrap CI:** **`[-0.274, +0.105] pp`** (straddles zero; `excludes_zero: false`)
- **Worst-Case Drift / Degradation:** **`+0.34 pp`** degradation (`BanglaTLit`; max abs delta **`0.94 pp`** improvement on `code_mix`, `shipped_v1_all_within_0_5pp: true`)

| # | Modality & Model | Matched Eval Split (`N`) | Metric (Lower is Better) | FP32 | Shipped INT8 | Delta (`INT8 - FP32`) | Quantization Strategy |
| :-: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | Voice v2.1 Lite (`EXP-VOICE-006`) | `bangla_asr_matched80` (`80`) | PER (`%`) | `4.59%` | `4.52%` | `-0.07 pp` | Safe-INT8 (`108` DSP/FiLM ops FP32) |
| 2 | Voice v2.1 Pro-A SF+ (`EXP-VOICE-006`) | `bangla_asr_matched80` (`80`) | PER (`%`) | `4.47%` | `4.45%` | `-0.02 pp` | Safe-INT8 (`67` DSP/FiLM ops FP32) |
| 3 | Sense v2.3 Pure-INT8 (`EXP-SENSE-008`) | `asr_fix` (`150`) | CER (`%`) | `4.53%` | `4.45%` | `-0.08 pp` | Pure-INT8 + tied `tgt_emb` |
| 4 | Sense v2.3 Pure-INT8 (`EXP-SENSE-008`) | `banglatlit_bn` (`150`) | CER (`%`) | `14.03%` | `14.37%` | `+0.34 pp` | Pure-INT8 + tied `tgt_emb` |
| 5 | Sense v2.3 Pure-INT8 (`EXP-SENSE-008`) | `code_mix` (`150`) | CER (`%`) | `12.40%` | `11.46%` | `-0.94 pp` | Pure-INT8 + tied `tgt_emb` |
| 6 | Sense v2.3 Pure-INT8 (`EXP-SENSE-008`) | `vashantor_dialect_bn` (`150`) | CER (`%`) | `17.00%` | `17.15%` | `+0.15 pp` | Pure-INT8 + tied `tgt_emb` |
| 7 | Read v2.3 (`EXP-READ-006`) | `ui_screenshots` (`300`) | CER (`%`) | `1.58%` | `1.58%` | `+0.00 pp` | Universal INT8 (`0` SGM) |
| 8 | Read v2.3 (`EXP-READ-006`) | `printed_multifont` (`300`) | CER (`%`) | `1.81%` | `1.81%` | `+0.00 pp` | Universal INT8 (`0` SGM) |
| 9 | Read v2.3 (`EXP-READ-006`) | `bengali_ocr_synthetic_test` (`400`) | CER (`%`) | `1.99%` | `2.10%` | `+0.11 pp` | Universal INT8 (`0` SGM) |
| 10 | Read v2.3 (`EXP-READ-006`) | `bn_htrd_handwritten` (`321`) | CER (`%`) | `6.88%` | `6.86%` | `-0.02 pp` | Universal INT8 (`0` SGM) |

*Additional modality transparency notes:*
- **Why Safe-INT8 pins Voice DSP & FiLM nodes to FP32:** Weight dynamic-range tomography (`interp_deep_v1.json`) reveals that Voice FP32-retained DSP layers reach **`137.1 dB`** peak dynamic range, far exceeding the `48.16 dB` (`20 * log10(256)`) 8-bit uniform quantization ceiling. Pinning DSP projections (`harmonic`, `noise`, `flap_gate`) plus `prosody` / `speaker_film` / `ap_head` in FP32 while quantizing backbone `MatMul` ops to `QUInt8` achieves Safe-INT8 compression (`8.82 MB` Lite / `9.48 MB` Pro) with **`-0.07 pp` / `-0.02 pp`** matched PER drift (note historical Wave A v2.0 `N=160` untruncated baseline `5.00%` Pro / `6.02%` Lite vs Human `10.54%`).
- **Read v2.3 Wild-Camera Stress Split (`read_v1.json`, `n=200`):** `3.31%` FP32 -> `3.23%` INT8 (`-0.08 pp` drift, beating live `Tesseract 5 ben` `17.65%` by `-14.42 pp`).
- **Ear FC22 v1.4 Streaming-INT8 (`EXP-EAR-008`, `ear_v1.json`):** Excluded from the 10-task matched test because FP32 evaluated full-utterance (`n=400..450`) while Selective-INT8 evaluated `320 ms` chunked streaming (`n=200` subset: SUBAK.KO **`7.71%`** Beam-8 CER vs `8.03%` FP32; IndicTTS **`7.76%`** Beam-8 / **`7.45%`** Beam-8+LM vs `8.75%` FP32; FLEURS-bn **`30.18%`** Beam-8 vs `30.66%` FP32), with deterministic streaming-vs-offline max absolute logit parity error **`1.72e-05`** (`1.7166e-05`).

### 2.2 1T / 2T / 4T Edge CPU Thread Scaling (`interp_deep_v1.json`)

Measured live on `onnxruntime` CPU (`repeats = 3`, `Linux`, `cpu_count = 4`) across all **5 shipped inference engines** (`thread_scaling.modalities`):

| Inference Engine | ONNX Artifact(s) | `1T` Latency | `2T` Latency (`Speedup` / `Eff.`) | `4T` Latency (`Speedup` / `Eff.`) | Recommended Edge Threads | Engineering Diagnosis |
| :--- | :--- | ---: | :---: | :---: | :---: | :--- |
| **Voice v2.1 Lite** | `shobdo-voice-v2-lite-int8.onnx` | `125.34 ms` | **`81.08 ms`** (`1.55x` / `77.3%`) | `165.85 ms` (`0.76x` / `18.9%`) | **`2T`** (`1T` single-thread WASM safe) | `2T` accelerates HiFi-GAN/ISTFT (`4T` oversubscribes) |
| **Voice v2.1 Pro-A SF+** | `shobdo-voice-v2-pro-int8.onnx` | `162.42 ms` | **`103.26 ms`** (`1.57x` / `78.7%`) | `227.32 ms` (`0.71x` / `17.9%`) | **`2T`** (`1T` single-thread WASM safe) | `2T` speeds up Matcha-Lite flow + DSP blocks by `+57.3%` |
| **Sense v2.3 (10-Mode)** | `shobdo-sense-{encoder,decoder}-int8.onnx` | **`83.73 ms`** | `90.88 ms` (`0.92x` / `46.1%`) | `237.61 ms` (`0.35x` / `8.8%`) | **`1T`** | Autoregressive token-by-token KV decode is barrier-bound on `>1T` |
| **Ear FC22 v1.4 (320 ms)** | `shobdo-ear-fc22-int8.onnx` | **`8.42 ms`** | `7.41 ms` (`1.14x` / `56.8%`) | `19.39 ms` (`0.43x` / `10.9%`) | **`1T`** | `<10 ms` streaming chunk favors lock-free `1T` execution |
| **Read v2.3 (DBNet+SVTR)** | `shobdo-read-{det,rec}-int8.onnx` | `350.92 ms` | **`218.48 ms`** (`1.61x` / `80.3%`) | `478.40 ms` (`0.73x` / `18.3%`) | **`2T`** (`1T` single-thread WASM safe) | `2T` speeds up `7.01 MB` DBNet+3L SVTR by `+60.6%` |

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
| **Lite 4-Modality (Default Edge)** | Voice Lite + Sense Enc/Dec + Ear + Read Det/Rec (`6`) | `87,288,887` | **`87.29 MB`** (`83.25 MiB`) | `347,610 B` (`0.35 MB`) | **`11.46x` smaller than `247M` BanglaT5 (`~1 GB`) alone**; full 4-modality offline stack |
| **Pro 4-Modality (Flagship TTS)** | Voice Pro + Sense Enc/Dec + Ear + Read Det/Rec (`6`) | `87,942,933` | **`87.94 MB`** | `347,607 B` (`0.35 MB`) | Upgrades Voice TTS to **`4.45%`** Matched80 / **`4.61%`** Pro PER (`+0.65 MB` over Lite; `5.00%` v2.0 `N=160` ref) |
| **Full All-7 Suite (Complete Zoo)** | Voice Lite + Pro + Sense Enc/Dec + Ear + Read Det/Rec (`7`) | `96,767,087` | **`96.77 MB`** (`92.28 MiB`) | `349,411 B` (`0.35 MB`) | Ships every v1.0.0 ONNX shard (`97.12 MB` with 6 sidecars; `98.44 MB` with `KN3-LM v2`; `98.70 MB` with both optional LMs) |
| **Voice-Only (Offline TTS)** | `shobdo-voice-v2-lite-int8.onnx` or `pro` (`1`) | `8,824,154` / `9,478,200` | **`8.82` / `9.48 MB`** | `1,804` / `1,801 B` | `24 kHz` 4-voice (`bn-IN`+`bn-BD`), **`50.2x` / `33.5x`** 1T RT (`EXP-VOICE-006`: **`4.52%` / `4.45%`** Matched80 PER; v2.0 `N=160` ref `6.02%` / `5.00%`) |
| **OCR-Only (Read v2.3)** | `shobdo-read-{det,rec}-int8.onnx` (`2`) | `7,007,132` | **`7.01 MB`** (`1.51 + 5.50`) | `2,256 B` | **`162.77 ms`** / 10-line page (**`15.83 MB`** with Voice Lite `8.82 MB` for offline narration); **`1.81%`** Printed, **`1.58%`** UI, **`3.23%`** Wild Camera, **`6.86%`** HTR CER |
| **Streaming ASR-Only (Ear v1.4)** | `shobdo-ear-fc22-int8.onnx` (`1`) | `23,306,086` | **`23.31 MB`** (+ `1.29 MB` `KN3-LM v2` / `0.26 MB` bigram) | `25,652 B` (+ `1,321,901 B` KN3 / `265,489 B` bigram) | `1.01 MB` cache RAM, **`8.66 ms`** / 320 ms chunk (**`0.0274`** RTF), **`6.38%`** `bn-BD` / **`6.19%`** `bn-IN` / **`30.63%`** `FLEURS-bn` with `KN3-LM v2` (`7.71%` / `7.76%` / `30.18%` Beam-8) |
| **Dialect / Sense-Only (10-Mode)** | `shobdo-sense-{encoder,decoder}-int8.onnx` (`2`) | `48,151,515` | **`48.15 MB`** (`21.18 + 26.97`) | `317,898 B` (`0.32 MB`) | **`92.4 tok/s`** 1T CPU, **`86.10%`** 5-region ID (`88.0%` Beam-4), `20.77x` smaller than BanglaT5-247M, `<punct>` `2.06%` CER (`EXP-SENSE-008`) |
| **Offline Speech-to-Speech Chain** | Ear + Sense Enc/Dec + Voice Lite (`4`) | `80,281,755` | **`80.28 MB`** | `345,354 B` (`0.35 MB`) | Full offline `Mic -> Ear -> Sense (<dialect>/<fix>) -> Voice` pipeline |
| **Offline Image-to-Speech Chain** | Read Det/Rec + Voice Lite (`3`) | `15,831,286` | **`15.83 MB`** | `4,060 B` | Offline camera/PDF accessibility reader (`Read -> Voice`) with `91.0%` clean Wave C bypass |
| **Full-Duplex VAD Gate (Pulse v1.0 Optional)** | `shobdo-pulse-v1-int8.onnx` (`1`) | `262,750` | **`0.26 MB`** (`256.59 KB`) | `2,618 B` | **`0.5286 ms`/20ms frame (`37.8x` RT)**, **`0.9542` AUROC** (`0.9769` @ 10 dB / `0.8953` @ -5 dB), `0` `ConvInteger` |
| **Multilingual Embeddings (Embed v1.0 Optional)** | `shobdo-embed-v1-int8.onnx` (`1`) | `10,810,489` | **`10.81 MB`** | `1,341 B` | **`0.7971` MRR@10** (`64-d`: `0.7973`, 1-bit Binary: `0.7825`), Banglish **`0.9615` MRR@10** vs `e5-small` `0.7349`, `0` `ConvInteger` |
| **Safety & PII Guardrail (Guard v2.0 Optional)** | `shobdo-guard-v1-int8.onnx` (`1`) | `6,213,368` | **`6.21 MB`** | `2,281 B` | **`1.0000` Safety Macro-F1**, **`1.0000` Injection AUROC**, **`1.0000` PII F1**, **`0.8533` Intent Acc**, `0.0000` Benign FPR, `10.69 ms`/sample 1T |
| **Speech Enhancement (Clear v2.0 Optional)** | `shobdo-clear-v1-int8.onnx` (`1`) | `1,386,526` | **`1.39 MB`** (`1,354.03 KB`) | `1,229 B` | **`+7.89 dB` mean SI-SDR**, `0 dB` `+9.55 dB` / **`-16.86 pp` Ear CER**, `0.0753` 1T RTF (`13.3x` RT), `0` `ConvInteger` |
| **Speaker ID & Diarization (Echo v1.0 Optional)** | `shobdo-echo-v1-int8.onnx` (`1`) | `2,701,604` | **`2.70 MB`** (`2,638.29 KB`) | `1,084 B` | **`1.04%` EER** (`64-d`: `0.78%`), **`0.9991` AUROC**, **`14.09%` 2-spk DER**, minDCF `0.0417`, `0` `ConvInteger` |
| **Tri-Modal Alignment (Bridge v2.0 Optional)** | `shobdo-bridge-{audio,vision,text}-v1-int8.onnx` (`3`) | `6,282,085` | **`6.28 MB`** (`1.80 + 1.81 + 2.66`) | `2,299 B` | **`0.8401` A->I**, **`0.9330` A->T**, **`0.9939` T->I MRR@10**, `0.6163` mean CKA, `0` `ConvInteger` |
| **Affect, Register & Urgency (Vibe v1.0 Optional)** | `shobdo-vibe-v1-int8.onnx` (`1`) | `2,991,181` | **`2.99 MB`** (`2,921.08 KB`) | `1,963 B` | **`0.7105`** Sentiment F1 (`BnSentMix` **`0.7293`**), **`0.7451`** 7-Emo F1, **`82.29%`** 4-Reg Acc, **`0.8588`** Urgency AUROC, `9.87 ms` 1T CPU, `0` `ConvInteger` |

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
#    Live ONNX audit: 149/149 passed, 14/14 categories, 0 advisories (results/telemetry/redteam_audit_v1.json)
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
| **[AutoResearch Experiment Log](AUTORESEARCH_LOG.md)** | Complete 54-experiment (`29 KEEP` / `23 DISCARD` / `2 BASELINE`) fixed-budget ledger (`12/12` live ONNX modalities, `Ear v1.4 + KN3-LM v2`, `Read v2.3`, `Voice v2.1`, `Sense v2.3`, `Pulse v1.0`, `Embed v2.0`, `Guard v2.0`, `Clear v2.0`, `Echo v1.0`, `Bridge v2.0`, `Vibe v1.0`, `Rank v1.0`) |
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
