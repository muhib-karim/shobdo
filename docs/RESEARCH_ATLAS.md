<p align="center">
  <img src="charts/shobdo_hero_banner.svg" alt="Shobdo v1.0.0 Research Atlas Banner" width="100%" />
</p>

# Shobdo Research Atlas (`v1.0.0`)

> **A visual, telemetry-grounded scientific compendium of clean-room Apache-2.0 four-modality Bangla Edge-AI: Voice TTS, Sense 10-Mode NLP, Ear Streaming ASR, and Read Bangla OCR.**

Every numerical result in this atlas is drawn verbatim from committed live telemetry ([`web/assets/metrics.json`](../web/assets/metrics.json), [`results/telemetry/*.json`](../results/telemetry/bench_v1.json), [`web/assets/inside_data.json`](../web/assets/inside_data.json), and [`autoresearch/results.tsv`](../autoresearch/results.tsv)). For exact ONNX tensor contracts, memory budgets, and cross-platform parity specifications, pair this document with the **[Architecture Deep Dive](ARCHITECTURE_DEEP_DIVE.md)** and the **[Technical Report](TECHNICAL_REPORT.md)**.

---

## 1. Scientific Thesis: Why Clean-Room `<30 MB` Bangla Edge-AI Matters

Bengali (`বাংলা`) is spoken by **270M+ people** across Bangladesh (`bn-BD`) and West Bengal, India (`bn-IN`), making it one of the world's largest languages yet chronically underserved by deployable open-weight speech and script intelligence. Practical edge deployment for Bangla encounters four compounding scientific and legal barriers:

1. **Non-Literal Morphophonology & Visual-Logical Script Mismatch:** Standard Colloquial Bengali (`চলিৎ বাংলা`) diverges sharply from literal Sanskritic orthography via inherent schwa deletion (`অ-লোপ`), progressive vowel harmony (`অতি -> oti`, `নদী -> nodi`), front-low `এ -> æ` lowering, and conjunct assimilation (`ক্ষ -> kkh`, `জ্ঞ -> gg~`). Visually, Bengali dependent vowel signs (*kars* such as `ি`, `ে`, `ৈ`) render **to the left** of the consonant they logically follow in Unicode, breaking purely local CTC recognizers.
2. **Dialectal Diversity & Code-Mixed Reality:** Daily Bangla spans five deeply divergent Bangladeshi regional varieties (Barishal, Chittagong, Mymensingh, Noakhali, Sylhet), Romanized Banglish (`ami banglay gan gai`), and hybrid Bengali-English code-mixing (`office-এ meeting আছে`), where subword tokenizers fragment informal spellings unpredictably.
3. **Cloud Dependency vs Device Constraints:** Most existing Bangla neural models exceed `500 MB - 2 GB`, require server-side GPUs or API keys, and fail on low-RAM mobile browsers, offline Android keyboards, and rural connectivity. Shipping locally inside static Progressive Web Apps (PWAs) and Android bundles demands **every ONNX shard stay strictly under `30 MB`** with universal standard operators (**zero `ConvInteger`**, **zero mandatory `MatMulNBits`**).
4. **Clean-Room Apache-2.0 Licensing:** Many public Bangla speech, OCR, and parallel corpora carry copyleft (`CC-BY-SA-4.0`), non-commercial (`CC-BY-NC`), or unverified web-scrape restrictions that legally taint downstream model weights. Shobdo enforces a fail-closed SPDX provenance registry ([`data/provenance_registry.json`](../data/provenance_registry.json)) restricted exclusively to `Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, and `OFL-1.1`.

<p align="center">
  <img src="charts/v2_pareto_frontier.svg" alt="Shobdo v1.0 Edge Pareto Frontier across all four modalities" width="100%" />
</p>

### Four-Modality Edge Frontier vs Monolithic Baselines

| Modality | Shipped Shobdo v1.0 Artifact | Params | INT8 Edge Size | 1-Thread CPU Speed | Verified Held-Out Quality | Reference / Baseline Comparison |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **Voice TTS** | `shobdo-voice-v2-{pro,lite}-int8.onnx` | `4.64M` / `3.97M` | **`9.95 MB`** / **`9.13 MB`** | **`28.37x`** / **`42.01x`** RT | **`5.00%`** / **`6.02%`** PER (`N=160`, 4 `bn-IN`+`bn-BD` voices) | Beats held-out human studio recordings (`10.54%` PER; `bn-BD` `12.84%`) |
| **Sense NLP** | `shobdo-sense-{encoder,decoder}-int8.onnx` | `45.26M` | **`48.13 MB`** (`21.16 + 26.97 MB`) | **`90.2 tok/s`** | **`86.00%`** Vashantor 5-Region ID; `<punct>` **`2.32%`** CER; Rambler WER `15.98% -> 9.66%` | `5.5x` fewer params and `~20x` smaller than `247M` BanglaT5 (`~1 GB`) |
| **Ear ASR** | `shobdo-ear-fc22-int8.onnx` | `20.56M` | **`23.31 MB`** (`1.01 MB` cache) | **`8.44 ms`** / 320 ms (`0.0267` RTF) | Stream Beam-8 CER **`12.44%`** (`bn-IN`), **`16.59%`** (`bn-BD`), **`46.14%`** (FLEURS OOD) | `1.72e-05` stream-vs-offline parity; `0 ConvInteger`; `-24.28 pp` over Ear v1.0 |
| **Read OCR** | `shobdo-read-{det,rec}-int8.onnx` | `3.09M` (train) | **`6.19 MB`** (`1.51 + 4.69 MB`) | **`164.41 ms`** / 10-line page | UI **`1.70%`**, Printed **`2.14%`**, Synth **`3.67%`**, Handwritten **`19.27%`** CER | Beats `Tesseract 5 ben` (`16.39%`, `13.45%`, `50.08%`, `73.15%`) at `6x-12x` lower latency |

<p align="center">
  <img src="charts/v2_multimodal_pipeline.svg" alt="Shobdo v1.0 Unified Four-Modality Offline Pipeline" width="100%" />
</p>

---

## 2. The Four Model Families: Equations, Innovations & Live Telemetry

### 2.1 Shobdo Voice v2.0: Articulatory Transplant, Source-Filter DSP & Safe-INT8

Shobdo Voice replaces heavy neural upsampling vocoders (such as HiFi-GAN or diffusion decoders) with a **feed-forward RoPE Transformer + Depthwise Conv1d** acoustic predictor driving a **25,862-parameter cepstral source-filter head** at 24 kHz (`hop = 256`, `93.75 frames/s`).

#### Phonology v2.0 + Articulatory Weight Transplant
Modeling Bengali schwa deletion, progressive vowel harmony, `এ -> æ` lowering, conjunct assimilation, and Hayes & Lahiri (1991) 3-level prosodic weight more than triples clean forced-alignment supervision on `SPRINGLab/IndicTTS_Bengali` (`22.9%` literal grapheme -> `62.1%` Phonology v0.1 -> `71.5%` Phonology v0.2), while Phonology v2.0 + 10-stage `shobdo_norm` adds a further **`+2.92 pp`** lift on held-out recordings (`75.83% -> 78.75%`, 95% CI `[+0.42%, +5.83%]`, mean token probability `0.6232 -> 0.6311`, `p = 0.001`).

At initialization, Shobdo transplants `n4ze3m/tiny-voca` (Apache-2.0) English phoneme embeddings into Bengali's 67-symbol append-only schema (`0..45` v1 prefix + `46..63` English bridge phones + `64..66` nasal diphthongs and `<br>`) via linear articulatory mixtures:

$$\mathbf{e}_{\text{ট}\,(w)} = 0.70\,\mathbf{e}_t + 0.30\,\mathbf{e}_{\text{ɹ}}, \qquad \mathbf{e}_{\text{ড}\,(q)} = 0.70\,\mathbf{e}_d + 0.30\,\mathbf{e}_{\text{ɹ}}$$

$$\mathbf{e}_{\text{ড়}\,(R)} = 0.60\,\mathbf{e}_{\text{ɾ}} + 0.40\,\mathbf{e}_{\text{ɹ}}, \qquad \mathbf{e}_{V\sim} = 0.75\,\mathbf{e}_V + 0.25\,\mathbf{e}_{\text{ŋ}}$$

Omitting articulatory seeding (`ablation_plain_3k`) collapses `ট` retroflex accuracy to `38.30%` and `ড` accuracy to `12.90%`, whereas articulatory initialization preserves `91.49%` (`ট`) and `83.87%` (`ড`).

#### Hard-Contrast Voice v2.0 Objectives & Multi-Locale FiLM
Auditing v0.3's 10x10 hard-contrast confusion matrix revealed two concentrated Bengali failure modes: oralization of phonemic nasal vowels (`a~ -> a`, `69.6%` row error) and alveolarization of the ballistic retroflex flap (`R -> r`, `31.8%` row error). Voice v2.0 directly targets both via three specialized spectral and geometric losses alongside multi-locale Speaker FiLM (`in_male`, `in_female`, `bd_female`, `bd_male` trained across `10,582` accepted clips = `18.69 h` on NVIDIA L4):

1. **Nasal-Band Formant & Spectral-Slope Loss (`N=2048`, `150 - 1800 Hz`, `5x` nasal frame weight):**
   $$\mathcal{L}_{\text{nasal}} = \frac{\sum_{f,t} w_{f,t} \,|\log |X_{f,t}| - \log |\hat{X}_{f,t}||}{\sum w_{f,t}} + 0.5\,\frac{\sum_{f,t} w_{f,t}\,|\Delta_f \log |X_{f,t}| - \Delta_f \log |\hat{X}_{f,t}||}{\sum w_{f,t}}$$
2. **Retroflex-Flap Transient Loss (`N=256`, `hop=64`, `1.2 - 3.2 kHz` F3 dip, `4x` flap weight):** Preserves the sub-25 ms ballistic tongue-tip strike of `ড়` without temporal smearing.
3. **Articulatory Margin Loss (`m = 7.5`):** Enforces minimum L2 separation across 7 Bengali minimal pairs `{(a~,a), (O~,O), (i~,i), (u~,u), (R,r), (w,t), (q,d)}`:
   $$\mathcal{L}_{\text{margin}} = \frac{1}{|\mathcal{P}|}\sum_{(a,b)\in\mathcal{P}} \max\left(0,\; m - \|\mathbf{e}_a - \mathbf{e}_b\|_2\right)^2$$

#### Safe-INT8 & Untruncated Multi-Locale Dual-ASR Breakthrough
Quantizing source-filter cepstral projections destroys harmonic phase fidelity; `shobdo_voice/quantize.py` pins all **`6`** DSP vocoder projection nodes in FP32 while applying per-channel `QUInt8` dynamic quantization to encoder/prosody/acoustic `MatMul` ops, shrinking Voice v2 to **`9.13 MB`** (Lite) and **`9.95 MB`** (Pro-A SF+) with negligible PER drift (`+0.08%` Lite, `+0.03%` Pro-A). Once Wave A's `max_new_tokens=160` BanglaASR truncation artifact was fixed (`max_new_tokens=440`, `N=160` = 40/voice), **both Safe-INT8 models beat held-out human studio speech across all four Indian and Bangladeshi voices**:

<p align="center">
  <img src="charts/v2_voice_per.svg" alt="Shobdo Voice v2.0 BanglaASR PER across bn-IN and bn-BD" width="92%" />
</p>

| System (`N=160`, Untruncated `BanglaASR`) | Safe-INT8 Size | 1T CPU Speed | Overall PER (↓) | `bn-IN` PER | `bn-BD` PER | `bd_female` | `bd_male` | `in_male` | `in_female` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Human Studio Reference (`IndicTTS` + `SUBAK.KO`) | Studio WAV | - | `10.54%` | `6.72%` | `12.84%` | `14.14%` | `11.49%` | `5.59%` | `7.83%` |
| **Shobdo Voice v2.0 Lite Safe-INT8** (`3.97M`) | **`9.13 MB`** | **`42.01x` RT** | **`6.02%`** | `5.87%` | `6.12%` | `7.29%` | **`4.88%`** | `5.41%` | `6.32%` |
| **Shobdo Voice v2.0 Pro-A SF+ Safe-INT8** (`4.64M`) | **`9.95 MB`** | **`28.37x` RT** | **`5.00%`** | **`5.13%`** | **`4.92%`** | **`3.17%`** | `6.74%` | **`4.77%`** | **`5.48%`** |

#### Mechanistic Discovery: The Acoustic Attention Paradox
Direct 22-point sublayer bypass lesions on 40 held-out Bengali sentences (`web/assets/inside_data.json`) revealed a stark `7.2x` functional asymmetry: disabling **all 5 acoustic self-attention blocks** (`741,120` weights = `16.4%` of total parameters) increases PER by only **`+1.28%`** (`10.99% -> 12.27%`), whereas disabling Conv+FFN in just Acoustic blocks 1-3 spikes PER by **`+9.23%`** (`10.99% -> 20.22%`). This directly motivated `Config(acoustic_attention=False)` (`shobdo-voice-lite` SE-FiLM, replacing acoustic attention with zero-init dilated depthwise convolutions `(2,4,8,4,2)` and O(T) masked global SE FiLM). Conversely, Voice v2.0 lesions (`n=60`) proved token-encoder self-attention carries phonetic place contrast: muting encoder attention drops `ড` (`retroflex_d`) accuracy by **`-35.30 pp`** (`88.24% -> 52.94%`) even when aggregate PER barely moves.

<p align="center">
  <img src="charts/v2_mechanistic_xray.svg" alt="Shobdo Mechanistic Interpretability X-Ray" width="100%" />
</p>

---

### 2.2 Shobdo Sense v2.0 & v0.3: Looped Articulatory Seq2Seq & Loop-2 Dialect Peak

Standard BPE tokenizers shatter informal Banglish (`valobashi` / `bhalobasi` / `vlobashi`) and regional Bengali dialects into erratic subwords. Shobdo Sense instead encodes raw NFC + composed-nukta characters (`197` symbols in v2.0, `187` in v0.3) paired with a **20-dimensional binary script & articulatory vector** (script flags, word boundaries, vowel/consonant/hasanta/nasal class, velar/palatal/retroflex/dental/labial place, aspiration, voicing).

#### Weight-Tied Looped Encoder with Input Injection & Loop-2 Regional Head
To pack `24` effective encoder layers (`6` physical blocks x `4` recurrent passes in Sense v2.0; `5 x 4 = 20` in v0.3) into a **`21.16 MB`** INT8 encoder shard, `LoopedArticulatoryEncoder` iterates shared blocks with damped input-injection residuals and learned per-loop embeddings:

$$\mathbf{h}^{(0)} = \left(\mathbf{E}_{\text{char}}(\mathbf{s}) + \mathbf{W}_f \mathbf{f}\right) \odot \mathbf{m}, \qquad \tilde{\mathbf{h}}^{(\ell)} = \begin{cases} \mathbf{h}^{(0)} + \mathbf{e}_{\text{loop}}^{(0)} & \ell = 0 \\ \frac{1}{2}\mathbf{h}^{(\ell-1)} + \frac{1}{2}\mathbf{h}^{(0)} + \mathbf{e}_{\text{loop}}^{(\ell)} & \ell \ge 1 \end{cases}$$

$$\mathbf{h}^{(\ell)} = \mathcal{B}_6 \circ \cdots \circ \mathcal{B}_1\!\left(\tilde{\mathbf{h}}^{(\ell)}\right)$$

Linear CKA probing across loops reveals a sharp semantic phase transition at **Loop 2 -> Loop 3 (`CKA = 0.9444`, vs `0.9794` at 1->2 and `0.9733` at 3->4)**. Tapping mean-pooled Loop-2 states fused with final encoder states (`Linear(2 d_model, 5)` trained with Class-Balanced Focal Loss) yields **`85.73%`** standalone Loop-2 region accuracy (`Barishal 95.19%`, `Chittagong 91.20%`, `Mymensingh 90.64%`, `Noakhali 86.36%`, `Sylhet 65.24%`) and pushes end-to-end Vashantor 5-region identification to a new record **`86.00%`** (`+1.80 pp` over v0.3 `84.20%`).

<p align="center">
  <img src="charts/v2_dialect_map_and_modes.svg" alt="5-Region Bangladeshi Dialect Map and 10 Sense Control Modes" width="100%" />
</p>

#### Regularization, Tied INT8 Decoder Gather & Honest T4 Compute Audit
- **R-Drop Symmetric KL Consistency & Cosine-Tail SWA:** Training combines label-smoothed cross-entropy with ramped symmetric KL across doubled dropout passes:
  $$\mathcal{L}_{\text{R-Drop}} = \frac{1}{2}\!\left(\mathcal{L}_{\text{CE}}^{(1)} + \mathcal{L}_{\text{CE}}^{(2)}\right) + \alpha(t)\,\frac{1}{2}\!\left(D_{\text{KL}}(p_1 \| p_2) + D_{\text{KL}}(p_2 \| p_1)\right)$$
- **Tied `tgt_emb` INT8 Rewrite (`16.8 MB` Saved):** Rewriting the decoder's `Gather` node to dequantize `lm_head`'s per-channel `QUInt8` weight on the fly keeps the entire `45.26M` Sense v2.0 bundle at **`48.13 MB`** (`21.16 MB` encoder + `26.97 MB` decoder, strictly `<30 MB/shard`) at **`90.2 tok/s`** 1T CPU with 100% PyTorch-vs-ONNX probe parity.
- **4-Loop Depth Emergence (`sense_v2.json`):** Evaluating the exact same trained weights at `n_loops = 1, 2, 3, 4` cuts `BanglaTLit` CER from **`155.77% -> 64.26% -> 20.37% -> 16.03%`** (and in v0.3 from `66.15% -> 9.65% -> 8.21% -> 7.37%`), proving that recurrent weight sharing genuinely performs multi-step phonological and morphological refinement.
- **Honest Compute-Budget Comparison (`v0.3` L4 vs `v2.0` T4):** While Sense v2.0 (`EXP-SENSE-001`, Tesla T4, `612k` rows, `0` leakage) achieved the `86.00%` 5-region ID record, `<punct>` `2.32%` CER (`92.61` chrF++), and `<fix>` `5.52%` CER (`89.47` chrF++), completing ~6k steps across 10 modes under T4 R-Drop 2x overhead left CER headroom on `BanglaTLit` (`15.10%` Beam-4 vs v0.3 `7.37%`), `Vashantor` (`17.35%` Beam-4 vs v0.3 `17.76%` de-leaked / `10.67%` baseline), and sparse new modes (`<norm>` `27.52%`, `<register>` `64.29%`, `<roman>` `70.99%`, `<en>` `70.67%`). Meanwhile, strict zero-shot evaluation on `158` unseen `Rambler-Bangla` dictation utterances confirms Sense `<fix>` cuts WER from **`15.98% -> 9.66%`** (`-6.32 pp`) and CER from **`4.00% -> 2.91%`**.

<p align="center">
  <img src="charts/sense_loop_ablation.svg" alt="Shobdo Sense Looped Encoder Depth Scaling Curve" width="90%" />
</p>

---

### 2.3 Shobdo Ear v1.2 (`ShobdoEar-FC22`): Cache-Aware Streaming FastConformer ASR

Shobdo Ear solves real-time offline Bangla + Banglish speech recognition inside `<25 MB` with zero `ConvInteger` ops and **`1.01 MB`** fixed FP16 streaming cache RAM.

#### Causal 8x Stem Ring Buffers, Causal ALiBi & Self-Conditioned CTC
Raw 16 kHz audio (`0.97` pre-emphasis, 512-pt Hann STFT, `400`-sample window, `160`-sample hop, 80-bin Slaney log-mel verified `<= 1e-4` across Python and JS) enters an 8x causal depthwise-separable Conv2d stem (`10 ms -> 80 ms`, `12.5 Hz`) with **3 explicit causal ring-buffer caches** (`cache_s1`, `cache_s2`, `cache_s3`, 2 frames each) and causal channel RMSNorm. Fourteen Pre-Norm Macaron FastConformer blocks (`d_model=256`, `heads=4`, `d_ff=896`, `conv_k=9`, residual init scale `(2L)^{-1/2}`) attend strictly causally over a rolling `left_ctx = 64` (`5.12 s`) window with **Causal ALiBi** slopes $m_h = 2^{-h}$ and an explicit `cache_len` mask that prevents early chunks from attending to unpopulated zero-initialized cache slots:

$$\operatorname{Attn}_h(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{d_h}} - m_h \cdot \max(0,\, p_q - p_k) + M_{\text{causal}}(\text{cache\_len})\right) V_h$$

At intermediate layers $\ell \in \{5, 10\}$, **Self-Conditioned CTC (SC-CTC)** projects intermediate posteriors (`vocab = 1,025` bilingual BPE + `<blank>=0`, blank bias initialized to `-1.0`) back into the residual stream:

$$\mathbf{p}^{(\ell)} = \operatorname{softmax}\!\left(W_{\text{ctc}}\operatorname{RMSNorm}(\mathbf{h}^{(\ell)})\right), \qquad \mathbf{h}^{(\ell)} \leftarrow \mathbf{h}^{(\ell)} + W_{\text{sc}} \mathbf{p}^{(\ell)}$$

Trained for `18,000` steps over **`74.52 hours`** of strictly anti-leaked clean-room speech (`SUBAK.KO` `59.02 h` + `IndicTTS` `18.46 h` + `Ben-10` `0.51 h`, `32,825` utterances, `0` leakage violations) with SpeedPerturb (`0.9-1.1x`), SNR jitter, SpecAugment, and `EMA 0.999`, `EXP-EAR-004` achieves **`1.72e-05`** max numerical error between chunked 320 ms streaming and full-utterance inference, cutting `SUBAK.KO` streaming INT8 CER by **`-24.28 pp`** (`40.87% -> 16.59%`) and `IndicTTS` by **`-17.18 pp`** (`29.62% -> 12.44%`) at **`8.44 ms` / 320 ms chunk (`0.0267` RTF)** in **`23.31 MB`**.

<p align="center">
  <img src="charts/v2_ear_footprint.svg" alt="Shobdo Ear FC22 footprint and held-out CER/WER" width="92%" />
</p>

---

### 2.4 Shobdo Read v2.0: Anisotropic `DBNet-Lite` + SGM-Stripped `SVTR-LCNet` OCR

Bengali OCR fails under generic Latin pipelines for two geometric reasons: upper *matra* headlines + lower *u-kar* / *ri-kar* descenders get clipped by isotropic detectors, and visual-left *kars* (`ি`, `ে`, `ৈ`) appear horizontally before the consonant they follow in logical Unicode NFC order.

1. **Anisotropic `DBNet-Lite` (`375,313` params, `val_mask_iou = 0.9126`, `1.51 MB` FP32 ONNX):** A 4-stage depthwise-separable FPN predicts text-line probability maps (Dice + BCE loss) expanded asymmetrically during post-processing (`unclip_y = 1.9` vs `unclip_x = 1.4`) to keep every upper and lower Bengali diacritic intact inside the `H = 48` line crop.
2. **SGM-Stripped `SVTR-LCNet` (`2,712,108` training params, `4.69 MB` INT8 ONNX, `0` SGM nodes):** A 5-stage `H = 48 -> 1` vertical-collapse CNN + sinusoidal 1D positional encoding + **2 global MHSA blocks** (`_GlobalBlock`) captures horizontal cross-glyph dependencies to emit logical NFC Unicode directly in 1 non-autoregressive CTC pass (`188` canonical symbols). During training only, a learned-query cross-attention Guided Training of CTC (`SGMHead`) aligns character queries over visual memory; `strip_sgm_for_export()` discards `SGMHead` completely before ONNX export.
3. **Exact-Valley-Match Handwriting Curation & 2-Stage Curriculum (`EXP-READ-003`):** Filtering `BN-HTRd` handwritten pages with an exact valley-count alignment criterion rejected `598` misaligned pages and preserved `3,208` clean lines (`2,428` train / `559` val / `221` test). Training Stage 1 (`8,500` steps clean printed/UI/synthetic, `11` SIL OFL 1.1 Bengali fonts via HarfBuzz/RAQM) -> Stage 2 (`2,500` steps 80/20 replay + printed-guarded Tail SWA `k=4`) beat `Tesseract 5 ben` across every single split at **`6.19 MB` total INT8** (`0.00%` printed INT8 degradation, **`164.41 ms`** per 10-line page):

<p align="center">
  <img src="charts/v2_read_footprint.svg" alt="Shobdo Read v2.0 Bangla OCR vs Tesseract 5 ben" width="92%" />
</p>

| Held-Out Split | Shobdo Read v2.0 FP32 CER | Shobdo Read v2.0 INT8 CER (↓) | Shobdo Exact (↑) | Shobdo 1T Latency | `Tesseract 5 ben` CER (↓) | Speedup / CER Gain |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **UI Screenshots (`n=300`)** | `1.67%` | **`1.70%`** | **`73.00%`** | `10.89 ms/line` | `16.39%` (`76.85 ms`) | **`9.6x` lower CER**, `7.1x` faster |
| **Printed Multi-Font (`n=300`)** | `2.14%` | **`2.14%`** (`0.00%` Δ) | **`69.33%`** | `13.10 ms/line` | `13.45%` (`84.22 ms`) | **`6.3x` lower CER**, `6.4x` faster |
| **Synthetic Test (`n=400`)** | `3.72%` | **`3.67%`** (`-0.05%` Δ) | **`80.50%`** | `4.49 ms/line` | `50.08%` (`54.17 ms`) | **`13.6x` lower CER**, `12.1x` faster |
| **Real Handwritten `BN-HTRd` (`n=221`)** | `19.10%` | **`19.27%`** | `0.90%` | `14.87 ms/line` | `73.15%` (`159.76 ms`) | **`-53.88 pp` lower CER**, `10.7x` faster |

---

## 3. The Karpathy AutoResearch Chronicle: How Negative Results Built the Frontier

Shobdo operates under a strict fixed-budget **Karpathy AutoResearch** protocol ([`autoresearch/program.md`](../autoresearch/program.md), [`autoresearch/results.tsv`](../autoresearch/results.tsv)): every hypothesis specifies a commit SHA, GPU budget, edge size gate, and primary held-out metric, and is adjudicated strictly as `KEEP` or `DISCARD` with **zero cherry-picking**. Crucially, all four `DISCARD` experiments stayed in the ledger because each negative result exposed a root cause that directly drove the subsequent breakthrough.

<p align="center">
  <img src="charts/v2_autoresearch_trajectory.svg" alt="Karpathy AutoResearch Trajectory across all 4 tracks" width="100%" />
</p>

```mermaid
flowchart TD
    subgraph EAR["Ear ASR Track (Primary: SUBAK Stream INT8 CER)"]
        E1["EXP-EAR-001 [DISCARD]<br/>Post-LN 14L FastConformer<br/>CTC blank collapse @ step 7k (100% CER)"]
        E2["EXP-EAR-002 [KEEP]<br/>Pre-Norm + Causal ALiBi + RMSNorm stem<br/>Blank bias -1.0 -> 40.87% CER (+19.8pp stream gap)"]
        E4["EXP-EAR-004 [KEEP - FRONTIER]<br/>3-Stage Stem Caches + cache_len Mask + 74.52h<br/>SpeedPerturb/EMA + Beam-8 -> 16.59% CER (23.31 MB)"]
        E1 -->|"Diagnosed Post-LN gradient blowup"| E2
        E2 -->|"Diagnosed stateless-stem chunk mismatch"| E4
    end

    subgraph READ["Read OCR Track (Primary: Printed INT8 CER)"]
        R1["EXP-READ-001 [KEEP]<br/>2-GlobalBlock SVTR + DBNet-Lite<br/>Printed 2.56% CER (6.19 MB)"]
        R2["EXP-READ-002 [DISCARD]<br/>3-GlobalBlock + unfiltered BN-HTRd<br/>Handwritten 61.52% vs Tess 73.15%,<br/>but Printed regressed 2.56%->2.80% (7.01 MB)"]
        R3["EXP-READ-003 [KEEP - FRONTIER]<br/>Lean 2-GlobalBlock + Exact-Valley Filter (598 bad rejected)<br/>2-Stage Curriculum + Tail SWA -> Printed 2.14%,<br/>UI 1.70%, Handwritten 19.27% (6.19 MB)"]
        R1 --> R2
        R2 -->|"Revealed label noise & capacity bloat"| R3
    end

    subgraph VOICE["Voice TTS Track (Primary: BanglaASR PER)"]
        V0["EXP-VOICE-000 [BASELINE]<br/>v0.2 GAN bn-IN FP32: 7.81% PER (22.55 MB)"]
        V1["EXP-VOICE-001 [KEEP]<br/>Wave A Multi-Locale bn-IN+bn-BD Safe-INT8<br/>9.13/9.95 MB (160-tok ASR truncation found)"]
        V1B["EXP-VOICE-001b [KEEP - FRONTIER]<br/>Untruncated 440-tok Dual-ASR (N=160)<br/>Pro-A 5.00% / Lite 6.02% vs Human 10.54%"]
        V2["EXP-VOICE-002 [DISCARD]<br/>Single-speaker d9/d1 + decoupled GAN<br/>bn-IN improved (5.07%), Pro 5.04% (missed 5.00% due to small 218/227 bn-BD pool)"]
        V0 --> V1 --> V1B
        V1B -->|"Tested single-speaker purity vs pool size"| V2
    end

    subgraph SENSE["Sense NLP Track (Primary: Vashantor CER / Region ID)"]
        S0["EXP-SENSE-000 [BASELINE]<br/>v0.3 4-Mode 5x4: 10.67% CER, 84.2% ID (38.68 MB)"]
        S1["EXP-SENSE-001 [KEEP - v2 FRONTIER]<br/>v2.0 10-Mode 6x4 + Loop-2 Head (48.13 MB)<br/>Record 86.0% Region ID, 2.32% punct, 18.17% Vashantor"]
        S3["EXP-SENSE-003 [DISCARD]<br/>150m T4 cold-start + 8,980 Ear fix pairs + synthetic polish<br/>register -52.95pp (11.34%), BanglaTLit B4 14.68%,<br/>but Vashantor shifted 18.17%->21.67%"]
        S0 --> S1
        S1 -->|"Proved synthetic oversampling shifts dialect prior"| S3
    end
```

### Deep Post-Mortems of the Four Negative (`DISCARD`) Discoveries

1. **`EXP-EAR-001` (`DISCARD`, `val_cer = 100.00%` -> Unlocked `EXP-EAR-002` & `EXP-EAR-004`):**
   - *What failed:* A 14-layer Post-LN FastConformer stalled at CTC loss `5.76` by step 7,000 and collapsed completely onto `<blank>` predictions (`100%` CER).
   - *Root cause discovered:* Deep Post-LN residual variance combined with unbounded Conv2d stem activations pushed early gradients into the trivial all-blank CTC basin.
   - *Breakthrough engineered:* Switching to **Pre-Norm + `(2L)^{-1/2}` residual projection scaling + Causal ALiBi + causal channel `RMSNorm` inside the 8x stem + `ctc_head.bias[0] = -1.0`** immediately broke blank collapse (`EXP-EAR-002`, `21.04%` FP32 `SUBAK.KO` CER). Then diagnosing the remaining `+19.83 pp` gap between full-utterance (`21.04%`) and chunked streaming (`40.87%`) pinpointed missing Conv2d stem boundary context and unmasked zero-padded KV cache slots, solved completely in `EXP-EAR-004` via `cache_s1..s3` + `cache_len` mask (`1.72e-05` parity, **`16.59%` streaming Beam-8 CER**).
2. **`EXP-READ-002` (`DISCARD`, Printed `2.56% -> 2.80%` -> Unlocked `EXP-READ-003`):**
   - *What failed:* Expanding `SVTR-LCNet` from 2 to 3 `_GlobalBlock`s (`6.19 MB -> 7.01 MB`) and mixing `3,209` unfiltered `BN-HTRd` handwritten lines into single-stage training beat Tesseract on handwriting (`61.52%` vs `73.15%`) but degraded the primary printed metric (`2.56% -> 2.80%`).
   - *Root cause discovered:* Two defects acted together: (a) `598` handwritten pages in `BN-HTRd` had horizontal projection valley counts mismatched against ground-truth transcript line counts, injecting severely misaligned line-label pairs; (b) mixing noisy handwriting from step 0 with a heavier 3-block head diluted sharp printed glyph boundaries.
   - *Breakthrough engineered:* Reverting to the lean 2-block `6.19 MB` architecture, applying an **exact-valley-match page filter** (`3,208` verified aligned lines), and training a **2-stage curriculum** (`8.5k` clean printed/UI/synth -> `2.5k` 80/20 replay + printed-guarded Tail SWA) simultaneously improved printed CER (`2.56% -> 2.14%`), UI CER (`1.74% -> 1.70%`), synthetic CER (`4.28% -> 3.67%`), AND slashed real handwritten `BN-HTRd` CER by **`-42.25 pp`** (`61.52% -> 19.27%`)!
3. **`EXP-VOICE-002` (`DISCARD`, Pro Safe-INT8 `5.04%` vs `5.00%` -> Validated Multi-Speaker Diversity):**
   - *What failed:* Restricting `SUBAK.KO` `bn-BD` training to ultra-pure single-speaker clusters (`d9`/`d1`, `f0_iqr ~ 1.0 st`) with decoupled GAN + boosted nasal/flap/margin + Tail SWA improved `bn-IN` intelligibility on both Lite (`5.87% -> 5.49%`) and Pro (`5.13% -> 5.07%`) and reached `0.703 st` F0 error, but landed at `5.04%` overall Pro Safe-INT8 PER (`+0.04 pp` behind `EXP-VOICE-001b`'s `5.00%` L4 frontier).
   - *Lesson learned:* Shrinking the `bn-BD` pool to `218 / 227` clips over-constrained Bangladeshi phonemic variety under a 5.6k T4 budget; preserving `EXP-VOICE-001b` (`5.00%` Pro / `6.02%` Lite) keeps stronger cross-locale generalization while preserving the decoupled-GAN & boosted-loss improvements for future L4 scaling.
4. **`EXP-SENSE-003` (`DISCARD`, Vashantor `18.17% -> 21.67%` -> Defined Sense v1.1 Warm-Start Protocol):**
   - *What failed:* A 150-minute T4 cold-start (`6,517` S1 `rdrop=0` + `1,761` S2 `rdrop=0.25` polish) with `8,980` real `EarONNX` `<fix>` pairs and upsampled synthetic register/normalization data slashed `<register>` CER by **`-52.95 pp`** (`64.29% -> 11.34%`) and improved `BanglaTLit` Beam-4 (`15.10% -> 14.68%`), yet heavy Stage-2 synthetic polish shifted Vashantor dialect CER (`18.17% -> 21.67%`).
   - *Lesson learned:* Multi-mode 10-task convergence requires warm-starting from the best dialect checkpoint with strictly capped synthetic replay ratios rather than cold-starting under a T4 step cap.

---

## 4. Clean-Room Provenance, Global Anti-Leakage & Ethical Fairness

### 4.1 Fail-Closed SPDX Provenance Registry (`data/provenance_registry.json`)
Every dataset, teacher model, and font entering any Shobdo training pipeline must pass `assert_registered_source()` ([`scripts/antileak_global.py`](../scripts/antileak_global.py)) against an explicit SPDX allowlist:

- **Allowed SPDX Licenses Only:** `Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `OFL-1.1`.
- **Automatically Blocked:** Copyleft (`CC-BY-SA-4.0`), non-commercial (`CC-BY-NC`), YouTube scrapes, unverified proprietary datasets, and restricted license model weights are rejected at import time with a fatal `ValueError`.
- **Audited Clean-Room Sources Used in Shipped v1.0 Weights:** `n4ze3m/tiny-voca` (Apache-2.0), `google/flan-t5-small` (Apache-2.0), `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0, with upstream `gender='male'` metadata bug fixed in `shobdo_voice/indictts.py`), `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0, studio splits only), `bengaliAI/Ben-10` (CC0-1.0), `aplycaebous/BanglaTLit` (MIT), `zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0), `ai4bharat/Aksharantar` (CC-BY-4.0, filtered), `aplycaebous/BnSentMix` (Apache-2.0), `nahid-hub/BanglaGEC` (CC-BY-4.0), `mehedihasanbijoy/BanglaPRCorpus` (MIT), `rifathridoy/bengali-ocr-synthetic` (CC-BY-4.0), `Reza2kn/bangla-ocr-double-benchmark` (CC-BY-4.0), and 11-12 verified `OFL-1.1` Bengali Google Fonts.

### 4.2 Four-Layer Global Anti-Leakage Architecture (`scripts/antileak_global.py`)
Before any model trains, `filter_leaked_train_rows()` and fail-closed `assert_zero_leakage()` enforce **zero train/eval contamination across text, audio, and image modalities**:

| Anti-Leakage Layer | Algorithm & Threshold | Protected Target & Live v1.0 Result |
| :--- | :--- | :--- |
| **1. Exact Canonical Match** | NFC + composed-nukta + lowercase normalization | Scrubbed `7,190` exact overlaps in Sense v2 and `833` in Ear v1.2 -> **`0` violations** |
| **2. Frozen Salted SHA-256 Blocklist** | `SHA-256("shobdo-eval-blocklist-v1\0" + canon)` against [`eval/frozen_blocklist.json`](../eval/frozen_blocklist.json) | Cryptographically locks all **`353` unique `Rambler-Bangla`** zero-shot dictation strings (verified in `bench.runner verify`) |
| **3. 13-Gram MinHash LSH Near-Dup** | `64` BLAKE2b permutations, `8` bands x `8` ints, Jaccard `>= 0.80` | Scrubbed `259` near-dups in Sense v2 and `474` in Ear v1.2 -> **`0` violations** |
| **4. Speaker & Visual Deduplication** | Strict speaker-ID disjointness + ECAPA cosine `> 0.72` + OCR perceptual `pHash` Hamming `<= 6` | Prevents speaker voice leakage in ASR and near-identical page leakage in OCR |

### 4.3 Ethical Analysis, Dialect Equity & Privacy Guarantees
- **Cross-Border Locale Parity (`bn-IN` & `bn-BD`):** Earlier Bengali TTS efforts disproportionately modeled either Kolkata (`bn-IN`) or Dhaka (`bn-BD`) speakers alone. Shobdo Voice v2.0 explicitly conditions on both locales with balanced sampling (`SpeakerBalancedBucketSampler`), achieving near-identical intelligibility across borders (`bn-IN 5.13%` vs `bn-BD 4.92%` Pro-A PER).
- **Regional Dialect Fairness:** Across Bangladesh's five benchmarked regions, Sense v2.0 achieves `>= 87.5%` identification on four regions (`Barishal 94.0%`, `Chittagong 91.5%`, `Mymensingh 91.0%`, `Noakhali 87.5%`), while **Sylhet (`66.0%`)** remains honestly reported as the primary equity gap due to overlapping lexical markers with Standard Bangla and Chittagonian. Future v1.1 data work explicitly targets Sylheti and Noakhali coverage.
- **Anti-Impersonation & Privacy by Architecture:** Voice v2.0 exposes **zero speaker-cloning encoder** (strictly four fixed CC-BY-4.0 studio voices). Because all four modalities run 100% client-side in WebAssembly/CPU/Android with zero network calls after SHA-256-verified weight download, sensitive medical, legal, and personal Bangla dictation, speech, and document scans never traverse third-party servers.
- **Cross-Modal Transparency:** Live Wave C audits honestly document that `Read v2.0 -> Sense <fix>` achieves a **`90.0%` zero-overhead bypass rate** on printed lines (`2.08%` raw CER) while `Ear v1.2 -> Sense <fix>` currently incurs `+4.86 pp` CER when routing raw `EarONNX` errors into a Wave B `<fix>` model trained primarily on BanglaASR/synthetic noise, motivating warm-started real-Ear error fine-tuning in v1.1 rather than hiding the regression.

---

## 5. Continue Exploring

- **[Architecture Deep Dive (`docs/ARCHITECTURE_DEEP_DIVE.md`)](ARCHITECTURE_DEEP_DIVE.md):** Exact ONNX tensor signatures, dtypes, cache RAM derivations, DSP equations, and Python/JS/Kotlin parity contracts.
- **[Technical Report (`docs/TECHNICAL_REPORT.md`)](TECHNICAL_REPORT.md):** Auto-generated full tables including the 22-point layer lesion sweep, Roy-Vetterli effective ranks, and per-voice breakdowns.
- **[Shobdo-Bench v1.0 (`docs/SHOBDO_BENCH.md`)](SHOBDO_BENCH.md):** Eight-axis reproducible evaluation harness and SHA-256 lockfile commands.
- **[Zero-Manual-Numbers LaTeX Manuscript (`paper/shobdo_paper.tex`)](../paper/shobdo_paper.tex):** CI-verified publication manuscript where every numerical macro is generated directly from live telemetry.
