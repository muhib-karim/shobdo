<p align="center">
  <img src="charts/shobdo_hero_banner.svg" alt="Shobdo v1.0.0 Research Atlas Banner" width="100%" />
</p>

# Shobdo Research Atlas (`v1.0.0` / Ear `v1.3` / Read `v2.1`)

> **A visual, telemetry-grounded scientific compendium of clean-room Apache-2.0 four-modality Bangla Edge-AI: Voice TTS, Sense 10-Mode NLP, Ear v1.3 Streaming ASR, and Read v2.1 Bangla OCR.**

Every numerical result in this atlas is drawn verbatim from committed live telemetry ([`web/assets/metrics.json`](../web/assets/metrics.json), [`results/telemetry/bench_v2.json`](../results/telemetry/bench_v2.json), [`results/telemetry/read_v1.json`](../results/telemetry/read_v1.json), [`results/telemetry/live_showcase_v1.json`](../results/telemetry/live_showcase_v1.json), [`results/telemetry/chain_calibration_v1.json`](../results/telemetry/chain_calibration_v1.json), [`results/telemetry/interp_deep_v1.json`](../results/telemetry/interp_deep_v1.json), [`results/telemetry/statistical_audit_v1.json`](../results/telemetry/statistical_audit_v1.json), [`results/telemetry/redteam_audit_v1.json`](../results/telemetry/redteam_audit_v1.json), [`web/assets/inside_data.json`](../web/assets/inside_data.json), and [`autoresearch/results.tsv`](../autoresearch/results.tsv)). For playable `.wav` audio, raw OCR strips, unedited 10-mode outputs, and CLI diagnostics, pair this atlas with the **[Live Outputs Showcase](SHOWCASE_OUTPUTS.md)**, **[Architecture Deep Dive](ARCHITECTURE_DEEP_DIVE.md)**, **[Shobdo-Bench v2.0 Guide](SHOBDO_BENCH.md)**, and **[Technical Report](TECHNICAL_REPORT.md)**.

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
| **Sense NLP** | `shobdo-sense-{encoder,decoder}-int8.onnx` | `45.26M` | **`48.13 MB`** (`21.16 + 26.97 MB`) | **`90.2 tok/s`** | **`86.00%`** Vashantor 5-Region ID; `<punct>` **`2.32%`** CER; Rambler WER `15.98% -> 9.66%` | `5.5x` fewer params and `~20.8x` smaller than `247M` BanglaT5 (`~1 GB`) |
| **Ear ASR (`v1.3`)** | `shobdo-ear-fc22-int8.onnx` (`EXP-EAR-007`) | `20.56M` | **`23.31 MB`** (`1.01 MB` cache) | **`9.33 ms`** / 320 ms (`0.0296` RTF) | Stream Beam-8 CER **`9.49%`** (`bn-IN`), **`10.90%`** (`bn-BD`, WER `29.21%`), **`34.05%`** (FLEURS OOD) | `1.72e-05` stream-vs-offline parity; `0 ConvInteger`; `-29.97 pp` over Ear v1.0 (`-5.69 pp` over v1.2 `EXP-EAR-004`) |
| **Read OCR (`v2.1`)** | `shobdo-read-{det,rec}-int8.onnx` (`EXP-READ-004`) | `3.09M` (train) | **`6.19 MB`** (`1.51 + 4.69 MB`) | **`154.59 ms`** / 10-line page | Printed **`2.02%`** (`+0.01 pp` INT8), Wild Camera **`7.33%`**, UI **`1.75%`**, SynTest **`4.14%`**, `BN-HTRd` **`19.89%`** | Beats live `Tesseract 5 ben` (`12.85%`, `21.02%`, `16.20%`, `50.08%`, `60.48%`) at `7.2x-11.1x` lower latency |

**Statistical Quantization & Pareto Audit (`results/telemetry/statistical_audit_v1.json`):** Across all **10 matched FP32-vs-INT8 tasks** spanning Voice, Sense, and Read v2.1, an exact $2^{10}$ paired permutation test confirms **zero statistically significant quantization degradation** (`mean drift = +0.029 pp`, 95% bootstrap CI `[-0.037, +0.102] pp`, **`p = 0.5000`**, max absolute drift `0.28 pp <= 0.50 pp`). Across 3D Size-Latency-Error Pareto frontiers (`results/telemetry/interp_deep_v1.json`), **`6/6` (`100%`)** shipped Shobdo models sit on the Pareto frontier while dominating **`8/9` (`88.89%`)** published external baselines.

<p align="center">
  <img src="charts/v2_pareto_and_multimodal_frontier.svg" alt="Shobdo v1.0.0 3-Objective Edge Pareto Frontier, 1T/2T/4T CPU Thread Scaling Curves, and Sense Multi-Task Pareto Trade-Off (EXP-SENSE-001 vs -005 vs -006)" width="100%" />
</p>

*Above: 3-objective edge Pareto dominance under the `<30 MB` shard barrier (Panel A), `1T / 2T / 4T` ONNX Runtime CPU thread scaling curves highlighting the `1T` edge sweet spot across all 5 pipelines (Panel B), and the `EXP-SENSE-001` vs `-005` vs `-006` multi-task Pareto trade-off contrasting the primary Karpathy Vashantor CER gate (`18.17%` vs `19.75%` `DISCARD`) against `EXP-SENSE-006`'s 9 new all-time mode records (Panel C).*

<p align="center">
  <img src="charts/v2_live_outputs_gallery.svg" alt="Shobdo v1.0.0 Live Unedited Four-Modality Model Outputs Gallery" width="100%" />
</p>

*Above: Unedited 1-thread CPU ONNX Runtime outputs across all four modalities captured verbatim in [`results/telemetry/live_showcase_v1.json`](../results/telemetry/live_showcase_v1.json) (`dry_run: false`, `40.51 s` end-to-end). See [`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md) for playable `.wav` samples, raw OCR crops, and honest mode-by-mode failure diagnostics.*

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

#### Safe-INT8 (`137.1 dB` DSP Dynamic Range) & Live 24 kHz Voice Spectrograms
Weight-spectrum profiling (`EXP-INTERP-001`, [`results/telemetry/interp_deep_v1.json`](../results/telemetry/interp_deep_v1.json)) mathematically proves why Voice's source-filter projections cannot be naively quantized: FP32-retained DSP layers peak at **`137.1 dB`** dynamic range (**`2.85x`** above the theoretical `48.16 dB` 8-bit uniform quantization ceiling, `+88.94 dB` excess, max excess kurtosis `104.77`), whereas the `49`/`51` quantized Transformer `MatMul` layers stay cleanly bounded below `45.44 dB`. Pinning all **`6`** DSP vocoder projection nodes in FP32 shrinks Voice v2 to **`9.13 MB`** (Lite) and **`9.95 MB`** (Pro-A SF+) with negligible PER drift (`+0.08%` Lite, `+0.03%` Pro-A). Once Wave A's `max_new_tokens=160` BanglaASR truncation artifact was fixed (`max_new_tokens=440`, `N=160` = 40/voice), **both Safe-INT8 models beat held-out human studio speech across all four Indian and Bangladeshi voices**:

<p align="center">
  <img src="charts/v2_voice_per.svg" alt="Shobdo Voice v2.0 BanglaASR PER across bn-IN and bn-BD" width="92%" />
</p>

| System (`N=160`, Untruncated `BanglaASR`) | Safe-INT8 Size | 1T CPU Speed | Overall PER (↓) | `bn-IN` PER | `bn-BD` PER | `bd_female` | `bd_male` | `in_male` | `in_female` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Human Studio Reference (`IndicTTS` + `SUBAK.KO`) | Studio WAV | - | `10.54%` | `6.72%` | `12.84%` | `14.14%` | `11.49%` | `5.59%` | `7.83%` |
| **Shobdo Voice v2.0 Lite Safe-INT8** (`3.97M`) | **`9.13 MB`** | **`42.01x` RT** | **`6.02%`** | `5.87%` | `6.12%` | `7.29%` | **`4.88%`** | `5.41%` | `6.32%` |
| **Shobdo Voice v2.0 Pro-A SF+ Safe-INT8** (`4.64M`) | **`9.95 MB`** | **`28.37x` RT** | **`5.00%`** | **`5.13%`** | **`4.92%`** | **`3.17%`** | `6.74%` | **`4.77%`** | **`5.48%`** |

<p align="center">
  <img src="charts/v2_live_voice_spectrogram.svg" alt="Shobdo Voice v2.0 Live 24 kHz Waveform, Mel-Spectrogram and F0 Pitch Contours across 4 Speakers" width="100%" />
</p>

*Live 1-thread CPU 24 kHz `.wav` specimens generated by `shobdo-voice-v2-pro-int8.onnx` ([`results/telemetry/live_showcase_v1.json`](../results/telemetry/live_showcase_v1.json)): [voice_bd_female.wav](samples/audio/voice_bd_female.wav) (`3.541 s`, `114.16 ms`, `31.0x` RT, mean F0 `288.1 Hz`), [voice_bd_male.wav](samples/audio/voice_bd_male.wav) (`4.442 s`, `182.28 ms`, `24.4x` RT, `129.1 Hz`), [voice_in_female.wav](samples/audio/voice_in_female.wav) (`3.049 s`, `160.83 ms`, `19.0x` RT, `219.0 Hz`), and [voice_in_male.wav](samples/audio/voice_in_male.wav) (`3.482 s`, `256.44 ms`, `13.6x` RT, `148.5 Hz`).*

#### Mechanistic Discovery: The Acoustic Attention Paradox
Direct 22-point sublayer bypass lesions on 40 held-out Bengali sentences (`web/assets/inside_data.json`) revealed a stark `7.2x` functional asymmetry: disabling **all 5 acoustic self-attention blocks** (`741,120` weights = `16.4%` of total parameters) increases PER by only **`+1.28%`** (`10.99% -> 12.27%`), whereas disabling Conv+FFN in just Acoustic blocks 1-3 spikes PER by **`+9.23%`** (`10.99% -> 20.22%`). This directly motivated `Config(acoustic_attention=False)` (`shobdo-voice-lite` SE-FiLM, replacing acoustic attention with zero-init dilated depthwise convolutions `(2,4,8,4,2)` and O(T) masked global SE FiLM). Conversely, Voice v2.0 lesions (`n=60`) proved token-encoder self-attention carries phonetic place contrast: muting encoder attention drops `ড` (`retroflex_d`) accuracy by **`-35.30 pp`** (`88.24% -> 52.94%`) even when aggregate PER barely moves.

<p align="center">
  <img src="charts/v2_mechanistic_xray.svg" alt="Shobdo Mechanistic Interpretability X-Ray" width="100%" />
</p>

---

### 2.2 Shobdo Sense v2.0 & v0.3: Looped Articulatory Seq2Seq, Loop-2 Dialect Peak & 8x8 Cross-Attention CKA

Standard BPE tokenizers shatter informal Banglish (`valobashi` / `bhalobasi` / `vlobashi`) and regional Bengali dialects into erratic subwords. Shobdo Sense instead encodes raw NFC + composed-nukta characters (`197` symbols in v2.0, `187` in v0.3) paired with a **20-dimensional binary script & articulatory vector** (script flags, word boundaries, vowel/consonant/hasanta/nasal class, velar/palatal/retroflex/dental/labial place, aspiration, voicing).

#### Weight-Tied Looped Encoder with Input Injection & Loop-2 Regional Head
To pack `24` effective encoder layers (`6` physical blocks x `4` recurrent passes in Sense v2.0; `5 x 4 = 20` in v0.3) into a **`21.16 MB`** INT8 encoder shard, `LoopedArticulatoryEncoder` iterates shared blocks with damped input-injection residuals and learned per-loop embeddings:

$$\mathbf{h}^{(0)} = \left(\mathbf{E}_{\text{char}}(\mathbf{s}) + \mathbf{W}_f \mathbf{f}\right) \odot \mathbf{m}, \qquad \tilde{\mathbf{h}}^{(\ell)} = \begin{cases} \mathbf{h}^{(0)} + \mathbf{e}_{\text{loop}}^{(0)} & \ell = 0 \\ \frac{1}{2}\mathbf{h}^{(\ell-1)} + \frac{1}{2}\mathbf{h}^{(0)} + \mathbf{e}_{\text{loop}}^{(\ell)} & \ell \ge 1 \end{cases}$$

$$\mathbf{h}^{(\ell)} = \mathcal{B}_6 \circ \cdots \circ \mathcal{B}_1\!\left(\tilde{\mathbf{h}}^{(\ell)}\right)$$

Linear CKA probing across loops reveals a sharp semantic phase transition at **Loop 2 -> Loop 3 (`CKA = 0.9444`, vs `0.9794` at 1->2 and `0.9733` at 3->4)**. Tapping mean-pooled Loop-2 states fused with final encoder states (`Linear(2 d_model, 5)` trained with Class-Balanced Focal Loss) yields **`85.73%`** standalone Loop-2 region accuracy (`Barishal 95.19%`, `Chittagong 91.20%`, `Mymensingh 90.64%`, `Noakhali 86.36%`, `Sylhet 65.24%`) and pushes end-to-end Vashantor 5-region identification to a new record **`86.00%`** (`+1.80 pp` over v0.3 `84.20%`).

<p align="center">
  <img src="charts/v2_dialect_map_and_modes.svg" alt="5-Region Bangladeshi Dialect Map and 10 Sense Control Modes" width="100%" />
</p>

#### Deep Cross-Attention Geometry & 7-Model Weight Scaling (`EXP-INTERP-001`)
Probing Sense v2.0's 8-layer Flan-T5 decoder across `N=239` live cross-attention states ([`results/telemetry/interp_deep_v1.json`](../results/telemetry/interp_deep_v1.json)) uncovers a clean functional split between Keys and Values:
- **8x8 Linear CKA Transitions:** Cross-Attention Keys shift sharpest at **`L0 -> L1` (`CKA = 0.921`, `L0 -> L7 = 0.749`)**, while Cross-Attention Values shift sharpest deeper at **`L4 -> L5` (`CKA = 0.909`, `L0 -> L7 = 0.738`)**.
- **Key vs Value Participation Ratio Divergence:** Across decoder depth, **Cross-Attention Keys compress by `2.29x` (`18.89 -> 8.23`)** to sharpen source-character alignment, while **Cross-Attention Values expand by `3.13x` (`9.29 -> 29.11`)** to project rich Bangla morphology and target vocabulary!
- **All-7-Model Effective Rank & 1T CPU Scaling:** Every shipped shard retains high Roy-Vetterli effective rank (**`76.8% - 87.9%`** across `77,437,063` total parameters, `777` quantized ops, `0 ConvInteger`). Benchmarking `1T / 2T / 4T` ONNX Runtime CPU threads confirms **`1T` is the edge sweet spot** across all five ONNX pipelines (e.g., `sense_v2`: `116.19 ms` 1T vs `193.44 ms` 2T / `602.59 ms` 4T; `voice_v2_lite`: `110.54 ms` 1T vs `115.92 ms` 2T; `read_v2`: `177.83 ms` 1T vs `262.61 ms` 2T).

<p align="center">
  <img src="charts/v2_cka_and_scaling.svg" alt="EXP-INTERP-001 Sense 8x8 Cross-Attention CKA, Key vs Value Participation Ratio Divergence, and 7-Model Weight Dynamic Range" width="100%" />
</p>

#### Regularization, Tied INT8 Decoder Gather & Honest T4 Compute Audit
- **R-Drop Symmetric KL Consistency & Cosine-Tail SWA:** Training combines label-smoothed cross-entropy with ramped symmetric KL across doubled dropout passes:
  $$\mathcal{L}_{\text{R-Drop}} = \frac{1}{2}\!\left(\mathcal{L}_{\text{CE}}^{(1)} + \mathcal{L}_{\text{CE}}^{(2)}\right) + \alpha(t)\,\frac{1}{2}\!\left(D_{\text{KL}}(p_1 \| p_2) + D_{\text{KL}}(p_2 \| p_1)\right)$$
- **Tied `tgt_emb` INT8 Rewrite (`16.8 MB` Saved):** Rewriting the decoder's `Gather` node to dequantize `lm_head`'s per-channel `QUInt8` weight on the fly keeps the entire `45.26M` Sense v2.0 bundle at **`48.13 MB`** (`21.16 MB` encoder + `26.97 MB` decoder, strictly `<30 MB/shard`) at **`90.2 tok/s`** 1T CPU with 100% PyTorch-vs-ONNX probe parity.
- **4-Loop Depth Emergence (`sense_v2.json`):** Evaluating the exact same trained weights at `n_loops = 1, 2, 3, 4` cuts `BanglaTLit` CER from **`155.77% -> 64.26% -> 20.37% -> 16.03%`** (and in v0.3 from `66.15% -> 9.65% -> 8.21% -> 7.37%`), proving that recurrent weight sharing genuinely performs multi-step phonological and morphological refinement.
- **Honest Compute-Budget Comparison (`v0.3` L4 vs `v2.0` T4):** While Sense v2.0 (`EXP-SENSE-001`, Tesla T4, `612k` rows, `0` leakage) achieved the `86.00%` 5-region ID record, `<punct>` `2.32%` CER (`92.61` chrF++), and `<fix>` `5.52%` CER (`89.47` chrF++), completing ~6k steps across 10 modes under T4 R-Drop 2x overhead left CER headroom on `BanglaTLit` (`15.10%` Beam-4 vs v0.3 `7.37%`), `Vashantor` (`17.35%` Beam-4 vs v0.3 `17.76%` de-leaked / `10.67%` baseline), and sparse new modes (`<norm>` `27.52%`, `<register>` `64.29%`, `<roman>` `70.99%`, `<en>` `70.67%`, `<g2p>` `117.89%`). Meanwhile, strict zero-shot evaluation on `158` unseen `Rambler-Bangla` dictation utterances confirms Sense `<fix>` cuts WER from **`15.98% -> 9.66%`** (`-6.32 pp`) and CER from **`4.00% -> 2.91%`**. Production Shobdo pipelines always route `<norm>` and `<g2p>` to deterministic `shobdo_norm` and `Phonology v2.0` rather than neural Sense; see [`docs/SHOWCASE_OUTPUTS.md`](SHOWCASE_OUTPUTS.md#3-live-sense-v20-10-mode--5-dialect-actual-outputs-4813-mb-pure-int8) for all 16 unedited live probes.

<p align="center">
  <img src="charts/sense_loop_ablation.svg" alt="Shobdo Sense Looped Encoder Depth Scaling Curve" width="90%" />
</p>

---

### 2.3 Shobdo Ear v1.3 (`ShobdoEar-FC22`, `EXP-EAR-007`): Cache-Aware Streaming FastConformer ASR

Shobdo Ear solves real-time offline Bangla + Banglish speech recognition inside `<25 MB` with zero `ConvInteger` ops and **`1.01 MB`** fixed FP16 streaming cache RAM.

#### Causal 8x Stem Ring Buffers, Causal ALiBi & Self-Conditioned CTC
Raw 16 kHz audio (`0.97` pre-emphasis, 512-pt Hann STFT, `400`-sample window, `160`-sample hop, 80-bin Slaney log-mel verified `<= 1e-4` across Python and JS) enters an 8x causal depthwise-separable Conv2d stem (`10 ms -> 80 ms`, `12.5 Hz`) with **3 explicit causal ring-buffer caches** (`cache_s1`, `cache_s2`, `cache_s3`, 2 frames each) and causal channel RMSNorm. Fourteen Pre-Norm Macaron FastConformer blocks (`d_model=256`, `heads=4`, `d_ff=896`, `conv_k=9`, residual init scale `(2L)^{-1/2}`) attend strictly causally over a rolling `left_ctx = 64` (`5.12 s`) window with **Causal ALiBi** slopes $m_h = 2^{-h}$ and an explicit `cache_len` mask that prevents early chunks from attending to unpopulated zero-initialized cache slots:

$$\operatorname{Attn}_h(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{d_h}} - m_h \cdot \max(0,\, p_q - p_k) + M_{\text{causal}}(\text{cache\_len})\right) V_h$$

At intermediate layers $\ell \in \{5, 10\}$, **Self-Conditioned CTC (SC-CTC)** projects intermediate posteriors (`vocab = 1,025` bilingual BPE + `<blank>=0`, blank bias initialized to `-1.0`) back into the residual stream:

$$\mathbf{p}^{(\ell)} = \operatorname{softmax}\!\left(W_{\text{ctc}}\operatorname{RMSNorm}(\mathbf{h}^{(\ell)})\right), \qquad \mathbf{h}^{(\ell)} \leftarrow \mathbf{h}^{(\ell)} + W_{\text{sc}} \mathbf{p}^{(\ell)}$$

After `EXP-EAR-004` (`v1.2`, `74.52 h`) introduced the 3-stage causal stem caches (`1.72e-05` parity) and cut `SUBAK.KO` streaming CER from `40.87% -> 16.59%`, **`EXP-EAR-007` (`KEEP`, shipped Ear v1.3)** applied the step-0 RIR collapse lesson from `EXP-EAR-005` (`rir_prob = 0.0`, `lr = 1.5e-3`, `spec_aug_start = 1200`, adaptive SpecAugment v2, `EMA 0.999`), scaled strictly anti-leaked clean-room speech to **`93.54 hours`** (`40,906` utterances across 36 `SUBAK.KO` shards `76.12 h` + `IndicTTS` `18.46 h` + `Ben-10` `0.64 h` + `5%` Voice v2.0 synthetic replay, **`0` leakage violations**), and trained for `21,645` steps (`best_val_wer = 28.28%`). Inside the exact same **`23.31 MB`** (`23,306,397 B`, `0 ConvInteger`, `1.72e-05` parity) envelope at **`9.33 ms` / 320 ms chunk (`0.0296` RTF)**, Ear v1.3 shattered `EXP-EAR-004` across all three held-out splits: `SUBAK.KO` **`16.59% -> 10.90%`** (**`-5.69 pp`**, `34.3%` relative cut; WER **`44.61% -> 29.21%`**), `IndicTTS` **`12.44% -> 9.49%`** (**`-2.95 pp`**, sub-10% CER), and zero-shot `FLEURS-bn` **`46.14% -> 34.05%`** (**`-12.09 pp`**). Optional post-beam N-best WER rescoring via `CompactBigramLM` ([`shobdo_ear/lm_rescore.py`](../shobdo_ear/lm_rescore.py), `259.27 KB` de-leaked `web/models/shobdo-ear-lm-v1.json`) further supports sub-millisecond decoding refinement; in live Voice->Ear round-trip telemetry (`live_showcase_v1.json`), `bd_male` reaches `8.33%` CER (`0.0344` RTF), `bd_female` drops to `13.33%` CER (`0.938` confidence), and `CompactBigramLM` cuts `in_female` CER from `23.53% -> 20.59%` (`-2.94 pp`).

<p align="center">
  <img src="charts/v2_ear_footprint.svg" alt="Shobdo Ear FC22 footprint and held-out CER/WER" width="92%" />
</p>

---

### 2.4 Shobdo Read v2.1 (`EXP-READ-004`): Anisotropic `DBNet-Lite` + Wild-Camera `SVTR-LCNet` OCR

Bengali OCR fails under generic Latin pipelines for two geometric reasons: upper *matra* headlines + lower *u-kar* / *ri-kar* descenders get clipped by isotropic detectors, and visual-left *kars* (`ি`, `ে`, `ৈ`) appear horizontally before the consonant they follow in logical Unicode NFC order.

1. **Anisotropic `DBNet-Lite` (`375,313` params, `val_mask_iou = 0.9126`, `1.51 MB` ONNX):** A 4-stage depthwise-separable FPN predicts text-line probability maps (Dice + BCE loss) expanded asymmetrically during post-processing (`unclip_y = 1.9` vs `unclip_x = 1.4`) to keep every upper and lower Bengali diacritic intact inside the `H = 48` line crop (`44.99 ms` per `512x512` page on 1 CPU thread).
2. **SGM-Stripped `SVTR-LCNet` (`2,712,108` training params, `4.69 MB` INT8 ONNX, `0` SGM nodes):** A 5-stage `H = 48 -> 1` vertical-collapse CNN + sinusoidal 1D positional encoding + **2 global MHSA blocks** (`_GlobalBlock`) captures horizontal cross-glyph dependencies to emit logical NFC Unicode directly in 1 non-autoregressive CTC pass (`188` canonical symbols). During training only, a learned-query cross-attention Guided Training of CTC (`SGMHead`) aligns character queries over visual memory; `strip_sgm_for_export()` discards `SGMHead` completely before ONNX export (`0` SGM nodes, `0 ConvInteger`).
3. **Wild-Document Camera Augmentation & 3-Stage Cosine Warm-Restart Curriculum (`EXP-READ-004`):** Building on `EXP-READ-003`'s exact-valley-match `BN-HTRd` filter (`176/774` aligned pages = `3,208` lines; `598` misaligned pages rejected), Read v2.1 adds `apply_wild_document_aug` (affine skew/shear, uneven directional shadows, Gaussian defocus, paper grain, stroke-width jitter) and trains `11,718` steps (`3,217.4 s` Tesla T4) across 3 cosine warm-restart stages (`7.5k` clean printed/UI/synth -> `3.5k` wild-camera + `BN-HTRd` -> low-LR joint polish) inside the exact same **`6.19 MB`** INT8 envelope, cutting 10-line page latency to **`154.59 ms`**, setting a new Printed CER record (**`2.02%`**, `+0.01 pp` INT8 drift), and crushing live `Tesseract 5 ben` on Wild Camera by **`-13.69 pp`** (`7.33%` vs `21.02%`):

<p align="center">
  <img src="charts/v2_read_footprint.svg" alt="Shobdo Read v2.1 Bangla OCR vs Tesseract 5 ben" width="92%" />
</p>

| Held-Out Split (`results/telemetry/read_v1.json`) | Shobdo Read v2.1 FP32 CER | Shobdo Read v2.1 INT8 CER (↓) | Shobdo Exact (↑) | Shobdo 1T Latency | `Tesseract 5 ben` CER (↓) | Speedup / CER Gain |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **UI Screenshots (`n=300`)** | `1.68%` | **`1.75%`** (`+0.07 pp` Δ) | **`71.33%`** | **`11.72 ms/line`** | `16.20%` (`84.49 ms`) | **`9.3x` lower CER**, `7.2x` faster |
| **Printed Multi-Font (`n=300`)** | `2.01%` | **`2.02%`** (`+0.01 pp` Δ) | **`68.67%`** | **`10.96 ms/line`** | `12.85%` (`93.16 ms`) | **`6.4x` lower CER**, `8.5x` faster |
| **Wild Camera Printed (`n=200`)** | `7.23%` | **`7.33%`** (`+0.10 pp` Δ) | **`36.00%`** | **`11.26 ms/line`** | `21.02%` (`95.32 ms`) | **`-13.69 pp` CER**, `8.5x` faster |
| **Synthetic Test (`n=400`)** | `4.11%` | **`4.14%`** (`+0.03 pp` Δ) | **`78.25%`** | **`4.89 ms/line`** | `50.08%` (`53.46 ms`) | **`12.1x` lower CER**, `10.9x` faster |
| **Real Handwritten `BN-HTRd` (`n=221`)** | `19.84%` | **`19.89%`** (`+0.05 pp` Δ) | `0.00%` | **`14.97 ms/line`** | `60.48%` (`166.41 ms`) | **`-40.59 pp` CER**, `11.1x` faster |

<p align="center">
  <img src="charts/v2_live_ocr_gallery.svg" alt="Shobdo Read v2.1 Live Bangla OCR Visual Gallery with Embedded Real PNG Line Strips" width="100%" />
</p>

*Above: Actual base64-encoded PNG line crops processed live on 1 CPU thread by Read v2.1 (`live_showcase_v1.json`): **`0.00%` CER** on Crisp UI (`17.44 ms`) and Dark Inverted Low-Contrast Adversarial Scan (`16.44 ms`), and **`2.78%` CER** on Serif Print (`20.96 ms`) and Wild-Camera Stress (`17.31 ms`), all bypassing Sense repair at `0 ms` (`conf = 0.9353-0.9856`).*

---

## 3. Cross-Modal Calibration, 10-Axis `Shobdo-Bench v2.0`, Red-Team Suite & Production CLI

### 3.1 `EXP-CHAIN-001`: 35-Cell Confidence & Edit-Budget Calibration (`CalibratedRepairGuard`)

Unconditional cross-modal chaining (`Ear -> Sense <fix>` or `Read -> Sense <fix>`) amplifies error whenever Wave B Sense `<fix>` over-edits clean CTC hypotheses (`+4.86 pp` on `SUBAK.KO`, `+4.10 pp` on `printed_multifont`). Across **`140` live grid evaluations** (`7` confidence thresholds `tau in {0.60..0.95}` x `5` edit-ratio caps `rho in {0.08..1.00}` x `4` splits = `700` items, `1,000`-resample paired bootstrap in [`results/telemetry/chain_calibration_v1.json`](../results/telemetry/chain_calibration_v1.json)), **`CalibratedRepairGuard(tau = 0.60, rho = 0.08)`** recovers **`-3.93 pp` mean CER** over unconditional `<fix>` with **`p = 0.001`** on every single split:

<p align="center">
  <img src="charts/v2_calibration_heatmap.svg" alt="EXP-CHAIN-001 35-Cell Cross-Modal Confidence Threshold and Edit-Budget Calibration Heatmaps" width="100%" />
</p>

| Cross-Modal Chain & Split | Items | Raw CER | Unconditional `<fix>` CER | Optimal Guard (`tau=0.60, rho=0.08`) | Recovery vs Uncond (95% CI, `p`) | Bypass Rate | Speedup vs Uncond |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `Ear v1.2 -> Sense v2` (`subakko_bd_test`) | `150` | `15.71%` | `20.57%` (`+4.86 pp`) | **`15.78%`** | **`-4.79 pp`** (`[-5.45, -3.59]`, `p=0.001`) | `93.3%` | **`1.84x`** (`413.5 ms`) |
| `Ear v1.2 -> Sense v2` (`fleurs_bn_test`) | `150` | `46.85%` | `48.76%` (`+1.91 pp`) | **`46.93%`** (WER `-0.13 pp`) | **`-1.83 pp`** (`[-2.12, -1.35]`, `p=0.001`) | `44.0%` | **`1.26x`** (`512.8 ms`) |
| `Read v2.1 -> Sense v2` (`printed_multifont`) | `200` | `2.08%` | `6.18%` (`+4.10 pp`) | **`2.11%`** | **`-4.07 pp`** (`[-4.69, -2.81]`, `p=0.001`) | `99.5%` | **`5.24x`** (`39.1 ms`) |
| `Read v2.1 -> Sense v2` (`bengali_ocr_synthetic_test`) | `200` | `4.37%` | `9.42%` (`+5.05 pp`) | **`4.37%`** (`0.00 pp` drift) | **`-5.05 pp`** (`[-6.28, -3.63]`, `p=0.001`) | `100.0%` | **`6.62x`** (`17.1 ms`) |

### 3.2 Ten-Axis `Shobdo-Bench v2.0` (`results/telemetry/bench_v2.json`)

`Shobdo-Bench v2.0` ([`docs/SHOBDO_BENCH.md`](SHOBDO_BENCH.md)) preserves full backward compatibility with the 8-axis v1.0 harness (`python3 -m bench.runner run --suite v1`) while adding **Axis 9 (`cross_modal_calibration`)** and **Axis 10 (`deep_mechanistic_and_scaling`)** under `python3 -m bench.runner run --suite v2 --axis all`:

| Axis | `Shobdo-Bench v2.0` Dimension | Status | Verified Telemetry Summary (`bench_v2.json`) |
| :---: | :--- | :---: | :--- |
| **1** | `phonology_and_normalization` | `ok` | `12/12` Phonology v2 probes · `3/3` 10-stage `shobdo_norm` probes |
| **2** | `tts_quality_and_safe_int8` | `ok` | Alignment `75.83% -> 78.75%` · Pro Safe-INT8 `9.95 MB` **`5.00%`** PER · Lite `9.13 MB` **`6.02%`** PER (Human `10.54%`) |
| **3** | `asr_streaming_ear` | `ok` | `23.31 MB` INT8 (`1.01 MB` cache, `9.33 ms`/chunk, `0.0296` RTF) · Stream Beam-8 CER IndicTTS **`9.49%`**, SUBAK **`10.90%`**, FLEURS **`34.05%`** |
| **4** | `sense_multitask_and_dialects` | `ok` | `48.13 MB` Pure-INT8 (`90.2 tok/s`) · Loop-2 ID **`85.73%`** · Vashantor **`86.00%`** · `<punct>` **`2.32%`** CER |
| **5** | `ocr_bangla_read` | `ok` | `EXP-READ-004` `6.19 MB` INT8 (`154.59 ms`/page) · Printed **`2.02%`**, Wild Camera **`7.33%`**, UI **`1.75%`**, SynTest **`4.14%`**, `BN-HTRd` **`19.89%`** |
| **6** | `speech_to_speech_chain` | `ok` | `5/5` `route_to_sense_mode` probes · `9.33 ms` Ear chunk + `80.57 MB` combined 3-model INT8 |
| **7** | `image_to_speech_chain` | `ok` | Confidence + NFC gate + `16 MP` / `10 MB` caps verified · `15.32 MB` Read+Voice INT8 · Wave C `92.0%` print bypass (`54.11 ms/line`) |
| **8** | `edge_quant_and_size_caps` | `ok` | `all_shards_under_30mb: true` · Max shard **`26.97 MB < 30 MB`** · `0 ConvInteger` across all 7 ONNX shards |
| **9** | `cross_modal_calibration` | `ok` | `EXP-CHAIN-001` (`700` items, `140` live grid cells): `(tau=0.60, rho=0.08)` recovers **`-3.93 pp`** mean CER (`p=0.001` all 4 splits) |
| **10** | `deep_mechanistic_and_scaling` | `ok` | `EXP-INTERP-001` (`77.44M` params, `96.71 MB`): `137.1 dB` DSP range (`2.85x` INT8 ceiling), `76.8%-87.9%` eff. rank, **`6/6` (`100%`)** Pareto frontier |

### 3.3 Ten-Category Adversarial Bangla Red-Team & 142-Case Bengali Linguistic Stress Suites

Shobdo ships both a 10-category adversarial security/runtime suite ([`eval/redteam_suite.py`](../eval/redteam_suite.py)) and a 10-category **142-case Bengali Linguistic Stress Suite** ([`eval/bangla_linguistic_stress_suite.py`](../eval/bangla_linguistic_stress_suite.py)) covering Unicode NFC/nukta/ZWNJ spoofing, dense juktakkhor & phala phonology traps, schwa deletion & vowel harmony, South-Asian Taka/ordinal/negative-decimal/date/`>10k`-char ReDoS overflow, SSML XXE/nesting injection, `CalibratedRepairGuard` loop/script/tag-leak rejection (while preserving legitimate 2x Bengali reduplication like `ধীরে ধীরে`), Ear `259 KB` `CompactBigramLM` OOV rescoring & audio edge cases, Read `16 MP`/`10 MB`/`1x1`/inverted-polarity guardrails, Sense 10-mode articulatory & 200-token streaming stress, error-anatomy invariants, and SHA-256 + `0 ConvInteger` + frozen blocklist integrity:

- **142-Case Bengali Linguistic Stress Suite (`eval/bangla_linguistic_stress_suite.py`):** **`142/142` cases PASS (`100.0%`) across all `10/10` categories with `0` failures and `0` open advisories** (verified with 100% Python/JS/TS front-end parity across ordinals `২য়`/`৩য়`, nukta idempotency, negative percentages/decimals, Latin deletion guard, and `র‍্যা`-phala handling).
- **Local Pure-Python Hardened Audit (`eval.redteam_suite.run_pure_python_redteam_audit('.')`):** **`107/107` cases PASS (`100.0%`) across all `10/10` categories with `0` open advisories** after immediately hardening both advisories discovered in the initial snapshot: (1) ISO `YYYY-MM-DD` date expansion (`2026-12-07 -> সাতই ডিসেম্বর দুই হাজার ছাব্বিশ`) in `shobdo_norm/rules.py` + `web/src/normalizer.js`, and (2) SSML `rate` clamping to `[0.25, 2.5]`, non-finite `NaN`/`Inf` rejection, and `break_ms <= 5000 ms` capping in `shobdo_voice/ssml.py` + `web/src/ssml.js`.
- **Live Colab v1.0.0 ONNX Stress Snapshot ([`results/telemetry/redteam_audit_v1.json`](../results/telemetry/redteam_audit_v1.json)):** **`119/119` (`100.0%`) shipped v1.0.0 ONNX & security stress cases PASS across all `10/10` categories with `0` failures and `0` open advisories** (`98/98` functional + live-ONNX attacks across Ear/Read/Sense/Voice and `21/21` v2 shard SHA-256, `<30 MB`, `0 ConvInteger`, `0 MatMulNBits`, `0 SGM`, fingerprint, and blocklist checks in `5,153.72 ms`).

### 3.4 Zero-Friction Diagnostics & Profiling CLI (`shobdo doctor` / `bench` / `demo`)

- **`shobdo doctor` (`shobdo/doctor.py`):** Verifies all 7 shipped ONNX shards (`SHA-256`, `<30 MB` cap, op counts, and `0 ConvInteger` via pure-Python protobuf parsing), 6 metadata sidecars, and 5 zero-dependency linguistic and `CalibratedRepairGuard` probes in **`~350 ms`** (`shobdo doctor --json` for CI pipelines).
- **`shobdo bench`:** Benchmarks deterministic front-end throughput (`shobdo_norm` **`615,750 chars/s`**, `phonology_v2` **`41,451 words/s`**, `CalibratedRepairGuard` **`10,768 checks/s`**) plus optional live ONNX latency when `onnxruntime` is installed.
- **`shobdo demo`:** Interactive offline walkthrough of 10-stage Bangla normalization, Phonology v2 rule traces, SSML-Lite parsing, automatic Sense mode routing, and `CalibratedRepairGuard` decisions.

---

## 4. The Karpathy AutoResearch Chronicle: How Negative Results Built the Frontier

Shobdo operates under a strict fixed-budget **Karpathy AutoResearch** protocol ([`autoresearch/program.md`](../autoresearch/program.md), [`autoresearch/results.tsv`](../autoresearch/results.tsv)): every hypothesis specifies a commit SHA, GPU/CPU budget, edge size gate, and primary held-out metric, and is adjudicated strictly as `KEEP` or `DISCARD` with **zero cherry-picking**. Across **21 logged runs** (`2 BASELINE`, `9 KEEP`, `10 DISCARD`, `0 CRASH`; **`36.25 compute-hours`** / `130,482.1 s` across NVIDIA L4, Tesla T4, and Colab CPU; `47.37%` keep rate across `19` decisioned candidates), all ten `DISCARD` experiments stayed in the ledger because each negative result exposed a root cause or multi-task Pareto boundary that directly shaped the shipped frontier.

<p align="center">
  <img src="charts/v2_autoresearch_trajectory.svg" alt="Karpathy AutoResearch Trajectory across all 4 tracks" width="100%" />
</p>

```mermaid
flowchart TD
    subgraph EAR["Ear ASR Track (Primary: SUBAK Stream INT8 CER)"]
        E1["EXP-EAR-001 [DISCARD]<br/>Post-LN 14L FastConformer<br/>CTC blank collapse @ step 7k (100% CER)"]
        E2["EXP-EAR-002 [KEEP]<br/>Pre-Norm + Causal ALiBi + RMSNorm stem<br/>Blank bias -1.0 -> 40.87% CER (+19.8pp stream gap)"]
        E4["EXP-EAR-004 [KEEP]<br/>3-Stage Stem Caches + cache_len Mask + 74.52h<br/>SpeedPerturb/EMA + Beam-8 -> 16.59% CER (23.31 MB)"]
        E5["EXP-EAR-005 [DISCARD]<br/>Step-0 log-mel RIR + SpecAug v2 cold-start<br/>CTC blank collapse @ step 8.75k (99.96% val CER)"]
        E6["EXP-EAR-006 [DISCARD]<br/>259.3 KB CompactBigramLM 15-cell ablation (N=600)<br/>N-best cuts WER (-1.01pp IndicTTS); step SF hurts CER"]
        E7["EXP-EAR-007 [KEEP - FRONTIER]<br/>RIR-Free + 93.54h (40,906 utts + 5% Voice replay)<br/>SUBAK 10.90%, IndicTTS 9.49%, FLEURS 34.05% (23.31 MB)"]
        E1 -->|"Diagnosed Post-LN gradient blowup"| E2
        E2 -->|"Diagnosed stateless-stem chunk mismatch"| E4
        E4 -->|"Exposed step-0 log-mel RIR collapse"| E5
        E5 -->|"Isolated LM N-best rescoring ablation"| E6
        E5 -->|"Removed step-0 RIR + scaled to 93.54h"| E7
    end

    subgraph READ["Read OCR Track (Primary: Printed INT8 CER)"]
        R1["EXP-READ-001 [KEEP]<br/>2-GlobalBlock SVTR + DBNet-Lite<br/>Printed 2.56% CER (6.19 MB)"]
        R2["EXP-READ-002 [DISCARD]<br/>3-GlobalBlock + unfiltered BN-HTRd<br/>Printed regressed 2.56%->2.80% (7.01 MB)"]
        R3["EXP-READ-003 [KEEP]<br/>Lean 2-GlobalBlock + Exact-Valley Filter<br/>2-Stage Curriculum -> Printed 2.14%, HTR 19.27% (6.19 MB)"]
        R4["EXP-READ-004 [KEEP - v2.1 FRONTIER]<br/>Wild-Document Camera Aug + 3-Stage Cosine Warm-Restart<br/>Printed 2.02% (+0.01pp INT8), Wild Cam 7.33% vs Tess 21.02%,<br/>154.59 ms/page (6.19 MB)"]
        R1 --> R2
        R2 -->|"Revealed label noise & capacity bloat"| R3
        R3 -->|"Added wild-camera robustness + faster page latency"| R4
    end

    subgraph VOICE["Voice TTS Track (Primary: BanglaASR PER)"]
        V0["EXP-VOICE-000 [BASELINE]<br/>v0.2 GAN bn-IN FP32: 7.81% PER (22.55 MB)"]
        V1["EXP-VOICE-001 [KEEP]<br/>Wave A Multi-Locale bn-IN+bn-BD Safe-INT8<br/>9.13/9.95 MB (160-tok ASR truncation found)"]
        V1B["EXP-VOICE-001b [KEEP - FRONTIER]<br/>Untruncated 440-tok Dual-ASR (N=160)<br/>Pro-A 5.00% / Lite 6.02% vs Human 10.54%"]
        V2["EXP-VOICE-002 [DISCARD]<br/>Single-speaker d9/d1 + decoupled GAN<br/>Pro 5.04% (small 218/227 bn-BD pool)"]
        V3["EXP-VOICE-003 [DISCARD]<br/>Multi-studio bd_f (959) + d1 bd_m (289)<br/>Lite Safe-INT8 4.98%, but Pro regressed 6.95%"]
        V4["EXP-VOICE-004 [DISCARD]<br/>L4 pure d9/d1 + RFC-3629 UTF-8 (0 U+FFFD)<br/>F0 0.679st, Lite FP32 5.52%, Pro 5.15% -> FP32 FiLM guard"]
        V0 --> V1 --> V1B
        V1B -->|"Single-speaker purity vs pool size"| V2 -->|"4-speaker cluster dilution under 5.6k T4"| V3 -->|"L4 + UTF-8 fix; exposed Lite FiLM INT8 drift"| V4
    end

    subgraph SENSE["Sense NLP Track (Primary: Vashantor CER / Region ID)"]
        S0["EXP-SENSE-000 [BASELINE]<br/>v0.3 4-Mode 5x4: 10.67% CER, 84.2% ID (38.68 MB)"]
        S1["EXP-SENSE-001 [KEEP - v2 FRONTIER]<br/>v2.0 10-Mode 6x4 + Loop-2 Head (48.13 MB)<br/>Record 86.0% Region ID, 2.32% punct, 18.17% Vashantor"]
        S3["EXP-SENSE-003 [DISCARD]<br/>150m T4 cold-start + 8,980 Ear fix pairs + synthetic polish<br/>register -52.95pp (11.34%), BanglaTLit B4 14.68%,<br/>but Vashantor shifted 18.17%->21.67%"]
        S5["EXP-SENSE-005 [DISCARD]<br/>T4 fallback (4k S1 steps) + Vashantor Val Guard<br/>register 16.58%, val CER 25.40%->22.96%, test 21.80%"]
        S6["EXP-SENSE-006 [DISCARD - 9 MODE RECORDS]<br/>L4 10-mode preservation: Loop-2 87.12%, g2p 5.44%,<br/>register 7.00%, roman 20.35%, punct 1.72%, fix 4.70%,<br/>mix 13.46%, BanglaTLit 14.85% (Vashantor 19.75% > 18.17%)"]
        S0 --> S1
        S1 -->|"Proved synthetic oversampling shifts dialect prior"| S3 -->|"Added Val Guard; step-starved on T4"| S5 -->|"Full L4 10-mode records; strict primary gate"| S6
    end
```

### Deep Post-Mortems of the Ten Negative (`DISCARD`) Discoveries

1. **`EXP-EAR-001` (`DISCARD`, `val_cer = 100.00%` -> Unlocked `EXP-EAR-002` & `EXP-EAR-004`):**
   - *What failed:* A 14-layer Post-LN FastConformer stalled at CTC loss `5.76` by step 7,000 and collapsed completely onto `<blank>` predictions (`100%` CER).
   - *Breakthrough engineered:* Switching to **Pre-Norm + `(2L)^{-1/2}` residual projection scaling + Causal ALiBi + causal channel `RMSNorm` inside the 8x stem + `ctc_head.bias[0] = -1.0`** broke blank collapse (`EXP-EAR-002`, `21.04%` FP32 `SUBAK.KO` CER), and adding `cache_s1..s3` + `cache_len` mask solved streaming parity in `EXP-EAR-004` (`1.72e-05` parity, `16.59%` streaming Beam-8 CER).
2. **`EXP-EAR-005` (`DISCARD`, `val_cer = 99.96%` at step `8,750` -> Unlocked RIR-Free `EXP-EAR-007` Ear v1.3):**
   - *What failed:* Cold-starting Ear v1.3 with step-0 log-mel exponential RIR reverberation + aggressive SpecAugment v2 plateaued in CTC blank collapse (`loss = 5.81`, `val_cer = 99.96%`), early-stopped at `1,682.9 s` to conserve GPU budget.
   - *Breakthrough engineered:* Removing step-0 log-mel RIR (`rir_prob = 0.0`, `spec_aug_start = 1200`, `EMA 0.999`) and scaling clean-room speech to `93.54 h` (`40,906` utterances + `5%` Voice v2.0 replay) in **`EXP-EAR-007` (`KEEP`)** shattered `EXP-EAR-004` across every split (**`10.90%`** `SUBAK.KO`, **`9.49%`** `IndicTTS`, **`34.05%`** `FLEURS-bn`) inside `23.31 MB`.
3. **`EXP-EAR-006` (`DISCARD` on default CER, `17.56%` `SUBAK.KO` -> Shipped Opt-In N-Best WER Rescorer):**
   - *What happened:* Across a 15-cell N-best + top-2 step-shallow-fusion sweep (`N=600`, `0` leakage) with a clean-room `259.27 KB` `CompactBigramLM`, step-level shallow fusion degraded CER (`+0.19..+3.46 pp`) at `4.5-9x` latency, while post-beam N-best rescoring (`+0.23-0.44 ms/utt`) cut WER on all 3 splits (`IndicTTS -1.01 pp` `p = 0.033`, `SUBAK -0.54 pp`, `FLEURS -0.25 pp`). Logged honestly as `DISCARD` on primary CER while shipping `web/models/shobdo-ear-lm-v1.json` as opt-in N-best WER rescorer.
4. **`EXP-READ-002` (`DISCARD`, Printed `2.56% -> 2.80%` -> Unlocked `EXP-READ-003` & `EXP-READ-004`):**
   - *What failed:* Expanding `SVTR-LCNet` from 2 to 3 `_GlobalBlock`s (`6.19 MB -> 7.01 MB`) and mixing `3,209` unfiltered `BN-HTRd` lines degraded printed CER (`2.56% -> 2.80%`) due to `598` misaligned handwritten pages and step-0 label noise.
   - *Breakthrough engineered:* Reverting to the lean 2-block `6.19 MB` architecture + exact-valley-match page filter (`3,208` verified lines) + multi-stage curriculum drove `EXP-READ-003` (`2.14%` print / `19.27%` `BN-HTRd`) and then `EXP-READ-004` Read v2.1 (**`2.02%` print**, **`7.33%` wild camera vs Tesseract `21.02%`**, **`154.59 ms`/page**).
5. **`EXP-VOICE-002` (`DISCARD`, Pro Safe-INT8 `5.04%` vs `5.00%` -> Validated Multi-Speaker Diversity):**
   - *What failed:* Pure single-speaker `SUBAK.KO` (`d9`/`d1`, `218/227` clips) + decoupled GAN + boosted nasal/flap/margin + Tail SWA improved `bn-IN` (`5.87% -> 5.49%` Lite, `5.13% -> 5.07%` Pro) and `0.703 st` F0 error, but missed the `5.00%` L4 frontier (`5.04%`) due to the small `bn-BD` pool.
6. **`EXP-VOICE-003` (`DISCARD`, Pro Safe-INT8 `6.95%` vs `5.00%` -> Exposed Cluster Dilution on T4):**
   - *What failed:* Expanding `bn-BD` female to 4 studios (`959` clips `d9+d12+c4+d3` + pure `d1` `bd_male` `289` clips, `9,738.1 s` T4) cut Lite FP32 PER to `5.76%` (`4.98%` Lite Safe-INT8, `bd_male 3.85%`), but diluted Pro-A Safe-INT8 (`6.95%`) under 5.6k T4 steps and triggered `lite_delta_per` (`+0.29`); `EXP-VOICE-001b` (`5.00%` Pro / `6.02%` Lite) remains the shipped frontier.
7. **`EXP-VOICE-004` (`DISCARD`, Pro Safe-INT8 `5.15%` vs `5.00%` -> Validated RFC-3629 UTF-8 Decoding & FP32 Prosody/FiLM Safe-INT8 Guard):**
   - *What happened:* Scaling pure single-speaker `d9/d1` (`365/388` clips) to NVIDIA L4 with our RFC-3629 8-state UTF-8 `LogitsProcessor` + beam-3 loop retry achieved `0` `U+FFFD` replacement chars across both ASRs (`11` loops rescued), cut F0 error `2.15x` (`1.457 -> 0.679 st`) & MCD-13 `-2.55 dB` (`28.76 dB`), and set Lite FP32 (`5.52%`) & Pro `bn-IN` (`4.86%`, `+0.01 pp` Pro INT8 drift) records, but Pro Safe-INT8 (`5.15%`) narrowly missed `5.00%` and Lite INT8 drift (`+0.24 pp`) tripped the `0.15 pp` gate - directly motivating the expanded FP32 prosody/FiLM Safe-INT8 exclusion guard (`prosody_head`, `prosody_projection`, `frame_position`, `speaker_film`, `ap_head`) in [`shobdo_voice/quantize.py`](../shobdo_voice/quantize.py) for `EXP-VOICE-005`.
8. **`EXP-SENSE-003` (`DISCARD`, Vashantor `18.17% -> 21.67%` -> Defined Real-Dominant Polish & Validation Guard):**
   - *What failed:* A 150-minute T4 cold-start (`6,517` S1 + `1,761` S2 polish) with `8,980` real `EarONNX` `<fix>` pairs slashed `<register>` CER by **`-52.95 pp`** (`64.29% -> 11.34%`) and improved `BanglaTLit` Beam-4 (`15.10% -> 14.68%`), yet heavy Stage-2 synthetic polish shifted Vashantor dialect CER (`18.17% -> 21.67%`), proving capped real-dominant replay and validation gating are required.
9. **`EXP-SENSE-005` (`DISCARD`, Vashantor `21.80%` / Beam-4 `19.31%` -> Validated Strict Vashantor Validation Guard on T4):**
   - *What happened:* Running the Sense v2.1 real-dominant polish curriculum on Tesla T4 (`4,001/12,000` Stage-1 steps + `~1,600` Stage-2 polish steps, `0` leakage, `-0.21 pp` INT8 drift) proved the Vashantor Validation Guard actively cut validation CER (`25.40% -> 22.96%`, val region ID `84.0% -> 87.5%`) and dropped `<register>` to `16.58%` CER (`52.73` BLEU), but the step-starved T4 budget left test CER at `21.80%`, directly motivating a full L4/A100 12k-step run.
10. **`EXP-SENSE-006` (`DISCARD` on Primary Gate `19.75% > 18.17%` -> Set 9 All-Time Mode Records on L4):**
    - *What happened:* Completing the full NVIDIA L4 10-mode preservation schedule (`14,025.7 s`, `stage1_rdrop=0.0` `2.1x` speed + fixed Stage-2 aux buckets + `2,500` real Ear v1.3 `<fix>` pairs + Val Guard `23.54% -> 22.58%`, `0` leakage, `48.13 MB` Pure-INT8, archived in [`results/telemetry/ar_sense_006/sense_v2.json`](../results/telemetry/ar_sense_006/sense_v2.json)) shattered **9 all-time Sense records**: **Loop-2 Region ID `87.12%`** (`Barishal 97.59%`, `Chittagong 94.40%`, `Mymensingh 95.45%`, `Sylhet 68.18%`), **`<g2p>` `5.44%`** (`-112.45 pp`), **`<register>` `7.00%`** (`75.47` BLEU, `-57.29 pp`), **`<roman>` `20.35%`** (`-50.64 pp`), **`<punct>` `1.72%`**, **`asr_fix` `4.70%`**, **`code_mix` `13.46%`** (`81.31%` En-Pres), **`BanglaTLit` `14.85%`**, and **`Aksharantar` `22.43%`**, plus Vashantor BLEU `47.26` (`+0.51`) and English gloss chrF++ `32.81` (`+11.67` vs `21.14`). Despite sweeping 9 secondary modes, Karpathy's strict single-metric primary gate (`19.75% > 18.17%` Vashantor greedy CER) honestly adjudicated `DISCARD` to preserve the shipped `EXP-SENSE-001` frontier without cherry-picking (visualized in Panel C of [`docs/charts/v2_pareto_and_multimodal_frontier.svg`](charts/v2_pareto_and_multimodal_frontier.svg)).

---

## 5. Clean-Room Provenance, Global Anti-Leakage & Ethical Fairness

### 5.1 Fail-Closed SPDX Provenance Registry (`data/provenance_registry.json`)
Every dataset, teacher model, and font entering any Shobdo training pipeline must pass `assert_registered_source()` ([`scripts/antileak_global.py`](../scripts/antileak_global.py)) against an explicit SPDX allowlist:

- **Allowed SPDX Licenses Only:** `Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `OFL-1.1`.
- **Automatically Blocked:** Copyleft (`CC-BY-SA-4.0`), non-commercial (`CC-BY-NC`), YouTube scrapes, unverified proprietary datasets, and restricted license model weights are rejected at import time with a fatal `ValueError`.
- **Audited Clean-Room Sources Used in Shipped v1.0 Weights:** `n4ze3m/tiny-voca` (Apache-2.0), `google/flan-t5-small` (Apache-2.0), `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0, with upstream `gender='male'` metadata bug fixed in `shobdo_voice/indictts.py`), `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0, studio splits only), `bengaliAI/Ben-10` (CC0-1.0), `aplycaebous/BanglaTLit` (MIT), `zmsali/bangla-dialect-normalization` / Vashantor (Apache-2.0), `ai4bharat/Aksharantar` (CC-BY-4.0, filtered), `aplycaebous/BnSentMix` (Apache-2.0), `nahid-hub/BanglaGEC` (CC-BY-4.0), `mehedihasanbijoy/BanglaPRCorpus` (MIT), `rifathridoy/bengali-ocr-synthetic` (CC-BY-4.0), `Reza2kn/bangla-ocr-double-benchmark` (CC-BY-4.0), and 11-12 verified `OFL-1.1` Bengali Google Fonts.

### 5.2 Four-Layer Global Anti-Leakage Architecture (`scripts/antileak_global.py`)
Before any model trains, `filter_leaked_train_rows()` and fail-closed `assert_zero_leakage()` enforce **zero train/eval contamination across text, audio, and image modalities**:

| Anti-Leakage Layer | Algorithm & Threshold | Protected Target & Live v1.0 Result |
| :--- | :--- | :--- |
| **1. Exact Canonical Match** | NFC + composed-nukta + lowercase normalization | Scrubbed `7,190` exact overlaps in Sense v2 and `833` in Ear v1.2 -> **`0` violations** |
| **2. Frozen Salted SHA-256 Blocklist** | `SHA-256("shobdo-eval-blocklist-v1\0" + canon)` against [`eval/frozen_blocklist.json`](../eval/frozen_blocklist.json) | Cryptographically locks all **`353` unique `Rambler-Bangla`** zero-shot dictation strings (verified in `bench.runner verify` and `eval/redteam_suite.py`) |
| **3. 13-Gram MinHash LSH Near-Dup** | `64` BLAKE2b permutations, `8` bands x `8` ints, Jaccard `>= 0.80` | Scrubbed `259` near-dups in Sense v2 and `474` in Ear v1.2 -> **`0` violations** |
| **4. Speaker & Visual Deduplication** | Strict speaker-ID disjointness + ECAPA cosine `> 0.72` + OCR perceptual `pHash` Hamming `<= 6` | Prevents speaker voice leakage in ASR and near-identical page leakage in OCR |

### 5.3 Ethical Analysis, Dialect Equity & Privacy Guarantees
- **Cross-Border Locale Parity (`bn-IN` & `bn-BD`):** Earlier Bengali TTS efforts disproportionately modeled either Kolkata (`bn-IN`) or Dhaka (`bn-BD`) speakers alone. Shobdo Voice v2.0 explicitly conditions on both locales with balanced sampling (`SpeakerBalancedBucketSampler`), achieving near-identical intelligibility across borders (`bn-IN 5.13%` vs `bn-BD 4.92%` Pro-A PER).
- **Regional Dialect Fairness:** Across Bangladesh's five benchmarked regions, Sense v2.0 achieves `>= 87.5%` identification on four regions (`Barishal 94.0%`, `Chittagong 91.5%`, `Mymensingh 91.0%`, `Noakhali 87.5%`), while **Sylhet (`66.0%`)** remains honestly reported as the primary equity gap due to overlapping lexical markers with Standard Bangla and Chittagonian. Future v1.1 data work explicitly targets Sylheti and Noakhali coverage.
- **Anti-Impersonation & Privacy by Architecture:** Voice v2.0 exposes **zero speaker-cloning encoder** (strictly four fixed CC-BY-4.0 studio voices). Because all four modalities run 100% client-side in WebAssembly/CPU/Android with zero network calls after SHA-256-verified weight download, sensitive medical, legal, and personal Bangla dictation, speech, and document scans never traverse third-party servers.
- **Cross-Modal Transparency & Guardrail Discipline:** Wave C audits show Read v2.1 -> Sense `<fix>` achieves **`92.0%` bypass (`184/200`, `54.11 ms/line`)** on printed lines, while `EXP-CHAIN-001` proves `CalibratedRepairGuard(tau=0.60, rho=0.08)` eliminates unconditional `<fix>` drift on both `Ear -> Sense` (`-4.79 pp` `SUBAK.KO`, `-1.83 pp` `FLEURS-bn`) and `Read -> Sense` (`-4.07 pp` printed, `-5.05 pp` synthetic, `p = 0.001` everywhere) while rejecting degenerate loops and cross-script hallucinations.

---

## 6. Continue Exploring

- **[Live Outputs Showcase (`docs/SHOWCASE_OUTPUTS.md`)](SHOWCASE_OUTPUTS.md):** Playable 24 kHz `.wav` audio samples, real base64 PNG OCR line strips, all 16 unedited Sense live probes, Ear round-trip transcripts, CLI output, and 10-category Red-Team scorecard.
- **[Model Cards](MODEL_CARD_VOICE.md):** Detailed telemetry, failure modes, and edge code snippets for [Voice](MODEL_CARD_VOICE.md), [Sense](MODEL_CARD_SENSE.md), [Ear v1.3](MODEL_CARD_EAR.md), and [Read v2.1](MODEL_CARD_READ.md).
- **[Shobdo-Bench v2.0 (`docs/SHOBDO_BENCH.md`)](SHOBDO_BENCH.md):** Ten-axis reproducible evaluation harness and SHA-256 lockfile commands.
- **[Architecture Deep Dive (`docs/ARCHITECTURE_DEEP_DIVE.md`)](ARCHITECTURE_DEEP_DIVE.md):** Exact ONNX tensor signatures, dtypes, cache RAM derivations, DSP equations, and Python/JS/Kotlin parity contracts.
- **[Technical Report (`docs/TECHNICAL_REPORT.md`)](TECHNICAL_REPORT.md):** Auto-generated full tables including the 22-point layer lesion sweep, Roy-Vetterli effective ranks, and per-voice breakdowns.
- **[Interactive Research Atlas Notebook (`notebooks/07_shobdo_research_atlas_and_pareto.ipynb`)](../notebooks/07_shobdo_research_atlas_and_pareto.ipynb):** Live-executed Jupyter/Colab notebook running `shobdo doctor`, `Shobdo-Bench v2.0`, `eval/redteam_suite.py`, and Pareto/bootstrap verification.
- **[Zero-Manual-Numbers LaTeX Manuscript (`paper/shobdo_paper.tex`)](../paper/shobdo_paper.tex):** CI-verified publication manuscript where every numerical macro is generated directly from live telemetry.
