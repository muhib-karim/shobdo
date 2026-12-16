# Shobdo Commercial Playbook: Open-Core Apache-2.0, Enterprise On-Prem Licensing & SaaS Economics

This playbook defines the commercial licensing architecture, SaaS & API pricing schedule (USD and BDT), competitor TCO comparison, unit-level gross margin model, and Bangladesh/India vertical Go-To-Market (GTM) execution plan for **Shobdo**.

---

## 1. Strategic Open-Core Architecture (Apache-2.0 + Enterprise Commercial Layer)

Shobdo operates a disciplined **Open-Core** model designed for rapid developer adoption across Bangladesh, West Bengal, and the global Bengali diaspora, paired with high-margin enterprise monetization for regulated banks, telecom operators, fintechs, and healthcare systems.

| Layer | License / Commercial Model | Components Included | Buyer Value & Adoption Motion |
| :--- | :--- | :--- | :--- |
| **Core Edge-AI Engine & Base Weights** | **Apache-2.0 (Open Source)** | `shobdo`, `shobdo_norm`, `shobdo_voice`, `shobdo_sense`, `shobdo_ear`, `shobdo_read`, `shobdo_pulse`, universal `<30 MB` INT8 ONNX shards (`96.71 MB` total), Browser/Node/Android/iOS SDKs, `shobdo serve` local loopback server | Zero procurement friction; developers embed offline Bangla Voice, ASR, Sense, and OCR in minutes; drives bottom-up enterprise pull and community dialect contributions |
| **Managed Multi-Tenant Cloud SaaS** | **Usage + Tiered Subscription (USD / BDT)** | Hosted low-latency API endpoints, `BillingManager` (`sk_shobdo_live_*` salted SHA-256 API keys, sliding-window RPM rate limits, monthly quota enforcement), Stripe v2 metering, Grafana SLO dashboards | Immediate production scale for startups, SaaS builders, and SMEs without managing infrastructure |
| **Enterprise On-Prem & Air-Gapped Edition** | **Annual Commercial Cluster / Site License** | Hardened Kubernetes + Helm deployment kit (`deploy/k8s/`, `deploy/helm/shobdo/`), horizontal `1T` HPA autoscaling, FIPS/BFIU/RBI zero-egress audit logging, multi-tenant SQLite-WAL metering, signed enterprise SLA (`99.95%` uptime), offline license keys | Meets strict data residency and air-gapped security mandates in banks, MFS providers, telcos, and ministries |
| **Custom Dialect LoRA & Domain Retainers** | **Setup Fee + Recurring SLA Retainer** | Custom Sylheti/Chittagonian/Noakhali/Barishal/Mymensingh dialect LoRA adapters, proprietary banking/telco/pharma lexicons, branded 24 kHz Voice speakers, `shobdo-bench` regression gating | Solves domain-specific accuracy ceilings that generic US/global foundation models cannot address |

### Why CPU-Only `<30 MB` Edge-AI Wins Commercial Procurement

1. **Zero GPU Tax:** Verified `1T` CPU execution across all shipped ONNX engines (`Voice Lite 110.54 ms / 38.70x RT`, `Voice Pro 149.02 ms / 29.63x RT`, `Sense 116.19 ms`, `Ear 320 ms chunk 11.89 ms / RTF 0.03716`, `Read 10-line page 177.83 ms`) runs on commodity x86_64/ARM64 CPUs with `OMP_NUM_THREADS=1` and `256 MiB - 1 GiB` RAM per replica.
2. **Sovereign Data Residency:** Bangladeshi MFS providers (Bangladesh Bank IT Guidelines), Indian banks/fintechs (RBI data localization), and hospitals cannot legally stream raw NID scans, voice recordings, and transaction logs to offshore LLM APIs. Shobdo runs 100% inside the customer's VPC or air-gapped data center.
3. **Predictable Horizontal Scaling:** Instead of fighting GPU VRAM fragmentation and cold starts, Kubernetes HPA scales single-threaded CPU pods linearly from 2 replicas to 20+ replicas in seconds.

---

## 2. SaaS API Pricing Tiers & Metered Overage Schedule (USD & BDT)

All SaaS plans map 1:1 to `PLAN_TIERS` in `shobdo/billing.py` (reference exchange benchmark: `120 BDT = 1 USD`).

### 2.1 Monthly Subscription Tiers

| Plan Tier | Monthly Fee (USD) | Monthly Fee (BDT) | Sliding-Window Rate Limit | Overage Billing | Support & SLA |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **`free`** | `$0` | `0 BDT` | `15 RPM` | Hard cap (`HTTP 402` on quota exceeded) | Community Discord / GitHub Issues |
| **`starter`** | `$49` | `5,900 BDT` | `120 RPM` | Metered per-unit overage enabled | Email support (48h SLA), standard analytics |
| **`pro`** | `$299` | `35,900 BDT` | `600 RPM` | Volume-discounted overage enabled | Priority support (12h SLA), custom voice slots |
| **`enterprise`** | `$1,999` | `239,900 BDT` | `3,000 RPM` | Lowest metered overage + custom caps | Dedicated Slack/Teams, `99.95%` SLA, Helm/On-Prem option |

### 2.2 Included Monthly Quotas Across All Metered Modalities

| Metric Key | Modality / Capability | `free` | `starter` (`$49`) | `pro` (`$299`) | `enterprise` (`$1,999`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `asr_audio_sec` | Ear Streaming/Batch ASR (audio sec) | `1,800` (30 min) | `36,000` (10 hrs) | `360,000` (100 hrs) | `3,600,000` (1,000 hrs) |
| `tts_1k_chars` | Voice 24 kHz TTS (1k chars) | `25` | `500` | `5,000` | `50,000` |
| `ocr_pages` | Read Bangla OCR (pages) | `50` | `2,000` | `20,000` | `200,000` |
| `sense_1k_tokens` | Sense 10-Mode Rewrite (1k tokens) | `100` | `5,000` | `50,000` | `500,000` |
| `embed_1k_tokens` | Multilingual Bangla Embed (1k tokens) | `200` | `10,000` | `100,000` | `1,000,000` |
| `guard_scans` | Guard PII / Prompt-Injection Scans | `500` | `25,000` | `250,000` | `2,500,000` |
| `rag_queries` | Offline Hybrid RAG Queries | `100` | `5,000` | `50,000` | `500,000` |
| `doc_extractions` | Structured KYC / Invoice Extractions | `25` | `1,000` | `10,000` | `100,000` |

### 2.3 Per-Unit Metered Overage Rate Card (USD & BDT)

| Metric Key | Unit Definition | `starter` (USD / BDT) | `pro` (USD / BDT) | `enterprise` (USD / BDT) | Cloud Competitor Baseline (USD) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `asr_audio_sec` | 1 audio second | `$0.000040` / `0.0048 BDT` | `$0.000030` / `0.0036 BDT` | `$0.000020` / `0.0024 BDT` | `$0.000100` (Whisper `$0.006/min`) |
| `tts_1k_chars` | 1,000 characters | `$0.006000` / `0.7200 BDT` | `$0.004000` / `0.4800 BDT` | `$0.002500` / `0.3000 BDT` | `$0.030000` (TTS-HD / ElevenLabs tier) |
| `ocr_pages` | 1 document page | `$0.001200` / `0.1440 BDT` | `$0.000800` / `0.0960 BDT` | `$0.000500` / `0.0600 BDT` | `$0.005000` (Cloud Vision / Form Rec) |
| `sense_1k_tokens` | 1,000 tokens | `$0.000500` / `0.0600 BDT` | `$0.000350` / `0.0420 BDT` | `$0.000200` / `0.0240 BDT` | `$0.005000` (GPT-4o rewrite baseline) |
| `embed_1k_tokens` | 1,000 tokens | `$0.000050` / `0.0060 BDT` | `$0.000035` / `0.0042 BDT` | `$0.000020` / `0.0024 BDT` | `$0.000130` (OpenAI embed-3-large) |
| `guard_scans` | 1 PII/safety scan | `$0.000250` / `0.0300 BDT` | `$0.000150` / `0.0180 BDT` | `$0.000080` / `0.0096 BDT` | `$0.001000` (Cloud PII/Guard API) |
| `rag_queries` | 1 hybrid RAG query | `$0.001500` / `0.1800 BDT` | `$0.001000` / `0.1200 BDT` | `$0.000600` / `0.0720 BDT` | `$0.008000` (Managed RAG + LLM) |
| `doc_extractions` | 1 KYC/invoice schema | `$0.003000` / `0.3600 BDT` | `$0.002000` / `0.2400 BDT` | `$0.001200` / `0.1440 BDT` | `$0.015000` (Cloud DocAI / Vision LLM) |

### 2.4 Commercial On-Premise & Air-Gapped Enterprise Licenses

For organizations that prohibit any outbound billing telemetry or multi-tenant SaaS endpoints:

- **Department / VPC Single-Cluster License (`$24,000 / year` or `2,880,000 BDT / year`):** Up to 16 `1T` CPU pods, Helm chart + Grafana pack, commercial indemnity, quarterly model & lexicon drops, 8x5 SLA.
- **National Bank / Telco HA Site License (`$60,000 / year` or `7,200,000 BDT / year`):** Unlimited CPU pods across 2 active-active DC regions, air-gapped signed artifact bundle, dedicated dialect QA, 24x7 P0 SLA (`15 min` response).
- **OEM Embedded SDK License (`$36,000 / year` base + volume tier):** Bundling Shobdo ONNX shards inside commercial Android/iOS banking apps, POS terminals, or offline desktop suites with commercial support and indemnification.

---

## 3. Competitor TCO Comparison (Monthly Production Workload Benchmark)

Consider a mid-sized Bangladeshi fintech + contact-center deployment processing the following monthly production load:
- **ASR:** `6,000,000` audio seconds (`100,000` minutes/month of customer support & IVR calls)
- **TTS:** `2,000` units of 1k chars (`2,000,000` characters/month of voice responses)
- **OCR + KYC Extraction:** `100,000` pages/month (`100,000` NID/invoice pages + `100,000` structured extractions)
- **Sense / Normalization + Guard + RAG:** `50,000` units of 1k Sense tokens, `50,000` units of 1k Embed tokens, `200,000` Guard scans, `50,000` RAG queries

| Cost Component | Legacy Multi-Vendor Cloud Stack (OpenAI + ElevenLabs + GCP + GPT-4o) | Shobdo `Enterprise` SaaS (`$1,999` + Overages) | Shobdo Self-Hosted On-Prem (`$24k/yr` License + Commodity CPU) |
| :--- | ---: | ---: | ---: |
| **ASR (`100,000` min)** | `$600.00` (OpenAI Whisper `$0.006/min`) | `$48.00` overage (`3.6M` incl. + `2.4M` @ `$0.00002`) | Included in CPU cluster |
| **TTS (`2,000k` chars)** | `$60.00` - `$360.00` (OpenAI TTS-HD `$60` / ElevenLabs `$360`) | `$0.00` overage (within `50,000k` incl.) | Included in CPU cluster |
| **OCR (`100,000` pages)** | `$500.00` (Google Cloud Vision / Document AI) | `$0.00` overage (within `200,000` incl.) | Included in CPU cluster |
| **KYC Extraction (`100,000` docs)** | `$1,500.00` (Cloud Form Recognizer / GPT-4o Vision) | `$0.00` overage (within `100,000` incl.) | Included in CPU cluster |
| **Sense Rewrite (`50M` tokens)** | `$250.00` (GPT-4o rewrite baseline) | `$0.00` overage (within `500M` incl.) | Included in CPU cluster |
| **Embed + Guard + RAG** | `$606.50` (`$6.50` embed + `$200` guard + `$400` RAG) | `$0.00` overage (all within Enterprise incl.) | Included in CPU cluster |
| **Subscription / License + Compute** | `$0.00` base (pure pay-as-you-go + egress risk) | `$1,999.00` base | `$2,000.00` amortized license + `~$145.00` (4x 2-vCPU nodes) |
| **Total Monthly Cost (USD)** | **`$3,516.50 - $3,816.50`** | **`$2,047.00`** | **`~$2,145.00`** |
| **Bangla Dialect & Banglish Accuracy** | Weak on Sylheti/Chittagonian & noisy NIDs | Native 5-dialect + 10-mode Sense + Guard | Native 5-dialect + 10-mode Sense + Guard |
| **Data Egress & Compliance** | Cross-border API egress (regulatory blocker) | Regional hosted isolation | **Zero external egress (100% air-gappable)** |

At higher volumes (e.g., `500,000` ASR minutes + `1,000,000` KYC pages/month for a tier-1 bank or telco):
- **Legacy Cloud Stack:** `~$23,800 / month` (`$285,600 / year`)
- **Shobdo Self-Hosted On-Prem (`$60k/yr` HA Site License + ~$600/mo commodity CPU):** `~$5,600 / month` (`$67,200 / year`) - **76% TCO savings** with full data sovereignty.

---

## 4. Unit Economics & Gross Margin Math (85% - 95% SaaS Gross Margins)

Shobdo achieves **85% to 95% SaaS gross margins** because quantized INT8 ONNX inference runs on low-cost CPU compute without idle A100/L4/T4 GPU reservations.

### 4.1 First-Principles CPU Compute Cost Derivation (`1T` Optimal)

Assume standard cloud/bare-metal CPU server cost of `$0.04 / vCPU-hour` (`$0.0000111 / vCPU-second`), plus a conservative `3x` production safety multiplier for memory allocation, HTTP serialization, SQLite-WAL logging, and headroom (`~$0.0000333 / effective CPU-second`):

1. **Ear ASR (`asr_audio_sec`):** Measured `1T` RTF is `0.03716` (`11.89 ms` per `320 ms` chunk).
   - CPU time per audio second: `0.03716 s`
   - Raw CPU cost: `0.03716 * $0.0000111 = $0.00000041`
   - Loaded COGS (with `3.6x` platform headroom): **`$0.0000015 / audio_sec`**
   - Enterprise overage price (`$0.000020 / sec`): **Gross Margin = `92.5%`** (Starter: **`96.3%`**)
2. **Voice TTS (`tts_1k_chars`):** Measured `1T` speed is `38.70x RT` (`110.54 ms` per ~`80-char` utterance -> `~1.38 s` CPU per `1,000` chars).
   - Loaded COGS: **`$0.00018 / 1k chars`**
   - Enterprise overage price (`$0.0025 / 1k chars`): **Gross Margin = `92.8%`** (Starter: **`97.0%`**)
3. **Read OCR (`ocr_pages`):** Measured `1T` latency is `177.83 ms` per 10-line page (`~0.55 s` for dense 30-line invoice).
   - Loaded COGS: **`$0.00004 / page`**
   - Enterprise overage price (`$0.0005 / page`): **Gross Margin = `92.0%`** (Starter: **`96.7%`**)
4. **Sense (`sense_1k_tokens`), Embed (`embed_1k_tokens`), Guard (`guard_scans`), RAG (`rag_queries`), Doc Extraction (`doc_extractions`):**
   - Loaded CPU COGS range from `$0.0000015` (Embed) to `$0.000090` (Doc Extraction), yielding **`92.0% - 96.5%`** unit gross margins across all paid tiers.

### 4.2 Blended Tier Margin Summary

| Plan Tier | Monthly Revenue | Fixed Platform Overhead (DB, Control Plane, Telemetry) | Typical Variable CPU COGS (50%-100% Quota) | Total COGS | Resulting Gross Margin % |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`starter`** | `$49.00` | `$2.00` | `$0.39 - $0.78` | `$2.39 - $2.78` | **`94.3% - 95.1%`** |
| **`pro`** | `$299.00` | `$12.00` | `$3.90 - $7.80` | `$15.90 - $19.80` | **`93.4% - 94.7%`** |
| **`enterprise`** | `$1,999.00` | `$75.00` | `$39.00 - $78.00` | `$114.00 - $153.00` | **`92.3% - 94.3%`** |
| **Heavy Overage Burst** | Metered | Amortized | `~7.5%` of overage bill | `~7.5% - 10.0%` | **`90.0% - 92.5%`** |

Even with 2x compute price variance or multi-AZ HA standby replicas (`minReplicas: 2`), blended SaaS gross margin remains robustly inside the **85% to 95%** target band.

---

## 5. Bangladesh (BD) & India (IN) Vertical Go-To-Market (GTM) Playbook

### Vertical 1: Fintech KYC, NID/Passport & MFS Invoice Verification (BD & IN)
- **Target Buyers:** bKash, Nagad, Rocket, Upay, Pathao Pay, ShopUp, Chaldal, commercial banks (BRAC Bank, City Bank, Dutch-Bangla, EBL), and NBFCs/UPI lenders in West Bengal.
- **Pain Point:** Customers upload skewed smartphone photos of smart NIDs, trade licenses, utility bills, and handwritten/printed Bangla invoices with mixed `০-৯` / `0-9` digits and Taka (`৳`) formatting. Offshore APIs violate Bangladesh Bank / RBI data localization policies and misread Bengali matra/kar glyphs.
- **Shobdo Wedge:** `examples/verticals/bd_fintech_kyc_pipeline.py` (`Read v2.1 OCR -> CalibratedRepairGuard -> shobdo_norm Number/Date Normalization -> Structured KYC/Invoice Extractor -> PII Redaction Guard`).
- **Contract Packaging:** `$24,000 - $60,000 / year` VPC/on-prem license or `Enterprise` metered API (`$0.0005/page` + `$0.0012/extraction`).
- **Proof KPI:** `<200 ms` per NID/invoice page on 1-vCPU pod; 100% zero-egress compliance; deterministic Bengali/ASCII numeral normalization.

### Vertical 2: Telecom & E-Commerce Call-Center Copilot
- **Target Buyers:** Grameenphone, Robi, Banglalink, Teletalk, Airtel East, Daraz, Foodpanda BD, Shikho, and BPO contact centers.
- **Pain Point:** Customers speak Sylheti, Chittagonian, Noakhali, Barishal, Mymensingh, and Banglish code-mixed sentences (`"amar bkash hold hoye ache"`, `"তোর অর্ডার কিতা হইছে"`). Global ASR models fail on regional accents and code-switching, while cloud ASR+TTS stacks cost `$0.02 - $0.10/min` with high jitter.
- **Shobdo Wedge:** `examples/verticals/bangla_call_center_copilot.py` (`Pulse <500 KB VAD & Accent Detector -> Ear Streaming ASR + KN3-LM -> Sense <dialect>/<mix> + RegionEMA + CalibratedRepairGuard -> Guard PII Masking -> Voice 24 kHz TTS`).
- **Contract Packaging:** `$36,000 - $150,000 / year` site license or `Pro/Enterprise` metered runtime (`$0.0012 - $0.0018 / audio min`).
- **Proof KPI:** `11.89 ms` per `320 ms` Ear audio frame, automatic regional dialect normalization, automatic bKash/MSISDN/PIN redaction in transcripts.

### Vertical 3: Air-Gapped Banking, Legal & Healthcare Offline Bangla RAG Assistant
- **Target Buyers:** Tier-1 banks (internal policy & compliance desks), ministries/courts (Bangla case-law search), and hospital networks (bilingual clinical SOPs & discharge narration).
- **Pain Point:** Staff search Bangla PDF manuals using Banglish queries (`"savings account khulte ki ki documents lagbe"`) inside air-gapped intranets where external vector DBs and cloud LLMs are strictly banned.
- **Shobdo Wedge:** `examples/verticals/offline_bangla_rag_assistant.py` (`PII & Prompt-Injection Guard -> shobdo_norm + Latin-to-Bangla Phonetic Bridge -> Hybrid BM25 + Semantic Vector RRF Retrieval -> Citation-Grounded Synthesis`).
- **Contract Packaging:** `$24,000 - $96,000 / year` air-gapped site license + `$6,000` onboarding pack.
- **Proof KPI:** Sub-50 ms retrieval on local CPU, automatic blocking of prompt-injection payloads, automatic redaction of customer NID/phone PII before indexing or logging.

### Vertical 4: Custom Dialect LoRA, Branded Voice & Domain Lexicon Retainers
- **Target Buyers:** Telcos, fintech super-apps, media publishers, edtech platforms, and government digital service portals (`myGov` / `a2i`-style deployments).
- **Offer Structure:**
  - **Custom Domain Pack (`$15,000 - $35,000` one-time setup):** Domain-specific KN3-LM / lexicon tuning + Sense `<norm>`/`<fix>`/`<dialect>` LoRA adaptation + custom 24 kHz brand speaker distillation (<`10 MB` INT8 ONNX).
  - **Continuous Accuracy SLA Retainer (`$3,000 - $8,000 / month`):** Monthly telemetry drift review, new slang/product-name ingestion, `shobdo-bench` anti-leak CI gating, and cryptographic SHA-256 shard releases.

---

## 6. Metering, Enforcement & Deployment Operations

1. **API Key & Quota Enforcement (`shobdo/billing.py`):**
   - Keys follow `sk_shobdo_live_<token>` and are stored strictly as per-key salted SHA-256 digests (`hmac.compare_digest` verification).
   - `BillingManager(db_path)` supports `:memory:` for dry-runs/unit tests and SQLite-WAL (`PRAGMA journal_mode=WAL`) for single-node/shared-volume production persistence.
   - `check_rate_limit()` enforces sliding 60-second RPM caps (`429` with `retry_after_s`).
   - `check_quota()` enforces monthly included quotas (`402` on free tier or spend-limit breach) and permits metered overages on paid tiers.
   - `export_stripe_meter_events()` emits idempotent Stripe v2 Billing Meter Events (`object: "v2.billing.meter_event"`, `event_name: "shobdo.<metric>"`).
2. **Kubernetes & Grafana Stack (`deploy/`):**
   - `deploy/k8s/deployment.yaml` + `deploy/k8s/service-hpa.yaml` run hardened non-root UID `10001` pods (`readOnlyRootFilesystem: true`, `cap_drop: ALL`, `OMP_NUM_THREADS=1`, `/v1/health` probes, `/v1/metrics?format=prometheus` scrape annotations, HPA `2 -> 20` pods).
   - `deploy/helm/shobdo/` packages all tunables for customer VPCs and air-gapped Helm installs.
   - `deploy/grafana/shobdo-dashboard.json` monitors RPS, P95 latency, per-modality request/unit volume, HTTP error rates, and 402/429 billing quota events in real time.
