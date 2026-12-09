# Shobdo v1.0 Production Deployment & SRE Operations Guide

This guide defines the authoritative production deployment, security hardening, HTTP serving, Prometheus observability, CPU thread-scaling, and CI/CD release-gate procedures for **Shobdo v1.0.0** (clean-room `Apache-2.0` four-modality offline Bangla Edge-AI: **Voice v2.0**, **Sense v2.0**, **Ear v1.3**, and **Read v2.1**).

Every byte count, SHA-256 prefix, HTTP route, Prometheus metric name, Docker policy, Makefile target, and CPU latency measurement in this guide is verified directly against the repository sources (`Dockerfile`, `docker-compose.yml`, `Makefile`, `shobdo/server.py`, `shobdo/cli.py`, `shobdo/registry.v2.json`, `benchmarks/profile_onnx_suite.py`) and live committed telemetry (`results/telemetry/interp_deep_v1.json`, `EXP-INTERP-001`).

---

## 1. Production Architecture & Security Contract

Shobdo ships seven universal ONNX Runtime shards totaling **`96.71 MB`** (`96,710,756` bytes), with every single file strictly below the **`30.00 MB`** edge cap (largest shard: `26.97 MB`), zero `ConvInteger` nodes, zero `MatMulNBits` nodes, and verified `1T` single-thread CPU optimality across all five inference engines.

```mermaid
flowchart LR
  Client["Local Client / Reverse Proxy (127.0.0.1)"] -->|HTTP/1.1 <= 25 MB| Server["shobdo serve (ThreadingHTTPServer, UID 10001)"]
  Server --> Voice["VoiceONNX (Safe-INT8, 9.13 / 9.95 MB, 1T)"]
  Server --> Sense["SenseONNX (Pure-INT8 Split, 48.13 MB, 1T)"]
  Server --> Ear["EarONNX (FC22 Selective-INT8, 23.31 MB, 1T)"]
  Server --> Read["ReadONNX (DBNet + SVTR INT8, 6.19 MB, 1T)"]
  Ear --> Guard["CalibratedRepairGuard (tau=0.60, rho=0.08)"]
  Read --> Guard
  Guard --> Sense
  Sense --> Voice
  Models["Host ./web/models (:ro volume)"] -.->|SHA-256 Verified| Server
  Prom["Prometheus Scraper (15s)"] -->|GET /v1/metrics?format=prometheus| Server
```

Key production invariants enforced fail-closed:

- **Zero Cloud Telemetry / Privacy-First Binding:** `shobdo serve` defaults to `127.0.0.1:8080`, and `docker-compose.yml` publishes ports strictly on `127.0.0.1:8080:8080`.
- **No Weights Baked into Images:** ONNX shards and JSON sidecars are mounted read-only at `/models:ro` and validated offline via `shobdo doctor`.
- **Fail-Closed Payload & Image Guardrails:** HTTP request bodies (including `Transfer-Encoding: chunked` and decoded base64 fields) are capped at **`25 MB`** (`26,214,400` bytes -> `HTTP 413`), and Read OCR enforces a `16 MP` / `10 MB` decompression-bomb cap.
- **Horizontal `1T` Scaling:** Because `5/5` ONNX engines achieve optimal latency at `intra_op = 1`, scale multi-core hosts by running multiple `OMP_NUM_THREADS=1` replicas behind a local proxy rather than increasing intra-op threads per worker.

---

## 2. Docker & Docker Compose Deployment

### 2.1 Multi-Stage Non-Root `Dockerfile`

The repository [`Dockerfile`](../Dockerfile) builds a minimal `python:3.12-slim` image with strict build/runtime separation:

1. **Builder Stage (`python:3.12-slim AS builder`):** Creates an isolated virtualenv at `/opt/venv` and installs `.[onnx]` with `PIP_NO_CACHE_DIR=1` and `PIP_DISABLE_PIP_VERSION_CHECK=1`.
2. **Runtime Stage (`python:3.12-slim AS runtime`):**
   - Copies only `/opt/venv` from the builder stage (`PATH="/opt/venv/bin:${PATH}"`).
   - Pins `SHOBDO_MODELS_DIR="/models"` and `OMP_NUM_THREADS="1"`.
   - Creates a dedicated non-root system group/user `shobdo` (`uid=10001`, `gid=10001`, shell `/usr/sbin/nologin`) and drops privileges with `USER shobdo`.
   - Declares `VOLUME ["/models"]` and `EXPOSE 8080`.
   - Runs a stdlib Python `HEALTHCHECK` (`--interval=30s --timeout=5s --start-period=15s --retries=3`) probing `/health`, `/v1/health`, and `/` on `http://127.0.0.1:8080`.
   - Starts `shobdo serve --models-dir /models --host 0.0.0.0 --port 8080` inside the isolated container namespace while `docker-compose.yml` restricts host exposure to `127.0.0.1`.

### 2.2 Hardened `docker-compose.yml` Controls

[`docker-compose.yml`](../docker-compose.yml) enforces defense-in-depth container isolation for `shobdo:1.0.0-onnx` (`container_name: shobdo-local`):

| Hardening Control | Configured Value | Operational Purpose |
| :--- | :--- | :--- |
| **Host Port Binding** | `"127.0.0.1:8080:8080"` | Prevents accidental LAN/WAN exposure of unauthenticated local inference |
| **Model Volume Mount** | `"./web/models:/models:ro"` | Keeps 96.71 MB of weights decoupled from image layers and immutable at runtime |
| **Root Filesystem** | `read_only: true` | Blocks runtime filesystem tampering inside the container |
| **Scratch Space** | `tmpfs: /tmp:noexec,nosuid,size=64m` | Bounded, non-executable in-memory temp storage |
| **Privilege Escalation** | `security_opt: [no-new-privileges:true]` | Disables setuid/file-capability escalation |
| **Linux Capabilities** | `cap_drop: [ALL]` | Drops all kernel capabilities (zero capabilities granted) |
| **Memory Limits** | `mem_limit: 1024m` (`1G`), `mem_reservation: 256m` | Bounds peak RSS across all 4 loaded ONNX engines |
| **CPU & Thread Pinning** | `cpus: 2.0`, `OMP_NUM_THREADS: "1"` | Guarantees deterministic `1T` ONNX Runtime execution with headroom for HTTP I/O |
| **Restart & Healthcheck** | `restart: unless-stopped`, `30s` / `5s` / `3` retries / `15s` start | Automatic liveness monitoring and crash recovery |

### 2.3 Container Lifecycle Commands

```bash
# 1. Verify local model integrity before launching the container
shobdo doctor --models-dir web/models

# 2. Build and start the hardened loopback service
docker compose build
docker compose up -d

# 3. Inspect container health status and resource usage
docker compose ps
docker inspect --format='{{json .State.Health}}' shobdo-local
docker stats --no-stream shobdo-local

# 4. Tail runtime logs or stop cleanly
docker compose logs -f shobdo
docker compose down
```

If you need `ReadONNX` image decoding (`Pillow`) inside Docker in addition to `.[onnx]`, build with `.[onnx,ocr]` (or `.[all]`) in a custom image layer while preserving the same non-root `USER shobdo`, `cap_drop: [ALL]`, and `read_only: true` policies.

---

## 3. Local OpenAI-Compatible Serving API (`shobdo serve`)

`shobdo/server.py` implements a zero-dependency Python stdlib `ThreadingHTTPServer` (`HTTP/1.1`) exposing OpenAI-compatible speech endpoints alongside Shobdo Sense, Read OCR, calibrated cross-modal pipelines, and built-in JSON/Prometheus telemetry.

### 3.1 Starting the Server Directly on Host CPU

```bash
# Default privacy-first startup (127.0.0.1:8080, 1 thread per ONNX session)
shobdo serve --models-dir web/models --host 127.0.0.1 --port 8080 --threads 1

# Equivalent Makefile target
make serve MODELS_DIR=web/models HOST=127.0.0.1 PORT=8080 THREADS=1
```

On startup, `shobdo serve` automatically loads whichever engines have valid ONNX shards and sidecars present in `--models-dir` (`VoiceONNX`, `SenseONNX`, `EarONNX`, `ReadONNX`). Missing optional engines return `HTTP 503` on their respective routes without blocking healthy modalities.

### 3.2 Endpoint Reference

| Method & Path | Content-Type (Request) | Response | Description |
| :--- | :--- | :--- | :--- |
| `GET /health` | - | `200 application/json` | Minimal liveness check (`status`, `version`, `schema_version`) |
| `GET /v1/health` | - | `200 application/json` | Readiness check with `uptime_s`, `loaded_modalities`, `available_artifacts`, `total_shipped_artifacts`, `loopback_only` |
| `GET /v1/models` | - | `200 application/json` | OpenAI-compatible model list (`shobdo-voice`, `shobdo-sense`, `shobdo-ear`, `shobdo-read`) + all 7 ONNX `artifacts` (`sha256`, `bytes`, `under_30mb`, `conv_integer_nodes`, `ready`) |
| `GET /v1/metrics` | - | `200 application/json` | Per-endpoint request/error counters, status histogram, and ring-buffer (`1024`) latency stats (`mean`, `min`, `max`, `p50`, `p95`, `p99`) |
| `GET /v1/metrics?format=prometheus` | - | `200 text/plain; version=0.0.4` | Prometheus exposition format for scraping and SLO alerting |
| `POST /v1/audio/speech` | `application/json` | `200 audio/wav` | OpenAI-compatible 24 kHz PCM16 Bangla TTS (`input`, `voice`, `speed`, optional `pitch_shift`, `pitch_range`) |
| `POST /v1/audio/transcriptions` | `audio/wav` / raw bytes | `200 application/json` | OpenAI-compatible Bangla ASR (`{"text": "...", "language": "bn"}`) |
| `POST /v1/sense` | `application/json` | `200 application/json` | 10-mode Sense seq2seq (`text`, `mode`, optional `beam_size`, `max_new_tokens`) |
| `POST /v1/ocr` | `image/*` or `application/json` (`image_b64`) | `200 application/json` | Read v2.1 Bangla OCR returning `lines` + joined `text` |
| `POST /v1/pipeline/speech-to-speech` | `audio/*` or `application/json` (`audio_b64`) | `200 application/json` or `audio/wav` | `Ear -> CalibratedRepairGuard -> Sense -> Voice` end-to-end speech pipeline |
| `POST /v1/pipeline/ocr-to-speech` | `image/*` or `application/json` (`image_b64`) | `200 application/json` or `audio/wav` | `Read -> CalibratedRepairGuard -> Sense -> Voice` confidence-gated document reader |

### 3.3 Exact `curl` Operational Recipes

#### Health, Model Catalog, and Metrics (`JSON` & `Prometheus`)

```bash
# Readiness probe (loaded engines, artifact count, loopback enforcement)
curl -fsS http://127.0.0.1:8080/v1/health | python3 -m json.tool

# OpenAI-compatible model catalog + 7 ONNX shard SHA-256 & <30 MB metadata
curl -fsS http://127.0.0.1:8080/v1/models | python3 -m json.tool

# In-memory ring-buffer metrics (JSON, default ring_size=1024)
curl -fsS http://127.0.0.1:8080/v1/metrics | python3 -m json.tool

# Prometheus text exposition metrics (text/plain; version=0.0.4)
curl -fsS "http://127.0.0.1:8080/v1/metrics?format=prometheus"
```

#### Speech Synthesis (`/v1/audio/speech`) & Transcription (`/v1/audio/transcriptions`)

```bash
# Synthesize 24 kHz PCM16 Bangla WAV (voices: female, male, in_female, in_male, bd_female, bd_male)
curl -fsS -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"আমি বাংলায় গান গাই, বাংলা আমার ভাষা।","voice":"female","speed":1.0}' \
  --output shobdo_speech.wav

# Transcribe raw WAV/PCM audio via Shobdo Ear FC22 v1.3
curl -fsS -X POST http://127.0.0.1:8080/v1/audio/transcriptions \
  -H "Content-Type: audio/wav" \
  --data-binary @shobdo_speech.wav
```

#### Sense (`/v1/sense`) & Read OCR (`/v1/ocr`)

```bash
# Run any of the 10 Sense v2.0 modes (<bn>, <mix>, <dialect>, <fix>, <roman>, <norm>, <g2p>, <en>, <register>, <punct>)
curl -fsS -X POST http://127.0.0.1:8080/v1/sense \
  -H "Content-Type: application/json" \
  -d '{"text":"ami banglay gan gai","mode":"<bn>","beam_size":1,"max_new_tokens":128}'

# Extract Bangla text from a PNG/JPEG image
curl -fsS -X POST http://127.0.0.1:8080/v1/ocr \
  -H "Content-Type: image/png" \
  --data-binary @document_page.png
```

#### Cross-Modal Pipelines (`/v1/pipeline/speech-to-speech` & `/v1/pipeline/ocr-to-speech`)

```bash
# 1. Speech-to-Speech (JSON with base64 WAV + CalibratedRepairGuard)
AUDIO_B64=$(base64 -w 0 shobdo_speech.wav)
curl -fsS -X POST http://127.0.0.1:8080/v1/pipeline/speech-to-speech \
  -H "Content-Type: application/json" \
  -d "{\"audio_b64\":\"${AUDIO_B64}\",\"sample_rate\":16000,\"sense_mode\":\"<mix>\",\"voice\":\"female\",\"speed\":1.0,\"use_repair_guard\":true,\"response_format\":\"json\"}"

# 1b. Speech-to-Speech (raw audio/wav request body, uses default guard & <mix> mode)
curl -fsS -X POST http://127.0.0.1:8080/v1/pipeline/speech-to-speech \
  -H "Content-Type: audio/wav" \
  --data-binary @shobdo_speech.wav

# 2. OCR-to-Speech (JSON with base64 PNG, confidence threshold 0.92, returning WAV directly)
IMG_B64=$(base64 -w 0 document_page.png)
curl -fsS -X POST http://127.0.0.1:8080/v1/pipeline/ocr-to-speech \
  -H "Content-Type: application/json" \
  -d "{\"image_b64\":\"${IMG_B64}\",\"sense_mode\":\"<fix>\",\"conf_threshold\":0.92,\"voice\":\"female\",\"speed\":1.0,\"force_sense\":false,\"use_repair_guard\":true,\"response_format\":\"wav\"}" \
  --output document_narration.wav

# 2b. OCR-to-Speech (raw image/png body returning structured JSON with lines + audio_wav_b64)
curl -fsS -X POST http://127.0.0.1:8080/v1/pipeline/ocr-to-speech \
  -H "Content-Type: image/png" \
  --data-binary @document_page.png
```

#### Verifying `25 MB` (`HTTP 413`) Payload Protection

`shobdo/server.py` enforces `MAX_REQUEST_BYTES = 25 * 1024 * 1024` (`26,214,400` bytes) across `Content-Length`, `Transfer-Encoding: chunked`, and decoded base64 fields, returning `HTTP 413` with `Connection: close` before allocating unbounded memory. It also rejects conflicting `Transfer-Encoding` + `Content-Length` headers (`HTTP 400`) and unsupported transfer encodings (`HTTP 501`).

```bash
# Smoke-test 413 rejection against a 26 MB payload (expected: HTTP 413)
python3 -c 'import urllib.request, urllib.error
req = urllib.request.Request(
    "http://127.0.0.1:8080/v1/audio/transcriptions",
    data=b"\x00" * (26 * 1024 * 1024),
    headers={"Content-Type": "audio/wav"},
    method="POST",
)
try:
    urllib.request.urlopen(req, timeout=5)
except urllib.error.HTTPError as exc:
    print("Status:", exc.code, exc.read().decode("utf-8"))'
# Expected output: Status: 413 {"error": "Payload exceeds 26214400 bytes limit"}
```

---

## 4. Prometheus Scrape Config & Alert Rules

### 4.1 Exported Prometheus Metric Families

`ServerMetrics.to_prometheus()` in `shobdo/server.py` emits six canonical metric families without any external Prometheus client dependency:

| Metric Name | Type | Labels | Description |
| :--- | :--- | :--- | :--- |
| `shobdo_server_info` | `gauge` | `version`, `schema_version` | Constant `1` exposing running package and model schema versions |
| `shobdo_server_uptime_seconds` | `gauge` | - | Monotonic server uptime in seconds |
| `shobdo_http_requests_total` | `counter` | `endpoint` | Total HTTP requests processed per normalized route (unknown routes bucketed to `/unmatched` to prevent label-cardinality DoS) |
| `shobdo_http_errors_total` | `counter` | `endpoint` | Total responses with HTTP status `>= 400` per endpoint |
| `shobdo_http_responses_total` | `counter` | `endpoint`, `status` | Response counts broken down by endpoint and exact HTTP status code |
| `shobdo_http_request_duration_ms` | `summary` | `endpoint`, `quantile` (`0.5`, `0.95`, `0.99`) | Latency quantiles (ms) from the bounded `1024`-sample ring buffer, plus `_sum` and `_count` |

### 4.2 Ready-to-Paste `prometheus.yml` Scrape Job

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s

rule_files:
  - "shobdo_alerts.yml"

scrape_configs:
  - job_name: "shobdo-local"
    metrics_path: "/v1/metrics"
    params:
      format: ["prometheus"]
    scrape_interval: 15s
    scrape_timeout: 5s
    static_configs:
      - targets: ["127.0.0.1:8080"]
        labels:
          service: "shobdo"
          environment: "production"
```

### 4.3 Ready-to-Paste SLO Alert Rules (`shobdo_alerts.yml`)

Latency thresholds below are calibrated with production headroom above the measured `EXP-INTERP-001` `1T` CPU p95 baselines (`134.86 ms` Voice Lite, `195.76 ms` Voice Pro, `146.93 ms` Sense, `15.12 ms` Ear 320 ms chunk, `190.43 ms` Read 10-line page):

```yaml
groups:
  - name: shobdo_production_slo
    interval: 30s
    rules:
      - alert: ShobdoServerDown
        expr: up{job="shobdo-local"} == 0
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "Shobdo local inference server is unreachable"
          description: "Prometheus scrape of {{ $labels.instance }} /v1/metrics failed for >1 minute."

      - alert: ShobdoServer5xxErrors
        expr: sum by (endpoint) (rate(shobdo_http_responses_total{job="shobdo-local",status=~"5.."}[5m])) > 0
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "Shobdo 5xx errors on {{ $labels.endpoint }}"
          description: "Endpoint {{ $labels.endpoint }} is returning 5xx responses (missing engine, runtime fault, or inference failure)."

      - alert: ShobdoHighErrorRatio
        expr: |
          (
            sum by (endpoint) (rate(shobdo_http_errors_total{job="shobdo-local"}[5m]))
            /
            clamp_min(sum by (endpoint) (rate(shobdo_http_requests_total{job="shobdo-local"}[5m])), 1e-6)
          ) > 0.05
          and
          sum by (endpoint) (rate(shobdo_http_requests_total{job="shobdo-local"}[5m])) > 0.01
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "Shobdo HTTP error ratio >5% on {{ $labels.endpoint }}"
          description: "Error ratio exceeded 5% over 5 minutes on {{ $labels.endpoint }}."

      - alert: ShobdoPayloadCapRejections
        expr: sum(increase(shobdo_http_responses_total{job="shobdo-local",status="413"}[15m])) > 5
        for: 1m
        labels:
          severity: warning
        annotations:
          summary: "Repeated HTTP 413 (>25 MB) payload rejections"
          description: "More than 5 requests exceeded the 25 MB MAX_REQUEST_BYTES cap in the last 15 minutes."

      - alert: ShobdoVoiceP95LatencyBreach
        expr: shobdo_http_request_duration_ms{job="shobdo-local",endpoint="/v1/audio/speech",quantile="0.95"} > 500
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "Shobdo Voice TTS p95 latency > 500 ms"
          description: "Voice /v1/audio/speech p95 latency is {{ $value }} ms (1T baseline p95: 134.86-195.76 ms)."

      - alert: ShobdoSenseP95LatencyBreach
        expr: shobdo_http_request_duration_ms{job="shobdo-local",endpoint="/v1/sense",quantile="0.95"} > 500
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "Shobdo Sense p95 latency > 500 ms"
          description: "Sense /v1/sense p95 latency is {{ $value }} ms (1T baseline p95: 146.93 ms)."

      - alert: ShobdoEarP95LatencyBreach
        expr: shobdo_http_request_duration_ms{job="shobdo-local",endpoint="/v1/audio/transcriptions",quantile="0.95"} > 1000
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "Shobdo Ear ASR p95 latency > 1000 ms"
          description: "Ear /v1/audio/transcriptions p95 latency is {{ $value }} ms (1T 320 ms chunk p95: 15.12 ms)."

      - alert: ShobdoReadP95LatencyBreach
        expr: shobdo_http_request_duration_ms{job="shobdo-local",endpoint="/v1/ocr",quantile="0.95"} > 750
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "Shobdo Read OCR p95 latency > 750 ms"
          description: "Read /v1/ocr p95 latency is {{ $value }} ms (1T 10-line page p95: 190.43 ms)."

      - alert: ShobdoPipelineP95LatencyBreach
        expr: shobdo_http_request_duration_ms{job="shobdo-local",endpoint=~"/v1/pipeline/.*",quantile="0.95"} > 1500
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "Shobdo cross-modal pipeline p95 latency > 1500 ms"
          description: "Pipeline {{ $labels.endpoint }} p95 latency is {{ $value }} ms."
```

---

## 5. Hardware & Thread Profiling (`shobdo profile`) & Universal Shard Budgets

### 5.1 Running `shobdo profile`

`shobdo profile` (backed by [`benchmarks/profile_onnx_suite.py`](../benchmarks/profile_onnx_suite.py)) performs two checks in a single command:

1. **Cryptographic & ONNX Graph Audit:** Verifies exact file bytes, `< 30.00 MB` compliance, SHA-256 digests against `shobdo/registry.v2.json`, parameter/op counts, and `0 ConvInteger` / `0 MatMulNBits` across all 7 ONNX shards and 6 metadata sidecars (works with zero third-party deps via Shobdo's pure-Python protobuf parser).
2. **Multi-Thread CPU Sweep (`1T / 2T / 4T`):** Runs live ONNX Runtime microbenchmarks when `onnxruntime` + `numpy` + local models are installed (`--mode auto` or `--mode live`), or deterministically reports committed `EXP-INTERP-001` measurements (`--mode manifest`) with zero fabricated numbers.

```bash
# Auto mode (runs live ORT if installed, else deterministic manifest telemetry)
shobdo profile --models-dir web/models --threads 1,2,4 --repeats 3

# Force deterministic manifest + cryptographic shard audit (CI / no-ORT hosts)
shobdo profile --mode manifest

# Force live ONNX Runtime sweep and export strict finite JSON
shobdo profile --mode live --threads 1,2,4 --repeats 5 --json -o profile_report.json
```

### 5.2 Measured `1T / 2T / 4T` Latency Matrix (`EXP-INTERP-001`)

Measured live on `onnxruntime` CPU (`Linux x86_64`, `cpu_count = 2`, `repeats = 3`, recorded in `results/telemetry/interp_deep_v1.json#thread_scaling`):

| Inference Engine | ONNX Artifact(s) | `1T` Mean (`p50` / `p95`) | `2T` Mean (`Speedup` / `Eff.`) | `4T` Mean (`Speedup` / `Eff.`) | Optimal Edge Threads |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Voice v2.0 Lite** | `shobdo-voice-v2-lite-int8.onnx` | **`110.54 ms`** (`108.23` / `134.86 ms`, `38.70x` RT) | `115.92 ms` (`0.95x` / `47.7%`) | `258.09 ms` (`0.43x` / `10.7%`) | **`1T`** |
| **Voice v2.0 Pro-A SF+** | `shobdo-voice-v2-pro-int8.onnx` | **`149.02 ms`** (`146.35` / `195.76 ms`, `29.63x` RT) | `371.90 ms` (`0.40x` / `20.0%`) | `368.91 ms` (`0.40x` / `10.1%`) | **`1T`** |
| **Sense v2.0 (10-Mode)** | `shobdo-sense-{encoder,decoder}-int8.onnx` | **`116.19 ms`** (`116.72` / `146.93 ms`) | `193.44 ms` (`0.60x` / `30.0%`) | `602.59 ms` (`0.19x` / `4.8%`) | **`1T`** |
| **Ear FC22 v1.3 (320 ms)** | `shobdo-ear-fc22-int8.onnx` | **`11.89 ms`** (`11.26` / `15.12 ms`, RTF `0.03716`) | `11.52 ms` (`1.03x` / `51.6%`) | `30.04 ms` (`0.40x` / `9.9%`) | **`1T`** |
| **Read v2.1 (DBNet+SVTR)** | `shobdo-read-{det,rec}-int8.onnx` | **`177.83 ms`** (det `53.32` + rec `124.51`, `p95 190.43 ms`) | `262.61 ms` (`0.68x` / `33.9%`) | `820.03 ms` (`0.22x` / `5.4%`) | **`1T`** |

**SRE Takeaway (`5/5` optimal at `1T`):** Across every Shobdo engine, intra-op thread synchronization overhead outweighs parallel GEMM gains on compact `<30 MB` graphs (even Ear's `2T` `1.03x` delta delivers only `51.6%` parallel efficiency, well below per-core linear scaling). Always configure `OMP_NUM_THREADS=1` and `--threads 1` in production and scale throughput horizontally via independent single-threaded workers.

### 5.3 Universal `<30 MB` ONNX Shard Inventory

Exact audited envelope from `shobdo/registry.v2.json` and `shobdo profile --mode manifest`:

| Shard Filename | Family / Variant | Exact Bytes | Size (MB) | ONNX Params | Graph Ops | Quant Ops (`DQL`+`MMI`) | `ConvInt` / `NBits` | SHA-256 Prefix (16 hex) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| `shobdo-voice-v2-lite-int8.onnx` | `voice:v2-lite-int8` | `9,130,998` | **9.13** | `3,967,071` | `2,297` | `98` (`49`+`49`) | `0 / 0` | `2946f113640dabec` |
| `shobdo-voice-v2-pro-int8.onnx` | `voice:v2-pro-int8` | `9,947,394` | **9.95** | `4,638,067` | `2,833` | `102` (`51`+`51`) | `0 / 0` | `6906382c533032c4` |
| `shobdo-sense-encoder-int8.onnx` | `sense:v2-pure-int8` | `21,157,960` | **21.16** | `19,087,360` | `4,770` | `211` (`98`+`113`) | `0 / 0` | `50a59fad971c9550` |
| `shobdo-sense-decoder-int8.onnx` | `sense:v2-pure-int8` | `26,973,260` | **26.97** | `26,325,505` | `2,287` | `122` (`49`+`73`) | `0 / 0` | `5967d669c41f941a` |
| `shobdo-ear-fc22-int8.onnx` | `ear:fc22-int8` | `23,306,397` | **23.31** | `20,672,385` | `2,802` | `226` (`113`+`113`) | `0 / 0` | `1c23229e4f617b5e` |
| `shobdo-read-det-int8.onnx` | `read:default` | `1,505,779` | **1.51** | `372,961` | `105` | `0` (`0`+`0`) | `0 / 0` | `62b66c7526c63253` |
| `shobdo-read-rec-int8.onnx` | `read:default` | `4,688,968` | **4.69** | `2,373,714` | `341` | `18` (`9`+`9`) | `0 / 0` | `25ff545e23956b6f` |
| **Total (7/7 Shards)** | **4 Modalities (v1.0.0)** | **`96,710,756`** | **`96.71`** | **`77,437,063`** | **`15,435`** | **`777` (`369`+`408`)** | **`0 / 0`** | **Max `26.97 MB < 30.00 MB`** |

Composable deployment bundle budgets (`1 MB = 1,000,000 B`):

- **Lite 4-Modality Default (6 shards):** `86.76 MB` ONNX + `0.35 MB` JSON sidecars
- **Pro 4-Modality Flagship TTS (6 shards):** `87.58 MB` ONNX + `0.35 MB` JSON sidecars
- **Full All-7 Suite (7 shards):** `96.71 MB` ONNX + `0.35 MB` JSON sidecars (`97.06 MB` total)
- **Offline Speech-to-Speech Chain (Ear + Sense + Voice Lite, 4 shards):** `80.57 MB`
- **Offline Image-to-Speech Chain (Read Det/Rec + Voice Lite, 3 shards):** `15.33 MB`
- **Single-Modality Minimal Bundles:** Read OCR `6.19 MB`, Voice Lite `9.13 MB` / Pro `9.95 MB`, Ear ASR `23.31 MB`, Sense 10-Mode `48.13 MB`

### 5.4 Universal Six-Platform Deployment Matrix

Because every artifact enforces ONNX opset 17, `< 30.00 MB` per file, `0 ConvInteger`, `0 MatMulNBits`, and `1T` optimality, identical binary shards deploy across all six platforms with zero re-quantization:

| Target Platform | Runtime & Execution Provider | Threading & Memory Budget | Shard Verification & Hosting Contract |
| :--- | :--- | :--- | :--- |
| **Browser WASM** (`@shobdo/web`, `web/`) | `onnxruntime-web >= 1.20.1` (`wasm` SIMD; optional capability-probed WebGPU) | `numThreads = 1`; **zero `SharedArrayBuffer` / COOP / COEP** headers required; 2-lane ES-module Web Workers + `AudioWorklet` | Fail-closed `crypto.subtle` SHA-256 against `web/models/manifest.v2.json` in OPFS / Cache Storage; CSP + SHA-384 SRI |
| **Python CPU** (`shobdo[onnx]`) | `onnxruntime >= 1.19` (`CPUExecutionProvider`), Python `>= 3.10` | `intra_op = 1`, `inter_op = 1`; zero-dep pure-Python frontends (`shobdo_norm`, `Phonology`) | `shobdo.ModelHub` (`~/.cache/shobdo/models`): HTTPS allowlist, atomic `.part` download, fail-closed SHA-256 |
| **Node.js** (`@shobdo/node`) | `onnxruntime-node >= 1.20.1` (`cpu`) | `intra_op = 1`, `inter_op = 1`; shares bit-exact `@shobdo/phonology` | Fail-closed SHA-256 disk verification against `manifest.v2.json` |
| **Docker** (`Dockerfile`, `docker-compose.yml`) | `python:3.12-slim` + `shobdo[onnx]` (`CPUExecutionProvider`) | `OMP_NUM_THREADS=1`, `mem_limit: 1024m`, `mem_reservation: 256m`, `cpus: 2.0` | Non-root UID `10001`, `127.0.0.1:8080`, `/models:ro`, `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true` |
| **Android NNAPI** (`android/shobdo-android/`) | `onnxruntime-android:1.20.1` (`CPU` / XNNPACK / NNAPI), `minSdk 24`, `compileSdk 35` | `intra_op = 1` (or `2` on big.LITTLE); Kotlin `BanglaPhonology.kt` bit-exact parity (`ParityV2Test.kt`) | `ShobdoModelManager.kt` (`MessageDigest("SHA-256")`, `< 30 MB` shard guard, `rambler_manifest.v2.json`) |
| **iOS CoreML / ORT** ([`IOS_COREML_ORT_GUIDE.md`](IOS_COREML_ORT_GUIDE.md)) | `onnxruntime-swift-package-manager >= 1.20.1` (CoreML EP + XNNPACK), `iOS 16+` | CoreML EP for static Ear (`[1,32,80]`, `~65 MB` RSS) & Read Det (`512x512`, `~55 MB` RSS); XNNPACK CPU for Voice DSP (`~45 MB` RSS) & dynamic Sense (`~110 MB` RSS) | `CryptoKit.SHA256` + atomic `FileManager.replaceItemAt`, `AVAudioEngine` 24 kHz playback / 16 kHz tap |

---

## 6. Makefile Operations Matrix

All developer, verification, profiling, and release workflows are codified in [`Makefile`](../Makefile).

### 6.1 Overridable Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PYTHON` | `python3` | Python interpreter used for CLI, tests, and reporting |
| `NODE` | `node` | Node.js binary for TypeScript tests and JS syntax validation |
| `EXTRAS` | `onnx` | Optional `pip install -e ".[$(EXTRAS)]"` extra (`onnx`, `ocr`, `serve`, `all`) |
| `MODELS_DIR` | `web/models` | Directory containing local ONNX shards and JSON sidecars |
| `HOST` | `127.0.0.1` | Bind address for `make serve` |
| `PORT` | `8080` | Listening port for `make serve` |
| `THREADS` | `1` | ONNX Runtime CPU threads for `make bench`, `make serve`, and `make profile` |

### 6.2 Complete Target Matrix

| Target | Category | Exact Actions Executed |
| :--- | :--- | :--- |
| **`make ci`** | Release Gate | Runs `test`, `provenance`, `parity`, `test-ts`, then fail-closed drift checks: `scripts.reporting.cli --target all --check`, `scripts/build_report.py --check`, `scripts/autoresearch_ledger.py --check`, and `bench.runner verify` |
| **`make doctor`** | Pre-Flight Audit | Runs `shobdo doctor --models-dir $(MODELS_DIR)` verifying runtime availability, exact SHA-256 digests, `< 30 MB` + `0 ConvInteger` protobuf anatomy across all 7 ONNX shards and 6 sidecars, plus 5 zero-dep probes |
| **`make bench`** | Benchmarking | Verifies `bench/lockfile.json` SHA-256 integrity (`python3 -m bench.runner verify`) and runs `shobdo bench --models-dir $(MODELS_DIR) --threads $(THREADS)` |
| **`make redteam`** | Security Audit | Runs the 10-category pure-Python Adversarial Bangla Red-Team Suite (`eval.redteam_suite.run_pure_python_redteam_audit`) and exits non-zero on any failure |
| **`make profile`** | Performance Profiling | Runs `examples/production_multimodal_pipeline.py --dry-run`, prints top-15 `cProfile` cumulative hot paths, and runs `shobdo bench --models-dir $(MODELS_DIR) --threads $(THREADS)` |
| **`make serve`** | Local Serving | Starts the local privacy-first OpenAI-compatible HTTP server (`shobdo serve --models-dir $(MODELS_DIR) --host $(HOST) --port $(PORT) --threads $(THREADS)`) |
| **`make charts`** | Telemetry Visuals | Regenerates all SVG charts under `docs/charts/` via `scripts/generate_charts.py` and `python3 -m scripts.reporting.cli --target charts` |
| **`make report`** | Docs & Paper Sync | Regenerates modular web assets, LaTeX macros/tables (`scripts.reporting.cli --target all`), `README.md` / `TECHNICAL_REPORT.md` (`scripts/build_report.py`), and `docs/AUTORESEARCH_LOG.md` (`scripts/autoresearch_ledger.py`) |
| `make test` | Unit Tests | Runs `unittest discover -s tests -v` plus all standalone `test_*` functions (mirrors GitHub Actions CI) |
| `make test-ts` | JS / TS Tests | Runs Node workspace tests (`packages/{phonology,web,node}`) and `node --check` across every JS file under `web/` and `extensions/` |
| `make parity` | Cross-Language Parity | Runs `scripts/verify_js_parity.py` enforcing 100% Python-to-JavaScript bit-exact frontend parity |
| `make provenance` | License / Clean-Room | Runs `scripts/verify_provenance.py` verifying Apache-2.0 dataset & model provenance |
| `make install` | Local Install | Installs the package in editable mode (`pip install -e ".[$(EXTRAS)]"`) |
| `make help` | Reference | Prints all Makefile targets and descriptions |

---

## 7. Pre-Deployment SRE Release Checklist

Execute this deterministic sequence before promoting any model update, container image, or host deployment:

```bash
# 1. Verify ONNX shards, SHA-256 digests, <30 MB cap, and zero-ConvInteger anatomy
make doctor

# 2. Verify cryptographic invariants and 1T/2T/4T latency envelope
shobdo profile --models-dir web/models --threads 1,2,4

# 3. Run 10-category adversarial security suite
make redteam

# 4. Run full read-only CI gate (unit tests, JS/TS parity, provenance, reporting/paper drift, lockfile)
make ci

# 5. Launch hardened container and verify loopback readiness + Prometheus exposition
docker compose up -d --build
curl -fsS http://127.0.0.1:8080/v1/health
curl -fsS "http://127.0.0.1:8080/v1/metrics?format=prometheus" | head -n 25
```

---

## 8. Related Documentation

- **[Model Zoo & Edge Bundles](MODEL_ZOO.md)** - Complete artifact table, FP32-vs-INT8 parity proof, and composable bundle budgets
- **[Architecture Deep Dive](ARCHITECTURE_DEEP_DIVE.md)** - Neural layer internals, quantization rules, and frontend DSP parity
- **[iOS CoreML + ORT Guide](IOS_COREML_ORT_GUIDE.md)** - SwiftPM setup, CoreML vs XNNPACK EP routing, and `AVAudioEngine` streaming
- **[Shobdo-Bench v2.0](SHOBDO_BENCH.md)** - 10-axis reproducible benchmark harness and lockfile governance
- **[Bangla Linguistic Error Anatomy](BANGLA_LINGUISTIC_ERROR_ANATOMY.md)** - 9-class linguistic error decomposition and phonological diagnostics
- **[Security Policy](../SECURITY.md)** - Threat model, SSRF/redirect allowlist, and vulnerability disclosure
