# Shobdo Offline MCP Server & Batch Agent Integration Guide

Shobdo ships a **zero-dependency local offline Model Context Protocol (MCP) server** (`shobdo/mcp_server.py`) and a **resumable offline JSONL batch engine** (`shobdo/batch.py`). Both modules use strictly Python standard-library imports at top level with lazy ONNX engine loading, explicit filesystem sandboxing, strict finite JSON (`allow_nan=False`), and full offline privacy (zero outbound network calls).

- **MCP Protocol Versions:** `2024-11-05` and `2025-03-26` (JSON-RPC 2.0 over stdio)
- **Zero-Dependency Tools (no ONNX Runtime required):** `shobdo_phonemize`, `shobdo_normalize`, `shobdo_models_info`, `shobdo_doctor`
- **Local ONNX Tools (`1T` CPU optimal, < 30 MB per shard):** `shobdo_sense`, `shobdo_speak_wav`, `shobdo_transcribe_wav`, `shobdo_read_image`
- **Offline Batch Modes:** `phonemize`, `sense`, `voice`, `ear`, `read`

---

## 1. Quick Start

Run the stdio MCP server directly from your repository checkout or installed Python environment:

```bash
python3 -m shobdo.mcp_server \
  --models-dir web/models \
  --output-dir /tmp/shobdo-mcp-out \
  --allowed-root . \
  --threads 1
```

For zero-dependency linguistic-only environments (without `onnxruntime` installed), pass `--no-autoload` so `shobdo_phonemize`, `shobdo_normalize`, `shobdo_models_info`, and `shobdo_doctor` stay available while ONNX tools fail cleanly with `isError: true`:

```bash
python3 -m shobdo.mcp_server --no-autoload --output-dir /tmp/shobdo-mcp-out --allowed-root .
```

### Smoke-Test Over Piped Stdio

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"smoke","version":"1.0"}}}' \
  '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"shobdo_phonemize","arguments":{"text":"বিজ্ঞান"}}}' \
  | python3 -m shobdo.mcp_server --models-dir web/models --output-dir /tmp/shobdo-mcp-out --allowed-root .
```

---

## 2. MCP Client Configuration

Replace `/ABS/PATH/TO/shobdo` with the absolute path to your Shobdo workspace (or set `"command": "python3"` from an environment where `shobdo` is installed).

### 2.1 Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or `%APPDATA%\Claude\claude_desktop_config.json` (Windows):

```json
{
  "mcpServers": {
    "shobdo": {
      "command": "python3",
      "args": [
        "-m",
        "shobdo.mcp_server",
        "--models-dir",
        "/ABS/PATH/TO/shobdo/web/models",
        "--output-dir",
        "/tmp/shobdo-mcp-out",
        "--allowed-root",
        "/ABS/PATH/TO/shobdo",
        "--threads",
        "1"
      ],
      "env": {
        "PYTHONPATH": "/ABS/PATH/TO/shobdo",
        "OMP_NUM_THREADS": "1"
      }
    }
  }
}
```

### 2.2 Cursor

Add to `.cursor/mcp.json` (project-scoped) or `~/.cursor/mcp.json` (global):

```json
{
  "mcpServers": {
    "shobdo": {
      "command": "python3",
      "args": [
        "-m",
        "shobdo.mcp_server",
        "--models-dir",
        "/ABS/PATH/TO/shobdo/web/models",
        "--output-dir",
        "/tmp/shobdo-mcp-out",
        "--allowed-root",
        "/ABS/PATH/TO/shobdo",
        "--threads",
        "1"
      ],
      "env": {
        "PYTHONPATH": "/ABS/PATH/TO/shobdo",
        "OMP_NUM_THREADS": "1"
      }
    }
  }
}
```

### 2.3 Antigravity

Add to your Antigravity `mcp_config.json` (for example `~/.gemini/antigravity/mcp_config.json`):

```json
{
  "mcpServers": {
    "shobdo": {
      "command": "python3",
      "args": [
        "-m",
        "shobdo.mcp_server",
        "--models-dir",
        "/ABS/PATH/TO/shobdo/web/models",
        "--output-dir",
        "/tmp/shobdo-mcp-out",
        "--allowed-root",
        "/ABS/PATH/TO/shobdo",
        "--threads",
        "1"
      ],
      "env": {
        "PYTHONPATH": "/ABS/PATH/TO/shobdo",
        "OMP_NUM_THREADS": "1"
      }
    }
  }
}
```

### 2.4 VS Code (GitHub Copilot / MCP Extension)

Add to `.vscode/mcp.json` in your workspace:

```json
{
  "servers": {
    "shobdo": {
      "type": "stdio",
      "command": "python3",
      "args": [
        "-m",
        "shobdo.mcp_server",
        "--models-dir",
        "${workspaceFolder}/web/models",
        "--output-dir",
        "/tmp/shobdo-mcp-out",
        "--allowed-root",
        "${workspaceFolder}",
        "--threads",
        "1"
      ],
      "env": {
        "PYTHONPATH": "${workspaceFolder}",
        "OMP_NUM_THREADS": "1"
      }
    }
  }
}
```

---

## 3. MCP Tool & Resource Reference

### 3.1 Exposed Tools (8)

| Tool Name | Engine / Deps | Required Arguments | Optional Arguments | Structured Output |
| :--- | :--- | :--- | :--- | :--- |
| `shobdo_phonemize` | Zero-dep stdlib (`Phonology v2`) | `text` | `rules` (`v2`/`v1`), `schema` (`2`/`1`), `mode` (`phonological`/`naive`), `normalize` (`true`), `include_trace` (`false`) | `symbols`, `phonemes`, `ipa`, `ipa_tokens`, `token_ids`, `weights`, `unknown`, `token_count`, optional `trace` |
| `shobdo_normalize` | Zero-dep stdlib (`shobdo_norm`) | `text` | `expand_latin` (`true`), `year_century_style` (`true`), `preserve_sentence_punct` (`true`), `include_trace` (`true`) | `nfc_nukta_text`, `normalized_text`, `changed`, `script_audit` (`input`/`output`), `romanization_audit`, `trace` |
| `shobdo_sense` | Local `SenseONNX` | `text` | `mode` (`<bn>`, `<mix>`, `<dialect>`, `<fix>`, `<roman>`, `<norm>`, `<g2p>`, `<en>`, `<register>`, `<punct>`), `max_new_tokens` (`128`), `beam_size` (`1`), `mix_bias` (`1.5`), `length_penalty` (`1.0`), `act_early_exit`, `exit_loop` | `output`, `text`, `mode`, `latency_ms`, `act_telemetry` (`enc_loops`, `recommended_exit_loop`, `estimated_flops_saved_pct`, `act_exit_loop`, `act_sliced_used`, `encode_ms`, `decode_ms`) |
| `shobdo_speak_wav` | Local `VoiceONNX` | `text` | `output_path` (relative `.wav` inside `--output-dir`), `voice` (`female`), `speed` (`1.0`), `pitch_shift` (`0.0`), `pitch_range` (`1.0`), `ssml` | `output_path`, `relative_path`, `voice`, `speed`, `sample_rate` (`24000`), `channels`, `duration_s`, `bytes`, `latency_ms` |
| `shobdo_transcribe_wav` | Local `EarONNX` (+ optional KN3-LM v2) | `audio_path` (inside `--allowed-root`) | `beam_size` (`8`), `nbest_lm`, `lm_path` (sandboxed), `lm_weight`, `word_bonus`, `sample_rate` (`16000`) | `text`, `audio_path`, `audio_bytes`, `sample_rate`, `duration_s`, `latency_ms`, `telemetry` (`beam_size`, `lm_rescored`, `lm_type`, `lm_weight`, `word_bonus`, `lm_path`, `nbest`) |
| `shobdo_read_image` | Local `ReadONNX` (+ optional `SenseONNX`) | `image_path` (inside `--allowed-root`) | `conf_threshold` (`0.92`), `use_sense_fix` (`false`) | `text`, `lines` (`[{text, conf, box}]`), `line_count`, `mean_confidence`, `image_path`, `image_bytes`, `latency_ms` |
| `shobdo_models_info` | Zero-dep stdlib (`registry.v2.json`) | *(none)* | `verify_sha256` (`true`), `family` (`voice`/`sense`/`ear`/`read`) | `schema_version`, `release_tag`, `models_dir`, `loaded_modalities`, `summary`, `auxiliary_assets`, `families` |
| `shobdo_doctor` | Zero-dep stdlib (`shobdo.doctor`) | *(none)* | `verify_sha256` (`true`), `check_onnx_ops` (`true`) | Full structured health report (`status`, `integrity_ok`, `onnx_inference_ready`, `summary`, `artifacts`, `probes`, `hints`) |

### 3.2 Exposed Read-Only Resources (4)

| URI | MIME Type | Contents |
| :--- | :--- | :--- |
| `shobdo://registry/v2` | `application/json` | Raw `shobdo/registry.v2.json` shipped model catalog |
| `shobdo://phonology/rules-v2` | `application/json` | Deterministic Bengali Phonology v2 rule tables (`shobdo/rules/phonology_v2.json`) |
| `shobdo://sense/modes` | `application/json` | All 10 Sense modes with descriptions and recommended ACT exit loop depths |
| `shobdo://server/status` | `application/json` | Active MCP protocol version, sandbox paths, tool count, and loaded modalities |

---

## 4. Security & Filesystem Sandbox Rules

`shobdo/mcp_server.py` enforces fail-closed local security invariants before invoking any neural engine or touching disk:

1. **Strict Input Sandbox (`--allowed-root`):**
   - `shobdo_transcribe_wav` (`audio_path`) and `shobdo_read_image` (`image_path`) only read files whose canonical `realpath` lies strictly inside `--allowed-root`.
   - Optional `lm_path` in `shobdo_transcribe_wav` is restricted to `--allowed-root` or `--models-dir`.
   - File size caps are enforced before reading (`25 MB` max WAV, `10 MB` max image).
   - Extension allowlists reject non-WAV audio paths (`.wav`) and unsupported image extensions (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`).
2. **Strict Output Sandbox (`--output-dir`):**
   - `shobdo_speak_wav` only writes `.wav` files strictly inside `--output-dir`.
   - Any direct symlink target inside `--output-dir` and any symlinked parent directory resolving outside `--output-dir` are rejected.
3. **Traversal, Null-Byte & Control-Character Rejection:**
   - Any path containing `..` (across `/` or `\` separators), `\x00` null bytes, ASCII control characters (`< 0x20`), or resolving via symlink outside its sandbox returns a clean JSON-RPC 2.0 error with code **`-32602`** (`Invalid params`) and never leaks stack traces.
4. **Strict Finite JSON (`allow_nan=False`):**
   - Incoming `NaN`, `Infinity`, and `-Infinity` JSON tokens are rejected at parse time.
   - Outgoing JSON-RPC lines are serialized strictly with `allow_nan=False` and single-line framing.
5. **Graceful EOF Shutdown & `1T` CPU Pinning:**
   - Closing stdin shuts the server down cleanly with exit code `0`.
   - Defaults to `--threads 1` matching Shobdo's verified `1T` CPU ONNX optimum.

---

## 5. Resumable Offline Batch Engine (`shobdo.batch`)

`shobdo/batch.py` executes deterministic, crash-resumable JSONL pipelines across all five Shobdo modalities (`phonemize`, `sense`, `voice`, `ear`, `read`).

### 5.1 JSONL Input Format

Text modes (`phonemize`, `sense`, `voice`):

```jsonl
{"id": "utt-001", "text": "ami banglay gaan gai"}
{"id": "utt-002", "text": "kal amar office e meeting ache", "mode": "<mix>"}
```

File modes (`ear`, `read`):

```jsonl
{"id": "clip-001", "path": "audio/clip_001.wav", "beam_size": 8, "nbest_lm": true}
{"id": "page-001", "path": "scans/page_001.png", "conf_threshold": 0.92}
```

### 5.2 Offline Pipeline Recipes

#### Recipe A: Zero-Dependency Phonemization Corpus Export

```bash
python3 -m shobdo.batch \
  --mode phonemize \
  --input data/bangla_lines.jsonl \
  --output out/phonemes.jsonl \
  --report out/phonemes.report.json \
  --rules v2 \
  --schema 2
```

#### Recipe B: Banglish-to-Bangla Conversion (`sense`) with Crash Resume & Error Isolation

```bash
# Initial run (or rerun after interruption with identical flags + --resume)
python3 -m shobdo.batch \
  --mode sense \
  --sense-mode "<bn>" \
  --models-dir web/models \
  --input data/banglish.jsonl \
  --output out/bangla_clean.jsonl \
  --report out/sense_report.json \
  --resume \
  --continue-on-error \
  --threads 1
```

#### Recipe C: Batch 24 kHz Bangla TTS (`voice`) into a Sandboxed WAV Directory

```bash
python3 -m shobdo.batch \
  --mode voice \
  --models-dir web/models \
  --voice bd_female \
  --speed 1.0 \
  --input data/tts_scripts.jsonl \
  --output out/tts_manifest.jsonl \
  --output-dir out/wav_clips \
  --report out/tts_report.json \
  --resume
```

#### Recipe D: Sandboxed Offline ASR (`ear` + KN3-LM v2) and Document OCR (`read`)

```bash
# Batch ASR with KN3-LM v2 rescoring
python3 -m shobdo.batch \
  --mode ear \
  --models-dir web/models \
  --allowed-root ./recordings \
  --beam-size 8 \
  --nbest-lm \
  --input recordings/manifest.jsonl \
  --output out/transcripts.jsonl \
  --report out/ear_report.json \
  --resume \
  --continue-on-error

# Batch OCR on scanned Bangla documents
python3 -m shobdo.batch \
  --mode read \
  --models-dir web/models \
  --allowed-root ./scans \
  --input scans/manifest.jsonl \
  --output out/ocr_lines.jsonl \
  --report out/read_report.json \
  --resume \
  --continue-on-error
```

### 5.3 Output JSONL & Summary Report Contract

Each processed item flushes immediately to the output JSONL so an interrupted job can resume without losing prior work:

```json
{"id":"utt-001","mode":"phonemize","status":"ok","latency_ms":0.412,"result":{"text":"বিজ্ঞান","ipa":"/b i ɡ ɡ æ̃ n/","token_ids":[1,30,11,20,20,16,28,2]}}
```

With `--resume`, any ID already recorded with `"status": "ok"` is skipped (`skipped_resumed += 1`) while previously failed (`"status": "error"`) or unprocessed IDs are automatically retried.

The summary JSON report (printed to stdout and optionally saved atomically via `--report`) includes:

- `input_sha256` and deterministic `manifest` (`input_sha256`, `input_bytes`, `total_records`, `mode`, `options`, `manifest_sha256`)
- Counters: `total`, `processed`, `skipped_resumed`, `failed`
- Throughput and latency telemetry: `elapsed_s`, `items_per_sec`, `p50_ms`, `p95_ms`, `mean_ms`, `min_ms`, `max_ms`

### 5.4 Programmatic Python API & Custom Runner Injection

```python
from pathlib import Path
from shobdo.batch import run_batch_job

summary = run_batch_job(
    mode="phonemize",
    input_path=Path("data/bangla_lines.jsonl"),
    output_path=Path("out/phonemes.jsonl"),
    report_path=Path("out/phonemes.report.json"),
    resume=True,
    continue_on_error=True,
)
print(summary["processed"], summary["p50_ms"], summary["p95_ms"], summary["input_sha256"])
```

For unit testing or custom wrappers without ONNX Runtime, inject `runner=` (single callable), `runners={mode: fn}`, or `engines={"sense": ..., "voice": ..., "ear": ..., "read": ...}` directly into `run_batch_job(...)`, and inject `EngineRegistry(...)` directly into `ShobdoMCPServer(...)`.
