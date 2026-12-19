"""Machine-verified OpenAPI 3.1.0 specification generator for the Shobdo local HTTP API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from shobdo._version import __model_schema_version__, __version__

OPENAPI_VERSION = "3.1.0"
DEFAULT_MAX_REQUEST_BYTES = 25 * 1024 * 1024
DEFAULT_OPENAPI_PATH = Path(__file__).resolve().parents[1] / "docs" / "openapi.v1.json"

SENSE_MODES: tuple[str, ...] = (
    "<bn>", "<fix>", "<mix>", "<dialect>", "<punct>",
    "<norm>", "<register>", "<roman>", "<en>", "<g2p>",
)
TRANSCRIPTION_RESPONSE_FORMATS: tuple[str, ...] = ("json", "text", "verbose_json", "srt", "vtt")
V3_DICTATION_TIERS: tuple[str, ...] = ("mobile-q4_k", "mobile-q5_0", "flagship-q4_k", "flagship-q5_0", "ct2-int8", "flagship-ct2-int8", "w2vbert-onnx")

_REF = lambda name: {"$ref": f"#/components/schemas/{name}"}
_S = lambda **kw: {"type": "string", **kw}
_I = lambda **kw: {"type": "integer", **kw}
_N = lambda **kw: {"type": "number", **kw}
_B = lambda **kw: {"type": "boolean", **kw}
_A = lambda items, **kw: {"type": "array", "items": items, **kw}
_BIN = lambda media=None: {"type": "string", "format": "binary", **({"contentMediaType": media} if media else {})}
_B64 = lambda desc=None, min_len=None: {
    "type": "string",
    "contentEncoding": "base64",
    **({"minLength": min_len} if min_len is not None else {}),
    **({"description": desc} if desc is not None else {}),
}
_OBJ = lambda props, req=None, **kw: {
    "type": "object",
    **({"required": list(req)} if req else {}),
    "properties": props,
    **kw,
}
_JC = lambda sch: {"application/json": {"schema": _REF(sch) if isinstance(sch, str) else sch}}
_TC = lambda mime: {mime: {"schema": {"type": "string"}}}
_BC = lambda media, include_cmt=True: {media: {"schema": _BIN(media if include_cmt else None)}}


def _error_response_refs() -> dict[str, Any]:
    return {
        "400": {"$ref": "#/components/responses/BadRequest"},
        "413": {"$ref": "#/components/responses/PayloadTooLarge"},
        "503": {"$ref": "#/components/responses/ServiceUnavailable"},
    }


def _build_paths() -> dict[str, Any]:
    get_specs: tuple[tuple[str, str, str, str, str, str, dict[str, Any], list[dict[str, Any]] | None, bool], ...] = (
        ("/health", "getHealth", "Legacy liveness probe",
         "Minimal liveness check returning service status, package version, and model schema version.",
         "Health", "Server is alive.", _JC("HealthResponse"), None, False),
        ("/v1/health", "getV1Health", "Detailed readiness and model-store probe",
         "Returns uptime, resolved models directory, loaded modality engines, on-disk artifact counts, and loopback binding status.",
         "Health", "Server readiness summary.", _JC("V1HealthResponse"), None, False),
        ("/v1/models", "listModels", "List shipped Shobdo modalities and ONNX shards",
         "OpenAI-compatible model catalog enriched with SHA-256 digests, byte sizes, on-disk presence, and INT8 edge compliance metadata.",
         "Models", "Model catalog response.", _JC("ModelsListResponse"), None, False),
        ("/v1/metrics", "getMetrics", "Read server request metrics",
         "Returns bounded ring-buffer request counts, error totals, status histograms, and p50/p95/p99 latencies as JSON or Prometheus text exposition.",
         "Observability", "Metrics snapshot in JSON or Prometheus exposition format.",
         {**_JC("MetricsSnapshot"), **_TC("text/plain; version=0.0.4; charset=utf-8")},
         [{"name": "format", "in": "query", "required": False,
           "description": "Metrics output format (`json` or `prometheus`).",
           "schema": _S(enum=["json", "prometheus"], default="json")}], True),
        ("/docs", "getApiDocsExplorer", "Interactive offline OpenAPI 3.1.0 API explorer (HTML)",
         "Serves a zero-CDN, zero-innerHTML dark-obsidian HTML explorer for inspecting live /v1/health, /v1/models, /v1/metrics, and /v1/openapi.json routes.",
         "Metadata", "Self-contained HTML API explorer page.", _TC("text/html; charset=utf-8"), None, False),
        ("/v1/openapi.json", "getOpenApiSpec", "Fetch live OpenAPI 3.1.0 specification",
         "Returns the canonical OpenAPI 3.1.0 JSON schema matching `docs/openapi.v1.json`.",
         "Metadata", "OpenAPI 3.1.0 JSON document.", _JC({"type": "object", "additionalProperties": True}), None, False),
        ("/v1/billing/pricing", "getBillingPricing", "Inspect USD and BDT commercial tiers and overage rate cards",
         "Returns plan tiers (Free, Starter, Pro, Enterprise) and per-modality USD/BDT rates.",
         "Billing", "Pricing catalog JSON.", _JC("GenericObjectResponse"), None, False),
        ("/v1/billing/usage", "getBillingUsage", "Query monthly metered usage and USD/BDT invoice summary for a tenant",
         "Resolves tenant from query parameter or Bearer API key and returns usage, quotas, and subtotal.",
         "Billing", "Tenant usage and invoice summary.", _JC("GenericObjectResponse"),
         [{"name": "tenant_id", "in": "query", "required": False, "schema": _S(),
           "description": "Tenant identifier if not authenticating via Bearer API key."},
          {"name": "month", "in": "query", "required": False, "schema": _S(),
           "description": "Billing month YYYY-MM."}], True),
        ("/v3/status", "getV3Status", "Inspect Shobdo v3 runtime version, HF repos, backends, and DGDA catalog",
         "Pure-Python status probe reporting V3_VERSION, Hugging Face model repos, installed optional GPU/VLM/TTS backends, and DGDA medicine catalog count.",
         "V3", "Shobdo v3 runtime status.", _JC("V3StatusResponse"), None, False),
        ("/v3/leaderboard", "getV3Leaderboard", "Fetch verified Shobdo v3.5 track bests, Pareto frontier, and 6/6 SOTA benchmark",
         "Reads autoresearch/v3_results.tsv, autoresearch/v3_graph.json, and results/v3/v3-sota-bench-02/eval_metrics.json with graceful fallback if any file is absent.",
         "V3", "Verified Shobdo v3.5 leaderboard and SOTA comparison JSON.", _JC("V3LeaderboardResponse"), None, False),
    )

    post_specs: tuple[tuple[str, str, str, str, str, dict[str, Any], str, dict[str, Any]], ...] = (
        ("/v1/audio/speech", "createSpeech", "Synthesize Bangla speech audio (OpenAI-compatible TTS)",
         "Generates 24 kHz PCM16 WAV audio from Bangla text using Shobdo Voice.",
         "Audio", _JC("SpeechRequest"), "Synthesized PCM16 WAV audio bytes.", _BC("audio/wav")),
        ("/v1/audio/speech/stream", "createSpeechStream", "Stream sentence-segmented Bangla speech over SSE (text/event-stream)",
         "Splits Bangla/Banglish input into natural sentences and streams base64 WAV or PCM16 audio_chunk SSE frames plus a terminal done frame for low time-to-first-audio.",
         "Audio", _JC("SpeechRequest"), "Server-Sent Events stream of audio_chunk and done frames.", _TC("text/event-stream; charset=utf-8")),
        ("/v1/audio/transcriptions", "createTranscription", "Transcribe Bangla speech audio (OpenAI-compatible ASR)",
         "Accepts OpenAI drop-in `multipart/form-data` uploads (`file` plus optional `model`, `language`, `response_format`, `dry_run`, `postprocess`, `nbest_lm`, `lm_weight`, `word_bonus`), JSON (`audio_b64`), or raw audio bytes (`audio/wav`, `application/octet-stream`). Models prefixed with `shobdo-v3` (and `whisper-1` when v2 EarONNX is unloaded or `dry_run=true`) route through `shobdo_v3`.",
         "Audio",
         {"multipart/form-data": {"schema": _REF("TranscriptionMultipartRequest")},
          **_JC("TranscriptionJsonRequest"), **_BC("audio/wav"), **_BC("application/octet-stream")},
         "Transcription result in JSON, verbose JSON, plain UTF-8 text, SRT, or WebVTT.",
         {**_JC({"oneOf": [_REF("TranscriptionResponse"), _REF("TranscriptionVerboseResponse")]}), "text/plain": {"schema": _S()}, "application/x-subrip": {"schema": _S()}, "text/vtt": {"schema": _S()}}),
        ("/v1/sense", "runSense", "Run Shobdo Sense multi-task Bangla text model",
         "Executes transliteration, OCR/ASR repair, code-mix normalization, dialect standardization, punctuation, or G2P.",
         "Text", _JC("SenseRequest"), "Transformed text output.", _JC("SenseResponse")),
        ("/v1/sense/stream", "runSenseStream", "Stream long-text Shobdo Sense output over SSE (text/event-stream)",
         "Splits long Bangla/Banglish documents into overlap-aware chunks, streams each chunk SSE event live, and emits a Myers-merged done event.",
         "Text", _JC("SenseRequest"), "Server-Sent Events stream of chunk and done frames.", _TC("text/event-stream; charset=utf-8")),
        ("/v1/ocr", "runOcr", "Recognize Bangla text lines from an image",
         "Accepts JSON with base64 `image_b64` or raw image bytes (`image/png`, `image/jpeg`, `image/webp`, `application/octet-stream`).",
         "Vision", {**_JC("OcrJsonRequest"), **_BC("image/png"), **_BC("image/jpeg"), **_BC("image/webp"), **_BC("application/octet-stream")},
         "Detected lines and joined Bangla text.", _JC("OcrResponse")),
        ("/v1/pipeline/speech-to-speech", "runSpeechToSpeechPipeline", "Run Ear -> CalibratedRepairGuard -> Sense -> Voice pipeline",
         "Transcribes input audio, optionally normalizes or repairs text with Sense and CalibratedRepairGuard, and synthesizes 24 kHz WAV speech.",
         "Pipelines", {**_JC("SpeechToSpeechRequest"), **_BC("audio/wav"), **_BC("application/octet-stream")},
         "Structured pipeline output JSON or raw WAV audio.", {**_JC("SpeechToSpeechResponse"), **_BC("audio/wav")}),
        ("/v1/pipeline/ocr-to-speech", "runOcrToSpeechPipeline", "Run Read -> CalibratedRepairGuard -> Sense -> Voice pipeline",
         "Extracts text lines from an image, applies confidence/NFC-gated repair when enabled, and synthesizes 24 kHz WAV speech.",
         "Pipelines", {**_JC("OcrToSpeechRequest"), **_BC("image/png"), **_BC("application/octet-stream")},
         "Structured OCR-to-speech output JSON or raw WAV audio.", {**_JC("OcrToSpeechResponse"), **_BC("audio/wav")}),
        ("/v1/embeddings", "createEmbeddings", "Generate Bangla/Banglish/English Matryoshka embeddings",
         "Encodes text into 64/128/256/384-d L2-normalized floats or 1-bit packed binary hex strings.",
         "Retrieval", _JC("EmbeddingsRequest"), "Embedding vectors in OpenAI list format.", _JC("EmbeddingsResponse")),
        ("/v1/rag/index", "indexRagDocuments", "Index documents into the Hybrid Bangla/Banglish RAG store",
         "Indexes strings or document records with Bangla BM25 + Matryoshka dense and 1-bit binary vectors.",
         "Retrieval", _JC("RagIndexRequest"), "Document indexing summary.", _JC("GenericObjectResponse")),
        ("/v1/rag/query", "queryRagDocuments", "Search indexed Bangla/Banglish documents via Hybrid BM25+Dense RRF",
         "Retrieves top-k ranked documents using hybrid RRF, dense MRL, BM25, or binary shortlist search.",
         "Retrieval", _JC("RagQueryRequest"), "Ranked retrieval results.", _JC("GenericObjectResponse")),
        ("/v1/guard/scan", "guardScanText", "Scan text for Bangla/Banglish prompt injection, PII, safety, and intent",
         "Runs hybrid Shobdo Guard safety, prompt-injection, PII span, and intent classification.",
         "Safety", _JC("GuardScanRequest"), "Structured safety and PII scan output.", _JC("GenericObjectResponse")),
        ("/v1/guard/redact", "guardRedactPii", "Redact BD/IN NID, phone, wallet, bank IBAN, email, and dates",
         "Replaces detected PII spans across ASCII and Bengali digits with configurable placeholders.",
         "Safety", _JC("GuardRedactRequest"), "Redacted text and detected PII spans.", _JC("GenericObjectResponse")),
        ("/v1/ocr/extract-document", "extractStructuredDocument", "Extract structured KYC, BD/IN NID, and Bangla Invoice JSON",
         "Runs Read OCR, Sense repair, and Guard PII parsing to emit typed document fields and reconciliation.",
         "Vision", {**_JC("DocExtractRequest"), **_BC("application/octet-stream")},
         "Structured document extraction JSON.", _JC("GenericObjectResponse")),
        ("/v1/audio/enhance", "enhanceAudioSpeech", "Denoise and enhance 16 kHz speech via Shobdo Clear v1.0",
         "Applies causal streaming CRN/ERB speech enhancement to noisy PCM16 WAV payloads.",
         "Audio", {**_JC("AudioEnhanceRequest"), **_BC("application/octet-stream")},
         "Enhanced WAV binary or JSON payload.", {**_JC("GenericObjectResponse"), **_BC("audio/wav", False)}),
        ("/v1/audio/diarize", "diarizeAudioSpeakers", "Multi-speaker Bangla diarization via Shobdo Echo v1.0",
         "Segments audio into speaker turns with optional EarONNX transcription per segment.",
         "Audio", {**_JC("AudioDiarizeRequest"), **_BC("application/octet-stream")},
         "Speaker turn segments and metadata.", _JC("GenericObjectResponse")),
        ("/v1/audio/verify", "verifySpeakerIdentity", "Verify two speech waveforms via Shobdo Echo v1.0 MRL embeddings",
         "Computes cosine similarity and same-speaker decision in 64/128/192-d space.",
         "Audio", _JC("AudioVerifyRequest"), "Verification cosine similarity and decision.", _JC("GenericObjectResponse")),
        ("/v1/bridge/embed", "createBridgeEmbedding", "Encode text, audio, or image into the Shobdo Bridge v1.0 384-d Platonic space",
         "Projects Bangla/English text, 16 kHz audio, or document/scene images into shared MRL or 1-bit binary space.",
         "Multimodal", _JC("BridgeEmbedRequest"), "MRL vector or packed 1-bit binary hex code.", _JC("EmbeddingsResponse")),
        ("/v1/bridge/search", "crossModalBridgeSearch", "Cross-modal cosine retrieval across Audio, Vision, and Text via Shobdo Bridge v1.0",
         "Ranks heterogeneous candidates against an audio, image, or text query in 384-d Platonic space.",
         "Multimodal", _JC("BridgeSearchRequest"), "Ranked cross-modal retrieval results.", _JC("GenericObjectResponse")),
        ("/v1/vibe/analyze", "analyzeVibe", "Analyze sentiment, emotion, register, and urgency via Shobdo Vibe v1.0",
         "Classifies Bangla, Banglish, and English text across 3-class sentiment, 7-class emotion, 4-class register, and continuous urgency.",
         "Text", _JC("VibeAnalyzeRequest"), "Structured sentiment, emotion, register, and urgency analysis.", _JC("GenericObjectResponse")),
        ("/v1/rerank", "rerankDocuments", "Rerank candidate documents via Shobdo Rank v1.0 cross-encoder",
         "Scores (query, document) pairs across Bangla, Banglish, and English and returns descending ranked results.",
         "Retrieval", _JC("RerankRequest"), "Ranked documents with logits and calibrated probabilities.", _JC("RerankResponse")),
        ("/v1/pipelines/call-audit", "runCallCenterAuditPipeline", "Run Clear -> Echo -> Ear -> Vibe -> Guard call-center audit pipeline",
         "Denoises call audio, diarizes speaker turns, transcribes when Ear is loaded, analyzes affect/urgency, and detects/redacts PII.",
         "Pipelines", {**_JC("CallAuditRequest"), **_BC("audio/wav"), **_BC("application/octet-stream")},
         "Call-center audit report with turns, urgency, PII count, and escalation flag.", _JC("GenericObjectResponse")),
        ("/v3/pharma/ground", "groundV3Medicine", "Fuzzy-ground a medicine brand against the Bangladesh DGDA/MedEx catalog",
         "Matches an OCR or user-supplied medicine brand/strength query against the 87-entry DGDA/MedEx catalog.",
         "V3", _JC("V3PharmaGroundRequest"),
         "Matched DGDA medicine entry and confidence score.", _JC("V3PharmaGroundResponse")),
        ("/v3/prescription/explain", "explainV3Prescription", "Ground prescription JSON and generate spoken Bangladeshi Bangla instructions",
         "Grounds every medicine entry in a structured prescription payload against the DGDA catalog and generates patient-friendly spoken Bangla schedule text.",
         "V3", _JC("V3PrescriptionExplainRequest"),
         "Grounded medicine items and spoken Bangla explanation.", _JC("V3PrescriptionExplainResponse")),
        ("/v3/asr/error-anatomy", "analyzeV3AsrErrorAnatomy", "Analyze Bangla ASR WER/CER, Unicode noise delta, and linguistic diagnostics",
         "Accepts either a non-empty 'pairs' array of {'ref', 'hyp'} objects or single 'ref'/'hyp' strings and returns raw vs canonical WER, CER, S/D/I rates, nukta/chandrabindu/juktakkhor diagnostics, Banglish token F1, repetition bursts, and empty-hypothesis counts.",
         "V3", _JC("V3ErrorAnatomyRequest"),
         "Structured Bengali ASR error anatomy report.", _JC("V3ErrorAnatomyResponse")),
        ("/v3/audio/dictate", "dictateV3Audio", "Transcribe Bangla audio via Shobdo v3 OfflineDictationPipeline",
         "Accepts multipart/form-data (`file`), JSON (`audio_b64`, optional when `dry_run=true`), or raw WAV bytes with optional `tier`, `backend`, `spoken_punctuation`, `dedup`, `dry_run`, and `response_format` (`json`, `text`, `verbose_json`, `srt`, `vtt`).",
         "V3",
         {"multipart/form-data": {"schema": _REF("V3DictateMultipartRequest")},
          **_JC("V3DictateJsonRequest"), **_BC("audio/wav"), **_BC("application/octet-stream")},
         "Offline dictation result in JSON, plain text, SRT, or WebVTT.",
         {**_JC("V3DictateResponse"), "text/plain": {"schema": _S()}, "application/x-subrip": {"schema": _S()}, "text/vtt": {"schema": _S()}}),
        ("/v3/audio/cascade", "cascadeV3Audio", "Transcribe Bangla audio via confidence-gated Shobdo v3 CascadeRouter",
         "Runs fast mobile ASR first and escalates to flagship (+ optional ROVER word voting) when confidence falls below `threshold`. Supports `dry_run` for offline CI verification.",
         "V3",
         {"multipart/form-data": {"schema": _REF("V3CascadeMultipartRequest")},
          **_JC("V3CascadeJsonRequest"), **_BC("audio/wav"), **_BC("application/octet-stream")},
         "Cascade ASR routing result in JSON, plain text, SRT, or WebVTT.",
         {**_JC("V3CascadeResponse"), "text/plain": {"schema": _S()}, "application/x-subrip": {"schema": _S()}, "text/vtt": {"schema": _S()}}),
    )

    path_order = (
        "/health", "/v1/health", "/v1/models", "/v1/metrics", "/docs", "/v1/openapi.json",
        "/v1/audio/speech", "/v1/audio/speech/stream", "/v1/audio/transcriptions",
        "/v1/sense", "/v1/sense/stream", "/v1/ocr",
        "/v1/pipeline/speech-to-speech", "/v1/pipeline/ocr-to-speech", "/v1/pipelines/call-audit",
        "/v1/embeddings", "/v1/rag/index", "/v1/rag/query", "/v1/rerank",
        "/v1/guard/scan", "/v1/guard/redact", "/v1/vibe/analyze", "/v1/ocr/extract-document",
        "/v1/audio/enhance", "/v1/audio/diarize", "/v1/audio/verify",
        "/v1/bridge/embed", "/v1/bridge/search", "/v1/billing/pricing", "/v1/billing/usage",
        "/v3/status", "/v3/leaderboard", "/v3/pharma/ground", "/v3/prescription/explain", "/v3/asr/error-anatomy",
        "/v3/audio/dictate", "/v3/audio/cascade",
    )
    paths_map: dict[str, dict[str, Any]] = {}
    for p, op_id, summary, desc, tag, ok_desc, ok_content, params, err400 in get_specs:
        op: dict[str, Any] = {"operationId": op_id, "summary": summary, "description": desc, "tags": [tag]}
        if params:
            op["parameters"] = params
        op["responses"] = {"200": {"description": ok_desc, "content": ok_content}}
        if err400:
            op["responses"]["400"] = {"$ref": "#/components/responses/BadRequest"}
        paths_map[p] = {"get": op}
    for p, op_id, summary, desc, tag, req_content, ok_desc, ok_content in post_specs:
        paths_map[p] = {
            "post": {
                "operationId": op_id, "summary": summary, "description": desc, "tags": [tag],
                "requestBody": {"required": True, "content": req_content},
                "responses": {"200": {"description": ok_desc, "content": ok_content}, **_error_response_refs()},
            }
        }
    return {p: paths_map[p] for p in path_order}


def _transcription_req(multipart: bool) -> dict[str, Any]:
    t = lambda base: [base, "string"] if multipart else base
    d = lambda txt: {"description": txt} if multipart else {}
    props: dict[str, Any] = {
        **(
            {"file": {**_BIN("application/octet-stream"), "description": "Audio binary file part (16 kHz PCM16 WAV recommended)."}}
            if multipart
            else {"audio_b64": _B64("Base64-encoded audio payload (WAV recommended).", 1)}
        ),
        "model": _S(default="shobdo-ear", **d("ASR model identifier (e.g. shobdo-ear, shobdo-v3-asr-mobile, shobdo-v3-cascade, or whisper-1).")),
        "language": _S(default="bn", **d("ISO-639-1 language hint (default 'bn').")),
        "response_format": _S(enum=list(TRANSCRIPTION_RESPONSE_FORMATS), default="json", **d("Output format: 'json', 'text', 'verbose_json' (plus 'srt' and 'vtt' on v3 models).")),
        "dry_run": {"type": t("boolean"), "default": False, **d("Return deterministic offline v3 transcript without downloading model weights.")},
        "postprocess": {"type": t("boolean"), "default": True, **d("Enable Bangla NFC, spoken punctuation, and repetition-loop collapse on v3 routes.")},
        "tier": _S(enum=list(V3_DICTATION_TIERS), **d("Optional explicit Shobdo v3 dictation tier override.")),
        "threshold": {"type": t("number"), "minimum": 0.0, "maximum": 1.0, "default": 0.72, **d("Cascade escalation confidence threshold.")},
        "use_rover": {"type": t("boolean"), "default": True, **d("Blend escalated flagship and mobile drafts with ROVER word voting.")},
        "nbest_lm": {"type": t("boolean"), "description": "Enable opt-in two-pass N-best bigram LM rescoring ('true'/'false' or '1'/'0')." if multipart else "Enable opt-in two-pass N-best bigram LM rescoring."},
        "lm_weight": {"type": t("number"), "default": 0.10, **d("Finite LM score weight used when nbest_lm is enabled.")},
        "word_bonus": {"type": t("number"), "default": 0.20, **d("Finite per-word insertion bonus used when nbest_lm is enabled.")},
        "beam_size": {"type": t("integer"), "minimum": 1, **d("Optional positive CTC prefix beam size override.")},
        "sample_rate": {"type": t("integer"), "minimum": 1, "default": 16000, **d("Optional positive sample rate hint in Hz.")},
        "temperature": {"type": t("number"), "minimum": 0.0, **d("Accepted for OpenAI SDK compatibility (validated as finite >= 0).")},
        "prompt": _S(**d("Accepted for OpenAI SDK compatibility.")),
    }
    return _OBJ(props, ["file" if multipart else "audio_b64"])


def _build_schemas() -> dict[str, Any]:
    fam = _S(enum=["voice", "sense", "ear", "read"])
    model_fam = _S(enum=["voice", "sense", "ear", "read", "asr", "doc", "tts"])
    mod_shared = {
        "id": _S(), "owned_by": _S(), "family": model_fam, "variant": _S(),
        "bytes": _I(minimum=0), "on_disk": _B(), "under_30mb": _B(),
        "conv_integer_nodes": _I(minimum=0), "matmul_nbits_nodes": _I(minimum=0), "ready": _B(),
    }
    mrl_dims = [64, 128, 256, 384]
    echo_dims = [64, 128, 192]
    mods = ["text", "audio", "image"]
    return {
        "ErrorResponse": _OBJ({
            "error": _S(description="Human-readable error message."),
            "missing_engines": _A(_S(), description="Optional list of unloaded engines for pipeline 503 responses."),
        }, ["error"]),
        "HealthResponse": _OBJ(
            {"status": _S(const="ok"), "version": _S(), "schema_version": _S()},
            ["status", "version", "schema_version"],
        ),
        "V1HealthResponse": _OBJ({
            "status": _S(const="ok"), "version": _S(), "schema_version": _S(),
            "uptime_s": _N(minimum=0.0), "models_dir": _S(),
            "loaded_modalities": _A(fam), "available_artifacts": _I(minimum=0),
            "total_shipped_artifacts": _I(minimum=0), "loopback_only": _B(),
        }, ["status", "version", "schema_version", "uptime_s", "models_dir", "loaded_modalities", "available_artifacts", "total_shipped_artifacts", "loopback_only"]),
        "ModelArtifact": _OBJ({
            **mod_shared, "object": _S(const="model_artifact"), "file": _S(),
            "sha256": _S(pattern="^[0-9a-f]{64}$"), "expected_bytes": _I(minimum=0),
        }, ["id", "object", "owned_by", "family", "variant", "file", "sha256", "bytes", "expected_bytes", "on_disk", "under_30mb", "conv_integer_nodes", "matmul_nbits_nodes", "ready"]),
        "ModelEntry": _OBJ({
            **mod_shared, "object": _S(const="model"), "file": {"type": ["string", "null"]},
            "sha256": _S(), "total_bytes": _I(minimum=0), "artifacts": _A(_REF("ModelArtifact")),
            "tier": _S(), "hf_repo": _S(),
        }, ["id", "object", "owned_by", "family", "variant", "file", "sha256", "bytes", "total_bytes", "ready", "on_disk", "under_30mb", "conv_integer_nodes", "matmul_nbits_nodes", "artifacts"]),
        "ModelsListResponse": _OBJ({
            "object": _S(const="list"), "release_tag": _S(), "models_dir": _S(),
            "max_file_bytes": _I(minimum=1), "data": _A(_REF("ModelEntry")), "artifacts": _A(_REF("ModelArtifact")),
        }, ["object", "release_tag", "models_dir", "max_file_bytes", "data", "artifacts"]),
        "LatencyStats": _OBJ(
            {"count": _I(minimum=0), **{k: _N(minimum=0.0) for k in ("mean", "min", "max", "p50", "p95", "p99")}},
            ["count", "mean", "min", "max", "p50", "p95", "p99"],
        ),
        "EndpointMetrics": _OBJ({
            "requests": _I(minimum=0), "errors": _I(minimum=0),
            "status_codes": {"type": "object", "additionalProperties": _I(minimum=0)},
            "latency_sum_ms": _N(minimum=0.0), "latency_ms": _REF("LatencyStats"),
        }, ["requests", "errors", "status_codes", "latency_sum_ms", "latency_ms"]),
        "MetricsSnapshot": _OBJ({
            "status": _S(const="ok"), "version": _S(), "schema_version": _S(),
            "uptime_s": _N(minimum=0.0), "ring_size": _I(minimum=1),
            "total_requests": _I(minimum=0), "total_errors": _I(minimum=0),
            "endpoints": {"type": "object", "additionalProperties": _REF("EndpointMetrics")},
        }, ["status", "version", "schema_version", "uptime_s", "ring_size", "total_requests", "total_errors", "endpoints"]),
        "SpeechRequest": _OBJ({
            "model": _S(default="shobdo-voice", description="Model identifier (accepted for OpenAI SDK drop-in compatibility)."),
            "input": _S(minLength=1, description="Bangla text or SSML-Lite markup to synthesize."),
            "voice": _S(default="female", description="Speaker ID or alias (female, male, in_female, in_male, bd_female, bd_male, bn-IN, bn-BD)."),
            "speed": _N(exclusiveMinimum=0.0, default=1.0, description="Speaking rate multiplier."),
            "pitch_shift": _N(description="Optional F0 pitch shift adjustment."),
            "pitch_range": _N(description="Optional F0 pitch range scale."),
            "response_format": _S(enum=["wav"], default="wav"),
        }, ["input"]),
        "TranscriptionMultipartRequest": _transcription_req(True),
        "TranscriptionJsonRequest": _transcription_req(False),
        "TranscriptionNBestHypothesis": _OBJ({
            "text": _S(), "acoustic_score": _N(), "lm_score": _N(), "word_count": _I(minimum=0), "total_score": _N(),
        }, ["text"], additionalProperties=True),
        "TranscriptionResponse": _OBJ({
            "text": _S(description="Transcribed Bangla text."),
            "language": _S(description="Detected or requested language code."),
            "model": _S(), "nbest_lm": _B(), "lm_rescored": _B(),
        }, ["text", "language"]),
        "TranscriptionVerboseResponse": _OBJ({
            "task": _S(const="transcribe"), "language": _S(), "duration": _N(minimum=0.0),
            "text": _S(), "model": _S(), "audio_bytes": _I(minimum=0), "lm_rescored": _B(),
            "segments": _A({"type": "object", "additionalProperties": True}),
            "filename": _S(), "nbest_lm": _B(), "lm_weight": _N(), "word_bonus": _N(),
            "beam_size": _I(minimum=1), "nbest": _A(_REF("TranscriptionNBestHypothesis")),
        }, ["task", "language", "duration", "text", "model", "audio_bytes", "lm_rescored", "segments"]),
        "SenseRequest": _OBJ({
            "text": _S(description="Input Bangla, Banglish, or code-mixed text."),
            "mode": _S(enum=list(SENSE_MODES), default="<bn>"),
            "beam_size": _I(minimum=1), "max_new_tokens": _I(minimum=1),
        }, ["text"]),
        "SenseResponse": _OBJ({"output": _S(), "mode": _S()}, ["output", "mode"]),
        "OcrJsonRequest": _OBJ({"image_b64": _B64("Base64-encoded PNG, JPEG, or WebP image bytes.", 1)}, ["image_b64"]),
        "OcrLine": _OBJ({
            "text": _S(), "conf": _N(minimum=0.0, maximum=1.0),
            "box": _A(_N(), minItems=4, maxItems=4),
        }, ["text"], additionalProperties=True),
        "OcrResponse": _OBJ({"lines": _A(_REF("OcrLine")), "text": _S()}, ["lines", "text"]),
        "RepairDecision": _OBJ({
            "accepted": _B(), "applied": _B(), "reason": _S(),
            "mode": {"type": ["string", "null"]}, "confidence": {"type": ["number", "null"]},
        }, additionalProperties=True),
        "SpeechToSpeechRequest": _OBJ({
            "audio_b64": _B64(min_len=1), "sample_rate": _I(minimum=1, default=16000),
            "sense_mode": {"type": ["string", "null"], "default": "<mix>"},
            "voice": _S(minLength=1, default="female"), "speed": _N(exclusiveMinimum=0.0, default=1.0),
            "use_repair_guard": _B(default=True), "response_format": _S(enum=["json", "wav"], default="json"),
        }, ["audio_b64"]),
        "SpeechToSpeechResponse": _OBJ({
            "ear_text": _S(), "sense_text": _S(), "sample_rate": _I(minimum=1),
            "audio_wav_b64": _B64(), "audio_bytes": _I(minimum=0), "sense_loaded": _B(),
            "repair_decision": _REF("RepairDecision"),
        }, ["ear_text", "sense_text", "sample_rate", "audio_wav_b64", "audio_bytes", "sense_loaded"]),
        "OcrToSpeechRequest": _OBJ({
            "image_b64": _B64(min_len=1), "sense_mode": {"type": ["string", "null"], "default": "<fix>"},
            "conf_threshold": _N(minimum=0.0, maximum=1.0, default=0.92),
            "voice": _S(minLength=1, default="female"), "speed": _N(exclusiveMinimum=0.0, default=1.0),
            "force_sense": _B(default=False), "use_repair_guard": _B(default=True),
            "response_format": _S(enum=["json", "wav"], default="json"),
        }, ["image_b64"]),
        "OcrToSpeechResponse": _OBJ({
            "lines": _A(_REF("OcrLine")), "raw_text": _S(), "text": _S(),
            "sample_rate": _I(minimum=1), "audio_wav_b64": _B64(),
            "audio_bytes": _I(minimum=0), "sense_loaded": _B(),
            "repair_decisions": _A(_REF("RepairDecision")), "repair_decision": _REF("RepairDecision"),
        }, ["lines", "raw_text", "text", "sample_rate", "audio_wav_b64", "audio_bytes", "sense_loaded"]),
        "GenericObjectResponse": {"type": "object", "additionalProperties": True},
        "EmbeddingsRequest": _OBJ({
            "input": {"type": ["string", "array"], "items": _S()},
            "dim": _I(enum=mrl_dims, default=384), "binary": _B(default=False),
        }, ["input"]),
        "EmbeddingsResponse": _OBJ({
            "object": _S(const="list"), "model": _S(), "dim": _I(),
            "binary": _B(), "fallback_mode": _B(),
            "data": _A({"type": "object"}), "usage": {"type": "object"},
        }, ["object", "model", "dim", "data"]),
        "RagIndexRequest": _OBJ({
            "documents": _A({"type": ["string", "object"]}), "reset": _B(default=False),
        }, ["documents"]),
        "RagQueryRequest": _OBJ({
            "query": _S(minLength=1), "top_k": _I(minimum=1, default=5),
            "dim": _I(enum=mrl_dims, default=384), "alpha": _N(minimum=0.0, maximum=1.0, default=0.5),
            "mode": _S(enum=["hybrid", "dense", "bm25", "binary"], default="hybrid"),
            "use_binary_shortlist": {"type": ["boolean", "null"], "default": False},
        }, ["query"]),
        "GuardScanRequest": _OBJ({"text": _S(), "texts": _A(_S())}),
        "GuardRedactRequest": _OBJ({"text": _S(), "mask_format": _S(default="[REDACTED:{type}]")}, ["text"]),
        "DocExtractRequest": _OBJ({
            "text": _S(), "lines": _A({"type": ["string", "object"]}),
            "image_b64": _B64(), "redact": _B(default=False),
        }),
        "AudioEnhanceRequest": _OBJ({
            "audio_b64": _B64(), "sample_rate": _I(minimum=8000, default=16000),
            "response_format": _S(enum=["json", "wav"], default="json"),
        }, ["audio_b64"]),
        "AudioDiarizeRequest": _OBJ({
            "audio_b64": _B64(), "sample_rate": _I(minimum=8000, default=16000),
            "dim": _I(enum=echo_dims, default=192), "transcribe": _B(default=False),
            "cluster_threshold": {"type": ["number", "null"]}, "max_speakers": _I(minimum=1, default=6),
        }, ["audio_b64"]),
        "AudioVerifyRequest": _OBJ({
            "audio_a_b64": _B64(), "audio_b_b64": _B64(),
            "sample_rate": _I(minimum=8000, default=16000), "dim": _I(enum=echo_dims, default=192),
            "threshold": {"type": ["number", "null"]},
        }, ["audio_a_b64", "audio_b_b64"]),
        "BridgeEmbedRequest": _OBJ({
            "modality": _S(enum=mods, default="text"), "text": _S(), "texts": _A(_S()),
            "audio_b64": _B64(), "image_b64": _B64(),
            "sample_rate": _I(minimum=8000, default=16000), "dim": _I(enum=mrl_dims, default=384),
            "binary": _B(default=False),
        }),
        "BridgeSearchRequest": _OBJ({
            "query_modality": _S(enum=mods, default="text"), "candidate_modality": _S(enum=mods, default="text"),
            "query_text": _S(), "query_audio_b64": _B64(), "query_image_b64": _B64(),
            "candidates": _A({"type": ["string", "object"]}), "top_k": _I(minimum=1, default=5),
            "dim": _I(enum=mrl_dims, default=384), "sample_rate": _I(minimum=8000, default=16000),
        }, ["candidates"]),
        "VibeAnalyzeRequest": _OBJ({"text": _S(), "texts": _A(_S())}),
        "RerankRequest": _OBJ({
            "query": _S(minLength=1), "documents": _A(_S()), "docs": _A(_S()),
            "top_k": _I(minimum=1, default=10),
        }, ["query"]),
        "RerankResultItem": _OBJ({
            "index": _I(minimum=0), "doc": _S(), "score": _N(), "prob": _N(minimum=0.0, maximum=1.0),
        }, ["index", "doc", "score", "prob"]),
        "RerankResponse": _OBJ({
            "object": _S(const="list"), "model": _S(), "query": _S(),
            "top_k": _I(minimum=1), "fallback_mode": _B(),
            "results": _A(_REF("RerankResultItem")),
        }, ["object", "model", "query", "top_k", "fallback_mode", "results"]),
        "CallAuditRequest": _OBJ({
            "audio_b64": _B64(min_len=1), "sample_rate": _I(minimum=8000, default=16000),
            "max_speakers": _I(minimum=1, default=6),
        }, ["audio_b64"]),
        "V3StatusResponse": _OBJ({
            "status": _S(const="ok"), "version": _S(),
            "hf_repos": {"type": "object", "additionalProperties": _S()},
            "backends": {"type": "object", "additionalProperties": _B()},
            "dgda_catalog_count": _I(minimum=0),
            "loaded_models": {"type": "object", "additionalProperties": _B()},
            "dry_run": _B(),
        }, ["status", "version", "hf_repos", "backends", "dgda_catalog_count", "loaded_models"]),
        "V3PharmaGroundRequest": _OBJ({
            "name": _S(minLength=1, description="Medicine brand or strength query."),
            "brand": _S(minLength=1, description="Alias for 'name'."),
            "query": _S(minLength=1, description="Alias for 'name'."),
        }),
        "V3MedicineEntry": _OBJ({
            "brand": _S(), "generic": _S(), "strength": _S(), "form": _S(),
        }, ["brand", "generic", "strength", "form"]),
        "V3PharmaGroundResponse": _OBJ({
            "matched": _B(), "confidence": _N(minimum=0.0, maximum=1.0),
            "query": _S(), "entry": {"oneOf": [_REF("V3MedicineEntry"), {"type": "null"}]},
            "catalog_count": _I(minimum=0),
        }, ["matched", "confidence", "query", "entry"]),
        "V3PrescriptionMedicineInput": _OBJ({
            "brand": _S(), "name": _S(), "generic": _S(), "strength": _S(),
            "form": _S(), "dosage": _S(), "timing": _S(), "duration": _S(),
        }, additionalProperties=True),
        "V3PrescriptionExplainRequest": _OBJ({
            "doc_type": _S(default="prescription"),
            "medicines": _A(_REF("V3PrescriptionMedicineInput")),
        }, ["medicines"], additionalProperties=True),
        "V3PrescriptionExplainResponse": _OBJ({
            "status": _S(const="ok"), "doc_type": _S(),
            "medicine_count": _I(minimum=0), "matched_count": _I(minimum=0),
            "medicines": _A({"type": "object", "additionalProperties": True}),
            "spoken_bangla": _S(),
        }, ["status", "doc_type", "medicine_count", "matched_count", "medicines", "spoken_bangla"]),
        "V3LeaderboardResponse": _OBJ({
            "status": _S(const="ok"),
            "sources": {"type": "object", "additionalProperties": _B()},
            "total_experiments": _I(minimum=0),
            "updated_at_utc": {"type": ["string", "null"]},
            "track_bests": {"type": "object", "additionalProperties": {"type": "object", "additionalProperties": True}},
            "pareto_frontier": _A({"type": "object", "additionalProperties": True}),
            "sota_comparison": {"type": "object", "additionalProperties": True},
        }, ["status", "sources", "total_experiments", "track_bests", "pareto_frontier", "sota_comparison"]),
        "V3ErrorAnatomyPair": _OBJ({
            "ref": _S(), "hyp": _S(),
        }, ["ref", "hyp"]),
        "V3ErrorAnatomyRequest": _OBJ({
            "pairs": _A(_REF("V3ErrorAnatomyPair")),
            "ref": _S(),
            "hyp": _S(),
            "split_name": _S(default="custom"),
        }),
        "V3ErrorAnatomyResponse": _OBJ({
            "split_name": _S(),
            "n_clips": _I(minimum=0),
            "raw_wer_pct": _N(),
            "canonical_wer_pct": _N(),
            "unicode_noise_delta_pp": _N(),
            "cer_pct": _N(),
            "sub_rate_pct": _N(),
            "del_rate_pct": _N(),
            "ins_rate_pct": _N(),
            "nukta_confusion_count": _I(minimum=0),
            "chandrabindu_drop_count": _I(minimum=0),
            "juktakkhor_accuracy_pct": {"type": ["number", "null"]},
            "juktakkhor_total": _I(minimum=0),
            "banglish_token_f1": {"type": ["number", "null"]},
            "banglish_ref_tokens": _I(minimum=0),
            "banglish_hyp_tokens": _I(minimum=0),
            "repetition_burst_clips": _I(minimum=0),
            "empty_hyp_clips": _I(minimum=0),
        }, [
            "split_name", "n_clips", "raw_wer_pct", "canonical_wer_pct",
            "unicode_noise_delta_pp", "cer_pct", "sub_rate_pct", "del_rate_pct",
            "ins_rate_pct", "nukta_confusion_count", "chandrabindu_drop_count",
            "juktakkhor_accuracy_pct", "banglish_token_f1", "repetition_burst_clips",
            "empty_hyp_clips",
        ]),
        "V3DictateMultipartRequest": _OBJ({
            "file": {**_BIN("application/octet-stream"), "description": "Audio binary file part (16 kHz PCM16 WAV recommended)."},
            "tier": _S(enum=list(V3_DICTATION_TIERS), default="mobile-q5_0"),
            "backend": _S(enum=["auto", "whisper-cli", "faster-whisper", "onnx-ctc"], default="auto"),
            "spoken_punctuation": {"type": ["boolean", "string"], "default": True},
            "dedup": {"type": ["boolean", "string"], "default": True},
            "postprocess": {"type": ["boolean", "string"], "default": True},
            "dry_run": {"type": ["boolean", "string"], "default": False},
            "expected_sha256": _S(),
            "response_format": _S(enum=list(TRANSCRIPTION_RESPONSE_FORMATS), default="json"),
        }),
        "V3DictateJsonRequest": _OBJ({
            "audio_b64": _B64("Optional when dry_run=true; required for live inference.", 1),
            "tier": _S(enum=list(V3_DICTATION_TIERS), default="mobile-q5_0"),
            "backend": _S(enum=["auto", "whisper-cli", "faster-whisper", "onnx-ctc"], default="auto"),
            "spoken_punctuation": _B(default=True),
            "dedup": _B(default=True),
            "postprocess": _B(default=True),
            "dry_run": _B(default=False),
            "expected_sha256": _S(),
            "response_format": _S(enum=list(TRANSCRIPTION_RESPONSE_FORMATS), default="json"),
        }),
        "V3DictateResponse": _OBJ({
            "status": _S(const="ok"), "dry_run": _B(), "text": _S(), "raw_text": _S(),
            "segments": _A({"type": "object", "additionalProperties": True}),
            "backend": _S(), "tier": _S(), "duration_s": _N(minimum=0.0),
            "sha256_verified": _B(), "audio_bytes": _I(minimum=0), "filename": _S(),
        }, ["status", "dry_run", "text", "raw_text", "segments", "backend", "tier", "duration_s", "sha256_verified", "audio_bytes"]),
        "V3CascadeMultipartRequest": _OBJ({
            "file": {**_BIN("application/octet-stream"), "description": "Audio binary file part (16 kHz PCM16 WAV recommended)."},
            "threshold": {"type": ["number", "string"], "default": 0.72},
            "use_rover": {"type": ["boolean", "string"], "default": True},
            "postprocess": {"type": ["boolean", "string"], "default": False},
            "dry_run": {"type": ["boolean", "string"], "default": False},
            "draft_override": _S(),
            "flagship_override": _S(),
            "response_format": _S(enum=list(TRANSCRIPTION_RESPONSE_FORMATS), default="json"),
        }),
        "V3CascadeJsonRequest": _OBJ({
            "audio_b64": _B64("Optional when dry_run=true; required for live inference.", 1),
            "threshold": _N(minimum=0.0, maximum=1.0, default=0.72),
            "use_rover": _B(default=True),
            "postprocess": _B(default=False),
            "dry_run": _B(default=False),
            "draft_override": _S(),
            "flagship_override": _S(),
            "response_format": _S(enum=list(TRANSCRIPTION_RESPONSE_FORMATS), default="json"),
        }),
        "V3CascadeResponse": _OBJ({
            "text": _S(), "tier_used": _S(enum=["mobile", "flagship"]),
            "escalated": _B(), "confidence": _N(minimum=0.0, maximum=1.0),
            "threshold": _N(minimum=0.0, maximum=1.0), "draft_text": _S(),
            "flagship_text": {"type": ["string", "null"]}, "final_text": _S(),
            "estimated_speedup_x": _N(minimum=0.0), "latency_ms": _N(minimum=0.0),
            "dry_run": _B(), "audio_bytes": _I(minimum=0), "filename": _S(),
        }, ["text", "tier_used", "escalated", "confidence", "threshold", "draft_text", "flagship_text", "final_text", "estimated_speedup_x", "latency_ms", "dry_run", "audio_bytes"]),
    }


def build_openapi_spec() -> dict[str, Any]:
    """Build the canonical OpenAPI 3.1.0 document covering all `shobdo serve` routes."""
    tags = (
        ("Health", "Liveness and loaded modality readiness probes."),
        ("Models", "OpenAI-compatible model listing and ONNX shard inventory."),
        ("Observability", "In-memory ring-buffer latency metrics in JSON or Prometheus format."),
        ("Metadata", "Machine-readable OpenAPI 3.1.0 contract discovery."),
        ("Audio", "OpenAI-compatible Bangla TTS and streaming/multipart ASR."),
        ("Text", "Multi-task Bangla Sense transliteration, repair, and dialect routing."),
        ("Vision", "Local Bangla document OCR line detection and recognition."),
        ("Pipelines", "End-to-end multimodal speech-to-speech and OCR-to-speech chains."),
        ("Retrieval", "Matryoshka + 1-bit binary multilingual embeddings and hybrid BM25+Dense RAG."),
        ("Safety", "Zero-cloud Bangla/Banglish prompt-injection defense and PII redaction."),
        ("Billing", "Multi-tenant USD/BDT plan tiers and metered API usage analytics."),
        ("V3", "Shobdo v3 GPU runtime metadata, Bangladesh DGDA medicine grounding, and prescription explanation."),
    )
    err_resps = {
        "BadRequest": "Malformed request framing, invalid multipart/JSON payload, or failed parameter validation.",
        "PayloadTooLarge": "Request payload exceeds the hard 25 MB (26,214,400 byte) cap.",
        "ServiceUnavailable": "Required ONNX engine or model artifact is not loaded or unavailable.",
    }
    return {
        "openapi": OPENAPI_VERSION,
        "jsonSchemaDialect": "https://spec.openapis.org/oas/3.1/dialect/base",
        "info": {
            "title": "Shobdo Local Inference API",
            "summary": "Zero-dependency OpenAI-compatible local HTTP API for Bangla Speech, Text, ASR, and OCR.",
            "description": (
                "Local loopback-first HTTP inference API served by `shobdo serve` "
                "(default 127.0.0.1:8080) with a fail-closed 25 MB (26,214,400 byte) "
                "request cap (HTTP 413), OpenAI drop-in TTS and multipart ASR endpoints, "
                "multi-task Bangla Sense, Read OCR, calibrated multimodal pipelines, and "
                "Prometheus/JSON observability."
            ),
            "version": __version__,
            "x-model-schema-version": __model_schema_version__,
            "x-max-request-bytes": DEFAULT_MAX_REQUEST_BYTES,
            "license": {"name": "Apache-2.0", "identifier": "Apache-2.0"},
        },
        "servers": [{
            "url": "http://127.0.0.1:8080",
            "description": "Default loopback-only local Shobdo server (`shobdo serve`)",
        }],
        "tags": [{"name": n, "description": d} for n, d in tags],
        "paths": _build_paths(),
        "components": {
            "responses": {k: {"description": v, "content": _JC("ErrorResponse")} for k, v in err_resps.items()},
            "schemas": _build_schemas(),
        },
    }


def render_openapi_json(spec: dict[str, Any] | None = None) -> str:
    """Serialize the OpenAPI 3.1.0 spec to deterministic sorted-key UTF-8 JSON."""
    payload = build_openapi_spec() if spec is None else spec
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m shobdo.openapi_spec",
        description="Generate or verify the deterministic Shobdo OpenAPI 3.1.0 JSON specification.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help=f"Write deterministic OpenAPI 3.1.0 JSON to --output (default: {DEFAULT_OPENAPI_PATH}).")
    mode.add_argument("--check", action="store_true", help="Exit 0 iff --output exactly matches the generated OpenAPI 3.1.0 JSON.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OPENAPI_PATH, help="Target OpenAPI JSON path (default: docs/openapi.v1.json).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    rendered = render_openapi_json()
    target: Path = args.output
    if args.write:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
        print(f"Wrote OpenAPI {OPENAPI_VERSION} spec ({len(rendered.encode('utf-8'))} bytes) to {target}")
        return 0
    if args.check:
        if not target.is_file():
            print(f"OpenAPI spec file not found: {target}", file=sys.stderr)
            return 1
        if target.read_text(encoding="utf-8") != rendered:
            print(f"OpenAPI spec drift detected in {target}. Run `python3 -m shobdo.openapi_spec --write` to regenerate.", file=sys.stderr)
            return 1
        print(f"OpenAPI {OPENAPI_VERSION} spec up to date: {target}")
        return 0
    sys.stdout.write(rendered)
    return 0


__all__ = [
    "DEFAULT_MAX_REQUEST_BYTES",
    "DEFAULT_OPENAPI_PATH",
    "OPENAPI_VERSION",
    "SENSE_MODES",
    "TRANSCRIPTION_RESPONSE_FORMATS",
    "build_openapi_spec",
    "main",
    "render_openapi_json",
]

if __name__ == "__main__":
    raise SystemExit(main())
