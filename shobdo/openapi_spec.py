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
    "<bn>",
    "<fix>",
    "<mix>",
    "<dialect>",
    "<punct>",
    "<norm>",
    "<register>",
    "<roman>",
    "<en>",
    "<g2p>",
)

TRANSCRIPTION_RESPONSE_FORMATS: tuple[str, ...] = ("json", "text", "verbose_json")


def _error_response_refs() -> dict[str, Any]:
    return {
        "400": {"$ref": "#/components/responses/BadRequest"},
        "413": {"$ref": "#/components/responses/PayloadTooLarge"},
        "503": {"$ref": "#/components/responses/ServiceUnavailable"},
    }


def build_openapi_spec() -> dict[str, Any]:
    """Build the canonical OpenAPI 3.1.0 document covering all `shobdo serve` routes."""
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
            "license": {
                "name": "Apache-2.0",
                "identifier": "Apache-2.0",
            },
        },
        "servers": [
            {
                "url": "http://127.0.0.1:8080",
                "description": "Default loopback-only local Shobdo server (`shobdo serve`)",
            }
        ],
        "tags": [
            {"name": "Health", "description": "Liveness and loaded modality readiness probes."},
            {"name": "Models", "description": "OpenAI-compatible model listing and ONNX shard inventory."},
            {"name": "Observability", "description": "In-memory ring-buffer latency metrics in JSON or Prometheus format."},
            {"name": "Metadata", "description": "Machine-readable OpenAPI 3.1.0 contract discovery."},
            {"name": "Audio", "description": "OpenAI-compatible Bangla TTS and streaming/multipart ASR."},
            {"name": "Text", "description": "Multi-task Bangla Sense transliteration, repair, and dialect routing."},
            {"name": "Vision", "description": "Local Bangla document OCR line detection and recognition."},
            {"name": "Pipelines", "description": "End-to-end multimodal speech-to-speech and OCR-to-speech chains."},
            {"name": "Retrieval", "description": "Matryoshka + 1-bit binary multilingual embeddings and hybrid BM25+Dense RAG."},
            {"name": "Safety", "description": "Zero-cloud Bangla/Banglish prompt-injection defense and PII redaction."},
            {"name": "Billing", "description": "Multi-tenant USD/BDT plan tiers and metered API usage analytics."},
        ],
        "paths": {
            "/health": {
                "get": {
                    "operationId": "getHealth",
                    "summary": "Legacy liveness probe",
                    "description": "Minimal liveness check returning service status, package version, and model schema version.",
                    "tags": ["Health"],
                    "responses": {
                        "200": {
                            "description": "Server is alive.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/HealthResponse"},
                                }
                            },
                        }
                    },
                }
            },
            "/v1/health": {
                "get": {
                    "operationId": "getV1Health",
                    "summary": "Detailed readiness and model-store probe",
                    "description": "Returns uptime, resolved models directory, loaded modality engines, on-disk artifact counts, and loopback binding status.",
                    "tags": ["Health"],
                    "responses": {
                        "200": {
                            "description": "Server readiness summary.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/V1HealthResponse"},
                                }
                            },
                        }
                    },
                }
            },
            "/v1/models": {
                "get": {
                    "operationId": "listModels",
                    "summary": "List shipped Shobdo modalities and ONNX shards",
                    "description": "OpenAI-compatible model catalog enriched with SHA-256 digests, byte sizes, on-disk presence, and INT8 edge compliance metadata.",
                    "tags": ["Models"],
                    "responses": {
                        "200": {
                            "description": "Model catalog response.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/ModelsListResponse"},
                                }
                            },
                        }
                    },
                }
            },
            "/v1/metrics": {
                "get": {
                    "operationId": "getMetrics",
                    "summary": "Read server request metrics",
                    "description": "Returns bounded ring-buffer request counts, error totals, status histograms, and p50/p95/p99 latencies as JSON or Prometheus text exposition.",
                    "tags": ["Observability"],
                    "parameters": [
                        {
                            "name": "format",
                            "in": "query",
                            "required": False,
                            "description": "Metrics output format (`json` or `prometheus`).",
                            "schema": {
                                "type": "string",
                                "enum": ["json", "prometheus"],
                                "default": "json",
                            },
                        }
                    ],
                    "responses": {
                        "200": {
                            "description": "Metrics snapshot in JSON or Prometheus exposition format.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/MetricsSnapshot"},
                                },
                                "text/plain; version=0.0.4; charset=utf-8": {
                                    "schema": {"type": "string"},
                                },
                            },
                        },
                        "400": {"$ref": "#/components/responses/BadRequest"},
                    },
                }
            },
            "/docs": {
                "get": {
                    "operationId": "getApiDocsExplorer",
                    "summary": "Interactive offline OpenAPI 3.1.0 API explorer (HTML)",
                    "description": "Serves a zero-CDN, zero-innerHTML dark-obsidian HTML explorer for inspecting live /v1/health, /v1/models, /v1/metrics, and /v1/openapi.json routes.",
                    "tags": ["Metadata"],
                    "responses": {
                        "200": {
                            "description": "Self-contained HTML API explorer page.",
                            "content": {
                                "text/html; charset=utf-8": {
                                    "schema": {"type": "string"},
                                }
                            },
                        }
                    },
                }
            },
            "/v1/openapi.json": {
                "get": {
                    "operationId": "getOpenApiSpec",
                    "summary": "Fetch live OpenAPI 3.1.0 specification",
                    "description": "Returns the canonical OpenAPI 3.1.0 JSON schema matching `docs/openapi.v1.json`.",
                    "tags": ["Metadata"],
                    "responses": {
                        "200": {
                            "description": "OpenAPI 3.1.0 JSON document.",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "additionalProperties": True,
                                    }
                                }
                            },
                        }
                    },
                }
            },
            "/v1/audio/speech": {
                "post": {
                    "operationId": "createSpeech",
                    "summary": "Synthesize Bangla speech audio (OpenAI-compatible TTS)",
                    "description": "Generates 24 kHz PCM16 WAV audio from Bangla text using Shobdo Voice.",
                    "tags": ["Audio"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/SpeechRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Synthesized PCM16 WAV audio bytes.",
                            "content": {
                                "audio/wav": {
                                    "schema": {
                                        "type": "string",
                                        "format": "binary",
                                        "contentMediaType": "audio/wav",
                                    }
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/audio/speech/stream": {
                "post": {
                    "operationId": "createSpeechStream",
                    "summary": "Stream sentence-segmented Bangla speech over SSE (text/event-stream)",
                    "description": "Splits Bangla/Banglish input into natural sentences and streams base64 WAV or PCM16 audio_chunk SSE frames plus a terminal done frame for low time-to-first-audio.",
                    "tags": ["Audio"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/SpeechRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Server-Sent Events stream of audio_chunk and done frames.",
                            "content": {
                                "text/event-stream; charset=utf-8": {
                                    "schema": {"type": "string"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/audio/transcriptions": {
                "post": {
                    "operationId": "createTranscription",
                    "summary": "Transcribe Bangla speech audio (OpenAI-compatible ASR)",
                    "description": (
                        "Accepts OpenAI drop-in `multipart/form-data` uploads (`file` plus optional "
                        "`model`, `language`, `response_format`, `nbest_lm`, `lm_weight`, `word_bonus`), "
                        "JSON (`audio_b64`), or raw audio bytes (`audio/wav`, `application/octet-stream`)."
                    ),
                    "tags": ["Audio"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "multipart/form-data": {
                                "schema": {"$ref": "#/components/schemas/TranscriptionMultipartRequest"},
                            },
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/TranscriptionJsonRequest"},
                            },
                            "audio/wav": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "audio/wav",
                                }
                            },
                            "application/octet-stream": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "application/octet-stream",
                                }
                            },
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Transcription result in JSON, verbose JSON, or plain UTF-8 text.",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "oneOf": [
                                            {"$ref": "#/components/schemas/TranscriptionResponse"},
                                            {"$ref": "#/components/schemas/TranscriptionVerboseResponse"},
                                        ]
                                    }
                                },
                                "text/plain": {
                                    "schema": {"type": "string"},
                                },
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/sense": {
                "post": {
                    "operationId": "runSense",
                    "summary": "Run Shobdo Sense multi-task Bangla text model",
                    "description": "Executes transliteration, OCR/ASR repair, code-mix normalization, dialect standardization, punctuation, or G2P.",
                    "tags": ["Text"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/SenseRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Transformed text output.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/SenseResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/sense/stream": {
                "post": {
                    "operationId": "runSenseStream",
                    "summary": "Stream long-text Shobdo Sense output over SSE (text/event-stream)",
                    "description": "Splits long Bangla/Banglish documents into overlap-aware chunks, streams each chunk SSE event live, and emits a Myers-merged done event.",
                    "tags": ["Text"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/SenseRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Server-Sent Events stream of chunk and done frames.",
                            "content": {
                                "text/event-stream; charset=utf-8": {
                                    "schema": {"type": "string"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/ocr": {
                "post": {
                    "operationId": "runOcr",
                    "summary": "Recognize Bangla text lines from an image",
                    "description": "Accepts JSON with base64 `image_b64` or raw image bytes (`image/png`, `image/jpeg`, `image/webp`, `application/octet-stream`).",
                    "tags": ["Vision"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/OcrJsonRequest"},
                            },
                            "image/png": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "image/png",
                                }
                            },
                            "image/jpeg": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "image/jpeg",
                                }
                            },
                            "image/webp": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "image/webp",
                                }
                            },
                            "application/octet-stream": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "application/octet-stream",
                                }
                            },
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Detected lines and joined Bangla text.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/OcrResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/pipeline/speech-to-speech": {
                "post": {
                    "operationId": "runSpeechToSpeechPipeline",
                    "summary": "Run Ear -> CalibratedRepairGuard -> Sense -> Voice pipeline",
                    "description": "Transcribes input audio, optionally normalizes or repairs text with Sense and CalibratedRepairGuard, and synthesizes 24 kHz WAV speech.",
                    "tags": ["Pipelines"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/SpeechToSpeechRequest"},
                            },
                            "audio/wav": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "audio/wav",
                                }
                            },
                            "application/octet-stream": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "application/octet-stream",
                                }
                            },
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Structured pipeline output JSON or raw WAV audio.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/SpeechToSpeechResponse"},
                                },
                                "audio/wav": {
                                    "schema": {
                                        "type": "string",
                                        "format": "binary",
                                        "contentMediaType": "audio/wav",
                                    }
                                },
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/pipeline/ocr-to-speech": {
                "post": {
                    "operationId": "runOcrToSpeechPipeline",
                    "summary": "Run Read -> CalibratedRepairGuard -> Sense -> Voice pipeline",
                    "description": "Extracts text lines from an image, applies confidence/NFC-gated repair when enabled, and synthesizes 24 kHz WAV speech.",
                    "tags": ["Pipelines"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/OcrToSpeechRequest"},
                            },
                            "image/png": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "image/png",
                                }
                            },
                            "application/octet-stream": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "application/octet-stream",
                                }
                            },
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Structured OCR-to-speech output JSON or raw WAV audio.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/OcrToSpeechResponse"},
                                },
                                "audio/wav": {
                                    "schema": {
                                        "type": "string",
                                        "format": "binary",
                                        "contentMediaType": "audio/wav",
                                    }
                                },
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/embeddings": {
                "post": {
                    "operationId": "createEmbeddings",
                    "summary": "Generate Bangla/Banglish/English Matryoshka embeddings",
                    "description": "Encodes text into 64/128/256/384-d L2-normalized floats or 1-bit packed binary hex strings.",
                    "tags": ["Retrieval"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/EmbeddingsRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Embedding vectors in OpenAI list format.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/EmbeddingsResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/rag/index": {
                "post": {
                    "operationId": "indexRagDocuments",
                    "summary": "Index documents into the Hybrid Bangla/Banglish RAG store",
                    "description": "Indexes strings or document records with Bangla BM25 + Matryoshka dense and 1-bit binary vectors.",
                    "tags": ["Retrieval"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/RagIndexRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Document indexing summary.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GenericObjectResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/rag/query": {
                "post": {
                    "operationId": "queryRagDocuments",
                    "summary": "Search indexed Bangla/Banglish documents via Hybrid BM25+Dense RRF",
                    "description": "Retrieves top-k ranked documents using hybrid RRF, dense MRL, BM25, or binary shortlist search.",
                    "tags": ["Retrieval"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/RagQueryRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Ranked retrieval results.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GenericObjectResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/guard/scan": {
                "post": {
                    "operationId": "guardScanText",
                    "summary": "Scan text for Bangla/Banglish prompt injection, PII, safety, and intent",
                    "description": "Runs hybrid Shobdo Guard safety, prompt-injection, PII span, and intent classification.",
                    "tags": ["Safety"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/GuardScanRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Structured safety and PII scan output.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GenericObjectResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/guard/redact": {
                "post": {
                    "operationId": "guardRedactPii",
                    "summary": "Redact BD/IN NID, phone, wallet, bank IBAN, email, and dates",
                    "description": "Replaces detected PII spans across ASCII and Bengali digits with configurable placeholders.",
                    "tags": ["Safety"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/GuardRedactRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Redacted text and detected PII spans.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GenericObjectResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/ocr/extract-document": {
                "post": {
                    "operationId": "extractStructuredDocument",
                    "summary": "Extract structured KYC, BD/IN NID, and Bangla Invoice JSON",
                    "description": "Runs Read OCR, Sense repair, and Guard PII parsing to emit typed document fields and reconciliation.",
                    "tags": ["Vision"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/DocExtractRequest"},
                            },
                            "application/octet-stream": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "application/octet-stream",
                                }
                            },
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Structured document extraction JSON.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GenericObjectResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/audio/enhance": {
                "post": {
                    "operationId": "enhanceAudioSpeech",
                    "summary": "Denoise and enhance 16 kHz speech via Shobdo Clear v1.0",
                    "description": "Applies causal streaming CRN/ERB speech enhancement to noisy PCM16 WAV payloads.",
                    "tags": ["Audio"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/AudioEnhanceRequest"},
                            },
                            "application/octet-stream": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "application/octet-stream",
                                }
                            },
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Enhanced WAV binary or JSON payload.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GenericObjectResponse"},
                                },
                                "audio/wav": {
                                    "schema": {"type": "string", "format": "binary"},
                                },
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/audio/diarize": {
                "post": {
                    "operationId": "diarizeAudioSpeakers",
                    "summary": "Multi-speaker Bangla diarization via Shobdo Echo v1.0",
                    "description": "Segments audio into speaker turns with optional EarONNX transcription per segment.",
                    "tags": ["Audio"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/AudioDiarizeRequest"},
                            },
                            "application/octet-stream": {
                                "schema": {
                                    "type": "string",
                                    "format": "binary",
                                    "contentMediaType": "application/octet-stream",
                                }
                            },
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Speaker turn segments and metadata.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GenericObjectResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/audio/verify": {
                "post": {
                    "operationId": "verifySpeakerIdentity",
                    "summary": "Verify two speech waveforms via Shobdo Echo v1.0 MRL embeddings",
                    "description": "Computes cosine similarity and same-speaker decision in 64/128/192-d space.",
                    "tags": ["Audio"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/AudioVerifyRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Verification cosine similarity and decision.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GenericObjectResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/bridge/embed": {
                "post": {
                    "operationId": "createBridgeEmbedding",
                    "summary": "Encode text, audio, or image into the Shobdo Bridge v1.0 384-d Platonic space",
                    "description": "Projects Bangla/English text, 16 kHz audio, or document/scene images into shared MRL or 1-bit binary space.",
                    "tags": ["Multimodal"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/BridgeEmbedRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "MRL vector or packed 1-bit binary hex code.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/EmbeddingsResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/bridge/search": {
                "post": {
                    "operationId": "crossModalBridgeSearch",
                    "summary": "Cross-modal cosine retrieval across Audio, Vision, and Text via Shobdo Bridge v1.0",
                    "description": "Ranks heterogeneous candidates against an audio, image, or text query in 384-d Platonic space.",
                    "tags": ["Multimodal"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/BridgeSearchRequest"},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Ranked cross-modal retrieval results.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GenericObjectResponse"},
                                }
                            },
                        },
                        **_error_response_refs(),
                    },
                }
            },
            "/v1/billing/pricing": {
                "get": {
                    "operationId": "getBillingPricing",
                    "summary": "Inspect USD and BDT commercial tiers and overage rate cards",
                    "description": "Returns plan tiers (Free, Starter, Pro, Enterprise) and per-modality USD/BDT rates.",
                    "tags": ["Billing"],
                    "responses": {
                        "200": {
                            "description": "Pricing catalog JSON.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GenericObjectResponse"},
                                }
                            },
                        }
                    },
                }
            },
            "/v1/billing/usage": {
                "get": {
                    "operationId": "getBillingUsage",
                    "summary": "Query monthly metered usage and USD/BDT invoice summary for a tenant",
                    "description": "Resolves tenant from query parameter or Bearer API key and returns usage, quotas, and subtotal.",
                    "tags": ["Billing"],
                    "parameters": [
                        {
                            "name": "tenant_id",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "string"},
                            "description": "Tenant identifier if not authenticating via Bearer API key.",
                        },
                        {
                            "name": "month",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "string"},
                            "description": "Billing month YYYY-MM.",
                        },
                    ],
                    "responses": {
                        "200": {
                            "description": "Tenant usage and invoice summary.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GenericObjectResponse"},
                                }
                            },
                        },
                        "400": {"$ref": "#/components/responses/BadRequest"},
                    },
                }
            },
        },
        "components": {
            "responses": {
                "BadRequest": {
                    "description": "Malformed request framing, invalid multipart/JSON payload, or failed parameter validation.",
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/ErrorResponse"},
                        }
                    },
                },
                "PayloadTooLarge": {
                    "description": "Request payload exceeds the hard 25 MB (26,214,400 byte) cap.",
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/ErrorResponse"},
                        }
                    },
                },
                "ServiceUnavailable": {
                    "description": "Required ONNX engine or model artifact is not loaded or unavailable.",
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/ErrorResponse"},
                        }
                    },
                },
            },
            "schemas": {
                "ErrorResponse": {
                    "type": "object",
                    "required": ["error"],
                    "properties": {
                        "error": {"type": "string", "description": "Human-readable error message."},
                        "missing_engines": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of unloaded engines for pipeline 503 responses.",
                        },
                    },
                },
                "HealthResponse": {
                    "type": "object",
                    "required": ["status", "version", "schema_version"],
                    "properties": {
                        "status": {"type": "string", "const": "ok"},
                        "version": {"type": "string"},
                        "schema_version": {"type": "string"},
                    },
                },
                "V1HealthResponse": {
                    "type": "object",
                    "required": [
                        "status",
                        "version",
                        "schema_version",
                        "uptime_s",
                        "models_dir",
                        "loaded_modalities",
                        "available_artifacts",
                        "total_shipped_artifacts",
                        "loopback_only",
                    ],
                    "properties": {
                        "status": {"type": "string", "const": "ok"},
                        "version": {"type": "string"},
                        "schema_version": {"type": "string"},
                        "uptime_s": {"type": "number", "minimum": 0.0},
                        "models_dir": {"type": "string"},
                        "loaded_modalities": {
                            "type": "array",
                            "items": {"type": "string", "enum": ["voice", "sense", "ear", "read"]},
                        },
                        "available_artifacts": {"type": "integer", "minimum": 0},
                        "total_shipped_artifacts": {"type": "integer", "minimum": 0},
                        "loopback_only": {"type": "boolean"},
                    },
                },
                "ModelArtifact": {
                    "type": "object",
                    "required": [
                        "id",
                        "object",
                        "owned_by",
                        "family",
                        "variant",
                        "file",
                        "sha256",
                        "bytes",
                        "expected_bytes",
                        "on_disk",
                        "under_30mb",
                        "conv_integer_nodes",
                        "matmul_nbits_nodes",
                        "ready",
                    ],
                    "properties": {
                        "id": {"type": "string"},
                        "object": {"type": "string", "const": "model_artifact"},
                        "owned_by": {"type": "string"},
                        "family": {"type": "string", "enum": ["voice", "sense", "ear", "read"]},
                        "variant": {"type": "string"},
                        "file": {"type": "string"},
                        "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        "bytes": {"type": "integer", "minimum": 0},
                        "expected_bytes": {"type": "integer", "minimum": 0},
                        "on_disk": {"type": "boolean"},
                        "under_30mb": {"type": "boolean"},
                        "conv_integer_nodes": {"type": "integer", "minimum": 0},
                        "matmul_nbits_nodes": {"type": "integer", "minimum": 0},
                        "ready": {"type": "boolean"},
                    },
                },
                "ModelEntry": {
                    "type": "object",
                    "required": [
                        "id",
                        "object",
                        "owned_by",
                        "family",
                        "variant",
                        "file",
                        "sha256",
                        "bytes",
                        "total_bytes",
                        "ready",
                        "on_disk",
                        "under_30mb",
                        "conv_integer_nodes",
                        "matmul_nbits_nodes",
                        "artifacts",
                    ],
                    "properties": {
                        "id": {"type": "string"},
                        "object": {"type": "string", "const": "model"},
                        "owned_by": {"type": "string"},
                        "family": {"type": "string", "enum": ["voice", "sense", "ear", "read"]},
                        "variant": {"type": "string"},
                        "file": {"type": ["string", "null"]},
                        "sha256": {"type": "string"},
                        "bytes": {"type": "integer", "minimum": 0},
                        "total_bytes": {"type": "integer", "minimum": 0},
                        "ready": {"type": "boolean"},
                        "on_disk": {"type": "boolean"},
                        "under_30mb": {"type": "boolean"},
                        "conv_integer_nodes": {"type": "integer", "minimum": 0},
                        "matmul_nbits_nodes": {"type": "integer", "minimum": 0},
                        "artifacts": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/ModelArtifact"},
                        },
                    },
                },
                "ModelsListResponse": {
                    "type": "object",
                    "required": ["object", "release_tag", "models_dir", "max_file_bytes", "data", "artifacts"],
                    "properties": {
                        "object": {"type": "string", "const": "list"},
                        "release_tag": {"type": "string"},
                        "models_dir": {"type": "string"},
                        "max_file_bytes": {"type": "integer", "minimum": 1},
                        "data": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/ModelEntry"},
                        },
                        "artifacts": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/ModelArtifact"},
                        },
                    },
                },
                "LatencyStats": {
                    "type": "object",
                    "required": ["count", "mean", "min", "max", "p50", "p95", "p99"],
                    "properties": {
                        "count": {"type": "integer", "minimum": 0},
                        "mean": {"type": "number", "minimum": 0.0},
                        "min": {"type": "number", "minimum": 0.0},
                        "max": {"type": "number", "minimum": 0.0},
                        "p50": {"type": "number", "minimum": 0.0},
                        "p95": {"type": "number", "minimum": 0.0},
                        "p99": {"type": "number", "minimum": 0.0},
                    },
                },
                "EndpointMetrics": {
                    "type": "object",
                    "required": ["requests", "errors", "status_codes", "latency_sum_ms", "latency_ms"],
                    "properties": {
                        "requests": {"type": "integer", "minimum": 0},
                        "errors": {"type": "integer", "minimum": 0},
                        "status_codes": {
                            "type": "object",
                            "additionalProperties": {"type": "integer", "minimum": 0},
                        },
                        "latency_sum_ms": {"type": "number", "minimum": 0.0},
                        "latency_ms": {"$ref": "#/components/schemas/LatencyStats"},
                    },
                },
                "MetricsSnapshot": {
                    "type": "object",
                    "required": [
                        "status",
                        "version",
                        "schema_version",
                        "uptime_s",
                        "ring_size",
                        "total_requests",
                        "total_errors",
                        "endpoints",
                    ],
                    "properties": {
                        "status": {"type": "string", "const": "ok"},
                        "version": {"type": "string"},
                        "schema_version": {"type": "string"},
                        "uptime_s": {"type": "number", "minimum": 0.0},
                        "ring_size": {"type": "integer", "minimum": 1},
                        "total_requests": {"type": "integer", "minimum": 0},
                        "total_errors": {"type": "integer", "minimum": 0},
                        "endpoints": {
                            "type": "object",
                            "additionalProperties": {"$ref": "#/components/schemas/EndpointMetrics"},
                        },
                    },
                },
                "SpeechRequest": {
                    "type": "object",
                    "required": ["input"],
                    "properties": {
                        "model": {
                            "type": "string",
                            "default": "shobdo-voice",
                            "description": "Model identifier (accepted for OpenAI SDK drop-in compatibility).",
                        },
                        "input": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Bangla text or SSML-Lite markup to synthesize.",
                        },
                        "voice": {
                            "type": "string",
                            "default": "female",
                            "description": "Speaker ID or alias (female, male, in_female, in_male, bd_female, bd_male, bn-IN, bn-BD).",
                        },
                        "speed": {
                            "type": "number",
                            "exclusiveMinimum": 0.0,
                            "default": 1.0,
                            "description": "Speaking rate multiplier.",
                        },
                        "pitch_shift": {
                            "type": "number",
                            "description": "Optional F0 pitch shift adjustment.",
                        },
                        "pitch_range": {
                            "type": "number",
                            "description": "Optional F0 pitch range scale.",
                        },
                        "response_format": {
                            "type": "string",
                            "enum": ["wav"],
                            "default": "wav",
                        },
                    },
                },
                "TranscriptionMultipartRequest": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {
                            "type": "string",
                            "format": "binary",
                            "contentMediaType": "application/octet-stream",
                            "description": "Audio binary file part (16 kHz PCM16 WAV recommended).",
                        },
                        "model": {
                            "type": "string",
                            "default": "shobdo-ear",
                            "description": "ASR model identifier (e.g. shobdo-ear or whisper-1).",
                        },
                        "language": {
                            "type": "string",
                            "default": "bn",
                            "description": "ISO-639-1 language hint (default 'bn').",
                        },
                        "response_format": {
                            "type": "string",
                            "enum": list(TRANSCRIPTION_RESPONSE_FORMATS),
                            "default": "json",
                            "description": "Output format: 'json', 'text', or 'verbose_json'.",
                        },
                        "nbest_lm": {
                            "type": ["boolean", "string"],
                            "description": "Enable opt-in two-pass N-best bigram LM rescoring ('true'/'false' or '1'/'0').",
                        },
                        "lm_weight": {
                            "type": ["number", "string"],
                            "default": 0.10,
                            "description": "Finite LM score weight used when nbest_lm is enabled.",
                        },
                        "word_bonus": {
                            "type": ["number", "string"],
                            "default": 0.20,
                            "description": "Finite per-word insertion bonus used when nbest_lm is enabled.",
                        },
                        "beam_size": {
                            "type": ["integer", "string"],
                            "minimum": 1,
                            "description": "Optional positive CTC prefix beam size override.",
                        },
                        "sample_rate": {
                            "type": ["integer", "string"],
                            "minimum": 1,
                            "default": 16000,
                            "description": "Optional positive sample rate hint in Hz.",
                        },
                        "temperature": {
                            "type": ["number", "string"],
                            "minimum": 0.0,
                            "description": "Accepted for OpenAI SDK compatibility (validated as finite >= 0).",
                        },
                        "prompt": {
                            "type": "string",
                            "description": "Accepted for OpenAI SDK compatibility.",
                        },
                    },
                },
                "TranscriptionJsonRequest": {
                    "type": "object",
                    "required": ["audio_b64"],
                    "properties": {
                        "audio_b64": {
                            "type": "string",
                            "contentEncoding": "base64",
                            "minLength": 1,
                            "description": "Base64-encoded audio payload (WAV recommended).",
                        },
                        "model": {
                            "type": "string",
                            "default": "shobdo-ear",
                        },
                        "language": {
                            "type": "string",
                            "default": "bn",
                        },
                        "response_format": {
                            "type": "string",
                            "enum": list(TRANSCRIPTION_RESPONSE_FORMATS),
                            "default": "json",
                        },
                        "nbest_lm": {
                            "type": "boolean",
                            "description": "Enable opt-in two-pass N-best bigram LM rescoring.",
                        },
                        "lm_weight": {
                            "type": "number",
                            "default": 0.10,
                        },
                        "word_bonus": {
                            "type": "number",
                            "default": 0.20,
                        },
                        "beam_size": {
                            "type": "integer",
                            "minimum": 1,
                        },
                        "sample_rate": {
                            "type": "integer",
                            "minimum": 1,
                            "default": 16000,
                        },
                        "temperature": {
                            "type": "number",
                            "minimum": 0.0,
                        },
                        "prompt": {
                            "type": "string",
                        },
                    },
                },
                "TranscriptionNBestHypothesis": {
                    "type": "object",
                    "required": ["text"],
                    "properties": {
                        "text": {"type": "string"},
                        "acoustic_score": {"type": "number"},
                        "lm_score": {"type": "number"},
                        "word_count": {"type": "integer", "minimum": 0},
                        "total_score": {"type": "number"},
                    },
                    "additionalProperties": True,
                },
                "TranscriptionResponse": {
                    "type": "object",
                    "required": ["text", "language"],
                    "properties": {
                        "text": {"type": "string", "description": "Transcribed Bangla text."},
                        "language": {"type": "string", "description": "Detected or requested language code."},
                        "model": {"type": "string"},
                        "nbest_lm": {"type": "boolean"},
                        "lm_rescored": {"type": "boolean"},
                    },
                },
                "TranscriptionVerboseResponse": {
                    "type": "object",
                    "required": ["task", "language", "duration", "text", "model", "audio_bytes", "lm_rescored", "segments"],
                    "properties": {
                        "task": {"type": "string", "const": "transcribe"},
                        "language": {"type": "string"},
                        "duration": {"type": "number", "minimum": 0.0},
                        "text": {"type": "string"},
                        "model": {"type": "string"},
                        "audio_bytes": {"type": "integer", "minimum": 0},
                        "lm_rescored": {"type": "boolean"},
                        "segments": {
                            "type": "array",
                            "items": {"type": "object", "additionalProperties": True},
                        },
                        "filename": {"type": "string"},
                        "nbest_lm": {"type": "boolean"},
                        "lm_weight": {"type": "number"},
                        "word_bonus": {"type": "number"},
                        "beam_size": {"type": "integer", "minimum": 1},
                        "nbest": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/TranscriptionNBestHypothesis"},
                        },
                    },
                },
                "SenseRequest": {
                    "type": "object",
                    "required": ["text"],
                    "properties": {
                        "text": {"type": "string", "description": "Input Bangla, Banglish, or code-mixed text."},
                        "mode": {
                            "type": "string",
                            "enum": list(SENSE_MODES),
                            "default": "<bn>",
                        },
                        "beam_size": {"type": "integer", "minimum": 1},
                        "max_new_tokens": {"type": "integer", "minimum": 1},
                    },
                },
                "SenseResponse": {
                    "type": "object",
                    "required": ["output", "mode"],
                    "properties": {
                        "output": {"type": "string"},
                        "mode": {"type": "string"},
                    },
                },
                "OcrJsonRequest": {
                    "type": "object",
                    "required": ["image_b64"],
                    "properties": {
                        "image_b64": {
                            "type": "string",
                            "contentEncoding": "base64",
                            "minLength": 1,
                            "description": "Base64-encoded PNG, JPEG, or WebP image bytes.",
                        }
                    },
                },
                "OcrLine": {
                    "type": "object",
                    "required": ["text"],
                    "properties": {
                        "text": {"type": "string"},
                        "conf": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "box": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                    },
                    "additionalProperties": True,
                },
                "OcrResponse": {
                    "type": "object",
                    "required": ["lines", "text"],
                    "properties": {
                        "lines": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/OcrLine"},
                        },
                        "text": {"type": "string"},
                    },
                },
                "RepairDecision": {
                    "type": "object",
                    "properties": {
                        "accepted": {"type": "boolean"},
                        "applied": {"type": "boolean"},
                        "reason": {"type": "string"},
                        "mode": {"type": ["string", "null"]},
                        "confidence": {"type": ["number", "null"]},
                    },
                    "additionalProperties": True,
                },
                "SpeechToSpeechRequest": {
                    "type": "object",
                    "required": ["audio_b64"],
                    "properties": {
                        "audio_b64": {
                            "type": "string",
                            "contentEncoding": "base64",
                            "minLength": 1,
                        },
                        "sample_rate": {"type": "integer", "minimum": 1, "default": 16000},
                        "sense_mode": {"type": ["string", "null"], "default": "<mix>"},
                        "voice": {"type": "string", "minLength": 1, "default": "female"},
                        "speed": {"type": "number", "exclusiveMinimum": 0.0, "default": 1.0},
                        "use_repair_guard": {"type": "boolean", "default": True},
                        "response_format": {
                            "type": "string",
                            "enum": ["json", "wav"],
                            "default": "json",
                        },
                    },
                },
                "SpeechToSpeechResponse": {
                    "type": "object",
                    "required": [
                        "ear_text",
                        "sense_text",
                        "sample_rate",
                        "audio_wav_b64",
                        "audio_bytes",
                        "sense_loaded",
                    ],
                    "properties": {
                        "ear_text": {"type": "string"},
                        "sense_text": {"type": "string"},
                        "sample_rate": {"type": "integer", "minimum": 1},
                        "audio_wav_b64": {"type": "string", "contentEncoding": "base64"},
                        "audio_bytes": {"type": "integer", "minimum": 0},
                        "sense_loaded": {"type": "boolean"},
                        "repair_decision": {"$ref": "#/components/schemas/RepairDecision"},
                    },
                },
                "OcrToSpeechRequest": {
                    "type": "object",
                    "required": ["image_b64"],
                    "properties": {
                        "image_b64": {
                            "type": "string",
                            "contentEncoding": "base64",
                            "minLength": 1,
                        },
                        "sense_mode": {"type": ["string", "null"], "default": "<fix>"},
                        "conf_threshold": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                            "default": 0.92,
                        },
                        "voice": {"type": "string", "minLength": 1, "default": "female"},
                        "speed": {"type": "number", "exclusiveMinimum": 0.0, "default": 1.0},
                        "force_sense": {"type": "boolean", "default": False},
                        "use_repair_guard": {"type": "boolean", "default": True},
                        "response_format": {
                            "type": "string",
                            "enum": ["json", "wav"],
                            "default": "json",
                        },
                    },
                },
                "OcrToSpeechResponse": {
                    "type": "object",
                    "required": [
                        "lines",
                        "raw_text",
                        "text",
                        "sample_rate",
                        "audio_wav_b64",
                        "audio_bytes",
                        "sense_loaded",
                    ],
                    "properties": {
                        "lines": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/OcrLine"},
                        },
                        "raw_text": {"type": "string"},
                        "text": {"type": "string"},
                        "sample_rate": {"type": "integer", "minimum": 1},
                        "audio_wav_b64": {"type": "string", "contentEncoding": "base64"},
                        "audio_bytes": {"type": "integer", "minimum": 0},
                        "sense_loaded": {"type": "boolean"},
                        "repair_decisions": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/RepairDecision"},
                        },
                        "repair_decision": {"$ref": "#/components/schemas/RepairDecision"},
                    },
                },
                "GenericObjectResponse": {
                    "type": "object",
                    "additionalProperties": True,
                },
                "EmbeddingsRequest": {
                    "type": "object",
                    "required": ["input"],
                    "properties": {
                        "input": {
                            "type": ["string", "array"],
                            "items": {"type": "string"},
                        },
                        "dim": {"type": "integer", "enum": [64, 128, 256, 384], "default": 384},
                        "binary": {"type": "boolean", "default": False},
                    },
                },
                "EmbeddingsResponse": {
                    "type": "object",
                    "required": ["object", "model", "dim", "data"],
                    "properties": {
                        "object": {"type": "string", "const": "list"},
                        "model": {"type": "string"},
                        "dim": {"type": "integer"},
                        "binary": {"type": "boolean"},
                        "fallback_mode": {"type": "boolean"},
                        "data": {"type": "array", "items": {"type": "object"}},
                        "usage": {"type": "object"},
                    },
                },
                "RagIndexRequest": {
                    "type": "object",
                    "required": ["documents"],
                    "properties": {
                        "documents": {"type": "array", "items": {"type": ["string", "object"]}},
                        "reset": {"type": "boolean", "default": False},
                    },
                },
                "RagQueryRequest": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": {"type": "string", "minLength": 1},
                        "top_k": {"type": "integer", "minimum": 1, "default": 5},
                        "dim": {"type": "integer", "enum": [64, 128, 256, 384], "default": 384},
                        "alpha": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
                        "mode": {"type": "string", "enum": ["hybrid", "dense", "bm25", "binary"], "default": "hybrid"},
                        "use_binary_shortlist": {"type": ["boolean", "null"], "default": False},
                    },
                },
                "GuardScanRequest": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "texts": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "GuardRedactRequest": {
                    "type": "object",
                    "required": ["text"],
                    "properties": {
                        "text": {"type": "string"},
                        "mask_format": {"type": "string", "default": "[REDACTED:{type}]"},
                    },
                },
                "DocExtractRequest": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "lines": {"type": "array", "items": {"type": ["string", "object"]}},
                        "image_b64": {"type": "string", "contentEncoding": "base64"},
                        "redact": {"type": "boolean", "default": False},
                    },
                },
                "AudioEnhanceRequest": {
                    "type": "object",
                    "required": ["audio_b64"],
                    "properties": {
                        "audio_b64": {"type": "string", "contentEncoding": "base64"},
                        "sample_rate": {"type": "integer", "minimum": 8000, "default": 16000},
                        "response_format": {"type": "string", "enum": ["json", "wav"], "default": "json"},
                    },
                },
                "AudioDiarizeRequest": {
                    "type": "object",
                    "required": ["audio_b64"],
                    "properties": {
                        "audio_b64": {"type": "string", "contentEncoding": "base64"},
                        "sample_rate": {"type": "integer", "minimum": 8000, "default": 16000},
                        "dim": {"type": "integer", "enum": [64, 128, 192], "default": 192},
                        "transcribe": {"type": "boolean", "default": False},
                        "cluster_threshold": {"type": ["number", "null"]},
                        "max_speakers": {"type": "integer", "minimum": 1, "default": 6},
                    },
                },
                "AudioVerifyRequest": {
                    "type": "object",
                    "required": ["audio_a_b64", "audio_b_b64"],
                    "properties": {
                        "audio_a_b64": {"type": "string", "contentEncoding": "base64"},
                        "audio_b_b64": {"type": "string", "contentEncoding": "base64"},
                        "sample_rate": {"type": "integer", "minimum": 8000, "default": 16000},
                        "dim": {"type": "integer", "enum": [64, 128, 192], "default": 192},
                        "threshold": {"type": ["number", "null"]},
                    },
                },
                "BridgeEmbedRequest": {
                    "type": "object",
                    "properties": {
                        "modality": {"type": "string", "enum": ["text", "audio", "image"], "default": "text"},
                        "text": {"type": "string"},
                        "texts": {"type": "array", "items": {"type": "string"}},
                        "audio_b64": {"type": "string", "contentEncoding": "base64"},
                        "image_b64": {"type": "string", "contentEncoding": "base64"},
                        "sample_rate": {"type": "integer", "minimum": 8000, "default": 16000},
                        "dim": {"type": "integer", "enum": [64, 128, 256, 384], "default": 384},
                        "binary": {"type": "boolean", "default": False},
                    },
                },
                "BridgeSearchRequest": {
                    "type": "object",
                    "required": ["candidates"],
                    "properties": {
                        "query_modality": {"type": "string", "enum": ["text", "audio", "image"], "default": "text"},
                        "candidate_modality": {"type": "string", "enum": ["text", "audio", "image"], "default": "text"},
                        "query_text": {"type": "string"},
                        "query_audio_b64": {"type": "string", "contentEncoding": "base64"},
                        "query_image_b64": {"type": "string", "contentEncoding": "base64"},
                        "candidates": {"type": "array", "items": {"type": ["string", "object"]}},
                        "top_k": {"type": "integer", "minimum": 1, "default": 5},
                        "dim": {"type": "integer", "enum": [64, 128, 256, 384], "default": 384},
                        "sample_rate": {"type": "integer", "minimum": 8000, "default": 16000},
                    },
                },
            },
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
    mode.add_argument(
        "--write",
        action="store_true",
        help=f"Write deterministic OpenAPI 3.1.0 JSON to --output (default: {DEFAULT_OPENAPI_PATH}).",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Exit 0 iff --output exactly matches the generated OpenAPI 3.1.0 JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OPENAPI_PATH,
        help="Target OpenAPI JSON path (default: docs/openapi.v1.json).",
    )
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
        existing = target.read_text(encoding="utf-8")
        if existing != rendered:
            print(
                f"OpenAPI spec drift detected in {target}. "
                f"Run `python3 -m shobdo.openapi_spec --write` to regenerate.",
                file=sys.stderr,
            )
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
