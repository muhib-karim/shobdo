"""Comprehensive unit & integration tests for Shobdo server observability, pipelines, and ONNX suite profiling."""

from __future__ import annotations

import base64
import contextlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "web" / "models"


def _strict_json_loads(raw: str) -> dict:
    def _reject(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")

    parsed = json.loads(raw, parse_constant=_reject)
    if not isinstance(parsed, dict):
        raise AssertionError(f"Expected JSON object, got {type(parsed).__name__}")
    json.dumps(parsed, allow_nan=False)
    return parsed


def _assert_all_numbers_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numbers_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_numbers_finite(v, f"{path}[{i}]")


def _make_tiny_wav_bytes(sample_rate: int = 16000, n_samples: int = 160) -> bytes:
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_samples}h", *([0] * n_samples)))
    return bio.getvalue()


def _http_request(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def _raw_http_exchange(port: int, raw_request: bytes) -> tuple[int, dict[str, str], bytes]:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(raw_request)
        resp = http.client.HTTPResponse(sock)
        resp.begin()
        body = resp.read()
        headers = {k.lower(): v.lower() for k, v in resp.getheaders()}
        return resp.status, headers, body


class _StubVoice:
    meta = {"sample_rate": 24000}

    def speak(self, text: str, voice: str = "female", speed: float = 1.0, **kw):
        return [0.0, 0.2, -0.2, 0.0] * 40, 24000


class _StubSense:
    def run(self, text: str, mode: str = "<bn>", **kw) -> str:
        if mode == "<fix>" and text == "বাংলাদেস সুন্দর":
            return "বাংলাদেশ সুন্দর"
        return f"{text}।" if not text.endswith("।") else text


class _StubEar:
    def transcribe(self, audio_bytes, sample_rate: int = 16000, **kw) -> str:
        return "আমি বাংলায় গান গাই"


class _StubRead:
    def read_image(self, img_bytes, **kw) -> list[dict]:
        return [{"text": "বাংলাদেস সুন্দর", "conf": 0.80, "box": [0, 0, 120, 40]}]


class _MissingModelEar:
    def transcribe(self, audio_bytes, **kw) -> str:
        raise FileNotFoundError("shobdo-ear-fc22-int8.onnx not found")


class TestServerMetricsRingBuffer(unittest.TestCase):
    def test_percentiles_ring_eviction_errors_cardinality_and_prometheus(self) -> None:
        from shobdo.server import ServerMetrics

        m = ServerMetrics(ring_size=100)
        for v in range(1, 101):
            m.record("/v1/sense", 200, float(v))
        m.record("/v1/sense", 400, 100.0)
        m.record("/v1/does-not-exist-123", 404, 2.5)
        m.record("/v1/another-random-path", 404, 3.5)

        snap = m.snapshot()
        _assert_all_numbers_finite(snap)
        self.assertEqual(snap["total_requests"], 103)
        self.assertEqual(snap["total_errors"], 3)

        sense_ep = snap["endpoints"]["/v1/sense"]
        self.assertEqual(sense_ep["requests"], 101)
        self.assertEqual(sense_ep["errors"], 1)
        self.assertEqual(sense_ep["status_codes"], {"200": 100, "400": 1})
        # Ring size=100 evicted 1.0, leaving [2.0..100.0, 100.0]
        lat = sense_ep["latency_ms"]
        self.assertEqual(lat["count"], 100)
        self.assertAlmostEqual(lat["min"], 2.0, places=3)
        self.assertAlmostEqual(lat["max"], 100.0, places=3)
        self.assertAlmostEqual(lat["p50"], 51.5, places=2)
        self.assertAlmostEqual(lat["p95"], 96.05, places=2)
        self.assertAlmostEqual(lat["p99"], 100.0, places=2)

        # Unmatched paths are normalized into one bounded bucket
        self.assertIn("/unmatched", snap["endpoints"])
        self.assertEqual(snap["endpoints"]["/unmatched"]["requests"], 2)
        self.assertEqual(snap["endpoints"]["/unmatched"]["errors"], 2)
        self.assertNotIn("/v1/does-not-exist-123", snap["endpoints"])

        # Exact percentile check on small deterministic buffer [10, 20, 30, 40, 50]
        m2 = ServerMetrics(ring_size=5)
        for v in (50.0, 10.0, 40.0, 20.0, 30.0):
            m2.record("/v1/health", 200, v)
        lat2 = m2.snapshot()["endpoints"]["/v1/health"]["latency_ms"]
        self.assertEqual(lat2["p50"], 30.0)
        self.assertEqual(lat2["p95"], 48.0)
        self.assertEqual(lat2["p99"], 49.6)
        self.assertEqual(lat2["mean"], 30.0)

        # Ring eviction keeps only latest 5 latencies while preserving request count
        for v in (100.0, 200.0, 300.0, 400.0, 500.0):
            m2.record("/v1/health", 200, v)
        s2 = m2.snapshot()["endpoints"]["/v1/health"]
        self.assertEqual(s2["requests"], 10)
        self.assertEqual(s2["latency_ms"]["min"], 100.0)
        self.assertEqual(s2["latency_ms"]["p50"], 300.0)
        self.assertEqual(s2["latency_ms"]["p99"], 496.0)

        # Prometheus exposition format validation
        prom = m.to_prometheus()
        self.assertNotIn("\u2014", prom)
        self.assertTrue(prom.endswith("\n"))
        self.assertIn("# HELP shobdo_http_requests_total", prom)
        self.assertIn("# TYPE shobdo_http_requests_total counter", prom)
        self.assertIn("# TYPE shobdo_http_request_duration_ms summary", prom)
        self.assertIn('shobdo_http_requests_total{endpoint="/v1/sense"} 101', prom)
        self.assertIn('shobdo_http_errors_total{endpoint="/v1/sense"} 1', prom)
        self.assertIn('shobdo_http_request_duration_ms{endpoint="/v1/sense",quantile="0.5"}', prom)
        self.assertIn('shobdo_http_request_duration_ms{endpoint="/v1/sense",quantile="0.95"}', prom)
        self.assertIn('shobdo_http_request_duration_ms{endpoint="/v1/sense",quantile="0.99"}', prom)

    def test_metrics_thread_safety_under_concurrent_writes(self) -> None:
        from shobdo.server import ServerMetrics

        m = ServerMetrics(ring_size=512)
        errors: list[Exception] = []

        def _worker(tid: int) -> None:
            try:
                for i in range(50):
                    code = 200 if (i % 5) else 503
                    m.record("/v1/ocr", code, float(tid + i))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        self.assertEqual(errors, [])
        snap = m.snapshot()
        self.assertEqual(snap["total_requests"], 400)
        self.assertEqual(snap["total_errors"], 80)
        self.assertEqual(snap["endpoints"]["/v1/ocr"]["requests"], 400)


class TestServerObservabilityAndPipelines(unittest.TestCase):
    def test_loopback_detection_helper(self) -> None:
        from shobdo.server import _is_loopback_host

        self.assertTrue(_is_loopback_host("127.0.0.1"))
        self.assertTrue(_is_loopback_host("127.0.1.1"))
        self.assertTrue(_is_loopback_host("localhost"))
        self.assertTrue(_is_loopback_host("::1"))
        self.assertTrue(_is_loopback_host("[::1]"))
        self.assertFalse(_is_loopback_host("0.0.0.0"))
        self.assertFalse(_is_loopback_host("::"))
        self.assertFalse(_is_loopback_host("192.168.1.50"))
        self.assertFalse(_is_loopback_host(""))

    def test_v1_health_models_metrics_and_pipeline_errors_unloaded_server(self) -> None:
        from shobdo.server import MAX_REQUEST_BYTES, ShobdoBackend, create_server

        with tempfile.TemporaryDirectory() as empty_tmp:
            # First test against live web/models (7 artifacts on disk, 0 engines loaded)
            srv = create_server("127.0.0.1", 0, backend=ShobdoBackend(), models_dir=MODELS_DIR)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Legacy /health contract preserved strictly
                st_h, _, raw_h = _http_request(f"{base}/health")
                self.assertEqual(st_h, 200)
                self.assertEqual(_strict_json_loads(raw_h.decode()), {"status": "ok", "version": "1.0.0", "schema_version": "2"})

                # New /v1/health
                st_v1h, _, raw_v1h = _http_request(f"{base}/v1/health")
                self.assertEqual(st_v1h, 200)
                v1h = _strict_json_loads(raw_v1h.decode())
                _assert_all_numbers_finite(v1h)
                self.assertEqual(v1h["status"], "ok")
                self.assertEqual(v1h["version"], "1.0.0")
                self.assertGreaterEqual(v1h["uptime_s"], 0.0)
                self.assertEqual(Path(v1h["models_dir"]).resolve(), MODELS_DIR.resolve())
                self.assertEqual(v1h["loaded_modalities"], [])
                self.assertEqual(v1h["available_artifacts"], 7)
                self.assertEqual(v1h["total_shipped_artifacts"], 7)
                self.assertTrue(v1h["loopback_only"])

                # Upgraded /v1/models (OpenAI list + full v1.0.0 metadata)
                st_m, _, raw_m = _http_request(f"{base}/v1/models")
                self.assertEqual(st_m, 200)
                models_resp = _strict_json_loads(raw_m.decode())
                self.assertEqual(models_resp["object"], "list")
                self.assertEqual(len(models_resp["data"]), 4)
                self.assertEqual(len(models_resp["artifacts"]), 7)
                for item in (*models_resp["data"], *models_resp["artifacts"]):
                    for req_key in ("id", "family", "sha256", "bytes", "on_disk", "under_30mb", "conv_integer_nodes"):
                        self.assertIn(req_key, item, f"Missing {req_key!r} in {item}")
                    self.assertEqual(len(item["sha256"]), 64)
                    self.assertGreater(item["bytes"], 0)
                    self.assertTrue(item["on_disk"])
                    self.assertTrue(item["under_30mb"])
                    self.assertEqual(item["conv_integer_nodes"], 0)
                    self.assertFalse(item["ready"])

                # Pipeline error handling: 400 on invalid JSON/base64/params (no tracebacks)
                bad_cases = [
                    ("/v1/pipeline/speech-to-speech", b"{not-json", "application/json"),
                    ("/v1/pipeline/speech-to-speech", b"[1, 2]", "application/json"),
                    ("/v1/pipeline/speech-to-speech", b"{}", "application/json"),
                    ("/v1/pipeline/speech-to-speech", b'{"audio_b64": "!!!not-base64!!!"}', "application/json"),
                    ("/v1/pipeline/speech-to-speech", json.dumps({"audio_b64": base64.b64encode(b"wav").decode(), "speed": -1.0}).encode(), "application/json"),
                    ("/v1/pipeline/speech-to-speech", json.dumps({"audio_b64": base64.b64encode(b"wav").decode(), "sample_rate": True}).encode(), "application/json"),
                    ("/v1/pipeline/speech-to-speech", json.dumps({"audio_b64": base64.b64encode(b"wav").decode(), "response_format": "mp3"}).encode(), "application/json"),
                    ("/v1/pipeline/speech-to-speech", b"", "audio/wav"),
                    ("/v1/pipeline/ocr-to-speech", b"{not-json", "application/json"),
                    ("/v1/pipeline/ocr-to-speech", b"{}", "application/json"),
                    ("/v1/pipeline/ocr-to-speech", b'{"image_b64": "!!!bad-b64!!!"}', "application/json"),
                    ("/v1/pipeline/ocr-to-speech", json.dumps({"image_b64": base64.b64encode(b"png").decode(), "conf_threshold": 1.5}).encode(), "application/json"),
                    ("/v1/pipeline/ocr-to-speech", json.dumps({"image_b64": base64.b64encode(b"png").decode(), "force_sense": "yes"}).encode(), "application/json"),
                    ("/v1/pipeline/ocr-to-speech", b"", "image/png"),
                ]
                for route, payload, ctype in bad_cases:
                    st, _, raw = _http_request(
                        f"{base}{route}",
                        method="POST",
                        data=payload,
                        headers={"Content-Type": ctype},
                    )
                    self.assertEqual(st, 400, f"Expected 400 for {route} payload={payload!r}, got {st} ({raw!r})")
                    err_obj = _strict_json_loads(raw.decode())
                    self.assertIn("error", err_obj)
                    self.assertNotIn("Traceback", raw.decode())

                # Pipeline >25 MB -> 413 Payload Too Large (Content-Length and chunked)
                for route in ("/v1/pipeline/speech-to-speech", "/v1/pipeline/ocr-to-speech"):
                    st_413, _, raw_413 = _http_request(
                        f"{base}{route}",
                        method="POST",
                        data=b"{}",
                        headers={"Content-Type": "application/json", "Content-Length": str(MAX_REQUEST_BYTES + 1)},
                    )
                    self.assertEqual(st_413, 413)
                    self.assertIn("error", _strict_json_loads(raw_413.decode()))

                st_chk, hdrs_chk, raw_chk = _raw_http_exchange(
                    port,
                    (
                        "POST /v1/pipeline/ocr-to-speech HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{port}\r\n"
                        "Content-Type: application/json\r\n"
                        "Transfer-Encoding: chunked\r\n"
                        "\r\n"
                        f"{MAX_REQUEST_BYTES + 32:x}\r\n"
                    ).encode("ascii"),
                )
                self.assertEqual(st_chk, 413)
                self.assertEqual(hdrs_chk.get("connection"), "close")
                self.assertIn("error", _strict_json_loads(raw_chk.decode()))

                # Valid base64 payloads when ONNX engines are not loaded -> clean 503 JSON
                wav_b64 = base64.b64encode(_make_tiny_wav_bytes()).decode("ascii")
                st_503_s2s, _, raw_503_s2s = _http_request(
                    f"{base}/v1/pipeline/speech-to-speech",
                    method="POST",
                    data=json.dumps({"audio_b64": wav_b64}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st_503_s2s, 503)
                obj_503_s2s = _strict_json_loads(raw_503_s2s.decode())
                self.assertEqual(obj_503_s2s["missing_engines"], ["ear", "voice"])
                self.assertNotIn("Traceback", raw_503_s2s.decode())

                img_b64 = base64.b64encode(b"fake-png-bytes").decode("ascii")
                st_503_o2s, _, raw_503_o2s = _http_request(
                    f"{base}/v1/pipeline/ocr-to-speech",
                    method="POST",
                    data=json.dumps({"image_b64": img_b64}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st_503_o2s, 503)
                obj_503_o2s = _strict_json_loads(raw_503_o2s.decode())
                self.assertEqual(obj_503_o2s["missing_engines"], ["read", "voice"])

                # /v1/metrics (JSON + Prometheus + invalid format 400)
                st_mj, hdr_mj, raw_mj = _http_request(f"{base}/v1/metrics")
                self.assertEqual(st_mj, 200)
                self.assertIn("application/json", hdr_mj.get("content-type", ""))
                metrics_json = _strict_json_loads(raw_mj.decode())
                _assert_all_numbers_finite(metrics_json)
                self.assertGreater(metrics_json["total_requests"], 10)
                self.assertGreater(metrics_json["total_errors"], 10)
                self.assertIn("/v1/health", metrics_json["endpoints"])
                self.assertIn("/v1/models", metrics_json["endpoints"])
                self.assertIn("/v1/pipeline/speech-to-speech", metrics_json["endpoints"])
                self.assertIn("/v1/pipeline/ocr-to-speech", metrics_json["endpoints"])
                s2s_ep = metrics_json["endpoints"]["/v1/pipeline/speech-to-speech"]
                self.assertGreaterEqual(s2s_ep["errors"], 9)
                self.assertIn("p50", s2s_ep["latency_ms"])
                self.assertIn("p95", s2s_ep["latency_ms"])
                self.assertIn("p99", s2s_ep["latency_ms"])

                st_mp, hdr_mp, raw_mp = _http_request(f"{base}/v1/metrics?format=prometheus")
                self.assertEqual(st_mp, 200)
                self.assertIn("text/plain; version=0.0.4", hdr_mp.get("content-type", ""))
                prom_txt = raw_mp.decode("utf-8")
                self.assertNotIn("\u2014", prom_txt)
                self.assertIn('shobdo_http_requests_total{endpoint="/v1/health"} 1', prom_txt)
                self.assertIn('shobdo_http_responses_total{endpoint="/v1/pipeline/speech-to-speech",status="503"} 1', prom_txt)
                self.assertIn('shobdo_http_responses_total{endpoint="/v1/pipeline/ocr-to-speech",status="413"} 2', prom_txt)
                self.assertIn('quantile="0.99"', prom_txt)

                st_mbad, _, raw_mbad = _http_request(f"{base}/v1/metrics?format=xml")
                self.assertEqual(st_mbad, 400)
                self.assertIn("error", _strict_json_loads(raw_mbad.decode()))
            finally:
                srv.shutdown()
                srv.server_close()

            # Verify empty models_dir reports available_artifacts == 0 and on_disk == False
            srv_empty = create_server("127.0.0.1", 0, backend=ShobdoBackend(), models_dir=Path(empty_tmp))
            port_e = srv_empty.server_address[1]
            th_e = threading.Thread(target=srv_empty.serve_forever, daemon=True)
            th_e.start()
            try:
                st_eh, _, raw_eh = _http_request(f"http://127.0.0.1:{port_e}/v1/health")
                self.assertEqual(st_eh, 200)
                eh = _strict_json_loads(raw_eh.decode())
                self.assertEqual(eh["available_artifacts"], 0)

                st_em, _, raw_em = _http_request(f"http://127.0.0.1:{port_e}/v1/models")
                self.assertEqual(st_em, 200)
                em = _strict_json_loads(raw_em.decode())
                self.assertTrue(all(a["on_disk"] is False for a in em["artifacts"]))
                self.assertTrue(all(m["on_disk"] is False for m in em["data"]))
            finally:
                srv_empty.shutdown()
                srv_empty.server_close()

    def test_pipeline_endpoints_happy_path_and_missing_model_503(self) -> None:
        from shobdo.server import ShobdoBackend, create_server

        backend = ShobdoBackend(
            voice=_StubVoice(),
            sense=_StubSense(),
            ear=_StubEar(),
            read=_StubRead(),
            models_dir=MODELS_DIR,
        )
        srv = create_server("127.0.0.1", 0, backend=backend)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{port}"
        try:
            # /v1/health reflects all 4 loaded modalities
            st_h, _, raw_h = _http_request(f"{base}/v1/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(_strict_json_loads(raw_h.decode())["loaded_modalities"], ["voice", "sense", "ear", "read"])

            # /v1/pipeline/speech-to-speech (JSON response)
            wav_b64 = base64.b64encode(_make_tiny_wav_bytes()).decode("ascii")
            st_s2s, _, raw_s2s = _http_request(
                f"{base}/v1/pipeline/speech-to-speech",
                method="POST",
                data=json.dumps({"audio_b64": wav_b64, "sense_mode": "<fix>", "voice": "bd_female", "speed": 1.05}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_s2s, 200)
            s2s_obj = _strict_json_loads(raw_s2s.decode())
            self.assertEqual(s2s_obj["ear_text"], "আমি বাংলায় গান গাই")
            self.assertEqual(s2s_obj["sense_text"], "আমি বাংলায় গান গাই।")
            self.assertEqual(s2s_obj["sample_rate"], 24000)
            decoded_wav = base64.b64decode(s2s_obj["audio_wav_b64"])
            self.assertEqual(decoded_wav[:4], b"RIFF")
            self.assertEqual(s2s_obj["audio_bytes"], len(decoded_wav))
            self.assertIn("repair_decision", s2s_obj)

            # /v1/pipeline/speech-to-speech (WAV response_format)
            st_s2s_w, hdr_s2s_w, raw_s2s_w = _http_request(
                f"{base}/v1/pipeline/speech-to-speech",
                method="POST",
                data=json.dumps({"audio_b64": wav_b64, "response_format": "wav"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_s2s_w, 200)
            self.assertIn("audio/wav", hdr_s2s_w.get("content-type", ""))
            self.assertEqual(raw_s2s_w[:4], b"RIFF")

            # /v1/pipeline/ocr-to-speech (JSON response with CalibratedRepairGuard)
            img_b64 = base64.b64encode(b"fake-png-bytes").decode("ascii")
            st_o2s, _, raw_o2s = _http_request(
                f"{base}/v1/pipeline/ocr-to-speech",
                method="POST",
                data=json.dumps({"image_b64": img_b64, "conf_threshold": 0.92, "voice": "in_female"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_o2s, 200)
            o2s_obj = _strict_json_loads(raw_o2s.decode())
            self.assertEqual(o2s_obj["raw_text"], "বাংলাদেস সুন্দর")
            self.assertEqual(o2s_obj["text"], "বাংলাদেশ সুন্দর")
            self.assertEqual(base64.b64decode(o2s_obj["audio_wav_b64"])[:4], b"RIFF")
            self.assertIn("repair_decisions", o2s_obj)
            self.assertTrue(o2s_obj["repair_decisions"][0]["accepted"])

            # /v1/pipeline/ocr-to-speech (raw image/png upload)
            st_o2s_raw, _, raw_o2s_raw = _http_request(
                f"{base}/v1/pipeline/ocr-to-speech",
                method="POST",
                data=b"PNG-BINARY-DATA",
                headers={"Content-Type": "image/png"},
            )
            self.assertEqual(st_o2s_raw, 200)
            self.assertEqual(_strict_json_loads(raw_o2s_raw.decode())["text"], "বাংলাদেশ সুন্দর")
        finally:
            srv.shutdown()
            srv.server_close()

        # FileNotFoundError raised during execution maps cleanly to 503 JSON (no traceback)
        srv_fnf = create_server(
            "127.0.0.1",
            0,
            backend=ShobdoBackend(voice=_StubVoice(), ear=_MissingModelEar()),
        )
        port_f = srv_fnf.server_address[1]
        th_f = threading.Thread(target=srv_fnf.serve_forever, daemon=True)
        th_f.start()
        try:
            st_f, _, raw_f = _http_request(
                f"http://127.0.0.1:{port_f}/v1/pipeline/speech-to-speech",
                method="POST",
                data=json.dumps({"audio_b64": base64.b64encode(b"RIFF0000").decode()}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_f, 503)
            self.assertIn("shobdo-ear-fc22-int8.onnx", _strict_json_loads(raw_f.decode())["error"])
            self.assertNotIn("Traceback", raw_f.decode())
        finally:
            srv_fnf.shutdown()
            srv_fnf.server_close()


class TestProfileOnnxSuiteAndCli(unittest.TestCase):
    def test_profile_onnx_suite_manifest_audit_and_markdown(self) -> None:
        from benchmarks.profile_onnx_suite import (
            format_profile_markdown,
            parse_threads_spec,
            run_onnx_suite_profile,
        )

        self.assertEqual(parse_threads_spec("4,1,2,2"), [1, 2, 4])
        for bad in ("", "0", "-1", "abc", "1,0"):
            with self.assertRaises(ValueError):
                parse_threads_spec(bad)

        report = run_onnx_suite_profile(MODELS_DIR, threads="1,2,4", mode="manifest")
        _assert_all_numbers_finite(report)

        self.assertEqual(report["status"], "ok")
        self.assertTrue(report["integrity_ok"])
        self.assertEqual(report["effective_mode"], "manifest")
        self.assertEqual(report["threads"], [1, 2, 4])

        summ = report["summary"]
        self.assertEqual(summ["onnx_total"], 7)
        self.assertEqual(summ["onnx_present"], 7)
        self.assertEqual(summ["onnx_passed"], 7)
        self.assertEqual(summ["onnx_sha256_passed"], 7)
        self.assertEqual(summ["onnx_under_30mb_passed"], 7)
        self.assertEqual(summ["onnx_zero_conv_integer_passed"], 7)
        self.assertEqual(summ["onnx_zero_matmul_nbits_passed"], 7)
        self.assertEqual(summ["total_onnx_bytes"], 97522830)
        self.assertAlmostEqual(summ["total_onnx_mb"], 97.52, places=2)
        self.assertEqual(summ["max_shard_bytes"], 26973260)
        self.assertEqual(summ["total_parameters"], 78226063)
        self.assertEqual(summ["total_graph_ops"], 15507)
        self.assertEqual(summ["total_quant_ops"], 785)

        inv = report["invariants"]
        self.assertTrue(inv["all_7_onnx_present"])
        self.assertTrue(inv["all_under_30mb"])
        self.assertTrue(inv["all_sha256_ok"])
        self.assertTrue(inv["zero_conv_integer"])
        self.assertTrue(inv["zero_matmul_nbits"])

        tp = report["thread_profile"]
        self.assertFalse(tp["live_ort_executed"])
        self.assertTrue(tp["telemetry_loaded"])
        self.assertEqual(len(tp["engines"]), 5)
        for eng in tp["engines"].values():
            self.assertEqual(eng["status"], "ok")
            self.assertIn(eng["recommended_edge_threads"], (1, 2))
            for t in ("1", "2", "4"):
                self.assertGreater(eng["per_thread"][t]["latency_ms"], 0.0)

        md = format_profile_markdown(report)
        self.assertNotIn("\u2014", md)
        self.assertIn("# Shobdo v1.0.0 ONNX Suite Profile", md)
        self.assertIn("## 1. Shipped v1.0.0 ONNX Shards", md)
        self.assertIn("## 2. Multi-Thread Edge CPU Profile (1T, 2T, 4T)", md)
        self.assertIn("shobdo-voice-v2-lite-int8.onnx", md)
        self.assertIn("shobdo-sense-decoder-int8.onnx", md)
        self.assertIn("shobdo-ear-fc22-int8.onnx", md)
        self.assertIn("shobdo-read-rec-int8.onnx", md)
        self.assertIn("97.52", md)

    def test_profile_auto_fallback_and_live_mode_fail_closed_without_ort(self) -> None:
        from benchmarks.profile_onnx_suite import run_onnx_suite_profile

        def _no_ort(name: str, *, include_providers: bool = False):
            info = {"installed": False, "version": None}
            if include_providers:
                info["providers"] = []
            return info

        with mock.patch("benchmarks.profile_onnx_suite._probe_module", side_effect=_no_ort):
            rep_auto = run_onnx_suite_profile(MODELS_DIR, threads="1,2,4", mode="auto")
            self.assertEqual(rep_auto["status"], "ok")
            self.assertEqual(rep_auto["effective_mode"], "manifest")
            self.assertEqual(rep_auto["fallback_reason"], "onnxruntime_not_installed")
            self.assertFalse(rep_auto["thread_profile"]["live_ort_executed"])

            rep_live = run_onnx_suite_profile(MODELS_DIR, threads="1,2,4", mode="live")
            self.assertEqual(rep_live["status"], "error")
            self.assertEqual(rep_live["live_error"], "onnxruntime_not_installed")
            self.assertFalse(rep_live["thread_profile"]["live_ort_executed"])

    def test_profile_tamper_detection_fails_closed(self) -> None:
        from benchmarks.profile_onnx_suite import main as profile_main

        target = "shobdo-read-det-int8.onnx"
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "models"
            tdir.mkdir()
            for src in MODELS_DIR.iterdir():
                if not src.is_file():
                    continue
                dst = tdir / src.name
                if src.name == target:
                    shutil.copy2(src, dst)
                else:
                    os.symlink(src.resolve(), dst)
            raw = bytearray((tdir / target).read_bytes())
            raw[-1] ^= 0x01
            (tdir / target).write_bytes(bytes(raw))

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = profile_main(["--models-dir", str(tdir), "--mode", "manifest", "--json"])
            self.assertEqual(rc, 1)
            payload = _strict_json_loads(buf.getvalue())
            self.assertEqual(payload["status"], "error")
            self.assertFalse(payload["integrity_ok"])
            self.assertIn(target, payload["failed_files"])

    def test_profile_script_and_shobdo_profile_cli_subprocesses(self) -> None:
        # 1. Direct script invocation: benchmarks/profile_onnx_suite.py --json
        p_script = subprocess.run(
            [sys.executable, str(REPO_ROOT / "benchmarks" / "profile_onnx_suite.py"), "--models-dir", str(MODELS_DIR), "--threads", "1,2,4", "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(p_script.returncode, 0, f"stderr={p_script.stderr}")
        script_json = _strict_json_loads(p_script.stdout)
        _assert_all_numbers_finite(script_json)
        self.assertEqual(script_json["summary"]["onnx_passed"], 7)
        self.assertEqual(script_json["summary"]["onnx_zero_conv_integer_passed"], 7)
        self.assertEqual(script_json["summary"]["onnx_zero_matmul_nbits_passed"], 7)

        # 2. Direct script invocation: Markdown output
        p_md = subprocess.run(
            [sys.executable, str(REPO_ROOT / "benchmarks" / "profile_onnx_suite.py"), "--models-dir", str(MODELS_DIR), "--threads", "1,2,4"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(p_md.returncode, 0, f"stderr={p_md.stderr}")
        self.assertIn("# Shobdo v1.0.0 ONNX Suite Profile", p_md.stdout)
        self.assertNotIn("\u2014", p_md.stdout)

        # 3. Unified CLI: shobdo profile --json
        p_cli = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from shobdo.cli import main; main(sys.argv[1:])",
                "profile",
                "--models-dir",
                str(MODELS_DIR),
                "--threads",
                "1,2,4",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(p_cli.returncode, 0, f"stderr={p_cli.stderr}")
        cli_json = _strict_json_loads(p_cli.stdout)
        _assert_all_numbers_finite(cli_json)
        self.assertEqual(cli_json["status"], "ok")
        self.assertEqual(cli_json["summary"]["onnx_sha256_passed"], 7)
        self.assertEqual(cli_json["threads"], [1, 2, 4])

    def test_all_cli_subcommands_preserve_help_and_zero_em_dashes(self) -> None:
        from shobdo import cli

        for subcmd in ("phonology", "speak", "sense", "ear", "read", "serve", "models", "doctor", "bench", "demo", "profile"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main([subcmd, "--help"])
            self.assertEqual(ctx.exception.code, 0, f"shobdo {subcmd} --help failed")
            self.assertNotIn("\u2014", buf.getvalue())

        owned_files = (
            "shobdo/server.py",
            "shobdo/cli.py",
            "benchmarks/profile_onnx_suite.py",
            "tests/test_server_observability_and_profile.py",
        )
        for rel in owned_files:
            content = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("\u2014", content, f"Found forbidden em-dash in {rel}")


if __name__ == "__main__":
    unittest.main()
