"""Unit & integration tests for Shobdo server observability, pipelines, and ONNX suite profiling."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import (
    EM_DASH, MODELS_DIR, REPO_ROOT, assert_all_numbers_finite, http_request,
    make_wav_bytes, raw_http_exchange, server_ctx, strict_json_loads,
)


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
        assert_all_numbers_finite(snap)
        self.assertEqual((snap["total_requests"], snap["total_errors"]), (103, 3))
        sense_ep = snap["endpoints"]["/v1/sense"]
        self.assertEqual((sense_ep["requests"], sense_ep["errors"], sense_ep["status_codes"], sense_ep["latency_ms"]["count"]), (101, 1, {"200": 100, "400": 1}, 100))
        for k, exp, pl in (("min", 2.0, 3), ("max", 100.0, 3), ("p50", 51.5, 2), ("p95", 96.05, 2), ("p99", 100.0, 2)):
            self.assertAlmostEqual(sense_ep["latency_ms"][k], exp, places=pl)
        self.assertEqual((snap["endpoints"]["/unmatched"]["requests"], snap["endpoints"]["/unmatched"]["errors"]), (2, 2))
        self.assertNotIn("/v1/does-not-exist-123", snap["endpoints"])

        m2 = ServerMetrics(ring_size=5)
        for v in (50.0, 10.0, 40.0, 20.0, 30.0):
            m2.record("/v1/health", 200, v)
        lat2 = m2.snapshot()["endpoints"]["/v1/health"]["latency_ms"]
        self.assertEqual((lat2["p50"], lat2["p95"], lat2["p99"], lat2["mean"]), (30.0, 48.0, 49.6, 30.0))
        for v in (100.0, 200.0, 300.0, 400.0, 500.0):
            m2.record("/v1/health", 200, v)
        s2 = m2.snapshot()["endpoints"]["/v1/health"]
        self.assertEqual((s2["requests"], s2["latency_ms"]["min"], s2["latency_ms"]["p50"], s2["latency_ms"]["p99"]), (10, 100.0, 300.0, 496.0))

        prom = m.to_prometheus()
        self.assertTrue(EM_DASH not in prom and prom.endswith("\n"))
        for tok in ("# HELP shobdo_http_requests_total", "# TYPE shobdo_http_requests_total counter", "# TYPE shobdo_http_request_duration_ms summary", 'shobdo_http_requests_total{endpoint="/v1/sense"} 101', 'shobdo_http_errors_total{endpoint="/v1/sense"} 1', 'shobdo_http_request_duration_ms{endpoint="/v1/sense",quantile="0.5"}', 'shobdo_http_request_duration_ms{endpoint="/v1/sense",quantile="0.95"}', 'shobdo_http_request_duration_ms{endpoint="/v1/sense",quantile="0.99"}'):
            self.assertIn(tok, prom)

    def test_metrics_thread_safety_under_concurrent_writes(self) -> None:
        from shobdo.server import ServerMetrics

        m, errors = ServerMetrics(ring_size=512), []
        def _worker(tid: int) -> None:
            try:
                for i in range(50):
                    m.record("/v1/ocr", 200 if (i % 5) else 503, float(tid + i))
            except Exception as exc:
                errors.append(exc)

        ths = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
        for th in ths: th.start()
        for th in ths: th.join()
        snap = m.snapshot()
        self.assertEqual((errors, snap["total_requests"], snap["total_errors"], snap["endpoints"]["/v1/ocr"]["requests"]), ([], 400, 80, 400))


class TestServerObservabilityAndPipelines(unittest.TestCase):
    def test_loopback_detection_helper(self) -> None:
        from shobdo.server import _is_loopback_host

        for h in ("127.0.0.1", "127.0.1.1", "localhost", "::1", "[::1]"):
            self.assertTrue(_is_loopback_host(h))
        for h in ("0.0.0.0", "::", "192.168.1.50", ""):
            self.assertFalse(_is_loopback_host(h))

    def test_v1_health_models_metrics_and_pipeline_errors_unloaded_server(self) -> None:
        from shobdo.server import MAX_REQUEST_BYTES, ShobdoBackend, create_server

        with tempfile.TemporaryDirectory() as empty_tmp, server_ctx(ShobdoBackend()) as (srv, base):
            srv.models_dir = MODELS_DIR
            st_h, _, raw_h = http_request(f"{base}/health")
            self.assertEqual((st_h, strict_json_loads(raw_h.decode())), (200, {"status": "ok", "version": "2.0.0", "schema_version": "2"}))
            st_v1h, _, raw_v1h = http_request(f"{base}/v1/health")
            v1h = strict_json_loads(raw_v1h.decode())
            assert_all_numbers_finite(v1h)
            self.assertEqual((st_v1h, v1h["status"], v1h["version"], Path(v1h["models_dir"]).resolve(), v1h["loaded_modalities"], v1h["available_artifacts"], v1h["total_shipped_artifacts"], v1h["loopback_only"]), (200, "ok", "2.0.0", MODELS_DIR.resolve(), [], 7, 7, True))
            self.assertGreaterEqual(v1h["uptime_s"], 0.0)

            st_m, _, raw_m = http_request(f"{base}/v1/models")
            models_resp = strict_json_loads(raw_m.decode())
            v2_data = [m for m in models_resp["data"] if not m["id"].startswith("shobdo-v3")]
            v3_data = [m for m in models_resp["data"] if m["id"].startswith("shobdo-v3")]
            self.assertEqual((st_m, models_resp["object"], len(v2_data), len(v3_data), len(models_resp["artifacts"])), (200, "list", 4, 6, 7))
            for item in (*v2_data, *models_resp["artifacts"]):
                for k in ("id", "family", "sha256", "bytes", "on_disk", "under_30mb", "conv_integer_nodes"):
                    self.assertIn(k, item)
                self.assertTrue(len(item["sha256"]) == 64 and item["bytes"] > 0 and item["on_disk"] and item["under_30mb"] and item["conv_integer_nodes"] == 0 and not item["ready"])

            wb64, pb64 = base64.b64encode(b"wav").decode(), base64.b64encode(b"png").decode()
            bad_cases = [
                ("/v1/pipeline/speech-to-speech", b"{not-json", "application/json"), ("/v1/pipeline/speech-to-speech", b"[1, 2]", "application/json"),
                ("/v1/pipeline/speech-to-speech", b"{}", "application/json"), ("/v1/pipeline/speech-to-speech", b'{"audio_b64": "!!!not-base64!!!"}', "application/json"),
                ("/v1/pipeline/speech-to-speech", json.dumps({"audio_b64": wb64, "speed": -1.0}).encode(), "application/json"),
                ("/v1/pipeline/speech-to-speech", json.dumps({"audio_b64": wb64, "sample_rate": True}).encode(), "application/json"),
                ("/v1/pipeline/speech-to-speech", json.dumps({"audio_b64": wb64, "response_format": "mp3"}).encode(), "application/json"),
                ("/v1/pipeline/speech-to-speech", b"", "audio/wav"),
                ("/v1/pipeline/ocr-to-speech", b"{not-json", "application/json"), ("/v1/pipeline/ocr-to-speech", b"{}", "application/json"),
                ("/v1/pipeline/ocr-to-speech", b'{"image_b64": "!!!bad-b64!!!"}', "application/json"),
                ("/v1/pipeline/ocr-to-speech", json.dumps({"image_b64": pb64, "conf_threshold": 1.5}).encode(), "application/json"),
                ("/v1/pipeline/ocr-to-speech", json.dumps({"image_b64": pb64, "force_sense": "yes"}).encode(), "application/json"),
                ("/v1/pipeline/ocr-to-speech", b"", "image/png"),
            ]
            for route, payload, ct in bad_cases:
                st, _, raw = http_request(f"{base}{route}", method="POST", data=payload, headers={"Content-Type": ct})
                self.assertEqual(st, 400, f"Expected 400 on {route}")
                self.assertIn("error", strict_json_loads(raw.decode()))
                self.assertNotIn("Traceback", raw.decode())

            for route in ("/v1/pipeline/speech-to-speech", "/v1/pipeline/ocr-to-speech"):
                st_413, _, raw_413 = http_request(f"{base}{route}", method="POST", data=b"{}", headers={"Content-Type": "application/json", "Content-Length": str(MAX_REQUEST_BYTES + 1)})
                self.assertEqual(st_413, 413)
                self.assertIn("error", strict_json_loads(raw_413.decode()))

            port = srv.server_address[1]
            st_chk, hdrs_chk, raw_chk = raw_http_exchange(port, f"POST /v1/pipeline/ocr-to-speech HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{MAX_REQUEST_BYTES + 32:x}\r\n".encode("ascii"))
            self.assertEqual((st_chk, hdrs_chk.get("connection")), (413, "close"))
            self.assertIn("error", strict_json_loads(raw_chk.decode()))

            st_s2s, _, raw_s2s = http_request(f"{base}/v1/pipeline/speech-to-speech", method="POST", data=json.dumps({"audio_b64": base64.b64encode(make_wav_bytes()).decode()}).encode(), headers={"Content-Type": "application/json"})
            self.assertEqual((st_s2s, strict_json_loads(raw_s2s.decode())["missing_engines"]), (503, ["ear", "voice"]))
            self.assertNotIn("Traceback", raw_s2s.decode())
            st_o2s, _, raw_o2s = http_request(f"{base}/v1/pipeline/ocr-to-speech", method="POST", data=json.dumps({"image_b64": base64.b64encode(b"fake-png-bytes").decode()}).encode(), headers={"Content-Type": "application/json"})
            self.assertEqual((st_o2s, strict_json_loads(raw_o2s.decode())["missing_engines"]), (503, ["read", "voice"]))

            st_mj, hdr_mj, raw_mj = http_request(f"{base}/v1/metrics")
            mj = strict_json_loads(raw_mj.decode())
            assert_all_numbers_finite(mj)
            self.assertTrue(st_mj == 200 and "application/json" in hdr_mj.get("content-type", "") and mj["total_requests"] > 10 and mj["total_errors"] > 10)
            for ep in ("/v1/health", "/v1/models", "/v1/pipeline/speech-to-speech", "/v1/pipeline/ocr-to-speech"):
                self.assertIn(ep, mj["endpoints"])
            s2s_ep = mj["endpoints"]["/v1/pipeline/speech-to-speech"]
            self.assertTrue(s2s_ep["errors"] >= 9 and {"p50", "p95", "p99"} <= set(s2s_ep["latency_ms"]))

            st_mp, hdr_mp, raw_mp = http_request(f"{base}/v1/metrics?format=prometheus")
            prom_txt = raw_mp.decode("utf-8")
            self.assertTrue(st_mp == 200 and "text/plain; version=0.0.4" in hdr_mp.get("content-type", "") and EM_DASH not in prom_txt)
            for tok in ('shobdo_http_requests_total{endpoint="/v1/health"} 1', 'shobdo_http_responses_total{endpoint="/v1/pipeline/speech-to-speech",status="503"} 1', 'shobdo_http_responses_total{endpoint="/v1/pipeline/ocr-to-speech",status="413"} 2', 'quantile="0.99"'):
                self.assertIn(tok, prom_txt)

            st_mbad, _, raw_mbad = http_request(f"{base}/v1/metrics?format=xml")
            self.assertEqual(st_mbad, 400)
            self.assertIn("error", strict_json_loads(raw_mbad.decode()))

            srv_e = create_server("127.0.0.1", 0, backend=ShobdoBackend(), models_dir=Path(empty_tmp))
            th_e = threading.Thread(target=srv_e.serve_forever, daemon=True); th_e.start()
            try:
                pe = srv_e.server_address[1]
                self.assertEqual((http_request(f"http://127.0.0.1:{pe}/v1/health")[0], strict_json_loads(http_request(f"http://127.0.0.1:{pe}/v1/health")[2].decode())["available_artifacts"]), (200, 0))
                em = strict_json_loads(http_request(f"http://127.0.0.1:{pe}/v1/models")[2].decode())
                self.assertTrue(all(not a["on_disk"] for a in em["artifacts"]) and all(not m["on_disk"] for m in em["data"]))
            finally:
                srv_e.shutdown(); srv_e.server_close()

    def test_pipeline_endpoints_happy_path_and_missing_model_503(self) -> None:
        from shobdo.server import ShobdoBackend

        voice = SimpleNamespace(meta={"sample_rate": 24000}, speak=lambda text, voice="female", speed=1.0, **kw: ([0.0, 0.2, -0.2, 0.0] * 40, 24000))
        sense = SimpleNamespace(run=lambda text, mode="<bn>", **kw: "বাংলাদেশ সুন্দর" if (mode == "<fix>" and text == "বাংলাদেস সুন্দর") else (text if text.endswith("।") else f"{text}।"))
        ear = SimpleNamespace(transcribe=lambda audio_bytes, sample_rate=16000, **kw: "আমি বাংলায় গান গাই")
        read = SimpleNamespace(read_image=lambda img_bytes, **kw: [{"text": "বাংলাদেস সুন্দর", "conf": 0.80, "box": [0, 0, 120, 40]}])
        missing_ear = SimpleNamespace(transcribe=mock.Mock(side_effect=FileNotFoundError("shobdo-ear-fc22-int8.onnx not found")))

        with server_ctx(ShobdoBackend(voice=voice, sense=sense, ear=ear, read=read, models_dir=MODELS_DIR)) as (_srv, base):
            self.assertEqual(strict_json_loads(http_request(f"{base}/v1/health")[2].decode())["loaded_modalities"], ["voice", "sense", "ear", "read"])
            wav_b64 = base64.b64encode(make_wav_bytes()).decode("ascii")
            st_s2s, _, raw_s2s = http_request(f"{base}/v1/pipeline/speech-to-speech", method="POST", data=json.dumps({"audio_b64": wav_b64, "sense_mode": "<fix>", "voice": "bd_female", "speed": 1.05}).encode(), headers={"Content-Type": "application/json"})
            s2s_obj = strict_json_loads(raw_s2s.decode())
            dec_wav = base64.b64decode(s2s_obj["audio_wav_b64"])
            self.assertEqual((st_s2s, s2s_obj["ear_text"], s2s_obj["sense_text"], s2s_obj["sample_rate"], dec_wav[:4], s2s_obj["audio_bytes"]), (200, "আমি বাংলায় গান গাই", "আমি বাংলায় গান গাই।", 24000, b"RIFF", len(dec_wav)))
            self.assertIn("repair_decision", s2s_obj)

            st_w, hdr_w, raw_w = http_request(f"{base}/v1/pipeline/speech-to-speech", method="POST", data=json.dumps({"audio_b64": wav_b64, "response_format": "wav"}).encode(), headers={"Content-Type": "application/json"})
            self.assertTrue(st_w == 200 and raw_w[:4] == b"RIFF" and "audio/wav" in hdr_w.get("content-type", ""))

            st_o2s, _, raw_o2s = http_request(f"{base}/v1/pipeline/ocr-to-speech", method="POST", data=json.dumps({"image_b64": base64.b64encode(b"fake-png-bytes").decode(), "conf_threshold": 0.92, "voice": "in_female"}).encode(), headers={"Content-Type": "application/json"})
            o2s_obj = strict_json_loads(raw_o2s.decode())
            self.assertEqual((st_o2s, o2s_obj["raw_text"], o2s_obj["text"], base64.b64decode(o2s_obj["audio_wav_b64"])[:4], o2s_obj["repair_decisions"][0]["accepted"]), (200, "বাংলাদেস সুন্দর", "বাংলাদেশ সুন্দর", b"RIFF", True))

            st_r, _, raw_r = http_request(f"{base}/v1/pipeline/ocr-to-speech", method="POST", data=b"PNG-BINARY-DATA", headers={"Content-Type": "image/png"})
            self.assertEqual((st_r, strict_json_loads(raw_r.decode())["text"]), (200, "বাংলাদেশ সুন্দর"))

        with server_ctx(ShobdoBackend(voice=voice, ear=missing_ear)) as (_srv_f, base_f):
            st_f, _, raw_f = http_request(f"{base_f}/v1/pipeline/speech-to-speech", method="POST", data=json.dumps({"audio_b64": base64.b64encode(b"RIFF0000").decode()}).encode(), headers={"Content-Type": "application/json"})
            self.assertEqual(st_f, 503)
            self.assertIn("shobdo-ear-fc22-int8.onnx", strict_json_loads(raw_f.decode())["error"])
            self.assertNotIn("Traceback", raw_f.decode())


class TestProfileOnnxSuiteAndCli(unittest.TestCase):
    def test_profile_onnx_suite_manifest_audit_and_markdown(self) -> None:
        from benchmarks.profile_onnx_suite import format_profile_markdown, parse_threads_spec, run_onnx_suite_profile

        self.assertEqual(parse_threads_spec("4,1,2,2"), [1, 2, 4])
        for bad in ("", "0", "-1", "abc", "1,0"):
            with self.assertRaises(ValueError):
                parse_threads_spec(bad)

        report = run_onnx_suite_profile(MODELS_DIR, threads="1,2,4", mode="manifest")
        assert_all_numbers_finite(report)
        self.assertEqual((report["status"], report["integrity_ok"], report["effective_mode"], report["threads"]), ("ok", True, "manifest", [1, 2, 4]))
        summ = report["summary"]
        self.assertEqual((summ["onnx_total"], summ["onnx_present"], summ["onnx_passed"], summ["onnx_sha256_passed"], summ["onnx_under_30mb_passed"], summ["onnx_zero_conv_integer_passed"], summ["onnx_zero_matmul_nbits_passed"], summ["total_onnx_bytes"], summ["max_shard_bytes"], summ["total_parameters"], summ["total_graph_ops"], summ["total_quant_ops"]), (7, 7, 7, 7, 7, 7, 7, 96767087, 26972332, 78298588, 15465, 747))
        self.assertAlmostEqual(summ["total_onnx_mb"], 96.77, places=2)
        self.assertTrue(all(report["invariants"][k] for k in ("all_7_onnx_present", "all_under_30mb", "all_sha256_ok", "zero_conv_integer", "zero_matmul_nbits")))
        tp = report["thread_profile"]
        self.assertEqual((tp["live_ort_executed"], tp["telemetry_loaded"], len(tp["engines"])), (False, True, 5))
        for eng in tp["engines"].values():
            self.assertTrue(eng["status"] == "ok" and eng["recommended_edge_threads"] in (1, 2) and all(eng["per_thread"][t]["latency_ms"] > 0.0 for t in ("1", "2", "4")))

        md = format_profile_markdown(report)
        self.assertNotIn(EM_DASH, md)
        for tok in ("# Shobdo v2.0.0 ONNX Suite Profile", "## 1. Shipped v1.0.0 ONNX Shards", "## 2. Multi-Thread Edge CPU Profile (1T, 2T, 4T)", "shobdo-voice-v2-lite-int8.onnx", "shobdo-sense-decoder-int8.onnx", "shobdo-ear-fc22-int8.onnx", "shobdo-read-rec-int8.onnx", "96.77"):
            self.assertIn(tok, md)

    def test_profile_auto_fallback_and_live_mode_fail_closed_without_ort(self) -> None:
        from benchmarks.profile_onnx_suite import run_onnx_suite_profile

        with mock.patch("benchmarks.profile_onnx_suite._probe_module", side_effect=lambda name, *, include_providers=False: {"installed": False, "version": None, **({"providers": []} if include_providers else {})}):
            rep_auto = run_onnx_suite_profile(MODELS_DIR, threads="1,2,4", mode="auto")
            self.assertEqual((rep_auto["status"], rep_auto["effective_mode"], rep_auto["fallback_reason"], rep_auto["thread_profile"]["live_ort_executed"]), ("ok", "manifest", "onnxruntime_not_installed", False))
            rep_live = run_onnx_suite_profile(MODELS_DIR, threads="1,2,4", mode="live")
            self.assertEqual((rep_live["status"], rep_live["live_error"], rep_live["thread_profile"]["live_ort_executed"]), ("error", "onnxruntime_not_installed", False))

    def test_profile_tamper_detection_fails_closed(self) -> None:
        from benchmarks.profile_onnx_suite import main as profile_main

        target = "shobdo-read-det-int8.onnx"
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "models"; tdir.mkdir()
            for src in MODELS_DIR.iterdir():
                if src.is_file():
                    shutil.copy2(src, tdir / src.name) if src.name == target else os.symlink(src.resolve(), tdir / src.name)
            raw = bytearray((tdir / target).read_bytes()); raw[-1] ^= 0x01; (tdir / target).write_bytes(bytes(raw))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = profile_main(["--models-dir", str(tdir), "--mode", "manifest", "--json"])
            payload = strict_json_loads(buf.getvalue())
            self.assertEqual((rc, payload["status"], payload["integrity_ok"]), (1, "error", False))
            self.assertIn(target, payload["failed_files"])

    def test_profile_script_and_shobdo_profile_cli_subprocesses(self) -> None:
        p1 = subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "profile_onnx_suite.py"), "--models-dir", str(MODELS_DIR), "--threads", "1,2,4", "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
        self.assertEqual(p1.returncode, 0, p1.stderr)
        j1 = strict_json_loads(p1.stdout); assert_all_numbers_finite(j1)
        self.assertEqual((j1["summary"]["onnx_passed"], j1["summary"]["onnx_zero_conv_integer_passed"], j1["summary"]["onnx_zero_matmul_nbits_passed"]), (7, 7, 7))

        p2 = subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "profile_onnx_suite.py"), "--models-dir", str(MODELS_DIR), "--threads", "1,2,4"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertTrue("# Shobdo v2.0.0 ONNX Suite Profile" in p2.stdout and EM_DASH not in p2.stdout)

        p3 = subprocess.run([sys.executable, "-c", "import sys; from shobdo.cli import main; main(sys.argv[1:])", "profile", "--models-dir", str(MODELS_DIR), "--threads", "1,2,4", "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
        self.assertEqual(p3.returncode, 0, p3.stderr)
        j3 = strict_json_loads(p3.stdout); assert_all_numbers_finite(j3)
        self.assertEqual((j3["status"], j3["summary"]["onnx_sha256_passed"], j3["threads"]), ("ok", 7, [1, 2, 4]))

    def test_all_cli_subcommands_preserve_help_and_zero_em_dashes(self) -> None:
        from shobdo import cli

        for subcmd in ("phonology", "speak", "sense", "ear", "read", "serve", "models", "doctor", "bench", "demo", "profile"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as ctx:
                cli.main([subcmd, "--help"])
            self.assertEqual(ctx.exception.code, 0, f"shobdo {subcmd} --help failed")
            self.assertNotIn(EM_DASH, buf.getvalue())
        for rel in ("shobdo/server.py", "shobdo/cli.py", "benchmarks/profile_onnx_suite.py", "tests/test_server_observability_and_profile.py"):
            self.assertNotIn(EM_DASH, (REPO_ROOT / rel).read_text(encoding="utf-8"), f"Em-dash in {rel}")


if __name__ == "__main__":
    unittest.main()
