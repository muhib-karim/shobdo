"""Tests for RFC-7578 multipart ASR, OpenAPI 3.1.0 spec, and OpenAI quickstart."""
from __future__ import annotations

import ast
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import EM_DASH, REPO_ROOT, assert_all_numbers_finite, build_multipart, http_request, make_wav_bytes, raw_http_exchange, server_ctx, strict_json_loads

OPENAPI_DOC_PATH = REPO_ROOT / "docs" / "openapi.v1.json"
QUICKSTART_PATH = REPO_ROOT / "examples" / "openai_sdk_quickstart.py"


class TestMultipartParserUnit(unittest.TestCase):
    def test_binary_preservation_quoted_boundary_lf_and_rfc5987_filename(self) -> None:
        from shobdo.server import parse_multipart_form_data

        binary_audio = b"RIFF\x00\x01\xff\xfeWAVE\r\n--Bnd;Semi=1_not_boundary\r\n--Bnd;Semi=1-single-dash\r\n\r\n--Bnd;Semi=1--extra\r\n\x80\x81\x82"
        body, ctype = build_multipart([("model", b"shobdo-ear", None, None), ("file", binary_audio, "sample.wav", "audio/wav"), ("nbest_lm", b"true", None, None)], boundary="Bnd;Semi=1", quote_boundary=True)
        parts = parse_multipart_form_data(ctype, body)
        self.assertEqual(([p.name for p in parts], parts[0].body, parts[1].body, parts[1].filename, parts[1].content_type, parts[2].body), (["model", "file", "nbest_lm"], b"shobdo-ear", binary_audio, "sample.wav", "audio/wav", b"true"))
        lf_parts = parse_multipart_form_data("multipart/form-data; charset=utf-8; BOUNDARY=lfBnd", b"--lfBnd\nContent-Disposition: form-data; name=\"file\"; filename*=UTF-8''%E0%A6%AC%E0%A6%BE%E0%A6%82%E0%A6%B2%E0%A6%BE.wav\n\nWAVBYTES\n--lfBnd--\n")
        self.assertEqual((len(lf_parts), lf_parts[0].filename, lf_parts[0].body), (1, "বাংলা.wav", b"WAVBYTES"))

    def test_malformed_multipart_inputs_fail_closed(self) -> None:
        from shobdo.server import MAX_MULTIPART_PARTS, parse_multipart_form_data

        bad_cases = [
            ("application/json", b"{}"), ("multipart/form-data", b"--abc\r\n--abc--"), ("multipart/form-data; boundary=", b"--abc\r\n--abc--"),
            ('multipart/form-data; boundary=""', b"--abc\r\n--abc--"), ('multipart/form-data; boundary="unterminated', b"--abc--"),
            ("multipart/form-data; boundary=a; boundary=b", b"--a--"), ("multipart/form-data; boundary=has space", b"--has space--"),
            ("multipart/form-data; boundary=" + ("x" * 201), b"--" + (b"x" * 201) + b"--"), ("multipart/form-data; boundary=abc", b""), ("multipart/form-data; boundary=abc", b"--wrong\r\n--wrong--"),
            ("multipart/form-data; boundary=abc", b'--abc\r\nContent-Disposition: form-data; name="file"\r\n\r\nDATA'),
            ("multipart/form-data; boundary=abc", b'--abc\r\nContent-Disposition: form-data; name="file"\r\n--abc--'),
            ("multipart/form-data; boundary=abc", b"--abc\r\nContent-Type: audio/wav\r\n\r\nDATA\r\n--abc--"),
            ("multipart/form-data; boundary=abc", b'--abc\r\nContent-Disposition: attachment; name="file"\r\n\r\nDATA\r\n--abc--'),
            ("multipart/form-data; boundary=abc", b'--abc\r\nContent-Disposition: form-data; filename="a.wav"\r\n\r\nDATA\r\n--abc--'),
            ("multipart/form-data; boundary=abc", b'--abc\r\nContent-Disposition: form-data; name="file"\r\nContent-Transfer-Encoding: base64\r\n\r\nQQ==\r\n--abc--'),
        ]
        for ctype, body in bad_cases:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for ctype={ctype!r}"):
                parse_multipart_form_data(ctype, body)
        too_many, ct_many = build_multipart([(f"f{i}", b"v", None, None) for i in range(MAX_MULTIPART_PARTS + 1)])
        with self.assertRaises(ValueError):
            parse_multipart_form_data(ct_many, too_many)


class TestTranscriptionsMultipartAndBackwardCompat(unittest.TestCase):
    def test_multipart_happy_paths_forwarding_validation_413_json_compat_and_metrics(self) -> None:
        from shobdo.server import MAX_REQUEST_BYTES, ShobdoBackend

        class _RecEar:
            def __init__(self, txt="আমি বাংলায় গান গাই।"): self.transcript, self.calls, self.last_result = txt, [], None
            def transcribe(self, audio_bytes, sample_rate=None, beam_size=None, nbest_lm=None, lm_weight=None, word_bonus=None, return_details=False):
                self.calls.append({"audio_bytes": audio_bytes, "sample_rate": sample_rate, "beam_size": beam_size, "nbest_lm": nbest_lm, "lm_weight": lm_weight, "word_bonus": word_bonus, "return_details": return_details})
                self.last_result = {"text": self.transcript, "beam_size": 8 if beam_size is None else beam_size, "lm_rescored": bool(nbest_lm), "lm_weight": 0.10 if lm_weight is None else lm_weight, "word_bonus": 0.20 if word_bonus is None else word_bonus, "nbest": [{"text": self.transcript, "acoustic_score": -1.5, "lm_score": -0.3}]}
                return self.last_result if return_details else self.transcript

        ear, wav = _RecEar(), make_wav_bytes(sample_rate=16000, n_samples=3200)
        with server_ctx(ShobdoBackend(ear=ear)) as (srv, base):
            port = srv.server_address[1]
            b1, ct1 = build_multipart([("file", wav, "clip.wav", "audio/wav"), ("model", b"shobdo-ear", None, None), ("language", b"bn", None, None)])
            st, hdrs, raw = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=b1, headers={"Content-Type": ct1})
            obj = strict_json_loads(raw.decode("utf-8"))
            self.assertTrue((st, obj["text"], obj["language"], obj["model"], ear.calls[-1]["audio_bytes"]) == (200, "আমি বাংলায় গান গাই।", "bn", "shobdo-ear", wav) and "application/json" in hdrs.get("content-type", ""))

            b2, ct2 = build_multipart([("file", wav, "clip.wav", "audio/wav"), ("response_format", b"text", None, None)], boundary="----Quoted;Boundary=Text", quote_boundary=True)
            st_t, hdrs_t, raw_t = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=b2, headers={"Content-Type": ct2})
            self.assertEqual((st_t, hdrs_t.get("content-type"), raw_t.decode("utf-8"), ear.calls[-1]["audio_bytes"]), (200, "text/plain; charset=utf-8", "আমি বাংলায় গান গাই।", wav))

            b3, ct3 = build_multipart([("file", wav, "speech_bn.wav", "audio/wav"), ("model", b"whisper-1", None, None), ("language", b"bn", None, None), ("response_format", b"verbose_json", None, None), ("nbest_lm", b"true", None, None), ("lm_weight", b"0.125", None, None), ("word_bonus", b"0.25", None, None), ("beam_size", b"6", None, None), ("sample_rate", b"16000", None, None), ("timestamp_granularities[]", b"segment", None, None), ("timestamp_granularities[]", b"word", None, None)])
            st_v, _, raw_v = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=b3, headers={"Content-Type": ct3})
            vj = strict_json_loads(raw_v.decode("utf-8")); assert_all_numbers_finite(vj)
            self.assertEqual((st_v, vj["task"], vj["text"], vj["language"], vj["model"], vj["filename"], vj["audio_bytes"], vj["lm_rescored"], vj["nbest_lm"], vj["beam_size"]), (200, "transcribe", "আমি বাংলায় গান গাই।", "bn", "whisper-1", "speech_bn.wav", len(wav), True, True, 6))
            self.assertAlmostEqual(vj["duration"], 0.2, places=3); self.assertAlmostEqual(vj["lm_weight"], 0.125, places=6); self.assertAlmostEqual(vj["word_bonus"], 0.25, places=6)
            self.assertIsInstance(vj["nbest"], list)
            lc = ear.calls[-1]
            self.assertEqual((lc["nbest_lm"], lc["beam_size"], lc["sample_rate"], lc["return_details"]), (True, 6, 16000, True))
            self.assertAlmostEqual(lc["lm_weight"], 0.125, places=6); self.assertAlmostEqual(lc["word_bonus"], 0.25, places=6)

            bad_parts = [
                build_multipart([("model", b"shobdo-ear", None, None)]), build_multipart([("file", b"", "empty.wav", "audio/wav")]),
                build_multipart([("file", wav, "a.wav", "audio/wav"), ("file", wav, "b.wav", "audio/wav")]),
                build_multipart([("file", wav, "a.wav", "audio/wav"), ("response_format", b"srt", None, None)]),
                build_multipart([("file", wav, "a.wav", "audio/wav"), ("response_format", b"", None, None)]),
                build_multipart([("file", wav, "a.wav", "audio/wav"), ("lm_weight", b"nan", None, None)]),
                build_multipart([("file", wav, "a.wav", "audio/wav"), ("lm_weight", b"inf", None, None)]),
                build_multipart([("file", wav, "a.wav", "audio/wav"), ("word_bonus", b"-inf", None, None)]),
                build_multipart([("file", wav, "a.wav", "audio/wav"), ("word_bonus", b"not-a-float", None, None)]),
                build_multipart([("file", wav, "a.wav", "audio/wav"), ("nbest_lm", b"maybe", None, None)]),
                build_multipart([("file", wav, "a.wav", "audio/wav"), ("beam_size", b"0", None, None)]),
                build_multipart([("file", wav, "a.wav", "audio/wav"), ("model", b"\xff\xfe", None, None)]),
                (b"--abc\r\n--abc--\r\n", "multipart/form-data"), (b"--wrong\r\n--wrong--\r\n", "multipart/form-data; boundary=abc"),
                (b'--abc\r\nContent-Disposition: form-data; name="file"\r\n\r\nRIFF0000', "multipart/form-data; boundary=abc"),
            ]
            for payload, ct in bad_parts:
                st_b, _, raw_b = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=payload, headers={"Content-Type": ct})
                self.assertTrue(st_b == 400 and "error" in strict_json_loads(raw_b.decode("utf-8")) and "Traceback" not in raw_b.decode("utf-8"), f"Expected 400 for ct={ct!r}")

            st_413, _, raw_413 = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=b"--abc--", headers={"Content-Type": "multipart/form-data; boundary=abc", "Content-Length": str(MAX_REQUEST_BYTES + 1)})
            self.assertTrue(st_413 == 413 and "error" in strict_json_loads(raw_413.decode("utf-8")))
            st_chk, hdrs_chk, raw_chk = raw_http_exchange(port, f"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: multipart/form-data; boundary=abc\r\nTransfer-Encoding: chunked\r\n\r\n{MAX_REQUEST_BYTES + 64:x}\r\n".encode("ascii"))
            self.assertTrue((st_chk, hdrs_chk.get("connection")) == (413, "close") and "error" in strict_json_loads(raw_chk.decode("utf-8")))

            wav_b64 = base64.b64encode(wav).decode("ascii")
            st_j, _, raw_j = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=json.dumps({"audio_b64": wav_b64, "model": "shobdo-ear", "language": "bn", "nbest_lm": True, "lm_weight": 0.10, "word_bonus": 0.20}).encode("utf-8"), headers={"Content-Type": "application/json"})
            j_obj = strict_json_loads(raw_j.decode("utf-8"))
            self.assertEqual((st_j, j_obj["text"], j_obj["language"], j_obj["lm_rescored"], ear.calls[-1]["nbest_lm"]), (200, "আমি বাংলায় গান গাই।", "bn", True, True))
            st_jt, hdrs_jt, raw_jt = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=json.dumps({"audio_b64": wav_b64, "response_format": "text"}).encode("utf-8"), headers={"Content-Type": "application/json"})
            self.assertEqual((st_jt, hdrs_jt.get("content-type"), raw_jt.decode("utf-8")), (200, "text/plain; charset=utf-8", "আমি বাংলায় গান গাই।"))

            for bad_json in (b"{not-json", b"{}", b'{"audio_b64": "!!!not-base64!!!"}', f'{{"audio_b64": "{wav_b64}", "lm_weight": NaN}}'.encode("utf-8"), json.dumps({"audio_b64": wav_b64, "nbest_lm": "yes"}).encode("utf-8"), json.dumps({"audio_b64": wav_b64, "response_format": "xml"}).encode("utf-8")):
                st_jb, _, raw_jb = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=bad_json, headers={"Content-Type": "application/json"})
                self.assertTrue(st_jb == 400 and "error" in strict_json_loads(raw_jb.decode("utf-8")))

            st_raw, _, raw_r = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=wav, headers={"Content-Type": "audio/wav"})
            self.assertEqual((st_raw, strict_json_loads(raw_r.decode("utf-8"))["text"]), (200, "আমি বাংলায় গান গাই।"))
            self.assertEqual(http_request(f"{base}/v1/openapi.json")[0], 200)
            st_m, _, raw_m = http_request(f"{base}/v1/metrics"); metrics = strict_json_loads(raw_m.decode("utf-8"))
            self.assertTrue(st_m == 200 and "/v1/audio/transcriptions" in metrics["endpoints"] and "/unmatched" not in metrics["endpoints"] and metrics["endpoints"]["/v1/openapi.json"]["requests"] == 1 and metrics["endpoints"]["/v1/audio/transcriptions"]["requests"] >= 10)
            st_mp, _, raw_mp = http_request(f"{base}/v1/metrics?format=prometheus"); prom = raw_mp.decode("utf-8")
            self.assertTrue(st_mp == 200 and 'shobdo_http_requests_total{endpoint="/v1/openapi.json"} 1' in prom and 'shobdo_http_requests_total{endpoint="/v1/audio/transcriptions"}' in prom)

    def test_unloaded_ear_returns_503_for_multipart_and_json(self) -> None:
        from shobdo.server import ShobdoBackend

        with server_ctx(ShobdoBackend()) as (_srv, base):
            mp_body, mp_ct = build_multipart([("file", make_wav_bytes(), "a.wav", "audio/wav")])
            st_mp, _, raw_mp = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=mp_body, headers={"Content-Type": mp_ct})
            self.assertTrue(st_mp == 503 and "error" in strict_json_loads(raw_mp.decode("utf-8")))
            st_js, _, raw_js = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=json.dumps({"audio_b64": base64.b64encode(b"RIFF0000").decode()}).encode("utf-8"), headers={"Content-Type": "application/json"})
            self.assertTrue(st_js == 503 and "error" in strict_json_loads(raw_js.decode("utf-8")))


class TestOpenApiSpecAndQuickstart(unittest.TestCase):
    def _extract_server_routes_from_ast(self) -> set[str]:
        tree = ast.parse((REPO_ROOT / "shobdo" / "server.py").read_text(encoding="utf-8"), filename="shobdo/server.py")
        return {
            sub.comparators[0].value
            for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in ("_handle_get", "_handle_post")
            for sub in ast.walk(node) if isinstance(sub, ast.Compare) and len(sub.ops) == 1 and isinstance(sub.ops[0], ast.Eq)
            and isinstance(sub.left, ast.Name) and sub.left.id == "path" and isinstance(sub.comparators[0], ast.Constant) and isinstance(sub.comparators[0].value, str) and sub.comparators[0].value.startswith("/")
        }

    def _assert_all_refs_resolve(self, doc: dict) -> None:
        refs: list[str] = []
        def _walk(obj: object) -> None:
            if isinstance(obj, dict):
                self.assertNotIn("nullable", obj)
                if "$ref" in obj: refs.append(str(obj["$ref"]))
                for v in obj.values(): _walk(v)
            elif isinstance(obj, list):
                for item in obj: _walk(item)
        _walk(doc)
        self.assertGreater(len(refs), 10)
        for ref in refs:
            self.assertTrue(ref.startswith("#/"))
            cur: object = doc
            for part in ref[2:].split("/"):
                self.assertIsInstance(cur, dict); assert isinstance(cur, dict); self.assertIn(part, cur); cur = cur[part]

    def test_live_openapi_endpoint_matches_committed_file_and_covers_all_server_routes(self) -> None:
        from shobdo._version import __version__
        from shobdo.openapi_spec import build_openapi_spec, render_openapi_json
        from shobdo.server import ShobdoBackend, _KNOWN_ENDPOINTS

        self.assertTrue(OPENAPI_DOC_PATH.is_file())
        committed_raw = OPENAPI_DOC_PATH.read_text(encoding="utf-8")
        committed_spec, generated_spec = strict_json_loads(committed_raw), build_openapi_spec()
        self.assertEqual((committed_spec, committed_raw), (generated_spec, render_openapi_json(generated_spec)))
        with server_ctx(ShobdoBackend()) as (_srv, base):
            st, hdrs, raw = http_request(f"{base}/v1/openapi.json")
            self.assertTrue((st, strict_json_loads(raw.decode("utf-8"))) == (200, committed_spec) and "application/json" in hdrs.get("content-type", ""))
        assert_all_numbers_finite(committed_spec)
        self.assertEqual((committed_spec["openapi"], committed_spec["info"]["version"]), ("3.1.0", __version__))
        self._assert_all_refs_resolve(committed_spec)

        ast_routes = self._extract_server_routes_from_ast()
        self.assertTrue(ast_routes == set(_KNOWN_ENDPOINTS) and set(committed_spec["paths"].keys()) == ast_routes)
        op_ids = []
        for item in committed_spec["paths"].values():
            for method, op in item.items():
                op_ids.append(op["operationId"]); self.assertIn("200", op["responses"])
                if method == "post":
                    for code in ("400", "413", "503"): self.assertIn(code, op["responses"])
        self.assertEqual(len(op_ids), len(set(op_ids)))
        tr_post = committed_spec["paths"]["/v1/audio/transcriptions"]["post"]
        self.assertTrue({"multipart/form-data", "application/json"} <= set(tr_post["requestBody"]["content"]) and {"application/json", "text/plain"} <= set(tr_post["responses"]["200"]["content"]))

    def test_openapi_spec_cli_check_write_and_drift_detection(self) -> None:
        res_ok = subprocess.run([sys.executable, "-m", "shobdo.openapi_spec", "--check"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15)
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr + res_ok.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_spec = Path(tmp) / "openapi.tmp.json"
            self.assertEqual(subprocess.run([sys.executable, "-m", "shobdo.openapi_spec", "--write", "--output", str(tmp_spec)], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15).returncode, 0)
            self.assertEqual(tmp_spec.read_text(encoding="utf-8"), OPENAPI_DOC_PATH.read_text(encoding="utf-8"))
            self.assertEqual(subprocess.run([sys.executable, "-m", "shobdo.openapi_spec", "--check", "--output", str(tmp_spec)], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15).returncode, 0)
            tmp_spec.write_text('{"openapi": "3.0.0"}\n', encoding="utf-8")
            res_drift = subprocess.run([sys.executable, "-m", "shobdo.openapi_spec", "--check", "--output", str(tmp_spec)], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15)
            self.assertTrue(res_drift.returncode == 1 and "drift" in res_drift.stderr.lower())

    def test_openai_sdk_quickstart_dry_run_completes_fast(self) -> None:
        self.assertTrue(QUICKSTART_PATH.is_file() and "from openai import OpenAI" in QUICKSTART_PATH.read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        res_txt = subprocess.run([sys.executable, str(QUICKSTART_PATH), "--dry-run"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15)
        self.assertTrue(res_txt.returncode == 0 and "DRY-RUN OK" in res_txt.stdout and (time.perf_counter() - t0) < 5.0, res_txt.stderr + res_txt.stdout)
        res_json = subprocess.run([sys.executable, str(QUICKSTART_PATH), "--dry-run", "--nbest-lm", "--response-format", "verbose_json", "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15)
        self.assertEqual(res_json.returncode, 0, res_json.stderr + res_json.stdout)
        payload = strict_json_loads(res_json.stdout)
        self.assertTrue(payload["dry_run"] and payload["text_plain_verified"] and payload["asr_payload"]["lm_rescored"] and payload["openapi_version"] == "3.1.0" and payload["tts_wav_bytes"] > 44)

    def test_zero_em_dashes_and_no_cgi_import_in_owned_files(self) -> None:
        for rel in ("shobdo/server.py", "shobdo/openapi_spec.py", "docs/openapi.v1.json", "examples/openai_sdk_quickstart.py", "tests/test_openapi_and_multipart.py"):
            content = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, content, f"Em-dash in {rel}")
            if rel.endswith(".py"):
                for node in ast.walk(ast.parse(content, filename=rel)):
                    if isinstance(node, ast.Import):
                        for alias in node.names: self.assertNotEqual(alias.name, "cgi")
                    elif isinstance(node, ast.ImportFrom):
                        self.assertNotEqual(node.module, "cgi")


if __name__ == "__main__":
    unittest.main()
