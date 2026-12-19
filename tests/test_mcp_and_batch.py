"""Unittest suite for Shobdo MCP Server (`shobdo.mcp_server`) and Batch Engine (`shobdo.batch`)."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from shobdo.batch import BATCH_MODES, build_input_manifest, run_batch_job
from shobdo.mcp_server import ERR_INVALID_PARAMS, ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, ERR_PARSE, SENSE_MODES, EngineRegistry, ShobdoMCPServer, strict_json_dumps
from tests._helpers import EM_DASH, REPO_ROOT, MockSense as _MockSense, assert_pure_stdlib, write_png as _write_tiny_png, write_wav as _write_tiny_wav


def _mk_mocks():
    class _V:
        calls: list[dict] = []
        def speak_to_wav(self, text, output_path, voice="female", speed=1.0, pitch_shift=0.0, pitch_range=1.0, ssml=None):
            self.calls.append({"text": text, "output_path": str(output_path), "voice": voice, "speed": speed, "pitch_shift": pitch_shift, "pitch_range": pitch_range, "ssml": ssml})
            return _write_tiny_wav(Path(output_path), sample_rate=24000, n_frames=2400)
    class _E:
        calls: list[dict] = []
        def transcribe_with_details(self, audio_path, sample_rate=16000, beam_size=8, nbest_lm=None, lm_path=None, lm_weight=None, word_bonus=None):
            ls = str(lm_path) if lm_path is not None else None
            self.calls.append({"audio_path": str(audio_path), "sample_rate": sample_rate, "beam_size": beam_size, "nbest_lm": nbest_lm, "lm_path": ls, "lm_weight": lm_weight, "word_bonus": word_bonus})
            return {"text": "আমি বাংলায় গান গাই", "beam_size": beam_size, "lm_rescored": bool(nbest_lm), "lm_type": "kn3" if nbest_lm else "none",
                    "lm_weight": 0.45 if lm_weight is None else lm_weight, "word_bonus": 0.25 if word_bonus is None else word_bonus, "lm_path": ls,
                    "nbest": [{"text": "আমি বাংলায় গান গাই", "score": -1.25}, {"text": "আমি বাংলাই গান গাই", "score": -2.10}]}
    class _R:
        calls: list[dict] = []
        def read_image(self, image_path, sense=None, conf_threshold=0.92):
            self.calls.append({"image_path": str(image_path), "has_sense": sense is not None, "conf_threshold": conf_threshold})
            return [{"text": sense.run("বাংলাদেশ সুন্দর", mode="<fix>") if sense is not None else "বাংলাদেশ সুন্দর", "conf": 0.965, "box": [4, 2, 180, 34]}, {"text": "শব্দ এআই", "conf": 0.981, "box": [4, 40, 120, 70]}]
    return _MockSense(), _V(), _E(), _R()


def _rpc(srv: ShobdoMCPServer, rid: int | str, method: str, params: dict | None = None) -> dict:
    msg = {"jsonrpc": "2.0", "id": rid, "method": method, **({"params": params} if params is not None else {})}
    resp = srv.handle_message(msg)
    assert resp is not None
    return resp


def _tool_ok(srv: ShobdoMCPServer, rid: int | str, name: str, arguments: dict) -> dict:
    resp = _rpc(srv, rid, "tools/call", {"name": name, "arguments": arguments})
    assert not resp["result"]["isError"], resp
    return json.loads(resp["result"]["content"][0]["text"])


class TestMCPProtocolAndZeroDepTools(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        r = Path(self._tmp.name)
        self.allowed_root, self.output_dir, self.models_dir = r / "workspace", r / "mcp_out", r / "models"
        for d in (self.allowed_root, self.output_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.server = ShobdoMCPServer(models_dir=self.models_dir, output_dir=self.output_dir, allowed_root=self.allowed_root, auto_load=False)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_protocol_handshake_ping_tools_and_resources(self) -> None:
        ir = _rpc(self.server, 1, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
        self.assertTrue(ir["result"]["protocolVersion"] == "2024-11-05" and ir["result"]["serverInfo"]["name"] == "shobdo-mcp"
                        and {"tools", "resources"} <= set(ir["result"]["capabilities"].keys()))
        self.assertEqual(_rpc(self.server, "init-2", "initialize", {"protocolVersion": "2025-03-26"})["result"]["protocolVersion"], "2025-03-26")
        self.assertTrue(self.server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None and _rpc(self.server, 2, "ping")["result"] == {})
        tools = _rpc(self.server, 3, "tools/list")["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["shobdo_phonemize", "shobdo_normalize", "shobdo_sense", "shobdo_speak_wav", "shobdo_transcribe_wav", "shobdo_read_image", "shobdo_models_info", "shobdo_doctor", "shobdo_enhance_wav", "shobdo_diarize_wav", "shobdo_verify_speaker", "shobdo_bridge_embed", "shobdo_bridge_search", "shobdo_vibe_analyze", "shobdo_rank_rerank", "shobdo_call_center_audit", "shobdo_v3_dictate", "shobdo_v3_ground_medicine", "shobdo_v3_explain_prescription", "shobdo_v3_error_anatomy"])
        self.assertTrue(all(t["inputSchema"]["type"] == "object" and not t["inputSchema"]["additionalProperties"] for t in tools))
        uris = [r["uri"] for r in _rpc(self.server, 4, "resources/list")["result"]["resources"]]
        self.assertTrue({"shobdo://registry/v2", "shobdo://phonology/rules-v2", "shobdo://sense/modes", "shobdo://server/status"} <= set(uris))
        for uri in uris:
            c = _rpc(self.server, f"r-{uri}", "resources/read", {"uri": uri})["result"]["contents"]
            self.assertTrue(len(c) == 1 and c[0]["uri"] == uri and isinstance(json.loads(c[0]["text"]), dict))
        self.assertEqual((_rpc(self.server, 5, "resources/read", {"uri": "file:///etc/passwd"})["error"]["code"], _rpc(self.server, 6, "nope/method")["error"]["code"],
                          _rpc(self.server, 7, "tools/call", {"name": "shobdo_unknown", "arguments": {}})["error"]["code"],
                          json.loads(self.server.handle_line("{not valid json") or "{}")["error"]["code"],
                          json.loads(self.server.handle_line('{"jsonrpc":"2.0","id":8,"method":"ping","params":{"x":NaN}}') or "{}")["error"]["code"],
                          self.server.handle_message({"jsonrpc": "1.0", "id": 9, "method": "ping"})["error"]["code"]),
                         (ERR_INVALID_PARAMS, ERR_METHOD_NOT_FOUND, ERR_INVALID_PARAMS, ERR_PARSE, ERR_PARSE, ERR_INVALID_REQUEST))

    def test_zero_dep_phonemize_normalize_models_info_and_doctor(self) -> None:
        ph = _tool_ok(self.server, 10, "shobdo_phonemize", {"text": "বিজ্ঞান", "rules": "v2", "schema": 2, "include_trace": True})
        self.assertTrue((ph["rules"], ph["schema"], len(ph["symbols"]), len(ph["weights"])) == ("v2", 2, len(ph["token_ids"]), len(ph["token_ids"]))
                        and ph["ipa"].startswith("/") and ph["ipa"].endswith("/") and "g" in ph["phonemes"] and "trace" in ph)
        nm = _tool_ok(self.server, 11, "shobdo_normalize", {"text": "ব\u09be\u09a1\u09bc\u09bf ৳২৫,০০০ এবং CPU।"})
        self.assertTrue("বা\u09dcি" in nm["nfc_nukta_text"] and "পঁচিশ হাজার" in nm["normalized_text"] and nm["script_audit"]["input"]["decomposed_nukta_count"] >= 1
                        and nm["script_audit"]["output"]["decomposed_nukta_count"] == 0 and "CPU" in nm["romanization_audit"]["latin_tokens"] and len(nm["trace"]) >= 2)
        md = _tool_ok(self.server, 12, "shobdo_models_info", {"verify_sha256": True})
        expected_families = {"voice", "sense", "ear", "read", "pulse", "embed", "guard", "clear", "echo", "bridge", "vibe", "rank"}
        self.assertEqual((md["schema_version"], set(md["families"].keys()), md["summary"]["present_files"]), (2, expected_families, 0))
        dd = _tool_ok(self.server, 13, "shobdo_doctor", {"verify_sha256": False, "check_onnx_ops": False})
        self.assertTrue(dd["status"] in ("healthy", "degraded", "error") and dd["summary"]["probes_passed"] >= 1)

    def test_piped_stdio_subprocess_phonemize_and_models_info(self) -> None:
        req = "\n".join(strict_json_dumps(m) for m in (
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "sub", "version": "1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"}, {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "shobdo_phonemize", "arguments": {"text": "স্বাধীন বাংলা"}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "shobdo_models_info", "arguments": {"verify_sha256": False, "family": "voice"}}},
        )) + "\n"
        proc = subprocess.run([sys.executable, "-m", "shobdo.mcp_server", "--models-dir", str(self.models_dir), "--output-dir", str(self.output_dir), "--allowed-root", str(self.allowed_root), "--no-autoload"],
                              input=req, text=True, capture_output=True, cwd=str(REPO_ROOT), env={**os.environ, "PYTHONPATH": str(REPO_ROOT)}, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        resps = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        ph_p = json.loads(resps[2]["result"]["content"][0]["text"])
        self.assertTrue([r["id"] for r in resps] == [1, 2, 3, 4] and resps[0]["result"]["protocolVersion"] == "2025-03-26" and resps[1]["result"] == {}
                        and ph_p["token_count"] > 4 and ph_p["ipa"].startswith("/") and list(json.loads(resps[3]["result"]["content"][0]["text"])["families"].keys()) == ["voice"])


class TestMCPMockedEnginesAndSandboxSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        r = Path(self._tmp.name)
        self.allowed_root, self.outside_root, self.output_dir, self.models_dir = r / "allowed", r / "outside", r / "output", r / "models"
        for d in (self.allowed_root, self.outside_root, self.output_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.mock_sense, self.mock_voice, self.mock_ear, self.mock_read = _mk_mocks()
        self.registry = EngineRegistry(voice=self.mock_voice, sense=self.mock_sense, ear=self.mock_ear, read=self.mock_read, models_dir=self.models_dir, auto_load=False)
        self.server = ShobdoMCPServer(models_dir=self.models_dir, output_dir=self.output_dir, allowed_root=self.allowed_root, registry=self.registry)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_mocked_sense_all_10_modes_and_act_telemetry(self) -> None:
        for idx, mode in enumerate(SENSE_MODES, 1):
            d = _tool_ok(self.server, idx, "shobdo_sense", {"text": "ami bangla likhi", "mode": mode, "beam_size": 2})
            tel = d["act_telemetry"]
            self.assertTrue(d["mode"] == mode and mode in d["output"] and tel["enc_loops"] == 4 and "recommended_exit_loop" in tel)
            if mode in ("<g2p>", "<roman>"):
                self.assertEqual((tel["recommended_exit_loop"], tel["estimated_flops_saved_pct"]), (2, 50.0))
        self.assertEqual((len(self.mock_sense.calls), _rpc(self.server, 99, "tools/call", {"name": "shobdo_sense", "arguments": {"text": "hi", "mode": "<invalid>"}})["error"]["code"]), (10, ERR_INVALID_PARAMS))

    def test_mocked_speak_wav_transcribe_wav_and_read_image(self) -> None:
        sp = _tool_ok(self.server, 1, "shobdo_speak_wav", {"text": "আমি বাংলায় গান গাই।", "output_path": "clips/hello.wav", "voice": "bd_female", "speed": 1.05})
        ow = Path(sp["output_path"])
        self.assertTrue(ow.is_file() and ow.resolve().is_relative_to(self.output_dir.resolve()) and (sp["sample_rate"], sp["relative_path"]) == (24000, "clips/hello.wav") and sp["bytes"] > 44)
        wav_in = _write_tiny_wav(self.allowed_root / "audio" / "sample.wav", sample_rate=16000, n_frames=1600)
        (self.models_dir / "shobdo-ear-kn3-lm.json.gz").write_bytes(b"mock-kn3")
        ear = _tool_ok(self.server, 2, "shobdo_transcribe_wav", {"audio_path": "audio/sample.wav", "beam_size": 8, "nbest_lm": True})
        self.assertTrue(ear["text"] == "আমি বাংলায় গান গাই" and Path(ear["audio_path"]).resolve() == wav_in.resolve() and ear["telemetry"]["lm_rescored"] and (ear["telemetry"]["lm_type"], ear["telemetry"]["beam_size"]) == ("kn3", 8))
        img_in = _write_tiny_png(self.allowed_root / "scans" / "page1.png")
        rd = _tool_ok(self.server, 3, "shobdo_read_image", {"image_path": "scans/page1.png", "conf_threshold": 0.92, "use_sense_fix": True})
        self.assertTrue(rd["line_count"] == 2 and Path(rd["image_path"]).resolve() == img_in.resolve() and rd["sense_fix_enabled"] and "<fix>" in rd["lines"][0]["text"])

    def test_sandbox_rejects_traversal_null_bytes_and_symlink_escapes(self) -> None:
        ow, op = _write_tiny_wav(self.outside_root / "secret.wav"), _write_tiny_png(self.outside_root / "secret.png")
        (self.allowed_root / "link_escape.wav").symlink_to(ow); (self.allowed_root / "link_escape.png").symlink_to(op); (self.allowed_root / "dir_escape").symlink_to(self.outside_root)
        (self.output_dir / "escape_out.wav").symlink_to(self.outside_root / "pwned.wav"); (self.output_dir / "escape_dir").symlink_to(self.outside_root)
        for tn, fd, ex, bads, calls, bi in (
            ("shobdo_speak_wav", "output_path", {"text": "বাংলা"}, ["../outside.wav", "..\\outside.wav", "sub/../../outside.wav", "good\x00evil.wav", str(self.outside_root / "abs_escape.wav"), "escape_out.wav", "escape_dir/pwned.wav", "evil.sh"], self.mock_voice.calls, 100),
            ("shobdo_transcribe_wav", "audio_path", {}, ["../outside/secret.wav", "..\\outside\\secret.wav", "audio\x00.wav", str(ow), "link_escape.wav", "dir_escape/secret.wav"], self.mock_ear.calls, 200),
            ("shobdo_read_image", "image_path", {}, ["../outside/secret.png", "scans\x00.png", str(op), "link_escape.png", "dir_escape/secret.png"], self.mock_read.calls, 300),
        ):
            for idx, bp in enumerate(bads, bi):
                resp = _rpc(self.server, idx, "tools/call", {"name": tn, "arguments": {**ex, fd: bp}})
                self.assertTrue("error" in resp and resp["error"]["code"] == ERR_INVALID_PARAMS)
            self.assertEqual(len(calls), 0)
        self.assertFalse((self.outside_root / "pwned.wav").exists())

    def test_in_process_serve_stdio_eof_shutdown(self) -> None:
        bo = io.StringIO()
        self.assertEqual(self.server.serve_stdio(stdin=io.StringIO(strict_json_dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n\n"), stdout=bo), 0)
        lns = [ln for ln in bo.getvalue().splitlines() if ln.strip()]
        self.assertTrue(len(lns) == 1 and json.loads(lns[0])["result"] == {})


class TestResumableBatchEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _wj(self, path: Path, rows: list[dict | str]) -> Path:
        path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        return path

    def test_phonemize_batch_full_run_and_resume_idempotency(self) -> None:
        inj, outj, repj = self._wj(self.tmp_root / "phon_in.jsonl", [{"id": "p1", "text": "বিজ্ঞান"}, {"id": "p2", "text": "স্বাধীন বাংলা"}, {"id": "p3", "text": "৳২৫০ টাকা"}]), self.tmp_root / "phon_out.jsonl", self.tmp_root / "phon_report.json"
        s1 = run_batch_job(mode="phonemize", input_path=inj, output_path=outj, report_path=repj, resume=False)
        self.assertTrue((s1["total"], s1["processed"], s1["skipped_resumed"], s1["failed"], len(s1["input_sha256"])) == (3, 3, 0, 0, 64) and s1["items_per_sec"] > 0.0 and s1["p95_ms"] >= s1["p50_ms"] and repj.is_file())
        rows = [json.loads(ln) for ln in outj.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertTrue([r["id"] for r in rows] == ["p1", "p2", "p3"] and all(r["status"] == "ok" and r["latency_ms"] >= 0.0 and r["result"]["ipa"].startswith("/") for r in rows))
        s2 = run_batch_job(mode="phonemize", input_path=inj, output_path=outj, resume=True)
        self.assertTrue((s2["total"], s2["processed"], s2["skipped_resumed"], s2["failed"], s2["input_sha256"], s2["manifest"]["manifest_sha256"]) == (3, 0, 3, 0, s1["input_sha256"], s1["manifest"]["manifest_sha256"]) and len([ln for ln in outj.read_text(encoding="utf-8").splitlines() if ln.strip()]) == 3)

    def test_partial_resume_with_truncated_line_and_continue_on_error(self) -> None:
        inj, outj, seen = self._wj(self.tmp_root / "sense_in.jsonl", [{"id": "s1", "text": "ami bhalo achi"}, {"id": "s2", "text": "TRIGGER_FAIL"}, {"id": "s3", "text": "dhaka boro shohor"}, "{broken json line"]), self.tmp_root / "sense_out.jsonl", []
        def flaky(item):
            seen.append(item["id"])
            if item["text"] == "TRIGGER_FAIL":
                raise RuntimeError("simulated inference failure")
            return {"output": f"OK:{item['text']}"}
        s1 = run_batch_job(mode="sense", input_path=inj, output_path=outj, resume=False, continue_on_error=True, runner=flaky)
        self.assertEqual((s1["total"], s1["processed"], s1["failed"], s1["skipped_resumed"], seen), (4, 2, 2, 0, ["s1", "s2", "s3"]))
        with outj.open("a", encoding="utf-8") as fh:
            fh.write('{"id":"partial_crash","status":')
        retried: list[str] = []
        s2 = run_batch_job(mode="sense", input_path=inj, output_path=outj, resume=True, continue_on_error=True, runner=lambda it: (retried.append(it["id"]), {"output": f"FIXED:{it['text']}"})[1])
        self.assertEqual((s2["skipped_resumed"], s2["processed"], s2["failed"], retried), (2, 1, 1, ["s2"]))
        with self.assertRaises(RuntimeError):
            run_batch_job(mode="sense", input_path=self._wj(self.tmp_root / "ff.jsonl", [{"id": "f1", "text": "TRIGGER_FAIL"}]), output_path=self.tmp_root / "ffo.jsonl", continue_on_error=False, runner=flaky)

    def test_all_five_modes_via_injected_engines_and_cli_smoke(self) -> None:
        self.assertEqual(BATCH_MODES, ("phonemize", "sense", "voice", "ear", "read"))
        ms, mv, me, mr = _mk_mocks()
        ar, wd = self.tmp_root / "media", self.tmp_root / "wav_out"
        wf, pf = _write_tiny_wav(ar / "a1.wav"), _write_tiny_png(ar / "img1.png")
        for kw in ({"mode": "sense", "input_path": self._wj(self.tmp_root / "ms.jsonl", [{"id": "1", "text": "bangla", "mode": "<roman>"}]), "output_path": self.tmp_root / "mso.jsonl", "engines": {"sense": ms}},
                   {"mode": "voice", "input_path": self._wj(self.tmp_root / "mv.jsonl", [{"id": "clip_1", "text": "নমস্কার"}]), "output_path": self.tmp_root / "mvo.jsonl", "output_dir": wd, "engines": {"voice": mv}},
                   {"mode": "ear", "input_path": self._wj(self.tmp_root / "me.jsonl", [{"id": "e1", "path": "a1.wav", "nbest_lm": True}]), "output_path": self.tmp_root / "meo.jsonl", "allowed_root": ar, "engines": {"ear": me}},
                   {"mode": "read", "input_path": self._wj(self.tmp_root / "mr.jsonl", [{"id": "r1", "path": "img1.png"}]), "output_path": self.tmp_root / "mro.jsonl", "allowed_root": ar, "engines": {"read": mr}}):
            self.assertEqual(run_batch_job(**kw)["processed"], 1)
        self.assertTrue((wd / "clip_1.wav").is_file() and Path(me.calls[0]["audio_path"]).resolve() == wf.resolve() and Path(mr.calls[0]["image_path"]).resolve() == pf.resolve())
        self.assertEqual(build_input_manifest(self.tmp_root / "ms.jsonl", mode="sense", total_records=1)["manifest_sha256"],
                         build_input_manifest(self.tmp_root / "ms.jsonl", mode="sense", total_records=1)["manifest_sha256"])
        ci, co = self._wj(self.tmp_root / "cli_in.jsonl", [{"id": "c1", "text": "বাংলাদেশ"}]), self.tmp_root / "cli_out.jsonl"
        proc = subprocess.run([sys.executable, "-m", "shobdo.batch", "--mode", "phonemize", "--input", str(ci), "--output", str(co)],
                              text=True, capture_output=True, cwd=str(REPO_ROOT), env={**os.environ, "PYTHONPATH": str(REPO_ROOT)}, timeout=30)
        self.assertTrue(proc.returncode == 0 and (json.loads(proc.stdout)["processed"], json.loads(proc.stdout)["failed"]) == (1, 0), proc.stderr)


class TestHygieneZeroEmDashAndStdlibTopLevel(unittest.TestCase):
    def test_zero_em_dashes_in_created_python_and_doc_files(self) -> None:
        for rel in ("shobdo/mcp_server.py", "shobdo/batch.py", "tests/test_mcp_and_batch.py", "docs/MCP_AND_AGENT_INTEGRATION.md"):
            self.assertNotIn(EM_DASH, (REPO_ROOT / rel).read_text(encoding="utf-8"), rel)

    def test_top_level_imports_are_stdlib_only(self) -> None:
        for rel in ("shobdo/mcp_server.py", "shobdo/batch.py"):
            assert_pure_stdlib(self, REPO_ROOT / rel, top_level_only=True)

    def test_docs_contains_all_four_client_configs_and_tools(self) -> None:
        doc = (REPO_ROOT / "docs" / "MCP_AND_AGENT_INTEGRATION.md").read_text(encoding="utf-8")
        for tok in ("Claude Desktop", "Cursor", "Antigravity", "VS Code", "shobdo_phonemize", "shobdo_normalize", "shobdo_sense", "shobdo_speak_wav", "shobdo_transcribe_wav", "shobdo_read_image", "shobdo_models_info", "shobdo_doctor", "shobdo.batch", "-32602"):
            self.assertIn(tok, doc)


if __name__ == "__main__":
    unittest.main()
