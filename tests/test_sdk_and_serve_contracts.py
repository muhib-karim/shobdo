"""Zero-dependency contract tests for the Shobdo Python SDK, ModelHub, local server, pipeline, CLI, and ONNX graph parity."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import tomllib
from types import SimpleNamespace
import unittest
import urllib.error
import urllib.request

from tests._helpers import MODELS_DIR, REPO_ROOT, make_wav_bytes as _make_tiny_wav_bytes, parse_onnx_io_schemas as _parse_onnx_io_schemas, server_ctx


class TestModelHubSecurityAndFailClosedContracts(unittest.TestCase):
    def test_url_allowlist_accepts_official_mirrors_and_hf_subdomains(self) -> None:
        from shobdo.hub import ALLOWED_HOSTS, DEFAULT_REGISTRY_PATH, validate_mirror_url
        for h in ("github.com", "objects.githubusercontent.com", "raw.githubusercontent.com", "release-assets.githubusercontent.com", "huggingface.co"):
            self.assertIn(h, ALLOWED_HOSTS)
        for url in ("https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo-voice-v2-lite-int8.onnx", "https://objects.githubusercontent.com/github-production-release-asset/shobdo.onnx", "https://raw.githubusercontent.com/muhib-karim/shobdo/main/shobdo/registry.v2.json", "https://release-assets.githubusercontent.com/github-production-release-asset/shobdo.onnx", "https://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo-sense-encoder-int8.onnx", "https://cdn-lfs.hf.co/repos/shobdo.onnx", "https://cdn-lfs-us-1.hf.co/repos/shobdo.onnx", "https://cas-bridge.xethub.hf.co/xet/blob/123", "https://GITHUB.COM./muhib-karim/shobdo"):
            self.assertEqual(validate_mirror_url(url), url)
        reg, checked = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8")), 0
        for fam in reg["families"].values():
            for var in fam.values():
                for u in [*var.get("mirrors", []), *(u for f in var.get("files", []) for u in f.get("mirrors", []))]:
                    validate_mirror_url(u); checked += 1
        self.assertGreaterEqual(checked, 20)

    def test_url_allowlist_rejects_downgrades_file_schemes_userinfo_and_untrusted_domains(self) -> None:
        from shobdo.hub import validate_mirror_url
        for url in ("", "http://github.com/muhib-karim/shobdo/releases/download/v1.0.0/model.onnx", "http://huggingface.co/muhib-karim/shobdo/resolve/main/model.onnx", "http://cdn-lfs.hf.co/repos/model.onnx", "file:///etc/passwd", "ftp://github.com/model.onnx", "data:application/octet-stream;base64,AA==", "https://evil.example/model.onnx", "https://evilhf.co/model.onnx", "https://hf.co/model.onnx", "https://.hf.co/model.onnx", "https://a..b.hf.co/model.onnx", "https://cdn-lfs.hf.co.evil.com/model.onnx", "https://127.0.0.1/model.onnx", "https://169.254.169.254/latest/meta-data/", "https://localhost/model.onnx", "https://evil@github.com/model.onnx", "https://github.com/model.onnx\r\nX-Inject: 1"):
            with self.assertRaises(ValueError): validate_mirror_url(url)

    def test_redirect_handler_blocks_unsafe_hops_and_opener_excludes_unsafe_schemes(self) -> None:
        from shobdo.hub import MAX_REDIRECTS, _ValidatedRedirectHandler, _build_https_opener
        handler = _ValidatedRedirectHandler()
        self.assertTrue(handler.max_redirections == MAX_REDIRECTS and callable(getattr(handler, "http_error_308", None)))
        req = urllib.request.Request("https://huggingface.co/muhib-karim/shobdo/resolve/main/model.onnx")
        nr = handler.redirect_request(req, None, 302, "Found", {}, "https://cdn-lfs-us-1.hf.co/repos/model.onnx")
        self.assertTrue(nr is not None and nr.full_url == "https://cdn-lfs-us-1.hf.co/repos/model.onnx")
        for bad in ("http://cdn-lfs-us-1.hf.co/repos/model.onnx", "https://evil.example/payload.onnx", "file:///etc/passwd", "//evil.example/payload.onnx"):
            with self.assertRaises(ValueError): handler.redirect_request(req, None, 302, "Found", {}, bad)
        ho = _build_https_opener().handle_open
        self.assertTrue("https" in ho and all(s not in ho for s in ("http", "file", "ftp", "data")))

    def test_sha256_mismatch_size_cap_traversal_and_atomic_part_cleanup(self) -> None:
        from shobdo.hub import ModelHub
        payload = b"clean-room-shobdo-onnx-bytes-v1"; good_sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            cd, rp = Path(tmp) / "cache", Path(tmp) / "reg.json"
            rp.write_text(json.dumps({"schema_version": 2, "max_file_bytes": 128, "families": {"voice": {"good": {"file": "voice.onnx", "sha256": good_sha.upper(), "mirrors": ["https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/voice.onnx"]}, "bad_hex": {"file": "badhex.onnx", "sha256": "z" * 64, "mirrors": ["https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/badhex.onnx"]}, "traversal": {"file": "../escape.onnx", "sha256": good_sha, "mirrors": ["https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/escape.onnx"]}}}}), encoding="utf-8")
            for pat, fn in (("SHA-256 mismatch", lambda _u: b"tampered!"), ("edge cap", lambda _u: b"x" * 200)):
                with self.assertRaisesRegex(ValueError, pat): ModelHub(cache_dir=cd, registry_path=rp, downloader=fn).ensure("voice", "good")
                self.assertEqual(list(cd.rglob("*.part*")), [])
            self.assertFalse((cd / "voice.onnx").exists())
            hub_ok = ModelHub(cache_dir=cd, registry_path=rp, downloader=lambda _u: payload)
            for pat, var in (("SHA-256", "bad_hex"), ("Unsafe artifact filename", "traversal")):
                with self.assertRaisesRegex(ValueError, pat): hub_ok.ensure("voice", var)
            calls: list[str] = []
            hub_real = ModelHub(cache_dir=cd, registry_path=rp, downloader=lambda u: (calls.append(u), payload)[1])
            out = hub_real.ensure("voice", "good")
            self.assertEqual((out.read_bytes(), len(calls), list(cd.rglob("*.part*")), hub_real.ensure("voice", "good", verify_cached=True), len(calls)), (payload, 1, [], out, 1))
            out.write_bytes(b"corrupted-on-disk")
            self.assertEqual((hub_real.ensure("voice", "good", verify_cached=True), out.read_bytes(), len(calls)), (out, payload, 2))


class TestShobdoServeContracts(unittest.TestCase):
    def _expect_http_error(self, req: urllib.request.Request, code: int, msg: str = "") -> None:
        with self.assertRaises(urllib.error.HTTPError, msg=msg) as ctx: urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, code, msg)

    def test_loopback_default_health_404_503_400_and_25mb_413_without_models(self) -> None:
        from shobdo import serve
        self.assertTrue((serve.DEFAULT_HOST, serve.MAX_REQUEST_BYTES, inspect.signature(serve.create_server).parameters["host"].default) == ("127.0.0.1", 25 * 1024 * 1024, "127.0.0.1") and callable(serve.create_asgi_app))
        with server_ctx(serve.ShobdoBackend()) as (_srv, base):
            with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                self.assertEqual((r.status, r.headers.get("X-Shobdo-Version"), json.loads(r.read())), (200, "2.0.0", {"status": "ok", "version": "2.0.0", "schema_version": "2"}))
            with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
                models = json.loads(r.read())["data"]
                v2_models = [m for m in models if not m["id"].startswith("shobdo-v3")]
                v3_models = [m for m in models if m["id"].startswith("shobdo-v3")]
                self.assertTrue(r.status == 200 and len(v2_models) == 4 and len(v3_models) == 6 and all(m["ready"] is False for m in v2_models))
            for m in ("GET", "POST"): self._expect_http_error(urllib.request.Request(f"{base}/v1/nonexistent", data=b"{}" if m == "POST" else None, method=m), 404)
            for route, pl in (("/v1/audio/speech", b'{"input":"hello"}'), ("/v1/audio/transcriptions", b"RIFF0000"), ("/v1/sense", b'{"text":"ami"}'), ("/v1/ocr", b"PNG")):
                self._expect_http_error(urllib.request.Request(f"{base}{route}", data=pl, headers={"Content-Type": "application/json"}, method="POST"), 503)
            for cl, exp in ((str(serve.MAX_REQUEST_BYTES + 1), 413), ("-10", 400)):
                self._expect_http_error(urllib.request.Request(f"{base}/v1/sense", data=b"{}", headers={"Content-Type": "application/json", "Content-Length": cl}, method="POST"), exp)

    def test_openai_endpoints_with_mock_backend_and_graceful_400_handling(self) -> None:
        from shobdo.serve import ShobdoBackend
        def _spk(text, voice="female", speed=1.0, **kw):
            if voice == "unknown_spk": raise ValueError(f"Unknown voice {voice!r}")
            return [0.0, 0.2, -0.2, 0.0] * 40, 24000
        backend = ShobdoBackend(voice=SimpleNamespace(speak=_spk), sense=SimpleNamespace(run=lambda t, mode="<bn>", **kw: f"{mode}:{t}:b={kw.get('beam_size', 1)}"), ear=SimpleNamespace(transcribe=lambda _b, **kw: "আমি বাংলায় গান গাই।"), read=SimpleNamespace(read_image=lambda _b, **kw: [{"text": "বিজ্ঞান", "conf": 0.96, "box": [0, 0, 80, 32]}]))
        with server_ctx(backend) as (_srv, base):
            with urllib.request.urlopen(urllib.request.Request(f"{base}/v1/audio/speech", data=json.dumps({"input": "বাংলা", "voice": "in_female", "speed": 1.1}).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"), timeout=5) as r:
                self.assertEqual((r.status, r.read()[:4]), (200, b"RIFF"))
            with urllib.request.urlopen(urllib.request.Request(f"{base}/v1/sense", data=json.dumps({"text": "ami banglay", "mode": "<bn>", "beam_size": 4}).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"), timeout=5) as r:
                self.assertEqual(json.loads(r.read())["output"], "<bn>:ami banglay:b=4")
            with urllib.request.urlopen(urllib.request.Request(f"{base}/v1/ocr", data=json.dumps({"image_b64": base64.b64encode(b"fake-png").decode("ascii")}).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"), timeout=5) as r:
                self.assertEqual(json.loads(r.read())["text"], "বিজ্ঞান")
            for route, body, ctype in (("/v1/audio/speech", b"{not-json", "application/json"), ("/v1/audio/speech", b'{"input": ""}', "application/json"), ("/v1/audio/speech", b'{"input": "hi", "voice": "unknown_spk"}', "application/json"), ("/v1/sense", b"[1, 2, 3]", "application/json"), ("/v1/ocr", b'{"image_b64": "!!!not-base64!!!"}', "application/json"), ("/v1/ocr", b"{}", "application/json"), ("/v1/audio/transcriptions", b"", "application/octet-stream")):
                self._expect_http_error(urllib.request.Request(f"{base}{route}", data=body, headers={"Content-Type": ctype}, method="POST"), 400)


class TestShobdoPipelineAndEngineContracts(unittest.TestCase):
    def test_image_to_speech_confidence_and_nfc_gated_routing(self) -> None:
        from shobdo import ShobdoPipeline
        for text, conf, force, exp_c, exp_t in (("আমি বাংলায় গান গাই।", 0.96, False, [], "আমি বাংলায় গান গাই।"), ("বারি যাব", 0.88, False, [("বারি যাব", "<fix>")], "FIXED(বারি যাব)"), ("\u09bfবাংলা", 0.99, False, [("\u09bfবাংলা", "<fix>")], "FIXED(\u09bfবাংলা)"), ("বাংলাদেশ", 0.99, True, [("বাংলাদেশ", "<fix>")], "FIXED(বাংলাদেশ)")):
            calls, spoken = [], []
            res = ShobdoPipeline(voice=SimpleNamespace(speak=lambda t, voice="female", speed=1.0: (spoken.append(t), ([0.0, 0.1, -0.1], 24000))[1]), sense=SimpleNamespace(run=lambda t, mode="<fix>": (calls.append((t, mode)), f"FIXED({t})")[1]), read=SimpleNamespace(read_image=lambda _i: [{"text": text, "conf": conf}])).image_to_speech(b"img", force_sense=force)
            self.assertEqual((calls, res["text"], spoken), (exp_c, exp_t, [exp_t]))
        ce, se = [], []
        re_empty = ShobdoPipeline(voice=SimpleNamespace(speak=lambda t, **k: (se.append(t), ([], 24000))[1]), sense=SimpleNamespace(run=lambda t, mode="<fix>": (ce.append(t), t)[1]), read=SimpleNamespace(read_image=lambda _i: [])).image_to_speech(b"blank")
        self.assertEqual((re_empty["text"], re_empty["audio"], ce, se), ("", [], [], []))
        with self.assertRaises(ValueError): ShobdoPipeline(voice=SimpleNamespace()).image_to_speech(b"img")

    def test_speech_to_speech_routing_bypass_and_silence_handling(self) -> None:
        from shobdo import ShobdoPipeline
        vc, sm = [], []
        p1 = ShobdoPipeline(voice=SimpleNamespace(speak=lambda t, voice="female", speed=1.0: (vc.append((t, voice, speed)), ([0.0] * 120, 24000))[1]), sense=SimpleNamespace(run=lambda t, mode="<mix>": (sm.append(mode), f"[{mode}] {t}")[1]), ear=SimpleNamespace(transcribe=lambda _p, sample_rate=16000: "আমার office meeting"))
        out1 = p1.speech_to_speech([0.0] * 320, sense_mode="<mix>", voice="bd_female", speed=1.05)
        self.assertEqual((sm, out1["sense_text"], vc[0][1:]), (["<mix>"], "[<mix>] আমার office meeting", ("bd_female", 1.05)))
        for tr, exp_m in (("kal amar office e meeting ache", "<bn>"), ("আমার office-এ meeting আছে", "<mix>"), ("আমি আজ সকালে বাড়ি যাব", "<fix>")):
            ma = []
            ShobdoPipeline(voice=SimpleNamespace(speak=lambda t, **k: ([0.0], 24000)), sense=SimpleNamespace(run=lambda t, mode="<mix>": (ma.append(mode), t)[1]), ear=SimpleNamespace(transcribe=lambda _p, sample_rate=16000, _t=tr: _t)).speech_to_speech([0.0] * 320, sense_mode="auto")
            self.assertEqual(ma, [exp_m])
        ms, vs = [], []
        osil = ShobdoPipeline(voice=SimpleNamespace(speak=lambda t, **k: (vs.append(t), ([], 24000))[1]), sense=SimpleNamespace(run=lambda t, mode="<mix>": (ms.append(mode), t)[1]), ear=SimpleNamespace(transcribe=lambda _p, sample_rate=16000: "   ")).speech_to_speech([0.0] * 320)
        self.assertEqual((osil["ear_text"], osil["audio"], ms, vs), ("", [], [], []))
        with self.assertRaises(ValueError): ShobdoPipeline(voice=SimpleNamespace()).speech_to_speech([0.0] * 320)

    def test_voice_v2_4speaker_aliases_ssml_lite_and_sense_stream_contracts(self) -> None:
        from shobdo import SenseONNX, VoiceONNX
        from shobdo_voice.ssml import parse_ssml
        v2, v1 = VoiceONNX.__new__(VoiceONNX), VoiceONNX.__new__(VoiceONNX)
        v2.meta, v2.symbol_schema = {"voices": ["in_female", "in_male", "bd_female", "bd_male"], "sample_rate": 24000, "symbol_schema": 2}, 2
        v1.meta, v1.symbol_schema = {"voices": ["female", "male"], "sample_rate": 24000, "symbol_schema": 1}, 1
        for inp, exp in (("in_female", "in_female"), ("bd_male", "bd_male"), ("female", "in_female"), ("male", "in_male"), ("bn-IN", "in_female"), ("bn-BD", "bd_female"), ("bn-BD-male", "bd_male")):
            self.assertEqual(v2._resolve_voice(inp), exp)
        with self.assertRaises(ValueError): v2._resolve_voice("nonexistent_speaker")
        for inp, exp in (("in_female", "female"), ("bd_male", "male"), ("bn-BD", "female")): self.assertEqual(v1._resolve_voice(inp), exp)
        segs = parse_ssml("নরমাল টেক্সট <phoneme ph='a f S o s'>আফশোস</phoneme><break time='250ms'/>।")
        ph_ov = v2._encode_ssml_segment(segs[1], use_norm=True)
        self.assertTrue(len(segs) == 4 and v2._encode_ssml_segment(segs[0], use_norm=True) is not None and ph_ov is not None and ph_ov.symbols == ("<bos>", "a", "f", "S", "o", "s", "<eos>") and v2._encode_ssml_segment(segs[3], use_norm=True) is None)
        s, seen = SenseONNX.__new__(SenseONNX), []
        s.meta, s.frontend_schema = {"config": {"max_src_len": 384}, "frontend": {"version": 2}}, 2
        s.run = lambda ch, mode="<bn>", **_kw: (seen.append(mode), ch)[1]  # type: ignore[method-assign]
        st = s.run_stream(" ".join(f"shobdo{i}" for i in range(60)), mode="<punct>", chunk_chars=120, overlap_chars=24)
        self.assertTrue(len(st.chunks) >= 3 and "shobdo59" in st.text and all(m == "<punct>" for m in seen))

    def test_ear_decoder_read_guards_and_exported_onnx_graph_contracts(self) -> None:
        from shobdo.ear import _decode_audio_input
        from shobdo.read import DEFAULT_CONF_THRESHOLD
        from shobdo_read.postprocess import validate_image_limits
        self.assertEqual(DEFAULT_CONF_THRESHOLD, 0.92)
        for w, h, b in ((5000, 4000, 1000), (100, 100, 10_000_001)):
            with self.assertRaises(ValueError): validate_image_limits(w, h, b)
        wb = _make_tiny_wav_bytes(16000, 160)
        self.assertEqual((len(_decode_audio_input(wb)[0]), _decode_audio_input(wb)[1]), (160, 16000))
        with tempfile.TemporaryDirectory() as tmp:
            wp = Path(tmp) / "clip.wav"; wp.write_bytes(wb); sp, srp = _decode_audio_input(wp); self.assertEqual((len(sp), srp), (160, 16000))
        ear_onnx, ear_meta = MODELS_DIR / "shobdo-ear-fc22-int8.onnx", json.loads((MODELS_DIR / "shobdo-ear-meta.json").read_text(encoding="utf-8"))
        self.assertEqual((ear_meta["beam_size_default"], ear_meta["num_layers"], ear_meta["left_context_frames"]), (8, 14, 64))
        if ear_onnx.is_file():
            ins, outs = _parse_onnx_io_schemas(ear_onnx)
            for k, v in (("mel", ("float32", [1, 32, 80])), ("cache_k", ("float32", [14, 1, 4, 64, 64])), ("cache_v", ("float32", [14, 1, 4, 64, 64])), ("cache_conv", ("float32", [14, 1, 256, 8])), ("cache_len", ("float32", [1])), ("cache_s1", ("float32", [1, 1, 2, 80])), ("cache_s2", ("float32", [1, 128, 2, 40])), ("cache_s3", ("float32", [1, 128, 2, 20]))):
                self.assertEqual(ins[k], v)
            self.assertEqual(outs["log_probs"], ("float32", [1, 4, 1025]))
            for cn in ("cache_k", "cache_v", "cache_conv", "cache_len", "cache_s1", "cache_s2", "cache_s3"): self.assertEqual(outs[f"next_{cn}"], ins[cn])
        se, sd = MODELS_DIR / "shobdo-sense-encoder-int8.onnx", MODELS_DIR / "shobdo-sense-decoder-int8.onnx"
        if se.is_file() and sd.is_file():
            ei, eo = _parse_onnx_io_schemas(se); di, do = _parse_onnx_io_schemas(sd)
            self.assertEqual((ei["src_ids"][0], ei["src_feats"], ei["src_mask"][0], len(eo), di["token_id"], di["step_pos"], do["logits"]), ("int64", ("float32", [1, "src_len", 20]), "float32", 16, ("int64", ["beam", 1]), ("int64", [1]), ("float32", ["beam", 8192])))
        rd, rr = MODELS_DIR / "shobdo-read-det-int8.onnx", MODELS_DIR / "shobdo-read-rec-int8.onnx"
        if rd.is_file() and rr.is_file():
            di2, do2 = _parse_onnx_io_schemas(rd); ri, ro = _parse_onnx_io_schemas(rr)
            self.assertEqual((di2["image"][0], di2["image"][1][:2], do2["prob_map"][0], ri["line_img"][0], ri["line_img"][1][:3], ro["log_probs"][0], ro["log_probs"][1][-1]), ("float32", [1, 3], "float32", "float32", [1, 3, 48], "float32", 188))


class TestShobdoCliContracts(unittest.TestCase):
    def test_all_seven_cli_entrypoints_and_subcommand_help(self) -> None:
        from shobdo import cli
        scripts = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
        for cmd in ("shobdo", "shobdo-phonology", "shobdo-voice", "shobdo-sense", "shobdo-ear", "shobdo-read", "shobdo-bench"): self.assertIn(cmd, scripts)
        for fn in (cli.main, cli.main_phonology, cli.main_voice, cli.main_sense, cli.main_ear, cli.main_read, cli.main_bench):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as ctx: fn(["--help"])
            self.assertTrue(ctx.exception.code == 0 and len(buf.getvalue()) > 20)
        for sub in ("phonology", "speak", "sense", "ear", "read", "serve", "models", "bench"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as ctx: cli.main([sub, "--help"])
            self.assertEqual(ctx.exception.code, 0)

    def test_cli_phonology_and_models_commands_execute_cleanly(self) -> None:
        from shobdo.cli import main
        b1, b2, b3 = io.StringIO(), io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(b1): main(["phonology", "--json", "বিজ্ঞান ও স্বাধীন"])
        tr = json.loads(b1.getvalue()); self.assertTrue("symbols" in tr and len(tr["words"]) >= 3)
        with contextlib.redirect_stdout(b2): main(["phonology", "বাংলা"])
        self.assertIn("b", b2.getvalue())
        with contextlib.redirect_stdout(b3): main(["models", "--json"])
        listing = json.loads(b3.getvalue()); self.assertEqual(set(listing.keys()), {"voice", "sense", "ear", "read", "pulse", "embed", "guard", "clear", "echo", "bridge", "vibe", "rank"})
        for fam, mod in (("voice", "v2-lite-int8"), ("voice", "v2-pro-int8"), ("sense", "v2-pure-int8"), ("ear", "fc22-int8"), ("read", "default")):
            self.assertIn(mod, listing[fam])


if __name__ == "__main__":
    unittest.main()
