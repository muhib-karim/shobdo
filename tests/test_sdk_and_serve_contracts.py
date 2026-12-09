"""Comprehensive zero-dependency contract tests for the Shobdo Python SDK, ModelHub, local server, pipeline, CLI, and ONNX graph parity."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import inspect
import json
from pathlib import Path
import struct
import tempfile
import threading
import tomllib
import unittest
import urllib.error
import urllib.request
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "web" / "models"


def _make_tiny_wav_bytes(sample_rate: int = 16000, n_samples: int = 160) -> bytes:
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_samples}h", *([0] * n_samples)))
    return bio.getvalue()


def _parse_onnx_io_schemas(onnx_path: Path) -> tuple[dict[str, tuple[str, list]], dict[str, tuple[str, list]]]:
    """Zero-dependency ONNX GraphProto reader returning {name: (dtype, dims)} for inputs and outputs."""
    dtypes = {
        1: "float32", 2: "uint8", 3: "int8", 5: "int16", 6: "int32",
        7: "int64", 8: "string", 9: "bool", 10: "float16", 11: "float64",
    }

    def read_varint(buf: bytes, idx: int) -> tuple[int, int]:
        val, shift = 0, 0
        while True:
            byte = buf[idx]
            idx += 1
            val |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                return val, idx
            shift += 7

    def iter_fields(buf: bytes):
        idx, end = 0, len(buf)
        while idx < end:
            tag, idx = read_varint(buf, idx)
            fn, wt = tag >> 3, tag & 7
            if wt == 0:
                v, idx = read_varint(buf, idx)
                yield fn, wt, v
            elif wt == 1:
                yield fn, wt, buf[idx : idx + 8]
                idx += 8
            elif wt == 2:
                length, idx = read_varint(buf, idx)
                yield fn, wt, buf[idx : idx + length]
                idx += length
            elif wt == 5:
                yield fn, wt, buf[idx : idx + 4]
                idx += 4
            else:
                break

    def parse_vi(buf: bytes) -> tuple[str, str, list]:
        name, dtype, dims = "", "?", []
        for fn, wt, val in iter_fields(buf):
            if fn == 1 and wt == 2:
                name = val.decode("utf-8", errors="replace")
            elif fn == 2 and wt == 2:
                for tfn, twt, tval in iter_fields(val):
                    if tfn == 1 and twt == 2:
                        for sfn, swt, sval in iter_fields(tval):
                            if sfn == 1 and swt == 0:
                                dtype = dtypes.get(sval, str(sval))
                            elif sfn == 2 and swt == 2:
                                for dfn, dwt, dval in iter_fields(sval):
                                    if dfn == 1 and dwt == 2:
                                        dim: int | str = "?"
                                        for xfn, xwt, xval in iter_fields(dval):
                                            if xfn == 1 and xwt == 0:
                                                dim = int(xval)
                                            elif xfn == 2 and xwt == 2:
                                                dim = xval.decode("utf-8", errors="replace")
                                        dims.append(dim)
        return name, dtype, dims

    raw = onnx_path.read_bytes()
    graph = b""
    for fn, wt, val in iter_fields(raw):
        if fn == 7 and wt == 2:
            graph = val
            break
    initializers: set[str] = set()
    ins: dict[str, tuple[str, list]] = {}
    outs: dict[str, tuple[str, list]] = {}
    for fn, wt, val in iter_fields(graph):
        if fn == 5 and wt == 2:
            for tfn, twt, tval in iter_fields(val):
                if tfn == 8 and twt == 2:
                    initializers.add(tval.decode("utf-8", errors="replace"))
        elif fn == 11 and wt == 2:
            n, dt, dm = parse_vi(val)
            ins[n] = (dt, dm)
        elif fn == 12 and wt == 2:
            n, dt, dm = parse_vi(val)
            outs[n] = (dt, dm)
    return {k: v for k, v in ins.items() if k not in initializers}, outs


class TestModelHubSecurityAndFailClosedContracts(unittest.TestCase):
    def test_url_allowlist_accepts_official_mirrors_and_hf_subdomains(self) -> None:
        from shobdo.hub import ALLOWED_HOSTS, DEFAULT_REGISTRY_PATH, validate_mirror_url

        for required_host in (
            "github.com",
            "objects.githubusercontent.com",
            "raw.githubusercontent.com",
            "release-assets.githubusercontent.com",
            "huggingface.co",
        ):
            self.assertIn(required_host, ALLOWED_HOSTS)

        allowed_urls = [
            "https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo-voice-v2-lite-int8.onnx",
            "https://objects.githubusercontent.com/github-production-release-asset/shobdo.onnx",
            "https://raw.githubusercontent.com/muhib-karim/shobdo/main/shobdo/registry.v2.json",
            "https://release-assets.githubusercontent.com/github-production-release-asset/shobdo.onnx",
            "https://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo-sense-encoder-int8.onnx",
            "https://cdn-lfs.hf.co/repos/shobdo.onnx",
            "https://cdn-lfs-us-1.hf.co/repos/shobdo.onnx",
            "https://cas-bridge.xethub.hf.co/xet/blob/123",
            "https://GITHUB.COM./muhib-karim/shobdo",
        ]
        for url in allowed_urls:
            self.assertEqual(validate_mirror_url(url), url)

        # Every configured mirror URL in shobdo/registry.v2.json must satisfy validate_mirror_url
        reg = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
        checked = 0
        for fam in reg["families"].values():
            for variant in fam.values():
                for url in variant.get("mirrors", []):
                    validate_mirror_url(url)
                    checked += 1
                for f in variant.get("files", []):
                    for url in f.get("mirrors", []):
                        validate_mirror_url(url)
                        checked += 1
        self.assertGreaterEqual(checked, 20)

    def test_url_allowlist_rejects_downgrades_file_schemes_userinfo_and_untrusted_domains(self) -> None:
        from shobdo.hub import validate_mirror_url

        blocked_urls = [
            "",
            "http://github.com/muhib-karim/shobdo/releases/download/v1.0.0/model.onnx",
            "http://huggingface.co/muhib-karim/shobdo/resolve/main/model.onnx",
            "http://cdn-lfs.hf.co/repos/model.onnx",
            "file:///etc/passwd",
            "ftp://github.com/model.onnx",
            "data:application/octet-stream;base64,AA==",
            "https://evil.example/model.onnx",
            "https://evilhf.co/model.onnx",
            "https://hf.co/model.onnx",
            "https://.hf.co/model.onnx",
            "https://a..b.hf.co/model.onnx",
            "https://cdn-lfs.hf.co.evil.com/model.onnx",
            "https://127.0.0.1/model.onnx",
            "https://169.254.169.254/latest/meta-data/",
            "https://localhost/model.onnx",
            "https://evil@github.com/model.onnx",
            "https://github.com/model.onnx\r\nX-Inject: 1",
        ]
        for url in blocked_urls:
            with self.assertRaises(ValueError, msg=f"Expected rejection for {url!r}"):
                validate_mirror_url(url)

    def test_redirect_handler_blocks_unsafe_hops_and_opener_excludes_unsafe_schemes(self) -> None:
        from shobdo.hub import MAX_REDIRECTS, _ValidatedRedirectHandler, _build_https_opener

        handler = _ValidatedRedirectHandler()
        self.assertEqual(handler.max_redirections, MAX_REDIRECTS)
        self.assertTrue(callable(getattr(handler, "http_error_308", None)))

        req = urllib.request.Request("https://huggingface.co/muhib-karim/shobdo/resolve/main/model.onnx")
        # Valid CDN hop succeeds
        new_req = handler.redirect_request(req, None, 302, "Found", {}, "https://cdn-lfs-us-1.hf.co/repos/model.onnx")
        self.assertIsNotNone(new_req)
        self.assertEqual(new_req.full_url, "https://cdn-lfs-us-1.hf.co/repos/model.onnx")

        # Unsafe redirect targets fail closed before opening
        for bad_target in (
            "http://cdn-lfs-us-1.hf.co/repos/model.onnx",
            "https://evil.example/payload.onnx",
            "file:///etc/passwd",
            "//evil.example/payload.onnx",
        ):
            with self.assertRaises(ValueError, msg=f"Unsafe redirect not blocked: {bad_target!r}"):
                handler.redirect_request(req, None, 302, "Found", {}, bad_target)

        opener = _build_https_opener()
        self.assertIn("https", opener.handle_open)
        for forbidden_scheme in ("http", "file", "ftp", "data"):
            self.assertNotIn(forbidden_scheme, opener.handle_open)

    def test_sha256_mismatch_size_cap_traversal_and_atomic_part_cleanup(self) -> None:
        from shobdo.hub import ModelHub

        payload = b"clean-room-shobdo-onnx-bytes-v1"
        good_sha = hashlib.sha256(payload).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            reg = {
                "schema_version": 2,
                "max_file_bytes": 128,
                "families": {
                    "voice": {
                        "good": {
                            "file": "voice.onnx",
                            "sha256": good_sha.upper(),
                            "mirrors": ["https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/voice.onnx"],
                        },
                        "bad_hex": {
                            "file": "badhex.onnx",
                            "sha256": "z" * 64,
                            "mirrors": ["https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/badhex.onnx"],
                        },
                        "traversal": {
                            "file": "../escape.onnx",
                            "sha256": good_sha,
                            "mirrors": ["https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/escape.onnx"],
                        },
                    }
                },
            }
            reg_path = Path(tmp) / "reg.json"
            reg_path.write_text(json.dumps(reg), encoding="utf-8")

            # 1. SHA-256 mismatch fails closed and cleans up .part files
            hub_tamper = ModelHub(cache_dir=cache_dir, registry_path=reg_path, downloader=lambda _u: b"tampered!")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                hub_tamper.ensure("voice", "good")
            self.assertEqual(list(cache_dir.rglob("*.part*")), [])
            self.assertFalse((cache_dir / "voice.onnx").exists())

            # 2. Oversized payload (>= max_file_bytes) fails closed with zero leftovers
            hub_big = ModelHub(cache_dir=cache_dir, registry_path=reg_path, downloader=lambda _u: b"x" * 200)
            with self.assertRaisesRegex(ValueError, "edge cap"):
                hub_big.ensure("voice", "good")
            self.assertEqual(list(cache_dir.rglob("*.part*")), [])

            # 3. Non-hex SHA-256 and path traversal filenames fail closed
            hub_ok = ModelHub(cache_dir=cache_dir, registry_path=reg_path, downloader=lambda _u: payload)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                hub_ok.ensure("voice", "bad_hex")
            with self.assertRaisesRegex(ValueError, "Unsafe artifact filename"):
                hub_ok.ensure("voice", "traversal")

            # 4. Uppercase valid SHA-256 downloads atomically, caches, and heals corrupted cache
            calls: list[str] = []

            def _dl(url: str) -> bytes:
                calls.append(url)
                return payload

            hub_real = ModelHub(cache_dir=cache_dir, registry_path=reg_path, downloader=_dl)
            out = hub_real.ensure("voice", "good")
            self.assertEqual(out.read_bytes(), payload)
            self.assertEqual(len(calls), 1)
            self.assertEqual(list(cache_dir.rglob("*.part*")), [])

            # Cache hit avoids download
            self.assertEqual(hub_real.ensure("voice", "good", verify_cached=True), out)
            self.assertEqual(len(calls), 1)

            # Corrupted cached file is unlinked and re-downloaded cleanly
            out.write_bytes(b"corrupted-on-disk")
            self.assertEqual(hub_real.ensure("voice", "good", verify_cached=True), out)
            self.assertEqual(out.read_bytes(), payload)
            self.assertEqual(len(calls), 2)


class TestShobdoServeContracts(unittest.TestCase):
    def test_loopback_default_health_404_503_400_and_25mb_413_without_models(self) -> None:
        from shobdo import serve

        self.assertEqual(serve.DEFAULT_HOST, "127.0.0.1")
        self.assertEqual(serve.MAX_REQUEST_BYTES, 25 * 1024 * 1024)
        sig = inspect.signature(serve.create_server)
        self.assertEqual(sig.parameters["host"].default, "127.0.0.1")
        self.assertTrue(callable(serve.create_asgi_app))

        srv = serve.create_server("127.0.0.1", 0, backend=serve.ShobdoBackend())
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("X-Shobdo-Version"), "1.0.0")
                data = json.loads(resp.read())
                self.assertEqual(data, {"status": "ok", "version": "1.0.0", "schema_version": "2"})

            with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                models = json.loads(resp.read())["data"]
                self.assertEqual(len(models), 4)
                self.assertTrue(all(m["ready"] is False for m in models))

            # Unknown GET and POST routes -> 404
            for method in ("GET", "POST"):
                req = urllib.request.Request(
                    f"{base}/v1/nonexistent",
                    data=b"{}" if method == "POST" else None,
                    method=method,
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 404)

            # Unloaded engines -> 503 Service Unavailable
            for route, payload in (
                ("/v1/audio/speech", b'{"input":"hello"}'),
                ("/v1/audio/transcriptions", b"RIFF0000"),
                ("/v1/sense", b'{"text":"ami"}'),
                ("/v1/ocr", b"PNG"),
            ):
                req = urllib.request.Request(
                    f"{base}{route}",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 503, f"Expected 503 for unloaded {route}")

            # >25 MB Content-Length rejected with 413 Payload Too Large
            req_413 = urllib.request.Request(
                f"{base}/v1/sense",
                data=b"{}",
                headers={"Content-Type": "application/json", "Content-Length": str(serve.MAX_REQUEST_BYTES + 1)},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req_413, timeout=5)
            self.assertEqual(ctx.exception.code, 413)

            # Negative Content-Length rejected with 400
            req_neg = urllib.request.Request(
                f"{base}/v1/sense",
                data=b"{}",
                headers={"Content-Type": "application/json", "Content-Length": "-10"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req_neg, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_openai_endpoints_with_mock_backend_and_graceful_400_handling(self) -> None:
        from shobdo.serve import ShobdoBackend, create_server

        class _MockVoice:
            def speak(self, text: str, voice: str = "female", speed: float = 1.0, **kw):
                if voice == "unknown_spk":
                    raise ValueError(f"Unknown voice {voice!r}")
                return [0.0, 0.2, -0.2, 0.0] * 40, 24000

        class _MockSense:
            def run(self, text: str, mode: str = "<bn>", **kw) -> str:
                return f"{mode}:{text}:b={kw.get('beam_size', 1)}"

        class _MockEar:
            def transcribe(self, audio_bytes: bytes, **kw) -> str:
                return "আমি বাংলায় গান গাই।"

        class _MockRead:
            def read_image(self, img_bytes: bytes, **kw) -> list[dict]:
                return [{"text": "বিজ্ঞান", "conf": 0.96, "box": [0, 0, 80, 32]}]

        srv = create_server(
            "127.0.0.1",
            0,
            backend=ShobdoBackend(voice=_MockVoice(), sense=_MockSense(), ear=_MockEar(), read=_MockRead()),
        )
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{port}"
        try:
            # Valid speech, sense (with beam_size), transcriptions, and base64 OCR
            req_sp = urllib.request.Request(
                f"{base}/v1/audio/speech",
                data=json.dumps({"input": "বাংলা", "voice": "in_female", "speed": 1.1}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_sp, timeout=5) as resp:
                wav = resp.read()
                self.assertEqual(resp.status, 200)
                self.assertEqual(wav[:4], b"RIFF")

            req_se = urllib.request.Request(
                f"{base}/v1/sense",
                data=json.dumps({"text": "ami banglay", "mode": "<bn>", "beam_size": 4}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_se, timeout=5) as resp:
                self.assertEqual(json.loads(resp.read())["output"], "<bn>:ami banglay:b=4")

            req_ocr = urllib.request.Request(
                f"{base}/v1/ocr",
                data=json.dumps({"image_b64": base64.b64encode(b"fake-png").decode("ascii")}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_ocr, timeout=5) as resp:
                self.assertEqual(json.loads(resp.read())["text"], "বিজ্ঞান")

            # Graceful 400 errors (never 500) on malformed JSON, wrong types, invalid voice, bad base64, empty audio
            bad_requests = [
                ("/v1/audio/speech", b"{not-json", "application/json"),
                ("/v1/audio/speech", b'{"input": ""}', "application/json"),
                ("/v1/audio/speech", b'{"input": "hi", "voice": "unknown_spk"}', "application/json"),
                ("/v1/sense", b"[1, 2, 3]", "application/json"),
                ("/v1/ocr", b'{"image_b64": "!!!not-base64!!!"}', "application/json"),
                ("/v1/ocr", b"{}", "application/json"),
                ("/v1/audio/transcriptions", b"", "application/octet-stream"),
            ]
            for route, body, ctype in bad_requests:
                req = urllib.request.Request(
                    f"{base}{route}",
                    data=body,
                    headers={"Content-Type": ctype},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError, msg=f"Expected 400 on {route} {body!r}") as ctx:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 400, f"Expected 400 (got {ctx.exception.code}) on {route} {body!r}")
        finally:
            srv.shutdown()
            srv.server_close()


class TestShobdoPipelineAndEngineContracts(unittest.TestCase):
    def test_image_to_speech_confidence_and_nfc_gated_routing(self) -> None:
        from shobdo import ShobdoPipeline

        class _MockVoice:
            def __init__(self) -> None:
                self.spoken: list[str] = []

            def speak(self, text: str, voice: str = "female", speed: float = 1.0):
                self.spoken.append(text)
                return [0.0, 0.1, -0.1], 24000

        class _MockSense:
            def __init__(self) -> None:
                self.calls: list[tuple[str, str]] = []

            def run(self, text: str, mode: str = "<fix>") -> str:
                self.calls.append((text, mode))
                return f"FIXED({text})"

        class _MockRead:
            def __init__(self, lines: list[dict]) -> None:
                self._lines = lines

            def read_image(self, _img: bytes) -> list[dict]:
                return list(self._lines)

        # 1. High-confidence (>= 0.92) valid NFC bypasses Sense at zero overhead
        s_hi, v_hi = _MockSense(), _MockVoice()
        res_hi = ShobdoPipeline(
            voice=v_hi, sense=s_hi, read=_MockRead([{"text": "আমি বাংলায় গান গাই।", "conf": 0.96}])
        ).image_to_speech(b"img")
        self.assertEqual(len(s_hi.calls), 0)
        self.assertEqual(res_hi["text"], "আমি বাংলায় গান গাই।")
        self.assertEqual(v_hi.spoken, ["আমি বাংলায় গান গাই।"])

        # 2. Low-confidence (< 0.92) engages Sense <fix>
        s_lo, v_lo = _MockSense(), _MockVoice()
        res_lo = ShobdoPipeline(
            voice=v_lo, sense=s_lo, read=_MockRead([{"text": "বারি যাব", "conf": 0.88}])
        ).image_to_speech(b"img")
        self.assertEqual(s_lo.calls, [("বারি যাব", "<fix>")])
        self.assertEqual(res_lo["text"], "FIXED(বারি যাব)")

        # 3. High-confidence malformed Bengali NFC (leading kar) STILL routes to Sense <fix>
        s_nfc, v_nfc = _MockSense(), _MockVoice()
        res_nfc = ShobdoPipeline(
            voice=v_nfc, sense=s_nfc, read=_MockRead([{"text": "\u09bfবাংলা", "conf": 0.99}])
        ).image_to_speech(b"img")
        self.assertEqual(s_nfc.calls, [("\u09bfবাংলা", "<fix>")])
        self.assertEqual(res_nfc["text"], "FIXED(\u09bfবাংলা)")

        # 4. force_sense=True routes even high-confidence valid NFC
        s_force, v_force = _MockSense(), _MockVoice()
        res_force = ShobdoPipeline(
            voice=v_force, sense=s_force, read=_MockRead([{"text": "বাংলাদেশ", "conf": 0.99}])
        ).image_to_speech(b"img", force_sense=True)
        self.assertEqual(s_force.calls, [("বাংলাদেশ", "<fix>")])
        self.assertEqual(res_force["text"], "FIXED(বাংলাদেশ)")

        # 5. Empty OCR result returns cleanly without invoking Sense or Voice
        s_empty, v_empty = _MockSense(), _MockVoice()
        res_empty = ShobdoPipeline(voice=v_empty, sense=s_empty, read=_MockRead([])).image_to_speech(b"blank")
        self.assertEqual(res_empty["text"], "")
        self.assertEqual(res_empty["audio"], [])
        self.assertEqual(s_empty.calls, [])
        self.assertEqual(v_empty.spoken, [])

        # 6. Missing required engine fails loudly
        with self.assertRaises(ValueError):
            ShobdoPipeline(voice=v_empty).image_to_speech(b"img")

    def test_speech_to_speech_routing_bypass_and_silence_handling(self) -> None:
        from shobdo import ShobdoPipeline

        class _MockVoice:
            def __init__(self) -> None:
                self.calls: list[tuple[str, str, float]] = []

            def speak(self, text: str, voice: str = "female", speed: float = 1.0):
                self.calls.append((text, voice, speed))
                return [0.0] * 120, 24000

        class _MockSense:
            def __init__(self) -> None:
                self.modes: list[str] = []

            def run(self, text: str, mode: str = "<mix>") -> str:
                self.modes.append(mode)
                return f"[{mode}] {text}"

        class _MockEar:
            def __init__(self, transcript: str) -> None:
                self._transcript = transcript

            def transcribe(self, _pcm, sample_rate: int = 16000) -> str:
                return self._transcript

        # Explicit mode
        s1, v1 = _MockSense(), _MockVoice()
        out1 = ShobdoPipeline(voice=v1, sense=s1, ear=_MockEar("আমার office meeting")).speech_to_speech(
            [0.0] * 320, sense_mode="<mix>", voice="bd_female", speed=1.05
        )
        self.assertEqual(s1.modes, ["<mix>"])
        self.assertEqual(out1["sense_text"], "[<mix>] আমার office meeting")
        self.assertEqual(v1.calls[0][1:], ("bd_female", 1.05))

        # Auto-routing across Banglish (<bn>), code-mix (<mix>), and pure Bangla (<fix>)
        for transcript, expected_mode in (
            ("kal amar office e meeting ache", "<bn>"),
            ("আমার office-এ meeting আছে", "<mix>"),
            ("আমি আজ সকালে বাড়ি যাব", "<fix>"),
        ):
            sa, va = _MockSense(), _MockVoice()
            ShobdoPipeline(voice=va, sense=sa, ear=_MockEar(transcript)).speech_to_speech([0.0] * 320, sense_mode="auto")
            self.assertEqual(sa.modes, [expected_mode])

        # Silence transcript returns cleanly with zero Sense/Voice calls
        ss, vs = _MockSense(), _MockVoice()
        out_sil = ShobdoPipeline(voice=vs, sense=ss, ear=_MockEar("   ")).speech_to_speech([0.0] * 320)
        self.assertEqual(out_sil["ear_text"], "")
        self.assertEqual(out_sil["audio"], [])
        self.assertEqual(ss.modes, [])
        self.assertEqual(vs.calls, [])

        # Missing required engine fails loudly
        with self.assertRaises(ValueError):
            ShobdoPipeline(voice=vs).speech_to_speech([0.0] * 320)

    def test_voice_v2_4speaker_aliases_ssml_lite_and_sense_stream_contracts(self) -> None:
        from shobdo import SenseONNX, VoiceONNX
        from shobdo_voice.ssml import parse_ssml

        v2 = VoiceONNX.__new__(VoiceONNX)
        v2.meta = {"voices": ["in_female", "in_male", "bd_female", "bd_male"], "sample_rate": 24000, "symbol_schema": 2}
        v2.symbol_schema = 2
        self.assertEqual(v2._resolve_voice("in_female"), "in_female")
        self.assertEqual(v2._resolve_voice("bd_male"), "bd_male")
        self.assertEqual(v2._resolve_voice("female"), "in_female")
        self.assertEqual(v2._resolve_voice("male"), "in_male")
        self.assertEqual(v2._resolve_voice("bn-IN"), "in_female")
        self.assertEqual(v2._resolve_voice("bn-BD"), "bd_female")
        self.assertEqual(v2._resolve_voice("bn-BD-male"), "bd_male")
        with self.assertRaises(ValueError):
            v2._resolve_voice("nonexistent_speaker")

        v1 = VoiceONNX.__new__(VoiceONNX)
        v1.meta = {"voices": ["female", "male"], "sample_rate": 24000, "symbol_schema": 1}
        v1.symbol_schema = 1
        self.assertEqual(v1._resolve_voice("in_female"), "female")
        self.assertEqual(v1._resolve_voice("bd_male"), "male")
        self.assertEqual(v1._resolve_voice("bn-BD"), "female")

        # SSML-Lite segment encoding (including <phoneme> and graceful punctuation-only tail skip)
        segs = parse_ssml("নরমাল টেক্সট <phoneme ph='a f S o s'>আফশোস</phoneme><break time='250ms'/>।")
        self.assertEqual(len(segs), 4)
        ph_norm = v2._encode_ssml_segment(segs[0], use_norm=True)
        ph_override = v2._encode_ssml_segment(segs[1], use_norm=True)
        ph_tail_punc = v2._encode_ssml_segment(segs[3], use_norm=True)
        self.assertIsNotNone(ph_norm)
        self.assertIsNotNone(ph_override)
        assert ph_override is not None
        self.assertEqual(ph_override.symbols, ("<bos>", "a", "f", "S", "o", "s", "<eos>"))
        self.assertIsNone(ph_tail_punc)

        # SenseONNX.run_stream() stitches multi-chunk text across all 10 modes
        s = SenseONNX.__new__(SenseONNX)
        s.meta = {"config": {"max_src_len": 384}, "frontend": {"version": 2}}
        s.frontend_schema = 2
        seen_modes: list[str] = []

        def _fake_run(ch: str, mode: str = "<bn>", **_kw) -> str:
            seen_modes.append(mode)
            return ch

        s.run = _fake_run  # type: ignore[method-assign]
        long_text = " ".join(f"shobdo{i}" for i in range(60))
        streamed = s.run_stream(long_text, mode="<punct>", chunk_chars=120, overlap_chars=24)
        self.assertGreaterEqual(len(streamed.chunks), 3)
        self.assertIn("shobdo59", streamed.text)
        self.assertTrue(all(m == "<punct>" for m in seen_modes))

    def test_ear_decoder_read_guards_and_exported_onnx_graph_contracts(self) -> None:
        from shobdo.ear import _decode_audio_input
        from shobdo.read import DEFAULT_CONF_THRESHOLD
        from shobdo_read.postprocess import validate_image_limits

        self.assertEqual(DEFAULT_CONF_THRESHOLD, 0.92)
        with self.assertRaises(ValueError):
            validate_image_limits(5000, 4000, 1000)  # 20 MP > 16 MP cap
        with self.assertRaises(ValueError):
            validate_image_limits(100, 100, 10_000_001)  # > 10 MB cap

        # Ear WAV decoding from both bytes and Path
        wav_bytes = _make_tiny_wav_bytes(16000, 160)
        samples_b, sr_b = _decode_audio_input(wav_bytes)
        self.assertEqual((len(samples_b), sr_b), (160, 16000))
        with tempfile.TemporaryDirectory() as tmp:
            wp = Path(tmp) / "clip.wav"
            wp.write_bytes(wav_bytes)
            samples_p, sr_p = _decode_audio_input(wp)
            self.assertEqual((len(samples_p), sr_p), (160, 16000))

        # Cross-check real exported ONNX graphs (tensor names, dtypes, shapes) when present
        ear_onnx = MODELS_DIR / "shobdo-ear-fc22-int8.onnx"
        ear_meta = json.loads((MODELS_DIR / "shobdo-ear-meta.json").read_text(encoding="utf-8"))
        self.assertEqual(ear_meta["beam_size_default"], 8)
        self.assertEqual(ear_meta["num_layers"], 14)
        self.assertEqual(ear_meta["left_context_frames"], 64)
        if ear_onnx.is_file():
            ins, outs = _parse_onnx_io_schemas(ear_onnx)
            self.assertEqual(ins["mel"], ("float32", [1, 32, 80]))
            self.assertEqual(ins["cache_k"], ("float32", [14, 1, 4, 64, 64]))
            self.assertEqual(ins["cache_v"], ("float32", [14, 1, 4, 64, 64]))
            self.assertEqual(ins["cache_conv"], ("float32", [14, 1, 256, 8]))
            self.assertEqual(ins["cache_len"], ("float32", [1]))
            self.assertEqual(ins["cache_s1"], ("float32", [1, 1, 2, 80]))
            self.assertEqual(ins["cache_s2"], ("float32", [1, 128, 2, 40]))
            self.assertEqual(ins["cache_s3"], ("float32", [1, 128, 2, 20]))
            self.assertEqual(outs["log_probs"], ("float32", [1, 4, 1025]))
            for cname in ("cache_k", "cache_v", "cache_conv", "cache_len", "cache_s1", "cache_s2", "cache_s3"):
                self.assertEqual(outs[f"next_{cname}"], ins[cname])

        sense_enc = MODELS_DIR / "shobdo-sense-encoder-int8.onnx"
        sense_dec = MODELS_DIR / "shobdo-sense-decoder-int8.onnx"
        if sense_enc.is_file() and sense_dec.is_file():
            e_in, e_out = _parse_onnx_io_schemas(sense_enc)
            d_in, d_out = _parse_onnx_io_schemas(sense_dec)
            self.assertEqual(e_in["src_ids"][0], "int64")
            self.assertEqual(e_in["src_feats"], ("float32", [1, "src_len", 20]))
            self.assertEqual(e_in["src_mask"][0], "float32")
            self.assertEqual(len(e_out), 16)  # 8 dec layers * (k, v)
            self.assertEqual(d_in["token_id"], ("int64", ["beam", 1]))
            self.assertEqual(d_in["step_pos"], ("int64", [1]))
            self.assertEqual(d_out["logits"], ("float32", ["beam", 8192]))

        read_det = MODELS_DIR / "shobdo-read-det-int8.onnx"
        read_rec = MODELS_DIR / "shobdo-read-rec-int8.onnx"
        if read_det.is_file() and read_rec.is_file():
            det_in, det_out = _parse_onnx_io_schemas(read_det)
            rec_in, rec_out = _parse_onnx_io_schemas(read_rec)
            self.assertEqual(det_in["image"][0], "float32")
            self.assertEqual(det_in["image"][1][:2], [1, 3])
            self.assertEqual(det_out["prob_map"][0], "float32")
            self.assertEqual(rec_in["line_img"][0], "float32")
            self.assertEqual(rec_in["line_img"][1][:3], [1, 3, 48])
            self.assertEqual(rec_out["log_probs"][0], "float32")
            self.assertEqual(rec_out["log_probs"][1][-1], 188)


class TestShobdoCliContracts(unittest.TestCase):
    def test_all_seven_cli_entrypoints_and_subcommand_help(self) -> None:
        from shobdo import cli

        pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = pyproj["project"]["scripts"]
        expected_clis = (
            "shobdo",
            "shobdo-phonology",
            "shobdo-voice",
            "shobdo-sense",
            "shobdo-ear",
            "shobdo-read",
            "shobdo-bench",
        )
        for cmd in expected_clis:
            self.assertIn(cmd, scripts, f"Missing console script {cmd!r} in pyproject.toml")

        for fn in (
            cli.main,
            cli.main_phonology,
            cli.main_voice,
            cli.main_sense,
            cli.main_ear,
            cli.main_read,
            cli.main_bench,
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    fn(["--help"])
            self.assertEqual(ctx.exception.code, 0, f"--help failed for {fn.__name__}")
            self.assertGreater(len(buf.getvalue()), 20)

        for subcmd in ("phonology", "speak", "sense", "ear", "read", "serve", "models", "bench"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main([subcmd, "--help"])
            self.assertEqual(ctx.exception.code, 0, f"`shobdo {subcmd} --help` failed")

    def test_cli_phonology_and_models_commands_execute_cleanly(self) -> None:
        from shobdo.cli import main

        buf_ph = io.StringIO()
        with contextlib.redirect_stdout(buf_ph):
            main(["phonology", "--json", "বিজ্ঞান ও স্বাধীন"])
        trace = json.loads(buf_ph.getvalue())
        self.assertIn("symbols", trace)
        self.assertGreaterEqual(len(trace["words"]), 3)

        buf_ph_plain = io.StringIO()
        with contextlib.redirect_stdout(buf_ph_plain):
            main(["phonology", "বাংলা"])
        self.assertIn("b", buf_ph_plain.getvalue())

        buf_models = io.StringIO()
        with contextlib.redirect_stdout(buf_models):
            main(["models", "--json"])
        listing = json.loads(buf_models.getvalue())
        self.assertEqual(set(listing.keys()), {"voice", "sense", "ear", "read"})
        self.assertIn("v2-lite-int8", listing["voice"])
        self.assertIn("v2-pro-int8", listing["voice"])
        self.assertIn("v2-pure-int8", listing["sense"])
        self.assertIn("fc22-int8", listing["ear"])
        self.assertIn("default", listing["read"])


if __name__ == "__main__":
    unittest.main()
