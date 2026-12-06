"""Tests for zero-bloat OpenAI-compatible local HTTP server (`shobdo serve`)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request


def test_openai_compatible_local_server_endpoints_and_413_cap():
    from shobdo.server import MAX_REQUEST_BYTES, ShobdoBackend, create_server

    class _StubVoice:
        def speak(self, text, voice="female", speed=1.0, **kw):
            return [0.0, 0.25, -0.25, 0.0] * 60, 24000

    class _StubSense:
        def run(self, text, mode="<bn>", **kw):
            return f"SENSE({mode}):{text}"

    class _StubEar:
        def transcribe(self, audio_bytes, **kw):
            return "আমি বাংলায় গান গাই।"

    class _StubRead:
        def read_image(self, img_bytes, **kw):
            return [{"text": "বাংলাদেশ", "conf": 0.97, "box": [0, 0, 100, 48]}]

    backend = ShobdoBackend(voice=_StubVoice(), sense=_StubSense(), ear=_StubEar(), read=_StubRead())
    srv = create_server("127.0.0.1", 0, backend=backend)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. GET /health & GET /v1/models
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            assert r.status == 200
            h = json.loads(r.read())
            assert h["status"] == "ok" and h["version"] == "1.0.0"

        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
            assert r.status == 200
            models = json.loads(r.read())
            ids = {m["id"] for m in models["data"]}
            assert {"shobdo-voice", "shobdo-sense", "shobdo-ear", "shobdo-read"} <= ids

        # 2. POST /v1/audio/speech -> 200 WAV (RIFF header)
        req = urllib.request.Request(
            f"{base}/v1/audio/speech",
            data=json.dumps({"input": "আমি বাংলায় গান গাই।", "voice": "female"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            wav = r.read()
            assert r.status == 200 and wav[:4] == b"RIFF"

        # 3. POST /v1/audio/transcriptions -> JSON {"text": ...}
        req_asr = urllib.request.Request(
            f"{base}/v1/audio/transcriptions",
            data=b"RIFF0000WAVE",
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req_asr, timeout=5) as r:
            assert r.status == 200 and json.loads(r.read())["text"] == "আমি বাংলায় গান গাই।"

        # 4. POST /v1/sense -> JSON {"output": ...}
        req_s = urllib.request.Request(
            f"{base}/v1/sense",
            data=json.dumps({"text": "ami banglay", "mode": "<bn>"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_s, timeout=5) as r:
            assert r.status == 200 and json.loads(r.read())["output"] == "SENSE(<bn>):ami banglay"

        # 5. POST /v1/ocr -> JSON {"lines": ...}
        req_o = urllib.request.Request(
            f"{base}/v1/ocr",
            data=b"PNG-BYTES",
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req_o, timeout=5) as r:
            assert r.status == 200 and json.loads(r.read())["lines"][0]["text"] == "বাংলাদেশ"

        # 6. >25 MB Content-Length rejected with 413 Payload Too Large
        req_big = urllib.request.Request(
            f"{base}/v1/sense",
            data=b"{}",
            headers={"Content-Type": "application/json", "Content-Length": str(MAX_REQUEST_BYTES + 1024)},
            method="POST",
        )
        got_413 = False
        try:
            urllib.request.urlopen(req_big, timeout=5)
        except urllib.error.HTTPError as err:
            got_413 = err.code == 413
        assert got_413, "Server must reject >25 MB request with HTTP 413"
    finally:
        srv.shutdown()
        srv.server_close()
