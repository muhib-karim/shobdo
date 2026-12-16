"""Tests for zero-bloat OpenAI-compatible local HTTP server (`shobdo serve`)."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import urllib.error
import urllib.request


def _raw_http_status_and_headers(port: int, raw_request: bytes) -> tuple[int, dict[str, str]]:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(raw_request)
        resp = http.client.HTTPResponse(sock)
        resp.begin()
        resp.read()
        headers = {k.lower(): v.lower() for k, v in resp.getheaders()}
        return resp.status, headers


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

        # 7. HTTP/1.1 Transfer-Encoding: chunked on a keep-alive connection must dechunk without hanging
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            payload = json.dumps({"text": "ami banglay", "mode": "<bn>"}).encode("utf-8")
            part1, part2 = payload[:10], payload[10:]
            chunked_wire = (
                f"{len(part1):x}\r\n".encode("ascii") + part1 + b"\r\n"
                + f"{len(part2):x}\r\n".encode("ascii") + part2 + b"\r\n"
                + b"0\r\n\r\n"
            )
            conn.request(
                "POST",
                "/v1/sense",
                body=chunked_wire,
                headers={
                    "Content-Type": "application/json",
                    "Transfer-Encoding": "chunked",
                    "Connection": "keep-alive",
                },
            )
            resp = conn.getresponse()
            body = json.loads(resp.read())
            assert resp.status == 200 and body["output"] == "SENSE(<bn>):ami banglay"

            # Reuse keep-alive connection for a second request to prove framing was consumed cleanly.
            conn.request("GET", "/health")
            resp2 = conn.getresponse()
            assert resp2.status == 200 and json.loads(resp2.read())["status"] == "ok"
        finally:
            conn.close()

        # 8. Oversized chunked payload rejected with 413 before reading unbounded bytes
        status_big, hdrs_big = _raw_http_status_and_headers(
            port,
            (
                "POST /v1/sense HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Content-Type: application/json\r\n"
                "Transfer-Encoding: chunked\r\n"
                "\r\n"
                f"{MAX_REQUEST_BYTES + 16:x}\r\n"
            ).encode("ascii"),
        )
        assert status_big == 413 and hdrs_big.get("connection") == "close"

        # 9. Malformed chunk size -> 400; unsupported Transfer-Encoding -> 501; conflicting TE+CL -> 400
        status_bad, hdrs_bad = _raw_http_status_and_headers(
            port,
            (
                "POST /v1/sense HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Content-Type: application/json\r\n"
                "Transfer-Encoding: chunked\r\n"
                "\r\n"
                "ZZZZ\r\n"
            ).encode("ascii"),
        )
        assert status_bad == 400 and hdrs_bad.get("connection") == "close"

        status_te, hdrs_te = _raw_http_status_and_headers(
            port,
            (
                "POST /v1/sense HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Content-Type: application/json\r\n"
                "Transfer-Encoding: gzip\r\n"
                "\r\n"
            ).encode("ascii"),
        )
        assert status_te == 501 and hdrs_te.get("connection") == "close"

        status_conflict, hdrs_conflict = _raw_http_status_and_headers(
            port,
            (
                "POST /v1/sense HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Content-Type: application/json\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Content-Length: 2\r\n"
                "\r\n"
            ).encode("ascii"),
        )
        assert status_conflict == 400 and hdrs_conflict.get("connection") == "close"
        # 10. New Modality #8/#9/#10 HTTP routes (Clear / Echo / Bridge)
        import base64
        import io as _io
        import struct as _st
        import wave as _wv

        _wb = _io.BytesIO()
        with _wv.open(_wb, "wb") as _wf:
            _wf.setnchannels(1)
            _wf.setsampwidth(2)
            _wf.setframerate(16000)
            _wf.writeframes(_st.pack("<8000h", *([1000, -1000] * 4000)))
        wav_b64 = base64.b64encode(_wb.getvalue()).decode("ascii")

        for ep, payload_obj, check_key in (
            ("/v1/audio/enhance", {"audio_b64": wav_b64}, "audio_wav_b64"),
            ("/v1/audio/diarize", {"audio_b64": wav_b64}, "segments"),
            ("/v1/audio/verify", {"audio_a_b64": wav_b64, "audio_b_b64": wav_b64}, "same_speaker"),
            ("/v1/bridge/embed", {"modality": "text", "text": "আমি বাংলায় গান গাই", "dim": 128}, "data"),
            ("/v1/bridge/search", {"query_modality": "text", "query_text": "ঢাকা আবহাওয়া", "candidates": ["বৃষ্টি হবে", "ফুটবল খেলা"], "top_k": 2}, "results"),
        ):
            r_post = urllib.request.Request(
                f"{base}{ep}",
                data=json.dumps(payload_obj).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r_post, timeout=5) as resp:
                assert resp.status == 200
                body_j = json.loads(resp.read())
                assert check_key in body_j
    finally:
        srv.shutdown()
        srv.server_close()
