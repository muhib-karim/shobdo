"""Tests for zero-bloat OpenAI-compatible local HTTP server (`shobdo serve`)."""
from __future__ import annotations

import base64
import http.client
import json
from types import SimpleNamespace

from tests._helpers import http_request, make_wav_bytes, raw_http_exchange, server_ctx


def test_openai_compatible_local_server_endpoints_and_413_cap():
    from shobdo.server import MAX_REQUEST_BYTES, ShobdoBackend

    backend = ShobdoBackend(
        voice=SimpleNamespace(speak=lambda text, voice="female", speed=1.0, **kw: ([0.0, 0.25, -0.25, 0.0] * 60, 24000)),
        sense=SimpleNamespace(run=lambda text, mode="<bn>", **kw: f"SENSE({mode}):{text}"),
        ear=SimpleNamespace(transcribe=lambda audio_bytes, **kw: "আমি বাংলায় গান গাই।"),
        read=SimpleNamespace(read_image=lambda img_bytes, **kw: [{"text": "বাংলাদেশ", "conf": 0.97, "box": [0, 0, 100, 48]}]),
    )
    with server_ctx(backend) as (srv, base):
        port = srv.server_address[1]
        st, _, body = http_request(f"{base}/health")
        assert st == 200 and json.loads(body)["status"] == "ok" and json.loads(body)["version"] == "2.0.0"
        st, _, body = http_request(f"{base}/v1/models")
        assert st == 200 and {"shobdo-voice", "shobdo-sense", "shobdo-ear", "shobdo-read"} <= {m["id"] for m in json.loads(body)["data"]}

        hdr_j, hdr_b = {"Content-Type": "application/json"}, {"Content-Type": "application/octet-stream"}
        st, _, wav = http_request(f"{base}/v1/audio/speech", method="POST", data=json.dumps({"input": "আমি বাংলায় গান গাই।", "voice": "female"}).encode(), headers=hdr_j)
        assert st == 200 and wav[:4] == b"RIFF"
        st, _, b_asr = http_request(f"{base}/v1/audio/transcriptions", method="POST", data=b"RIFF0000WAVE", headers=hdr_b)
        assert st == 200 and json.loads(b_asr)["text"] == "আমি বাংলায় গান গাই।"
        st, _, b_s = http_request(f"{base}/v1/sense", method="POST", data=json.dumps({"text": "ami banglay", "mode": "<bn>"}).encode(), headers=hdr_j)
        assert st == 200 and json.loads(b_s)["output"] == "SENSE(<bn>):ami banglay"
        st, _, b_o = http_request(f"{base}/v1/ocr", method="POST", data=b"PNG-BYTES", headers=hdr_b)
        assert st == 200 and json.loads(b_o)["lines"][0]["text"] == "বাংলাদেশ"

        st_big, _, _ = http_request(f"{base}/v1/sense", method="POST", data=b"{}", headers={"Content-Type": "application/json", "Content-Length": str(MAX_REQUEST_BYTES + 1024)})
        assert st_big == 413

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            pl = json.dumps({"text": "ami banglay", "mode": "<bn>"}).encode("utf-8")
            p1, p2 = pl[:10], pl[10:]
            wire = f"{len(p1):x}\r\n".encode("ascii") + p1 + b"\r\n" + f"{len(p2):x}\r\n".encode("ascii") + p2 + b"\r\n0\r\n\r\n"
            conn.request("POST", "/v1/sense", body=wire, headers={"Content-Type": "application/json", "Transfer-Encoding": "chunked", "Connection": "keep-alive"})
            resp = conn.getresponse()
            assert resp.status == 200 and json.loads(resp.read())["output"] == "SENSE(<bn>):ami banglay"
            conn.request("GET", "/health")
            r2 = conn.getresponse()
            assert r2.status == 200 and json.loads(r2.read())["status"] == "ok"
        finally:
            conn.close()

        for extra, exp_st in ((f"Transfer-Encoding: chunked\r\n\r\n{MAX_REQUEST_BYTES + 16:x}\r\n", 413),
                              ("Transfer-Encoding: chunked\r\n\r\nZZZZ\r\n", 400),
                              ("Transfer-Encoding: gzip\r\n\r\n", 501),
                              ("Transfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n", 400)):
            raw_req = f"POST /v1/sense HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n{extra}".encode("ascii")
            s_code, hdrs, _ = raw_http_exchange(port, raw_req)
            assert s_code == exp_st and hdrs.get("connection") == "close"

        wav_b64 = base64.b64encode(make_wav_bytes(sample_rate=16000, n_samples=8000, amplitude=1000)).decode("ascii")
        for ep, payload_obj, key in (
            ("/v1/audio/enhance", {"audio_b64": wav_b64}, "audio_wav_b64"),
            ("/v1/audio/diarize", {"audio_b64": wav_b64}, "segments"),
            ("/v1/audio/verify", {"audio_a_b64": wav_b64, "audio_b_b64": wav_b64}, "same_speaker"),
            ("/v1/bridge/embed", {"modality": "text", "text": "আমি বাংলায় গান গাই", "dim": 128}, "data"),
            ("/v1/bridge/search", {"query_modality": "text", "query_text": "ঢাকা আবহাওয়া", "candidates": ["বৃষ্টি হবে", "ফুটবল খেলা"], "top_k": 2}, "results"),
        ):
            sc, _, rb = http_request(f"{base}{ep}", method="POST", data=json.dumps(payload_obj).encode(), headers=hdr_j)
            assert sc == 200 and key in json.loads(rb)
