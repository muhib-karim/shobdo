"""End-to-end tests for SSE streaming endpoints, X-Request-ID tracing, 429 rate limiting & ShobdoClient."""
from __future__ import annotations

import base64
from types import SimpleNamespace
import unittest

from shobdo import ShobdoClient, ShobdoClientError
from shobdo.server import ShobdoBackend
from shobdo.streaming_api import TokenBucketRateLimiter, format_sse_event, parse_sse_bytes, resolve_request_id, split_bangla_sentences
from tests._helpers import make_wav_bytes, server_ctx


class TestStreamingApiAndClient(unittest.TestCase):
    def test_bangla_sentence_splitter_and_sse_roundtrip(self) -> None:
        sents = split_bangla_sentences("আমি বাংলায় গান গাই। তুমি কেমন আছো? আজ আবহাওয়া দারুণ! চমৎকার॥", max_chars=80)
        self.assertTrue(len(sents) == 4 and sents[0].endswith("।") and sents[1].endswith("?"))
        long_parts = split_bangla_sentences(" ".join(["বাংলা"] * 60), max_chars=40)
        self.assertTrue(len(long_parts) > 4 and all(len(p) <= 40 for p in long_parts))
        ev = parse_sse_bytes(format_sse_event("chunk", {"index": 0, "text": "শব্দ"}, event_id="req_1:0"))
        self.assertEqual((len(ev), ev[0]["event"], ev[0]["id"], ev[0]["data"]["text"]), (1, "chunk", "req_1:0", "শব্দ"))
        self.assertEqual(resolve_request_id("trace-abc_123:9"), "trace-abc_123:9")
        self.assertTrue(resolve_request_id("bad\r\nid").startswith("req_"))

    def test_token_bucket_rate_limiter_unit(self) -> None:
        rl = TokenBucketRateLimiter(rps=10.0, burst=2)
        ok1, _, _ = rl.allow("c1", now=100.0)
        ok2, _, _ = rl.allow("c1", now=100.0)
        ok3, _, ra3 = rl.allow("c1", now=100.0)
        ok4, _, _ = rl.allow("c1", now=100.2)
        self.assertTrue(ok1 and ok2 and not ok3 and ra3 > 0.0 and ok4)

    def test_live_sse_streaming_and_client_full_roundtrip(self) -> None:
        backend = ShobdoBackend(
            voice=SimpleNamespace(speak=lambda text, **kw: ([0.1, -0.1] * (max(400, len(text) * 40) // 2), 24000)),
            sense=SimpleNamespace(run=lambda text, mode="<bn>", **kw: f"[{mode}] {text}"),
            ear=SimpleNamespace(transcribe=lambda _w, **kw: {"text": "আমি বাংলায় গান গাই", "lm_rescored": bool(kw.get("nbest_lm", False)), "confidence": 0.91}),
            read=SimpleNamespace(read_image=lambda _b: [{"text": "বাংলা ওসিআর", "confidence": 0.96}]),
        )
        with server_ctx(backend) as (_srv, base):
            client = ShobdoClient(base, request_id="client-trace-42")
            h, spec = client.health(), client.openapi()
            self.assertEqual((h["status"], client.last_request_id, len(h["loaded_modalities"])), ("ok", "client-trace-42", 4))
            self.assertTrue("/v1/sense/stream" in spec["paths"] and "/v1/audio/speech/stream" in spec["paths"])
            sp_ev = list(client.speech_stream("আমি বাংলায় গান গাই। আজ সকাল খুব সুন্দর!", voice="bd_female"))
            ac, dn = [e for e in sp_ev if e["event"] == "audio_chunk"], [e for e in sp_ev if e["event"] == "done"]
            self.assertTrue(len(ac) == 2 and len(dn) == 1 and client.last_request_id == "client-trace-42" and base64.b64decode(ac[0]["data"]["audio_b64"]).startswith(b"RIFF") and dn[0]["data"]["total_chunks"] == 2)
            sn_ev = list(client.sense_stream(" ".join(["ami banglay gan gai"] * 25), mode="<bn>", chunk_chars=80, overlap_chars=16))
            sc, sd = [e for e in sn_ev if e["event"] == "chunk"], [e for e in sn_ev if e["event"] == "done"]
            self.assertTrue(len(sc) >= 3 and len(sd) == 1 and sd[0]["data"]["chunks"] == len(sc) and "ami banglay gan gai" in sd[0]["data"]["output"])
            tr = client.transcribe(make_wav_bytes(sample_rate=16000, n_samples=1600, amplitude=900), nbest_lm=True)
            self.assertTrue(client.speech("নমস্কার").startswith(b"RIFF") and tr["text"] == "আমি বাংলায় গান গাই" and tr["lm_rescored"])
            self.assertEqual((client.sense("kal meeting ache", mode="<mix>")["mode"], client.ocr(b"\x89PNG\r\n\x1a\nfake")["text"]), ("<mix>", "বাংলা ওসিআর"))
            prom = client.metrics(fmt="prometheus")
            self.assertTrue(isinstance(prom, str) and "/v1/sense/stream" in prom and "/v1/audio/speech/stream" in prom)

    def test_rate_limiter_429_and_client_backoff_retry(self) -> None:
        from shobdo.server import create_server
        import threading
        srv = create_server(host="127.0.0.1", port=0, backend=ShobdoBackend(sense=SimpleNamespace(run=lambda t, mode="<bn>", **kw: f"[{mode}] {t}")), rate_limit_rps=25.0, rate_limit_burst=1)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            strict = ShobdoClient(base, max_retries=0)
            self.assertEqual(strict.health()["status"], "ok")
            with self.assertRaises(ShobdoClientError) as ctx:
                strict.health()
            self.assertEqual(ctx.exception.status, 429)
            self.assertEqual(ShobdoClient(base, max_retries=2, backoff_base_s=0.05).health()["status"], "ok")
        finally:
            srv.shutdown(); srv.server_close(); th.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
