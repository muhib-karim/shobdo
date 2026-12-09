"""End-to-end tests for SSE streaming endpoints, X-Request-ID tracing, 429 rate limiting & ShobdoClient."""

from __future__ import annotations

import base64
import io
import struct
import threading
import unittest
import wave

from shobdo import ShobdoClient, ShobdoClientError
from shobdo.server import ShobdoBackend, create_server
from shobdo.streaming_api import (
    TokenBucketRateLimiter,
    format_sse_event,
    parse_sse_bytes,
    resolve_request_id,
    split_bangla_sentences,
)


def _dummy_wav(sr: int = 16000, n: int = 1600) -> bytes:
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *([0, 900, -900, 0] * (n // 4))))
    return bio.getvalue()


class _FakeVoice:
    def speak(self, text: str, **kw):
        n = max(400, len(text) * 40)
        return [0.1, -0.1] * (n // 2), 24000


class _FakeSense:
    def run(self, text: str, mode: str = "<bn>", **kw) -> str:
        return f"[{mode}] {text}"


class _FakeEar:
    def transcribe(self, wav_bytes: bytes, **kw):
        lm = bool(kw.get("nbest_lm", False))
        return {"text": "আমি বাংলায় গান গাই", "lm_rescored": lm, "confidence": 0.91}


class _FakeRead:
    def read_image(self, img_bytes: bytes):
        return [{"text": "বাংলা ওসিআর", "confidence": 0.96}]


class TestStreamingApiAndClient(unittest.TestCase):
    def test_bangla_sentence_splitter_and_sse_roundtrip(self) -> None:
        sents = split_bangla_sentences("আমি বাংলায় গান গাই। তুমি কেমন আছো? আজ আবহাওয়া দারুণ! চমৎকার॥", max_chars=80)
        self.assertEqual(len(sents), 4)
        self.assertTrue(sents[0].endswith("।"))
        self.assertTrue(sents[1].endswith("?"))

        long_parts = split_bangla_sentences(" ".join(["বাংলা"] * 60), max_chars=40)
        self.assertGreater(len(long_parts), 4)
        for p in long_parts:
            self.assertLessEqual(len(p), 40)

        frame = format_sse_event("chunk", {"index": 0, "text": "শব্দ"}, event_id="req_1:0")
        events = parse_sse_bytes(frame)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "chunk")
        self.assertEqual(events[0]["id"], "req_1:0")
        self.assertEqual(events[0]["data"]["text"], "শব্দ")

        self.assertEqual(resolve_request_id("trace-abc_123:9"), "trace-abc_123:9")
        self.assertTrue(resolve_request_id("bad\r\nid").startswith("req_"))

    def test_token_bucket_rate_limiter_unit(self) -> None:
        rl = TokenBucketRateLimiter(rps=10.0, burst=2)
        ok1, rem1, ra1 = rl.allow("c1", now=100.0)
        ok2, rem2, ra2 = rl.allow("c1", now=100.0)
        ok3, rem3, ra3 = rl.allow("c1", now=100.0)
        self.assertTrue(ok1 and ok2)
        self.assertFalse(ok3)
        self.assertGreater(ra3, 0.0)
        ok4, _, _ = rl.allow("c1", now=100.2)
        self.assertTrue(ok4)

    def test_live_sse_streaming_and_client_full_roundtrip(self) -> None:
        backend = ShobdoBackend(voice=_FakeVoice(), sense=_FakeSense(), ear=_FakeEar(), read=_FakeRead())
        srv = create_server(host="127.0.0.1", port=0, backend=backend)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            client = ShobdoClient(f"http://127.0.0.1:{port}", request_id="client-trace-42")
            h = client.health()
            self.assertEqual(h["status"], "ok")
            self.assertEqual(client.last_request_id, "client-trace-42")
            self.assertEqual(len(h["loaded_modalities"]), 4)

            spec = client.openapi()
            self.assertIn("/v1/sense/stream", spec["paths"])
            self.assertIn("/v1/audio/speech/stream", spec["paths"])

            # 1. Live SSE /v1/audio/speech/stream
            sp_events = list(client.speech_stream("আমি বাংলায় গান গাই। আজ সকাল খুব সুন্দর!", voice="bd_female"))
            audio_chunks = [e for e in sp_events if e["event"] == "audio_chunk"]
            done_events = [e for e in sp_events if e["event"] == "done"]
            self.assertEqual(len(audio_chunks), 2)
            self.assertEqual(len(done_events), 1)
            self.assertEqual(client.last_request_id, "client-trace-42")
            wav0 = base64.b64decode(audio_chunks[0]["data"]["audio_b64"])
            self.assertTrue(wav0.startswith(b"RIFF"))
            self.assertEqual(done_events[0]["data"]["total_chunks"], 2)

            # 2. Live SSE /v1/sense/stream (multi-chunk overlap streaming)
            long_text = " ".join(["ami banglay gan gai"] * 25)
            sn_events = list(client.sense_stream(long_text, mode="<bn>", chunk_chars=80, overlap_chars=16))
            sn_chunks = [e for e in sn_events if e["event"] == "chunk"]
            sn_done = [e for e in sn_events if e["event"] == "done"]
            self.assertGreaterEqual(len(sn_chunks), 3)
            self.assertEqual(len(sn_done), 1)
            self.assertEqual(sn_done[0]["data"]["chunks"], len(sn_chunks))
            self.assertIn("ami banglay gan gai", sn_done[0]["data"]["output"])

            # 3. Standard endpoints via ShobdoClient
            wav = client.speech("নমস্কার")
            self.assertTrue(wav.startswith(b"RIFF"))
            tr = client.transcribe(_dummy_wav(), nbest_lm=True)
            self.assertIsInstance(tr, dict)
            self.assertEqual(tr["text"], "আমি বাংলায় গান গাই")
            self.assertTrue(tr["lm_rescored"])
            sn = client.sense("kal meeting ache", mode="<mix>")
            self.assertEqual(sn["mode"], "<mix>")
            ocr = client.ocr(b"\x89PNG\r\n\x1a\nfake")
            self.assertEqual(ocr["text"], "বাংলা ওসিআর")
            prom = client.metrics(fmt="prometheus")
            self.assertIsInstance(prom, str)
            self.assertIn('/v1/sense/stream', prom)
            self.assertIn('/v1/audio/speech/stream', prom)
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)

    def test_rate_limiter_429_and_client_backoff_retry(self) -> None:
        backend = ShobdoBackend(sense=_FakeSense())
        srv = create_server(host="127.0.0.1", port=0, backend=backend, rate_limit_rps=25.0, rate_limit_burst=1)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            # No-retry client sees immediate 429 on burst overflow
            strict_client = ShobdoClient(f"http://127.0.0.1:{port}", max_retries=0)
            self.assertEqual(strict_client.health()["status"], "ok")
            with self.assertRaises(ShobdoClientError) as ctx:
                strict_client.health()
            self.assertEqual(ctx.exception.status, 429)

            # Retry-enabled client automatically recovers after Retry-After
            retry_client = ShobdoClient(f"http://127.0.0.1:{port}", max_retries=2, backoff_base_s=0.05)
            self.assertEqual(retry_client.health()["status"], "ok")
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
