"""Unit & integration tests for Shobdo server v2 Ear KN3/bigram LM auto-discovery and Sense ACT headers."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODELS_DIR = REPO_ROOT / "web" / "models"
OPENAPI_DOC_PATH = REPO_ROOT / "docs" / "openapi.v1.json"
CAUSAL_TELEMETRY_PATH = REPO_ROOT / "results" / "telemetry" / "causal_interp_v2.json"


def _make_wav_bytes(sample_rate: int = 16000, n_samples: int = 5120) -> bytes:
    bio = io.BytesIO()
    samples = [int(9000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(n_samples)]
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_samples}h", *samples))
    return bio.getvalue()


def _http_request(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def _build_multipart(
    parts: list[tuple[str, bytes, str | None, str | None]],
    *,
    boundary: str = "ShobdoV2Kn3Boundary",
) -> tuple[bytes, str]:
    bnd = boundary.encode("ascii")
    chunks: list[bytes] = []
    for name, payload, filename, content_type in parts:
        chunks.append(b"--" + bnd + b"\r\n")
        disp = f'Content-Disposition: form-data; name="{name}"'
        if filename is not None:
            disp += f'; filename="{filename}"'
        chunks.append(disp.encode("utf-8") + b"\r\n")
        if content_type is not None:
            chunks.append(f"Content-Type: {content_type}\r\n".encode("utf-8"))
        chunks.append(b"\r\n")
        chunks.append(payload)
        chunks.append(b"\r\n")
    chunks.append(b"--" + bnd + b"--\r\n")
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _probs_to_logp(rows: list[list[float]]) -> list[list[float]]:
    return [[math.log(max(p, 1e-12)) for p in row] for row in rows]


def _make_fake_ear_onnx(models_dir: Path, *, lm_path: Path | None = None):
    """Build an EarONNX instance with a deterministic synthetic CTC session (no ORT required)."""
    import numpy as np
    from shobdo.ear import DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS, EarONNX

    pieces = ["<blank>", "\u2581বিজ্ঞান", "\u2581বিগ্যান", "\u2581ও", "\u2581প্রযুক্তির"]
    # Acoustic beam slightly favors corrupted "বিগ্যান ও প্রযুক্তির", while KN3/bigram LM rescues "বিজ্ঞান ও প্রযুক্তির".
    lp_rows = _probs_to_logp([
        [0.02, 0.45, 0.51, 0.01, 0.01],
        [0.996, 0.001, 0.001, 0.001, 0.001],
        [0.02, 0.01, 0.01, 0.94, 0.02],
        [0.02, 0.01, 0.01, 0.02, 0.94],
    ])

    class _FakeSession:
        def run(self, _output_names, feed):
            lp = np.asarray([lp_rows], dtype=np.float32)
            return [lp, feed["cache_len"]]

    ear = EarONNX.__new__(EarONNX)
    ear.model_path = models_dir / "shobdo-ear-fc22-int8.onnx"
    ear.models_dir = models_dir
    ear.meta = {
        "pieces": pieces,
        "blank_id": 0,
        "beam_size_default": 8,
        "chunk_mel_frames": 32,
        "cache_shapes": {"cache_len": [1]},
    }
    ear.pieces = list(pieces)
    ear.blank_id = 0
    ear.beam_size_default = 8
    ear.nbest_lm = False
    ear.lm_path = lm_path
    ear.lm_weight = DEFAULT_LM_WEIGHT
    ear.word_bonus = DEFAULT_WORD_BONUS
    ear._lm_cache = {}
    ear._lm = None
    ear._lm_default_path = None
    ear.last_result = None
    ear.session = _FakeSession()
    ear._input_names = ["mel", "cache_len"]
    ear._cache_names = ["cache_len"]
    ear._output_names = ["log_probs", "next_cache_len"]
    return ear


def _make_fake_sense_onnx(enc_loops: int = 4):
    """Build a SenseONNX instance backed by tiny deterministic numpy encoder/decoder stubs."""
    import numpy as np
    from shobdo import SenseONNX

    pieces = ["<pad>", "</s>", "<unk>", "\u2581শব্দ"]

    class _Enc:
        def run(self, _o, feed):
            s = feed["src_ids"].shape[1]
            return [np.zeros((1, 2, s, 4), dtype=np.float32) for _ in range(2)]

    class _Dec:
        def run(self, _o, feed):
            b = feed["token_id"].shape[0]
            step = int(feed["step_pos"][0])
            lg = np.full((b, len(pieces)), -10.0, dtype=np.float32)
            lg[:, 3 if step == 0 else 1] = 10.0
            p = feed["past_k_0"].shape[2]
            pres = np.zeros((b, 2, p + 1, 4), dtype=np.float32)
            return [lg, pres, pres]

    sense = SenseONNX.__new__(SenseONNX)
    sense.meta = {
        "config": {
            "max_src_len": 64,
            "max_tgt_len": 16,
            "enc_loops": enc_loops,
            "dec_layers": 1,
            "dec_n_heads": 2,
            "dec_d_kv": 4,
            "pad_id": 0,
            "bos_id": 0,
            "eos_id": 1,
        },
        "frontend": {"version": 2},
    }
    sense.frontend_schema = 2
    sense.tok = {"pieces": pieces}
    sense.enc = _Enc()
    sense.dec = _Dec()
    sense.last_telemetry = None
    return sense


class _RecordingEarStub:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transcribe(self, audio_bytes: bytes, **kw) -> str:
        self.calls.append({"audio_len": len(audio_bytes), **kw})
        return "আমি বাংলায় গান গাই"


class _MinimalSenseStub:
    def run(self, text: str, mode: str = "<bn>", **kw) -> str:
        return f"SENSE({mode}):{text}"


class TestServerV2EarKn3Discovery(unittest.TestCase):
    def _sample_corpus(self) -> list[str]:
        return [
            "বিজ্ঞান ও প্রযুক্তির উন্নতিতে শিক্ষার্থীরা এগিয়ে যাচ্ছে",
            "বিজ্ঞান ও প্রযুক্তির গবেষণায় নতুন সাফল্য এসেছে",
            "বাংলা ভাষা আমাদের গর্ব এবং সাংস্কৃতিক ঐতিহ্য",
            "আগামীকাল সকালে ঢাকা শহরে বৃষ্টি হতে পারে",
            "আমি আজ অফিসে যাব এবং নতুন কাজ করব",
        ] * 4

    def test_kn3_preferred_over_bigram_with_fallback_and_none_header(self) -> None:
        from shobdo.ear import DEFAULT_KN3_LM_FILENAME, DEFAULT_LM_FILENAME
        from shobdo.kn_lm import ModifiedKneserNeyLM
        from shobdo.server import ShobdoBackend, create_server
        from shobdo_ear.lm_rescore import CompactBigramLM

        wav = _make_wav_bytes()
        wav_b64 = base64.b64encode(wav).decode("ascii")
        corpus = self._sample_corpus()

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            kn3_dir = td / "both_kn3_and_bigram"
            bi_dir = td / "bigram_only"
            empty_dir = td / "empty_models"
            for d in (kn3_dir, bi_dir, empty_dir):
                d.mkdir()

            kn3_lm = ModifiedKneserNeyLM.from_texts(corpus)
            bi_lm = CompactBigramLM.from_texts(corpus)
            kn3_lm.save(kn3_dir / DEFAULT_KN3_LM_FILENAME)
            bi_lm.save(kn3_dir / DEFAULT_LM_FILENAME)
            bi_lm.save(bi_dir / DEFAULT_LM_FILENAME)

            # 1. Stub Ear auto-discovery across kn3 / bigram / none directories + explicit nbest_lm=false
            for mdir, expected_hdr, expected_fname in (
                (kn3_dir, "kn3", DEFAULT_KN3_LM_FILENAME),
                (bi_dir, "bigram", DEFAULT_LM_FILENAME),
                (empty_dir, "none", None),
            ):
                stub = _RecordingEarStub()
                srv = create_server("127.0.0.1", 0, backend=ShobdoBackend(ear=stub), models_dir=mdir)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                base = f"http://127.0.0.1:{port}"
                try:
                    # JSON request without explicit nbest_lm
                    st, hdrs, raw = _http_request(
                        f"{base}/v1/audio/transcriptions",
                        method="POST",
                        data=json.dumps({"audio_b64": wav_b64}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(hdrs.get("x-shobdo-ear-lm"), expected_hdr)
                    self.assertEqual(json.loads(raw.decode("utf-8"))["text"], "আমি বাংলায় গান গাই")
                    if expected_fname is not None:
                        self.assertTrue(stub.calls[-1]["nbest_lm"])
                        self.assertEqual(Path(stub.calls[-1]["lm_path"]).name, expected_fname)
                    else:
                        self.assertNotIn("lm_path", stub.calls[-1])

                    # Multipart response_format=text & verbose_json both carry X-Shobdo-Ear-Lm
                    for fmt in ("text", "verbose_json"):
                        mp_body, mp_ct = _build_multipart([
                            ("file", wav, "clip.wav", "audio/wav"),
                            ("response_format", fmt.encode("utf-8"), None, None),
                        ])
                        st_f, hdrs_f, _ = _http_request(
                            f"{base}/v1/audio/transcriptions",
                            method="POST",
                            data=mp_body,
                            headers={"Content-Type": mp_ct},
                        )
                        self.assertEqual(st_f, 200)
                        self.assertEqual(hdrs_f.get("x-shobdo-ear-lm"), expected_hdr)

                    # Explicit nbest_lm=false always disables LM and reports X-Shobdo-Ear-Lm: none
                    st_off, hdrs_off, _ = _http_request(
                        f"{base}/v1/audio/transcriptions",
                        method="POST",
                        data=json.dumps({"audio_b64": wav_b64, "nbest_lm": False}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    self.assertEqual(st_off, 200)
                    self.assertEqual(hdrs_off.get("x-shobdo-ear-lm"), "none")
                    self.assertIs(stub.calls[-1]["nbest_lm"], False)
                    self.assertNotIn("lm_path", stub.calls[-1])
                finally:
                    srv.shutdown()
                    srv.server_close()

            # 2. Shipped web/models contains shobdo-ear-kn3-lm.json.gz -> reports kn3
            if (MODELS_DIR / DEFAULT_KN3_LM_FILENAME).is_file():
                stub_shipped = _RecordingEarStub()
                srv_ship = create_server("127.0.0.1", 0, backend=ShobdoBackend(ear=stub_shipped), models_dir=MODELS_DIR)
                port_s = srv_ship.server_address[1]
                th_s = threading.Thread(target=srv_ship.serve_forever, daemon=True)
                th_s.start()
                try:
                    st_s, hdrs_s, _ = _http_request(
                        f"http://127.0.0.1:{port_s}/v1/audio/transcriptions",
                        method="POST",
                        data=wav,
                        headers={"Content-Type": "audio/wav"},
                    )
                    self.assertEqual(st_s, 200)
                    self.assertEqual(hdrs_s.get("x-shobdo-ear-lm"), "kn3")
                finally:
                    srv_ship.shutdown()
                    srv_ship.server_close()

            # 3. End-to-end EarONNX rescoring via load_ear_lm (KN3, bigram fallback, explicit lm_path, none, 503)
            if importlib.util.find_spec("numpy") is None:
                return

            # 3a. EarONNX in kn3_dir prefers KN3 and rescues "বিজ্ঞান ও প্রযুক্তির"
            ear_kn3 = _make_fake_ear_onnx(kn3_dir)
            srv_kn3 = create_server("127.0.0.1", 0, backend=ShobdoBackend(ear=ear_kn3), models_dir=kn3_dir)
            port_k = srv_kn3.server_address[1]
            th_k = threading.Thread(target=srv_kn3.serve_forever, daemon=True)
            th_k.start()
            try:
                st_k, hdrs_k, raw_k = _http_request(
                    f"http://127.0.0.1:{port_k}/v1/audio/transcriptions",
                    method="POST",
                    data=json.dumps({"audio_b64": wav_b64, "lm_weight": 0.30, "response_format": "verbose_json"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st_k, 200)
                self.assertEqual(hdrs_k.get("x-shobdo-ear-lm"), "kn3")
                obj_k = json.loads(raw_k.decode("utf-8"))
                self.assertTrue(obj_k["lm_rescored"])
                self.assertEqual(obj_k["text"], "বিজ্ঞান ও প্রযুক্তির")
                self.assertIsInstance(ear_kn3.lm, ModifiedKneserNeyLM)

                # Disabling nbest_lm yields acoustic-only decode + X-Shobdo-Ear-Lm: none
                st_no, hdrs_no, raw_no = _http_request(
                    f"http://127.0.0.1:{port_k}/v1/audio/transcriptions",
                    method="POST",
                    data=json.dumps({"audio_b64": wav_b64, "nbest_lm": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st_no, 200)
                self.assertEqual(hdrs_no.get("x-shobdo-ear-lm"), "none")
                obj_no = json.loads(raw_no.decode("utf-8"))
                self.assertFalse(obj_no["lm_rescored"])
                self.assertEqual(obj_no["text"], "বিগ্যান ও প্রযুক্তির")
            finally:
                srv_kn3.shutdown()
                srv_kn3.server_close()

            # 3b. EarONNX in bigram-only dir falls back to CompactBigramLM
            ear_bi = _make_fake_ear_onnx(bi_dir)
            srv_bi = create_server("127.0.0.1", 0, backend=ShobdoBackend(ear=ear_bi), models_dir=bi_dir)
            port_b = srv_bi.server_address[1]
            th_b = threading.Thread(target=srv_bi.serve_forever, daemon=True)
            th_b.start()
            try:
                st_b, hdrs_b, raw_b = _http_request(
                    f"http://127.0.0.1:{port_b}/v1/audio/transcriptions",
                    method="POST",
                    data=json.dumps({"audio_b64": wav_b64, "lm_weight": 0.30}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st_b, 200)
                self.assertEqual(hdrs_b.get("x-shobdo-ear-lm"), "bigram")
                self.assertTrue(json.loads(raw_b.decode("utf-8"))["lm_rescored"])
                self.assertIsInstance(ear_bi.lm, CompactBigramLM)
            finally:
                srv_bi.shutdown()
                srv_bi.server_close()

            # 3c. Explicit ear.lm_path pointing to legacy bigram overrides auto-discovered KN3
            ear_explicit = _make_fake_ear_onnx(kn3_dir, lm_path=kn3_dir / DEFAULT_LM_FILENAME)
            srv_exp = create_server("127.0.0.1", 0, backend=ShobdoBackend(ear=ear_explicit), models_dir=kn3_dir)
            port_e = srv_exp.server_address[1]
            th_e = threading.Thread(target=srv_exp.serve_forever, daemon=True)
            th_e.start()
            try:
                st_e, hdrs_e, _ = _http_request(
                    f"http://127.0.0.1:{port_e}/v1/audio/transcriptions",
                    method="POST",
                    data=wav,
                    headers={"Content-Type": "audio/wav"},
                )
                self.assertEqual(st_e, 200)
                self.assertEqual(hdrs_e.get("x-shobdo-ear-lm"), "bigram")
                self.assertIsInstance(ear_explicit.lm, CompactBigramLM)
            finally:
                srv_exp.shutdown()
                srv_exp.server_close()

            # 3d. Empty models dir: default decode succeeds with header=none; explicit nbest_lm=true -> 503
            ear_empty = _make_fake_ear_onnx(empty_dir)
            srv_empty = create_server("127.0.0.1", 0, backend=ShobdoBackend(ear=ear_empty), models_dir=empty_dir)
            port_m = srv_empty.server_address[1]
            th_m = threading.Thread(target=srv_empty.serve_forever, daemon=True)
            th_m.start()
            try:
                st_m, hdrs_m, raw_m = _http_request(
                    f"http://127.0.0.1:{port_m}/v1/audio/transcriptions",
                    method="POST",
                    data=wav,
                    headers={"Content-Type": "audio/wav"},
                )
                self.assertEqual(st_m, 200)
                self.assertEqual(hdrs_m.get("x-shobdo-ear-lm"), "none")
                self.assertFalse(json.loads(raw_m.decode("utf-8"))["lm_rescored"])

                st_503, _, raw_503 = _http_request(
                    f"http://127.0.0.1:{port_m}/v1/audio/transcriptions",
                    method="POST",
                    data=json.dumps({"audio_b64": wav_b64, "nbest_lm": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st_503, 503)
                self.assertIn("error", json.loads(raw_503.decode("utf-8")))
            finally:
                srv_empty.shutdown()
                srv_empty.server_close()


class TestServerV2SenseActHeaders(unittest.TestCase):
    EXPECTED_4LOOP: dict[str, tuple[str, str]] = {
        "<g2p>": ("2", "50.0"),
        "<roman>": ("2", "50.0"),
        "<fix>": ("3", "25.0"),
        "<norm>": ("3", "25.0"),
        "<register>": ("3", "25.0"),
        "<en>": ("3", "25.0"),
        "<dialect>": ("4", "0.0"),
        "<bn>": ("4", "0.0"),
        "<mix>": ("4", "0.0"),
        "<punct>": ("4", "0.0"),
    }

    def test_sense_act_headers_across_modes_telemetry_parity_and_stream(self) -> None:
        from shobdo.server import ShobdoBackend, create_server
        from shobdo.streaming_api import parse_sse_bytes

        # Cross-check expected table directly against EXP-INTERP-002 telemetry artifact
        tel = json.loads(CAUSAL_TELEMETRY_PATH.read_text(encoding="utf-8"))
        per_mode = tel["experiments"]["act"]["pareto_summary"]["per_mode_optimal"]
        for mode, (rec_s, saved_s) in self.EXPECTED_4LOOP.items():
            self.assertEqual(int(rec_s), int(per_mode[mode]["optimal_exit_loop"]))
            self.assertAlmostEqual(float(saved_s), float(per_mode[mode]["encoder_flops_saved_pct"]), places=6)

        # 1. Plain stub Sense (no last_telemetry / no meta) uses EXP-INTERP-002 Pareto table cleanly
        srv_stub = create_server("127.0.0.1", 0, backend=ShobdoBackend(sense=_MinimalSenseStub()))
        port_stub = srv_stub.server_address[1]
        th_stub = threading.Thread(target=srv_stub.serve_forever, daemon=True)
        th_stub.start()
        base_stub = f"http://127.0.0.1:{port_stub}"
        try:
            for mode, (exp_rec, exp_saved) in self.EXPECTED_4LOOP.items():
                st, hdrs, raw = _http_request(
                    f"{base_stub}/v1/sense",
                    method="POST",
                    data=json.dumps({"text": "ami banglay", "mode": mode}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st, 200)
                self.assertEqual(hdrs.get("x-shobdo-enc-loops"), "4")
                self.assertEqual(hdrs.get("x-shobdo-act-recommended-loop"), exp_rec)
                self.assertEqual(hdrs.get("x-shobdo-act-flops-saved-pct"), exp_saved)
                body = json.loads(raw.decode("utf-8"))
                self.assertEqual(body, {"output": f"SENSE({mode}):ami banglay", "mode": mode})

            # /v1/sense/stream SSE endpoint also emits non-breaking ACT observability headers
            for mode, (exp_rec, exp_saved) in (("<g2p>", ("2", "50.0")), ("<fix>", ("3", "25.0")), ("<dialect>", ("4", "0.0"))):
                st_sse, hdrs_sse, raw_sse = _http_request(
                    f"{base_stub}/v1/sense/stream",
                    method="POST",
                    data=json.dumps({"text": "ami banglay gan gai", "mode": mode}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st_sse, 200)
                self.assertIn("text/event-stream", hdrs_sse.get("content-type", ""))
                self.assertEqual(hdrs_sse.get("x-shobdo-enc-loops"), "4")
                self.assertEqual(hdrs_sse.get("x-shobdo-act-recommended-loop"), exp_rec)
                self.assertEqual(hdrs_sse.get("x-shobdo-act-flops-saved-pct"), exp_saved)
                events = parse_sse_bytes(raw_sse)
                self.assertTrue(any(e["event"] == "done" for e in events))
        finally:
            srv_stub.shutdown()
            srv_stub.server_close()

        # 2. Real SenseONNX (populating last_telemetry) for 4-loop and custom 3-loop encoders
        if importlib.util.find_spec("numpy") is None:
            return

        sense4 = _make_fake_sense_onnx(enc_loops=4)
        srv4 = create_server("127.0.0.1", 0, backend=ShobdoBackend(sense=sense4))
        port4 = srv4.server_address[1]
        th4 = threading.Thread(target=srv4.serve_forever, daemon=True)
        th4.start()
        try:
            for mode, (exp_rec, exp_saved) in (
                ("<g2p>", ("2", "50.0")),
                ("<fix>", ("3", "25.0")),
                ("<dialect>", ("4", "0.0")),
            ):
                st, hdrs, raw = _http_request(
                    f"http://127.0.0.1:{port4}/v1/sense",
                    method="POST",
                    data=json.dumps({"text": "shobdo", "mode": mode}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st, 200)
                self.assertEqual(hdrs.get("x-shobdo-enc-loops"), "4")
                self.assertEqual(hdrs.get("x-shobdo-act-recommended-loop"), exp_rec)
                self.assertEqual(hdrs.get("x-shobdo-act-flops-saved-pct"), exp_saved)
                self.assertEqual(json.loads(raw.decode("utf-8")), {"output": "শব্দ", "mode": mode})
                self.assertIsNotNone(sense4.last_telemetry)
                self.assertEqual(sense4.last_telemetry["mode"], mode)
        finally:
            srv4.shutdown()
            srv4.server_close()

        sense3 = _make_fake_sense_onnx(enc_loops=3)
        srv3 = create_server("127.0.0.1", 0, backend=ShobdoBackend(sense=sense3))
        port3 = srv3.server_address[1]
        th3 = threading.Thread(target=srv3.serve_forever, daemon=True)
        th3.start()
        try:
            st3, hdrs3, _ = _http_request(
                f"http://127.0.0.1:{port3}/v1/sense",
                method="POST",
                data=json.dumps({"text": "shobdo", "mode": "<g2p>"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st3, 200)
            self.assertEqual(hdrs3.get("x-shobdo-enc-loops"), "3")
            self.assertEqual(hdrs3.get("x-shobdo-act-recommended-loop"), "2")
            self.assertEqual(hdrs3.get("x-shobdo-act-flops-saved-pct"), "33.3")
        finally:
            srv3.shutdown()
            srv3.server_close()

        # 3. Stale last_telemetry from a different mode never leaks across modes
        class _StaleTelemetrySense:
            last_telemetry = {
                "mode": "<g2p>",
                "enc_loops": 4,
                "recommended_exit_loop": 2,
                "estimated_flops_saved_pct": 50.0,
            }

            def run(self, text: str, mode: str = "<bn>", **kw) -> str:
                return text

        srv_stale = create_server("127.0.0.1", 0, backend=ShobdoBackend(sense=_StaleTelemetrySense()))
        port_st = srv_stale.server_address[1]
        th_st = threading.Thread(target=srv_stale.serve_forever, daemon=True)
        th_st.start()
        try:
            st_st, hdrs_st, _ = _http_request(
                f"http://127.0.0.1:{port_st}/v1/sense",
                method="POST",
                data=json.dumps({"text": "ami", "mode": "<dialect>"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_st, 200)
            self.assertEqual(hdrs_st.get("x-shobdo-enc-loops"), "4")
            self.assertEqual(hdrs_st.get("x-shobdo-act-recommended-loop"), "4")
            self.assertEqual(hdrs_st.get("x-shobdo-act-flops-saved-pct"), "0.0")
        finally:
            srv_stale.shutdown()
            srv_stale.server_close()


class TestOpenApiZeroDriftAndHygiene(unittest.TestCase):
    def test_openapi_zero_drift_live_match_and_zero_em_dashes(self) -> None:
        from shobdo.server import ShobdoBackend, create_server

        proc = subprocess.run(
            [sys.executable, "-m", "shobdo.openapi_spec", "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"OpenAPI check failed: {proc.stdout}\n{proc.stderr}")

        committed = json.loads(OPENAPI_DOC_PATH.read_text(encoding="utf-8"))
        srv = create_server("127.0.0.1", 0, backend=ShobdoBackend())
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            st, _, raw = _http_request(f"http://127.0.0.1:{port}/v1/openapi.json")
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw.decode("utf-8")), committed)
        finally:
            srv.shutdown()
            srv.server_close()

        for rel in ("shobdo/server.py", "tests/test_server_v2_kn3_and_act.py"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, f"Forbidden em-dash in {rel}")


if __name__ == "__main__":
    unittest.main()
