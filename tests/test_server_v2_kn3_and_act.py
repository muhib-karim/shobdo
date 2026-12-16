"""Unit & integration tests for Shobdo server v2 Ear KN3/bigram LM auto-discovery and Sense ACT headers."""
from __future__ import annotations

import base64
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import MODELS_DIR, REPO_ROOT, build_multipart, http_request as _http_request, make_wav_bytes, probs_to_logp as _probs_to_logp

OPENAPI_DOC_PATH = REPO_ROOT / "docs" / "openapi.v1.json"
CAUSAL_TELEMETRY_PATH = REPO_ROOT / "results" / "telemetry" / "causal_interp_v2.json"


@contextmanager
def _srv_ctx(backend, models_dir=None):
    from shobdo.server import create_server

    kw = {"models_dir": models_dir} if models_dir is not None else {}
    srv = create_server("127.0.0.1", 0, backend=backend, **kw)
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown(); srv.server_close()


def _make_fake_ear_onnx(models_dir: Path, *, lm_path: Path | None = None):
    import numpy as np
    from shobdo.ear import DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS, EarONNX

    pieces = ["<blank>", "\u2581বিজ্ঞান", "\u2581বিগ্যান", "\u2581ও", "\u2581প্রযুক্তির"]
    lp_rows = _probs_to_logp([[0.02, 0.45, 0.51, 0.01, 0.01], [0.996, 0.001, 0.001, 0.001, 0.001], [0.02, 0.01, 0.01, 0.94, 0.02], [0.02, 0.01, 0.01, 0.02, 0.94]])
    class _FakeSession:
        def run(self, _o, feed): return [np.asarray([lp_rows], dtype=np.float32), feed["cache_len"]]
    ear = EarONNX.__new__(EarONNX)
    ear.model_path, ear.models_dir = models_dir / "shobdo-ear-fc22-int8.onnx", models_dir
    ear.meta = {"pieces": pieces, "blank_id": 0, "beam_size_default": 8, "chunk_mel_frames": 32, "cache_shapes": {"cache_len": [1]}}
    ear.pieces, ear.blank_id, ear.beam_size_default = list(pieces), 0, 8
    ear.nbest_lm, ear.lm_path, ear.lm_weight, ear.word_bonus = False, lm_path, DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS
    ear._lm_cache, ear._lm, ear._lm_default_path, ear.last_result = {}, None, None, None
    ear.session, ear._input_names, ear._cache_names, ear._output_names = _FakeSession(), ["mel", "cache_len"], ["cache_len"], ["log_probs", "next_cache_len"]
    return ear


def _make_fake_sense_onnx(enc_loops: int = 4):
    import numpy as np
    from shobdo import SenseONNX

    pieces = ["<pad>", "</s>", "<unk>", "\u2581শব্দ"]
    class _Enc:
        def run(self, _o, feed): return [np.zeros((1, 2, feed["src_ids"].shape[1], 4), dtype=np.float32) for _ in range(2)]
    class _Dec:
        def run(self, _o, feed):
            b, step, p = feed["token_id"].shape[0], int(feed["step_pos"][0]), feed["past_k_0"].shape[2]
            lg = np.full((b, len(pieces)), -10.0, dtype=np.float32); lg[:, 3 if step == 0 else 1] = 10.0
            pres = np.zeros((b, 2, p + 1, 4), dtype=np.float32)
            return [lg, pres, pres]
    s = SenseONNX.__new__(SenseONNX)
    s.meta, s.frontend_schema, s.tok, s.enc, s.dec, s.last_telemetry = {"config": {"max_src_len": 64, "max_tgt_len": 16, "enc_loops": enc_loops, "dec_layers": 1, "dec_n_heads": 2, "dec_d_kv": 4, "pad_id": 0, "bos_id": 0, "eos_id": 1}, "frontend": {"version": 2}}, 2, {"pieces": pieces}, _Enc(), _Dec(), None
    return s


class _RecordingEarStub:
    def __init__(self) -> None: self.calls: list[dict] = []
    def transcribe(self, audio_bytes: bytes, **kw) -> str:
        self.calls.append({"audio_len": len(audio_bytes), **kw}); return "আমি বাংলায় গান গাই"


class _MinimalSenseStub:
    def run(self, text: str, mode: str = "<bn>", **kw) -> str: return f"SENSE({mode}):{text}"


class TestServerV2EarKn3Discovery(unittest.TestCase):
    def _sample_corpus(self) -> list[str]:
        return ["বিজ্ঞান ও প্রযুক্তির উন্নতিতে শিক্ষার্থীরা এগিয়ে যাচ্ছে", "বিজ্ঞান ও প্রযুক্তির গবেষণায় নতুন সাফল্য এসেছে", "বাংলা ভাষা আমাদের গর্ব এবং সাংস্কৃতিক ঐতিহ্য", "আগামীকাল সকালে ঢাকা শহরে বৃষ্টি হতে পারে", "আমি আজ অফিসে যাব এবং নতুন কাজ করব"] * 4

    def test_kn3_preferred_over_bigram_with_fallback_and_none_header(self) -> None:
        from shobdo.ear import DEFAULT_KN3_LM_FILENAME, DEFAULT_LM_FILENAME
        from shobdo.kn_lm import ModifiedKneserNeyLM
        from shobdo.server import ShobdoBackend
        from shobdo_ear.lm_rescore import CompactBigramLM

        wav = make_wav_bytes(16000, 5360, amplitude=9000)
        wav_b64 = base64.b64encode(wav).decode("ascii")
        corpus = self._sample_corpus()

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp); kn3_dir, bi_dir, empty_dir = td / "kn3", td / "bi", td / "empty"
            for d in (kn3_dir, bi_dir, empty_dir): d.mkdir()
            kn3_lm, bi_lm = ModifiedKneserNeyLM.from_texts(corpus), CompactBigramLM.from_texts(corpus)
            kn3_lm.save(kn3_dir / DEFAULT_KN3_LM_FILENAME); bi_lm.save(kn3_dir / DEFAULT_LM_FILENAME); bi_lm.save(bi_dir / DEFAULT_LM_FILENAME)

            for mdir, exp_hdr, exp_fn in ((kn3_dir, "kn3", DEFAULT_KN3_LM_FILENAME), (bi_dir, "bigram", DEFAULT_LM_FILENAME), (empty_dir, "none", None)):
                stub = _RecordingEarStub()
                with _srv_ctx(ShobdoBackend(ear=stub), models_dir=mdir) as base:
                    st, hdrs, raw = _http_request(f"{base}/v1/audio/transcriptions", method="POST", data=json.dumps({"audio_b64": wav_b64}).encode(), headers={"Content-Type": "application/json"})
                    self.assertEqual((st, hdrs.get("x-shobdo-ear-lm"), json.loads(raw.decode())["text"]), (200, exp_hdr, "আমি বাংলায় গান গাই"))
                    if exp_fn:
                        self.assertTrue(stub.calls[-1]["nbest_lm"] and Path(stub.calls[-1]["lm_path"]).name == exp_fn)
                    else:
                        self.assertNotIn("lm_path", stub.calls[-1])
                    for fmt in ("text", "verbose_json"):
                        mp_b, mp_ct = build_multipart([("file", wav, "clip.wav", "audio/wav"), ("response_format", fmt.encode(), None, None)], boundary="ShobdoV2Kn3Boundary")
                        st_f, hdrs_f, _ = _http_request(f"{base}/v1/audio/transcriptions", method="POST", data=mp_b, headers={"Content-Type": mp_ct})
                        self.assertEqual((st_f, hdrs_f.get("x-shobdo-ear-lm")), (200, exp_hdr))
                    st_off, hdrs_off, _ = _http_request(f"{base}/v1/audio/transcriptions", method="POST", data=json.dumps({"audio_b64": wav_b64, "nbest_lm": False}).encode(), headers={"Content-Type": "application/json"})
                    self.assertEqual((st_off, hdrs_off.get("x-shobdo-ear-lm"), stub.calls[-1]["nbest_lm"]), (200, "none", False))
                    self.assertNotIn("lm_path", stub.calls[-1])

            if (MODELS_DIR / DEFAULT_KN3_LM_FILENAME).is_file():
                with _srv_ctx(ShobdoBackend(ear=_RecordingEarStub()), models_dir=MODELS_DIR) as base:
                    st_s, hdrs_s, _ = _http_request(f"{base}/v1/audio/transcriptions", method="POST", data=wav, headers={"Content-Type": "audio/wav"})
                    self.assertEqual((st_s, hdrs_s.get("x-shobdo-ear-lm")), (200, "kn3"))

            if importlib.util.find_spec("numpy") is None:
                return

            ear_kn3 = _make_fake_ear_onnx(kn3_dir)
            with _srv_ctx(ShobdoBackend(ear=ear_kn3), models_dir=kn3_dir) as base:
                st_k, hdrs_k, raw_k = _http_request(f"{base}/v1/audio/transcriptions", method="POST", data=json.dumps({"audio_b64": wav_b64, "lm_weight": 0.30, "response_format": "verbose_json"}).encode(), headers={"Content-Type": "application/json"})
                obj_k = json.loads(raw_k.decode())
                self.assertEqual((st_k, hdrs_k.get("x-shobdo-ear-lm"), obj_k["lm_rescored"], obj_k["text"]), (200, "kn3", True, "বিজ্ঞান ও প্রযুক্তির"))
                self.assertIsInstance(ear_kn3.lm, ModifiedKneserNeyLM)
                st_no, hdrs_no, raw_no = _http_request(f"{base}/v1/audio/transcriptions", method="POST", data=json.dumps({"audio_b64": wav_b64, "nbest_lm": False}).encode(), headers={"Content-Type": "application/json"})
                obj_no = json.loads(raw_no.decode())
                self.assertEqual((st_no, hdrs_no.get("x-shobdo-ear-lm"), obj_no["lm_rescored"], obj_no["text"]), (200, "none", False, "বিগ্যান ও প্রযুক্তির"))

            ear_bi = _make_fake_ear_onnx(bi_dir)
            with _srv_ctx(ShobdoBackend(ear=ear_bi), models_dir=bi_dir) as base:
                st_b, hdrs_b, raw_b = _http_request(f"{base}/v1/audio/transcriptions", method="POST", data=json.dumps({"audio_b64": wav_b64, "lm_weight": 0.30}).encode(), headers={"Content-Type": "application/json"})
                self.assertEqual((st_b, hdrs_b.get("x-shobdo-ear-lm"), json.loads(raw_b.decode())["lm_rescored"]), (200, "bigram", True))
                self.assertIsInstance(ear_bi.lm, CompactBigramLM)

            ear_exp = _make_fake_ear_onnx(kn3_dir, lm_path=kn3_dir / DEFAULT_LM_FILENAME)
            with _srv_ctx(ShobdoBackend(ear=ear_exp), models_dir=kn3_dir) as base:
                st_e, hdrs_e, _ = _http_request(f"{base}/v1/audio/transcriptions", method="POST", data=wav, headers={"Content-Type": "audio/wav"})
                self.assertEqual((st_e, hdrs_e.get("x-shobdo-ear-lm")), (200, "bigram"))
                self.assertIsInstance(ear_exp.lm, CompactBigramLM)

            ear_empty = _make_fake_ear_onnx(empty_dir)
            with _srv_ctx(ShobdoBackend(ear=ear_empty), models_dir=empty_dir) as base:
                st_m, hdrs_m, raw_m = _http_request(f"{base}/v1/audio/transcriptions", method="POST", data=wav, headers={"Content-Type": "audio/wav"})
                self.assertEqual((st_m, hdrs_m.get("x-shobdo-ear-lm"), json.loads(raw_m.decode())["lm_rescored"]), (200, "none", False))
                st_503, _, raw_503 = _http_request(f"{base}/v1/audio/transcriptions", method="POST", data=json.dumps({"audio_b64": wav_b64, "nbest_lm": True}).encode(), headers={"Content-Type": "application/json"})
                self.assertEqual(st_503, 503)
                self.assertIn("error", json.loads(raw_503.decode()))


class TestServerV2SenseActHeaders(unittest.TestCase):
    EXPECTED_4LOOP: dict[str, tuple[str, str]] = {"<g2p>": ("2", "50.0"), "<roman>": ("2", "50.0"), "<fix>": ("3", "25.0"), "<norm>": ("3", "25.0"), "<register>": ("3", "25.0"), "<en>": ("3", "25.0"), "<dialect>": ("4", "0.0"), "<bn>": ("4", "0.0"), "<mix>": ("4", "0.0"), "<punct>": ("4", "0.0")}

    def test_sense_act_headers_across_modes_telemetry_parity_and_stream(self) -> None:
        from shobdo.server import ShobdoBackend
        from shobdo.streaming_api import parse_sse_bytes

        per_mode = json.loads(CAUSAL_TELEMETRY_PATH.read_text(encoding="utf-8"))["experiments"]["act"]["pareto_summary"]["per_mode_optimal"]
        for mode, (rec_s, saved_s) in self.EXPECTED_4LOOP.items():
            self.assertEqual(int(rec_s), int(per_mode[mode]["optimal_exit_loop"]))
            self.assertAlmostEqual(float(saved_s), float(per_mode[mode]["encoder_flops_saved_pct"]), places=6)

        with _srv_ctx(ShobdoBackend(sense=_MinimalSenseStub())) as base:
            for mode, (exp_rec, exp_saved) in self.EXPECTED_4LOOP.items():
                st, hdrs, raw = _http_request(f"{base}/v1/sense", method="POST", data=json.dumps({"text": "ami banglay", "mode": mode}).encode(), headers={"Content-Type": "application/json"})
                self.assertEqual((st, hdrs.get("x-shobdo-enc-loops"), hdrs.get("x-shobdo-act-recommended-loop"), hdrs.get("x-shobdo-act-flops-saved-pct"), json.loads(raw.decode())), (200, "4", exp_rec, exp_saved, {"output": f"SENSE({mode}):ami banglay", "mode": mode}))
            for mode, (exp_rec, exp_saved) in (("<g2p>", ("2", "50.0")), ("<fix>", ("3", "25.0")), ("<dialect>", ("4", "0.0"))):
                st_s, hdrs_s, raw_s = _http_request(f"{base}/v1/sense/stream", method="POST", data=json.dumps({"text": "ami banglay gan gai", "mode": mode}).encode(), headers={"Content-Type": "application/json"})
                self.assertEqual((st_s, hdrs_s.get("x-shobdo-enc-loops"), hdrs_s.get("x-shobdo-act-recommended-loop"), hdrs_s.get("x-shobdo-act-flops-saved-pct")), (200, "4", exp_rec, exp_saved))
                self.assertTrue("text/event-stream" in hdrs_s.get("content-type", "") and any(e["event"] == "done" for e in parse_sse_bytes(raw_s)))

        if importlib.util.find_spec("numpy") is None:
            return

        sense4 = _make_fake_sense_onnx(enc_loops=4)
        with _srv_ctx(ShobdoBackend(sense=sense4)) as base4:
            for mode, (exp_rec, exp_saved) in (("<g2p>", ("2", "50.0")), ("<fix>", ("3", "25.0")), ("<dialect>", ("4", "0.0"))):
                st, hdrs, raw = _http_request(f"{base4}/v1/sense", method="POST", data=json.dumps({"text": "shobdo", "mode": mode}).encode(), headers={"Content-Type": "application/json"})
                self.assertEqual((st, hdrs.get("x-shobdo-enc-loops"), hdrs.get("x-shobdo-act-recommended-loop"), hdrs.get("x-shobdo-act-flops-saved-pct"), json.loads(raw.decode())), (200, "4", exp_rec, exp_saved, {"output": "শব্দ", "mode": mode}))
                self.assertTrue(sense4.last_telemetry is not None and sense4.last_telemetry["mode"] == mode)

        with _srv_ctx(ShobdoBackend(sense=_make_fake_sense_onnx(enc_loops=3))) as base3:
            st3, hdrs3, _ = _http_request(f"{base3}/v1/sense", method="POST", data=json.dumps({"text": "shobdo", "mode": "<g2p>"}).encode(), headers={"Content-Type": "application/json"})
            self.assertEqual((st3, hdrs3.get("x-shobdo-enc-loops"), hdrs3.get("x-shobdo-act-recommended-loop"), hdrs3.get("x-shobdo-act-flops-saved-pct")), (200, "3", "2", "33.3"))

        class _StaleSense:
            last_telemetry = {"mode": "<g2p>", "enc_loops": 4, "recommended_exit_loop": 2, "estimated_flops_saved_pct": 50.0}
            def run(self, text: str, mode: str = "<bn>", **kw) -> str: return text
        with _srv_ctx(ShobdoBackend(sense=_StaleSense())) as base_st:
            st_st, hdrs_st, _ = _http_request(f"{base_st}/v1/sense", method="POST", data=json.dumps({"text": "ami", "mode": "<dialect>"}).encode(), headers={"Content-Type": "application/json"})
            self.assertEqual((st_st, hdrs_st.get("x-shobdo-enc-loops"), hdrs_st.get("x-shobdo-act-recommended-loop"), hdrs_st.get("x-shobdo-act-flops-saved-pct")), (200, "4", "4", "0.0"))


class TestOpenApiZeroDriftAndHygiene(unittest.TestCase):
    def test_openapi_zero_drift_live_match_and_zero_em_dashes(self) -> None:
        from shobdo.server import ShobdoBackend

        proc = subprocess.run([sys.executable, "-m", "shobdo.openapi_spec", "--check"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        committed = json.loads(OPENAPI_DOC_PATH.read_text(encoding="utf-8"))
        with _srv_ctx(ShobdoBackend()) as base:
            st, _, raw = _http_request(f"{base}/v1/openapi.json")
            self.assertEqual((st, json.loads(raw.decode("utf-8"))), (200, committed))
        for rel in ("shobdo/server.py", "tests/test_server_v2_kn3_and_act.py"):
            self.assertNotIn("\u2014", (REPO_ROOT / rel).read_text(encoding="utf-8"), rel)


if __name__ == "__main__":
    unittest.main()
