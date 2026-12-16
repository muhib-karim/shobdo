"""Unit tests for Shobdo Ear opt-in N-best bigram LM rescoring (EXP-EAR-006) in the Python SDK and CLI."""
from __future__ import annotations

import contextlib
import inspect
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import EM_DASH, MODELS_DIR, REPO_ROOT, make_wav_bytes as _make_wav_bytes, probs_to_logp as _probs_to_log_probs, strict_json_loads

LM_ARTIFACT_PATH, KN3_LM_ARTIFACT_PATH = MODELS_DIR / "shobdo-ear-lm-v1.json", MODELS_DIR / "shobdo-ear-kn3-lm.json.gz"


def _get_numpy_or_shim():
    try:
        import numpy as np; return np
    except ImportError:
        pass
    class _FakeArr:
        def __init__(self, d): self._data = d
        @property
        def shape(self):
            s, cur = [], self._data
            while isinstance(cur, list): s.append(len(cur)); cur = cur[0] if cur else None
            return tuple(s)
        def __len__(self): return len(self._data)
        def __getitem__(self, k):
            if isinstance(k, tuple):
                if k[0] is None: return _FakeArr([self._data])
                raise TypeError(f"Unsupported tuple index: {k!r}")
            return _FakeArr(self._data[k]) if isinstance(k, slice) else (_FakeArr(self._data[k]) if isinstance(self._data[k], list) else self._data[k])
        def tolist(self): return self._data
    _z = lambda d: 0.0 if not d else [_z(d[1:]) for _ in range(d[0])]
    return types.SimpleNamespace(
        float32="float32", zeros=lambda sh, dtype=None: _FakeArr(_z(tuple(sh))),
        asarray=lambda obj, dtype=None: obj if isinstance(obj, _FakeArr) else _FakeArr([list(r) if isinstance(r, (list, tuple)) else r for r in obj]),
        full=lambda sh, fill, dtype=None: _FakeArr([float(fill)] * int(sh[0])),
        broadcast_to=lambda arr, sh: _FakeArr([list(arr._data[0] if isinstance(arr._data[0], list) else arr._data) for _ in range(int(sh[0]))]),
        concatenate=lambda seq, axis=0: _FakeArr([row for it in seq for row in it._data]),
        argmax=lambda arr, axis=-1: _FakeArr([max(range(len(r)), key=lambda i: r[i]) for r in (arr.tolist() if hasattr(arr, "tolist") else arr)]),
    )


def _make_fake_ort_module(log_probs_rows: list[list[float]], np_mod=None):
    ns = types.SimpleNamespace
    class _Opt:
        def __init__(self): self.intra_op_num_threads = self.inter_op_num_threads = 1
    class _Sess:
        def __init__(self, path, opts, providers): self.path, self.opts, self.providers = path, opts, providers
        def get_inputs(self): return [ns(name="mel"), ns(name="cache_len")]
        def get_outputs(self): return [ns(name="log_probs"), ns(name="next_cache_len")]
        def run(self, _out, feed): m = np_mod if np_mod is not None else _get_numpy_or_shim(); return [m.asarray([log_probs_rows], dtype=m.float32), feed["cache_len"]]
    return ns(SessionOptions=_Opt, InferenceSession=_Sess)


class TestCommittedEarLMArtifact(unittest.TestCase):
    def test_committed_lm_v1_artifact_size_counts_and_finite_log_probs(self) -> None:
        from shobdo import CompactBigramLM

        self.assertTrue(LM_ARTIFACT_PATH.is_file())
        raw = LM_ARTIFACT_PATH.read_bytes()
        self.assertTrue(len(raw) < 300_000 and len(raw) / 1024.0 < 300.0 and strict_json_loads(raw.decode("utf-8")).get("schema_version") == 1)
        lm = CompactBigramLM.load(LM_ARTIFACT_PATH)
        self.assertTrue((lm.vocab_size, lm.bigram_count) == (5501, 2571) and math.isfinite(lm.unk_logp) and lm.unk_logp < 0.0 and math.isfinite(lm.discount) and math.isfinite(lm.add_k))
        self.assertTrue(all(isinstance(w, str) and math.isfinite(lp) and lp <= 0.0 for w, lp in lm.unigrams.items()))
        self.assertTrue(all(isinstance(prev, str) and isinstance(w, str) and math.isfinite(lp) and lp <= 0.0 for prev, nm in lm.bigrams.items() for w, lp in nm.items()))
        self.assertTrue(all(isinstance(prev, str) and math.isfinite(bo) and bo <= 0.0 for prev, bo in lm.backoff.items()))
        for good, bad in (("পর থেকে", "পরর থেকে"), ("প্রদান করা হয়", "প্রদান করাহয়"), ("উল্লেখ করা হয়েছে", "উল্লেক করা হয়েছে")):
            self.assertGreater(lm.score(good), lm.score(bad))


class TestEarONNXNBestRescoringContracts(unittest.TestCase):
    def _make_stub_ear(self, pieces: list[str], *, models_dir: Path | None = MODELS_DIR) -> object:
        from shobdo.ear import DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS, EarONNX
        ear = EarONNX.__new__(EarONNX)
        ear.model_path, ear.models_dir = ((models_dir / "shobdo-ear-fc22-int8.onnx") if models_dir else None), models_dir  # type: ignore[assignment]
        ear.meta, ear.pieces, ear.blank_id, ear.beam_size_default = {"pieces": pieces, "blank_id": 0, "beam_size_default": 8}, list(pieces), 0, 8
        ear.nbest_lm, ear.lm_path, ear.lm_weight, ear.word_bonus = False, None, DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS
        ear._lm_cache, ear._lm, ear._lm_default_path, ear.last_result = {}, None, None, None
        return ear

    def test_defaults_and_exports_preserve_backward_compatibility(self) -> None:
        import shobdo
        from shobdo import CompactBigramLM, EarONNX, resolve_ear_lm_path
        from shobdo.ear import DEFAULT_LM_FILENAME, DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS

        self.assertEqual(DEFAULT_LM_FILENAME, "shobdo-ear-lm-v1.json")
        self.assertAlmostEqual(DEFAULT_LM_WEIGHT, 0.10, places=6); self.assertAlmostEqual(DEFAULT_WORD_BONUS, 0.20, places=6)
        init_p, tr_p = inspect.signature(EarONNX.__init__).parameters, inspect.signature(EarONNX.transcribe).parameters
        self.assertEqual((init_p["threads"].default, init_p["nbest_lm"].default, init_p["lm_path"].default), (1, False, None))
        self.assertAlmostEqual(init_p["lm_weight"].default, 0.10, places=6); self.assertAlmostEqual(init_p["word_bonus"].default, 0.20, places=6)
        self.assertEqual((tr_p["sample_rate"].default, tr_p["beam_size"].default, tr_p["nbest_lm"].default, tr_p["lm_path"].default, tr_p["lm_weight"].default, tr_p["word_bonus"].default, tr_p["return_details"].default), (16000, None, None, None, None, None, False))
        for name in ("CompactBigramLM", "EarONNX", "ModelHub", "Phonology", "ReadONNX", "SenseONNX", "ShobdoPipeline", "VoiceONNX", "__model_schema_version__", "__version__", "resolve_ear_lm_path", "write_pcm16_wav"):
            self.assertTrue(name in shobdo.__all__ and hasattr(shobdo, name))
        self.assertTrue(CompactBigramLM is not None and callable(resolve_ear_lm_path))

    def test_synthetic_logits_beam8_parity_and_nbest_lift_without_shallow_fusion(self) -> None:
        from shobdo import ear as ear_mod
        from shobdo_ear.frontend import ctc_prefix_beam_decode
        from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm, rescore_ctc_beam_hypotheses

        p1, lp1 = ["<blank>", "\u2581পর", "\u2581পরর", "\u2581থেকে"], _probs_to_log_probs([[0.02, 0.45, 0.51, 0.02], [0.997, 0.001, 0.001, 0.001], [0.02, 0.01, 0.01, 0.96]])
        p2, lp2 = ["<blank>", "\u2581প্রদান", "\u2581করা", "\u2581হয়", "\u2581করাহয়"], _probs_to_log_probs([[0.02, 0.95, 0.01, 0.01, 0.01], [0.997, 0.0008, 0.0008, 0.0007, 0.0007], [0.02, 0.01, 0.45, 0.01, 0.51], [0.997, 0.0008, 0.0008, 0.0007, 0.0007], [0.50, 0.01, 0.01, 0.47, 0.01]])
        p3, lp3 = ["<blank>", "\u2581আ", "ম", "\u2581ক"], _probs_to_log_probs([[1e-6, 0.45, 1e-6, 0.55 - 2e-6], [0.40, 0.40, 1e-6, 0.20 - 1e-6], [0.01, 1e-6, 0.99 - 2e-6, 1e-6]])
        ear1, ear2, ear3 = self._make_stub_ear(p1), self._make_stub_ear(p2), self._make_stub_ear(p3)

        with mock.patch.object(ear_mod, "rescore_ctc_beam_hypotheses", wraps=rescore_ctc_beam_hypotheses) as spy_r:
            for ear_i, lp, pcs, exp in ((ear1, lp1, p1, "পরর থেকে"), (ear2, lp2, p2, "প্রদান করাহয়"), (ear3, lp3, p3, "আম")):
                pure, det = ctc_prefix_beam_decode(lp, pcs, beam_size=8, blank_id=0), ear_i.decode_log_probs(lp, beam_size=8, nbest_lm=False, return_details=True)
                self.assertEqual((ear_i.decode_log_probs(lp, beam_size=8, nbest_lm=False), det["text"], det["lm_rescored"], det["lm_weight"], det["word_bonus"], det["lm_path"], ear_i.lm, pure), (pure, pure, False, 0.0, 0.0, None, None, exp))
            self.assertEqual(spy_r.call_count, 0)

        with mock.patch.object(ear_mod, "ctc_prefix_beam_with_lm", wraps=ctc_prefix_beam_with_lm) as spy_b, mock.patch.object(ear_mod, "rescore_ctc_beam_hypotheses", wraps=rescore_ctc_beam_hypotheses) as spy_r:
            out1, det1 = ear1.decode_log_probs(lp1, beam_size=8, nbest_lm=True, lm_path=LM_ARTIFACT_PATH), ear1.decode_log_probs(lp1, beam_size=8, nbest_lm=True, lm_path=LM_ARTIFACT_PATH, return_details=True)
            out2, det2 = ear2.decode_log_probs(lp2, beam_size=8, nbest_lm=True, lm_path=LM_ARTIFACT_PATH), ear2.decode_log_probs(lp2, beam_size=8, nbest_lm=True, lm_path=LM_ARTIFACT_PATH, return_details=True)
        for out, det, exp in ((out1, det1, "পর থেকে"), (out2, det2, "প্রদান করা হয়")):
            self.assertEqual((out, det["text"], det["lm_rescored"], det["lm_type"]), (exp, exp, True, "bigram"))
            self.assertAlmostEqual(det["lm_weight"], 0.10, places=6); self.assertAlmostEqual(det["word_bonus"], 0.20, places=6)
        self.assertTrue((Path(det1["lm_path"]).resolve(), ear1.last_result) == (LM_ARTIFACT_PATH.resolve(), det1) and len(det1["nbest"]) >= 2 and (spy_b.call_count, spy_r.call_count) == (4, 4))
        for call in spy_b.call_args_list:
            self.assertTrue(call.kwargs.get("lm") is None and call.kwargs.get("return_nbest") is True and call.kwargs.get("lm_weight") == 0.0 and call.kwargs.get("word_bonus") == 0.0)
        for call in spy_r.call_args_list:
            self.assertIsNotNone(call.args[1]); self.assertAlmostEqual(call.kwargs["lm_weight"], 0.10, places=6); self.assertAlmostEqual(call.kwargs["word_bonus"], 0.20, places=6)

    def test_full_transcribe_pipeline_with_mock_ort_session_and_details(self) -> None:
        from shobdo import ear as ear_mod
        from shobdo.ear import EarONNX
        from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm, rescore_ctc_beam_hypotheses

        np_mod = _get_numpy_or_shim()
        pieces = ["<blank>", "\u2581পর", "\u2581পরর", "\u2581থেকে"]
        synth_lp = _probs_to_log_probs([[0.02, 0.45, 0.51, 0.02], [0.997, 0.001, 0.001, 0.001], [0.02, 0.01, 0.01, 0.96], [0.997, 0.001, 0.001, 0.001]])
        fake_ort, wav = _make_fake_ort_module(synth_lp, np_mod=np_mod), _make_wav_bytes(16000, 5120, amplitude=9000)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp); model_file = tdir / "shobdo-ear-fc22-int8.onnx"; model_file.write_bytes(b"fake-onnx")
            (tdir / "shobdo-ear-meta.json").write_text(json.dumps({"pieces": pieces, "blank_id": 0, "beam_size_default": 8, "chunk_mel_frames": 32}), encoding="utf-8")
            shutil.copy2(LM_ARTIFACT_PATH, tdir / "shobdo-ear-lm-v1.json")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort, "numpy": np_mod}):
                eng = EarONNX(model_file, threads=1)
                self.assertEqual((eng.transcribe(wav), eng.last_result["lm_rescored"], eng.transcribe(wav, beam_size=1)), ("পরর থেকে", False, "পরর থেকে"))
                with mock.patch.object(ear_mod, "ctc_prefix_beam_with_lm", wraps=ctc_prefix_beam_with_lm) as spy_b, mock.patch.object(ear_mod, "rescore_ctc_beam_hypotheses", wraps=rescore_ctc_beam_hypotheses) as spy_r:
                    r_str, r_det = eng.transcribe(wav, nbest_lm=True), eng.transcribe_with_details(wav, nbest_lm=True)
                self.assertEqual((r_str, r_det["text"], r_det["lm_rescored"], spy_b.call_count, spy_r.call_count), ("পর থেকে", "পর থেকে", True, 2, 2))
                self.assertAlmostEqual(r_det["lm_weight"], 0.10, places=6); self.assertAlmostEqual(r_det["word_bonus"], 0.20, places=6)
                self.assertTrue(all(c.kwargs.get("lm") is None and c.kwargs.get("return_nbest") is True for c in spy_b.call_args_list))
                for kw in ({"lm_weight": float("nan")}, {"word_bonus": float("inf")}):
                    with self.assertRaises(ValueError): eng.transcribe(wav, nbest_lm=True, **kw)

    def test_auto_discovery_fail_closed_missing_file_and_single_load_caching(self) -> None:
        from shobdo.ear import CompactBigramLM, EarONNX, ModifiedKneserNeyLM, resolve_ear_lm_path

        self.assertEqual(resolve_ear_lm_path().resolve(), (KN3_LM_ARTIFACT_PATH if KN3_LM_ARTIFACT_PATH.is_file() else LM_ARTIFACT_PATH).resolve())
        self.assertEqual(resolve_ear_lm_path(prefer_kn3=False).resolve(), LM_ARTIFACT_PATH.resolve())
        with tempfile.TemporaryDirectory() as tmp:
            both_dir, populated, empty_dir = Path(tmp) / "both", Path(tmp) / "pop", Path(tmp) / "empty"
            for d in (both_dir, populated, empty_dir): d.mkdir()
            copied_bi = both_dir / "shobdo-ear-lm-v1.json"; shutil.copy2(LM_ARTIFACT_PATH, copied_bi)
            mini_kn3_path = both_dir / "shobdo-ear-kn3-lm.json.gz"; ModifiedKneserNeyLM.from_texts(["পর থেকে আমাদের কাজ শুরু হবে"] * 3).save(mini_kn3_path)
            self.assertEqual((resolve_ear_lm_path(models_dir=both_dir).resolve(), resolve_ear_lm_path(lm_path=both_dir).resolve(), resolve_ear_lm_path(models_dir=both_dir, prefer_kn3=False).resolve()), (mini_kn3_path.resolve(), mini_kn3_path.resolve(), copied_bi.resolve()))
            copied_lm = populated / "shobdo-ear-lm-v1.json"; shutil.copy2(LM_ARTIFACT_PATH, copied_lm)
            self.assertEqual((resolve_ear_lm_path(models_dir=populated).resolve(), resolve_ear_lm_path(lm_path=populated).resolve()), (copied_lm.resolve(), copied_lm.resolve()))
            with self.assertRaisesRegex(FileNotFoundError, "shobdo-ear-lm-v1.json"): resolve_ear_lm_path(models_dir=empty_dir)
            with self.assertRaisesRegex(FileNotFoundError, "does_not_exist_lm.json"): resolve_ear_lm_path(lm_path=Path(tmp) / "does_not_exist_lm.json")

            fake_model, fake_ort = empty_dir / "shobdo-ear-fc22-int8.onnx", _make_fake_ort_module([[0.0, -5.0]])
            fake_model.write_bytes(b"fake-onnx")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                with self.assertRaisesRegex(FileNotFoundError, "shobdo-ear-lm-v1.json"): EarONNX(fake_model, nbest_lm=True)
                ear_missing = EarONNX(fake_model, nbest_lm=False)
                with self.assertRaisesRegex(FileNotFoundError, "shobdo-ear-lm-v1.json"): ear_missing.decode_log_probs([[0.0, -5.0]], nbest_lm=True)

            pieces = ["<blank>", "\u2581পর", "\u2581পরর", "\u2581থেকে"]
            lp = _probs_to_log_probs([[0.02, 0.45, 0.51, 0.02], [0.997, 0.001, 0.001, 0.001], [0.02, 0.01, 0.01, 0.96]])
            pop_model = populated / "shobdo-ear-fc22-int8.onnx"; pop_model.write_bytes(b"fake-onnx")
            (populated / "shobdo-ear-meta.json").write_text(json.dumps({"pieces": pieces, "blank_id": 0, "beam_size_default": 8}), encoding="utf-8")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), mock.patch.object(CompactBigramLM, "load", wraps=CompactBigramLM.load) as load_spy:
                eng_eager = EarONNX(pop_model, nbest_lm=True)
                self.assertTrue(load_spy.call_count == 1 and eng_eager.lm is not None and all(eng_eager.decode_log_probs(lp) == "পর থেকে" for _ in range(5)) and load_spy.call_count == 1)
                eng_lazy = EarONNX(pop_model, nbest_lm=False)
                self.assertTrue(load_spy.call_count == 1 and all(eng_lazy.decode_log_probs(lp, nbest_lm=True) == "পর থেকে" for _ in range(5)) and load_spy.call_count == 2)


class TestEarCliNBestArguments(unittest.TestCase):
    def test_cli_parsers_defaults_and_flag_wiring(self) -> None:
        from shobdo import cli

        ea_def, main_def = cli._build_ear_parser().parse_args(["clip.wav"]), cli._build_main_parser().parse_args(["ear", "clip.wav"])
        self.assertEqual((ea_def.audio, ea_def.beam_size, ea_def.threads, ea_def.nbest_lm, ea_def.lm_path, ea_def.json, main_def.cmd, main_def.nbest_lm, main_def.lm_path), (Path("clip.wav"), 8, 1, False, None, False, "ear", False, None))
        for p in (ea_def, main_def): self.assertAlmostEqual(p.lm_weight, 0.10, places=6); self.assertAlmostEqual(p.word_bonus, 0.20, places=6)
        argv = ["clip.wav", "--model", "custom/ear.onnx", "--beam-size", "6", "--threads", "2", "--nbest-lm", "--lm-path", "custom/lm.json", "--lm-weight", "0.15", "--word-bonus", "0.25", "--json"]
        for parsed in (cli._build_ear_parser().parse_args(argv), cli._build_main_parser().parse_args(["ear", *argv])):
            self.assertEqual((parsed.model, parsed.beam_size, parsed.threads, parsed.nbest_lm, parsed.lm_path, parsed.json), (Path("custom/ear.onnx"), 6, 2, True, Path("custom/lm.json"), True))
            self.assertAlmostEqual(parsed.lm_weight, 0.15, places=6); self.assertAlmostEqual(parsed.word_bonus, 0.25, places=6)

    def test_cli_execution_forwards_nbest_lm_options_and_json_output(self) -> None:
        from shobdo import cli

        captured: list[dict] = []
        class _StubEarONNX:
            def __init__(self, model_path, threads=1, nbest_lm=False, lm_path=None, lm_weight=0.10, word_bonus=0.20):
                captured.append({"model_path": model_path, "threads": threads, "nbest_lm": nbest_lm, "lm_path": lm_path, "lm_weight": lm_weight, "word_bonus": word_bonus})
                self._nbest_lm, self._lm_weight, self._word_bonus = nbest_lm, lm_weight, word_bonus
            def transcribe(self, audio_bytes: bytes, beam_size: int = 8, return_details: bool = False):
                captured[-1].update({"audio_len": len(audio_bytes), "beam_size": beam_size, "return_details": return_details})
                return {"text": "পর থেকে", "beam_size": beam_size, "lm_rescored": self._nbest_lm, "lm_weight": self._lm_weight if self._nbest_lm else 0.0, "word_bonus": self._word_bonus if self._nbest_lm else 0.0, "lm_path": str(LM_ARTIFACT_PATH) if self._nbest_lm else None, "nbest": []} if return_details else "পর থেকে"

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "sample.wav"; wav_path.write_bytes(_make_wav_bytes(16000, 320, amplitude=9000))
            with mock.patch.object(cli, "EarONNX", _StubEarONNX):
                b1, b2 = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(b1): cli.main_ear([str(wav_path), "--nbest-lm", "--lm-weight", "0.10", "--word-bonus", "0.20"])
                self.assertEqual((b1.getvalue().strip(), captured[-1]["nbest_lm"], captured[-1]["return_details"]), ("পর থেকে", True, False))
                self.assertAlmostEqual(captured[-1]["lm_weight"], 0.10, places=6); self.assertAlmostEqual(captured[-1]["word_bonus"], 0.20, places=6)
                with contextlib.redirect_stdout(b2): cli.main(["ear", str(wav_path), "--nbest-lm", "--lm-path", str(LM_ARTIFACT_PATH), "--lm-weight", "0.12", "--word-bonus", "0.22", "--json"])
                pl = json.loads(b2.getvalue())
                self.assertEqual((pl["text"], pl["lm_rescored"], captured[-1]["lm_path"], captured[-1]["return_details"]), ("পর থেকে", True, LM_ARTIFACT_PATH, True))
                self.assertAlmostEqual(pl["lm_weight"], 0.12, places=6); self.assertAlmostEqual(pl["word_bonus"], 0.22, places=6)

    def test_zero_em_dashes_in_owned_files(self) -> None:
        for rel in ("shobdo/ear.py", "shobdo/cli.py", "shobdo/__init__.py", "tests/test_ear_nbest_sdk.py"):
            self.assertNotIn(EM_DASH, (REPO_ROOT / rel).read_text(encoding="utf-8"), rel)


if __name__ == "__main__":
    unittest.main()
