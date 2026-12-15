"""Unit tests for Shobdo Ear opt-in N-best bigram LM rescoring (EXP-EAR-006) in the Python SDK and CLI."""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODELS_DIR = REPO_ROOT / "web" / "models"
LM_ARTIFACT_PATH = MODELS_DIR / "shobdo-ear-lm-v1.json"
KN3_LM_ARTIFACT_PATH = MODELS_DIR / "shobdo-ear-kn3-lm.json.gz"


def _probs_to_log_probs(rows: list[list[float]]) -> list[list[float]]:
    return [[math.log(max(p, 1e-12)) for p in row] for row in rows]


def _make_wav_bytes(sample_rate: int = 16000, n_samples: int = 5120) -> bytes:
    bio = io.BytesIO()
    samples = [int(10000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(n_samples)]
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_samples}h", *samples))
    return bio.getvalue()


class _FakeArr:
    """Minimal pure-Python 2D/3D array shim so transcribe() tests run even without numpy installed."""

    def __init__(self, data) -> None:
        self._data = data

    @property
    def shape(self) -> tuple[int, ...]:
        s: list[int] = []
        cur = self._data
        while isinstance(cur, list):
            s.append(len(cur))
            cur = cur[0] if cur else None
        return tuple(s)

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if key[0] is None:
                return _FakeArr([self._data])
            raise TypeError(f"Unsupported tuple index: {key!r}")
        if isinstance(key, slice):
            return _FakeArr(self._data[key])
        val = self._data[key]
        return _FakeArr(val) if isinstance(val, list) else val

    def tolist(self):
        return self._data


def _get_numpy_or_shim():
    try:
        import numpy as np

        return np
    except ImportError:
        pass

    def _zeros(shape, dtype=None):
        def _build(dims):
            return 0.0 if not dims else [_build(dims[1:]) for _ in range(dims[0])]

        return _FakeArr(_build(tuple(shape)))

    def _asarray(obj, dtype=None):
        if isinstance(obj, _FakeArr):
            return obj
        return _FakeArr([list(r) if isinstance(r, (list, tuple)) else r for r in obj])

    def _full(shape, fill_value, dtype=None):
        return _FakeArr([float(fill_value)] * int(shape[0]))

    def _broadcast_to(arr, shape):
        row = arr._data[0] if isinstance(arr._data[0], list) else arr._data
        return _FakeArr([list(row) for _ in range(int(shape[0]))])

    def _concatenate(seq, axis=0):
        merged = []
        for item in seq:
            merged.extend(item._data)
        return _FakeArr(merged)

    def _argmax(arr, axis=-1):
        rows = arr.tolist() if hasattr(arr, "tolist") else arr
        return _FakeArr([max(range(len(r)), key=lambda i: r[i]) for r in rows])

    return types.SimpleNamespace(
        float32="float32",
        zeros=_zeros,
        asarray=_asarray,
        full=_full,
        broadcast_to=_broadcast_to,
        concatenate=_concatenate,
        argmax=_argmax,
    )


def _make_fake_ort_module(log_probs_rows: list[list[float]], np_mod=None):
    class _FakeNode:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 1
            self.inter_op_num_threads = 1

    class _FakeInferenceSession:
        def __init__(self, path: str, opts: _FakeSessionOptions, providers: list[str]) -> None:
            self.path = path
            self.opts = opts
            self.providers = providers

        def get_inputs(self):
            return [_FakeNode("mel"), _FakeNode("cache_len")]

        def get_outputs(self):
            return [_FakeNode("log_probs"), _FakeNode("next_cache_len")]

        def run(self, _output_names, feed):
            arr_mod = np_mod if np_mod is not None else _get_numpy_or_shim()
            lp = arr_mod.asarray([log_probs_rows], dtype=arr_mod.float32)
            return [lp, feed["cache_len"]]

    return types.SimpleNamespace(
        SessionOptions=_FakeSessionOptions,
        InferenceSession=_FakeInferenceSession,
    )


class TestCommittedEarLMArtifact(unittest.TestCase):
    def test_committed_lm_v1_artifact_size_counts_and_finite_log_probs(self) -> None:
        from shobdo import CompactBigramLM

        self.assertTrue(LM_ARTIFACT_PATH.is_file(), f"Missing committed LM artifact: {LM_ARTIFACT_PATH}")
        raw = LM_ARTIFACT_PATH.read_bytes()
        self.assertLess(len(raw), 300_000, f"LM artifact must be <300 KB, got {len(raw):,} bytes")
        self.assertLess(len(raw) / 1024.0, 300.0)

        def _reject_non_finite(token: str) -> None:
            raise ValueError(f"Non-finite JSON constant in LM artifact: {token!r}")

        parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_non_finite)
        self.assertEqual(parsed.get("schema_version"), 1)

        lm = CompactBigramLM.load(LM_ARTIFACT_PATH)
        self.assertEqual(lm.vocab_size, 5501)
        self.assertEqual(lm.bigram_count, 2571)
        self.assertTrue(math.isfinite(lm.unk_logp))
        self.assertLess(lm.unk_logp, 0.0)
        self.assertTrue(math.isfinite(lm.discount))
        self.assertTrue(math.isfinite(lm.add_k))

        for word, lp in lm.unigrams.items():
            self.assertIsInstance(word, str)
            self.assertTrue(math.isfinite(lp), f"Non-finite unigram logp for {word!r}: {lp!r}")
            self.assertLessEqual(lp, 0.0, f"Positive unigram logp for {word!r}: {lp!r}")

        for prev, nxt_map in lm.bigrams.items():
            self.assertIsInstance(prev, str)
            for word, lp in nxt_map.items():
                self.assertIsInstance(word, str)
                self.assertTrue(math.isfinite(lp), f"Non-finite bigram logp for ({prev!r}, {word!r}): {lp!r}")
                self.assertLessEqual(lp, 0.0, f"Positive bigram logp for ({prev!r}, {word!r}): {lp!r}")

        for prev, bo in lm.backoff.items():
            self.assertIsInstance(prev, str)
            self.assertTrue(math.isfinite(bo), f"Non-finite backoff for {prev!r}: {bo!r}")
            self.assertLessEqual(bo, 0.0, f"Positive backoff for {prev!r}: {bo!r}")

        # Plausible Bengali phrases must decisively outscore corrupted ASR hypotheses
        self.assertGreater(lm.score("পর থেকে"), lm.score("পরর থেকে"))
        self.assertGreater(lm.score("প্রদান করা হয়"), lm.score("প্রদান করাহয়"))
        self.assertGreater(lm.score("উল্লেখ করা হয়েছে"), lm.score("উল্লেক করা হয়েছে"))


class TestEarONNXNBestRescoringContracts(unittest.TestCase):
    def _make_stub_ear(self, pieces: list[str], *, models_dir: Path | None = MODELS_DIR) -> object:
        from shobdo.ear import DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS, EarONNX

        ear = EarONNX.__new__(EarONNX)
        ear.model_path = (models_dir / "shobdo-ear-fc22-int8.onnx") if models_dir is not None else None  # type: ignore[assignment]
        ear.models_dir = models_dir  # type: ignore[assignment]
        ear.meta = {"pieces": pieces, "blank_id": 0, "beam_size_default": 8}
        ear.pieces = list(pieces)
        ear.blank_id = 0
        ear.beam_size_default = 8
        ear.nbest_lm = False
        ear.lm_path = None
        ear.lm_weight = DEFAULT_LM_WEIGHT
        ear.word_bonus = DEFAULT_WORD_BONUS
        ear._lm_cache = {}
        ear._lm = None
        ear._lm_default_path = None
        ear.last_result = None
        return ear

    def test_defaults_and_exports_preserve_backward_compatibility(self) -> None:
        import shobdo
        from shobdo import CompactBigramLM, EarONNX, resolve_ear_lm_path
        from shobdo.ear import DEFAULT_LM_FILENAME, DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS

        self.assertEqual(DEFAULT_LM_FILENAME, "shobdo-ear-lm-v1.json")
        self.assertAlmostEqual(DEFAULT_LM_WEIGHT, 0.10, places=6)
        self.assertAlmostEqual(DEFAULT_WORD_BONUS, 0.20, places=6)

        init_sig = inspect.signature(EarONNX.__init__)
        self.assertEqual(init_sig.parameters["threads"].default, 1)
        self.assertIs(init_sig.parameters["nbest_lm"].default, False)
        self.assertIsNone(init_sig.parameters["lm_path"].default)
        self.assertAlmostEqual(init_sig.parameters["lm_weight"].default, 0.10, places=6)
        self.assertAlmostEqual(init_sig.parameters["word_bonus"].default, 0.20, places=6)

        tr_sig = inspect.signature(EarONNX.transcribe)
        self.assertEqual(tr_sig.parameters["sample_rate"].default, 16000)
        self.assertIsNone(tr_sig.parameters["beam_size"].default)
        self.assertIsNone(tr_sig.parameters["nbest_lm"].default)
        self.assertIsNone(tr_sig.parameters["lm_path"].default)
        self.assertIsNone(tr_sig.parameters["lm_weight"].default)
        self.assertIsNone(tr_sig.parameters["word_bonus"].default)
        self.assertIs(tr_sig.parameters["return_details"].default, False)

        # Ensure all existing top-level SDK exports remain intact alongside new helpers
        for name in (
            "CompactBigramLM",
            "EarONNX",
            "ModelHub",
            "Phonology",
            "ReadONNX",
            "SenseONNX",
            "ShobdoPipeline",
            "VoiceONNX",
            "__model_schema_version__",
            "__version__",
            "resolve_ear_lm_path",
            "write_pcm16_wav",
        ):
            self.assertIn(name, shobdo.__all__)
            self.assertTrue(hasattr(shobdo, name))
        self.assertIsNotNone(CompactBigramLM)
        self.assertTrue(callable(resolve_ear_lm_path))

    def test_synthetic_logits_beam8_parity_and_nbest_lift_without_shallow_fusion(self) -> None:
        from shobdo import ear as ear_mod
        from shobdo_ear.frontend import ctc_prefix_beam_decode
        from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm, rescore_ctc_beam_hypotheses

        # Case 1: Ambiguous acoustic tie where pure Beam-8 outputs corrupted "পরর থেকে",
        # while EXP-EAR-006 N-best rescoring (lm_weight=0.10, word_bonus=0.20) with the real
        # committed web/models/shobdo-ear-lm-v1.json rescues "পর থেকে".
        pieces_1 = ["<blank>", "\u2581পর", "\u2581পরর", "\u2581থেকে"]
        lp_1 = _probs_to_log_probs([
            [0.02, 0.45, 0.51, 0.02],
            [0.997, 0.001, 0.001, 0.001],
            [0.02, 0.01, 0.01, 0.96],
        ])

        # Case 2: Word-split error where acoustic slightly favors fused "প্রদান করাহয়",
        # while real LM + word_bonus=0.20 rescues 3-word "প্রদান করা হয়".
        pieces_2 = ["<blank>", "\u2581প্রদান", "\u2581করা", "\u2581হয়", "\u2581করাহয়"]
        lp_2 = _probs_to_log_probs([
            [0.02, 0.95, 0.01, 0.01, 0.01],
            [0.997, 0.0008, 0.0008, 0.0007, 0.0007],
            [0.02, 0.01, 0.45, 0.01, 0.51],
            [0.997, 0.0008, 0.0008, 0.0007, 0.0007],
            [0.50, 0.01, 0.01, 0.47, 0.01],
        ])

        # Case 3: Bengali nukta NFC composition & split-tie baseline parity
        pieces_3 = ["<blank>", "\u2581আ", "ম", "\u2581ক"]
        lp_3 = _probs_to_log_probs([
            [1e-6, 0.45, 1e-6, 0.55 - 2e-6],
            [0.40, 0.40, 1e-6, 0.20 - 1e-6],
            [0.01, 1e-6, 0.99 - 2e-6, 1e-6],
        ])

        ear1 = self._make_stub_ear(pieces_1)
        ear2 = self._make_stub_ear(pieces_2)
        ear3 = self._make_stub_ear(pieces_3)

        # 1. With nbest_lm=False, must match pure ctc_prefix_beam_decode(..., beam_size=8) bit-for-bit
        #    and MUST NOT invoke rescore_ctc_beam_hypotheses or load any LM file.
        with mock.patch.object(ear_mod, "rescore_ctc_beam_hypotheses", wraps=rescore_ctc_beam_hypotheses) as spy_rescore:
            for ear_inst, lp, pcs in ((ear1, lp_1, pieces_1), (ear2, lp_2, pieces_2), (ear3, lp_3, pieces_3)):
                pure_expected = ctc_prefix_beam_decode(lp, pcs, beam_size=8, blank_id=0)
                got_plain = ear_inst.decode_log_probs(lp, beam_size=8, nbest_lm=False)
                got_det = ear_inst.decode_log_probs(lp, beam_size=8, nbest_lm=False, return_details=True)
                self.assertEqual(got_plain, pure_expected)
                self.assertEqual(got_det["text"], pure_expected)
                self.assertFalse(got_det["lm_rescored"])
                self.assertEqual(got_det["lm_weight"], 0.0)
                self.assertEqual(got_det["word_bonus"], 0.0)
                self.assertIsNone(got_det["lm_path"])
                self.assertIsNone(ear_inst.lm)
            self.assertEqual(spy_rescore.call_count, 0)

        self.assertEqual(ear1.decode_log_probs(lp_1, beam_size=8, nbest_lm=False), "পরর থেকে")
        self.assertEqual(ear2.decode_log_probs(lp_2, beam_size=8, nbest_lm=False), "প্রদান করাহয়")
        self.assertEqual(ear3.decode_log_probs(lp_3, beam_size=8, nbest_lm=False), "আম")

        # 2. With nbest_lm=True and explicit bigram lm_path, MUST call ctc_prefix_beam_with_lm(..., lm=None, return_nbest=True)
        #    (ZERO step-level shallow fusion!) followed by rescore_ctc_beam_hypotheses(..., lm, lm_weight=0.10, word_bonus=0.20).
        with (
            mock.patch.object(ear_mod, "ctc_prefix_beam_with_lm", wraps=ctc_prefix_beam_with_lm) as spy_beam,
            mock.patch.object(ear_mod, "rescore_ctc_beam_hypotheses", wraps=rescore_ctc_beam_hypotheses) as spy_rescore,
        ):
            out1 = ear1.decode_log_probs(lp_1, beam_size=8, nbest_lm=True, lm_path=LM_ARTIFACT_PATH)
            det1 = ear1.decode_log_probs(lp_1, beam_size=8, nbest_lm=True, lm_path=LM_ARTIFACT_PATH, return_details=True)
            out2 = ear2.decode_log_probs(lp_2, beam_size=8, nbest_lm=True, lm_path=LM_ARTIFACT_PATH)
            det2 = ear2.decode_log_probs(lp_2, beam_size=8, nbest_lm=True, lm_path=LM_ARTIFACT_PATH, return_details=True)

        self.assertEqual(out1, "পর থেকে")
        self.assertEqual(det1["text"], out1)
        self.assertTrue(det1["lm_rescored"])
        self.assertEqual(det1["lm_type"], "bigram")
        self.assertAlmostEqual(det1["lm_weight"], 0.10, places=6)
        self.assertAlmostEqual(det1["word_bonus"], 0.20, places=6)
        self.assertEqual(Path(det1["lm_path"]).resolve(), LM_ARTIFACT_PATH.resolve())
        self.assertGreaterEqual(len(det1["nbest"]), 2)
        self.assertEqual(ear1.last_result, det1)

        self.assertEqual(out2, "প্রদান করা হয়")
        self.assertEqual(det2["text"], out2)
        self.assertTrue(det2["lm_rescored"])
        self.assertEqual(det2["lm_type"], "bigram")
        self.assertAlmostEqual(det2["lm_weight"], 0.10, places=6)
        self.assertAlmostEqual(det2["word_bonus"], 0.20, places=6)

        # Verify every single call to ctc_prefix_beam_with_lm passed lm=None & return_nbest=True (never step-level fusion!)
        self.assertEqual(spy_beam.call_count, 4)
        for call in spy_beam.call_args_list:
            self.assertIsNone(call.kwargs.get("lm"), "Must NEVER pass lm into ctc_prefix_beam_with_lm (no step shallow fusion)")
            self.assertTrue(call.kwargs.get("return_nbest"), "Must extract N-best hypotheses via return_nbest=True")
            self.assertEqual(call.kwargs.get("lm_weight"), 0.0)
            self.assertEqual(call.kwargs.get("word_bonus"), 0.0)

        # Verify rescore_ctc_beam_hypotheses received calibrated (lm_weight=0.10, word_bonus=0.20)
        self.assertEqual(spy_rescore.call_count, 4)
        for call in spy_rescore.call_args_list:
            self.assertIsNotNone(call.args[1])
            self.assertAlmostEqual(call.kwargs["lm_weight"], 0.10, places=6)
            self.assertAlmostEqual(call.kwargs["word_bonus"], 0.20, places=6)

    def test_full_transcribe_pipeline_with_mock_ort_session_and_details(self) -> None:
        from shobdo import ear as ear_mod
        from shobdo.ear import EarONNX
        from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm, rescore_ctc_beam_hypotheses

        np_mod = _get_numpy_or_shim()
        pieces = ["<blank>", "\u2581পর", "\u2581পরর", "\u2581থেকে"]
        # 4 encoder frames (32 mel frames / 8 = 4 frames)
        synth_lp = _probs_to_log_probs([
            [0.02, 0.45, 0.51, 0.02],
            [0.997, 0.001, 0.001, 0.001],
            [0.02, 0.01, 0.01, 0.96],
            [0.997, 0.001, 0.001, 0.001],
        ])
        fake_ort = _make_fake_ort_module(synth_lp, np_mod=np_mod)
        wav = _make_wav_bytes(16000, 5120)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            model_file = tdir / "shobdo-ear-fc22-int8.onnx"
            model_file.write_bytes(b"fake-onnx")
            (tdir / "shobdo-ear-meta.json").write_text(
                json.dumps({"pieces": pieces, "blank_id": 0, "beam_size_default": 8, "chunk_mel_frames": 32}),
                encoding="utf-8",
            )
            shutil.copy2(LM_ARTIFACT_PATH, tdir / "shobdo-ear-lm-v1.json")

            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort, "numpy": np_mod}):
                eng = EarONNX(model_file, threads=1)

                # Pure Beam-8 default
                self.assertEqual(eng.transcribe(wav), "পরর থেকে")
                self.assertIs(eng.last_result["lm_rescored"], False)

                # Greedy path preserved
                self.assertEqual(eng.transcribe(wav, beam_size=1), "পরর থেকে")

                # Opt-in N-best LM rescoring lifts Bengali word accuracy without shallow fusion
                with (
                    mock.patch.object(ear_mod, "ctc_prefix_beam_with_lm", wraps=ctc_prefix_beam_with_lm) as spy_beam,
                    mock.patch.object(ear_mod, "rescore_ctc_beam_hypotheses", wraps=rescore_ctc_beam_hypotheses) as spy_rescore,
                ):
                    rescored_str = eng.transcribe(wav, nbest_lm=True)
                    rescored_det = eng.transcribe_with_details(wav, nbest_lm=True)

                self.assertEqual(rescored_str, "পর থেকে")
                self.assertEqual(rescored_det["text"], rescored_str)
                self.assertTrue(rescored_det["lm_rescored"])
                self.assertAlmostEqual(rescored_det["lm_weight"], 0.10, places=6)
                self.assertAlmostEqual(rescored_det["word_bonus"], 0.20, places=6)
                self.assertEqual(spy_beam.call_count, 2)
                self.assertTrue(
                    all(c.kwargs.get("lm") is None and c.kwargs.get("return_nbest") is True for c in spy_beam.call_args_list)
                )
                self.assertEqual(spy_rescore.call_count, 2)

                # Non-finite weight validation fails closed
                with self.assertRaises(ValueError):
                    eng.transcribe(wav, nbest_lm=True, lm_weight=float("nan"))
                with self.assertRaises(ValueError):
                    eng.transcribe(wav, nbest_lm=True, word_bonus=float("inf"))

    def test_auto_discovery_fail_closed_missing_file_and_single_load_caching(self) -> None:
        from shobdo.ear import CompactBigramLM, EarONNX, ModifiedKneserNeyLM, resolve_ear_lm_path

        # 1. Global repo auto-discovery prefers web/models/shobdo-ear-kn3-lm.json.gz when present,
        #    while prefer_kn3=False selects legacy shobdo-ear-lm-v1.json.
        discovered = resolve_ear_lm_path()
        if KN3_LM_ARTIFACT_PATH.is_file():
            self.assertEqual(discovered.resolve(), KN3_LM_ARTIFACT_PATH.resolve())
        else:
            self.assertEqual(discovered.resolve(), LM_ARTIFACT_PATH.resolve())
        self.assertEqual(resolve_ear_lm_path(prefer_kn3=False).resolve(), LM_ARTIFACT_PATH.resolve())

        # 2. Explicit models_dir auto-discovery prefers KN3 when both exist and falls back to bigram when only bigram exists
        with tempfile.TemporaryDirectory() as tmp:
            both_dir = Path(tmp) / "both_models"
            both_dir.mkdir()
            copied_both_bi = both_dir / "shobdo-ear-lm-v1.json"
            shutil.copy2(LM_ARTIFACT_PATH, copied_both_bi)
            mini_kn3 = ModifiedKneserNeyLM.from_texts(["পর থেকে আমাদের কাজ শুরু হবে"] * 3)
            mini_kn3_path = both_dir / "shobdo-ear-kn3-lm.json.gz"
            mini_kn3.save(mini_kn3_path)
            self.assertEqual(resolve_ear_lm_path(models_dir=both_dir).resolve(), mini_kn3_path.resolve())
            self.assertEqual(resolve_ear_lm_path(lm_path=both_dir).resolve(), mini_kn3_path.resolve())
            self.assertEqual(resolve_ear_lm_path(models_dir=both_dir, prefer_kn3=False).resolve(), copied_both_bi.resolve())

            populated = Path(tmp) / "populated"
            populated.mkdir()
            copied_lm = populated / "shobdo-ear-lm-v1.json"
            shutil.copy2(LM_ARTIFACT_PATH, copied_lm)
            self.assertEqual(resolve_ear_lm_path(models_dir=populated).resolve(), copied_lm.resolve())
            self.assertEqual(resolve_ear_lm_path(lm_path=populated).resolve(), copied_lm.resolve())

            # 3. Missing file in explicit models_dir fails closed with descriptive FileNotFoundError
            empty_dir = Path(tmp) / "empty_models"
            empty_dir.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "shobdo-ear-lm-v1.json"):
                resolve_ear_lm_path(models_dir=empty_dir)

            missing_explicit = Path(tmp) / "does_not_exist_lm.json"
            with self.assertRaisesRegex(FileNotFoundError, "does_not_exist_lm.json"):
                resolve_ear_lm_path(lm_path=missing_explicit)

            # Fail closed on EarONNX.__init__(..., nbest_lm=True) when LM is missing
            fake_model = empty_dir / "shobdo-ear-fc22-int8.onnx"
            fake_model.write_bytes(b"fake-onnx")
            fake_ort = _make_fake_ort_module([[0.0, -5.0]])
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                with self.assertRaisesRegex(FileNotFoundError, "shobdo-ear-lm-v1.json"):
                    EarONNX(fake_model, nbest_lm=True)

                # Constructing with nbest_lm=False succeeds cleanly, then opting in fails closed
                ear_missing = EarONNX(fake_model, nbest_lm=False)
                with self.assertRaisesRegex(FileNotFoundError, "shobdo-ear-lm-v1.json"):
                    ear_missing.decode_log_probs([[0.0, -5.0]], nbest_lm=True)

            # 4. Caching: CompactBigramLM.load is called ONCE across 5 repeated utterances
            pieces = ["<blank>", "\u2581পর", "\u2581পরর", "\u2581থেকে"]
            lp = _probs_to_log_probs([
                [0.02, 0.45, 0.51, 0.02],
                [0.997, 0.001, 0.001, 0.001],
                [0.02, 0.01, 0.01, 0.96],
            ])
            pop_model = populated / "shobdo-ear-fc22-int8.onnx"
            pop_model.write_bytes(b"fake-onnx")
            (populated / "shobdo-ear-meta.json").write_text(
                json.dumps({"pieces": pieces, "blank_id": 0, "beam_size_default": 8}),
                encoding="utf-8",
            )

            with (
                mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}),
                mock.patch.object(CompactBigramLM, "load", wraps=CompactBigramLM.load) as load_spy,
            ):
                # Eager load when nbest_lm=True at init
                eng_eager = EarONNX(pop_model, nbest_lm=True)
                self.assertEqual(load_spy.call_count, 1)
                self.assertIsNotNone(eng_eager.lm)
                for _ in range(5):
                    self.assertEqual(eng_eager.decode_log_probs(lp), "পর থেকে")
                self.assertEqual(load_spy.call_count, 1, "LM JSON must be cached with zero repeated disk loads")

                # Lazy load when nbest_lm=False at init, then opted-in per call
                eng_lazy = EarONNX(pop_model, nbest_lm=False)
                self.assertEqual(load_spy.call_count, 1)
                for _ in range(5):
                    self.assertEqual(eng_lazy.decode_log_probs(lp, nbest_lm=True), "পর থেকে")
                self.assertEqual(load_spy.call_count, 2, "Lazy opt-in must load LM exactly once and cache it")


class TestEarCliNBestArguments(unittest.TestCase):
    def test_cli_parsers_defaults_and_flag_wiring(self) -> None:
        from shobdo import cli

        # Standalone shobdo-ear defaults
        ea_def = cli._build_ear_parser().parse_args(["clip.wav"])
        self.assertEqual(ea_def.audio, Path("clip.wav"))
        self.assertEqual(ea_def.beam_size, 8)
        self.assertEqual(ea_def.threads, 1)
        self.assertFalse(ea_def.nbest_lm)
        self.assertIsNone(ea_def.lm_path)
        self.assertAlmostEqual(ea_def.lm_weight, 0.10, places=6)
        self.assertAlmostEqual(ea_def.word_bonus, 0.20, places=6)
        self.assertFalse(ea_def.json)

        # Unified `shobdo ear` defaults
        main_def = cli._build_main_parser().parse_args(["ear", "clip.wav"])
        self.assertEqual(main_def.cmd, "ear")
        self.assertFalse(main_def.nbest_lm)
        self.assertIsNone(main_def.lm_path)
        self.assertAlmostEqual(main_def.lm_weight, 0.10, places=6)
        self.assertAlmostEqual(main_def.word_bonus, 0.20, places=6)

        # Explicit overrides on both entrypoints
        explicit_argv = [
            "clip.wav",
            "--model",
            "custom/ear.onnx",
            "--beam-size",
            "6",
            "--threads",
            "2",
            "--nbest-lm",
            "--lm-path",
            "custom/lm.json",
            "--lm-weight",
            "0.15",
            "--word-bonus",
            "0.25",
            "--json",
        ]
        for parsed in (
            cli._build_ear_parser().parse_args(explicit_argv),
            cli._build_main_parser().parse_args(["ear", *explicit_argv]),
        ):
            self.assertEqual(parsed.model, Path("custom/ear.onnx"))
            self.assertEqual(parsed.beam_size, 6)
            self.assertEqual(parsed.threads, 2)
            self.assertTrue(parsed.nbest_lm)
            self.assertEqual(parsed.lm_path, Path("custom/lm.json"))
            self.assertAlmostEqual(parsed.lm_weight, 0.15, places=6)
            self.assertAlmostEqual(parsed.word_bonus, 0.25, places=6)
            self.assertTrue(parsed.json)

    def test_cli_execution_forwards_nbest_lm_options_and_json_output(self) -> None:
        from shobdo import cli

        captured: list[dict] = []

        class _StubEarONNX:
            def __init__(self, model_path, threads=1, nbest_lm=False, lm_path=None, lm_weight=0.10, word_bonus=0.20):
                captured.append({
                    "model_path": model_path,
                    "threads": threads,
                    "nbest_lm": nbest_lm,
                    "lm_path": lm_path,
                    "lm_weight": lm_weight,
                    "word_bonus": word_bonus,
                })
                self._nbest_lm = nbest_lm
                self._lm_weight = lm_weight
                self._word_bonus = word_bonus

            def transcribe(self, audio_bytes: bytes, beam_size: int = 8, return_details: bool = False):
                captured[-1]["audio_len"] = len(audio_bytes)
                captured[-1]["beam_size"] = beam_size
                captured[-1]["return_details"] = return_details
                if return_details:
                    return {
                        "text": "পর থেকে",
                        "beam_size": beam_size,
                        "lm_rescored": self._nbest_lm,
                        "lm_weight": self._lm_weight if self._nbest_lm else 0.0,
                        "word_bonus": self._word_bonus if self._nbest_lm else 0.0,
                        "lm_path": str(LM_ARTIFACT_PATH) if self._nbest_lm else None,
                        "nbest": [],
                    }
                return "পর থেকে"

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "sample.wav"
            wav_path.write_bytes(_make_wav_bytes(16000, 320))

            with mock.patch.object(cli, "EarONNX", _StubEarONNX):
                buf1 = io.StringIO()
                with contextlib.redirect_stdout(buf1):
                    cli.main_ear([str(wav_path), "--nbest-lm", "--lm-weight", "0.10", "--word-bonus", "0.20"])
                self.assertEqual(buf1.getvalue().strip(), "পর থেকে")
                self.assertTrue(captured[-1]["nbest_lm"])
                self.assertAlmostEqual(captured[-1]["lm_weight"], 0.10, places=6)
                self.assertAlmostEqual(captured[-1]["word_bonus"], 0.20, places=6)
                self.assertFalse(captured[-1]["return_details"])

                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    cli.main([
                        "ear",
                        str(wav_path),
                        "--nbest-lm",
                        "--lm-path",
                        str(LM_ARTIFACT_PATH),
                        "--lm-weight",
                        "0.12",
                        "--word-bonus",
                        "0.22",
                        "--json",
                    ])
                payload = json.loads(buf2.getvalue())
                self.assertEqual(payload["text"], "পর থেকে")
                self.assertTrue(payload["lm_rescored"])
                self.assertAlmostEqual(payload["lm_weight"], 0.12, places=6)
                self.assertAlmostEqual(payload["word_bonus"], 0.22, places=6)
                self.assertEqual(captured[-1]["lm_path"], LM_ARTIFACT_PATH)
                self.assertTrue(captured[-1]["return_details"])

    def test_zero_em_dashes_in_owned_files(self) -> None:
        for rel in ("shobdo/ear.py", "shobdo/cli.py", "shobdo/__init__.py", "tests/test_ear_nbest_sdk.py"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, f"Found forbidden em-dash in {rel}")


if __name__ == "__main__":
    unittest.main()
