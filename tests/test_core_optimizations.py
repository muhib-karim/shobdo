"""Tests for `shobdo._core` fast paths, strict JSON/ONNX helpers, and `shobdo.omni.ShobdoOmni`."""

from __future__ import annotations

import math
from pathlib import Path
import random
import tempfile
import unittest

import shobdo
from shobdo._core import (
    cosine_topk_fast,
    count_onnx_ops,
    fast_log_mel_40_centered,
    fast_log_mel_80,
    fast_resample_fir,
    hamming_topk_fast,
    pack_binary_matrix,
    sanitize_finite_json,
    validate_onnx_ops,
    write_strict_json,
)
from shobdo.omni import ALL_MODALITIES, ShobdoOmni, load_omni

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCoreAndOmni(unittest.TestCase):
    def test_sanitize_and_write_strict_json(self) -> None:
        with self.assertRaises(ValueError):
            sanitize_finite_json({"bad": float("nan")})
        with self.assertRaises(ValueError):
            sanitize_finite_json([float("inf")])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "strict.json"
            write_strict_json(out, {"ok": True, "vals": (1, 2.5), "path": Path("a/b")})
            self.assertIn('"vals": [\n    1,\n    2.5\n  ]', out.read_text(encoding="utf-8"))

    def test_onnx_op_counts_and_validation(self) -> None:
        stats = count_onnx_ops(["Conv", "Relu", "ConvInteger", "MatMulNBits", "Conv"])
        self.assertEqual(stats["total_nodes"], 5)
        self.assertEqual(stats["conv_integer_nodes"], 1)
        self.assertEqual(stats["matmul_nbits_nodes"], 1)
        ok_rep = validate_onnx_ops(["Conv", "Relu"], size_bytes=1024, max_bytes=2048)
        self.assertTrue(ok_rep["ok"])
        with self.assertRaises(ValueError):
            validate_onnx_ops(["ConvInteger"], size_bytes=100, raise_on_fail=True)

    def test_vectorized_dsp_and_search_parity_when_numpy_present(self) -> None:
        try:
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed in current python env")

        from shobdo_ear.frontend import extract_log_mel, resample_fir
        from shobdo_embed.model import cosine_similarity, hamming_similarity, pack_binary_embedding

        pcm = [math.sin(2.0 * math.pi * 240.0 * i / 24000.0) for i in range(4800)]
        r_fast = fast_resample_fir(pcm, 24000, 16000)
        self.assertIsNotNone(r_fast)
        self.assertEqual(len(r_fast), len(resample_fir(pcm, 24000, 16000)))

        pcm16 = [math.sin(2.0 * math.pi * 310.0 * i / 16000.0) for i in range(4000)]
        fast_res = fast_log_mel_80(pcm16)
        self.assertIsNotNone(fast_res)
        fast_m, fast_last = fast_res
        ref_m, ref_last = extract_log_mel(pcm16)
        self.assertAlmostEqual(fast_last, ref_last, places=10)
        self.assertEqual(fast_m.shape, (len(ref_m), 80))
        self.assertLess(float(abs(fast_m - ref_m).max()), 1e-8)

        m40 = fast_log_mel_40_centered(pcm16)
        self.assertIsNotNone(m40)
        self.assertEqual(m40.shape, (len(ref_m), 40))

        rng = random.Random(19)
        rows = [[rng.uniform(-1.0, 1.0) for _ in range(130)] for _ in range(12)]
        q = [rng.uniform(-1.0, 1.0) for _ in range(130)]
        q_bytes = pack_binary_embedding(q, dim=128)
        mat_bytes = pack_binary_matrix(rows, dim=128)
        sims_fast = hamming_topk_fast(q_bytes, mat_bytes, n_bits=128)
        for i, row in enumerate(rows):
            rb = pack_binary_embedding(row, dim=128)
            self.assertAlmostEqual(float(sims_fast[i]), hamming_similarity(q_bytes, rb, n_bits=128), places=10)

        cos_fast = cosine_topk_fast(q, rows, dim=64)
        for i, row in enumerate(rows):
            self.assertAlmostEqual(float(cos_fast[i]), cosine_similarity(q[:64], row[:64]), places=5)

    def test_omni_facade_exports_and_lazy_health(self) -> None:
        self.assertEqual(len(ALL_MODALITIES), 10)
        self.assertIs(shobdo.ShobdoOmni, ShobdoOmni)
        self.assertIs(shobdo.load_omni, load_omni)
        omni = load_omni(REPO_ROOT / "web" / "models")
        h = omni.health()
        self.assertEqual(h["modality_count"], 10)
        self.assertEqual(h["loaded"], [])
        self.assertEqual(omni.norm("বাংলাদেশ"), "বাংলাদেশ")
        self.assertIn("p", omni.phonemize("পানি")["symbols"])
        g_res = omni.guard("আমার বিকাশ পিন 1234")
        self.assertIsInstance(g_res, dict)
        self.assertIn("safety_label", g_res)
        self.assertIn("pii_detected", g_res)


if __name__ == "__main__":
    unittest.main()
