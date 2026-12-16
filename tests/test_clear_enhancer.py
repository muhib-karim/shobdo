"""Unit & contract tests for Modality #8: Shobdo Clear v1.0 (shobdo_clear + EXP-CLEAR-001)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestShobdoClearV1(unittest.TestCase):
    def test_lazy_imports_and_config_contracts(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, shobdo_clear; "
                    "from shobdo_clear import ClearConfig, ClearONNX; "
                    "assert 'torch' not in sys.modules and 'onnxruntime' not in sys.modules; "
                    "cfg = ClearConfig(); "
                    "assert cfg.n_bins == 161 and cfg.frame_ms == 10.0 and cfg.cache_dim > 0"
                ),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

    def test_fallback_runtime_and_sisdr(self) -> None:
        from shobdo_clear.config import ClearConfig, compute_si_sdr_db
        from shobdo_clear.runtime import ClearONNX

        rt = ClearONNX(fallback_mode=True, config=ClearConfig())
        self.assertTrue(rt.fallback_mode)
        clean = [0.5 * math.sin(2.0 * math.pi * 240.0 * i / 16000.0) for i in range(3200)]
        out = rt.enhance_pcm(clean, sample_rate=16000)
        self.assertEqual(len(out), len(clean))
        self.assertGreater(compute_si_sdr_db(clean, out), 15.0)
        chunks = list(rt.enhance_stream([clean[:1600], clean[1600:]], sample_rate=16000))
        self.assertTrue(all(len(c) > 0 for c in chunks))

    def test_export_validators_and_optional_live_onnx(self) -> None:
        from shobdo_clear.config import ClearConfig, MAX_CLEAR_ONNX_BYTES, estimate_clear_int8_bytes, estimate_clear_param_count
        from shobdo_clear.onnx_export import build_clear_meta_dict, validate_clear_export_ops

        cfg = ClearConfig()
        est_b = estimate_clear_int8_bytes(cfg)
        self.assertLess(est_b, MAX_CLEAR_ONNX_BYTES)
        ok = validate_clear_export_ops(["MatMulInteger", "DynamicQuantizeLinear", "Conv"], size_bytes=est_b)
        self.assertTrue(ok["ok"])
        with self.assertRaises(ValueError):
            validate_clear_export_ops(["ConvInteger", "MatMulInteger"], size_bytes=est_b)
        with self.assertRaises(ValueError):
            validate_clear_export_ops(["MatMulNBits"], size_bytes=est_b)
        with self.assertRaises(ValueError):
            validate_clear_export_ops(["MatMulInteger"], size_bytes=MAX_CLEAR_ONNX_BYTES)
        meta = build_clear_meta_dict(
            cfg,
            onnx_file="shobdo-clear-v1-int8.onnx",
            size_bytes=est_b,
            streaming_parity_max_err=1e-6,
            params=estimate_clear_param_count(cfg),
        )
        json.dumps(meta, allow_nan=False)

        if all(importlib.util.find_spec(m) is not None for m in ("torch", "onnx", "onnxruntime", "numpy")):
            from shobdo_clear.model import build_clear_model, count_parameters
            from shobdo_clear.onnx_export import export_clear_onnx
            from shobdo_clear.runtime import ClearONNX

            model = build_clear_model(cfg)
            self.assertEqual(count_parameters(model), estimate_clear_param_count(cfg))
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                res = export_clear_onnx(model, out_dir / "shobdo-clear-v1-int8.onnx")
                self.assertEqual(res["conv_integer_nodes"], 0)
                self.assertEqual(res["matmul_nbits_nodes"], 0)
                self.assertLess(res["size_bytes"], MAX_CLEAR_ONNX_BYTES)
                self.assertLessEqual(res["parity_max_err"], 1e-4)
                rt = ClearONNX(out_dir, threads=1, fallback_mode=False)
                self.assertFalse(rt.fallback_mode)
                y = rt.enhance_pcm([0.2 * math.sin(0.1 * i) for i in range(1600)], sample_rate=16000)
                self.assertEqual(len(y), 1600)

    def test_autoresearch_clear_dry_run_and_provenance(self) -> None:
        from scripts.autoresearch_clear_v1 import verify_clear_provenance

        prov = verify_clear_provenance()
        self.assertTrue(prov["verified"])
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "clear_dry"
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_clear_v1.py"), "--dry-run", "--out-dir", str(out_dir)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertLess(time.perf_counter() - t0, 5.0)
            payload = json.loads((out_dir / "clear_v1.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["leakage_violations"], 0)
            self.assertTrue(payload["clear_v1_gates"]["all_passed"])
            with tarfile.open(out_dir / "clear_v1_bundle.tar.gz", "r:gz") as tf:
                names = set(tf.getnames())
                self.assertIn("clear_v1.json", names)
                self.assertIn("shobdo-clear-meta.json", names)


if __name__ == "__main__":
    unittest.main()
