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

from tests._helpers import REPO_ROOT


class TestShobdoClearV1(unittest.TestCase):
    def test_lazy_imports_and_config_contracts(self) -> None:
        code = "import sys, shobdo_clear; from shobdo_clear import ClearConfig, ClearONNX; assert 'torch' not in sys.modules and 'onnxruntime' not in sys.modules; cfg = ClearConfig(); assert cfg.n_bins == 161 and cfg.frame_ms == 10.0 and cfg.cache_dim > 0"
        proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_fallback_runtime_and_sisdr(self) -> None:
        from shobdo_clear.config import ClearConfig, compute_si_sdr_db
        from shobdo_clear.runtime import ClearONNX
        rt = ClearONNX(fallback_mode=True, config=ClearConfig())
        clean = [0.5 * math.sin(2.0 * math.pi * 240.0 * i / 16000.0) for i in range(3200)]
        out = rt.enhance_pcm(clean, sample_rate=16000)
        self.assertTrue(rt.fallback_mode and len(out) == len(clean) and compute_si_sdr_db(clean, out) > 15.0)
        self.assertTrue(all(len(c) > 0 for c in rt.enhance_stream([clean[:1600], clean[1600:]], sample_rate=16000)))

    def test_export_validators_and_optional_live_onnx(self) -> None:
        from shobdo_clear.config import ClearConfig, MAX_CLEAR_ONNX_BYTES, estimate_clear_int8_bytes, estimate_clear_param_count
        from shobdo_clear.onnx_export import build_clear_meta_dict, validate_clear_export_ops
        cfg = ClearConfig()
        est_b = estimate_clear_int8_bytes(cfg)
        self.assertTrue(est_b < MAX_CLEAR_ONNX_BYTES and validate_clear_export_ops(["MatMulInteger", "DynamicQuantizeLinear", "Conv"], size_bytes=est_b)["ok"])
        for bad_ops, bad_sz in ((["ConvInteger", "MatMulInteger"], est_b), (["MatMulNBits"], est_b), (["MatMulInteger"], MAX_CLEAR_ONNX_BYTES)):
            with self.assertRaises(ValueError):
                validate_clear_export_ops(bad_ops, size_bytes=bad_sz)
        json.dumps(build_clear_meta_dict(cfg, onnx_file="shobdo-clear-v1-int8.onnx", size_bytes=est_b, streaming_parity_max_err=1e-6, params=estimate_clear_param_count(cfg)), allow_nan=False)
        if all(importlib.util.find_spec(m) is not None for m in ("torch", "onnx", "onnxruntime", "numpy")):
            from shobdo_clear.model import build_clear_model, count_parameters
            from shobdo_clear.onnx_export import export_clear_onnx
            from shobdo_clear.runtime import ClearONNX
            model = build_clear_model(cfg)
            self.assertEqual(count_parameters(model), estimate_clear_param_count(cfg))
            with tempfile.TemporaryDirectory() as tmp:
                res = export_clear_onnx(model, Path(tmp) / "shobdo-clear-v1-int8.onnx")
                rt = ClearONNX(Path(tmp), threads=1, fallback_mode=False)
                self.assertTrue((res["conv_integer_nodes"], res["matmul_nbits_nodes"]) == (0, 0) and res["size_bytes"] < MAX_CLEAR_ONNX_BYTES
                                and res["parity_max_err"] <= 1e-4 and not rt.fallback_mode and len(rt.enhance_pcm([0.2 * math.sin(0.1 * i) for i in range(1600)], sample_rate=16000)) == 1600)

    def test_autoresearch_clear_dry_run_and_provenance(self) -> None:
        from scripts.autoresearch_clear_v1 import verify_clear_provenance
        self.assertTrue(verify_clear_provenance()["verified"])
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, t0 = Path(tmp) / "clear_dry", time.perf_counter()
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_clear_v1.py"), "--dry-run", "--out-dir", str(out_dir)], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertTrue(proc.returncode == 0 and time.perf_counter() - t0 < 5.0, proc.stderr)
            payload = json.loads((out_dir / "clear_v1.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["leakage_violations"] == 0 and payload["clear_v1_gates"]["all_passed"])
            with tarfile.open(out_dir / "clear_v1_bundle.tar.gz", "r:gz") as tf:
                self.assertTrue({"clear_v1.json", "shobdo-clear-meta.json"} <= set(tf.getnames()))


if __name__ == "__main__":
    unittest.main()
