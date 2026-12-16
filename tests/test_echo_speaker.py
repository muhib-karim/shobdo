"""Unit & contract tests for Modality #9: Shobdo Echo v1.0 (shobdo_echo + EXP-ECHO-001)."""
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


class TestShobdoEchoV1(unittest.TestCase):
    def test_lazy_imports_and_config(self) -> None:
        code = "import sys, shobdo_echo; from shobdo_echo import EchoConfig, EchoONNX; assert 'torch' not in sys.modules and 'onnxruntime' not in sys.modules; cfg = EchoConfig(); assert cfg.d_model == 192 and cfg.mrl_dims == (64, 128, 192)"
        proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_fallback_verify_and_diarize(self) -> None:
        from shobdo_echo.config import EchoConfig, compute_eer_and_auroc
        from shobdo_echo.runtime import EchoONNX
        rt = EchoONNX(fallback_mode=True, config=EchoConfig())
        w1, w2 = [0.5 * math.sin(2.0 * math.pi * 135.0 * i / 16000.0) for i in range(20000)], [0.5 * math.sin(2.0 * math.pi * 240.0 * i / 16000.0) for i in range(20000)]
        self.assertTrue(rt.fallback_mode and len(rt.embed_audio(w1, dim=64)) == 64 and len(rt.embed_audio(w1, dim=192)) == 192)
        self.assertTrue(rt.verify(w1, w1)["cosine_similarity"] > rt.verify(w1, w2)["cosine_similarity"] and len(rt.diarize_audio(w1 + w2, sample_rate=16000)["segments"]) >= 1)
        eer = compute_eer_and_auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0])
        self.assertEqual((eer["eer_pct"], eer["auroc"]), (0.0, 1.0))

    def test_export_validators_and_optional_live_onnx(self) -> None:
        from shobdo_echo.config import EchoConfig, MAX_ECHO_ONNX_BYTES, estimate_echo_int8_bytes, estimate_echo_param_count
        from shobdo_echo.onnx_export import build_echo_meta_dict, validate_echo_export_ops
        cfg = EchoConfig()
        est_b = estimate_echo_int8_bytes(cfg)
        self.assertTrue(est_b < MAX_ECHO_ONNX_BYTES and validate_echo_export_ops(["MatMulInteger", "DynamicQuantizeLinear", "Conv"], size_bytes=est_b)["ok"])
        with self.assertRaises(ValueError):
            validate_echo_export_ops(["ConvInteger"], size_bytes=est_b)
        with self.assertRaises(ValueError):
            validate_echo_export_ops(["MatMulNBits"], size_bytes=est_b)
        json.dumps(build_echo_meta_dict(cfg, onnx_file="shobdo-echo-v1-int8.onnx", size_bytes=est_b, parity_max_err=1e-6, params=estimate_echo_param_count(cfg)), allow_nan=False)
        if all(importlib.util.find_spec(m) is not None for m in ("torch", "onnx", "onnxruntime", "numpy")):
            from shobdo_echo.model import build_echo_model, count_parameters
            from shobdo_echo.onnx_export import export_echo_onnx
            from shobdo_echo.runtime import EchoONNX
            model = build_echo_model(cfg)
            self.assertEqual(count_parameters(model), estimate_echo_param_count(cfg))
            with tempfile.TemporaryDirectory() as tmp:
                res = export_echo_onnx(model, Path(tmp) / "shobdo-echo-v1-int8.onnx")
                rt = EchoONNX(Path(tmp), threads=1, fallback_mode=False)
                self.assertTrue((res["conv_integer_nodes"], res["matmul_nbits_nodes"]) == (0, 0) and res["size_bytes"] < MAX_ECHO_ONNX_BYTES
                                and res["parity_max_err"] <= 1e-4 and not rt.fallback_mode and len(rt.embed_audio([0.3 * math.sin(0.05 * i) for i in range(16000)], dim=128)) == 128)

    def test_autoresearch_echo_dry_run_and_provenance(self) -> None:
        from scripts.autoresearch_echo_v1 import verify_echo_provenance
        self.assertTrue(verify_echo_provenance()["verified"])
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, t0 = Path(tmp) / "echo_dry", time.perf_counter()
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_echo_v1.py"), "--dry-run", "--out-dir", str(out_dir)], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertTrue(proc.returncode == 0 and time.perf_counter() - t0 < 5.0, proc.stderr)
            payload = json.loads((out_dir / "echo_v1.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["leakage_violations"] == 0 and payload["echo_v1_gates"]["all_passed"])
            with tarfile.open(out_dir / "echo_v1_bundle.tar.gz", "r:gz") as tf:
                self.assertTrue({"echo_v1.json", "shobdo-echo-meta.json"} <= set(tf.getnames()))


if __name__ == "__main__":
    unittest.main()
