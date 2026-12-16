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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestShobdoEchoV1(unittest.TestCase):
    def test_lazy_imports_and_config(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, shobdo_echo; "
                    "from shobdo_echo import EchoConfig, EchoONNX; "
                    "assert 'torch' not in sys.modules and 'onnxruntime' not in sys.modules; "
                    "cfg = EchoConfig(); "
                    "assert cfg.d_model == 192 and cfg.mrl_dims == (64, 128, 192)"
                ),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

    def test_fallback_verify_and_diarize(self) -> None:
        from shobdo_echo.config import EchoConfig, compute_eer_and_auroc
        from shobdo_echo.runtime import EchoONNX

        rt = EchoONNX(fallback_mode=True, config=EchoConfig())
        self.assertTrue(rt.fallback_mode)
        w1 = [0.5 * math.sin(2.0 * math.pi * 135.0 * i / 16000.0) for i in range(20000)]
        w2 = [0.5 * math.sin(2.0 * math.pi * 240.0 * i / 16000.0) for i in range(20000)]
        e64 = rt.embed_audio(w1, dim=64)
        e192 = rt.embed_audio(w1, dim=192)
        self.assertEqual(len(e64), 64)
        self.assertEqual(len(e192), 192)
        v_same = rt.verify(w1, w1)
        v_diff = rt.verify(w1, w2)
        self.assertGreater(v_same["cosine_similarity"], v_diff["cosine_similarity"])
        diar = rt.diarize_audio(w1 + w2, sample_rate=16000)
        self.assertGreaterEqual(len(diar["segments"]), 1)
        eer = compute_eer_and_auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0])
        self.assertEqual(eer["eer_pct"], 0.0)
        self.assertEqual(eer["auroc"], 1.0)

    def test_export_validators_and_optional_live_onnx(self) -> None:
        from shobdo_echo.config import EchoConfig, MAX_ECHO_ONNX_BYTES, estimate_echo_int8_bytes, estimate_echo_param_count
        from shobdo_echo.onnx_export import build_echo_meta_dict, validate_echo_export_ops

        cfg = EchoConfig()
        est_b = estimate_echo_int8_bytes(cfg)
        self.assertLess(est_b, MAX_ECHO_ONNX_BYTES)
        ok = validate_echo_export_ops(["MatMulInteger", "DynamicQuantizeLinear", "Conv"], size_bytes=est_b)
        self.assertTrue(ok["ok"])
        with self.assertRaises(ValueError):
            validate_echo_export_ops(["ConvInteger"], size_bytes=est_b)
        with self.assertRaises(ValueError):
            validate_echo_export_ops(["MatMulNBits"], size_bytes=est_b)
        meta = build_echo_meta_dict(
            cfg,
            onnx_file="shobdo-echo-v1-int8.onnx",
            size_bytes=est_b,
            parity_max_err=1e-6,
            params=estimate_echo_param_count(cfg),
        )
        json.dumps(meta, allow_nan=False)

        if all(importlib.util.find_spec(m) is not None for m in ("torch", "onnx", "onnxruntime", "numpy")):
            from shobdo_echo.model import build_echo_model, count_parameters
            from shobdo_echo.onnx_export import export_echo_onnx
            from shobdo_echo.runtime import EchoONNX

            model = build_echo_model(cfg)
            self.assertEqual(count_parameters(model), estimate_echo_param_count(cfg))
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                res = export_echo_onnx(model, out_dir / "shobdo-echo-v1-int8.onnx")
                self.assertEqual(res["conv_integer_nodes"], 0)
                self.assertEqual(res["matmul_nbits_nodes"], 0)
                self.assertLess(res["size_bytes"], MAX_ECHO_ONNX_BYTES)
                self.assertLessEqual(res["parity_max_err"], 1e-4)
                rt = EchoONNX(out_dir, threads=1, fallback_mode=False)
                self.assertFalse(rt.fallback_mode)
                emb = rt.embed_audio([0.3 * math.sin(0.05 * i) for i in range(16000)], dim=128)
                self.assertEqual(len(emb), 128)

    def test_autoresearch_echo_dry_run_and_provenance(self) -> None:
        from scripts.autoresearch_echo_v1 import verify_echo_provenance

        prov = verify_echo_provenance()
        self.assertTrue(prov["verified"])
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "echo_dry"
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_echo_v1.py"), "--dry-run", "--out-dir", str(out_dir)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertLess(time.perf_counter() - t0, 5.0)
            payload = json.loads((out_dir / "echo_v1.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["leakage_violations"], 0)
            self.assertTrue(payload["echo_v1_gates"]["all_passed"])
            with tarfile.open(out_dir / "echo_v1_bundle.tar.gz", "r:gz") as tf:
                names = set(tf.getnames())
                self.assertIn("echo_v1.json", names)
                self.assertIn("shobdo-echo-meta.json", names)


if __name__ == "__main__":
    unittest.main()
