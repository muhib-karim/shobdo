"""Unit & contract tests for Modality #10: Shobdo Bridge v1.0 (shobdo_bridge + EXP-BRIDGE-001)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest

from tests._helpers import REPO_ROOT


class TestShobdoBridgeV1(unittest.TestCase):
    def test_lazy_imports_and_config(self) -> None:
        code = "import sys, shobdo_bridge; from shobdo_bridge import BridgeConfig, BridgeONNX; assert 'torch' not in sys.modules and 'onnxruntime' not in sys.modules; cfg = BridgeConfig(); assert cfg.embed_dim == 384 and cfg.mrl_dims == (64, 128, 256, 384)"
        proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_fallback_tri_modal_and_binary(self) -> None:
        from shobdo_bridge.config import BridgeConfig, hamming_similarity_py
        from shobdo_bridge.runtime import BridgeONNX
        rt = BridgeONNX(fallback_mode=True, config=BridgeConfig())
        self.assertTrue(rt.fallback_mode)
        tv, av, vv = rt.encode_text(["আমি বাংলায় গান গাই।", "Weather report for Dhaka"], dim=128), rt.encode_audio([[0.2] * 3200], dim=128), rt.encode_image([[[0.5] * 64 for _ in range(48)]], dim=128)
        self.assertEqual((len(tv[0]), len(av[0]), len(vv[0])), (128, 128, 128))
        b0, b1 = rt.binarize(rt.encode_text(["বাংলা গান"])[0]), rt.binarize(rt.encode_text(["বাংলা গান"])[0])
        self.assertEqual((len(b0), hamming_similarity_py(b0, b1), rt.cross_modal_search(tv[0], tv, top_k=2)[0]["index"]), (48, 1.0, 0))

    def test_export_validators_and_optional_live_onnx(self) -> None:
        from shobdo_bridge.config import BridgeConfig, MAX_BRIDGE_AUDIO_BYTES, MAX_BRIDGE_TOTAL_BYTES, estimate_bridge_int8_bytes, estimate_bridge_param_counts
        from shobdo_bridge.onnx_export import build_bridge_meta_dict, validate_bridge_tower_ops
        cfg = BridgeConfig()
        est_b = estimate_bridge_int8_bytes(cfg)
        self.assertTrue(est_b["total"] < MAX_BRIDGE_TOTAL_BYTES and validate_bridge_tower_ops("audio", ["MatMulInteger", "DynamicQuantizeLinear", "Conv"], size_bytes=est_b["audio"])["ok"])
        with self.assertRaises(ValueError):
            validate_bridge_tower_ops("vision", ["ConvInteger"], size_bytes=est_b["vision"])
        with self.assertRaises(ValueError):
            validate_bridge_tower_ops("audio", ["MatMulInteger"], size_bytes=MAX_BRIDGE_AUDIO_BYTES)
        meta = build_bridge_meta_dict(cfg, towers={t: {"size_bytes": est_b[t], "conv_integer_nodes": 0, "matmul_nbits_nodes": 0, "onnx_file": f"shobdo-bridge-{t}-v1-int8.onnx"} for t in ("audio", "vision", "text")})
        json.dumps(meta, allow_nan=False)
        if all(importlib.util.find_spec(m) is not None for m in ("torch", "onnx", "onnxruntime", "numpy")):
            from shobdo_bridge.model import build_bridge_models, count_parameters
            from shobdo_bridge.onnx_export import export_bridge_onnx_bundle
            from shobdo_bridge.runtime import BridgeONNX
            mods, est_p = build_bridge_models(cfg), estimate_bridge_param_counts(cfg)
            for k in ("audio", "vision", "text"):
                self.assertEqual(count_parameters(mods[k]), est_p[k])
            with tempfile.TemporaryDirectory() as tmp:
                res = export_bridge_onnx_bundle(mods, Path(tmp))
                rt = BridgeONNX(Path(tmp), threads=1, fallback_mode=False)
                self.assertTrue(res["total_bytes"] < MAX_BRIDGE_TOTAL_BYTES and not rt.fallback_mode and len(rt.encode_text(["আমি বাংলা ভালোবাসি।"], dim=64)[0]) == 64)

    def test_autoresearch_bridge_dry_run_and_provenance(self) -> None:
        from scripts.autoresearch_bridge_v1 import verify_bridge_provenance
        self.assertTrue(verify_bridge_provenance()["verified"])
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, t0 = Path(tmp) / "bridge_dry", time.perf_counter()
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_bridge_v1.py"), "--dry-run", "--out-dir", str(out_dir)], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertTrue(proc.returncode == 0 and time.perf_counter() - t0 < 5.0, proc.stderr)
            payload = json.loads((out_dir / "bridge_v1.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["leakage_violations"] == 0 and payload["bridge_v1_gates"]["all_passed"])
            with tarfile.open(out_dir / "bridge_v1_bundle.tar.gz", "r:gz") as tf:
                self.assertTrue({"bridge_v1.json", "shobdo-bridge-meta.json"} <= set(tf.getnames()))


if __name__ == "__main__":
    unittest.main()
